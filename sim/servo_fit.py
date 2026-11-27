"""Fit the simulator's servo model to the real robot's measured step response, and write a config for retraining.

"""
import argparse
import copy
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

from hexapod_env import HexapodEnv

SIM_DIR = Path(__file__).resolve().parent
JOINTS = [f"{l}_{j}" for l in ("FL", "ML", "RL", "FR", "MR", "RR") for j in ("hip", "femur", "tibia")]


def simulate_step(env, k, kp, kv, delay_steps, step_rad=np.radians(10), hold_s=1.5, settle_s=1.0):
    """Base held in the air; joint k steps +step, back, like policy_bridge --step-test. Returns (t, target, q) at 50 Hz."""
    m, d = env.model, env.data
    m.actuator_gainprm[:, 0] = kp
    m.actuator_biasprm[:, 1] = -kp
    m.actuator_biasprm[:, 2] = -kv
    mujoco.mj_resetDataKeyframe(m, d, env.key_id)
    root_q = d.qpos[env.root_qadr:env.root_qadr + 7].copy()
    root_q[2] += 0.15                                    # lift the body clear of the floor
    n_settle, n_hold = int(settle_s / env.dt), int(hold_s / env.dt)
    plan = [0.0] * n_settle + ([step_rad] * n_hold + [0.0] * n_hold) * 2
    sent = env.default_q.copy()
    queue = [sent.copy()] * (delay_steps + 1)
    rows = []
    for i, off in enumerate(plan):
        tgt = env.default_q.copy(); tgt[k] += off
        queue.append(tgt); applied = queue.pop(0)
        d.ctrl[:] = np.clip(applied, env.q_lo, env.q_hi)
        for _ in range(env.decimation):
            d.qpos[env.root_qadr:env.root_qadr + 7] = root_q
            d.qvel[env.root_vadr:env.root_vadr + 6] = 0
            mujoco.mj_step(m, d)
        rows.append((i * env.dt, tgt[k], d.qpos[env.qadr[k]]))   # q sampled one step after sending, like the bridge
    R = np.array(rows)
    return R[n_settle - 5:] - [R[n_settle, 0], 0, 0]


def step_times(R):
    """10% and 90% times after each target change (same method as policy_bridge.step_test)."""
    out = []
    edges = np.where(np.abs(np.diff(R[:, 1])) > 1e-9)[0] + 1
    for e in edges:
        t_e, before, after = R[e, 0], R[e - 1, 1], R[e, 1]
        seg = R[e:][R[e:, 0] < t_e + 1.4]
        frac = (seg[:, 2] - before) / (after - before)
        f = lambda th: (seg[np.argmax(frac >= th), 0] - t_e) if np.any(frac >= th) else np.nan
        out.append((f(0.1), f(0.9)))
    return np.array(out)


def step_curves(R):
    """Normalised response (0 -> 1) of each step, sampled at the 50 Hz grid, first 0.8 s."""
    curves = []
    edges = np.where(np.abs(np.diff(R[:, 1])) > 1e-9)[0] + 1
    for e in edges:
        before, after = R[e - 1, 1], R[e, 1]
        seg = R[e:e + 40, 2]
        if len(seg) == 40:
            curves.append((seg - before) / (after - before))
    return np.array(curves)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(SIM_DIR / "configs" / "crab.json"))
    p.add_argument("--log", help="npz from policy_bridge.py --step-test ... --log")
    p.add_argument("--joint", default="FL_femur")
    p.add_argument("--t10", type=float, default=0.12, help="real time to 10%% of the step (s), if no --log")
    p.add_argument("--t90", type=float, default=0.30, help="real time to 90%% of the step (s), if no --log")
    p.add_argument("--write-config", help="write a training config with the fitted servo model here")
    args = p.parse_args()

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    env = HexapodEnv(str(cfg_path), randomize=False, noise=False)
    k = JOINTS.index(args.joint)
    nom_kp = float(env.model.actuator_gainprm[0, 0])
    nom_kv = float(-env.model.actuator_biasprm[0, 2])

    if args.log:
        R = np.load(args.log)["step"]
        real_curve = step_curves(R).mean(0)
        real_times = np.nanmean(step_times(R), axis=0)
        print(f"real (from {args.log}): 10% at {1000*real_times[0]:.0f} ms, 90% at {1000*real_times[1]:.0f} ms")
    else:
        real_curve = None
        real_times = np.array([args.t10, args.t90])
        print(f"real (given): 10% at {1000*args.t10:.0f} ms, 90% at {1000*args.t90:.0f} ms")

    base = step_times(simulate_step(env, k, nom_kp, nom_kv, 0)).mean(0)
    print(f"sim now (kp {nom_kp:g}, kv {nom_kv:g}, no delay): 10% at {1000*base[0]:.0f} ms, 90% at {1000*base[1]:.0f} ms\n")

    best = None
    grid = itertools.product([0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 8, 10], [0, 0.05, 0.1, 0.2, 0.3, 0.5], range(0, 7))
    for kp, kv, dl in grid:
        R = simulate_step(env, k, kp, kv, dl)
        times = step_times(R)
        if np.any(np.isnan(times)):
            continue
        tm = times.mean(0)
        if real_curve is not None:
            err = float(np.sqrt(np.mean((step_curves(R).mean(0) - real_curve) ** 2)))
        else:
            err = float(np.sqrt(np.mean((tm - real_times) ** 2)))
        if best is None or err < best[0]:
            best = (err, kp, kv, dl, tm)
    err, kp, kv, dl, tm = best
    print(f"best fit: kp {kp:g}  kv {kv:g}  action delay {dl} steps ({dl*env.dt*1000:.0f} ms)")
    print(f"   sim: 10% at {1000*tm[0]:.0f} ms, 90% at {1000*tm[1]:.0f} ms   (real {1000*real_times[0]:.0f} / {1000*real_times[1]:.0f} ms)")

    if args.write_config:
        new = copy.deepcopy(cfg)
        new["control"]["kp"] = kp
        new["control"]["kv"] = kv
        dr = new["domain_rand"]
        dr["enabled"] = True
        dr["action_delay_steps"] = [max(0, dl - 1), dl + 1]
        dr["kp_scale"] = [0.75, 1.25]
        dr["kv_scale"] = [0.5, 1.5] if kv > 0 else dr.get("kv_scale", [0.85, 1.15])
        out = Path(args.write_config)
        if out.resolve().parent != cfg_path.resolve().parent:
            print(f"note: robot.model is '{cfg['robot']['model']}' relative to {cfg_path.parent}; "
                  f"save next to it (e.g. configs/) so the path still works")
        out.write_text(json.dumps(new, indent=2))
        print(f"\nwrote {out}: control.kp={kp:g} kv={kv:g}, domain_rand on, action_delay_steps {dr['action_delay_steps']}, kp_scale {dr['kp_scale']}")


if __name__ == "__main__":
    main()
