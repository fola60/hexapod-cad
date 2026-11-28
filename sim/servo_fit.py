"""Fit the simulator's servo model to the real robot's measured step response, and write a config for retraining.

"""
import argparse
import copy
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

from hexapod_env import HexapodEnv, servo_profile_step

SIM_DIR = Path(__file__).resolve().parent
JOINTS = [f"{l}_{j}" for l in ("FL", "ML", "RL", "FR", "MR", "RR") for j in ("hip", "femur", "tibia")]


def simulate_step(env, k, kp, kv, delay_steps, step_rad=np.radians(10), hold_s=1.5, settle_s=1.0, prof=None):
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
    px, pv = env.default_q.copy(), np.zeros(env.nu)
    for i, off in enumerate(plan):
        tgt = env.default_q.copy(); tgt[k] += off
        queue.append(tgt); applied = queue.pop(0)
        tgt_c = np.clip(applied, env.q_lo, env.q_hi)
        d.ctrl[:] = tgt_c
        for _ in range(env.decimation):
            if prof is not None:                         # (max_acc, max_vel): STS-style motion profile
                px, pv = servo_profile_step(px, pv, tgt_c, prof[0], prof[1], env.phys_dt)
                d.ctrl[:] = px
            d.qpos[env.root_qadr:env.root_qadr + 7] = root_q
            d.qvel[env.root_vadr:env.root_vadr + 6] = 0
            mujoco.mj_step(m, d)
        rows.append((i * env.dt, tgt[k], d.qpos[env.qadr[k]]))   # q sampled one step after sending, like the bridge
    R = np.array(rows)
    return R[n_settle - 5:] - [R[n_settle, 0], 0, 0]


def standing_sag(env, kp, kv):
    """Mean |femur error| (deg) with the robot standing still on the floor at the default pose."""
    m, d = env.model, env.data
    m.actuator_gainprm[:, 0] = kp; m.actuator_biasprm[:, 1] = -kp; m.actuator_biasprm[:, 2] = -kv
    mujoco.mj_resetDataKeyframe(m, d, env.key_id)
    for _ in range(150 * env.decimation):
        d.ctrl[:] = env.default_q
        mujoco.mj_step(m, d)
    return float(np.degrees(np.abs(d.qpos[env.qadr] - env.default_q)[1::3]).mean())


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
    p.add_argument("--no-profile", action="store_true", help="old model: soft PD + delay only (no motion profile)")
    p.add_argument("--max-sag", type=float, default=0.6, help="max standing femur sag (deg) allowed; real robot ~0.3-0.6")
    p.add_argument("--max-vel", type=float, default=4.7, help="servo top speed rad/s (STS3215 12 V: 0.222 s/60 deg = 4.7)")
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
    if args.no_profile:
        grid = [(kp, kv, dl, None) for kp, kv, dl in
                itertools.product([0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 8, 10], [0, 0.05, 0.1, 0.2, 0.3, 0.5], range(0, 7))]
    else:
        stiff = [kp for kp in (15, 20, 25, 30, 40, 50) if standing_sag(env, kp, 0.0) <= args.max_sag]
        print("stiffness meeting the standing sag limit:", stiff)
        grid = [(kp, kv, dl, (acc, args.max_vel)) for kp, kv, dl, acc in
                itertools.product(stiff[:3], [0, 0.1, 0.3, 0.6], range(0, 6), [15, 20, 25, 30, 39, 50, 60])]
    for kp, kv, dl, prof in grid:
        R = simulate_step(env, k, kp, kv, dl, prof=prof)
        times = step_times(R)
        if np.any(np.isnan(times)):
            continue
        tm = times.mean(0)
        if real_curve is not None:
            err = float(np.sqrt(np.mean((step_curves(R).mean(0) - real_curve) ** 2)))
        else:
            err = float(np.sqrt(np.mean((tm - real_times) ** 2)))
        if best is None or err < best[0]:
            best = (err, kp, kv, dl, tm, prof)
    err, kp, kv, dl, tm, prof = best
    print(f"best fit: kp {kp:g}  kv {kv:g}  action delay {dl} steps ({dl*env.dt*1000:.0f} ms)"
          + (f"  profile max_acc {prof[0]:g} rad/s^2, max_vel {prof[1]:g} rad/s" if prof else "")
          + f"  (curve rms err {err:.3f})")
    print(f"   standing femur sag {standing_sag(env, kp, kv):.2f} deg (real ~0.3-0.6)")
    print(f"   sim: 10% at {1000*tm[0]:.0f} ms, 90% at {1000*tm[1]:.0f} ms   (real {1000*real_times[0]:.0f} / {1000*real_times[1]:.0f} ms)")

    if args.write_config:
        new = copy.deepcopy(cfg)
        new["control"]["kp"] = kp
        new["control"]["kv"] = kv
        if prof:
            new["control"]["profile"] = {"max_acc": prof[0], "max_vel": prof[1]}
            new["domain_rand"]["profile_acc_scale"] = [0.8, 1.2]
        else:
            new["control"].pop("profile", None)
        dr = new["domain_rand"]
        dr["enabled"] = True
        dr["action_delay_steps"] = [max(0, dl - 1), dl + 1]
        dr["kp_scale"] = [0.75, 1.25] if not prof else [0.8, 1.2]
        dr["kv_scale"] = [0.5, 1.5] if kv > 0 else dr.get("kv_scale", [0.85, 1.15])
        out = Path(args.write_config)
        if out.resolve().parent != cfg_path.resolve().parent:
            print(f"note: robot.model is '{cfg['robot']['model']}' relative to {cfg_path.parent}; "
                  f"save next to it (e.g. configs/) so the path still works")
        out.write_text(json.dumps(new, indent=2))
        print(f"\nwrote {out}: control.kp={kp:g} kv={kv:g}, domain_rand on, action_delay_steps {dr['action_delay_steps']}, kp_scale {dr['kp_scale']}")


if __name__ == "__main__":
    main()
