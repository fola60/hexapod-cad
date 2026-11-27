"""Pretend to be the robot's policy firmware, using the MuJoCo sim. Lets you test policy_bridge.py without hardware.

    python fake_robot.py                         # terminal 1 (listens on 127.0.0.1:4220)
    python policy_bridge.py ../runs/crab_rand/best.pt --robot 127.0.0.1 --vx 0.2     # terminal 2

Speaks the same UDP protocol as esp/examples/policy: 50 Hz state packets, joint targets back, boots limp,
falls back to the stand pose if targets stop. Prints the measured body velocity so you can compare with the command.
"""
import argparse
import socket
import time
from pathlib import Path

import mujoco
import numpy as np

from hexapod_env import HexapodEnv, load_config
from policy_bridge import REG_FMT, REGREPLY_FMT, STATE_FMT, TARGET_FMT, TARGET_SIZE, PS_TORQUE, PS_IMU_OK, PS_SERVOS_OK, PS_FAILSAFE, PT_ENABLE
import struct

SIM_DIR = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--port", type=int, default=4220)
    p.add_argument("--latency-ms", type=float, default=0.0, help="extra delay before applying targets")
    p.add_argument("--realtime", action="store_true", help="run at wall-clock speed (default: as fast as the bridge answers)")
    args = p.parse_args()

    cfg_path = Path(args.config) if args.config else None
    if cfg_path is None or not cfg_path.exists():
        cfgs = sorted((SIM_DIR / "configs").glob("*.json"))
        cfg_path = cfgs[0]
    env = HexapodEnv(str(cfg_path), randomize=False, noise=False)
    env.reset(seed=0)
    m, d = env.model, env.data
    limp_kp = 0.0

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", args.port))
    sock.setblocking(False)
    peer, torque, failsafe = None, False, False
    target = env.default_q.copy()
    pending = []                       # (apply_time, q)
    last_target_t, last_seq, seq = 0.0, 0, 0
    sim_t = 0.0
    vel_acc, vel_n, last_print = np.zeros(3), 0, 0.0
    nom_kp = m.actuator_gainprm[:, 0].copy()
    regs = {21: 32, 22: 32, 23: 0, 85: 50, 7: 0}  # pretend servo tuning registers (not used by the physics)
    print(f"fake robot on 127.0.0.1:{args.port} ({cfg_path.name}), limp until enabled")

    def set_torque(on):
        k = nom_kp if on else np.full_like(nom_kp, limp_kp)
        m.actuator_gainprm[:, 0] = k
        m.actuator_biasprm[:, 1] = -k

    set_torque(False)
    wall0 = time.time()
    while True:
        # receive targets
        while True:
            try:
                buf, addr = sock.recvfrom(256)
            except BlockingIOError:
                break
            if len(buf) == struct.calcsize(REG_FMT):
                mg, op, sid, reg, val = struct.unpack(REG_FMT, buf)
                if mg == b"CRG1" and reg in regs:
                    if op == 1:
                        regs[reg] = val
                    for i in range(1, 19):
                        sock.sendto(struct.pack(REGREPLY_FMT, b"CRR1", i, reg, regs[reg]), addr)
                continue
            if len(buf) != TARGET_SIZE:
                continue
            v = struct.unpack(TARGET_FMT, buf)
            if v[0] != b"CRT1":
                continue
            peer, last_seq, last_target_t = addr, v[1], sim_t
            if not (v[2] & PT_ENABLE):
                torque = False; set_torque(False)
                continue
            if not torque:
                torque = True; set_torque(True)
            failsafe = False
            pending.append((sim_t + args.latency_ms / 1000.0, np.array(v[3:21])))
        while pending and pending[0][0] <= sim_t:
            target = np.clip(pending.pop(0)[1], env.q_lo, env.q_hi)
        if torque and sim_t - last_target_t > 0.25 and not failsafe:
            failsafe = True; target = env.default_q.copy(); print("targets stopped -> stand")
        d.ctrl[:] = target if torque else d.qpos[env.qadr]

        for _ in range(env.decimation):
            mujoco.mj_step(m, d)
        sim_t += env.dt
        env._update_state()
        vel_acc += [env.base_lin_vel[0], env.base_lin_vel[1], env.base_ang_vel[2]]; vel_n += 1

        if peer:
            gyro = env.R_imu.T @ env.base_ang_vel
            grav = env.R_imu.T @ env.proj_gravity
            flags = (PS_TORQUE if torque else 0) | PS_IMU_OK | PS_SERVOS_OK | (PS_FAILSAFE if failsafe else 0)
            pkt = struct.pack(STATE_FMT, b"CRS1", seq, int(sim_t * 1000), last_seq, *gyro, *grav, *env.dof_pos, 12.0, flags, 18)
            seq += 1
            sock.sendto(pkt, peer)
        if sim_t - last_print >= 2.0:
            v = vel_acc / max(vel_n, 1)
            print(f"t {sim_t:6.1f}s  meas vx {v[0]:+.2f} vy {v[1]:+.2f} yaw {v[2]:+.2f}  height {env.base_height*1000:.0f} mm"
                  f"  {'torque' if torque else 'limp'}{' FAILSAFE' if failsafe else ''}")
            vel_acc[:], vel_n, last_print = 0, 0, sim_t
        if env.base_contact or not np.all(np.isfinite(d.qpos)):
            print("fell over - resetting")
            env.reset(); target = env.default_q.copy()
        # pacing: real time, or wait for the bridge's answer (lock-step) so slow machines still test correctly
        if args.realtime:
            sleep = wall0 + sim_t - time.time()
            if sleep > 0:
                time.sleep(sleep)
        elif peer and torque:
            t_wait = time.time()
            while time.time() - t_wait < 0.1:
                try:
                    buf, addr = sock.recvfrom(256)
                except BlockingIOError:
                    time.sleep(0.0005); continue
                if len(buf) == TARGET_SIZE:
                    v = struct.unpack(TARGET_FMT, buf)
                    if v[0] == b"CRT1":
                        peer, last_seq, last_target_t = addr, v[1], sim_t
                        if v[2] & PT_ENABLE:
                            pending.append((sim_t + args.latency_ms / 1000.0, np.array(v[3:21])))
                        else:
                            torque = False; set_torque(False)
                        break
        else:
            time.sleep(env.dt)


if __name__ == "__main__":
    main()
