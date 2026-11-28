"""Run a trained policy on the REAL robot over Wi-Fi.

The robot runs the esp repo's policy firmware (pio run -e policy_wifi -t upload). It streams joint angles + IMU
at 50 Hz; this script builds the same observation the simulator gives the policy, runs the actor and sends the
joint targets back. Observation, action scaling and joint order follow hexapod_env.py exactly.

Start safe, in this order (robot on a stand, legs in the air, for steps 1-3):
    python policy_bridge.py ../runs/crab_rand/best.pt --check-imu     # robot limp: tilt it, check the IMU axes
    python policy_bridge.py ../runs/crab_rand/best.pt --dry-run       # robot limp: policy runs, nothing is sent
    python policy_bridge.py ../runs/crab_rand/best.pt --stand         # torque on, hold the sim's stand pose
    python policy_bridge.py ../runs/crab_rand/best.pt                 # stand 2 s, then the policy drives

Keys while running (in this terminal):
    w / s   forward / backward   (vx +/- 0.05 m/s)
    a / d   left / right         (vy +/- 0.05 m/s)
    q / e   turn left / right    (yaw +/- 0.1 rad/s)
    r / f   body higher / lower      (height +/- 5 mm, if the policy has a height command)
    h       heading hold on/off (uses the IMU gyro to keep walking straight when you're not turning)
    space   stop (zero command)          p   pause policy: hold stand pose / resume
    l       limp (torque off)            Ctrl+C  quit (robot moves to the stand pose by itself)
"""
import argparse
import os
import select
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

from train_ppo import Agent

SIM_DIR = Path(__file__).resolve().parent

# ---- protocol (mirrors esp/include/policy_proto.h) ----
STATE_FMT = "<4sIII3f3f18ffBB"        # magic seq tMs lastTargetSeq gyro[3] grav[3] q[18] battV flags nServoOk
TARGET_FMT = "<4sIB18f"               # magic seq flags q[18]
SERVOCFG_FMT = "<4sHBB"               # magic speed acc reserved
REG_FMT = "<4sBBBB"                   # magic op id reg value      (servo PID gains: 21 P, 22 D, 23 I)
REGREPLY_FMT = "<4sBBh"               # magic id reg value
GAIN_REGS = {"P": 21, "D": 22, "I": 23}
TUNE_REGS = {"P": 21, "D": 22, "I": 23, "max_acc": 85, "ret_delay": 7}   # 85: undocumented max acceleration, factory 50
STATE_SIZE, TARGET_SIZE = struct.calcsize(STATE_FMT), struct.calcsize(TARGET_FMT)
assert (STATE_SIZE, TARGET_SIZE) == (118, 81)
PS_TORQUE, PS_IMU_OK, PS_SERVOS_OK, PS_LOW_BATT, PS_FAILSAFE = 0x01, 0x02, 0x04, 0x08, 0x10
PT_ENABLE = 0x01
NU = 18
LEGS = ("FL", "ML", "RL", "FR", "MR", "RR")


def unpack_state(buf):
    v = struct.unpack(STATE_FMT, buf)
    if v[0] != b"CRS1":
        return None
    return dict(seq=v[1], t_ms=v[2], last_target_seq=v[3], gyro=np.array(v[4:7]), grav=np.array(v[7:10]),
                q=np.array(v[10:28]), batt=v[28], flags=v[29], n_ok=v[30])


def pack_target(seq, enable, q):
    return struct.pack(TARGET_FMT, b"CRT1", seq & 0xFFFFFFFF, PT_ENABLE if enable else 0, *map(float, q))


class PolicyRunner:
    """Observation + action exactly as in HexapodEnv (actor part only, no noise)."""

    def __init__(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        self.cfg = cfg
        self.agent = Agent(ckpt["obs_dim"], ckpt["actor_obs_dim"], ckpt["action_dim"], ckpt["hidden_sizes"], ckpt.get("init_std", 1.0))
        self.agent.load_state_dict(ckpt["agent"])
        self.agent.eval()
        assert ckpt["action_dim"] == NU and ckpt["actor_obs_dim"] in (9 + 3 * NU, 10 + 3 * NU)
        sc = cfg["obs"]["scales"]
        self.s_ang, self.s_cmd, self.s_dvel = sc["ang_vel"], np.asarray(sc["cmd"], float), sc["dof_vel"]
        self.action_scale, self.action_clip = cfg["control"]["action_scale"], cfg["control"]["action_clip"]
        self.dt = cfg["control"]["policy_dt"]
        self.ranges = {k: list(cfg["commands"][k]) for k in ("vx", "vy", "yaw")}
        self.has_height = "height" in cfg["commands"]
        if self.has_height:
            self.ranges["height"] = list(cfg["commands"]["height"])
            if len(self.s_cmd) < 4:
                self.s_cmd = np.append(self.s_cmd, 10.0)
        self.fall_cos = np.cos(np.deg2rad(cfg["episode"]["fall_tilt_deg"]))
        self._load_model_info(cfg, ckpt)
        self.info = f"iteration {ckpt['iteration']}, eval return {ckpt['eval_return']:.2f}"
        self.reset()

    def _load_model_info(self, cfg, ckpt):
        """Default pose and joint limits from the MuJoCo model, in actuator order."""
        import mujoco
        cfg_dir = Path(ckpt.get("config_dir", SIM_DIR / "configs"))
        if not (cfg_dir / cfg["robot"]["model"]).exists():
            cfg_dir = SIM_DIR / "configs"
        m = mujoco.MjModel.from_xml_path(str((cfg_dir / cfg["robot"]["model"]).resolve()))
        jids = m.actuator_trnid[:, 0].astype(int)
        names = [m.joint(j).name for j in jids]
        expect = [f"{l}_{j}" for l in LEGS for j in ("hip", "femur", "tibia")]
        if names != expect:
            raise ValueError(f"joint order {names} does not match the robot protocol {expect}")
        asc = cfg["control"]["action_scale"]          # one number, or per joint type {"hip", "femur", "tibia"}
        self.action_scale = (np.array([float(asc[n.rsplit("_", 1)[1]]) for n in names]) if isinstance(asc, dict)
                             else np.full(NU, float(asc)))
        key = m.key(cfg["robot"]["default_keyframe"]).id
        self.default_q = m.key_qpos[key][m.jnt_qposadr[jids]].copy()
        self.q_lo, self.q_hi = m.jnt_range[jids, 0].copy(), m.jnt_range[jids, 1].copy()
        from height_pose import HeightPose, nominal_height
        self.nominal_height = nominal_height(m, key, cfg["robot"]["base_body"], cfg["robot"]["floor_geom"])
        self.height_pose = HeightPose(m, jids, self.default_q, self.nominal_height)

    def stand_pose(self, height=None):
        """Default pose, or the stand pose for a body height (m) when the policy has a height command."""
        if not self.has_height or height is None:
            return self.default_q
        return self.height_pose.pose(height)

    def reset(self):
        self.last_action = np.zeros(NU)
        self.prev_q, self.prev_t = None, None

    def observe(self, st, cmd):
        q = st["q"]
        if self.prev_q is None:
            dq = np.zeros(NU)
        else:
            dt = (st["t_ms"] - self.prev_t) / 1000.0
            dq = (q - self.prev_q) / dt if 0.005 < dt < 0.2 else np.zeros(NU)
        self.prev_q, self.prev_t = q.copy(), st["t_ms"]
        c = np.asarray(cmd, dtype=np.float64)
        if self.has_height:
            c = np.append(c[:3], c[3] - self.nominal_height if len(c) > 3 else 0.0)
        else:
            c = c[:3]
        return np.concatenate([st["gyro"] * self.s_ang, st["grav"], c * self.s_cmd,
                               q - self.default_q, dq * self.s_dvel, self.last_action]).astype(np.float32)

    def act(self, obs, height=None):
        with torch.no_grad():
            a = self.agent.act_mean(torch.as_tensor(obs).unsqueeze(0)).numpy()[0].astype(np.float64)
        a = np.clip(a, -self.action_clip, self.action_clip)
        self.last_action = a
        return np.clip(self.stand_pose(height) + self.action_scale * a, self.q_lo, self.q_hi)

    def tilted(self, st):
        return -st["grav"][2] < self.fall_cos       # same test as the sim's fall_tilt_deg


class Keys:
    """Non-blocking single-key reads from the terminal (macOS / Linux)."""

    def __init__(self):
        self.ok = sys.stdin.isatty() and os.name == "posix"
        if self.ok:
            import termios, tty
            self.termios = termios
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)

    def get(self):
        out = []
        while self.ok and select.select([sys.stdin], [], [], 0)[0]:
            out.append(sys.stdin.read(1))
        return out

    def close(self):
        if self.ok:
            self.termios.tcsetattr(self.fd, self.termios.TCSADRAIN, self.old)


def flag_str(f):
    return " ".join(n for b, n in [(PS_TORQUE, "TORQUE"), (PS_IMU_OK, "imu"), (PS_SERVOS_OK, "servos"),
                                   (PS_LOW_BATT, "LOW-BATT"), (PS_FAILSAFE, "FAILSAFE")] if f & b)


def reg_op(sock, robot, op, reg, value=0):
    """Read (op 0) or write (op 1) one tuning register on all 18 servos; returns {servo id: value or -1}."""
    sock.sendto(struct.pack(REG_FMT, b"CRG1", op, 0, reg, value), robot)
    out, t_end = {}, time.time() + 2.0
    while time.time() < t_end and len(out) < NU:
        try:
            buf, _ = sock.recvfrom(256)
        except (socket.timeout, BlockingIOError):
            continue
        if len(buf) == struct.calcsize(REGREPLY_FMT):
            m, sid, r, v = struct.unpack(REGREPLY_FMT, buf)
            if m == b"CRR1" and r == reg:
                out[sid] = v
    return out


def gains(args, sock, robot):
    for name, val in (("P", args.set_p), ("D", args.set_d), ("max_acc", args.set_max_acc), ("ret_delay", args.set_return_delay)):
        if val is not None:
            if not 0 <= val <= 254:
                sys.exit(f"{name} must be 0..254")
            res = reg_op(sock, robot, 1, TUNE_REGS[name], val)
            bad = sorted(i for i, v in res.items() if v != val)
            print(f"wrote {name} = {val} to {len(res)} servos" + (f"  FAILED on ids {bad}" if bad else "  (all confirmed)"))
            if len(res) < NU:
                print(f"  only {len(res)}/18 servos answered")
    table = {n: reg_op(sock, robot, 0, r) for n, r in TUNE_REGS.items()}
    ids = sorted(set().union(*[t.keys() for t in table.values()]))
    print("servo id :" + "".join(f"{i:>4}" for i in ids))
    for n, t in table.items():
        print(f"{n:9s}:" + "".join(f"{t.get(i, -1):>4}" for i in ids))


def step_test(args, pol, send, latest_state):
    """Hold the stand pose, then step one joint by +step-deg and back, 3 times; report how fast it follows."""
    names = [f"{l}_{j}" for l in LEGS for j in ("hip", "femur", "tibia")]
    if args.step_test not in names:
        sys.exit(f"joint must be one of: {' '.join(names)}")
    k = names.index(args.step_test)
    step = np.radians(args.step_deg)
    plan = [(2.0, 0.0)] + [(1.5, step), (1.5, 0.0)] * 3          # (seconds, offset)
    rows, t0 = [], None
    print(f"step test {args.step_test}: hold stand 2 s, then +/-{args.step_deg:.0f} deg x3 (robot on a stand!)")
    for dur, off in plan:
        t_seg = None
        while True:
            st = latest_state()
            if st is None:
                print("lost the robot"); return
            t = st["t_ms"] / 1000.0
            t0 = t if t0 is None else t0
            t_seg = t if t_seg is None else t_seg
            target = pol.default_q.copy(); target[k] += off
            send(True, target)
            rows.append((t - t0, target[k], st["q"][k]))
            if t - t_seg >= dur:
                break
    send(True, pol.default_q)
    R = np.array(rows)
    print(f"\n{'step':>5} {'10-90% rise':>12} {'reach 90%':>10} {'overshoot':>10} {'final err':>10}")
    edges = np.where(np.abs(np.diff(R[:, 1])) > 1e-6)[0] + 1
    for e in edges:
        t_e, before, after = R[e, 0], R[e - 1, 1], R[e, 1]
        seg = R[e:]
        seg = seg[seg[:, 0] < t_e + 1.4]
        frac = (seg[:, 2] - before) / (after - before)
        def first(th):
            i = np.argmax(frac >= th)
            return seg[i, 0] - t_e if frac[i] >= th else np.nan
        t10, t90 = first(0.1), first(0.9)
        over = max(0.0, (frac.max() - 1) * 100)
        ms = lambda x: "not reached" if np.isnan(x) else f"{1000 * x:.0f} ms"
        print(f"{np.degrees(after - before):+5.0f} {ms(t90 - t10):>12} {ms(t90):>10} {over:8.0f} %"
              f" {np.degrees(seg[-1, 2] - after):+8.1f} deg")
    print("\nThe simulator's servos reach 90% of a 10 deg step in about 80 ms. Much slower here = servo settings or servo dynamics.")
    if args.log:
        np.savez(args.log, step=R)
        print(f"saved to {args.log}")


def parse_args():
    p = argparse.ArgumentParser(description="Run a trained hexapod policy on the real robot",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--robot", default="192.168.0.185", help="robot IP")
    p.add_argument("--port", type=int, default=4220)
    p.add_argument("--vx", type=float, default=0.0)
    p.add_argument("--vy", type=float, default=0.0)
    p.add_argument("--yaw", type=float, default=0.0)
    p.add_argument("--height", type=float, default=None, help="body height in metres (policies trained with a height command)")
    p.add_argument("--heading-hold", action="store_true", help="start with heading hold on (toggle with h)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-imu", action="store_true", help="robot limp; print IMU gravity/gyro so you can check axes")
    mode.add_argument("--dry-run", action="store_true", help="robot limp; run the policy and print, send nothing")
    mode.add_argument("--stand", action="store_true", help="torque on and hold the sim stand pose only")
    mode.add_argument("--step-test", metavar="JOINT", help="step one joint (e.g. FL_femur) by --step-deg and measure how fast it follows")
    p.add_argument("--step-deg", type=float, default=10.0)
    p.add_argument("--show-gains", action="store_true", help="print every servo's P/D/I position gains")
    p.add_argument("--set-p", type=int, default=None, help="write this P gain to all 18 servos (stored in the servo; factory ~32)")
    p.add_argument("--set-d", type=int, default=None, help="write this D gain to all 18 servos (stored in the servo)")
    p.add_argument("--set-max-acc", type=int, default=None,
                   help="write register 85 (max acceleration, factory 50 = caps every move) to all servos: 254 like LeRobot, 0 = profile off")
    p.add_argument("--set-return-delay", type=int, default=None, help="write register 7 (reply delay, 2 us units) to all servos; 0 = fastest")
    p.add_argument("--resend", action="store_true", help="re-send unchanged joint targets every step (old behaviour; firmware now skips them)")
    p.add_argument("--servo-speed", type=int, default=None, help="servo speed for policy moves, steps/s (firmware default 3400; 0 = servo default)")
    p.add_argument("--servo-acc", type=int, default=None, help="servo acceleration for policy moves, 100 steps/s^2 (firmware default 254; 0 = servo default)")
    p.add_argument("--stand-time", type=float, default=2.0, help="seconds holding the stand pose before the policy starts")
    p.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0 = until Ctrl+C)")
    p.add_argument("--log", default=None, help="save every state/obs/action to this .npz file")
    return p.parse_args()


def main():
    args = parse_args()
    pol = PolicyRunner(args.checkpoint)
    print(f"loaded {args.checkpoint} ({pol.info})")
    rng = pol.ranges
    cmd = np.array([np.clip(args.vx, *rng["vx"]), np.clip(args.vy, *rng["vy"]), np.clip(args.yaw, *rng["yaw"])])
    height = None
    if pol.has_height:
        height = float(np.clip(args.height if args.height is not None else pol.nominal_height, *rng["height"]))
        print(f"height command: {height*1000:.0f} mm (range {rng['height'][0]*1000:.0f}-{rng['height'][1]*1000:.0f}, nominal {pol.nominal_height*1000:.0f})")
    elif args.height is not None:
        print("this policy has no height command - ignoring --height")
    heading_hold = args.heading_hold
    heading, heading_ref, last_t = 0.0, 0.0, None

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 16)
    sock.settimeout(0.5)
    robot = (args.robot, args.port)
    seq = 0

    def send(enable, q):
        nonlocal seq
        seq += 1
        sock.sendto(pack_target(seq, enable, q), robot)

    def latest_state():
        """Block for one state packet, then drain the queue so we always act on the newest one."""
        st = None
        try:
            buf, _ = sock.recvfrom(256)
            st = unpack_state(buf) if len(buf) == STATE_SIZE else None
            sock.setblocking(False)
            try:
                while True:
                    buf, _ = sock.recvfrom(256)
                    if len(buf) == STATE_SIZE:
                        st = unpack_state(buf) or st
            except BlockingIOError:
                pass
            finally:
                sock.settimeout(0.5)
        except socket.timeout:
            return None
        return st

    # handshake: limp packets until the robot answers
    print(f"connecting to {robot[0]}:{robot[1]} ...")
    st = None
    t0 = time.time()
    while st is None:
        send(False, pol.default_q)
        st = latest_state()
        if st is None and time.time() - t0 > 10:
            sys.exit("no state from the robot - is the policy firmware running and the IP right?")
    print(f"connected: battery {st['batt']:.1f} V, {st['n_ok']}/18 joints, flags [{flag_str(st['flags'])}]")
    if st["n_ok"] < 18:
        print("WARNING: not all joints answer - check before enabling")

    if args.servo_speed is not None or args.servo_acc is not None or args.resend:
        spd = 3400 if args.servo_speed is None else args.servo_speed
        acc = 254 if args.servo_acc is None else args.servo_acc
        for _ in range(3):
            sock.sendto(struct.pack(SERVOCFG_FMT, b"CRC1", spd, acc, 1 if args.resend else 0), robot)
        print(f"servo motion set: speed {spd}, acc {acc}, {'re-send every step' if args.resend else 'send only changes'}")

    if args.show_gains or any(v is not None for v in (args.set_p, args.set_d, args.set_max_acc, args.set_return_delay)):
        gains(args, sock, robot)
        if not (args.step_test or args.check_imu or args.dry_run or args.stand):
            return

    if args.step_test:
        return step_test(args, pol, send, latest_state)

    keys = Keys()
    log = [] if args.log else None
    mode = "imu" if args.check_imu else "dry" if args.dry_run else "stand" if args.stand else "run"
    enabled = mode in ("stand", "run")
    paused = mode == "stand"
    start = time.time()
    last_print, n, lat_sum, last_seq_sent_t = 0.0, 0, 0.0, {}
    print(__doc__.split("Keys while running", 1)[1].split("\n", 1)[1].rstrip() if mode == "run" else "")
    try:
        while True:
            st = latest_state()
            now = time.time()
            if st is None:
                print("no state for 0.5 s (robot will hold the stand pose by itself)")
                send(enabled, pol.stand_pose(height))
                continue
            for k in keys.get():
                k = k.lower()
                if k == "w": cmd[0] += 0.05
                elif k == "s": cmd[0] -= 0.05
                elif k == "a": cmd[1] += 0.05
                elif k == "d": cmd[1] -= 0.05
                elif k == "q": cmd[2] += 0.1
                elif k == "e": cmd[2] -= 0.1
                elif k == " ": cmd[:] = 0
                elif k == "r" and height is not None: height = min(height + 0.005, rng["height"][1])
                elif k == "f" and height is not None: height = max(height - 0.005, rng["height"][0])
                elif k == "h":
                    heading_hold = not heading_hold; heading_ref = heading
                    print("heading hold ON" if heading_hold else "heading hold OFF")
                elif k == "l" and mode in ("stand", "run"):
                    enabled, paused = False, True
                    print("LIMP - press p to stand again")
                elif k == "p" and mode in ("stand", "run"):
                    if not enabled:
                        enabled, paused = True, True
                        print("STAND (press p again to start the policy)" if mode == "run" else "STAND")
                    elif mode == "run":
                        paused = not paused
                        pol.reset()
                        print("policy PAUSED (stand)" if paused else "policy RESUMED")
                cmd = np.round(np.array([np.clip(cmd[0], *rng["vx"]), np.clip(cmd[1], *rng["vy"]), np.clip(cmd[2], *rng["yaw"])]), 3)

            # heading from the IMU gyro (body z = yaw rate), integrated between robot timestamps
            if last_t is not None:
                dt_h = (st["t_ms"] - last_t) / 1000.0
                if 0 < dt_h < 0.2:
                    heading += st["gyro"][2] * dt_h
            last_t = st["t_ms"]
            eff = cmd.copy()
            if heading_hold and abs(cmd[2]) < 1e-6 and np.linalg.norm(cmd[:2]) > 1e-6:
                err = (heading_ref - heading + np.pi) % (2 * np.pi) - np.pi
                eff[2] = float(np.clip(1.5 * err, -0.4, 0.4))   # P controller on heading -> yaw-rate command
            else:
                heading_ref = heading                           # turning or standing: follow the new heading
            full = np.append(eff, height) if height is not None else eff
            obs = pol.observe(st, full)
            if mode == "imu":
                g, w = st["grav"], st["gyro"]
                target, en = pol.default_q, False
            elif mode == "dry":
                target, en = pol.act(obs, height), False
            else:
                standing = paused or (now - start) < args.stand_time
                if not standing and pol.tilted(st):
                    print("robot tilted past the fall limit - pausing policy (stand pose)")
                    paused = True
                    standing = True
                if standing:
                    pol.reset()
                    pol.observe(st, full)             # keep velocity estimate primed
                    target = pol.stand_pose(height)
                else:
                    target = pol.act(obs, height)
                en = enabled
            send(en, target)
            last_seq_sent_t[seq] = now
            if st["last_target_seq"] in last_seq_sent_t:
                lat_sum += now - last_seq_sent_t.pop(st["last_target_seq"]); n += 1
                for s in [s for s in last_seq_sent_t if s < st["last_target_seq"]]:
                    last_seq_sent_t.pop(s)
            if log is not None:
                log.append(np.concatenate([[now, st["t_ms"], st["batt"], st["flags"]], st["gyro"], st["grav"], st["q"],
                                           obs, target, cmd]))

            if now - last_print >= (0.25 if mode == "imu" else 1.0):
                last_print = now
                if mode == "imu":
                    print(f"grav x {g[0]:+.2f} y {g[1]:+.2f} z {g[2]:+.2f} | gyro x {w[0]:+.2f} y {w[1]:+.2f} z {w[2]:+.2f} rad/s"
                          f" | {flag_str(st['flags'])}")
                else:
                    state = ("LIMP" if not enabled else "STAND" if (paused or now - start < args.stand_time) else "POLICY")
                    lat = f"{1000 * lat_sum / n:.0f} ms" if n else "-"
                    extra = (f" h {height*1000:.0f}mm" if height is not None else "") + (f" hold {eff[2]:+.2f}" if heading_hold else "")
                    print(f"{state:6s} cmd vx {cmd[0]:+.2f} vy {cmd[1]:+.2f} yaw {cmd[2]:+.2f}{extra} | gyro z {st['gyro'][2]:+.2f}"
                          f" | tilt {np.degrees(np.arccos(np.clip(-st['grav'][2], -1, 1))):4.1f} deg"
                          f" | batt {st['batt']:.1f} V | round trip {lat} | {st['n_ok']}/18 | {flag_str(st['flags'])}")
                    lat_sum, n = 0.0, 0
                    if mode == "dry":
                        print("   targets (deg):", np.round(np.degrees(target), 1).tolist())
            if args.duration and now - start > args.duration:
                break
    except KeyboardInterrupt:
        print("\nstopping - the robot moves to the stand pose by itself")
    finally:
        keys.close()
        if log:
            np.savez(args.log, data=np.array(log))
            print(f"saved {len(log)} rows to {args.log}")


if __name__ == "__main__":
    main()
