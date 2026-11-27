"""Drive a trained hexapod policy with the keyboard in the MuJoCo viewer.

"""
import argparse
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch

from hexapod_env import HexapodEnv
from train_ppo import Agent

SIM_DIR = Path(__file__).resolve().parent

# GLFW key codes (what MuJoCo's key_callback receives)
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262
KEY_COMMA, KEY_PERIOD, KEY_SPACE, KEY_ENTER = 44, 46, 32, 257
KEY_MINUS, KEY_EQUAL = 45, 61


class Teleop:
    """Keyboard -> velocity command. Thread-safe: keys arrive on the viewer thread."""

    def __init__(self, ranges, step_xy=0.05, step_yaw=0.1):
        self.ranges = ranges                       # {"vx": [lo, hi], "vy": [...], "yaw": [...]}
        self.step_xy, self.step_yaw = step_xy, step_yaw
        self.cmd = np.zeros(3)                     # vx, vy, yaw
        self.height = None                         # metres, if the policy has a height command
        self.h_range = None
        self.reset_requested = False
        self.changed = True
        self.lock = threading.Lock()

    def _add(self, i, name, delta):
        lo, hi = self.ranges[name]
        v = round(float(np.clip(self.cmd[i] + delta, lo, hi)), 3)
        if abs(v) < 1e-9:
            v = 0.0
        self.cmd[i] = v

    def on_key(self, key):
        with self.lock:
            if key == KEY_UP:       self._add(0, "vx", +self.step_xy)
            elif key == KEY_DOWN:   self._add(0, "vx", -self.step_xy)
            elif key == KEY_LEFT:   self._add(1, "vy", +self.step_xy)
            elif key == KEY_RIGHT:  self._add(1, "vy", -self.step_xy)
            elif key == KEY_COMMA:  self._add(2, "yaw", +self.step_yaw)
            elif key == KEY_PERIOD: self._add(2, "yaw", -self.step_yaw)
            elif key == KEY_SPACE:  self.cmd[:] = 0.0
            elif key in (KEY_MINUS, KEY_EQUAL) and self.height is not None:
                self.height = float(np.clip(self.height + (0.005 if key == KEY_EQUAL else -0.005), *self.h_range))
            elif key == KEY_ENTER:  self.reset_requested = True
            else:
                return
            self.changed = True

    def snapshot(self):
        """Current command, whether it changed since last call, and a pending reset (cleared on read)."""
        with self.lock:
            cmd, changed, reset = self.cmd.copy(), self.changed, self.reset_requested
            if self.height is not None:
                cmd = np.append(cmd, self.height)
            self.changed = self.reset_requested = False
        return cmd, changed, reset


def parse_args():
    p = argparse.ArgumentParser(description="Keyboard teleop for a trained hexapod policy (use mjpython on macOS)")
    p.add_argument("checkpoint")
    p.add_argument("--config", default=None)
    p.add_argument("--randomize", action="store_true", help="domain randomisation (masses, friction, pushes)")
    p.add_argument("--no-noise", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--step-xy", type=float, default=0.05, help="m/s per key press")
    p.add_argument("--step-yaw", type=float, default=0.1, help="rad/s per key press")
    return p.parse_args()


def load(args):
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    noise = False if args.no_noise else None
    if args.config:
        env = HexapodEnv(args.config, randomize=args.randomize, noise=noise)
    else:
        cfg_dir = Path(ckpt["config_dir"])
        if not (cfg_dir / ckpt["config"]["robot"]["model"]).exists():
            cfg_dir = SIM_DIR / "configs"
        env = HexapodEnv(ckpt["config"], config_dir=cfg_dir, randomize=args.randomize, noise=noise)
    agent = Agent(ckpt["obs_dim"], ckpt["actor_obs_dim"], ckpt["action_dim"], ckpt["hidden_sizes"], ckpt.get("init_std", 1.0))
    agent.load_state_dict(ckpt["agent"])
    agent.eval()
    ranges = {k: list(env.cfg["commands"][k]) for k in ("vx", "vy", "yaw")}
    if env.has_height:
        ranges["height"] = list(env.cfg["commands"]["height"])
    print(f"loaded {args.checkpoint} (iteration {ckpt['iteration']}, eval return {ckpt['eval_return']:.2f})")
    return env, agent, ranges


def main():
    args = parse_args()
    env, agent, ranges = load(args)
    tele = Teleop(ranges, args.step_xy, args.step_yaw)
    if env.has_height:
        tele.height, tele.h_range = env.nominal_height, ranges["height"]
    print(__doc__.split("Keys", 1)[1].split("The command", 1)[0].rstrip())
    print(f"trained ranges: vx {ranges['vx']}  vy {ranges['vy']}  yaw {ranges['yaw']}"
          + (f"  height {ranges['height']} m" if env.has_height else "") + "\n")

    env.set_command(0.0, 0.0, 0.0, tele.height)
    obs, _ = env.reset(seed=args.seed)

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=tele.on_key) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env.base_id
        viewer.cam.distance = 1.0
        viewer.cam.elevation = -25.0

        t_next = time.perf_counter()
        vel = np.zeros(3)                          # smoothed measured velocity
        falls = 0
        last_print = 0.0
        while viewer.is_running():
            cmd, changed, reset = tele.snapshot()
            if changed:
                env.set_command(*cmd)
            with torch.no_grad():
                a = agent.act_mean(torch.as_tensor(obs).unsqueeze(0)).numpy()[0]
            with viewer.lock():
                if reset:
                    obs, _ = env.reset()
                    print("reset")
                else:
                    obs, _, term, _, _ = env.step(a)
                    if term:
                        falls += 1
                        print("fell, resetting")
                        obs, _ = env.reset()
                env.set_command(*cmd)              # keep the command across resets
                meas = np.array([env.base_lin_vel[0], env.base_lin_vel[1], env.base_ang_vel[2]])
                vel = 0.95 * vel + 0.05 * meas
            hud = (f"cmd  vx {cmd[0]:+.2f}  vy {cmd[1]:+.2f}  yaw {cmd[2]:+.2f}"
                   + (f"  height {cmd[3]*1000:.0f} mm" if len(cmd) > 3 else "") + "\n"
                   f"meas vx {vel[0]:+.2f}  vy {vel[1]:+.2f}  yaw {vel[2]:+.2f}"
                   + (f"  height {env.base_height*1000:.0f} mm" if len(cmd) > 3 else "") + f"\nfalls {falls}")
            if hasattr(viewer, "set_texts"):       # on-screen overlay (newer MuJoCo); terminal print otherwise
                try:
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                      "Teleop", hud))
                except Exception:
                    pass
            viewer.sync()

            now = time.perf_counter()
            if changed or now - last_print >= 2.0:
                print(hud.replace("\n", " | "))
                last_print = now
            t_next += env.dt
            sleep = t_next - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            elif sleep < -0.1:
                t_next = time.perf_counter()


if __name__ == "__main__":
    main()
