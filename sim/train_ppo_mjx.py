import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import time

import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.optim as optim

import run_record
from hexapod_env import INFO_KEYS, HexapodEnv
from mjx_env import MJXHexapodEnv
from train_ppo import (
    Agent,
    adapt_lr,
    apply_init_checkpoint,
    build_parser,
    compute_gae,
    explained_variance,
    log_update,
    ppo_update,
    read_init_checkpoint,
    run_eval,
    setup_run,
    start_point,
)


def j2t(x):
    return torch.from_dlpack(x)


def t2j(x):
    return jax.dlpack.from_dlpack(x.detach().contiguous())


class Curriculum:
    """Widen the command ranges as the policy masters them, to discover its top speed and height range.

    config commands.curriculum = {
        "vx": [lo_start, hi_start, lo_limit, hi_limit], "vy": [start, limit] (symmetric),
        "height": [lo_start, hi_start, lo_limit, hi_limit],
        "step_v": 0.1, "step_h": 0.005, "lin_threshold": 0.8, "height_threshold": 0.85, "every": 10, "min_samples": 2000}
    An edge widens by one step when commands within one step of it are tracked with a mean tracking reward of at least
    the threshold (linear velocity: exp(-err^2/tracking_sigma); height: the tracking_height term). The current ranges are
    written back into cfg["commands"], so checkpoints carry the discovered ranges.
    """

    def __init__(self, cfg):
        self.cfg, cc = cfg, cfg["commands"]
        self.cc = cc["curriculum"]
        self.has_height = "height" in cc and "height" in self.cc
        vx, vy = self.cc["vx"], self.cc["vy"]
        cc["vx"], cc["vy"] = [vx[0], vx[1]], [-vy[0], vy[0]]
        if self.has_height:
            h = self.cc["height"]
            cc["height"] = [h[0], h[1]]
        keys = ["vx", "vy", "yaw"] + (["height"] if "height" in cc else [])
        self.lo = np.array([cc[k][0] for k in keys], dtype=np.float32)
        self.hi = np.array([cc[k][1] for k in keys], dtype=np.float32)
        self.sigma = cfg["rewards"]["tracking_sigma"]
        w_h = cfg["rewards"]["weights"].get("tracking_height", 0.0)
        self.h_scale = 1.0 / (w_h * cfg["control"]["policy_dt"]) if w_h else None
        self.i_lin = INFO_KEYS.index("lin_vel_error")
        self.i_h = INFO_KEYS.index("rew_tracking_height")
        self.edges = ["vx_hi", "vx_lo", "vy", "h_hi", "h_lo"]
        self._reset_stats()

    def _reset_stats(self):
        self.q_sum = {e: 0.0 for e in self.edges}
        self.n = {e: 0 for e in self.edges}

    def observe(self, cmd, info):
        sv, sh = self.cc["step_v"], self.cc["step_h"]
        q_lin = torch.exp(-info[:, self.i_lin] ** 2 / self.sigma)
        masks = {
            "vx_hi": cmd[:, 0] >= self.hi[0] - sv,
            "vx_lo": cmd[:, 0] <= self.lo[0] + sv,
            "vy": cmd[:, 1].abs() >= self.hi[1] - sv,
        }
        for e, m in masks.items():
            self.q_sum[e] += float((q_lin * m).sum()); self.n[e] += int(m.sum())
        if self.has_height and self.h_scale:
            q_h = info[:, self.i_h] * self.h_scale
            for e, m in (("h_hi", cmd[:, 3] >= self.hi[3] - sh), ("h_lo", cmd[:, 3] <= self.lo[3] + sh)):
                self.q_sum[e] += float((q_h * m).sum()); self.n[e] += int(m.sum())

    def update(self, iteration):
        if iteration % self.cc.get("every", 10):
            return False
        cc, sv, sh = self.cfg["commands"], self.cc["step_v"], self.cc["step_h"]
        mean = {e: self.q_sum[e] / self.n[e] for e in self.edges if self.n[e] >= self.cc.get("min_samples", 2000)}
        lt, ht = self.cc.get("lin_threshold", 0.8), self.cc.get("height_threshold", 0.85)
        changed = False
        if mean.get("vx_hi", 0) >= lt and self.hi[0] < self.cc["vx"][3]:
            self.hi[0] = min(self.hi[0] + sv, self.cc["vx"][3]); changed = True
        if mean.get("vx_lo", 0) >= lt and self.lo[0] > self.cc["vx"][2]:
            self.lo[0] = max(self.lo[0] - sv, self.cc["vx"][2]); changed = True
        if mean.get("vy", 0) >= lt and self.hi[1] < self.cc["vy"][1]:
            self.hi[1] = min(self.hi[1] + sv, self.cc["vy"][1]); self.lo[1] = -self.hi[1]; changed = True
        if self.has_height:
            if mean.get("h_hi", 0) >= ht and self.hi[3] < self.cc["height"][3]:
                self.hi[3] = min(self.hi[3] + sh, self.cc["height"][3]); changed = True
            if mean.get("h_lo", 0) >= ht and self.lo[3] > self.cc["height"][2]:
                self.lo[3] = max(self.lo[3] - sh, self.cc["height"][2]); changed = True
        self.last_mean = mean
        self._reset_stats()
        if changed:
            cc["vx"] = [float(self.lo[0]), float(self.hi[0])]
            cc["vy"] = [float(self.lo[1]), float(self.hi[1])]
            if self.has_height:
                cc["height"] = [float(self.lo[3]), float(self.hi[3])]
            print(f"curriculum: {self.describe()}", flush=True)
        return changed

    def describe(self):
        s = f"vx [{self.lo[0]:+.2f},{self.hi[0]:+.2f}] vy +/-{self.hi[1]:.2f}"
        if self.has_height:
            s += f" h [{self.lo[3]*1000:.0f},{self.hi[3]*1000:.0f}]mm"
        return s

    def log(self, writer, step):
        writer.add_scalar("curriculum/vx_max", float(self.hi[0]), step)
        writer.add_scalar("curriculum/vx_min", float(self.lo[0]), step)
        writer.add_scalar("curriculum/vy_max", float(self.hi[1]), step)
        if self.has_height:
            writer.add_scalar("curriculum/height_max", float(self.hi[3]), step)
            writer.add_scalar("curriculum/height_min", float(self.lo[3]), step)
        for e, v in getattr(self, "last_mean", {}).items():
            writer.add_scalar(f"curriculum/track_{e}", v, step)


def main():
    p = build_parser("PPO with asymmetric actor-critic, MJX physics on the GPU")
    p.set_defaults(num_envs=4096, num_steps=24, total_timesteps=200_000_000, eval_every=25, print_every=5)
    args = p.parse_args()
    init_ckpt = read_init_checkpoint(args)
    batch_size = args.num_envs * args.num_steps
    start_step, start_iteration, num_iterations = start_point(init_ckpt, args, batch_size)
    run_dir, cfg, cfg_dir, writer = setup_run(args)

    backend = jax.default_backend()
    if backend == "gpu":
        if not torch.cuda.is_available():
            raise RuntimeError("JAX is on the GPU but torch has no CUDA; install a CUDA build of torch")
        device = torch.device("cuda")
    else:
        print(f"warning: JAX backend is {backend}, running on CPU", flush=True)
        device = torch.device("cpu")

    cur = Curriculum(cfg) if cfg["commands"].get("curriculum") else None   # sets the starting ranges in cfg
    env = MJXHexapodEnv(cfg, config_dir=cfg_dir, num_envs=args.num_envs, randomize=args.randomize)
    eval_env = HexapodEnv(cfg, config_dir=cfg_dir, randomize=args.randomize)
    obs_dim, actor_obs_dim, action_dim = env.obs_dim, env.actor_obs_dim, env.nu

    agent = Agent(obs_dim, actor_obs_dim, action_dim, args.hidden_sizes, args.init_std).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    lr = apply_init_checkpoint(init_ckpt, agent, optimizer, args, obs_dim, actor_obs_dim, action_dim)

    obs = torch.zeros((args.num_steps, args.num_envs, obs_dim), device=device)
    actions = torch.zeros((args.num_steps, args.num_envs, action_dim), device=device)
    logprobs = torch.zeros((args.num_steps, args.num_envs), device=device)
    rewards = torch.zeros((args.num_steps, args.num_envs), device=device)
    dones = torch.zeros((args.num_steps, args.num_envs), device=device)
    values = torch.zeros((args.num_steps, args.num_envs), device=device)

    print("compiling MJX reset and step", flush=True)
    t0 = time.time()
    state, obs_j = env.reset(jax.random.PRNGKey(args.seed))
    warm = env.step(state, jnp.zeros((args.num_envs, action_dim), dtype=jnp.float32))
    jax.block_until_ready(warm)
    del warm
    print(f"compiled in {time.time() - t0:.1f} s", flush=True)

    next_obs = j2t(obs_j).clone()
    next_done = torch.zeros(args.num_envs, device=device)
    ep_ret = torch.zeros(args.num_envs, device=device)
    ep_len = torch.zeros(args.num_envs, device=device)
    best_eval = -np.inf
    global_step = start_step
    start_time = time.time()

    for iteration in range(start_iteration + 1, num_iterations + 1):
        info_sum = torch.zeros(len(INFO_KEYS), device=device)
        fin = torch.zeros(4, device=device)

        for step in range(args.num_steps):
            global_step += args.num_envs
            cmd_before = j2t(state.command).clone() if cur else None
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            state, obs_j, final_obs_j, rew_j, term_j, trunc_j, info_j = env.step(state, t2j(action))
            raw_reward = j2t(rew_j).clone()
            term = j2t(term_j).clone()
            trunc = j2t(trunc_j).clone()
            done = torch.clamp(term + trunc, max=1.0)

            with torch.no_grad():
                v_final = agent.get_value(j2t(final_obs_j)).flatten()
            rewards[step] = raw_reward + args.gamma * v_final * trunc * (1.0 - term)
            info_sum += j2t(info_j).sum(0)
            if cur:
                cur.observe(cmd_before, j2t(info_j))

            ep_ret += raw_reward
            ep_len += 1
            fin += torch.stack([done.sum(), (ep_ret * done).sum(), (ep_len * done).sum(), term.sum()])
            ep_ret *= 1.0 - done
            ep_len *= 1.0 - done

            next_obs = j2t(obs_j).clone()
            next_done = done

        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages, returns = compute_gae(rewards, values, dones, next_value, next_done, args.gamma, args.gae_lambda)

        b_obs = obs.reshape((-1, obs_dim))
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1, action_dim))
        b_values = values.reshape(-1)
        b_returns = returns.reshape(-1)
        stats = ppo_update(agent, optimizer, b_obs, b_logprobs, b_actions, advantages.reshape(-1), b_returns, b_values, args)
        lr, approx_kl = adapt_lr(agent, optimizer, lr, b_obs, b_actions, b_logprobs, args)

        sps = int((global_step - start_step) / (time.time() - start_time))
        action_std = torch.exp(agent.actor_logstd).mean().item()
        info_means = dict(zip(INFO_KEYS, (info_sum / batch_size).tolist()))
        log_update(writer, global_step, lr, approx_kl, action_std, sps, stats, explained_variance(b_values, b_returns), info_means)
        if cur:
            if cur.update(iteration):
                state = env.set_command_ranges(state, cur.lo, cur.hi)
            cur.log(writer, global_step)
        n_done, ret_sum, len_sum, falls = fin.tolist()
        if n_done > 0:
            writer.add_scalar("charts/mean_return", ret_sum / n_done, global_step)
            writer.add_scalar("charts/mean_length", len_sum / n_done, global_step)
            writer.add_scalar("charts/fall_rate", falls / n_done, global_step)

        if iteration % args.print_every == 0 or iteration == start_iteration + 1:
            mr = ret_sum / n_done if n_done else float("nan")
            ml = len_sum / n_done if n_done else float("nan")
            print(
                f"it {iteration}/{num_iterations} step {global_step} sps {sps} ret {mr:.2f} len {ml:.0f} episodes {int(n_done)} "
                f"lin_err {info_means['lin_vel_error']:.3f} yaw_err {info_means['yaw_error']:.3f} "
                f"std {action_std:.3f} out {stats['mean_action_out_of_range']:.2f} lr {lr:.2e} kl {approx_kl:.4f}"
                + (f" | {cur.describe()}" if cur else ""),
                flush=True,
            )

        if iteration % args.eval_every == 0 or iteration == num_iterations:
            best_eval = run_eval(agent, eval_env, args, writer, run_dir, cfg, cfg_dir, iteration, global_step, best_eval, device, optimizer, lr)

    eval_env.close()
    writer.close()


if __name__ == "__main__":
    run_record.run_main(main)
