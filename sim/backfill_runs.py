"""Write runs/<name>/run.json for runs recorded before run_record.py existed.

    python sim/backfill_runs.py --dry-run     # show what would be written
    python sim/backfill_runs.py

Only ever creates run.json: it never replaces an existing run.json and never touches checkpoints, logs or tfevents.
Runs whose training process is still alive are skipped; run it again after they end.
Sources: args.json (total timesteps, config), the tfevents file name (start time, host), latest.pt (step, iteration,
eval return), and server.json from the first version of train_server.py if present. Status is "finished" if the
checkpoint reached total_timesteps, else "stopped" (a crash and a stop look the same afterwards).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_record  # noqa: E402


def from_server_json(meta):
    code = meta.get("exit_code")
    status = "finished" if code == 0 else "stopped" if meta.get("stop_requested_at") else "failed"
    rec = {k: meta[k] for k in ("pid", "cmd", "started_at", "ended_at") if meta.get(k) is not None}
    rec["status"] = status
    if code not in (None, 0):
        rec["error"] = f"exit {code}"
    return rec


def from_artifacts(run_dir):
    rec = {}
    args = json.loads((run_dir / "args.json").read_text()) if (run_dir / "args.json").exists() else {}
    if args:
        rec["config"] = args.get("config")
        rec["total_timesteps"] = args.get("total_timesteps")
    events = sorted(run_dir.glob("events.out.tfevents.*"))
    if events:
        parts = events[0].name.split(".")   # events.out.tfevents.<unix time>.<host>.<pid>.<n>
        rec["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(int(parts[3])))
        rec["host"] = ".".join(parts[4:-2])
    if (run_dir / "latest.pt").exists():
        import torch
        ckpt = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False)
        rec["step"], rec["iteration"] = ckpt.get("global_step"), ckpt.get("iteration")
        rec["eval_return"] = ckpt.get("eval_return")
    batch = args.get("num_envs", 0) * args.get("num_steps", 0)
    if batch and rec.get("total_timesteps"):
        rec["iterations"] = rec["total_timesteps"] // batch
    done = rec.get("step") is not None and rec.get("total_timesteps") and rec["step"] >= rec["total_timesteps"] - batch
    rec["status"] = "finished" if done else "stopped"
    return rec


def create_only(run_dir, record):
    """Write run.json only if it does not exist (os.link fails instead of replacing)."""
    tmp = run_dir / f".run.json.backfill.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(record, indent=2))
    try:
        os.link(tmp, run_dir / run_record.RUN_JSON)
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-dir", default=str(Path(__file__).resolve().parent.parent / "runs"))
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    live = run_record.training_processes()
    for run_dir in sorted(d for d in Path(a.runs_dir).iterdir() if d.is_dir()):
        name = run_dir.name
        if (run_dir / run_record.RUN_JSON).exists():
            print(f"skip   {name}: already has run.json")
            continue
        old = json.loads((run_dir / "server.json").read_text()) if (run_dir / "server.json").exists() else None
        if name in live or (old and old.get("exit_code") is None and run_record.pid_alive(old.get("pid"), name)):
            print(f"skip   {name}: still running, run this again after it ends")
            continue
        record = from_server_json(old) if old else from_artifacts(run_dir)
        record = {"run_name": name, **record, "backfilled": True}
        summary = ", ".join(f"{k} {record.get(k)}" for k in ("status", "started_at", "step", "eval_return"))
        if a.dry_run:
            print(f"would  {name}: {summary}")
        elif create_only(run_dir, record):
            print(f"wrote  {name}: {summary}")
        else:
            print(f"skip   {name}: run.json appeared meanwhile")


if __name__ == "__main__":
    main()
