"""Terminal client for sim/train_server.py. Set TRAIN_SERVER_URL, e.g. http://192.168.0.50:8800.

    python sim/train_client.py start crab_discover.json crab_x --randomize [--total-timesteps N]
                                     [--init-checkpoint runs/crab_y/best.pt] [--init-std X] [--num-envs N] [--seed N]
    python sim/train_client.py list
    python sim/train_client.py log crab_x [-n 200] [-f]
    python sim/train_client.py stop crab_x
    python sim/train_client.py status
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

URL = os.environ.get("TRAIN_SERVER_URL", "http://127.0.0.1:8800").rstrip("/")


def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(URL + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            text = r.read().decode()
            return json.loads(text) if r.headers.get_content_type() == "application/json" else text
    except urllib.error.HTTPError as e:
        detail = e.read().decode()
        try:
            detail = json.loads(detail).get("detail", detail)
        except ValueError:
            pass
        sys.exit(f"error {e.code}: {detail}")
    except urllib.error.URLError as e:
        sys.exit(f"cannot reach {URL}: {e.reason}")


def fmt(v, spec=".2f"):
    return "-" if v is None else format(v, spec) if isinstance(v, (int, float)) else str(v)


def main():
    p = argparse.ArgumentParser(description="client for the hexapod training server ($TRAIN_SERVER_URL)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="start a run")
    s.add_argument("config", help="file name in sim/configs/, e.g. crab_discover.json")
    s.add_argument("run_name")
    s.add_argument("--randomize", action="store_true")
    s.add_argument("--total-timesteps", type=int, default=200_000_000)
    s.add_argument("--init-checkpoint", default=None, help="runs/<name>/best.pt or latest.pt")
    s.add_argument("--init-std", type=float)
    s.add_argument("--num-envs", type=int)
    s.add_argument("--seed", type=int)
    sub.add_parser("list", help="list runs")
    lg = sub.add_parser("log", help="show the end of a run's train.log")
    lg.add_argument("run_name")
    lg.add_argument("-n", "--lines", type=int, default=200)
    lg.add_argument("-f", "--follow", action="store_true", help="keep printing new lines")
    st = sub.add_parser("stop", help="stop a run (SIGINT, then SIGTERM after 30 s)")
    st.add_argument("run_name")
    sub.add_parser("status", help="GPU, disk and active run")
    a = p.parse_args()

    if a.cmd == "start":
        extra = {k: v for k, v in (("init_std", a.init_std), ("num_envs", a.num_envs), ("seed", a.seed)) if v is not None}
        r = call("POST", "/runs", {"config": a.config, "run_name": a.run_name, "randomize": a.randomize,
                                   "total_timesteps": a.total_timesteps, "init_checkpoint": a.init_checkpoint,
                                   "extra_args": extra})
        print(f"started {r['name']} (pid {r['pid']})\n  {' '.join(r['cmd'])}")
    elif a.cmd == "list":
        runs = call("GET", "/runs")
        print(f"{'name':<26} {'status':<9} {'step':>11} {'sps':>7} {'ret':>8} {'eval':>8} {'fall':>5}  started")
        for r in runs:
            print(f"{r['name']:<26} {r['status']:<9} {fmt(r['step'], 'd'):>11} {fmt(r['sps'], 'd'):>7} "
                  f"{fmt(r['ret']):>8} {fmt(r['eval_return']):>8} {fmt(r['fall_rate']):>5}  {r['started_at'] or '-'}")
            if r.get("curriculum"):
                print(f"{'':<26} curriculum: {r['curriculum']}")
    elif a.cmd == "log":
        text = call("GET", f"/runs/{a.run_name}/log?lines={a.lines}")
        print(text, end="")
        last = text.rstrip("\n").split("\n")[-1:]
        while a.follow:
            time.sleep(5)
            lines = call("GET", f"/runs/{a.run_name}/log?lines=500").rstrip("\n").split("\n")
            # print what follows the last line we showed (or everything, if it scrolled out of the window)
            idx = next((i for i in range(len(lines) - 1, -1, -1) if lines[i:i + 1] == last), None)
            new = lines[idx + 1:] if idx is not None else lines
            if new:
                print("\n".join(new))
                last = new[-1:]
    elif a.cmd == "stop":
        r = call("POST", f"/runs/{a.run_name}/stop")
        print(f"sent SIGINT to {r['name']} (pid {r['pid']}); SIGTERM follows in {r['sigterm_after_s']} s if still running")
    elif a.cmd == "status":
        s = call("GET", "/status")
        for g in s["gpus"]:
            print(f"gpu   {g['name']}: {fmt(g['util_pct'], '.0f')}% util, {fmt(g['mem_used_mib'], '.0f')}/"
                  f"{fmt(g['mem_total_mib'], '.0f')} MiB, {fmt(g['temp_c'], '.0f')} C")
        if not s["gpus"]:
            print(f"gpu   {s['gpu_error'] or 'none'}")
        print(f"disk  {s['disk_free_gb']} GB free of {s['disk_total_gb']} GB")
        r = s["active_run"]
        print(f"run   {r['name']} step {fmt(r['step'], 'd')} sps {fmt(r['sps'], 'd')}" if r else "run   none active")


if __name__ == "__main__":
    main()
