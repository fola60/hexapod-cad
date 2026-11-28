"""Minimal training server: start, monitor and stop sim/train_ppo_mjx.py runs from other devices on the home network.

    python sim/train_server.py            # serves on 0.0.0.0:$TRAIN_SERVER_PORT (default 8800)

No login: only requests from loopback / private / link-local addresses are accepted. One run at a time.
The runs folder is the source of truth: the training script itself keeps runs/<name>/run.json and train.log up to date
(see run_record.py), so runs started from a terminal show up and can be stopped too. Runs are started in their own
session, so they keep going if the server stops or restarts.
"""

import ipaddress
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_record  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SIM = REPO / "sim"
CONFIGS = SIM / "configs"
RUNS = REPO / "runs"
UI = SIM / "train_ui.html"
TRAIN_SCRIPT = "sim/train_ppo_mjx.py"
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
CKPT_RE = re.compile(r"^(?:runs/)?([A-Za-z0-9_-]{1,64})/(best|latest)\.pt$")
STOP_GRACE_S = 30

ALLOWED_NETS = [ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "::1/128", "fe80::/10")]


def is_allowed_addr(host):
    """True if host is a loopback, RFC 1918 private or IPv6 link-local address."""
    try:
        addr = ipaddress.ip_address((host or "").split("%")[0])   # drop an IPv6 zone id like fe80::1%eth0
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return any(addr in net for net in ALLOWED_NETS)


# ---------------------------------------------------------------- train.log parsing

IT_RE = re.compile(r"^it (\d+)/(\d+) step (\d+) sps (\d+) ret(?:100)? (\S+)")
EVAL_RE = re.compile(r"^eval it (\d+): return (\S+) len \S+ fall (\S+)")


def tail_lines(path, n, max_bytes=8 << 20):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, "rb") as f:
        size = f.seek(0, os.SEEK_END)
        f.seek(max(0, size - max_bytes))
        data = f.read()
    lines = data.decode(errors="replace").replace("\r", "\n").splitlines()
    return list(deque(lines, maxlen=n))


def parse_log(path):
    out = {"step": None, "sps": None, "ret": None, "eval_return": None, "fall_rate": None, "curriculum": None,
           "iteration": None, "iterations": None}
    for line in tail_lines(path, 1_000_000):
        if m := IT_RE.match(line):
            out["iteration"], out["iterations"] = int(m[1]), int(m[2])
            out["step"], out["sps"], out["ret"] = int(m[3]), int(m[4]), _num(m[5])
        elif m := EVAL_RE.match(line):
            out["eval_return"], out["fall_rate"] = _num(m[2]), _num(m[3])
        elif line.startswith("curriculum:"):
            out["curriculum"] = line[len("curriculum:"):].strip()
    return out


def _num(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None   # "ret nan" before the first episode ends; JSON has no NaN


# ---------------------------------------------------------------- HTTP API

def create_app():
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
    from pydantic import BaseModel, ConfigDict, Field

    class ExtraArgs(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        init_std: Optional[float] = Field(None, gt=0, le=5)
        num_envs: Optional[int] = Field(None, ge=1, le=65536)
        seed: Optional[int] = Field(None, ge=0, le=2**31 - 1)

    class StartRun(BaseModel):
        model_config = ConfigDict(extra="forbid")
        config: str
        run_name: str
        randomize: bool = False
        total_timesteps: int = Field(200_000_000, ge=1, le=10**11, strict=True)
        init_checkpoint: Optional[str] = None
        extra_args: ExtraArgs = ExtraArgs()

    app = FastAPI(title="hexapod train server", docs_url=None, redoc_url=None, openapi_url=None)
    start_lock = threading.Lock()
    children = []   # Popen objects of runs started here, polled so they get reaped

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.client.host if request.client else None
        if not is_allowed_addr(host):
            return JSONResponse({"detail": "forbidden: only local network addresses"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "forbidden: cross-origin request"}, status_code=403)
        return await call_next(request)

    def run_info(run_dir, live):
        rec = run_record.read(run_dir)
        status = run_record.status(run_dir, rec)
        pid = (rec or {}).get("pid")
        if run_dir.name in live and status != "running":   # e.g. started by older code that writes no run.json
            status, pid = "running", live[run_dir.name]
        log = parse_log(run_dir / "train.log")
        rec = rec or {}
        info = {"name": run_dir.name, "status": status, "pid": pid if status == "running" else None,
                "started_at": rec.get("started_at"), "ended_at": rec.get("ended_at"), "error": rec.get("error"),
                "total_timesteps": rec.get("total_timesteps")}
        for k, v in log.items():   # run.json fills in what the log can't (backfilled runs have no train.log)
            info[k] = v if v is not None else rec.get(k)
        return info

    def all_runs():
        for p in children[:]:
            if p.poll() is not None:
                children.remove(p)
        live = run_record.training_processes()
        dirs = [d for d in RUNS.iterdir() if d.is_dir() and NAME_RE.match(d.name)] if RUNS.exists() else []
        runs = [run_info(d, live) for d in dirs]
        runs.sort(key=lambda r: (r["started_at"] or "", r["name"]), reverse=True)
        return runs, live

    def active_run():
        runs, live = all_runs()
        active = next((r for r in runs if r["status"] == "running"), None)
        if active is None and live:   # a training process writing somewhere other than runs/
            name, pid = next(iter(live.items()))
            active = {"name": name, "status": "running", "pid": pid, "step": None, "sps": None}
        return active

    def run_dir_for(name):
        if not NAME_RE.match(name) or not (RUNS / name).is_dir():
            raise HTTPException(404, "no such run")
        return RUNS / name

    @app.get("/")
    def ui():
        return FileResponse(UI)

    @app.post("/runs", status_code=201)
    def start_run(req: StartRun):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.json", req.config) or req.config.startswith(".") \
                or not (CONFIGS / req.config).is_file():
            raise HTTPException(400, "config must be the name of a file in sim/configs/, e.g. crab_discover.json")
        if not NAME_RE.match(req.run_name):
            raise HTTPException(400, "run_name must match ^[A-Za-z0-9_-]{1,64}$")
        ckpt = None
        if req.init_checkpoint:
            m = CKPT_RE.match(req.init_checkpoint)
            if not m or not (RUNS / m[1] / f"{m[2]}.pt").is_file():
                raise HTTPException(400, "init_checkpoint must be an existing runs/<name>/best.pt or latest.pt")
            ckpt = f"runs/{m[1]}/{m[2]}.pt"

        cmd = [sys.executable, TRAIN_SCRIPT, "--config", f"sim/configs/{req.config}", "--run-name", req.run_name]
        if req.randomize:
            cmd.append("--randomize")
        cmd += ["--total-timesteps", str(req.total_timesteps)]
        if ckpt:
            cmd += ["--init-checkpoint", ckpt, "--no-continue-steps"]
        for key, value in req.extra_args.model_dump(exclude_none=True).items():
            cmd += ["--" + key.replace("_", "-"), str(value)]

        with start_lock:
            if (active := active_run()) is not None:
                raise HTTPException(409, f"run {active['name']} is already running")
            RUNS.mkdir(exist_ok=True)
            run_dir = RUNS / req.run_name
            try:
                run_dir.mkdir()
            except FileExistsError:
                raise HTTPException(409, f"runs/{req.run_name} already exists")
            # output goes straight to train.log, which also catches errors before the script's own logging starts
            with open(run_dir / "train.log", "ab") as log:
                proc = subprocess.Popen(cmd, cwd=REPO, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "PYTHONUNBUFFERED": "1"}, start_new_session=True)
            children.append(proc)
            # the script rewrites this once it is up; until then it marks the run as running (and failed if it dies)
            record = run_record.launch_record(proc.pid, cmd, run_name=req.run_name, config=f"sim/configs/{req.config}",
                                              total_timesteps=req.total_timesteps)
            run_record.write(run_dir, record)
        return {"name": req.run_name, "pid": proc.pid, "cmd": cmd, "started_at": record["started_at"]}

    @app.get("/runs")
    def list_runs():
        return all_runs()[0]

    @app.get("/runs/{name}/log", response_class=PlainTextResponse)
    def run_log(name: str, lines: int = 200):
        lines = max(1, min(lines, 5000))
        return "\n".join(tail_lines(run_dir_for(name) / "train.log", lines)) + "\n"

    @app.post("/runs/{name}/stop")
    def stop_run(name: str):
        run_dir = run_dir_for(name)
        info = next((r for r in all_runs()[0] if r["name"] == name), None)
        pid = info and info["status"] == "running" and info["pid"]
        if not pid or not run_record.pid_alive(pid, name):
            raise HTTPException(409, f"run {name} is not running")
        os.kill(pid, signal.SIGINT)

        def escalate():
            if run_record.pid_alive(pid, name):
                os.kill(pid, signal.SIGTERM)
        threading.Timer(STOP_GRACE_S, escalate).start()
        return {"name": run_dir.name, "pid": pid, "signal": "SIGINT", "sigterm_after_s": STOP_GRACE_S}

    @app.get("/status")
    def status():
        gpus, gpu_error = [], None
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
            if out.returncode != 0:
                gpu_error = out.stderr.strip() or f"nvidia-smi exited {out.returncode}"
            for line in out.stdout.strip().splitlines():
                n, util, used, total, temp = [s.strip() for s in line.split(",")]
                gpus.append({"name": n, "util_pct": _num(util), "mem_used_mib": _num(used),
                             "mem_total_mib": _num(total), "temp_c": _num(temp)})
        except (OSError, subprocess.TimeoutExpired, ValueError) as e:
            gpu_error = f"nvidia-smi unavailable: {e}"
        disk = shutil.disk_usage(REPO)
        return {"gpus": gpus, "gpu_error": gpu_error,
                "disk_free_gb": round(disk.free / 1e9, 1), "disk_total_gb": round(disk.total / 1e9, 1),
                "active_run": active_run(), "configs": sorted(p.name for p in CONFIGS.glob("*.json"))}

    return app


def main():
    import uvicorn
    port = int(os.environ.get("TRAIN_SERVER_PORT", "8800"))
    # proxy_headers=False: the client address is always the direct peer, never X-Forwarded-For
    uvicorn.run(create_app(), host="0.0.0.0", port=port, proxy_headers=False, access_log=False)


if __name__ == "__main__":
    main()
