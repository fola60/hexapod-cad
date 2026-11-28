"""Minimal training server: start, monitor and stop sim/train_ppo_mjx.py runs from other devices on the home network.

    python sim/train_server.py            # serves on 0.0.0.0:$TRAIN_SERVER_PORT (default 8800)

No login: only requests from loopback / private / link-local addresses are accepted. One run at a time.
Each run is launched through a small supervisor process (this file with --supervise) in its own session, so it keeps
going if the server stops, and the supervisor records the exit code in runs/<name>/server.json when training ends.
"""

import fcntl
import ipaddress
import json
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


# ---------------------------------------------------------------- run metadata (runs/<name>/server.json)

def update_meta(run_dir, **fields):
    """Merge fields into server.json under an exclusive lock (the server and the supervisor both write it)."""
    path = Path(run_dir) / "server.json"
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        text = f.read()
        meta = json.loads(text) if text.strip() else {}
        meta.update(fields)
        f.seek(0)
        f.truncate()
        f.write(json.dumps(meta, indent=2))
        f.flush()
    return meta


def read_meta(run_dir):
    path = Path(run_dir) / "server.json"
    if not path.exists():
        return None
    with open(path) as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        text = f.read()
    return json.loads(text) if text.strip() else {}


def pid_alive(pid, run_name=None):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    proc = Path(f"/proc/{pid}")
    if proc.exists():   # Linux: ignore zombies and pids reused by another program
        try:
            if proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return False
            if run_name and run_name not in proc.joinpath("cmdline").read_bytes().decode(errors="replace"):
                return False
        except (OSError, IndexError):
            return False
    return True


def run_status(name, meta, log):
    if meta is None:
        return "unknown"   # a folder not started by this server
    # the supervisor outlives training only by the moment it takes to record the exit code
    if pid_alive(meta.get("pid"), name) or pid_alive(meta.get("supervisor_pid"), name):
        return "running"
    code = meta.get("exit_code")
    if code == 0:
        return "finished"
    if meta.get("stop_requested_at"):
        return "stopped"
    if code is None and log.get("eval_it") and log.get("eval_it") == log.get("iterations"):
        return "finished"   # supervisor was killed, but the log shows the final eval
    return "failed"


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
    out = {"step": None, "sps": None, "ret": None, "eval_return": None, "fall_rate": None, "curriculum": None}
    for line in tail_lines(path, 1_000_000):
        if m := IT_RE.match(line):
            out["iteration"], out["iterations"] = int(m[1]), int(m[2])
            out["step"], out["sps"], out["ret"] = int(m[3]), int(m[4]), _num(m[5])
        elif m := EVAL_RE.match(line):
            out["eval_it"], out["eval_return"], out["fall_rate"] = int(m[1]), _num(m[2]), _num(m[3])
        elif line.startswith("curriculum:"):
            out["curriculum"] = line[len("curriculum:"):].strip()
    return out


def _num(s):
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None   # "ret nan" before the first episode ends; JSON has no NaN


# ---------------------------------------------------------------- supervisor (python sim/train_server.py --supervise ...)

def supervise(run_dir, cmd):
    """Run cmd with output to train.log, record its pid, then its exit code, in server.json."""
    run_dir = Path(run_dir)
    with open(run_dir / "train.log", "ab") as log:
        child = subprocess.Popen(cmd, cwd=REPO, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "PYTHONUNBUFFERED": "1"})
    update_meta(run_dir, pid=child.pid)
    # signals are meant for the training process (it is signalled directly); the supervisor only waits for it
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    code = child.wait()
    update_meta(run_dir, exit_code=code, ended_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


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
    children = []   # supervisor Popen objects, polled so they get reaped

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.client.host if request.client else None
        if not is_allowed_addr(host):
            return JSONResponse({"detail": "forbidden: only local network addresses"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "forbidden: cross-origin request"}, status_code=403)
        return await call_next(request)

    def run_info(run_dir):
        meta = read_meta(run_dir)
        log = parse_log(run_dir / "train.log")
        return {"name": run_dir.name, "status": run_status(run_dir.name, meta, log),
                "started_at": (meta or {}).get("started_at"), "exit_code": (meta or {}).get("exit_code"),
                **{k: log[k] for k in ("step", "sps", "ret", "eval_return", "fall_rate", "curriculum")},
                "iteration": log.get("iteration"), "iterations": log.get("iterations")}

    def all_runs():
        for p in children[:]:
            if p.poll() is not None:
                children.remove(p)
        dirs = [d for d in RUNS.iterdir() if d.is_dir() and NAME_RE.match(d.name)] if RUNS.exists() else []
        runs = [run_info(d) for d in dirs]
        runs.sort(key=lambda r: (r["started_at"] or "", r["name"]), reverse=True)
        return runs

    def active_run():
        return next((r for r in all_runs() if r["status"] == "running"), None)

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
            started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            update_meta(run_dir, cmd=cmd, started_at=started_at)
            with open(run_dir / "supervisor.err", "ab") as err:
                sup = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--supervise", str(run_dir), "--", *cmd],
                    cwd=REPO, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, start_new_session=True)
            children.append(sup)
            update_meta(run_dir, supervisor_pid=sup.pid)
            deadline = time.time() + 10
            while (meta := read_meta(run_dir)).get("pid") is None and sup.poll() is None and time.time() < deadline:
                time.sleep(0.05)
        if meta.get("pid") is None:
            raise HTTPException(500, f"training process did not start; see runs/{req.run_name}/supervisor.err")
        return {"name": req.run_name, "pid": meta["pid"], "cmd": cmd, "started_at": started_at}

    @app.get("/runs")
    def list_runs():
        return all_runs()

    @app.get("/runs/{name}/log", response_class=PlainTextResponse)
    def run_log(name: str, lines: int = 200):
        lines = max(1, min(lines, 5000))
        return "\n".join(tail_lines(run_dir_for(name) / "train.log", lines)) + "\n"

    @app.post("/runs/{name}/stop")
    def stop_run(name: str):
        run_dir = run_dir_for(name)
        meta = read_meta(run_dir) or {}
        pid = meta.get("pid")
        if not pid_alive(pid, name):
            raise HTTPException(409, f"run {name} is not running")
        update_meta(run_dir, stop_requested_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        os.kill(pid, signal.SIGINT)

        def escalate():
            if pid_alive(pid, name):
                os.kill(pid, signal.SIGTERM)
        threading.Timer(STOP_GRACE_S, escalate).start()
        return {"name": name, "pid": pid, "signal": "SIGINT", "sigterm_after_s": STOP_GRACE_S}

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
    if len(sys.argv) > 3 and sys.argv[1] == "--supervise" and sys.argv[3] == "--":
        return supervise(sys.argv[2], sys.argv[4:])
    import uvicorn
    port = int(os.environ.get("TRAIN_SERVER_PORT", "8800"))
    # proxy_headers=False: the client address is always the direct peer, never X-Forwarded-For
    uvicorn.run(create_app(), host="0.0.0.0", port=port, proxy_headers=False, access_log=False)


if __name__ == "__main__":
    main()
