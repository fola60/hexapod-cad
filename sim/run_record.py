"""runs/<name>/run.json and train.log: what ran, where, when and how it ended, however the run was started.

The training scripts call start() from setup_run and wrap main() in run_main(), so every run writes:
    train.log   everything the script prints (also still shown in the terminal)
    run.json    {"status": "running" | "finished" | "stopped" | "failed", "pid", "host", "boot_id", "cmd",
                 "started_at", "ended_at", "error", ...}
A run that dies without a chance to record its end (SIGKILL, out of memory, power loss) is left at "running" with a
dead pid, which status() reports as "failed". No dependencies beyond the standard library, so the server can import it.
"""

import json
import os
import signal
import socket
import sys
import time
from pathlib import Path

RUN_JSON = "run.json"
_active_dir = None


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def boot_id():
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


def read(run_dir):
    try:
        return json.loads((Path(run_dir) / RUN_JSON).read_text())
    except (OSError, ValueError):
        return None


def write(run_dir, record):
    """Replace run.json atomically, so a reader never sees half a file."""
    tmp = Path(run_dir) / f".{RUN_JSON}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(record, indent=2))
    os.replace(tmp, Path(run_dir) / RUN_JSON)


def update(run_dir, **fields):
    record = read(run_dir) or {}
    record.update(fields)
    write(run_dir, record)


def launch_record(pid, cmd, **fields):
    return {"status": "running", "pid": pid, "host": socket.gethostname(), "boot_id": boot_id(), "cmd": cmd,
            "started_at": now(), **fields}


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


def training_processes(proc_root="/proc"):
    """{run_name: pid} for every live train_ppo*.py process (Linux /proc only), including runs with no run.json."""
    found = {}
    for proc in Path(proc_root).glob("[0-9]*"):
        try:
            args = proc.joinpath("cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        if any(Path(a).name.startswith("train_ppo") and a.endswith(".py") for a in args) and "--run-name" in args:
            i = args.index("--run-name")
            if i + 1 < len(args) and pid_alive(int(proc.name)):
                found[args[i + 1]] = int(proc.name)
    return found


def status(run_dir, record):
    """running / finished / stopped / failed, or unknown for a folder with no run.json or one from another machine."""
    if record is None:
        return "unknown"
    s = record.get("status") or "unknown"
    if s != "running":
        return s
    if record.get("host") != socket.gethostname() or record.get("boot_id") != boot_id():
        return "unknown"   # recorded on another machine, or before a reboot: the pid means nothing here
    return "running" if pid_alive(record.get("pid"), Path(run_dir).name) else "failed"


# ---------------------------------------------------------------- used by the training scripts

class _Tee:
    def __init__(self, stream, log):
        self._stream, self._log = stream, log

    def write(self, s):
        n = self._stream.write(s)
        self._log.write(s)
        return n

    def flush(self):
        self._stream.flush()
        self._log.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _same_file(a, b):
    try:
        sa, sb = os.fstat(a.fileno()), os.fstat(b.fileno())
    except (AttributeError, OSError, ValueError):
        return False
    return (sa.st_dev, sa.st_ino) == (sb.st_dev, sb.st_ino)


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def start(run_dir, args):
    """Copy output to train.log (unless stdout already is that file) and record this process in run.json."""
    global _active_dir
    run_dir = Path(run_dir)
    log = open(run_dir / "train.log", "a", buffering=1)
    if not _same_file(sys.stdout, log):
        sys.stdout = _Tee(sys.stdout, log)
        sys.stderr = _Tee(sys.stderr, log)
    previous = read(run_dir) or {}
    # the server writes run.json just before it starts us: keep its started_at; anything else is an older run's record
    started_at = previous.get("started_at") if previous.get("pid") == os.getpid() else None
    record = launch_record(os.getpid(), [sys.executable, *sys.argv], run_name=run_dir.name, config=str(args.config),
                           total_timesteps=args.total_timesteps)
    record["started_at"] = started_at or record["started_at"]
    write(run_dir, record)
    _active_dir = run_dir
    # treat SIGTERM and a closed terminal like Ctrl-C, so the run is recorded as stopped
    signal.signal(signal.SIGTERM, _raise_interrupt)
    signal.signal(signal.SIGHUP, _raise_interrupt)


def run_main(main):
    """Run main() and record how it ended in run.json (if start() was reached)."""
    try:
        main()
    except KeyboardInterrupt:
        if _active_dir:
            update(_active_dir, status="stopped", ended_at=now())
        print("stopped", file=sys.stderr, flush=True)
        sys.exit(130)
    except SystemExit as e:
        if _active_dir:
            ok = e.code in (None, 0)
            update(_active_dir, status="finished" if ok else "failed", ended_at=now(),
                   **({} if ok else {"error": f"exit {e.code}"}))
        raise
    except BaseException as e:
        if _active_dir:
            update(_active_dir, status="failed", ended_at=now(), error=f"{type(e).__name__}: {e}"[:500])
        raise
    else:
        if _active_dir:
            update(_active_dir, status="finished", ended_at=now())
