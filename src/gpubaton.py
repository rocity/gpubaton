"""One GPU, one job at a time: a queue for a workstation, without a daemon.

    gpubaton run --name "train lora" --vram 9000 -- python train.py      # waits its turn, then runs the command
    gpubaton status
    gpubaton watch                                                       # heartbeat and stall alerts

    import gpubaton
    with gpubaton.slot("render", vram=2500, expect=300) as s:
        ...
        s.note("frame 120/626")

How it works: every waiting job leaves a ticket file. The job at the head of the order takes an OS file lock, waits
until the card has the VRAM it asked for, and runs. The lock goes when its process goes, so a crashed job can't block
the queue. Standard library only, in one file, so any environment can import it (Blender's own Python included).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

__version__ = "0.1.0"

POLL_S = float(os.environ.get("GPUBATON_POLL_S", "1"))
SIDE_MARGIN_MB = int(os.environ.get("GPUBATON_SIDE_MARGIN_MB", "1000"))     # kept free on top of a light job's ask
AFFINITY_MAX_WAIT_S = 600       # once the head of the queue has waited this long, model affinity may not skip it
BEAT_S = 10                     # how often a running job writes its state
STALE_S = 60                    # a ticket nobody has touched for this long is dead, even if its pid was reused
LOG_MAX_BYTES = 1_000_000


def default_dir() -> Path:
    if d := os.environ.get("GPUBATON_DIR"):
        return Path(d)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "gpubaton"
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "gpubaton"


# ------------------------------------------------------------------ the card
def gpu(device: int = 0) -> dict | None:
    """{'used', 'total', 'free' (MB), 'util' (%)} from nvidia-smi, or None when there is no answer."""
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(device), "--format=csv,noheader,nounits",
                              "--query-gpu=memory.used,memory.total,utilization.gpu"],
                             capture_output=True, text=True, timeout=15).stdout
        used, total, util = (int(x) for x in out.strip().splitlines()[0].split(","))
        return {"used": used, "total": total, "free": total - used, "util": util}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def comfy_free(url: str | None = None) -> bool:
    """Ask ComfyUI to unload its models. False when it isn't running or is busy."""
    url = (url or os.environ.get("GPUBATON_COMFY_URL") or "http://127.0.0.1:8188").rstrip("/")
    try:
        with urllib.request.urlopen(f"{url}/queue", timeout=5) as r:
            q = json.load(r)
        if q.get("queue_running") or q.get("queue_pending"):
            return False
        urllib.request.urlopen(urllib.request.Request(
            f"{url}/free", data=b'{"unload_models": true, "free_memory": true}',
            headers={"Content-Type": "application/json"}), timeout=10).close()
        return True
    except (OSError, ValueError):
        return False


# ------------------------------------------------------------------ files
def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":     # os.kill(pid, 0) would terminate the process on Windows
        import ctypes
        k = ctypes.windll.kernel32
        k.OpenProcess.restype = ctypes.c_void_p
        h = k.OpenProcess(0x1000, False, int(pid))      # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code))
        k.CloseHandle(ctypes.c_void_p(h))
        return bool(ok) and code.value == 259           # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:         # someone else's process
        return True
    except OSError:
        return False


def _retry(fn, give_up=True):
    """Windows refuses to replace or delete a file while another process reads it: try again for a few seconds."""
    for k in range(50):
        try:
            return fn()
        except PermissionError:
            if k == 49 and give_up:
                raise
            time.sleep(0.02 + 0.005 * k)


def _read(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write(p: Path, d: dict):
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(d), encoding="utf-8")
    _retry(lambda: os.replace(tmp, p))


def _unlink(p: Path):
    _retry(lambda: p.unlink(missing_ok=True), give_up=False)


class _FileLock:
    def __init__(self, path: Path):
        self.f = open(path, "a+")

    def try_acquire(self) -> bool:
        try:
            if sys.platform == "win32":
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            self.f.close()
            return False

    def release(self):
        try:
            if sys.platform == "win32":
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(), fcntl.LOCK_UN)
        finally:
            self.f.close()


# ------------------------------------------------------------------ the queue
class Queue:
    """The shared state of one card: <dir>/gpu<device>/. Every process that uses the same folder shares the queue."""

    def __init__(self, device: int = 0, dir: str | Path | None = None):
        self.device = int(device)
        self.dir = Path(dir or default_dir()) / f"gpu{self.device}"
        self.tickets = self.dir / "tickets"
        self.lock, self.side_lock = self.dir / "gpu.lock", self.dir / "side.lock"
        self.current, self.side = self.dir / "current.json", self.dir / "side.json"
        self.last_model = self.dir / "last_model.json"
        self.events = self.dir / "events.log"
        self.tickets.mkdir(parents=True, exist_ok=True)

    def log(self, kind: str, **kw):
        try:
            if self.events.exists() and self.events.stat().st_size > LOG_MAX_BYTES:
                os.replace(self.events, self.events.with_suffix(".old.log"))
        except OSError:
            pass                    # another process has it open: next time
        with open(self.events, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "kind": kind, **kw}) + "\n")

    def waiting(self) -> list[dict]:
        """Live tickets, the most urgent first. Tickets of dead processes are dropped."""
        out = []
        for p in self.tickets.glob("*.json"):
            t = _read(p)
            try:
                age = time.time() - p.stat().st_mtime
            except OSError:
                continue
            if t is None:
                continue            # gone, or being written
            if age > STALE_S or not _pid_alive(t["pid"]):
                _unlink(p)
                continue
            out.append(t)
        return sorted(out, key=lambda t: (t["priority"], t["created"], t["id"]))

    def next_ticket(self, order: list[dict]) -> dict | None:
        """Whose turn it is: the head of the order, unless an equally urgent job uses the model that ran last."""
        if not order:
            return None
        head = order[0]
        last = (_read(self.last_model) or {}).get("model")
        if last and time.time() - head["created"] < AFFINITY_MAX_WAIT_S:
            for t in order:
                if t["priority"] == head["priority"] and t.get("model") == last:
                    return t
        return head

    def _held(self, lock: Path, state: Path) -> dict | None:
        """The state of the job that holds a lock. The lock is the truth: if it is free, a state file is a leftover."""
        if not state.exists():
            return None
        lk = _FileLock(lock)
        if lk.try_acquire():
            _unlink(state)
            lk.release()
            return None
        return _read(state)

    def running(self) -> dict | None:
        return self._held(self.lock, self.current)

    def running_light(self) -> dict | None:
        return self._held(self.side_lock, self.side)

    def status(self) -> dict:
        return {"device": self.device, "gpu": gpu(self.device), "running": self.running(),
                "light": self.running_light(), "queued": self.waiting()}


class Cancelled(Exception):
    """`cancelled()` returned True while the job was waiting."""


class slot:
    """Hold the GPU for a block.

    name       shown in status, watch and the log
    vram       MB that must be free before the job starts; 0 starts without looking
    expect     seconds it should take; `watch` flags a job that runs far longer
    priority   lower goes first (default 5); a running job is never interrupted
    model      the model it loads: equally urgent jobs with the same model run back to back
    light      may run beside a job that shares room. One light job at a time
    share      MB a light job may use beside this one
    comfy      the job runs in ComfyUI: unload its models when the job ends
    device     which card, as nvidia-smi numbers them
    cancelled  called while waiting; return True to give up (raises Cancelled)

    Inside the block (and in every process started there) another slot on the same card passes straight through, so
    nested tools don't deadlock. That counts for the whole process: two threads of one process don't queue for each
    other.
    """

    def __init__(self, name: str, vram: int = 0, expect: float | None = None, priority: int = 5, model: str = "",
                 light: bool = False, share: int = 0, comfy: bool = False, device: int = 0,
                 cancelled: Callable[[], bool] | None = None, quiet: bool = False):
        self.name, self.vram, self.expect, self.priority = name, int(vram), expect, int(priority)
        self.model, self.light, self.share, self.comfy = model or "", bool(light), int(share), bool(comfy)
        self.cancelled, self.quiet = cancelled, quiet
        self.q = Queue(device)
        self.error: str | None = None       # set it to log the job as failed without raising
        self.side = self.passthrough = False
        self.started: float | None = None
        self._lock: _FileLock | None = None
        self._stop = threading.Event()
        self._note, self._note_t = "", time.time()

    def note(self, text: str):
        """Progress for status and watch ("frame 120/626"). It also shows that the job is moving."""
        self._note, self._note_t = str(text)[:160], time.time()

    # -------------------------------------------------------------- waiting
    def __enter__(self):
        held = os.environ.get("GPUBATON_HELD", "")
        self.passthrough = str(self.q.device) in held.split(",") or bool(os.environ.get("GPUBATON_OFF"))
        if self.passthrough:
            return self
        g = gpu(self.q.device) if self.vram else None
        if g and self.vram > g["total"]:
            raise ValueError(f"'{self.name}' asks for {self.vram} MB, the card has {g['total']} MB")
        created = time.time()
        try:
            self._wait_turn(created)
            if not self.side:
                self._wait_vram()
        except BaseException:
            self._let_go()
            raise
        self.started = time.time()
        self._outer = held
        os.environ["GPUBATON_HELD"] = f"{held},{self.q.device}".lstrip(",")
        self._save("running")
        if self.model and not self.side:
            _write(self.q.last_model, {"model": self.model, "t": self.started})
        self.q.log("start", name=self.name, pid=os.getpid(), vram=self.vram, expect=self.expect, light=self.side,
                   waited=round(self.started - created, 1))
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()
        return self

    def _wait_turn(self, created: float):
        ticket = {"id": f"{time.time_ns()}_{os.getpid()}_{threading.get_ident()}", "name": self.name,
                  "pid": os.getpid(), "priority": self.priority, "vram": self.vram, "expect": self.expect,
                  "created": created, "light": self.light, "model": self.model}
        path = self.q.tickets / f"{ticket['id']}.json"
        _write(path, ticket)
        said = 0.0
        try:
            while True:
                self._check_cancelled()
                try:
                    os.utime(path)                  # still here
                except FileNotFoundError:
                    _write(path, ticket)            # dropped as stale while the computer slept
                except OSError:
                    pass
                order = self.q.waiting()
                nxt = self.q.next_ticket(order)
                if nxt and nxt["id"] == ticket["id"]:
                    lk = _FileLock(self.q.lock)
                    if lk.try_acquire():
                        self._lock = lk
                        return
                if self.light and self._fits_beside():
                    self.side = True
                    return
                if time.time() - said > 60:
                    now = (_read(self.q.current) or {}).get("name", "?")
                    ahead = [t["name"] for t in order if t["id"] != ticket["id"]][:3]
                    self._say(f"'{self.name}' is waiting. Running: {now}. Also queued: {', '.join(ahead) or 'nothing'}")
                    said = time.time()
                time.sleep(POLL_S)
        finally:
            _unlink(path)

    def _fits_beside(self) -> bool:
        cur = _read(self.q.current)
        if not cur or cur["state"] != "running" or cur["share"] < max(self.vram, 1):
            return False
        if time.time() - cur["beat"] > STALE_S or not _pid_alive(cur["pid"]):
            return False
        g = gpu(self.q.device)
        if g and g["free"] < self.vram + SIDE_MARGIN_MB:
            return False
        lk = _FileLock(self.q.side_lock)
        if not lk.try_acquire():
            return False
        self._lock = lk
        return True

    def _wait_vram(self):
        """We hold the lock, so nothing else in the queue starts while we wait for the room."""
        since, said, asked = time.time(), 0.0, False
        while self.vram:
            g = gpu(self.q.device)
            if g is None or g["free"] >= self.vram:
                return
            self._save("waiting_vram", free=g["free"], since=since)
            self._check_cancelled()
            if not asked and (self.comfy or os.environ.get("GPUBATON_COMFY_URL")):
                asked = True
                if comfy_free():
                    time.sleep(3)
                    continue
            if time.time() - said > 60:
                self._say(f"'{self.name}' is next, but only {g['free']} of {self.vram} MB is free")
                said = time.time()
            time.sleep(POLL_S)

    def _check_cancelled(self):
        if self.cancelled and self.cancelled():
            raise Cancelled(self.name)

    def _say(self, msg: str):
        if not self.quiet:
            print(f"[gpubaton] {msg}", file=sys.stderr, flush=True)

    # -------------------------------------------------------------- running
    def _save(self, state: str, **kw):
        _write(self.q.side if self.side else self.q.current, {
            "name": self.name, "pid": os.getpid(), "priority": self.priority, "vram": self.vram,
            "expect": self.expect, "state": state, "started": self.started, "beat": time.time(), "note": self._note,
            "note_t": self._note_t, "share": self.share, "model": self.model, **kw})

    def _beat(self):
        while not self._stop.wait(BEAT_S):
            try:
                self._save("running")
            except OSError:
                pass

    def _let_go(self):
        if self._lock:
            _unlink(self.q.side if self.side else self.q.current)
            self._lock.release()
            self._lock = None

    def __exit__(self, et, ev, tb):
        if self.passthrough:
            return False
        self._stop.set()
        self._thread.join()             # a late beat must not write the state back after we let go
        if self._outer:
            os.environ["GPUBATON_HELD"] = self._outer
        else:
            os.environ.pop("GPUBATON_HELD", None)
        try:
            if self.comfy and not self.side:
                nxt = self.q.next_ticket(self.q.waiting())
                if not (self.model and nxt and nxt.get("model") == self.model):     # else keep it warm for the next job
                    comfy_free()
            error = f"{et.__name__}: {ev}"[:200] if et else self.error
            self.q.log("end", name=self.name, pid=os.getpid(), seconds=round(time.time() - self.started, 1),
                       ok=error is None, error=error, light=self.side)
        finally:
            self._let_go()
        return False


# ------------------------------------------------------------------ command line
def _t(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def _status_lines(st: dict) -> list[str]:
    now, g, cur, light = time.time(), st["gpu"], st["running"], st["light"]
    lines = [f"GPU {st['device']}: {g['used'] / 1024:.1f} of {g['total'] / 1024:.1f} GB used, {g['util']}% busy" if g
             else f"GPU {st['device']}: no answer from nvidia-smi"]
    if not cur:
        lines.append("running: nothing")
    elif cur["state"] == "waiting_vram":
        lines.append(f"waiting for VRAM: {cur['name']}, {cur['free']} of {cur['vram']} MB free, "
                     f"{_t(now - cur['since'])}")
    else:
        line = f"running: {cur['name']}, {_t(now - cur['started'])}"
        if cur.get("expect"):
            line += f" of about {_t(cur['expect'])}"
        if cur.get("note"):
            line += f" | {cur['note']} ({_t(now - cur['note_t'])} ago)"
        lines.append(line)
    if light:
        lines.append(f"beside it: {light['name']}, {_t(now - light['started'])}")
    lines.append("queued: " + (", ".join(f"{t['name']} ({_t(now - t['created'])})" for t in st["queued"]) or "nothing"))
    return lines


def _cmd_run(a, cmd: list[str]) -> int:
    if not cmd:
        raise SystemExit("gpubaton run: give the command after --, e.g. gpubaton run --vram 8000 -- python train.py")
    exe = shutil.which(cmd[0])      # checked before the wait, not after; also finds npx.cmd and the like on Windows
    if not exe:
        raise SystemExit(f"gpubaton run: command not found: {cmd[0]}")
    for st in (sys.stdout, sys.stderr):     # the command may print anything; a legacy console must not stop it
        if hasattr(st, "reconfigure"):
            st.reconfigure(errors="replace")

    def stop(signum, _):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)     # so that `kill` also stops the command

    with slot(a.name or Path(cmd[0]).name, vram=a.vram, expect=a.expect, priority=a.priority, model=a.model,
              light=a.light, share=a.share, comfy=a.comfy, device=a.device or 0) as s:
        env = {"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", **os.environ}
        if a.device is not None:            # nvidia-smi and CUDA number the cards differently unless told not to
            env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.device))
        p = subprocess.Popen([os.path.abspath(exe), *cmd[1:]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             env=env)
        try:
            # newline="": progress bars that redraw with \r come through as they are
            for line in io.TextIOWrapper(p.stdout, encoding="utf-8", errors="replace", newline=""):
                sys.stdout.write(line[:-2] + "\n" if line.endswith("\r\n") else line)
                sys.stdout.flush()
                if line.strip():
                    s.note(line.strip())
            code = p.wait()
        except BaseException:
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            raise
        if code:
            s.error = f"exit code {code}"
    return code if code >= 0 else 128 - code


def _cmd_watch(a) -> int:
    """A line when a long job starts or ends, alerts for stalls, and a heartbeat while anything runs or waits."""
    q = Queue(a.device or 0)
    q.events.touch()
    pos, last_hb, alerted, busy_since = q.events.stat().st_size, 0.0, {}, None

    def say(msg):
        print(f"{time.strftime('%H:%M')} {msg}", flush=True)

    def alert(key, msg):
        if time.time() - alerted.get(key, 0) >= 600:
            alerted[key] = time.time()
            say(f"ALERT: {msg}")

    while True:
        if q.events.exists():
            if q.events.stat().st_size < pos:
                pos = 0             # the log was rotated
            with open(q.events, encoding="utf-8") as f:
                f.seek(pos)
                rows = f.readlines()
                pos = f.tell()
            for e in filter(None, map(_parse, rows)):
                if e["kind"] == "start" and (e.get("expect") or 0) >= a.min_job:
                    say(f"start: {e['name']} (waited {_t(e['waited'])})")
                elif e["kind"] == "end" and (e["seconds"] >= a.min_job or not e["ok"]):
                    say(f"done: {e['name']} in {_t(e['seconds'])}" + ("" if e["ok"] else f", FAILED: {e['error']}"))
        st = q.status()
        now, g, cur, waiting = time.time(), st["gpu"], st["running"], st["queued"]
        if cur and cur["state"] == "waiting_vram" and now - cur["since"] > 120:
            alert("vram", f"'{cur['name']}' has waited {_t(now - cur['since'])} for VRAM: {cur['free']} of "
                          f"{cur['vram']} MB free. Something outside the queue holds the GPU")
        elif cur and cur["state"] == "running":
            el = now - cur["started"]
            if cur["expect"] and el > max(cur["expect"] * 1.5, cur["expect"] + 120):
                alert("slow", f"'{cur['name']}' has run {_t(el)}, expected {_t(cur['expect'])}")
            if cur["note"] and now - cur["note_t"] > a.quiet:
                alert("quiet", f"'{cur['name']}' has printed nothing for {_t(now - cur['note_t'])}")
            if now - cur["beat"] > STALE_S:
                alert("beat", f"'{cur['name']}' has stopped reporting for {_t(now - cur['beat'])}")
        if not cur and g and g["used"] > a.foreign:
            busy_since = busy_since or now
            if now - busy_since > 60:
                alert("foreign", f"{g['used']} MB of the GPU is in use with no job running here")
        else:
            busy_since = None
        if (cur or waiting) and now - last_hb >= a.every:
            last_hb = now
            say(" | ".join(_status_lines(st)))
        time.sleep(5)


def _parse(row: str) -> dict | None:
    try:
        return json.loads(row)
    except ValueError:
        return None


def main(argv: list[str] | None = None) -> int:
    argv, cmd = list(sys.argv[1:] if argv is None else argv), []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="gpubaton", description="One GPU, one job at a time: a queue without a daemon.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="op", required=True)
    r = sub.add_parser("run", help="wait for the GPU, then run a command",
                       usage="gpubaton run [options] -- command ...")
    r.add_argument("--name", help="shown in status and watch (default: the command)")
    r.add_argument("--vram", type=int, default=0, metavar="MB", help="wait until this much is free")
    r.add_argument("--expect", type=float, metavar="S", help="seconds it should take; watch flags it far past that")
    r.add_argument("--priority", type=int, default=5, help="lower goes first (default 5)")
    r.add_argument("--model", default="", help="jobs with the same model run back to back")
    r.add_argument("--light", action="store_true", help="may run beside a job that shares room")
    r.add_argument("--share", type=int, default=0, metavar="MB", help="room a light job may use beside this one")
    r.add_argument("--comfy", action="store_true", help="the job runs in ComfyUI: unload its models afterwards")
    s = sub.add_parser("status", help="what runs and what waits")
    s.add_argument("--json", action="store_true")
    w = sub.add_parser("watch", help="heartbeat and stall alerts, one line each")
    w.add_argument("--every", type=float, default=600, metavar="S", help="heartbeat interval (default 600)")
    w.add_argument("--quiet", type=float, default=600, metavar="S", help="flag a job that prints nothing this long")
    w.add_argument("--min-job", type=float, default=60, metavar="S", help="don't announce shorter jobs (default 60)")
    w.add_argument("--foreign", type=int, default=3300, metavar="MB",
                   help="flag this much VRAM in use while nothing runs here (default 3300)")
    for p in (r, s, w):
        p.add_argument("--device", type=int, help="which card, as nvidia-smi numbers them (default 0)")
    a = ap.parse_args(argv)
    try:
        if a.op == "run":
            return _cmd_run(a, cmd)
        if a.op == "watch":
            return _cmd_watch(a)
        st = Queue(a.device or 0).status()
        print(json.dumps(st, indent=2) if a.json else "\n".join(_status_lines(st)))
        return 0
    except ValueError as e:
        raise SystemExit(f"gpubaton: {e}") from None
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
