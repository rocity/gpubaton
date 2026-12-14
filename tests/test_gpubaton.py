"""Real processes against a queue in a temp folder. No GPU needed: jobs ask for no VRAM, or nvidia-smi is faked."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import gpubaton as gb

SRC = Path(gb.__file__)
JOB = ("import sys,time; n,s=sys.argv[1:]; print('start',n,time.time(),flush=True); time.sleep(float(s)); "
       "print('end',n,time.time(),flush=True)")


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k in list(os.environ):
        if k.startswith("GPUBATON_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("GPUBATON_DIR", str(tmp_path / "q"))
    monkeypatch.setenv("GPUBATON_POLL_S", "0.1")
    monkeypatch.setenv("GPUBATON_SIDE_MARGIN_MB", "0")
    monkeypatch.setattr(gb, "POLL_S", 0.05)
    return tmp_path


def cli(*args, **kw):
    return subprocess.run([sys.executable, str(SRC), *args], capture_output=True, text=True, timeout=60, **kw)


def start(name, *options, hold=1.0):
    return subprocess.Popen([sys.executable, str(SRC), "run", "--name", name, *options, "--",
                             sys.executable, "-c", JOB, name, str(hold)],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)


def spans(*procs):
    out = {}
    for p in procs:
        for line in p.communicate(timeout=60)[0].splitlines():
            kind, name, t = line.split()
            out.setdefault(name, {})[kind] = float(t)
    return out


def until(fn, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if v := fn():
            return v
        time.sleep(0.05)
    raise AssertionError("timed out")


def running(name, device=0):
    q = gb.Queue(device)
    return until(lambda: (c := q.running()) and c["state"] == "running" and c["name"] == name)


def queued(*names):
    q = gb.Queue()
    return until(lambda: {t["name"] for t in q.waiting()} == set(names))


# ---------------------------------------------------------------- order
def test_jobs_never_overlap_and_urgent_ones_go_first(env):
    a = start("A", hold=2)
    running("A")
    b = start("B", hold=.3)
    queued("B")
    u = start("U", "--priority", "1", hold=.3)
    s = spans(a, b, u)
    order = sorted(s, key=lambda k: s[k]["start"])
    assert order == ["A", "U", "B"]
    assert all(s[x]["end"] <= s[y]["start"] for x, y in zip(order, order[1:], strict=False))


def test_many_at_once_never_overlap(env):
    s = spans(*[start(f"J{i}", hold=.1) for i in range(8)])
    order = sorted(s.values(), key=lambda x: x["start"])
    assert len(order) == 8
    assert all(x["end"] <= y["start"] for x, y in zip(order, order[1:], strict=False))


def test_same_model_runs_back_to_back(env):
    a = start("A", "--model", "flux", hold=2)
    running("A")
    b = start("B", "--model", "sdxl", hold=.2)
    queued("B")
    c = start("C", "--model", "flux", hold=.2)
    s = spans(a, b, c)
    assert sorted(s, key=lambda k: s[k]["start"]) == ["A", "C", "B"]


def test_model_affinity_never_starves_the_head_or_beats_priority(env):
    q, now = gb.Queue(), time.time()
    gb._write(q.last_model, {"model": "flux"})
    head = {"name": "head", "priority": 5, "created": now - 60, "model": ""}
    warm = {"name": "warm", "priority": 5, "created": now - 10, "model": "flux"}
    assert q.next_ticket([head, warm])["name"] == "warm"
    assert q.next_ticket([{**head, "created": now - 700}, warm])["name"] == "head"
    assert q.next_ticket([head, {**warm, "priority": 6}])["name"] == "head"


def test_two_cards_have_two_queues(env):
    a = start("A", hold=3)
    running("A")
    b = start("B", "--device", "1", hold=.2)
    s = spans(a, b)
    assert s["B"]["end"] < s["A"]["end"]


# ---------------------------------------------------------------- light jobs
def test_light_job_runs_beside_a_sharing_holder_only(env):
    h = start("H", "--share", "1500", hold=3)
    running("H")
    s = spans(h, start("L", "--light", hold=.2))
    assert s["L"]["end"] < s["H"]["end"]
    h = start("H", hold=1.5)
    running("H")
    s = spans(h, start("L", "--light", hold=.2))
    assert s["L"]["start"] >= s["H"]["end"]


# ---------------------------------------------------------------- crashes and leftovers
def test_killed_holder_releases_the_gpu(env):
    p = start("K", hold=60)
    running("K")
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    else:
        p.kill()
    r = cli("run", "--", sys.executable, "-c", "print('ok')")
    assert r.stdout == "ok\n" and r.returncode == 0


def test_tickets_of_dead_and_silent_jobs_are_dropped(env):
    q = gb.Queue()
    dead = subprocess.Popen([sys.executable, "-c", ""])
    dead.wait()
    t = {"priority": 0, "created": 0, "name": "x"}
    gb._write(q.tickets / "dead.json", {**t, "id": "dead", "pid": dead.pid})
    reused = q.tickets / "reused.json"          # its pid belongs to a living process, but nobody touches the ticket
    gb._write(reused, {**t, "id": "reused", "pid": os.getpid()})
    os.utime(reused, (time.time() - 120,) * 2)
    assert q.waiting() == [] and list(q.tickets.iterdir()) == []


def test_state_left_by_a_crash_is_not_a_running_job(env):
    q = gb.Queue()
    gb._write(q.current, {"name": "ghost", "pid": os.getpid(), "state": "running"})
    assert q.running() is None and not q.current.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGTERM to catch")
def test_sigterm_stops_the_command_too(env):
    p = subprocess.Popen([sys.executable, str(SRC), "run", "--", sys.executable, "-c",
                          "import os,time; print(os.getpid(),flush=True); time.sleep(60)"],
                         stdout=subprocess.PIPE, text=True)
    child = int(p.stdout.readline())
    p.send_signal(signal.SIGTERM)
    assert p.wait(20) == 128 + signal.SIGTERM
    until(lambda: not gb._pid_alive(child))


# ---------------------------------------------------------------- VRAM
def fake_gpu(monkeypatch, *free, total=10000):
    seq = list(free)
    monkeypatch.setattr(gb, "gpu", lambda device=0: {
        "total": total, "free": (f := seq.pop(0) if len(seq) > 1 else seq[0]), "used": total - f, "util": 0})


def test_waits_until_the_vram_is_free(env, monkeypatch):
    fake_gpu(monkeypatch, 1000, 1000, 2000, 8000)
    states, save = [], gb.slot._save
    monkeypatch.setattr(gb.slot, "_save", lambda s, state, **kw: (states.append(state), save(s, state, **kw)))
    with gb.slot("big", vram=6000, quiet=True):
        pass
    assert states == ["waiting_vram", "waiting_vram", "running"]


def test_asking_for_more_than_the_card_has_fails_at_once(env, monkeypatch):
    fake_gpu(monkeypatch, 9000)
    with pytest.raises(ValueError, match="10000 MB"):
        gb.slot("huge", vram=20000).__enter__()


def test_cancel_while_waiting_lets_go_of_everything(env, monkeypatch):
    fake_gpu(monkeypatch, 0)
    calls = iter([False, False, True])
    with pytest.raises(gb.Cancelled):
        gb.slot("c", vram=100, quiet=True, cancelled=lambda: next(calls)).__enter__()
    q = gb.Queue()
    assert q.running() is None and q.waiting() == []
    with gb.slot("next"):
        pass


# ---------------------------------------------------------------- the block
def test_nested_slots_and_child_processes_pass_through(env):
    with gb.slot("outer"):
        with gb.slot("inner") as inner:
            assert inner.passthrough
        r = cli("run", "--", sys.executable, "-c", "print(42)")
        assert r.stdout == "42\n"
        assert os.environ["GPUBATON_HELD"] == "0"
        with gb.slot("other card", device=1) as other:
            assert not other.passthrough and os.environ["GPUBATON_HELD"] == "0,1"
    assert "GPUBATON_HELD" not in os.environ


def test_log_records_errors(env):
    with pytest.raises(RuntimeError):
        with gb.slot("bad"):
            raise RuntimeError("boom")
    end = json.loads(gb.Queue().events.read_text().splitlines()[-1])
    assert end["ok"] is False and end["error"] == "RuntimeError: boom"


# ---------------------------------------------------------------- command line
def test_exit_code_comes_through_and_is_logged_as_a_failure(env):
    assert cli("run", "--name", "bad", "--", sys.executable, "-c", "raise SystemExit(3)").returncode == 3
    end = json.loads(gb.Queue().events.read_text().splitlines()[-1])
    assert end["ok"] is False and end["error"] == "exit code 3"


def test_output_comes_through_unchanged(env):
    code = r"import sys; sys.stdout.reconfigure(newline=''); sys.stdout.write('10%\r20%\rdone ◆\n')"
    r = subprocess.run([sys.executable, str(SRC), "run", "--", sys.executable, "-c", code], capture_output=True,
                       timeout=60, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert r.stdout.replace(b"\r\n", b"\n").decode() == "10%\r20%\rdone ◆\n"


def test_unknown_command_fails_before_the_wait(env):
    r = cli("run", "--", "no-such-program-anywhere")
    assert r.returncode == 1 and "not found" in r.stderr and not (env / "q").exists()


def test_status(env):
    assert "running: nothing" in cli("status").stdout
    p = start("A", "--expect", "90", hold=2)
    running("A")
    b = start("B", hold=.1)
    queued("B")
    out = cli("status").stdout
    assert "running: A" in out and "of about 1m30s" in out and "queued: B" in out
    st = json.loads(cli("status", "--json").stdout)
    assert st["running"]["name"] == "A" and st["queued"][0]["name"] == "B"
    spans(p, b)


def test_watch_reports_a_failed_job(env):
    w = subprocess.Popen([sys.executable, str(SRC), "watch"], stdout=subprocess.PIPE, text=True)
    try:
        time.sleep(1)
        cli("run", "--name", "bad", "--", sys.executable, "-c", "raise SystemExit(3)")
        assert "done: bad in 0s, FAILED: exit code 3" in w.stdout.readline()
    finally:
        w.kill()
        w.wait()
