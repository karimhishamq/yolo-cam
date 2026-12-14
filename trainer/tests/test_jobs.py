import json
import os
import sys
import time
from pathlib import Path

import pytest

from app import jobs
from app.jobs import JobManager, Busy, BadState

FAKE = str(Path(__file__).parent / "fake_worker.py")
# process groups (os.killpg/getpgid), /proc and the `sleep` binary used by fake_worker: Linux (the container) only
linux_only = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX process groups and /proc (runs in the Linux container)")


def cmd(job, resume):
    return [sys.executable, FAKE, job["type"], job["dir"]] + (["--resume"] if resume else [])


def wait_state(jm, jid, states, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        j = jm.get(jid)
        if j["state"] in states:
            return j
        time.sleep(0.1)
    raise AssertionError(f"timeout, state={jm.get(jid)['state']}")


def alive(pid):
    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[1].split()[0] != "Z"
    except (OSError, FileNotFoundError):
        return False


@pytest.fixture
def jm(cfg):
    m = JobManager(cfg, worker_cmd=cmd, monitor_interval=0.2)
    yield m
    m.close()


def test_job_runs_to_done_and_persists(jm, cfg, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "ok")
    j = jm.start("train", {"name": "x"})
    j = wait_state(jm, j["id"], {"done", "failed"})
    assert j["state"] == "done" and j["progress"]["pct_total"] == 100.0
    assert j["progress"]["phase"] == "event glued to bar text"   # events glued after non-newline-terminated output are parsed
    assert len(j["progress"]["history"]) == 2 and j["progress"]["metrics"]["mAP50_box"] == pytest.approx(0.2)
    saved = json.loads((cfg.jobs / j["id"] / "state.json").read_text())
    assert saved["state"] == "done" and (cfg.jobs / j["id"] / "params.json").exists()
    assert jm.list()[0]["id"] == j["id"]


def test_failed_job_reports_error(jm, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "fail")
    j = wait_state(jm, jm.start("train", {})["id"], {"failed", "done"})
    assert j["state"] == "failed" and "code 1" in j["error"]


@linux_only
def test_one_job_at_a_time_and_cancel_kills_process_group(jm, cfg, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "hang")
    j = jm.start("train", {})
    wait_state(jm, j["id"], {"training"})
    with pytest.raises(Busy):
        jm.start("train", {})
    child = int((cfg.jobs / j["id"] / "child.pid").read_text())
    assert alive(child)
    jm.cancel(j["id"])
    j2 = wait_state(jm, j["id"], {"cancelled"}, timeout=15)
    assert j2["state"] == "cancelled"
    time.sleep(0.5)
    assert not alive(child), "grandchild must die with the process group"
    with pytest.raises(BadState):
        jm.cancel(j["id"])


@linux_only
def test_interrupted_detection_on_restart(cfg, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "hang")
    m1 = JobManager(cfg, worker_cmd=cmd, monitor_interval=0.2)
    j = m1.start("train", {})
    wait_state(m1, j["id"], {"training"})
    m1.close()
    # simulate a crash: state.json still says training; new manager must mark it interrupted
    st = json.loads((cfg.jobs / j["id"] / "state.json").read_text())
    st["state"] = "training"
    (cfg.jobs / j["id"] / "state.json").write_text(json.dumps(st))
    m2 = JobManager(cfg, worker_cmd=cmd, monitor_interval=0.2)
    got = m2.get(j["id"])
    assert got["state"] == "interrupted" and got["error"]
    m2.close()
    os.killpg(os.getpgid(m1.procs[j["id"]].pid), 9)


def test_resume_requires_checkpoint(jm, cfg, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "fail")
    j = wait_state(jm, jm.start("train", {})["id"], {"failed"})
    with pytest.raises(BadState):
        jm.resume(j["id"])
    w = cfg.jobs / j["id"] / "runs/train/weights"
    w.mkdir(parents=True)
    (w / "last.pt").write_bytes(b"x")
    monkeypatch.setenv("FAKE_MODE", "ok")
    jm.jobs[j["id"]]["resumable"] = True
    r = jm.resume(j["id"])
    assert r["state"] in ("preparing", "training", "done")
    assert wait_state(jm, j["id"], {"done", "failed"})["state"] == "done"


def test_start_guard_blocks_new_jobs(jm, cfg):
    """While a trainer software switch is prepared / in progress (app/software.py sets start_guard), no job starts."""
    jm.start_guard = lambda: "the trainer software is switching to version V2"
    with pytest.raises(jobs.Blocked) as e:
        jm.start("benchmark", {})
    assert isinstance(e.value, Busy) and "switching to version V2" in str(e.value) and e.value.job_id is None
    assert jm.list() == [] and not list(cfg.jobs.iterdir())
    jm.start_guard = lambda: None
    jm.shutting_down = True
    with pytest.raises(jobs.Blocked):
        jm.start("benchmark", {})


@linux_only
def test_shutdown_interrupts_running_job_and_kills_its_process_group(jm, cfg, monkeypatch):
    """Trainer stopping (docker stop / the launcher stops the app): the job's workers are stopped, not orphaned, and the
    job is recorded as interrupted (resumable like after a restart)."""
    monkeypatch.setenv("FAKE_MODE", "hang")
    j = jm.start("train", {})
    wait_state(jm, j["id"], {"training"})
    child = int((cfg.jobs / j["id"] / "child.pid").read_text())
    assert alive(child)
    jm.shutdown()
    got = jm.get(j["id"])
    assert got["state"] == "interrupted" and "stopped" in got["error"]
    assert json.loads((cfg.jobs / j["id"] / "state.json").read_text())["state"] == "interrupted"
    time.sleep(0.5)
    assert not alive(child), "the worker's process group must be gone"
