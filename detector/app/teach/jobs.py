"""Teaching job runner (select / propagate). Ported from the trainer's JobManager, without training specifics.

Jobs run as subprocesses `python -m app.teach.worker <kind> <job_dir>` in their own process group (Linux); events are
JSON lines prefixed with '@@EV ' on stdout. One teaching job at a time; state persists in <teach>/jobs/<id>/state.json;
a detector restart marks a running job `interrupted`. Cancel kills the process group. The detection inference process
never runs these jobs: they are separate processes with their own (torch) threads.
"""
import collections
import copy
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from . import resources
from .progress import Tracker
from .util import kill_group, now_iso, read_json, write_json_atomic

ACTIVE = {"queued", "preparing", "training"}
TERMINAL = {"done", "failed", "cancelled", "interrupted"}
EV = "@@EV "
APP_DIR = Path(__file__).resolve().parent.parent.parent       # detector/ (contains the "app" package)


class Busy(Exception):
    def __init__(self, job_id):
        super().__init__(f"another teaching job is running: {job_id}")
        self.job_id = job_id


class NotFound(Exception):
    pass


class BadState(Exception):
    pass


def default_worker_cmd(job):
    return [sys.executable, "-m", "app.teach.worker", job["type"], job["dir"]]


class JobManager:
    def __init__(self, cfg, worker_cmd=None, monitor_interval=1.0):
        self.cfg = cfg
        self.worker_cmd = worker_cmd or default_worker_cmd
        self.lock = threading.RLock()
        self.jobs, self.procs, self.trackers, self.tails = {}, {}, {}, {}
        self.cancelled = set()
        self.before_start = None          # e.g. release the interactive SAM worker (memory) before a job starts
        cfg.ensure()
        self._load()
        self._stop = False
        self._mon = threading.Thread(target=self._monitor, args=(monitor_interval,), daemon=True)
        self._mon.start()

    def _jdir(self, jid):
        return self.cfg.jobs / jid

    def _save(self, job):
        write_json_atomic(self._jdir(job["id"]) / "state.json", job)

    def _load(self):
        for d in sorted(self.cfg.jobs.iterdir()) if self.cfg.jobs.exists() else []:
            job = read_json(d / "state.json")
            if not job:
                continue
            if job["state"] in ACTIVE:
                job.update(state="interrupted", phase="interrupted (detector restarted)",
                           error="The detector restarted while this job was running.", finished=now_iso())
                self._save(job)
            self.jobs[job["id"]] = job
            self.tails[job["id"]] = collections.deque(job.get("log_tail", []), maxlen=50)

    # ---- public ----
    def active_id(self):
        with self.lock:
            for j in self.jobs.values():
                if j["state"] in ACTIVE:
                    return j["id"]
        return None

    def start(self, jtype, params):
        with self.lock:
            a = self.active_id()
            if a:
                raise Busy(a)
            jid = f"{jtype[:5]}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
            jdir = self._jdir(jid)
            jdir.mkdir(parents=True)
            job = {"id": jid, "type": jtype, "state": "queued", "phase": "queued", "created": now_iso(), "started": None,
                   "finished": None, "params": params, "dir": str(jdir), "error": None, "resumable": False,
                   "progress": Tracker().p, "log_tail": [], "result": None}
            self.jobs[jid] = job
            self.tails[jid] = collections.deque(maxlen=50)
            write_json_atomic(jdir / "params.json", params)
            self._spawn(job)
            return self.get(jid)

    def cancel(self, jid):
        with self.lock:
            job = self.jobs.get(jid)
            if not job:
                raise NotFound(jid)
            proc = self.procs.get(jid)
            if job["state"] not in ACTIVE or proc is None:
                raise BadState("job is not running")
            self.cancelled.add(jid)
            job["phase"] = "cancelling"
            threading.Thread(target=self._kill, args=(proc,), daemon=True).start()
            return self.get(jid)

    def get(self, jid):
        with self.lock:
            job = self.jobs.get(jid)
            if not job:
                raise NotFound(jid)
            j = copy.deepcopy(job)
            tr = self.trackers.get(jid)
            if tr and job["state"] in ACTIVE:
                j["progress"] = tr.snapshot(time.time(), running=True)
            j["log_tail"] = list(self.tails.get(jid, []))
            j.pop("dir", None)
            return j

    def list(self, jtype=None, limit=50):
        with self.lock:
            ids = sorted(self.jobs, key=lambda i: self.jobs[i]["created"], reverse=True)
            out = []
            for i in ids:
                j = self.jobs[i]
                if jtype and j["type"] != jtype:
                    continue
                p = j["progress"]
                out.append({k: j[k] for k in ("id", "type", "state", "phase", "created", "started", "finished", "error")}
                           | {"name": j["params"].get("name"), "pct_total": p.get("pct_total"),
                              "object_id": j["params"].get("object_id"), "session_id": j["params"].get("session_id")})
            return out[:limit]

    def uses(self, oid, sid=None):
        """Id of the running job that works on this object (/session), else None."""
        a = self.active_id()
        if not a:
            return None
        pr = self.jobs[a]["params"]
        if pr.get("object_id") == oid and (not sid or pr.get("session_id") in (None, sid)):
            return a
        return None

    def forget_object(self, oid):
        """Delete the (finished) jobs of an object: their dirs may hold clips/logs of its frames."""
        with self.lock:
            for jid in [j for j, job in self.jobs.items() if job["params"].get("object_id") == oid and job["state"] not in ACTIVE]:
                self.jobs.pop(jid, None)
                self.tails.pop(jid, None)
                self.trackers.pop(jid, None)
                shutil.rmtree(self._jdir(jid), ignore_errors=True)

    def close(self):
        self._stop = True
        with self.lock:
            procs = list(self.procs.values())
        for p in procs:
            kill_group(p)

    # ---- internals ----
    def _spawn(self, job):
        jid = job["id"]
        if self.before_start:
            try:
                self.before_start()
            except Exception:  # noqa: BLE001
                pass
        env = dict(os.environ)
        t = str(self.cfg.threads)
        env.update(OMP_NUM_THREADS=t, MKL_NUM_THREADS=t, TORCH_THREADS=t, TEACH_THREADS=t, TEACH_DATA=str(self.cfg.data),
                   WEIGHTS_DIR=str(self.cfg.weights), PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        proc = subprocess.Popen(self.worker_cmd(job), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                encoding="utf-8", errors="replace", env=env, start_new_session=True, cwd=str(APP_DIR))
        self.procs[jid] = proc
        self.trackers[jid] = Tracker(Tracker().p)
        job["progress"] = self.trackers[jid].p
        self.trackers[jid].begin(time.time())
        self.tails[jid].append(f"--- started pid {proc.pid} ---")
        job.update(state="preparing", phase="starting worker", started=now_iso(), pid=proc.pid)
        self._save(job)
        threading.Thread(target=self._reader, args=(jid, proc), daemon=True).start()

    def _reader(self, jid, proc):
        log = open(self._jdir(jid) / "log.txt", "a", encoding="utf-8", errors="replace")
        job, tr = self.jobs[jid], self.trackers[jid]
        done_ev = False
        try:
            for line in proc.stdout:
                line = line.rstrip()
                at = line.find(EV)
                if at >= 0:
                    try:
                        ev = json.loads(line[at + len(EV):])
                    except ValueError:
                        continue
                    with self.lock:
                        done_ev = self._apply(job, tr, ev) or done_ev
                elif line.strip():
                    log.write(line + "\n")
                    if not ("\x1b" in line or "it/s" in line or "s/it" in line):
                        with self.lock:
                            self.tails[jid].append(line[:300])
        finally:
            rc = proc.wait()
            log.close()
            self._finish(jid, rc, done_ev)

    def _apply(self, job, tr, ev):
        k = ev.get("ev")
        if k == "state":
            job["state"] = ev["state"]
            job["phase"] = tr.p["phase"] = ev.get("phase", job["phase"])
        elif k == "phase":
            job["phase"] = tr.p["phase"] = ev["phase"]
        elif k == "progress":
            tr.work(time.time(), ev["done"], ev["total"], ev.get("phase"))
            job["phase"] = tr.p["phase"]
            job["state"] = "training"           # (same envelope as the trainer: "training" = running)
        elif k == "done":
            job["result"] = ev.get("result")
            return True
        elif k == "error":
            job["error"] = ev.get("message")
        return False

    def _finish(self, jid, rc, done_ev):
        with self.lock:
            job, tr = self.jobs.get(jid), self.trackers.get(jid)
            if job is None or tr is None:
                self.procs.pop(jid, None)
                return
            if jid in self.cancelled:
                state, phase = "cancelled", "cancelled by user"
            elif rc == 0 and done_ev:
                state, phase = "done", "done"
            else:
                state, phase = "failed", "failed"
                if not job.get("error"):
                    tail = " | ".join(list(self.tails[jid])[-3:])
                    job["error"] = ("worker killed (exit %s) - probably out of memory" % rc if rc in (-9, 137)
                                    else f"worker exited with code {rc}: {tail}")
            tr.finish(time.time(), ok=state == "done")
            job["progress"] = tr.p
            job.update(state=state, phase=phase, finished=now_iso(), log_tail=list(self.tails[jid]))
            self.procs.pop(jid, None)
            self._save(job)

    def _kill(self, proc):
        import signal
        kill_group(proc, getattr(signal, "SIGTERM", None))
        end = time.time() + self.cfg.kill_grace_s
        while time.time() < end and proc.poll() is None:
            time.sleep(0.1)
        kill_group(proc)

    def _monitor(self, interval):
        while not self._stop:
            time.sleep(interval)
            with self.lock:
                for jid, proc in list(self.procs.items()):
                    job, tr = self.jobs.get(jid), self.trackers.get(jid)
                    if not job or not tr:
                        continue
                    try:
                        rss = resources.group_rss_mb(proc.pid)
                        tr.memory(rss and round(rss))
                        job["progress"] = tr.snapshot(time.time())
                        job["log_tail"] = list(self.tails[jid])
                        self._save(job)
                    except Exception:  # noqa: BLE001
                        pass
