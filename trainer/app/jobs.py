"""Single-heavy-job manager. Jobs run as subprocesses (own process group); state persists in /data/jobs/<id>/.

Stopping the trainer (docker stop, or the launcher stopping the trainer process): the app's shutdown handler calls
shutdown(), which stops a running job's worker process group (SIGTERM, SIGKILL after kill_grace_s) and records the job as
"interrupted" (resumable from its last checkpoint, like after a restart) instead of leaving the workers orphaned. Software
version switches never get here with a job running: they are refused while a job runs (app/software.py), and no job starts
while a switch is prepared or in progress (start_guard)."""
import collections
import copy
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from . import registry, resources
from .progress import Tracker
from .util import now_iso, read_json, write_json_atomic

ACTIVE = {"queued", "preparing", "training", "exporting"}
TERMINAL = {"done", "failed", "cancelled", "interrupted"}
EV = "@@EV "


class Busy(Exception):
    def __init__(self, job_id):
        super().__init__(f"another job is running: {job_id}")
        self.job_id = job_id


class Blocked(Busy):
    """No job may start right now (e.g. a trainer software switch is in progress). A Busy, so every caller answers 409."""

    def __init__(self, msg):
        Exception.__init__(self, msg)
        self.job_id = None


class NotFound(Exception): pass
class BadState(Exception): pass


def default_worker_cmd(job, resume):
    cmd = [sys.executable, "-m", "app.worker", job["type"], job["dir"]]
    return cmd + (["--resume"] if resume else [])


class JobManager:
    def __init__(self, cfg, worker_cmd=None, monitor_interval=1.0):
        self.cfg = cfg
        self.worker_cmd = worker_cmd or default_worker_cmd
        self.lock = threading.RLock()
        self.jobs, self.procs, self.trackers, self.tails = {}, {}, {}, {}
        self.cancelled = set()
        self.before_start = None      # optional callable run before a job process is spawned
        self.start_guard = None       # optional callable -> reason (str) why no job may start now, or None
        self.shutting_down = False
        self.readers = {}
        cfg.ensure()
        self._load()
        self._stop = False
        self._mon = threading.Thread(target=self._monitor, args=(monitor_interval,), daemon=True)
        self._mon.start()

    # ---------- persistence ----------
    def _jdir(self, jid): return self.cfg.jobs / jid

    def _save(self, job):
        write_json_atomic(self._jdir(job["id"]) / "state.json", job)

    def _resumable(self, job):
        return job["type"] == "train" and (self._jdir(job["id"]) / "runs/train/weights/last.pt").exists()

    def _load(self):
        for d in sorted(self.cfg.jobs.iterdir()) if self.cfg.jobs.exists() else []:
            job = read_json(d / "state.json")
            if not job:
                continue
            if job["state"] in ACTIVE:
                job.update(state="interrupted", phase="interrupted (service restarted)",
                           error="The trainer restarted while this job was running.", finished=now_iso())
                job["resumable"] = self._resumable(job)
                self._save(job)
            self.jobs[job["id"]] = job
            self.tails[job["id"]] = collections.deque(job.get("log_tail", []), maxlen=50)

    # ---------- public API ----------
    def active_id(self):
        for j in self.jobs.values():
            if j["state"] in ACTIVE:
                return j["id"]
        return None

    def _guard(self):
        why = self.start_guard() if self.start_guard else None
        if why:
            raise Blocked(f"no job can start now: {why}")
        if self.shutting_down:
            raise Blocked("no job can start now: the trainer is stopping")

    def start(self, jtype, params, extra=None):
        with self.lock:
            a = self.active_id()
            if a:
                raise Busy(a)
            self._guard()
            jid = f"{jtype[:5]}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
            jdir = self._jdir(jid)
            jdir.mkdir(parents=True)
            job = {"id": jid, "type": jtype, "state": "queued", "phase": "queued", "created": now_iso(),
                   "started": None, "finished": None, "params": params, "dir": str(jdir), "error": None,
                   "resumable": False, "progress": Tracker().p, "log_tail": [], "result": None}
            job.update(extra or {})
            self.jobs[jid] = job
            self.tails[jid] = collections.deque(maxlen=50)
            write_json_atomic(jdir / "params.json", params)
            self._spawn(job, resume=False)
            return self.get(jid)

    def resume(self, jid):
        with self.lock:
            job = self.jobs.get(jid)
            if not job:
                raise NotFound(jid)
            a = self.active_id()
            if a:
                raise Busy(a)
            self._guard()
            if job["state"] not in ("interrupted", "failed", "cancelled") or not self._resumable(job):
                raise BadState("job is not resumable (needs a train job with a saved checkpoint in state interrupted/failed/cancelled)")
            self.cancelled.discard(jid)
            job.update(error=None, finished=None, result=None)
            self._spawn(job, resume=True)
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
                out.append({k: j[k] for k in ("id", "type", "state", "phase", "created", "started", "finished", "error", "resumable")}
                           | {"name": j["params"].get("name"), "pct_total": p.get("pct_total"), "epoch": p.get("epoch"),
                              "epochs_total": p.get("epochs_total"), "model_id": j.get("model_id")})
            return out[:limit]

    def close(self):
        self._stop = True

    def shutdown(self, timeout=None):
        """The trainer process is stopping: stop running job workers (whole process group) and record those jobs as
        interrupted. Waits up to kill_grace_s + a few seconds."""
        with self.lock:
            self.shutting_down = True
            running = list(self.procs.items())
        for jid, proc in running:
            if proc.poll() is None:
                print(f"[trainer] stopping: interrupting job {jid} (pid {proc.pid})", flush=True)
                self._kill(proc)
        for jid, _ in running:
            t = self.readers.get(jid)
            if t is not None:
                t.join(timeout=5.0 if timeout is None else timeout)
        self.close()

    # ---------- internals ----------
    def _spawn(self, job, resume):
        jid = job["id"]
        if self.before_start:
            try:
                self.before_start()
            except Exception:
                pass
        env = dict(os.environ)
        t = str(self.cfg.threads)
        env.update(OMP_NUM_THREADS=t, MKL_NUM_THREADS=t, TORCH_THREADS=t, DATA_DIR=str(self.cfg.data),
                   WEIGHTS_DIR=str(self.cfg.weights), PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        cmd = self.worker_cmd(job, resume)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                encoding="utf-8", errors="replace", env=env, start_new_session=True, cwd=str(Path(__file__).resolve().parent.parent))
        self.procs[jid] = proc
        prog = job["progress"] if resume else Tracker().p
        job["progress"] = prog
        self.trackers[jid] = Tracker(prog)
        self.trackers[jid].begin(time.time())
        self.tails[jid].append(f"--- {'resumed' if resume else 'started'} pid {proc.pid} ---")
        job.update(state="preparing", phase="starting worker", started=job["started"] or now_iso(), pid=proc.pid)
        self._save(job)
        t = threading.Thread(target=self._reader, args=(jid, proc), daemon=True)
        self.readers[jid] = t
        t.start()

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
                    if not ("\x1b" in line or "\u2501" in line or "it/s" in line or "s/it" in line):   # drop tqdm bars from the tail
                        with self.lock:
                            self.tails[jid].append(line[:300])
        finally:
            rc = proc.wait()
            log.close()
            self._finish(jid, rc, done_ev)

    def _apply(self, job, tr, ev):
        now, k = time.time(), ev.get("ev")
        p = tr.p
        if k == "state":
            job["state"] = ev["state"]
            job["phase"] = ev.get("phase", job["phase"])
            p["phase"] = job["phase"]
        elif k == "phase":
            job["phase"] = p["phase"] = ev["phase"]
        elif k == "start":
            tr.start(now, ev["epochs"], ev["batches"], ev.get("start_epoch", 1), ev.get("time_hours"),
                     ev.get("patience"), ev.get("train_images"), ev.get("val_images"))
            job["state"] = "training"
        elif k == "epoch_start":
            tr.epoch_start(now, ev["epoch"], ev.get("epochs"))
        elif k == "batch":
            tr.batch(now, ev["epoch"], ev["batch"], ev.get("batches"), ev.get("loss"), ev.get("lr"))
        elif k == "epoch_end":
            tr.epoch_end(now, ev["epoch"], ev.get("epochs"), ev.get("metrics"), ev.get("loss"), ev.get("val_loss"),
                         ev.get("fitness"), ev.get("best_fitness"), ev.get("best_epoch"), ev.get("stop", False), ev.get("lr"))
        elif k == "progress":
            tr.work(now, ev["done"], ev["total"], ev.get("phase"))
            job["phase"] = p["phase"]
            job["state"] = "training"
        elif k == "bench_row":
            p["bench"].append(ev["row"])
        elif k == "bench_progress":
            p["pct_total"] = round(100.0 * ev["done"] / max(ev["total"], 1), 1)
            job["phase"] = p["phase"] = ev.get("phase", "")
            job["state"] = "training"
        elif k == "model":
            job["model_id"] = ev["model_id"]
        elif k == "done":
            job["result"] = ev.get("result")
            return True
        elif k == "error":
            job["error"] = ev.get("message")
        return False

    def _finish(self, jid, rc, done_ev):
        with self.lock:
            job, tr = self.jobs[jid], self.trackers[jid]
            if jid in self.cancelled:
                state, phase = "cancelled", "cancelled by user"
            elif self.shutting_down and not (rc == 0 and done_ev):
                state, phase = "interrupted", "interrupted (trainer stopped)"
                job["error"] = "The trainer stopped while this job was running."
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
            job["resumable"] = state != "done" and self._resumable(job)
            self.procs.pop(jid, None)
            self._save(job)
            if state == "done" and job["type"] == "train":
                registry.prune(self.cfg)

    def _kill(self, proc):
        if os.name != "posix":                       # no process groups (local runs on Windows): the worker itself
            try:
                proc.terminate()
                proc.wait(timeout=self.cfg.kill_grace_s)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                except OSError:
                    pass
            return
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = proc.pid
        for sig, wait in ((signal.SIGTERM, self.cfg.kill_grace_s), (signal.SIGKILL, 2.0)):
            try:
                os.killpg(pgid, sig)
            except (OSError, ProcessLookupError):
                pass
            end = time.time() + wait
            while sig == signal.SIGTERM and time.time() < end and proc.poll() is None:
                time.sleep(0.1)
            if sig == signal.SIGTERM and proc.poll() is not None:
                # leader gone; make sure stragglers (dataloader workers) die too
                time.sleep(0.2)

    def _monitor(self, interval):
        n = 0
        while not self._stop:
            time.sleep(interval)
            with self.lock:
                for jid, proc in list(self.procs.items()):
                    job, tr = self.jobs[jid], self.trackers[jid]
                    try:
                        rss = resources.group_rss_mb(proc.pid)
                        _, cg = resources.cgroup_mem_mb()
                        tr.memory(rss and round(rss), cg and round(cg))
                        job["progress"] = tr.snapshot(time.time())
                        job["log_tail"] = list(self.tails[jid])
                        self._save(job)
                    except Exception:
                        pass
