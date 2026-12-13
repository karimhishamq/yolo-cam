"""API-side manager of the persistent interactive SAM worker subprocess (lazy start, serialised requests, idle shutdown).
The worker (app.teach.sam_server) is a separate process: SAM never runs in the detector's inference process."""
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import resources
from .util import kill_group


class SamUnavailable(Exception):
    pass


class SamServer:
    def __init__(self, cfg, cmd=None, ready_timeout=180.0):
        self.cfg, self.cmd = cfg, cmd
        self.ready_timeout = ready_timeout
        self.lock = threading.Lock()          # serialises requests + start/stop
        self.proc = None
        self.q = queue.Queue()
        self.last_used = 0.0
        self.started_at = None
        self.cold_start_s = None
        self._seq = 0
        self._stop = False
        threading.Thread(target=self._idle_loop, daemon=True).start()

    # ---- lifecycle ----
    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def _spawn(self):
        env = dict(os.environ)
        t = str(max(2, self.cfg.threads - 2))
        env.update(OMP_NUM_THREADS=t, MKL_NUM_THREADS=t, TORCH_THREADS=t, TEACH_DATA=str(self.cfg.data),
                   WEIGHTS_DIR=str(self.cfg.weights), PYTHONUNBUFFERED="1")
        cmd = self.cmd or [sys.executable, "-m", "app.teach.sam_server"]
        self.q = queue.Queue()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                     bufsize=1, env=env, start_new_session=True,
                                     cwd=str(Path(__file__).resolve().parent.parent.parent))
        threading.Thread(target=self._reader, args=(self.proc, self.q), daemon=True).start()
        t0 = time.time()
        while True:
            try:
                msg = self.q.get(timeout=self.ready_timeout)
            except queue.Empty:
                self._kill()
                raise SamUnavailable("SAM worker did not start in time")
            if msg is None:
                self._kill()
                raise SamUnavailable("SAM worker exited during start")
            if msg.get("ready"):
                break
        self.started_at = time.time()
        self.cold_start_s = round(time.time() - t0, 1)

    @staticmethod
    def _reader(proc, q):
        try:
            for line in proc.stdout:
                try:
                    q.put(json.loads(line))
                except ValueError:
                    pass
        finally:
            q.put(None)

    def _kill(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        kill_group(p)
        try:
            p.wait(timeout=5)
        except Exception:
            pass

    def stop(self):
        """Release the SAM worker (frees its memory). Safe to call anytime; waits for an in-flight request."""
        with self.lock:
            self._kill()

    def close(self):
        self._stop = True
        self.stop()

    def _idle_loop(self):
        while not self._stop:
            time.sleep(min(15.0, max(0.2, self.cfg.sam_idle_s / 4)))
            if self.running() and time.time() - self.last_used > self.cfg.sam_idle_s and self.lock.acquire(blocking=False):
                try:
                    if self.running() and time.time() - self.last_used > self.cfg.sam_idle_s:
                        self._kill()
                finally:
                    self.lock.release()

    # ---- requests ----
    def request(self, payload: dict, timeout=120.0) -> dict:
        with self.lock:
            if not self.running():
                self._spawn()
            self._seq += 1
            rid = self._seq
            try:
                self.proc.stdin.write(json.dumps({**payload, "id": rid}) + "\n")
                self.proc.stdin.flush()
                while True:
                    msg = self.q.get(timeout=timeout)
                    if msg is None:
                        self._kill()
                        raise SamUnavailable("SAM worker died")
                    if msg.get("id") == rid:
                        self.last_used = time.time()
                        return msg
            except (queue.Empty, BrokenPipeError, OSError) as e:
                self._kill()
                raise SamUnavailable(f"SAM worker failed: {type(e).__name__}")

    def status(self):
        r = self.running()
        return {"running": r, "pid": self.proc.pid if r else None,
                "idle_s": round(time.time() - self.last_used, 1) if r else None,
                "rss_mb": round(resources.group_rss_mb(self.proc.pid) or 0) if r else 0,
                "cold_start_s": self.cold_start_s, "idle_timeout_s": self.cfg.sam_idle_s}
