"""Item progress / ETA for teaching jobs (select, propagate). Same job.progress keys as the trainer's jobs."""
import copy


def new_progress() -> dict:
    return {"phase": "", "done": 0, "total": 0, "pct_total": 0.0, "elapsed_s": 0.0, "eta_s": None, "rss_mb": None, "peak_rss_mb": 0.0}


class Tracker:
    def __init__(self, p: dict | None = None, alpha: float = 0.3):
        self.p = p if p is not None else new_progress()
        self.alpha = alpha
        self._t0 = None
        self._w_last = None
        self._w_ema = None

    def begin(self, now):
        self._t0 = now

    def work(self, now, done, total, phase=None):
        p = self.p
        if self._t0 is None:
            self._t0 = now
        if phase:
            p["phase"] = phase
        if self._w_last is not None and done > p["done"]:
            dt = (now - self._w_last) / (done - p["done"])
            self._w_ema = dt if self._w_ema is None else self._w_ema + self.alpha * (dt - self._w_ema)
        self._w_last = now
        p["done"], p["total"] = int(done), int(total)

    def memory(self, rss_mb):
        self.p["rss_mb"] = rss_mb
        if rss_mb:
            self.p["peak_rss_mb"] = max(self.p["peak_rss_mb"], rss_mb)

    def snapshot(self, now, running=True) -> dict:
        p = self.p
        if running and self._t0 is not None:
            p["elapsed_s"] = round(now - self._t0, 1)
        if p.get("total"):
            p["pct_total"] = round(min(100.0, 100.0 * p["done"] / p["total"]), 1)
        if running:
            p["eta_s"] = round(max(p["total"] - p["done"], 0) * self._w_ema, 1) if (p.get("total") and self._w_ema) else None
        else:
            p["eta_s"] = 0.0
        return copy.deepcopy(p)

    def finish(self, now, ok: bool):
        self.snapshot(now, running=True)
        self._t0 = None
        if ok:
            self.p["pct_total"] = 100.0
        self.p["eta_s"] = 0.0
