"""Pure progress / ETA math for training jobs (no torch, no I/O)."""
import copy

LOSS_KEYS = ("box", "seg", "cls", "dfl")


def new_progress() -> dict:
    return {
        "phase": "", "done": 0, "total": 0, "epoch": 0, "epochs_total": 0, "batch": 0, "batches_total": 0,
        "done_batches": 0, "pct_total": 0.0, "it_per_s": None, "sec_per_epoch": None,
        "elapsed_s": 0.0, "eta_s": None, "loss": {}, "val_loss": {}, "metrics": {},
        "best": {"epoch": None, "fitness": None}, "lr": None,
        "rss_mb": None, "cgroup_mb": None, "peak_rss_mb": 0.0, "peak_cgroup_mb": 0.0,
        "time_limit": None,
        "early_stop": {"patience": None, "epochs_without_improvement": 0, "stopped": False, "reason": None},
        "train_images": None, "val_images": None, "history": [], "bench": [],
    }


class Tracker:
    """Applies worker events to a progress dict and derives pct/eta/rates."""

    def __init__(self, p: dict | None = None, alpha: float = 0.3):
        self.p = p if p is not None else new_progress()
        self.alpha = alpha
        self._last_batch_t = None
        self._epoch_t = None
        self._seg_t = None
        self._ema_dt = None
        self._base_elapsed = float(self.p.get("elapsed_s") or 0.0)
        self._ema_epoch = self.p.get("sec_per_epoch")
        self._w_last = None
        self._w_ema = None

    def _ema(self, old, new):
        return new if old is None else old + self.alpha * (new - old)

    # --- events ---
    def start(self, now, epochs, batches, start_epoch=1, time_hours=None, patience=None,
              train_images=None, val_images=None):
        p = self.p
        p.update(epochs_total=int(epochs), batches_total=int(batches), epoch=int(start_epoch), batch=0,
                 done_batches=(int(start_epoch) - 1) * int(batches), train_images=train_images, val_images=val_images)
        p["early_stop"]["patience"] = patience
        p["early_stop"]["stopped"] = False
        p["time_limit"] = {"hours": time_hours, "remaining_s": time_hours * 3600.0} if time_hours else None
        self._seg_t = self._epoch_t = now
        self._last_batch_t = None
        self._base_elapsed = float(p.get("elapsed_s") or 0.0)

    def begin(self, now):
        """Start the elapsed clock (all job types)."""
        self._seg_t = now

    def work(self, now, done, total, phase=None):
        """Generic item-based progress (dataset jobs): done of total items."""
        p = self.p
        if self._seg_t is None:
            self._seg_t = now
        if phase:
            p["phase"] = phase
        if self._w_last is not None and done > p["done"]:
            dt = (now - self._w_last) / (done - p["done"])
            self._w_ema = self._ema(self._w_ema, dt)
        self._w_last = now
        p["done"], p["total"] = int(done), int(total)

    def epoch_start(self, now, epoch, epochs=None):
        self.p["epoch"] = int(epoch)
        self.p["batch"] = 0
        if epochs:
            self.p["epochs_total"] = int(epochs)
        self._epoch_t = now
        self._last_batch_t = None

    def batch(self, now, epoch, batch, batches=None, loss=None, lr=None):
        p = self.p
        if batches:
            p["batches_total"] = int(batches)
        p["epoch"], p["batch"] = int(epoch), int(batch)
        p["done_batches"] = (int(epoch) - 1) * p["batches_total"] + int(batch)
        if self._last_batch_t is not None and batch > 1:
            dt = now - self._last_batch_t
            if dt > 0:
                self._ema_dt = self._ema(self._ema_dt, dt)
                p["it_per_s"] = round(1.0 / self._ema_dt, 3)
        self._last_batch_t = now
        if loss:
            p["loss"] = {k: round(float(v), 5) for k, v in loss.items()}
        if lr is not None:
            p["lr"] = lr

    def epoch_end(self, now, epoch, epochs=None, metrics=None, loss=None, val_loss=None,
                  fitness=None, best_fitness=None, best_epoch=None, stop=False, lr=None):
        p = self.p
        if epochs:
            p["epochs_total"] = int(epochs)
        if self._epoch_t is not None:
            dur = now - self._epoch_t
            if dur > 0:
                self._ema_epoch = self._ema(self._ema_epoch, dur)
                p["sec_per_epoch"] = round(self._ema_epoch, 2)
        self._epoch_t = now
        self._last_batch_t = None
        p["epoch"] = min(int(epoch) + 1, p["epochs_total"] or int(epoch) + 1)   # epoch now in progress
        p["batch"] = 0
        p["done_batches"] = int(epoch) * p["batches_total"]
        if metrics:
            p["metrics"] = metrics
        if loss:
            p["loss"] = {k: round(float(v), 5) for k, v in loss.items()}
        if val_loss:
            p["val_loss"] = {k: round(float(v), 5) for k, v in val_loss.items()}
        if lr is not None:
            p["lr"] = lr
        if best_fitness is not None:
            p["best"] = {"epoch": best_epoch, "fitness": best_fitness}
        es = p["early_stop"]
        if best_epoch:
            es["epochs_without_improvement"] = max(0, int(epoch) - int(best_epoch))
        if stop and int(epoch) < p["epochs_total"]:
            es["stopped"] = True
            es["reason"] = "early_stop_or_time_limit"
        row = {"epoch": int(epoch), "loss": p["loss"], "val_loss": p["val_loss"],
               "metrics": metrics or {}, "fitness": fitness}
        h = p["history"]
        if h and h[-1]["epoch"] >= row["epoch"]:      # resume replays an epoch
            h[:] = [r for r in h if r["epoch"] < row["epoch"]]
        h.append(row)

    def memory(self, rss_mb, cgroup_mb):
        p = self.p
        p["rss_mb"], p["cgroup_mb"] = rss_mb, cgroup_mb
        if rss_mb:
            p["peak_rss_mb"] = max(p["peak_rss_mb"], rss_mb)
        if cgroup_mb:
            p["peak_cgroup_mb"] = max(p["peak_cgroup_mb"], cgroup_mb)

    # --- derived ---
    def snapshot(self, now, running=True) -> dict:
        p = self.p
        if running and self._seg_t is not None:
            p["elapsed_s"] = round(self._base_elapsed + (now - self._seg_t), 1)
        total = p["epochs_total"] * p["batches_total"]
        if total:      # (benchmark jobs set pct_total directly)
            p["pct_total"] = round(min(100.0, 100.0 * p["done_batches"] / total), 2)
        elif p.get("total"):
            p["pct_total"] = round(min(100.0, 100.0 * p["done"] / p["total"]), 1)
        p["eta_s"] = self._eta(now) if running else 0.0
        tl = p.get("time_limit")
        if tl:
            tl["remaining_s"] = round(max(0.0, tl["hours"] * 3600.0 - p["elapsed_s"]), 1)
            if running and p["eta_s"] is not None:
                p["eta_s"] = round(min(p["eta_s"], tl["remaining_s"]), 1)
        return copy.deepcopy(p)

    def _eta(self, now):
        p = self.p
        if not p["epochs_total"] or not p["batches_total"]:
            if p.get("total") and self._w_ema:
                return round(max(p["total"] - p["done"], 0) * self._w_ema, 1)
            return None
        if p["done_batches"] >= p["epochs_total"] * p["batches_total"]:
            return 0.0
        spe = self._ema_epoch
        if spe:
            cur = max(spe - (now - self._epoch_t), 0.0) if self._epoch_t else spe
            return round(cur + max(p["epochs_total"] - p["epoch"], 0) * spe, 1)
        if self._ema_dt:
            remaining = p["epochs_total"] * p["batches_total"] - p["done_batches"]
            return round(remaining * self._ema_dt, 1)
        return None

    def finish(self, now, ok: bool):
        self.snapshot(now, running=True)
        self._seg_t = None
        if ok:
            self.p["pct_total"] = 100.0
        self.p["eta_s"] = 0.0
