from app import resources


def test_preflight_refuses_when_memory_short(cfg, monkeypatch):
    monkeypatch.setattr(resources, "free_memory_mb", lambda: 1000.0)
    r = resources.preflight(cfg, 640, 16)
    assert not r["ok"] and "exceeds free memory" in r["errors"][0]
    assert resources.preflight(cfg, 640, 16, force=True)["ok"]
    monkeypatch.setattr(resources, "free_memory_mb", lambda: 8000.0)
    ok = resources.preflight(cfg, 480, 8)
    assert ok["ok"] and not ok["warnings"] and ok["measured"] is False


def test_mem_estimate_scales_and_uses_benchmark():
    assert resources.train_mem_estimate_mb(640, 8) > resources.train_mem_estimate_mb(416, 4)
    b = {"rows": [{"imgsz": 640, "batch": 8, "peak_cgroup_mb": 2700}]}
    assert 2600 < resources.train_mem_estimate_mb(640, 8, b) < 2800


def test_available_cpus_never_fails(monkeypatch):
    n = resources.available_cpus()
    assert isinstance(n, int) and n >= 1


def test_threads_default_follows_cpus(monkeypatch):
    from app.config import Config
    monkeypatch.delenv("TORCH_THREADS", raising=False)
    monkeypatch.setattr(resources, "available_cpus", lambda: 3)
    assert Config.from_env().threads == 3
    monkeypatch.setenv("TORCH_THREADS", "")            # compose passes an empty value when unset
    assert Config.from_env().threads == 3
    monkeypatch.setenv("TORCH_THREADS", "12")          # explicit value wins (capped to what is available)
    assert Config.from_env().threads == 3
    monkeypatch.setenv("TORCH_THREADS", "2")
    assert Config.from_env().threads == 2
    monkeypatch.setenv("TORCH_THREADS", "junk")
    assert Config.from_env().threads == 3
