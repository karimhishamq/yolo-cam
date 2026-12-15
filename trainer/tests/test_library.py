"""Background photo library (V6): index + states, pre-filter heuristics, fetch job body with a fake transport / fake
person detector, REST API, use in the dataset build. No network, no torch."""
import json
import random
import sys
import threading
import urllib.parse
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from imgs import frame, jpeg
from app import dsbuild, libfetch
from app import library as L
from app.main import create_app
from app.util import read_json
from test_augment import make_object

FAKE = str(Path(__file__).parent / "fake_worker.py")


# ---------------- synthetic "photos" ----------------
def photo(seed, w=800, h=600):
    """Colourful, textured, photo-like image (passes the graphic heuristics)."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (h // 40 + 2, w // 40 + 2, 3)).astype(np.uint8)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    img += rng.normal(0, 9, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def graphic(w=800, h=600):
    img = np.full((h, w, 3), (240, 240, 240), np.uint8)
    cv2.rectangle(img, (50, 50), (400, 300), (30, 90, 200), -1)
    cv2.rectangle(img, (420, 320), (760, 560), (40, 160, 40), -1)
    return img


def text_page(w=800, h=600):
    img = np.full((h, w, 3), (250, 247, 240), np.uint8)
    rng = np.random.default_rng(0)
    for y in range(30, h - 10, 22):
        words = "".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz   ")) for _ in range(60))
        cv2.putText(img, words, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    img = (img.astype(np.float32) + np.random.default_rng(1).normal(0, 2, img.shape)).clip(0, 255).astype(np.uint8)
    return img


def rec(pid, state="pending", **kw):
    return {"id": pid, "state": state, "reason": None, "note": None, "added": kw.pop("added", "2026-12-15T10:00:00Z"),
            "hash": kw.pop("hash", f"{random.getrandbits(64):016x}"), "coco": kw.pop("coco", []), "checked": True, **kw}


def put(lib, pid, state="pending", img=None, **kw):
    img = photo(int(pid[:6], 16) % 1000) if img is None else img
    small = L.downscale(img)
    lib.add([{"record": rec(pid, state, **kw), "photo": L.encode_jpeg(small), "thumb": L.encode_jpeg(L.downscale(small, 240))}])


def pid(n):
    return f"{n:016x}"


# ---------------- index / states ----------------
def test_states_review_and_reject_deletes_files(tmp_path):
    lib = L.Library(tmp_path)
    for i in range(1, 5):
        put(lib, pid(i))
    put(lib, pid(9), "filtered", reason="person (confidence 0.80)")
    assert lib.counts() == {"pending": 4, "approved": 0, "rejected": 0, "filtered": 1, "unchecked": 0}
    r = lib.review([pid(1), pid(2), pid(2), pid(77)], "approved")
    assert r["changed"] == [pid(1), pid(2)] and r["missing"] == [pid(77)]
    assert lib.review([pid(3), pid(9)], "rejected")["changed"] == [pid(3), pid(9)]
    assert not lib.photo_path(pid(3)).exists() and not lib.thumb_path(pid(3)).exists()
    assert lib.photo_path(pid(1)).exists()
    ix = lib.index()["photos"]
    assert ix[pid(3)]["state"] == "rejected" and ix[pid(3)]["hash"]            # hash kept: never fetched again
    assert lib.review([pid(3)], "approved")["skipped"] == [pid(3)]              # files gone: cannot come back
    lib.review([pid(1)], "pending")
    c = lib.counts()
    assert (c["pending"], c["approved"], c["rejected"], c["filtered"]) == (2, 1, 2, 0)
    with pytest.raises(L.LibraryError):
        lib.review([pid(1)], "filtered")
    # paging + state filter; "all" hides rejected (no picture left)
    lst = lib.list(None, 0, 2)
    assert lst["total"] == 3 and lst["pages"] == 2 and len(lst["photos"]) == 2
    assert lib.list("rejected")["total"] == 2 and lib.list("approved")["photos"][0]["id"] == pid(2)
    assert lib.list("pending", page=99, per_page=1)["page"] == 1                 # clamped to the last page


def test_reject_filtered_and_orphans(tmp_path):
    lib = L.Library(tmp_path)
    put(lib, pid(1), "filtered", reason="black and white")
    put(lib, pid(2), "filtered", reason="duplicate")
    put(lib, pid(3))
    assert lib.reject_filtered() == 2 and lib.counts()["filtered"] == 0
    (lib.photos / f"{pid(50)}.jpg").write_bytes(b"x")                          # worker killed before the index update
    assert lib.cleanup_orphans() == 1 and lib.photo_path(pid(3)).exists()


def test_index_lock_is_safe_across_writers(tmp_path):
    a, b = L.Library(tmp_path), L.Library(tmp_path)                            # two processes' views of one index
    put(a, pid(1))

    def adder(lib, base):
        for i in range(15):
            lib.add([], seen=[pid(base + i)])
    ts = [threading.Thread(target=adder, args=(x, n)) for x, n in ((a, 100), (b, 200))]
    [t.start() for t in ts]
    b.review([pid(1)], "approved")
    [t.join() for t in ts]
    d = read_json(tmp_path / "library" / "index.json")
    assert len(d["seen"]) == 30 and d["photos"][pid(1)]["state"] == "approved"
    assert not (tmp_path / "library" / ".lock").exists()


def test_stale_lock_is_broken(tmp_path):
    lib = L.Library(tmp_path, lock_timeout=2, stale_lock_s=0.0)
    lib.root.mkdir(parents=True)
    (lib.root / ".lock").write_text("")
    put(lib, pid(1))
    assert lib.counts()["pending"] == 1


# ---------------- pre-filter heuristics ----------------
def test_graphic_heuristics():
    for s in range(3):
        assert L.graphic_reason(L.downscale(photo(s))) is None
    assert "flat" in L.graphic_reason(graphic()) or "colours" in L.graphic_reason(graphic())
    assert L.graphic_reason(cv2.cvtColor(cv2.cvtColor(photo(4), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)) == "black and white"
    tp = L.graphic_reason(text_page())
    assert tp is not None and ("text" in tp or "flat" in tp or "colours" in tp or "black" in tp)


def test_shape_hash_and_duplicates():
    assert L.shape_reason(800, 600) is None
    assert L.shape_reason(500, 300).startswith("too small") and L.shape_reason(1400, 600).startswith("extreme")
    a, b = photo(1), photo(2)
    ha, hb = L.ahash(a), L.ahash(b)
    near = L.ahash(cv2.resize(cv2.GaussianBlur(a, (0, 0), 1.5), (640, 480)))
    assert L.hamming(ha, near) <= L.DUP_BITS and L.hamming(ha, hb) > L.DUP_BITS
    assert L.near_duplicate(near, [hb, ha]) and not L.near_duplicate(hb, [ha]) and not L.near_duplicate(ha, [])


def test_similar_labels_synonyms():
    S = L.similar_labels
    assert S(["cup", "chair"], ["Mug"]) == ["cup"] and S(["cup"], ["coffee mug2"]) == ["cup"]
    assert S(["cell phone"], ["Phone"]) == ["cell phone"] and S(["mouse"], ["mouse"]) == ["mouse"]
    assert S(["book"], ["notebook"]) == ["book"] and S(["keyboard", "tv"], ["Keyboard"]) == ["keyboard"]
    assert S(["scissors"], ["SCISSORS"]) == ["scissors"] and S(["bottle"], ["water_bottle"]) == ["bottle"]
    assert S(["cup", "chair", "potted plant"], ["pen", "stapler"]) == [] and S([], ["cup"]) == []


def test_person_verdict():
    v = libfetch.person_verdict
    assert v([("person", 0.5, 0.01)])[0] and v([("person", 0.2, 0.2)])[0]
    p, pc, labels = v([("person", 0.2, 0.01), ("cup", 0.6, 0.02), ("cup", 0.4, 0.01), ("chair", 0.2, 0.1)])
    assert not p and pc == 0.2 and labels == ["cup"]


# ---------------- fetch job body (fake transport + fake person detector) ----------------
class FakeNet:
    """datasets-server + Flickr stand-in. Photo behaviour by photo number (row offset + index)."""
    def __init__(self, n_rows=400, kinds=None):
        self.n_rows, self.kinds, self.calls = n_rows, kinds or {}, []

    def kind(self, n):
        return self.kinds.get(n, "ok")

    def get(self, url, max_bytes):
        self.calls.append(url)
        u = urllib.parse.urlsplit(url)
        q = dict(urllib.parse.parse_qsl(u.query))
        if u.netloc == "datasets-server.huggingface.co":
            assert q["dataset"] == "madebyollin/megalith-10m"
            if u.path == "/info":
                return libfetch.Resp(200, json.dumps({"dataset_info": {"default": {"splits": {"megalith": {"num_examples": self.n_rows}}}}}).encode(), url)
            off, ln = int(q["offset"]), int(q["length"])
            assert q["split"] == "megalith" and ln <= 100
            rows = [{"row_idx": i, "row": {"url": f"https://farm1.staticflickr.com/1/{i}_a.jpg", "url_highres": f"https://farm1.staticflickr.com/1/{i}_a_b.jpg",
                                           "url_source": f"https://www.flickr.com/photos/x/{i}"}} for i in range(off, min(off + ln, self.n_rows))]
            return libfetch.Resp(200, json.dumps({"rows": rows, "num_rows_total": self.n_rows}).encode(), url)
        assert u.netloc.endswith("staticflickr.com")
        n = int(u.path.rsplit("/", 1)[1].split("_")[0])
        k = self.kind(n)
        if k == "net":
            raise libfetch.TransportError("timed out")
        if k == "big":
            raise libfetch.TooLarge("20000000 bytes")
        if k == "404":
            return libfetch.Resp(404, b"", url)
        if k == "html":
            return libfetch.Resp(200, b"<html>" + b"x" * 500, url)
        if k == "gone":
            return libfetch.Resp(200, jpeg(photo(n)), "https://s.yimg.com/pw/images/en-us/photo_unavailable.png")
        if k == "small":
            return libfetch.Resp(200, jpeg(photo(n, 400, 300)), url)
        if k == "wide":
            return libfetch.Resp(200, jpeg(photo(n, 1500, 500)), url)
        if k == "dup":
            return libfetch.Resp(200, jpeg(cv2.GaussianBlur(photo(1000), (0, 0), 1.2)), url)
        if k == "graphic":
            return libfetch.Resp(200, jpeg(graphic()), url)
        if k == "png":
            ok, b = cv2.imencode(".png", photo(n))
            return libfetch.Resp(200, b.tobytes(), url)
        if k == "orig":
            return libfetch.Resp(200, jpeg(photo(1000)), url)
        return libfetch.Resp(200, jpeg(photo(n)), url)


def fake_detector(persons=(), labels=None):
    """Person / COCO labels by running photo number (order in which photos reach the detector)."""
    n = {"k": 0}

    def detect(imgs):
        res = []
        for _ in imgs:
            k = n["k"]
            n["k"] += 1
            if k in persons:
                res.append([("person", 0.9, 0.2), ("chair", 0.5, 0.1)])
            else:
                res.append([("cup", 0.7, 0.05)] if labels and k in labels else [])
        return res
    return detect


def run(tmp_path, net, count, detector=None, derr=None, seed=0):
    lib = L.Library(tmp_path)
    seen = []
    st = libfetch.run_fetch(lib, count, net, detector, derr, lambda d, t, p: seen.append((d, t, p)),
                            rng=random.Random(seed), page=20, pause=0)
    return lib, st, seen


def test_fetch_adds_pending_photos_and_skips_bad_ones(tmp_path):
    kinds = {0: "orig", 1: "html", 2: "404", 3: "big", 4: "gone", 5: "small", 6: "wide", 7: "dup", 8: "graphic", 9: "png", 10: "net"}
    net = FakeNet(n_rows=20, kinds=kinds)                # one page: rows 0..19 (offset 0 is the only possible offset)
    det = fake_detector(persons={2})
    lib, st, prog = run(tmp_path, net, 8, det)
    ix = lib.index()["photos"]
    assert st["added"] == 8 and lib.counts()["pending"] == 8
    assert st["filtered"] == 2                           # the graphic + one person
    reasons = sorted(r["reason"] for r in ix.values() if r["state"] == "filtered")
    assert any(x.startswith("person") for x in reasons) and any(("flat" in x or "colours" in x) for x in reasons)
    sr = st["skip_reasons"]
    assert sr["not a JPEG/PNG"] == 1 and sr["HTTP 404"] == 1 and sr["too large"] == 1 and sr["unavailable"] == 1
    assert sr["too small"] == 1 and sr["extreme aspect ratio"] == 1 and sr["duplicate"] == 1 and st["download_errors"] == 1
    for r in ix.values():
        assert r["source"] == "megalith-10m" and "CC0" in r["licence"] and r["page"].startswith("https://www.flickr.com/")
        assert r["url"].endswith("_b.jpg") and len(r["hash"]) == 16 and r["checked"]
        im = cv2.imread(str(lib.photo_path(r["id"])))
        assert max(im.shape[:2]) <= 640 and max(cv2.imread(str(lib.thumb_path(r["id"]))).shape[:2]) <= 240
    assert prog[-1][0] == 8 and prog[-1][1] == 8
    # skipped for good (seen) vs transient (network): only the permanent ones are remembered
    seen = set(lib.index()["seen"])
    assert L.photo_id("https://www.flickr.com/photos/x/1") in seen and L.photo_id("https://www.flickr.com/photos/x/10") not in seen
    # 404 on the 1024 px version falls back to the 500 px url
    assert any(c.endswith("/2_a.jpg") for c in net.calls)
    # nothing is ever approved automatically
    assert lib.counts()["approved"] == 0


def test_fetch_again_skips_known_photos_and_rejected_hashes(tmp_path):
    net = FakeNet(n_rows=20)
    lib, st, _ = run(tmp_path, net, 5, fake_detector())
    first = set(lib.index()["photos"])
    lib.review(sorted(first), "rejected")
    net.calls.clear()
    lib2, st2, _ = run(tmp_path, net, 50, fake_detector(), seed=1)
    assert not (set(lib2.index()["photos"]) - first) & first
    assert st2["added"] == 20 - 5
    downloaded = {int(urllib.parse.urlsplit(c).path.rsplit("/", 1)[1].split("_")[0]) for c in net.calls if "staticflickr" in c}
    assert len(downloaded) == 15                          # the 5 known (rejected) photos were not downloaded again


def test_fetch_stops_at_budget(tmp_path):
    net = FakeNet(n_rows=10_000, kinds={n: "html" for n in range(10_000)})
    lib, st, _ = run(tmp_path, net, 3, fake_detector())
    assert st["added"] == 0 and st["candidates"] <= 3 * 4 + 40


def test_person_check_failure_keeps_photos_pending_with_note(tmp_path):
    def broken(imgs):
        raise RuntimeError("predict API changed")
    lib, st, _ = run(tmp_path, FakeNet(n_rows=21), 4, broken)
    ph = list(lib.index()["photos"].values())
    assert st["added"] == 4 and st["unchecked"] == 4 and st["person_check"].startswith("failed")
    assert all(r["state"] == "pending" and not r["checked"] and "not checked for people" in r["note"] for r in ph)
    lib2, st2, _ = run(tmp_path / "b", FakeNet(n_rows=21), 3, None, "ModuleNotFoundError: No module named 'torch'")
    assert st2["person_check"].startswith("unavailable") and lib2.counts()["unchecked"] == 3


def test_fetch_records_coco_labels(tmp_path):
    lib, st, _ = run(tmp_path, FakeNet(n_rows=21), 6, fake_detector(labels={0, 1}))
    cups = [r for r in lib.index()["photos"].values() if r["coco"] == ["cup"]]
    assert len(cups) == 2


def test_rows_unreachable_fails_the_job(tmp_path):
    class Down:
        def get(self, url, max_bytes):
            raise libfetch.TransportError("no route")
    with pytest.raises(libfetch.TransportError):
        run(tmp_path, Down(), 5, fake_detector())


def test_flickr_only():
    assert libfetch.flickr_url("https://live.staticflickr.com/1/2.jpg") and libfetch.flickr_url("https://farm2.staticflickr.com/1/2.jpg")
    assert not libfetch.flickr_url("http://farm2.staticflickr.com/1/2.jpg") and not libfetch.flickr_url("https://evil.com/staticflickr.com/x.jpg")
    assert not libfetch.flickr_url("https://staticflickr.com.evil.com/x.jpg") and not libfetch.flickr_url(None)


def test_worker_library_kind_without_torch(tmp_path, monkeypatch):
    """worker.run_library: no torch/ultralytics here -> the detector is unavailable, photos still arrive (pending)."""
    from app import worker
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("WEIGHTS_DIR", str(tmp_path / "w"))
    jdir = tmp_path / "job"
    jdir.mkdir()
    (jdir / "params.json").write_text(json.dumps({"count": 2}))
    monkeypatch.setattr(libfetch, "HttpTransport", lambda: FakeNet(n_rows=21))
    monkeypatch.setattr(libfetch.time, "sleep", lambda s: None)
    events = []
    monkeypatch.setattr(worker, "emit", lambda **kw: events.append(kw))
    worker.run_library(jdir)
    done = [e for e in events if e["ev"] == "done"][0]["result"]
    assert done["added"] == 2 and done["person_check"].startswith("unavailable")
    assert L.Library(tmp_path / "data").counts()["pending"] == 2


# ---------------- API ----------------
@pytest.fixture
def client(cfg):
    app = create_app(cfg, worker_cmd=lambda j, r: [sys.executable, FAKE, j["type"], j["dir"]])
    with TestClient(app) as c:
        yield c
    app.state.jm.close()


def test_library_api(client, cfg):
    lib = L.Library(cfg.data)
    for i in range(1, 6):
        put(lib, pid(i), added=f"2026-12-15T10:00:0{i}Z")
    put(lib, pid(7), "filtered", reason="person (confidence 0.90)")
    s = client.get("/api/train/library").json()
    assert s["counts"]["pending"] == 5 and s["counts"]["filtered"] == 1 and s["bytes"] > 0 and s["active_job"] is None
    r = client.get("/api/train/library/photos", params={"state": "pending", "per_page": 2}).json()
    assert r["total"] == 5 and r["pages"] == 3 and [p["id"] for p in r["photos"]] == [pid(5), pid(4)]
    t = client.get(r["photos"][0]["thumb"])
    assert t.status_code == 200 and t.headers["content-type"] == "image/jpeg" and "max-age" in t.headers["cache-control"]
    assert client.get(r["photos"][0]["photo"]).status_code == 200
    assert client.get("/api/train/library/photos", params={"state": "weird"}).status_code == 422
    assert client.get("/api/train/library/photos/../index.json/thumb.jpg").status_code == 404
    assert client.get("/api/train/library/photos/zzzz/thumb.jpg").status_code == 404
    rv = client.post("/api/train/library/review", json={"ids": [pid(1), pid(2), "../x"], "state": "approved"}).json()
    assert rv["changed"] == [pid(1), pid(2)] and rv["counts"]["approved"] == 2
    rv = client.post("/api/train/library/review", json={"ids": [pid(3)], "state": "rejected"}).json()
    assert rv["counts"]["rejected"] == 1 and client.get(f"/api/train/library/photos/{pid(3)}/thumb.jpg").status_code == 404
    assert client.post("/api/train/library/review", json={"ids": [pid(4)], "state": "filtered"}).status_code == 422
    assert client.post("/api/train/library/review", json={"ids": [], "state": "approved"}).status_code == 422
    assert client.post("/api/train/library/reject-filtered").json()["rejected"] == 1
    assert client.get("/api/train/storage").json()["library_bytes"] > 0


def test_library_api_same_origin_and_fetch_job(client, cfg):
    bad = {"Origin": "http://evil.example", "Host": "testserver"}
    for path, body in (("/api/train/library/fetch", {"count": 10}), ("/api/train/library/review", {"ids": [pid(1)], "state": "approved"}),
                       ("/api/train/library/reject-filtered", None)):
        assert client.post(path, json=body, headers=bad).status_code == 403
    assert client.post("/api/train/library/fetch", json={"count": 0}).status_code == 422
    assert client.post("/api/train/library/fetch", json={"count": 3001}).status_code == 422
    j = client.post("/api/train/library/fetch", json={"count": 25}, headers={"Origin": "http://testserver"})
    assert j.status_code == 201 and j.json()["type"] == "library" and j.json()["params"]["count"] == 25
    assert client.get("/api/train/library").json()["active_job"] == j.json()["id"]
    assert client.post("/api/train/library/fetch", json={}).status_code == 409          # one job at a time
    import time
    for _ in range(100):
        if client.get(f"/api/train/jobs/{j.json()['id']}").json()["state"] not in ("queued", "preparing", "training"):
            break
        time.sleep(0.1)
    assert client.post("/api/train/library/fetch", json={}).json()["params"]["count"] == 1000   # default


# ---------------- dataset build ----------------
def build(cfg, did, objs, aug=None, seed=11):
    p = {"object_ids": objs, "name": "t", "dataset_id": did, "imgsz": 320, "seed": seed,
         "augmentation": {"copy_paste_per_image": 2, "bg_only_fraction": 0.2, **(aug or {})}}
    return dsbuild.run_build(cfg, p, lambda *a: None)


def test_norm_aug_library_defaults_and_clamping():
    a = dsbuild.norm_aug({})                                            # V5 saved settings: defaults
    assert a["library_bg"] is True and a["library_bg_share"] == 0.5
    b = dsbuild.norm_aug({"library_bg": 0, "library_bg_share": 7})
    assert b["library_bg"] is False and b["library_bg_share"] == 1.0
    assert dsbuild.norm_aug({"library_bg_share": "x"})["library_bg_share"] == 0.5
    assert dsbuild.norm_aug({"library_bg_share": -1})["library_bg_share"] == 0.0


def test_build_without_usable_library_is_unchanged(cfg):
    """No approved photo / library off / share 0 / only photos similar to the class: byte-identical dataset."""
    oa, _ = make_object(cfg, "cup", base_seed=0)
    build(cfg, "e0", [oa])
    dig = dsbuild.dataset_digest(cfg.datasets / "e0")
    lib = L.Library(cfg.data)
    put(lib, pid(1))                                                    # pending: not used
    put(lib, pid(2), "filtered", reason="person")
    put(lib, pid(3), "approved", coco=["cup", "chair"])                 # similar to the class being trained
    put(lib, pid(4), "approved", coco=["mouse"])
    b1 = build(cfg, "e1", [oa], {"library_bg": False})
    b2 = build(cfg, "e2", [oa], {"library_bg_share": 0})
    lib.review([pid(4)], "rejected")
    b3 = build(cfg, "e3", [oa])
    for d, b in (("e1", b1), ("e2", b2), ("e3", b3)):
        assert dsbuild.dataset_digest(cfg.datasets / d) == dig, d
        assert b["library_photos_used"] == 0
    assert b3["counts"]["library"]["skipped_similar"] == 1 and b3["counts"]["library"]["available"] == 0


def test_build_uses_approved_library_photos_for_train_only(cfg):
    oa, _ = make_object(cfg, "pen", base_seed=0)
    ob, _ = make_object(cfg, "mug", base_seed=300, color=(200, 60, 60))
    build(cfg, "n0", [oa, ob])
    lib = L.Library(cfg.data)
    for i in range(1, 9):
        img = np.zeros((480, 640, 3), np.uint8)
        img[:] = (255, 0, 255)                                         # magenta: easy to spot in the output
        img = (img.astype(np.float32) + np.random.default_rng(i).normal(0, 6, img.shape)).clip(0, 255).astype(np.uint8)
        put(lib, pid(i), "approved", img=img, coco=["cup"] if i == 8 else [])   # 8: a cup photo, skipped for "mug"
    put(lib, pid(20), "pending")
    b = build(cfg, "n1", [oa, ob], {"library_bg_share": 0.6})
    lc = b["counts"]["library"]
    assert lc["available"] == 7 and lc["skipped_similar"] == 1 and lc["approved"] == 8
    assert 0 < b["library_photos_used"] == lc["photos_used"] <= 7 and lc["composites"] > 0 and lc["background_only"] > 0
    d0, d1 = cfg.datasets / "n0", cfg.datasets / "n1"
    magenta = lambda p: (lambda im: ((im[..., 0] > 180) & (im[..., 1] < 90) & (im[..., 2] > 180)).mean())(cv2.imread(str(p)))
    assert sum(magenta(p) > 0.3 for p in (d1 / "images/train").glob("a*.jpg")) == lc["composites"]
    assert sum(magenta(p) > 0.5 for p in (d1 / "images/train").glob("b*.jpg")) == lc["background_only"]
    assert all(magenta(p) < 0.01 for p in (d1 / "images/val").glob("*.jpg"))        # never in validation
    # same placements / labels as without the library: only backgrounds change
    lab = lambda d: {q.name: q.read_text() for q in sorted((d / "labels").rglob("*.txt"))}
    assert lab(d0) == lab(d1)
    assert {p.name: p.read_bytes() for p in (d0 / "images/val").glob("*")} == {p.name: p.read_bytes() for p in (d1 / "images/val").glob("*")}
    # deterministic
    build(cfg, "n2", [oa, ob], {"library_bg_share": 0.6})
    assert dsbuild.dataset_digest(d1) == dsbuild.dataset_digest(cfg.datasets / "n2")
    assert read_json(d1 / "build.json")["settings"]["augmentation"]["library_bg_share"] == 0.6
