import cv2
import numpy as np

from imgs import frame
from app.teach import selection


def infos_for(frames, ts=None):
    out = []
    for k, f in enumerate(frames):
        a = selection.analyze_image(f)
        a.update(fid=f"{k:06d}", t=(ts[k] if ts else k * 200))
        out.append(a)
    return out


def test_drops_blur_exposure_and_duplicates():
    frames = [frame(i, obj=(60 + i * 15, 120)) for i in range(20)]
    frames[3] = cv2.GaussianBlur(frames[3], (0, 0), 6)           # blurry
    frames[7] = np.full_like(frames[7], 2)                         # black
    frames[11] = frames[10].copy()                                 # exact duplicate of the previous one
    infos = infos_for(frames)
    chosen, reasons, _ = selection.select(infos, {"target_min": 5, "target_max": 100, "min_keep": 3})
    assert reasons["000003"] == "blur"
    assert reasons["000007"] == "exposure"
    assert "duplicate" in (reasons.get("000010"), reasons.get("000011"))
    assert 3 not in chosen and 7 not in chosen
    assert not (10 in chosen and 11 in chosen)


def test_diversity_keeps_ends_and_spreads():
    # 30 frames: 20 near-identical (static scene) + 10 very different ones spread over the sequence
    base = frame(1)
    frames, kinds = [], []
    for i in range(30):
        if i % 3 == 0:
            frames.append(frame(100 + i, obj=(40 + i * 8, 100)))
            kinds.append("div")
        else:
            f = base.copy()
            f = np.clip(f.astype(np.int16) + (i % 3) * 3, 0, 255).astype(np.uint8)
            frames.append(f)
            kinds.append("same")
    infos = infos_for(frames)
    chosen, reasons, _ = selection.select(infos, {"target": 10, "dup_thumb": 0.0, "dup_hist": 0.0, "min_keep": 3, "blur_rel": 0.0})
    assert len(chosen) == 10
    assert chosen[0] == 0 and chosen[-1] == 29                      # both ends of the recording
    n_div = sum(1 for k in chosen if kinds[k] == "div")
    assert n_div >= 8                                              # farthest-point prefers the distinct frames


def test_target_defaults_and_min_keep():
    frames = [frame(i, obj=(30 + i * 10, 100)) for i in range(25)]
    infos = infos_for(frames)
    chosen, _, _ = selection.select(infos, {"target_min": 10, "target_max": 15})
    assert 10 <= len(chosen) <= 15
    chosen2, _, _ = selection.select(infos, {"target_min": 60, "target_max": 100})
    assert len(chosen2) == 25                                       # fewer candidates than target_min: keep all


def test_run_selection_writes_outputs(tmp_path):
    from app.teach.util import read_json, write_json_atomic
    from imgs import jpeg
    sd = tmp_path / "s"
    (sd / "raw").mkdir(parents=True)
    idx = []
    for i in range(24):
        (sd / "raw" / f"{i:06d}.jpg").write_bytes(jpeg(frame(i, obj=(30 + i * 10, 100))))
        idx.append({"fid": f"{i:06d}", "t_client_ms": i * 200})
    write_json_atomic(sd / "raw" / "index.json", idx)
    seen = []
    cnt = selection.run_selection(sd, {"target_min": 10, "target_max": 12}, lambda d, t, p=None: seen.append((d, t)))
    assert cnt["captured"] == 24 and cnt["selected"] == len(list((sd / "selected").glob("*.jpg"))) - 0
    assert cnt["captured"] == cnt["selected"] + cnt["dropped_blur"] + cnt["dropped_exposure"] + cnt["dropped_dup"] + cnt["dropped_diversity"]
    assert len(list((sd / "thumbs").glob("*.jpg"))) == cnt["selected"]
    th = cv2.imread(str(next((sd / "thumbs").glob("*.jpg"))))
    assert max(th.shape[:2]) == selection.THUMB_PX
    man = read_json(sd / "selection.json")
    assert man["counts"] == cnt and all("reason" in f for f in man["frames"])
    assert seen[-1][0] == seen[-1][1]
