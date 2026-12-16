"""Dataset layout definition + pre-flight validator (Ultralytics segment layout).

/data/datasets/<id>/data.yaml            path: /data/datasets/<id>, train: images/train, val: images/val, names: {0: a, 1: b}
/data/datasets/<id>/images/{train,val}/*.jpg
/data/datasets/<id>/labels/{train,val}/*.txt   one line per instance: "cls x1 y1 x2 y2 x3 y3 ..." normalized 0-1, >=3 points
Images without label text (empty .txt or missing) are background-only samples.
Optional (V6): images/test + labels/test = held-out test frames (app.dsbuild test_split). NOT in data.yaml - Ultralytics
never reads them; only the worker's final test evaluation does. Checked like the other splits when the folder exists;
counts then also carry test_images / test_background and per_class[...]["test"].
"""
from pathlib import Path

import yaml

from .util import read_json

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
MAX_ERR = 20


def _names(y):
    n = y.get("names")
    if isinstance(n, list):
        return {i: str(v) for i, v in enumerate(n)}
    if isinstance(n, dict):
        return {int(k): str(v) for k, v in n.items()}
    return {}


def _area(pts):
    s = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def validate_dataset(ds: Path) -> dict:
    ds = Path(ds)
    errors, warnings = [], []
    rep = {"ok": False, "errors": errors, "warnings": warnings, "names": [], "counts": {}}

    def err(m):
        if len(errors) < MAX_ERR:
            errors.append(m)

    yml = ds / "data.yaml"
    if not yml.exists():
        err("data.yaml missing")
        return rep
    try:
        y = yaml.safe_load(yml.read_text()) or {}
    except yaml.YAMLError as e:
        err(f"data.yaml invalid: {e}")
        return rep
    names = _names(y)
    if not names:
        err("data.yaml has no 'names'")
        return rep
    if sorted(names) != list(range(len(names))):
        err("class ids in names must be 0..N-1")
        return rep
    rep["names"] = [names[i] for i in range(len(names))]
    per = {n: {"train": 0, "val": 0} for n in rep["names"]}
    counts = {"train_images": 0, "val_images": 0, "train_background": 0, "val_background": 0, "per_class": per}
    splits = ("train", "val")
    if (ds / "images" / "test").is_dir():
        splits += ("test",)
        counts.update({"test_images": 0, "test_background": 0})
        for c in per.values():
            c["test"] = 0
    for split in splits:
        idir, ldir = ds / "images" / split, ds / "labels" / split
        if not idir.is_dir():
            err(f"images/{split} missing")
            continue
        imgs = sorted(p for p in idir.iterdir() if p.suffix.lower() in IMG_EXT)
        if not imgs and split != "test":
            err(f"images/{split} has no images")
        counts[f"{split}_images"] = len(imgs)
        for img in imgs:
            lf = ldir / (img.stem + ".txt")
            txt = lf.read_text().strip() if lf.exists() else ""
            if not txt:
                counts[f"{split}_background"] += 1
                continue
            for ln, line in enumerate(txt.splitlines(), 1):
                parts = line.split()
                try:
                    cls = int(parts[0])
                    vals = [float(v) for v in parts[1:]]
                except (ValueError, IndexError):
                    err(f"{split}/{lf.name}:{ln} unparsable")
                    continue
                if cls not in names:
                    err(f"{split}/{lf.name}:{ln} class {cls} not in names")
                elif len(vals) < 6 or len(vals) % 2:
                    err(f"{split}/{lf.name}:{ln} polygon needs >=3 x,y pairs")
                elif any(v < 0 or v > 1 for v in vals):
                    err(f"{split}/{lf.name}:{ln} coordinates outside 0..1")
                elif _area(list(zip(vals[::2], vals[1::2]))) < 1e-5:
                    err(f"{split}/{lf.name}:{ln} degenerate polygon (zero area)")
                else:
                    per[names[cls]][split] += 1
        if ldir.is_dir():
            stems = {p.stem for p in imgs}
            orphans = [p.name for p in ldir.glob("*.txt") if p.stem not in stems]
            if orphans:
                warnings.append(f"{len(orphans)} label files in labels/{split} have no image")
    for n, c in per.items():
        if c["train"] < 1:
            err(f"class '{n}' has no training instances")
        if c["val"] < 1:
            err(f"class '{n}' has no validation instances")
        elif c["train"] < 20:
            warnings.append(f"class '{n}' has only {c['train']} training instances")
    rep["counts"] = counts
    rep["ok"] = not errors
    return rep


def list_datasets(cfg) -> list:
    out = []
    if cfg.datasets.exists():
        for d in sorted(cfg.datasets.iterdir()):
            if (d / "data.yaml").exists():
                b = read_json(d / "build.json") or {}
                out.append({"id": d.name, "name": b.get("name"), "created": b.get("created"), "classes": b.get("classes"),
                            "train_images": b.get("train_images"), "val_images": b.get("val_images"), "test_images": b.get("test_images")})
    return out
