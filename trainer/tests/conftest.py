import os
import sys
from pathlib import Path

os.environ["TRAINER_NO_AUTOAPP"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# The launcher package: /app/launcher in the image (next to app/, found through the line above); in a repository checkout
# it is the shared package at the repository root (../../launcher), so the repo root is appended (after the module dir).
_REPO = Path(__file__).resolve().parent.parent.parent
if not (Path(__file__).resolve().parent.parent / "launcher").is_dir() and (_REPO / "launcher" / "swpkg.py").is_file():
    sys.path.append(str(_REPO))

import pytest

from app.config import Config


@pytest.fixture
def cfg(tmp_path):
    c = Config(data=tmp_path / "data", weights=tmp_path / "w", threads=1, kill_grace_s=1.0)
    c.ensure()
    return c


def make_dataset(root, bad=None, classes=("bottle", "cup")):
    """Valid tiny dataset; 'bad' injects one defect."""
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(4):
            (root / "images" / split / f"{i}.jpg").write_bytes(b"x")
            lines = [f"{c} 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5" for c in range(len(classes))]
            (root / "labels" / split / f"{i}.txt").write_text("\n".join(lines) if i < 3 else "")
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(classes))
    (root / "data.yaml").write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n{names}")
    if bad == "no_val_class":
        for p in (root / "labels" / "val").glob("*.txt"):
            p.write_text("0 0.1 0.1 0.5 0.1 0.5 0.5")
    elif bad == "coords":
        (root / "labels/train/0.txt").write_text("0 0.1 0.1 1.5 0.1 0.5 0.5")
    elif bad == "degenerate":
        (root / "labels/train/0.txt").write_text("0 0.1 0.1 0.2 0.2 0.3 0.3")
    elif bad == "class_id":
        (root / "labels/train/0.txt").write_text("7 0.1 0.1 0.5 0.1 0.5 0.5")
    elif bad == "no_yaml":
        (root / "data.yaml").unlink()
    elif bad == "no_images":
        for p in (root / "images" / "val").glob("*"):
            p.unlink()
    return root
