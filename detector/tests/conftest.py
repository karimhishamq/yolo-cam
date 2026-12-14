"""Shared helpers: tiny real ONNX models (no torch) and model packages."""
import hashlib
import io
import json
import os
import sys
import zipfile

os.environ.setdefault("DETECTOR_NO_AUTOAPP", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# The launcher package: /app/launcher in the image (next to app/, found through the line above); in a repository checkout
# it is the shared package at the repository root (../../launcher), so the repo root is appended (after the module dir).
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if not os.path.isdir(os.path.join(os.path.dirname(__file__), "..", "launcher")) and os.path.isfile(os.path.join(_REPO, "launcher", "swpkg.py")):
    sys.path.append(_REPO)

import cv2
import numpy as np


def make_onnx(path, size=480, names="{0: 'bottle', 1: 'cup'}", cls=0, seg=True, raw_nc=None):
    """Tiny ONNX with the trainer's output layout: output0 [1,300,38] (constant: one box) + output1 protos [1,32,size/4,size/4].
    seg=False -> box-only end-to-end [1,300,6]. raw_nc=N -> raw head [1,4+N(+32),A] instead (only shapes matter there)."""
    import onnx
    from onnx import TensorProto as T, helper as H, numpy_helper as N
    n = size // 4
    if raw_nc is not None:
        o0 = np.zeros((1, 4 + raw_nc + (32 if seg else 0), 50), np.float32)
    else:
        o0 = np.zeros((1, 300, 38 if seg else 6), np.float32)
        o0[0, 0, :6] = [size * 0.2, size * 0.2, size * 0.6, size * 0.6, 0.9, cls]
        if seg:
            o0[0, 0, 6] = 1.0
    p = np.full((1, 32, n, n), -8.0, np.float32)
    p[0, 0, int(n * 0.2):int(n * 0.6), int(n * 0.2):int(n * 0.6)] = 8.0
    nodes = [H.make_node("ReduceSum", ["x"], ["s"], keepdims=0), H.make_node("Mul", ["s", "zero"], ["z"]),
             H.make_node("Add", ["c0", "z"], ["output0"])]
    outs = [H.make_tensor_value_info("output0", T.FLOAT, list(o0.shape))]
    inits = [N.from_array(np.float32(0), "zero"), N.from_array(o0, "c0")]
    if seg:
        nodes.append(H.make_node("Add", ["c1", "z"], ["output1"]))
        outs.append(H.make_tensor_value_info("output1", T.FLOAT, [1, 32, n, n]))
        inits.append(N.from_array(p, "c1"))
    g = H.make_graph(nodes, "g", [H.make_tensor_value_info("x", T.FLOAT, [1, 3, size, size])], outs, inits)
    m = H.make_model(g, opset_imports=[H.make_opsetid("", 13)])
    m.ir_version = 8
    if names is not None:
        m.metadata_props.add(key="names", value=names)
    onnx.save(m, str(path))
    return path


def jpg(w, h, v=90):
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), v, np.uint8))
    assert ok
    return buf.tobytes()


def manifest_for(onnx_bytes, **kw):
    m = {"schema_version": 1, "id": "m20261210-120000-bottle", "name": "bottle", "version": "20261210.120000",
         "classes": ["bottle", "cup"], "imgsz": 480, "task": "segment", "created": "2026-12-10T12:00:00Z",
         "base": "yolo26n-seg.pt", "metrics": {"mAP50_mask": 0.9}, "sha256": hashlib.sha256(onnx_bytes).hexdigest()}
    m.update(kw)
    return m


def make_package(path, tmp, manifest=None, extra=None, skip=(), onnx_kw=None, **mkw):
    """Write a package zip. extra: {name: bytes} additional members; skip: member names to leave out."""
    op = make_onnx(tmp / f"src-{os.path.basename(str(path))}.onnx", **(onnx_kw or {}))
    data = op.read_bytes()
    man = manifest if manifest is not None else manifest_for(data, **mkw)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        if "model.onnx" not in skip:
            z.writestr("model.onnx", data)
        if "manifest.json" not in skip:
            z.writestr("manifest.json", man if isinstance(man, (str, bytes)) else json.dumps(man))
        for k, v in (extra or {}).items():
            z.writestr(k, v)
    return path
