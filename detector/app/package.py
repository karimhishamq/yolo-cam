"""Model package format (the ONLY contract between trainer and detector).

A package is a zip with exactly two files at its root:
  model.onnx     YOLO ONNX export (static square input [1,3,imgsz,imgsz]; end-to-end or raw head)
  manifest.json  {schema_version: 1, id, name, version, classes: [..], imgsz, task: "segment"|"detect",
                  sha256 (of model.onnx), created?, base?, metrics?, dataset_counts?, thresholds?, threshold_info?, ...}
Unknown keys are kept and never rejected (that is how V1-V4 detectors accept packages of newer trainers).
thresholds (trainer V5+, optional): {class name: confidence 0..1} per-object thresholds; normalised leniently here -
entries for unknown classes or with bad values are dropped, never a reason to refuse a package.
Anything else (checkpoints such as best.pt, images, folders, path tricks) is rejected. See docs/architecture.md.
"""
import hashlib
import math
import re

SCHEMA_VERSION = 1
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
TASKS = ("segment", "detect")
NPROTO = 32                   # mask prototype channels of YOLO-seg heads
MAX_CLASSES = 1000


class PackageError(Exception):
    """Invalid package / manifest. The message is shown to support staff as-is."""


def _str(m, key, lo, hi, required=True):
    v = m.get(key)
    if v is None and not required:
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool) and key == "version":
        v = str(v)          # tolerate "version": 3
    if not isinstance(v, str) or not lo <= len(v.strip()) <= hi:
        raise PackageError(f"manifest: '{key}' must be a string of {lo}-{hi} characters")
    return v.strip()


def validate_manifest(m) -> dict:
    """Structural check of a manifest dict. Returns a normalised copy (unknown keys kept). Raises PackageError."""
    if not isinstance(m, dict):
        raise PackageError("manifest.json must contain a JSON object")
    if m.get("schema_version") != SCHEMA_VERSION:
        raise PackageError(f"manifest: unsupported schema_version {m.get('schema_version')!r} (expected {SCHEMA_VERSION})")
    out = dict(m)
    mid = m.get("id")
    if not isinstance(mid, str) or not ID_RE.match(mid):
        raise PackageError("manifest: 'id' must match [A-Za-z0-9][A-Za-z0-9._-]{0,79}")
    out["name"] = _str(m, "name", 1, 80)
    out["version"] = _str(m, "version", 1, 40)
    cls = m.get("classes")
    if not isinstance(cls, list) or not 1 <= len(cls) <= MAX_CLASSES:
        raise PackageError(f"manifest: 'classes' must be a list of 1-{MAX_CLASSES} names")
    if not all(isinstance(c, str) and 1 <= len(c.strip()) <= 100 for c in cls):
        raise PackageError("manifest: every class name must be a non-empty string (max 100 characters)")
    if len(set(cls)) != len(cls):
        raise PackageError("manifest: duplicate class names")
    imgsz = m.get("imgsz")
    if not isinstance(imgsz, int) or isinstance(imgsz, bool) or not 32 <= imgsz <= 4096:
        raise PackageError("manifest: 'imgsz' must be an integer 32..4096")
    if m.get("task", "segment") not in TASKS:
        raise PackageError(f"manifest: 'task' must be one of {TASKS}")
    out["task"] = m.get("task", "segment")
    sha = m.get("sha256")
    if not isinstance(sha, str) or not SHA_RE.match(sha):
        raise PackageError("manifest: 'sha256' must be the lowercase hex SHA-256 of model.onnx")
    for k in ("metrics", "dataset_counts"):
        if m.get(k) is not None and not isinstance(m[k], dict):
            raise PackageError(f"manifest: '{k}' must be an object")
    thr = norm_thresholds(m.get("thresholds"), cls)
    if thr:
        out["thresholds"] = thr
    else:
        out.pop("thresholds", None)
    return out


def norm_thresholds(thr, classes) -> dict:
    """Optional per-object thresholds -> {class: float in [0.01, 0.99]} (only known classes, finite numbers). Never raises."""
    if not isinstance(thr, dict):
        return {}
    out = {}
    for k, v in thr.items():
        if k in classes and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out[k] = round(min(max(float(v), 0.01), 0.99), 4)
    return out


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def inspect_onnx(path) -> dict:
    """Load with onnxruntime (proves it parses) and return {input_shape, output_shapes, names}."""
    import onnxruntime as ort
    from .detector import parse_names
    try:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    except Exception as e:  # noqa: BLE001 - onnxruntime raises several types
        raise PackageError(f"model.onnx does not load in onnxruntime: {e}") from None
    ins = sess.get_inputs()
    if len(ins) != 1:
        raise PackageError(f"model.onnx must have exactly one input (has {len(ins)})")
    names = parse_names(sess.get_modelmeta().custom_metadata_map.get("names", ""))
    return {"input_shape": list(ins[0].shape), "output_shapes": [list(o.shape) for o in sess.get_outputs()], "names": names}


def check_onnx_matches(manifest, info) -> None:
    """Manifest classes / imgsz / task must agree with what the ONNX actually is. Raises PackageError."""
    shp, imgsz = info["input_shape"], manifest["imgsz"]
    if len(shp) != 4 or not all(isinstance(d, int) for d in shp[1:]) or shp[1] != 3 or shp[2] != shp[3]:
        raise PackageError(f"model.onnx input must be a static square [1,3,S,S] image (got {shp})")
    if shp[2] != imgsz:
        raise PackageError(f"imgsz mismatch: manifest says {imgsz}, model.onnx input is {shp[2]}")
    classes = manifest["classes"]
    if info["names"] is not None and list(info["names"]) != list(classes):
        raise PackageError(f"classes mismatch: manifest {classes} vs model.onnx metadata {info['names']}")
    outs = info["output_shapes"]
    if not outs or len(outs[0]) != 3:
        raise PackageError(f"model.onnx output0 must be 3-D (got {outs[:1]})")
    seg = len(outs) > 1
    if manifest["task"] == "segment" and not seg:
        raise PackageError("task is 'segment' but model.onnx has no mask prototype output")
    o0 = outs[0]
    if isinstance(o0[2], int) and o0[2] in (6, 6 + NPROTO) and o0[1] != o0[2]:     # end-to-end [1,N,6(+32)]
        if (o0[2] == 6 + NPROTO) != (manifest["task"] == "segment"):
            raise PackageError(f"task '{manifest['task']}' does not match the model.onnx head {o0}")
    elif isinstance(o0[1], int):                                                   # raw [1,4+nc(+32),A]
        nc = o0[1] - 4 - (NPROTO if seg else 0)
        if nc != len(classes):
            raise PackageError(f"classes mismatch: manifest has {len(classes)} classes, model.onnx head has {nc}")
