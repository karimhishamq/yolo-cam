"""Pre/post-processing and ONNX inference for YOLO models (no torch)."""
import time
import cv2
import numpy as np

SIZE = 640
NPROTO = 32          # mask prototype channels of YOLO-seg models
MAX_MASKS = 40       # only the top-N detections by confidence get a polygon
MAX_POINTS = 120     # polygon point cap per object
MASK_SIDE = 320      # contours are extracted at <= this size (box max side), then scaled back


def letterbox(img, size=SIZE):
    """Resize keeping aspect, pad with 114. Returns (img, scale, padx, pady)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    px, py = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[py:py + nh, px:px + nw] = img
    return out, r, px, py


def to_tensor(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def unletterbox(boxes, scale, px, py, w, h):
    """Map xyxy boxes from letterboxed space to original pixels, clipped."""
    b = np.asarray(boxes, np.float32).reshape(-1, 4).copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - px) / scale
    b[:, [1, 3]] = (b[:, [1, 3]] - py) / scale
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    return b


def decode(out, conf, nms_iou=0.45, return_coeffs=False):
    """Return (boxes xyxy, scores, classes) in letterbox space.
    Supports end-to-end [1,N,6] (x1,y1,x2,y2,conf,cls) and raw [1,4+nc,A] (xywh)."""
    o = np.asarray(out)
    if o.ndim == 3:
        o = o[0]
    if o.ndim == 2 and o.shape[1] in (6, 6 + NPROTO) and o.shape[0] != o.shape[1]:  # end2end (+ mask coeffs)
        keep = o[:, 4] >= conf
        o = o[keep]
        if return_coeffs:
            return o[:, :4], o[:, 4], o[:, 5].astype(int), o[:, 6:]
        return o[:, :4], o[:, 4], o[:, 5].astype(int)
    if o.shape[0] < o.shape[1]:  # raw [4+nc, A] -> [A, 4+nc]
        o = o.T
    cls_scores = o[:, 4:]
    cls = cls_scores.argmax(1)
    sc = cls_scores[np.arange(len(o)), cls]
    keep = sc >= conf
    o, sc, cls = o[keep], sc[keep], cls[keep]
    xy, wh = o[:, :2], o[:, 2:4]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    if len(boxes) == 0:
        return boxes.reshape(0, 4), sc, cls
    # class-aware NMS via offset trick
    off = cls[:, None] * 4096.0
    xywh = np.concatenate([boxes[:, :2] + off, boxes[:, 2:] - boxes[:, :2]], 1)
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), sc.tolist(), conf, nms_iou)
    idx = np.array(idx, int).reshape(-1)
    return boxes[idx], sc[idx], cls[idx]


DEFAULT_CONF = 0.35  # the Conf slider's default position: per-object thresholds apply unchanged there


def class_conf(classes, thresholds, conf, slider=None, overrides=None):
    """Effective confidence threshold per class id for a custom model with per-object thresholds or per-object
    overrides from the page, else None.

    For class c with threshold t_c: clamp(t_c + (slider - 0.35), 0.05, 0.95) - at the default slider position the
    computed thresholds apply exactly; moving the slider shifts every object. Classes without a threshold use `conf`.
    `overrides` ({class name: value}, already validated, see server.parse_class_conf) are the user's own per-object
    values: they replace that rule for the listed classes (clamped to 0.05..0.95, not shifted by the slider); unknown
    names are ignored. `conf` is what the client asked the server to return; `slider` the user's slider value (default:
    conf). A client whose stabiliser asks for a lower conf than its slider (conf = slider * lowFactor) gets every
    per-class threshold (overrides included) scaled by the same factor, so its tracker can apply the same hysteresis
    per object."""
    if not classes:
        return None
    ov = {n: v for n, v in (overrides or {}).items() if n in classes}
    if not thresholds and not ov:
        return None
    thresholds = thresholds or {}
    slider = conf if slider is None else slider
    f = conf / slider if slider > 0 else 1.0
    out = []
    for name in classes:
        if name in ov:
            out.append(min(max(ov[name], 0.05), 0.95) * f)
            continue
        t = thresholds.get(name)
        out.append(conf if t is None else min(max(t + (slider - DEFAULT_CONF), 0.05), 0.95) * f)
    return out


def mask_to_poly(logits, box, scale, px, py, max_points=MAX_POINTS, size=SIZE):
    """Polygon (list of [x, y] ints, original pixels) for one instance.

    logits: [ph, pw] prototype-resolution mask logits (letterbox space / stride).
    box: clipped xyxy in ORIGINAL pixels. Only the box area is sampled (crop), so the mask
    cannot bleed into neighbours. Bilinear upsampling of logits, then threshold at 0 (=sigmoid 0.5).
    """
    x1, y1 = int(np.floor(box[0])), int(np.floor(box[1]))
    x2, y2 = int(np.ceil(box[2])), int(np.ceil(box[3]))
    bw, bh = x2 - x1, y2 - y1
    if bw < 2 or bh < 2:
        return None
    ph, pw = logits.shape
    stride = size / pw   # letterbox side / proto width (4 for every YOLO-seg, whatever the input size)
    ds = min(1.0, MASK_SIDE / max(bw, bh))
    ow, oh = max(2, int(round(bw * ds))), max(2, int(round(bh * ds)))
    # output pixel centre (i+.5)/ds + origin  -> original px -> letterbox px -> proto px (centre aligned)
    xs = ((x1 + (np.arange(ow) + 0.5) / ds) * scale + px) / stride - 0.5
    ys = ((y1 + (np.arange(oh) + 0.5) / ds) * scale + py) / stride - 0.5
    mx, my = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
    up = cv2.remap(np.ascontiguousarray(logits, np.float32), mx, my, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE)
    m = (up > 0).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 4:
        return None
    eps = 1.2 * ds
    for _ in range(12):
        a = cv2.approxPolyDP(c, eps, True)
        if len(a) <= max_points:
            break
        eps *= 1.4
    else:
        a = a[:: int(np.ceil(len(a) / max_points))]
    pts = a.reshape(-1, 2).astype(np.float32)
    if len(pts) < 3:
        return None
    # contour vertices are mask-pixel indices; pixel i's centre is at (i + .5) in edge-based coordinates
    pts[:, 0] = (pts[:, 0] + 0.5) / ds + x1
    pts[:, 1] = (pts[:, 1] + 0.5) / ds + y1
    pts[:, 0] = pts[:, 0].clip(0, x2)
    pts[:, 1] = pts[:, 1].clip(0, y2)
    return np.rint(pts).astype(int).tolist()


def masks_to_polys(coeffs, protos, boxes, scale, px, py, size=SIZE):
    """coeffs [N,32], protos [32,ph,pw], boxes [N,4] clipped original-pixel xyxy -> list of polys."""
    if len(coeffs) == 0:
        return []
    ph, pw = protos.shape[1:]
    logits = (np.asarray(coeffs, np.float32) @ protos.reshape(protos.shape[0], -1)).reshape(-1, ph, pw)
    return [mask_to_poly(logits[i], boxes[i], scale, px, py, MAX_POINTS, size) for i in range(len(logits))]


def parse_names(meta_names):
    """Ultralytics ONNX metadata `names` ("{0: 'bottle', 1: 'cup'}") -> list indexed by class id, or None."""
    import ast
    try:
        d = ast.literal_eval(meta_names)
    except (ValueError, SyntaxError, TypeError):
        return None
    if isinstance(d, dict) and d:
        try:
            return [str(d.get(i, i)) for i in range(max(int(k) for k in d) + 1)]
        except (TypeError, ValueError):
            return None
    return [str(x) for x in d] if isinstance(d, (list, tuple)) and d else None


class Detector:
    size = SIZE   # square letterbox side; custom models read it from the ONNX input shape

    def __init__(self, path, names, threads):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")  # idle workers sleep instead of burning CPU
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.inp = inp.name
        shp = inp.shape
        if len(shp) == 4 and isinstance(shp[2], int) and shp[2] == shp[3] and shp[2] > 0:
            self.size = shp[2]
        if names is None:  # custom model: class names live in the ONNX metadata
            names = parse_names(self.sess.get_modelmeta().custom_metadata_map.get("names", ""))
        self.names = names
        self.run(np.zeros((1, 3, self.size, self.size), np.float32))  # warm-up

    def run(self, x):
        return self.sess.run(None, {self.inp: x})

    def detect(self, bgr, conf, exclude=frozenset(), max_masks=MAX_MASKS, class_conf=None):
        """class_conf: optional effective threshold per class id (per-object thresholds, see class_conf()); the output is
        decoded at the lowest of them, then every detection must reach its own class's threshold."""
        h, w = bgr.shape[:2]
        lb, r, px, py = letterbox(bgr, self.size)
        t = time.perf_counter()
        outs = self.run(to_tensor(lb))
        ms = (time.perf_counter() - t) * 1000
        seg = len(outs) > 1 and outs[0].shape[-1] == 6 + NPROTO
        cc = None if class_conf is None else np.asarray(class_conf, np.float32).reshape(-1)
        dconf = conf if cc is None or not len(cc) else float(min(conf, cc.min()))
        if seg:
            boxes, sc, cls, coef = decode(outs[0], dconf, return_coeffs=True)
        else:
            boxes, sc, cls = decode(outs[0], dconf)
            coef = None
        boxes = unletterbox(boxes, r, px, py, w, h)
        # per-class thresholds and exclusion happen BEFORE any mask work so dropped detections cost nothing
        if cc is not None and len(cc):
            thr = np.where((cls >= 0) & (cls < len(cc)), cc[np.clip(cls, 0, len(cc) - 1)], conf)
            k = sc >= thr
            boxes, sc, cls = boxes[k], sc[k], cls[k]
            coef = coef[k] if coef is not None else None
        if exclude:
            k = np.array([int(c) not in exclude for c in cls], bool)
            boxes, sc, cls = boxes[k], sc[k], cls[k]
            coef = coef[k] if coef is not None else None
        polys = [None] * len(boxes)
        if coef is not None and len(boxes):
            top = np.argsort(-sc)[:max_masks]
            res = masks_to_polys(coef[top], outs[1][0], boxes[top], r, px, py, self.size)
            for i, p in zip(top, res):
                polys[i] = p
        dets = [
            {"x1": round(float(b[0]), 1), "y1": round(float(b[1]), 1),
             "x2": round(float(b[2]), 1), "y2": round(float(b[3]), 1),
             "conf": round(float(s), 3), "cls": int(c), "name": self._name(int(c)), "poly": p}
            for b, s, c, p in zip(boxes, sc, cls, polys)
        ]
        return w, h, ms, dets

    def _name(self, c):
        try:
            return self.names[c]
        except (IndexError, KeyError, TypeError):
            return str(c)
