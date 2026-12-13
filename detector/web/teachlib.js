/* Pure helpers for the detector's "Teach a new object" UI (no DOM). UMD: window.TeachLib / require().
   Ported from the trainer's trainlib.js (recording, outline, review helpers). */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.TeachLib = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  var ACTIVE = ['queued', 'preparing', 'training'];

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]; });
  }
  function isActive(state) { return ACTIVE.indexOf(state) >= 0; }

  // ---- time / size formatting ----
  function fmtDur(sec) {
    if (sec == null || !isFinite(sec) || sec < 0) return '–';
    sec = Math.round(sec);
    if (sec < 60) return sec + ' s';
    var m = Math.round(sec / 60);
    if (sec < 3600) return (sec < 600 ? Math.floor(sec / 60) + ' min ' + String(sec % 60).padStart(2, '0') + ' s' : m + ' min');
    var h = Math.floor(sec / 3600), mm = Math.round((sec - h * 3600) / 60);
    if (mm === 60) { h++; mm = 0; }
    return h + ' h ' + String(mm).padStart(2, '0') + ' min';
  }
  function fmtEta(sec) { return sec == null || !isFinite(sec) ? 'ETA –' : 'ETA ' + fmtDur(sec); }
  function fmtBytes(n) {
    if (n == null || !isFinite(n)) return '–';
    if (n < 1024) return n + ' B';
    if (n < 1048576) return (n / 1024).toFixed(0) + ' KB';
    if (n < 1073741824) return (n / 1048576).toFixed(1) + ' MB';
    return (n / 1073741824).toFixed(2) + ' GB';
  }
  function fmtPct(p) { return p == null || !isFinite(p) ? '–' : (p < 10 ? p.toFixed(1) : Math.round(p)) + '%'; }
  function clampPct(p) { return p == null || !isFinite(p) ? 0 : Math.max(0, Math.min(100, p)); }

  // ---- jobs ----
  var JOB_LABEL = { select: 'Selecting frames', propagate: 'Outlining all frames' };
  function jobBadgeText(job) {
    if (!job || !isActive(job.state)) return '';
    var p = job.progress || {}, parts = [(JOB_LABEL[job.type] || job.type) + ' ' + fmtPct(p.pct_total)];
    if (p.eta_s != null && isFinite(p.eta_s)) parts.push(fmtEta(p.eta_s));
    return parts.join(' - ');
  }
  // newest active job from a /jobs list (summary rows), or null
  function pickActiveJob(list) {
    var a = (list || []).filter(function (j) { return isActive(j.state); });
    return a.length ? a[0] : null;
  }
  // SSE: one (event name, data string) pair -> normalised message
  function parseJobEvent(name, data) {
    if (name === 'end') return { type: 'end' };
    if (name !== 'progress') return { type: 'ignore' };
    try {
      var j = JSON.parse(data);
      return j && typeof j === 'object' && j.id && j.state ? { type: 'progress', job: j } : { type: 'bad' };
    } catch (e) { return { type: 'bad' }; }
  }
  // incremental parser for a raw text/event-stream buffer (used by tests and the fetch fallback)
  function parseSSE(buf) {
    var out = [], parts = String(buf).split(/\r?\n\r?\n/), rest = parts.pop();
    parts.forEach(function (blk) {
      var ev = 'message', data = [];
      blk.split(/\r?\n/).forEach(function (l) {
        if (!l || l[0] === ':') return;
        var i = l.indexOf(':'), k = i < 0 ? l : l.slice(0, i), v = i < 0 ? '' : l.slice(i + 1).replace(/^ /, '');
        if (k === 'event') ev = v; else if (k === 'data') data.push(v);
      });
      if (data.length || ev !== 'message') out.push({ event: ev, data: data.join('\n') });
    });
    return { events: out, rest: rest };
  }
  // ---- labels / flags ----
  var FLAGS = {
    lost: { label: 'lost', sev: 3, hint: 'The tracker lost the object (empty mask).' },
    tiny: { label: 'tiny', sev: 3, hint: 'Mask is almost nothing.' },
    too_large: { label: 'too large', sev: 3, hint: 'Mask is much bigger than at the start (hand/background included?).' },
    multi_blob: { label: 'multi blob', sev: 2, hint: 'Mask has several separate parts.' },
    edge_touch: { label: 'edge', sev: 1, hint: 'Object touches the image border (partly cut off).' },
    bbox_jump: { label: 'jump', sev: 2, hint: 'Object position jumped between frames.' },
    area_jump: { label: 'size jump', sev: 2, hint: 'Object size changed suddenly.' },
    low_iou: { label: 'low overlap', sev: 2, hint: 'Mask does not match the previous frame well.' }
  };
  function flagInfo(f) { return FLAGS[f] || { label: String(f).replace(/_/g, ' '), sev: 1, hint: '' }; }
  function flagScore(l) { return (l.flags || []).reduce(function (s, f) { return s + flagInfo(f).sev; }, 0); }
  // flagged frames first (worst first), then the clean ones in frame order
  function sortLabels(labels) {
    return (labels || []).slice().sort(function (a, b) {
      var fa = (a.flags || []).length > 0, fb = (b.flags || []).length > 0;
      if (fa !== fb) return fa ? -1 : 1;
      if (fa && fb && flagScore(a) !== flagScore(b)) return flagScore(b) - flagScore(a);
      return a.fid < b.fid ? -1 : a.fid > b.fid ? 1 : 0;
    });
  }
  function labelCounts(labels) {
    var c = { total: 0, accepted: 0, rejected: 0, auto: 0, flagged: 0, kept: 0 };
    (labels || []).forEach(function (l) {
      c.total++; c[l.status] = (c[l.status] || 0) + 1;
      if ((l.flags || []).length) c.flagged++;
    });
    c.kept = c.accepted + c.auto;   // the dataset build uses auto + accepted
    return c;
  }
  function fidsInRange(sortedFids, a, b) {
    var i = sortedFids.indexOf(a), j = sortedFids.indexOf(b);
    if (i < 0 || j < 0) return [];
    if (i > j) { var t = i; i = j; j = t; }
    return sortedFids.slice(i, j + 1);
  }

  // ---- geometry ----
  function scalePoly(poly, sw, sh, dw, dh) {
    var kx = dw / sw, ky = dh / sh;
    return (poly || []).map(function (p) { return [p[0] * kx, p[1] * ky]; });
  }
  // pointer position inside a displayed image (rect = getBoundingClientRect) -> pixel in the source frame
  function clientToImage(cx, cy, rect, imgW, imgH) {
    var x = (cx - rect.left) / rect.width * imgW, y = (cy - rect.top) / rect.height * imgH;
    return { x: Math.max(0, Math.min(imgW, Math.round(x * 10) / 10)), y: Math.max(0, Math.min(imgH, Math.round(y * 10) / 10)) };
  }
  function polyCentroid(poly) {
    var a = 0, cx = 0, cy = 0, n = poly.length;
    for (var i = 0; i < n; i++) {
      var p = poly[i], q = poly[(i + 1) % n], f = p[0] * q[1] - q[0] * p[1];
      a += f; cx += (p[0] + q[0]) * f; cy += (p[1] + q[1]) * f;
    }
    if (Math.abs(a) < 1e-9) return { x: poly[0][0], y: poly[0][1] };
    return { x: cx / (3 * a), y: cy / (3 * a) };
  }
  // fit (w,h) into a max box keeping aspect; also caps the long side (frame uploads: max side 960)
  function fitSize(w, h, maxSide) {
    var s = Math.min(1, maxSide / Math.max(w, h));
    return { w: Math.round(w * s), h: Math.round(h * s) };
  }

  // ---- objects list ----
  function trainSession(o) { return (o.sessions || []).filter(function (s) { return s.role === 'train'; })[0] || null; }
  function valSession(o) { return (o.sessions || []).filter(function (s) { return s.role === 'val'; })[0] || null; }
  function objectStatus(o) {
    var t = trainSession(o), v = valSession(o);
    if (!t) return { key: 'new', text: 'No recording yet' };
    if (t.state === 'recording') return { key: 'recording', text: 'Recording not finished' };
    if (!t.selected) return { key: 'select', text: 'Selecting frames' };
    if (!t.labelled) return { key: 'outline', text: 'Needs an outline' };
    var kept = (t.accepted || 0) + (t.auto || 0);
    if (!kept) return { key: 'review', text: 'All frames rejected - re-label' };
    var vk = v ? (v.accepted || 0) + (v.auto || 0) : 0;
    return { key: 'ready', text: 'Ready to send: ' + kept + ' labelled frames' + (v ? (vk ? ' + ' + vk + ' validation' : ', validation not labelled') : ', no validation session') };
  }
  function nextStepFor(o) {
    var t = trainSession(o), v = valSession(o), k = objectStatus(o).key;
    if (k === 'new' || k === 'recording') return { step: 'record', role: 'train' };
    if (k === 'select') return { step: 'select' };
    if (k === 'outline') return { step: 'outline', role: 'train' };
    if (k === 'review') return { step: 'review', role: 'train' };
    if (v && v.selected && !v.labelled) return { step: 'outline', role: 'val' };
    return { step: 'send' };
  }
  function labelledFrames(o) { return (o.sessions || []).reduce(function (n, s) { return n + (s.accepted || 0) + (s.auto || 0); }, 0); }
  function isReady(o) { return objectStatus(o).key === 'ready'; }

  // ---- recording coaching ----
  var TIPS = ['Rotate it slowly - show every side', 'Tilt it up and down', 'Move it closer and farther', 'Change the background / move to a different spot', 'Keep only this object in view; no other objects'];
  var TIP_S = 7;
  function coachTip(elapsedS) { return TIPS[Math.floor(Math.max(0, elapsedS) / TIP_S) % TIPS.length]; }
  function lumaHint(mean) { return mean < 45 ? 'Too dark - add light' : mean > 225 ? 'Too bright - reduce glare' : ''; }
  function blurHint(sharp, ref) { return ref > 0 && sharp < ref * 0.35 ? 'Motion blur - move more slowly' : ''; }
  // variance of a 4-neighbour Laplacian on a gray image (cheap sharpness score)
  function lapVar(gray, w, h) {
    var n = 0, s = 0, s2 = 0;
    for (var y = 1; y < h - 1; y++) for (var x = 1; x < w - 1; x++) {
      var i = y * w + x, v = 4 * gray[i] - gray[i - 1] - gray[i + 1] - gray[i - w] - gray[i + w];
      s += v; s2 += v * v; n++;
    }
    return n ? s2 / n - (s / n) * (s / n) : 0;
  }
  function errText(status, body, fallback) {
    var m = body && (body.busy || body.error);
    if (status === 0) return 'Cannot reach the detector service. Is the yolo-cam-detector container running?';
    if (status === 409 && body && (body.busy || body.active_job)) return 'Another teaching job is running (' + (body.active_job || 'busy') + '). Wait for it to finish or cancel it, then try again.';
    if (status === 413) return 'That upload is too large for the server.';
    if (status === 502 || status === 503 || status === 504) return m ? String(m) : 'The detector service is not available right now (it may be restarting).';
    if (m) return String(m);
    return fallback || 'Request failed (HTTP ' + status + ').';
  }

  // ---- send to the company ----
  // usable label = what the company's dataset builder uses: accepted, or auto without "too_large"
  function usableLabel(l) { return !!l && (l.status === 'accepted' || (l.status === 'auto' && (l.flags || []).indexOf('too_large') < 0)); }
  function sendSummaryText(p) {
    if (!p) return '';
    return p.frames + ' labelled frames (' + p.train + ' training' + (p.val ? ', ' + p.val + ' validation' : ', no validation session') + ', ' + fmtBytes(p.bytes) + ')';
  }
  function sentRows(list) {
    return (list || []).map(function (s) { return { name: s.name, date: String(s.sent || '').replace('T', ' ').slice(0, 16), id: s.submission_id, frames: s.frames }; });
  }
  return { usableLabel: usableLabel, sendSummaryText: sendSummaryText, sentRows: sentRows, esc: esc, isActive: isActive, fmtDur: fmtDur, fmtEta: fmtEta, fmtBytes: fmtBytes, fmtPct: fmtPct, clampPct: clampPct, jobBadgeText: jobBadgeText,
    pickActiveJob: pickActiveJob, parseJobEvent: parseJobEvent, parseSSE: parseSSE,
    flagInfo: flagInfo, sortLabels: sortLabels, labelCounts: labelCounts, fidsInRange: fidsInRange, scalePoly: scalePoly, clientToImage: clientToImage, polyCentroid: polyCentroid,
    fitSize: fitSize, trainSession: trainSession, valSession: valSession, objectStatus: objectStatus,
    nextStepFor: nextStepFor, labelledFrames: labelledFrames, isReady: isReady, coachTip: coachTip, lumaHint: lumaHint, blurHint: blurHint, lapVar: lapVar, errText: errText, TIPS: TIPS, TIP_S: TIP_S };
});
