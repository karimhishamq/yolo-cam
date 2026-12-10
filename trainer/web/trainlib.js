/* Pure helpers for the Train UI (no DOM). UMD: window.TrainLib / require(). */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.TrainLib = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  var ACTIVE = ['queued', 'preparing', 'training', 'exporting'];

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
  var JOB_LABEL = { train: 'Training', select: 'Selecting frames', propagate: 'Labelling', dataset: 'Building dataset', benchmark: 'Benchmark' };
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
  // job to show on the dashboard after a reload: the active train job, else the newest train job
  function pickTrainJob(list) {
    var t = (list || []).filter(function (j) { return j.type === 'train'; });
    return t.filter(function (j) { return isActive(j.state); })[0] || t[0] || null;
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
  // live s/epoch vs the estimate: "running 12% faster/slower than estimated"
  function speedVsEstimate(liveSecPerEpoch, estSecPerEpoch) {
    if (!(liveSecPerEpoch > 0) || !(estSecPerEpoch > 0)) return { pct: null, text: 'waiting for the first epoch…', tone: 'idle' };
    var d = (estSecPerEpoch - liveSecPerEpoch) / estSecPerEpoch * 100, a = Math.abs(Math.round(d));
    if (a < 3) return { pct: 0, text: 'on schedule (matches the estimate)', tone: 'ok' };
    return d > 0 ? { pct: a, text: 'running ' + a + '% faster than estimated', tone: 'ok' } : { pct: -a, text: 'running ' + a + '% slower than estimated', tone: a > 25 ? 'warn' : 'ok' };
  }
  // history -> series for the charts
  function chartSeries(history) {
    var h = history || [], pick = function (f) { return h.map(function (r) { var v = f(r); return v == null || !isFinite(v) ? null : v; }); };
    return {
      epochs: h.map(function (r) { return r.epoch; }),
      loss: { box: pick(function (r) { return r.loss && r.loss.box; }), seg: pick(function (r) { return r.loss && r.loss.seg; }), cls: pick(function (r) { return r.loss && r.loss.cls; }) },
      valLoss: { box: pick(function (r) { return r.val_loss && r.val_loss.box; }), seg: pick(function (r) { return r.val_loss && r.val_loss.seg; }) },
      map: { box50: pick(function (r) { return r.metrics && r.metrics.mAP50_box; }), box: pick(function (r) { return r.metrics && r.metrics.mAP50_95_box; }),
             mask50: pick(function (r) { return r.metrics && r.metrics.mAP50_mask; }), mask: pick(function (r) { return r.metrics && r.metrics.mAP50_95_mask; }) }
    };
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
    return { key: 'ready', text: 'Ready: ' + kept + ' labelled frames' + (v ? (vk ? ' + ' + vk + ' validation' : ', validation not labelled') : ', no validation session') };
  }
  function nextStepFor(o) {
    var t = trainSession(o), v = valSession(o), k = objectStatus(o).key;
    if (k === 'new' || k === 'recording') return { step: 'record', role: 'train' };
    if (k === 'select') return { step: 'select' };
    if (k === 'outline') return { step: 'outline', role: 'train' };
    if (k === 'review') return { step: 'review', role: 'train' };
    if (v && v.selected && !v.labelled) return { step: 'outline', role: 'val' };
    return { step: 'review', role: 'train' };
  }
  function labelledFrames(o) { return (o.sessions || []).reduce(function (n, s) { return n + (s.accepted || 0) + (s.auto || 0); }, 0); }
  function isReady(o) { return objectStatus(o).key === 'ready'; }

  // ---- training estimate ----
  // rough pre-build count: real frames + copy-paste copies + bg-only fraction
  function approxTrainImages(objs, aug) {
    var cp = aug && aug.copy_paste_per_image != null ? +aug.copy_paste_per_image : 3, bg = aug && aug.bg_only_fraction != null ? +aug.bg_only_fraction : 0.1;
    var real = objs.reduce(function (n, o) { var t = trainSession(o); return n + (t ? (t.accepted || 0) + (t.auto || 0) : 0); }, 0);
    var n = Math.round(real * (1 + cp));
    return n + Math.round(n * bg);
  }
  function approxValImages(objs) {
    return objs.reduce(function (n, o) { var v = valSession(o); return n + (v ? (v.accepted || 0) + (v.auto || 0) : 0); }, 0);
  }
  // advisory warnings before the build (per-object counts) - the server adds its own after the build
  function classWarnings(objs) {
    var w = [], counts = objs.map(function (o) { var t = trainSession(o); return { name: o.name, n: t ? (t.accepted || 0) + (t.auto || 0) : 0, hasVal: !!valSession(o) && (valSession(o).accepted || 0) + (valSession(o).auto || 0) > 0 }; });
    counts.forEach(function (c) {
      if (c.n < 20) w.push('"' + c.name + '": only ' + c.n + ' labelled frames (20+ recommended).');
      if (!c.hasVal) w.push('"' + c.name + '": no labelled validation session - validation falls back to the end of the training clip (same background, optimistic scores).');
    });
    var ns = counts.map(function (c) { return c.n; }).filter(function (n) { return n > 0; });
    if (ns.length > 1 && Math.max.apply(null, ns) > 3 * Math.min.apply(null, ns)) w.push('Classes are imbalanced (more than 3x difference in labelled frames).');
    w.push('Other objects of the same kind visible in your frames are NOT labelled and will confuse the model - keep only one in view.');
    return w;
  }
  // GET /estimate response -> what the card shows
  function estimateView(est, extra) {
    if (!est) return null;
    var pf = est.preflight || {}, warn = [];
    if (!est.measured) warn.push('Estimate uses a conservative default - run "Benchmark my machine" for a measured figure.');
    (pf.errors || []).forEach(function (e) { warn.push('Not enough resources: ' + e); });
    (pf.warnings || []).forEach(function (e) { warn.push(e); });
    (extra || []).forEach(function (e) { warn.push(e); });
    return {
      minutes: est.minutes_total, text: est.minutes_total == null ? '–' : (est.minutes_total < 1 ? '< 1 min' : fmtDur(est.seconds_total != null ? est.seconds_total : est.minutes_total * 60)),
      measured: !!est.measured, badge: est.measured ? 'measured' : 'default estimate', secPerEpoch: est.sec_per_epoch, itersPerEpoch: est.iters_per_epoch,
      memOk: pf.ok !== false, memText: pf.est_need_mb != null ? 'needs ~' + Math.round(pf.est_need_mb) + ' MB, ' + Math.round(pf.free_mem_mb || 0) + ' MB free' : '', warnings: warn
    };
  }

  // ---- recording coaching ----
  var TIPS = ['Rotate it slowly - show every side', 'Tilt it up and down', 'Move it closer and farther', 'Change the background / move to a different spot', 'Keep only this object in view; no other objects'];
  // ---- publish to the update server ----
  // model key = stable name of a model line ("pen-mouse"); same rule as the update server: [a-z0-9-], max 40
  function modelKey(name) {
    var s = String(name || '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40).replace(/-+$/, '');
    return s || 'model';
  }
  function validKey(k) { return /^[a-z0-9][a-z0-9-]{0,39}$/.test(String(k || '')); }
  // "a, b ,,a" -> ["a","b"] (empty = all customers)
  function parseCustomers(s) {
    var out = [];
    String(s || '').split(',').forEach(function (c) { c = c.trim(); if (c && out.indexOf(c) < 0) out.push(c); });
    return out;
  }
  // installed models of one customer vs the latest release of each key: "pen-mouse r2 (latest r3)"
  function installedText(installed, latestByKey) {
    if (!installed || !installed.length) return 'none';
    return installed.map(function (i) {
      var lat = latestByKey && latestByKey[i.key];
      return i.key + ' r' + i.release + (lat && lat !== i.release ? (i.release < lat ? ' (latest r' + lat + ')' : ' (newer than published r' + lat + ')') : '');
    }).join(', ');
  }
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
    if (status === 0) return 'Cannot reach the trainer service. Is the yolo-cam-trainer container running?';
    if (status === 409 && body && (body.busy || body.active_job)) return 'Another job is running (' + (body.active_job || 'busy') + '). Wait for it to finish or cancel it, then try again.';
    if (status === 413) return 'That upload is too large for the server.';
    if (status === 502 || status === 503 || status === 504) return m ? String(m) : 'The trainer service is not available right now (it may be restarting).';
    if (m) return String(m);
    return fallback || 'Request failed (HTTP ' + status + ').';
  }

  return { esc: esc, isActive: isActive, fmtDur: fmtDur, fmtEta: fmtEta, fmtBytes: fmtBytes, fmtPct: fmtPct, clampPct: clampPct, jobBadgeText: jobBadgeText,
    pickActiveJob: pickActiveJob, pickTrainJob: pickTrainJob, parseJobEvent: parseJobEvent, parseSSE: parseSSE, speedVsEstimate: speedVsEstimate, chartSeries: chartSeries,
    flagInfo: flagInfo, sortLabels: sortLabels, labelCounts: labelCounts, fidsInRange: fidsInRange, scalePoly: scalePoly, clientToImage: clientToImage, polyCentroid: polyCentroid,
    fitSize: fitSize, trainSession: trainSession, valSession: valSession, objectStatus: objectStatus,
    nextStepFor: nextStepFor, labelledFrames: labelledFrames, isReady: isReady, approxTrainImages: approxTrainImages, approxValImages: approxValImages,
    classWarnings: classWarnings, estimateView: estimateView, coachTip: coachTip, lumaHint: lumaHint, blurHint: blurHint, lapVar: lapVar, errText: errText, modelKey: modelKey, validKey: validKey, parseCustomers: parseCustomers, installedText: installedText, TIPS: TIPS, TIP_S: TIP_S };
});
