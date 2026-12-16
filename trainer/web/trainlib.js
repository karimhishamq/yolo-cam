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
  function fmtDate(iso) { return iso ? String(iso).replace('T', ' ').slice(0, 16) : '–'; }
  // "Last check" on the Objects page: time only when it is today, else date + time. Compared in the timestamp's own
  // calendar (the trainer stamps UTC "...Z"; pass now as an ISO string in the same zone, e.g. new Date().toISOString()).
  function fmtCheckTime(iso, nowIso) {
    if (!iso) return 'not yet';
    var d = fmtDate(iso);
    return nowIso && String(nowIso).slice(0, 10) === String(iso).slice(0, 10) ? d.slice(11) : d;
  }
  function fmtPct(p) { return p == null || !isFinite(p) ? '–' : (p < 10 ? p.toFixed(1) : Math.round(p)) + '%'; }
  function clampPct(p) { return p == null || !isFinite(p) ? 0 : Math.max(0, Math.min(100, p)); }

  // ---- jobs ----
  var JOB_LABEL = { train: 'Training', dataset: 'Building dataset', benchmark: 'Benchmark', library: 'Fetching photos' };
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

  // ---- objects list (objects received from customers through the update server) ----
  function trainSession(o) { return (o.sessions || []).filter(function (s) { return s.role === 'train'; })[0] || null; }
  function valSession(o) { return (o.sessions || []).filter(function (s) { return s.role === 'val'; })[0] || null; }
  function objectStatus(o) {
    var t = trainSession(o), v = valSession(o);
    if (!t || !t.selected || !t.labelled) return { key: 'empty', text: 'No labelled training frames' };
    var kept = (t.accepted || 0) + (t.auto || 0);
    if (!kept) return { key: 'empty', text: 'No usable labels' };
    var vk = v ? (v.accepted || 0) + (v.auto || 0) : 0;
    return { key: 'ready', text: 'Ready: ' + kept + ' labelled frames' + (v ? (vk ? ' + ' + vk + ' validation' : ', validation not labelled') : ', no validation session') };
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
    var names = {}, dup = [];
    objs.forEach(function (o) { var k = String(o.class_name || o.name).toLowerCase(); if (names[k]) dup.push(o.class_name || o.name); names[k] = 1; });
    if (dup.length) w.push('Several selected objects are called "' + dup[0] + '": they are numbered in the model ("pen", "pen2", "pen3"...).');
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
  function errText(status, body, fallback) {
    var m = body && (body.busy || body.error);
    if (status === 0) return 'Cannot reach the trainer service. Is the yolo-cam-trainer container running?';
    if (status === 409 && body && (body.busy || body.active_job)) return 'Another job is running (' + (body.active_job || 'busy') + '). Wait for it to finish or cancel it, then try again.';
    if (status === 413) return 'That upload is too large for the server.';
    if (status === 502 || status === 503 || status === 504) return m ? String(m) : 'The trainer service is not available right now (it may be restarting).';
    if (m) return String(m);
    return fallback || 'Request failed (HTTP ' + status + ').';
  }

  // per-session counts for the Objects page: "train 48 labelled / 60 frames · validation 30 / 40"
  function sessionSummary(o) {
    return (o.sessions || []).map(function (s) {
      return (s.role === 'val' ? 'validation' : 'train') + ' ' + ((s.accepted || 0) + (s.auto || 0)) + ' labelled / ' + (s.frames || s.selected || 0) + ' frames';
    }).join(' · ') || 'no sessions';
  }
  // the object picker / lists: "Pen · acme"
  function objectLabel(o) { return (o.name || o.id) + (o.customer ? ' · ' + o.customer : ''); }

  // Results card "Detection thresholds": per-object confidence thresholds computed after training (meta.thresholds +
  // meta.threshold_info). null for models trained before V5 (nothing to show).
  var THR_STATUS = { ok: 'ok', not_enough_data: 'too few validation instances - default used', no_detections: 'not found on validation images - default used' };
  var HELD_OUT_NOTE = 'estimated on frames from the training recording - record a validation video on another background for a reliable value';
  function thresholdView(m) {
    var info = m && m.threshold_info, thr = (m && m.thresholds) || {};
    if (!info || typeof info !== 'object') return null;
    if (info.error && !Object.keys(thr).length) return { rows: [], error: 'Could not be computed (' + info.error + '). Detectors use their Conf slider for this model.', note: '' };
    var cls = (m.classes && m.classes.length ? m.classes : Object.keys(thr));
    var rows = cls.filter(function (n) { return thr[n] != null || (info.classes && info.classes[n]); }).map(function (n) {
      var c = (info.classes && info.classes[n]) || {};
      return { cls: n, threshold: thr[n] != null ? thr[n] : c.threshold, precision: c.precision, recall: c.recall, instances: c.val_instances,
        status: c.status || 'ok', statusText: THR_STATUS[c.status] || c.status || 'ok', heldOut: (c.basis || info.basis) === 'held_out_frames' };
    });
    var held = info.basis === 'held_out_frames' || rows.some(function (r) { return r.heldOut; });
    return { rows: rows, error: '', note: held ? HELD_OUT_NOTE : '' };
  }

  // Results card "Test (held-out frames)" (V6): the final model run once on real frames never used for training, epoch
  // selection or thresholds (meta.test_info). Rows: "found 47/50 · 1 false", precision, recall, basis note. warn: classes
  // whose test recall is more than 0.15 below their validation recall (threshold_info, else the overall val recall).
  var TEST_BASIS = { separate_session: 'separate recording', time_block: 'separate time block' };
  var TEST_NONE = { too_few: 'too few frames for a test set', off: 'no test set' };
  function testView(m) {
    var info = m && m.test_info;
    if (!info || typeof info !== 'object') return { rows: [], warn: [], none: 'No test set (trained before V6).' };
    if (info.error) return { rows: [], warn: [], none: 'Could not be computed (' + info.error + ').' };
    var cls = info.classes || {}, names = (m.classes && m.classes.length ? m.classes : Object.keys(cls)).filter(function (n) { return cls[n]; });
    var tci = (m.threshold_info && m.threshold_info.classes) || {}, met = m.metrics || {};
    var overall = met.recall_mask != null ? met.recall_mask : met.recall_box;
    var rows = names.map(function (n) {
      var c = cls[n], ok = c.status === 'ok';
      var valR = tci[n] && tci[n].recall != null ? tci[n].recall : overall;
      return { cls: n, ok: ok, text: ok ? 'found ' + c.found + '/' + c.instances + (c.false ? ' · ' + c.false + ' false' : '') : (TEST_NONE[c.status] || TEST_NONE.off),
        precision: ok ? c.precision : null, recall: ok ? c.recall : null, threshold: ok ? c.threshold : null, basis: ok ? (TEST_BASIS[c.basis] || c.basis || '') : '',
        valRecall: valR != null && isFinite(valR) ? +valR : null,
        worse: ok && c.recall != null && valR != null && isFinite(valR) && +valR - c.recall > 0.15 };
    });
    if (!info.images || !rows.some(function (r) { return r.ok; })) {
      var st = names.map(function (n) { return cls[n].status; }), all = function (k) { return st.length && st.every(function (x) { return x === k; }); };
      return { rows: [], warn: [], none: 'No test set (' + (all('off') ? 'turned off for this dataset' : all('too_few') ? 'too few frames' : 'turned off or too few frames') + ').' };
    }
    return { rows: rows, warn: rows.filter(function (r) { return r.worse; }).map(function (r) { return r.cls; }), none: '' };
  }

  // ---- Backgrounds tab (photo library) ----
  // "Fetch photos" count: whole number 1..3000; empty / junk -> 1000
  function fetchCount(v) {
    var n = Math.round(+v);
    if (v === '' || v == null || !isFinite(n)) return 1000;
    return Math.max(1, Math.min(3000, n));
  }
  // clicking a picture: approve it, or take an approval back (rejecting is its own button: it deletes the file)
  function toggleState(state) { return state === 'approved' ? 'pending' : 'approved'; }
  // tooltip / caption of one library photo
  function photoInfo(p) {
    if (!p) return '';
    var parts = [p.state === 'filtered' && p.reason ? 'Filtered: ' + p.reason : p.state];
    if (p.note) parts.push(p.note);
    if (p.coco && p.coco.length) parts.push('seen: ' + p.coco.join(', '));
    if (p.w && p.h) parts.push(p.w + 'x' + p.h);
    return parts.join(' · ');
  }
  function pageText(r) {
    if (!r || !r.total) return 'No photos';
    return 'Page ' + (r.page + 1) + ' of ' + r.pages + ' (' + r.total + ' photo' + (r.total === 1 ? '' : 's') + ')';
  }
  // final result of a fetch job -> one line
  function fetchResultText(res) {
    if (!res) return '';
    var t = 'Added ' + (res.added || 0) + ' photo' + (res.added === 1 ? '' : 's') + ' for review';
    if (res.filtered) t += ', ' + res.filtered + ' filtered';
    if (res.skipped) t += ', ' + res.skipped + ' skipped';
    t += '.';
    if (res.person_check && res.person_check !== 'ok') t += ' People check ' + res.person_check + ' - look at every photo carefully.';
    return t;
  }

  return { fetchCount: fetchCount, toggleState: toggleState, photoInfo: photoInfo, pageText: pageText, fetchResultText: fetchResultText, thresholdView: thresholdView, testView: testView, esc: esc, isActive: isActive, fmtDur: fmtDur, fmtEta: fmtEta, fmtBytes: fmtBytes, fmtPct: fmtPct, fmtDate: fmtDate, fmtCheckTime: fmtCheckTime, clampPct: clampPct, jobBadgeText: jobBadgeText,
    pickActiveJob: pickActiveJob, pickTrainJob: pickTrainJob, parseJobEvent: parseJobEvent, parseSSE: parseSSE, speedVsEstimate: speedVsEstimate, chartSeries: chartSeries,
    trainSession: trainSession, valSession: valSession, objectStatus: objectStatus, sessionSummary: sessionSummary, objectLabel: objectLabel,
    labelledFrames: labelledFrames, isReady: isReady, approxTrainImages: approxTrainImages, approxValImages: approxValImages,
    classWarnings: classWarnings, estimateView: estimateView, errText: errText, modelKey: modelKey, validKey: validKey, parseCustomers: parseCustomers, installedText: installedText };
});
