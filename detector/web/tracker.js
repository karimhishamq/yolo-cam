/* Temporal tracker: dedupe + gated association + hysteresis + class voting + time-based smoothing. Pure, dependency-free. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.Tracker = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  var N = 64;
  // tau: box smoothing (ms); polyMul: extra smoothing factor for the polygon when the object is steady;
  // grace/graceFrames: coast time = max(ms, frames * measured frame interval); lowFactor: server conf = slider*lowFactor;
  // confirm: hits (of last 3 frames) before showing; showFactor: show when smoothed conf >= slider*showFactor.
  var PRESETS = {
    low:    { tau: 50,  polyMul: 3, grace: 250, graceFrames: 2, lowFactor: 0.75, confirm: 1, showFactor: 1.0 },
    medium: { tau: 90,  polyMul: 8, grace: 500, graceFrames: 4, lowFactor: 0.6,  confirm: 2, showFactor: 0.9 },
    high:   { tau: 150, polyMul: 10, grace: 900, graceFrames: 6, lowFactor: 0.5,  confirm: 3, showFactor: 0.85 }
  };
  var WINDOW = 3, CONF_ALPHA = 0.4, VOTE_DECAY = 0.95, VOTE_EPS = 0.02, SWITCH = 2, DWELL_MS = 1000;
  var DUP_SAME = 0.6, DUP_ANY = 0.75, MERGE_SAME = 0.6, MERGE_ANY = 0.75, FADE_IN_MS = 120, ALPHA0 = 0.35;

  function fin(x) { return typeof x === 'number' && isFinite(x); }
  function iou(a, b) {
    var iw = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), ih = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    if (iw <= 0 || ih <= 0) return 0;
    var i = iw * ih, u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
    return u > 0 ? i / u : 0;
  }
  function signedArea(p) {
    var s = 0;
    for (var i = 0; i < p.length; i++) { var q = p[(i + 1) % p.length]; s += p[i][0] * q[1] - q[0] * p[i][1]; }
    return s / 2;
  }
  // Resample closed polygon to n points by arc length; normalized to positive signed area. null if degenerate.
  function resample(poly, n) {
    n = n || N;
    if (!Array.isArray(poly)) return null;
    var p = [];
    poly.forEach(function (q) { if (Array.isArray(q) && fin(+q[0]) && fin(+q[1]) && q[0] !== null && q[1] !== null) p.push([+q[0], +q[1]]); });
    if (p.length < 3) return null;
    if (signedArea(p) < 0) p.reverse();
    var cum = [0], m = p.length;
    for (var i = 0; i < m; i++) { var q2 = p[(i + 1) % m]; cum.push(cum[i] + Math.hypot(q2[0] - p[i][0], q2[1] - p[i][1])); }
    var L = cum[m];
    if (!(L > 1e-6)) return null;
    var out = [], j = 0;
    for (var k = 0; k < n; k++) {
      var s = k * L / n;
      while (j < m - 1 && cum[j + 1] < s) j++;
      var seg = cum[j + 1] - cum[j], t = seg > 0 ? (s - cum[j]) / seg : 0, a = p[j], b = p[(j + 1) % m];
      out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
    }
    return out;
  }
  function align(target, ref) {
    var best = 0, bd = Infinity, n = target.length;
    for (var s = 0; s < n; s++) {
      var d = 0;
      for (var i = 0; i < n; i++) { var a = target[(i + s) % n], b = ref[i]; d += (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]); }
      if (d < bd) { bd = d; best = s; }
    }
    if (!best) return target;
    var o = []; for (var i2 = 0; i2 < n; i2++) o.push(target[(i2 + best) % n]);
    return o;
  }

  function create(opts) {
    var cfg = Object.assign({ stability: 'medium', threshold: 0.35, classThreshold: null, exclude: [], iouSame: 0.3, iouDiff: 0.5 }, opts || {});
    var tracks = [], nextId = 1, lastUpdate = null, dtAvg = 150;
    function P() { return PRESETS[cfg.stability] || PRESETS.medium; }
    // per-object thresholds (custom models from a V5 trainer): cfg.classThreshold[cls] replaces the slider for that class
    function thr(c) { var m = cfg.classThreshold; return m && c != null && fin(m[c]) ? m[c] : cfg.threshold; }
    function low(c) { return thr(c) * P().lowFactor; }
    function isEx(c) { return cfg.exclude.indexOf(c) >= 0; }
    function grace() { return Math.max(P().grace, P().graceFrames * dtAvg); }
    function hiConf(c) { var t = thr(c); return t + 0.4 * (1 - t); }
    function boxOf(d) { return [d.x1, d.y1, d.x2, d.y2]; }

    function vote(t, d, now) {
      Object.keys(t.votes).forEach(function (k) { t.votes[k] *= VOTE_DECAY; if (t.votes[k] < VOTE_EPS) delete t.votes[k]; });
      t.votes[d.cls] = (t.votes[d.cls] || 0) + d.conf; t.names[d.cls] = d.name;
      var cur = t.votes[t.cls] || 0, best = t.cls, bv = cur;
      Object.keys(t.votes).forEach(function (k) { if (t.votes[k] > bv) { best = +k; bv = t.votes[k]; } });
      if (best !== t.cls && bv > cur * SWITCH && (cur < VOTE_EPS * 2 || now - t.clsAt >= DWELL_MS)) { t.cls = best; t.clsAt = now; }
    }
    function setTarget(t, d, now, first) {
      var nb = boxOf(d);
      if (first) { t.box = nb.slice(); t.vx = t.vy = 0; }
      else {
        var dtm = Math.max(1, now - t.tBox), ox = ((nb[0] + nb[2]) - (t.boxT[0] + t.boxT[2])) / 2, oy = ((nb[1] + nb[3]) - (t.boxT[1] + t.boxT[3])) / 2;
        var vx = ox / dtm, vy = oy / dtm;
        if (Math.hypot(ox, oy) < 2) { vx = 0; vy = 0; }  // dead zone: box noise on static objects is not motion
        t.vx = 0.65 * t.vx + 0.35 * vx; t.vy = 0.65 * t.vy + 0.35 * vy;
      }
      t.boxT = nb; t.tBox = now;
      var r = resample(d.poly, N);
      if (r) {
        if (t.poly && t.polyT) r = align(r, t.polyT);
        t.polyT = r; if (!t.poly) t.poly = r.map(function (q) { return q.slice(); });
      } else { t.polyT = null; t.poly = null; }
    }
    function dedupe(dets) {
      var s = dets.slice().sort(function (a, b) { return b.conf - a.conf; }), keep = [];
      s.forEach(function (d) {
        var b = boxOf(d);
        for (var i = 0; i < keep.length; i++) {
          var v = iou(boxOf(keep[i]), b);
          if (v > (keep[i].cls === d.cls ? DUP_SAME : DUP_ANY)) return;
        }
        keep.push(d);
      });
      return keep;
    }
    function predicted(t, now) {
      var e = Math.min(Math.max(0, now - t.tBox), 1.5 * dtAvg), b = t.boxT;
      return [b[0] + t.vx * e, b[1] + t.vy * e, b[2] + t.vx * e, b[3] + t.vy * e];
    }
    function score(t, d, now) {
      var db = boxOf(d), same = d.cls === t.cls || t.votes[d.cls] > 0;
      var v = Math.max(iou(t.boxT, db), iou(predicted(t, now), db));
      var thr = same ? cfg.iouSame : cfg.iouDiff;
      if (v < thr && same) {  // gate: close centre + similar size still counts (fast motion / box size change)
        var tw = t.boxT[2] - t.boxT[0], th = t.boxT[3] - t.boxT[1], dw = db[2] - db[0], dh = db[3] - db[1];
        var pb = predicted(t, now), dcx = (db[0] + db[2] - pb[0] - pb[2]) / 2, dcy = (db[1] + db[3] - pb[1] - pb[3]) / 2;
        var ar = (dw * dh) / Math.max(1e-6, tw * th);
        if (Math.hypot(dcx, dcy) < 0.6 * Math.max(tw, th, dw, dh) && ar > 0.5 && ar < 2 && d.cls === t.cls) return thr + 0.001 + 0.05 * (1 - Math.hypot(dcx, dcy) / Math.max(tw, th, dw, dh));
        return -1;
      }
      return v >= thr ? v : -1;
    }
    function rank(t) { return (t.shown ? 10 : 0) + t.conf + Math.min(t.age, 20) * 0.01; }
    function merge() {
      var drop = {};
      for (var i = 0; i < tracks.length; i++) for (var j = i + 1; j < tracks.length; j++) {
        if (drop[i] || drop[j]) continue;
        var a = tracks[i], b = tracks[j], v = iou(a.boxT, b.boxT);
        if (v > (a.cls === b.cls ? MERGE_SAME : MERGE_ANY)) {
          var loser = rank(a) >= rank(b) ? j : i, win = loser === j ? a : b, lo = tracks[loser];
          if (!win.shown && lo.shown) { win.shown = true; win.alpha = lo.alpha; win.box = lo.box.slice(); win.poly = lo.poly; win.lastStep = lo.lastStep; }
          drop[loser] = true;
        }
      }
      if (Object.keys(drop).length) tracks = tracks.filter(function (t, i) { return !drop[i]; });
    }
    function update(dets, now) {
      if (!fin(now)) return;
      if (lastUpdate != null) { var dt = now - lastUpdate; if (dt > 15) dtAvg = 0.7 * dtAvg + 0.3 * Math.min(dt, 1500); }
      lastUpdate = now;
      dets = (Array.isArray(dets) ? dets : []).filter(function (d) {
        return d && fin(d.conf) && fin(d.x1) && fin(d.y1) && fin(d.x2) && fin(d.y2) && d.x2 > d.x1 && d.y2 > d.y1 && fin(d.cls) && !isEx(d.cls);
      });
      dets = dedupe(dets);
      var pairs = [];
      tracks.forEach(function (t, ti) {
        dets.forEach(function (d, di) {
          var v = score(t, d, now);
          if (v >= 0) pairs.push([v + (d.cls === t.cls ? 0.2 : 0), ti, di]);
        });
      });
      pairs.sort(function (a, b) { return b[0] - a[0]; });
      var tu = {}, du = {};
      pairs.forEach(function (p) {
        if (tu[p[1]] || du[p[2]]) return;
        tu[p[1]] = du[p[2]] = true;
        var t = tracks[p[1]], d = dets[p[2]];
        t.hits.push(true); t.hits.shift(); t.age++;
        t.conf += CONF_ALPHA * (d.conf - t.conf); t.lastConf = d.conf;
        vote(t, d, now); setTarget(t, d, now, false);
        t.lastSeen = now;
        if (t.conf >= low(t.cls)) t.missedAt = null; else if (t.missedAt == null) t.missedAt = now;
      });
      tracks.forEach(function (t, ti) {
        if (tu[ti]) return;
        t.hits.push(false); t.hits.shift(); t.age++;
        if (t.missedAt == null) t.missedAt = now;
      });
      var existing = tracks.slice();
      dets.forEach(function (d, di) {
        if (du[di]) return;
        var b = boxOf(d);
        for (var i = 0; i < existing.length; i++) if (iou(existing[i].boxT, b) > 0.5) return;  // overlaps a live track: duplicate, not a new object
        var t = { id: nextId++, hits: [false, false, true], age: 1, conf: d.conf, lastConf: d.conf, votes: {}, names: {}, cls: d.cls, clsAt: now,
          shown: false, missedAt: null, lastSeen: now, born: now, lastStep: now, box: null, boxT: null, tBox: now, vx: 0, vy: 0, alpha: ALPHA0, poly: null, polyT: null };
        t.votes[d.cls] = d.conf; t.names[d.cls] = d.name;
        setTarget(t, d, now, true);
        tracks.push(t);
      });
      merge();
      var pr = P();
      tracks.forEach(function (t) {
        if (!t.shown && t.missedAt == null) {
          var h = t.hits.reduce(function (a, b) { return a + (b ? 1 : 0); }, 0);
          var th = thr(t.cls);
          if (t.conf >= th * pr.showFactor && (h >= pr.confirm || t.lastConf >= hiConf(t.cls) && t.conf >= th)) { t.shown = true; t.lastStep = now; t.alpha = ALPHA0; }
        }
      });
      prune(now);
    }
    function prune(now) {
      var G = grace();
      tracks = tracks.filter(function (t) {
        if (isEx(t.cls)) return false;
        if (t.shown) return t.missedAt == null || now - t.missedAt <= G;
        return t.age <= WINDOW && now - t.lastSeen <= Math.max(400, 2.5 * dtAvg);
      });
    }
    function step(now) {
      if (!fin(now)) return;
      prune(now);
      var pr = P(), G = grace(), hold = G * 0.5;
      tracks.forEach(function (t) {
        var dt = Math.max(0, now - t.lastStep); t.lastStep = now;
        if (!t.shown || dt === 0) return;
        var up = t.missedAt == null || now - t.missedAt < hold;
        t.alpha = up ? Math.min(1, t.alpha + dt / FADE_IN_MS) : Math.max(0, t.alpha - dt / Math.max(1, G - hold));
        var e = Math.min(Math.max(0, now - t.tBox) + 0.5 * dtAvg, 1.5 * dtAvg), // extrapolate only real motion (ramped in), never box noise
           gain = Math.min(1, Math.max(0, (Math.hypot(t.vx, t.vy) * dtAvg - 3) / 4)), ex = t.vx * e * gain, ey = t.vy * e * gain;
        var tgt = [t.boxT[0] + ex, t.boxT[1] + ey, t.boxT[2] + ex, t.boxT[3] + ey];
        var tau = pr.tau;
        if (iou(t.box, tgt) < 0.5) tau = tau / 3;
        var a = 1 - Math.exp(-dt / tau);
        for (var i = 0; i < 4; i++) t.box[i] += a * (tgt[i] - t.box[i]);
        if (t.poly && t.polyT) {
          var sf = Math.min(1, Math.max(0, (12 - Math.hypot(t.vx, t.vy) * dtAvg) / 8)), pm = 1.5 + (pr.polyMul - 1.5) * sf;  // slower polygon smoothing the steadier the object
          var ap = 1 - Math.exp(-dt / (tau * pm));
          for (var k = 0; k < t.poly.length; k++) {
            t.poly[k][0] += ap * (t.polyT[k][0] + ex - t.poly[k][0]); t.poly[k][1] += ap * (t.polyT[k][1] + ey - t.poly[k][1]);
          }
        }
      });
    }
    function visible(now) {
      return tracks.filter(function (t) { return t.shown && !isEx(t.cls) && t.alpha > 0.01; }).map(function (t) {
        return { id: t.id, cls: t.cls, name: t.names[t.cls], conf: t.conf, alpha: t.alpha,
          box: t.box.slice(), poly: t.poly ? t.poly.map(function (q) { return q.slice(); }) : null };
      });
    }
    return {
      update: update, step: step, visible: visible,
      reset: function () { tracks = []; lastUpdate = null; },
      configure: function (o) { Object.assign(cfg, o); if (o && o.exclude) prune(0); },
      lowThreshold: low, preset: P, count: function () { return tracks.length; }, graceMs: grace
    };
  }
  return { create: create, resample: resample, align: align, iou: iou, signedArea: signedArea, PRESETS: PRESETS, N: N };
});
