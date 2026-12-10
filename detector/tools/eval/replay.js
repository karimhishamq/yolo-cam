#!/usr/bin/env node
/* Offline replay of recorded detector replies through the client tracker (same logic as web/app.js).
 * node replay.js [--tracker ../../web/tracker.js] [--stab low|medium|high] [--thr 0.35,0.5] [--ex 0|none|both]   (defaults come from the recording's meta) file1.json file2.json ...
 * Recording format: {meta:{model,...},frames:[{t:<ms>,r:{w,h,dets:[...]}}]}  (page "Record 20s" in ?debug=1 and tests/eval/rec.py write it).
 */
'use strict';
const fs = require('fs'), path = require('path');
const args = process.argv.slice(2), opt = { tracker: path.join(__dirname, '../../web/tracker.js'), stab: null, thr: null, ex: null, json: false }, files = [];
for (let i = 0; i < args.length; i++) {
  if (args[i].startsWith('--')) { const k = args[i].slice(2); if (k === 'json') opt.json = true; else opt[k] = args[++i]; } else files.push(args[i]);
}
const Tracker = require(path.resolve(opt.tracker));
const GRID = 1000 / 60, GT_LOW = 0.15;
const iou = Tracker.iou;
const bx = d => [d.x1, d.y1, d.x2, d.y2];
const mean = a => a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0;

function gtObjects(frames, ex, S) {
  // offline ground truth: IoU-chained persisting detections at low conf, class-agnostic, duplicates (IoU>0.6) suppressed
  const open = [], all = [];
  frames.forEach((f, fi) => {
    let ds = f.r.dets.filter(d => d.conf >= GT_LOW && ex.indexOf(d.cls) < 0).sort((a, b) => b.conf - a.conf), keep = [];
    ds.forEach(d => { if (!keep.some(k => iou(bx(k), bx(d)) > 0.6)) keep.push(d); });
    const pairs = [];
    open.forEach((o, oi) => { if (fi - o.lastF <= 4) keep.forEach((d, di) => { const v = iou(o.lastBox, bx(d)); if (v >= 0.3) pairs.push([v, oi, di]); }); });
    pairs.sort((a, b) => b[0] - a[0]);
    const ou = {}, du = {};
    pairs.forEach(p => {
      if (ou[p[1]] || du[p[2]]) return; ou[p[1]] = du[p[2]] = true;
      const o = open[p[1]], d = keep[p[2]]; o.lastBox = bx(d); o.lastF = fi; o.dets.push({ fi, d });
    });
    keep.forEach((d, di) => { if (!du[di]) { const o = { lastBox: bx(d), lastF: fi, dets: [{ fi, d }] }; open.push(o); all.push(o); } });
  });
  return all.filter(o => o.dets.length >= 10 && o.dets.filter(x => x.d.conf >= S).length >= 3);
}

function simulate(frames, S, stab, ex) {
  const T = Tracker.create({ stability: stab, threshold: S, exclude: ex });
  const lowF = T.preset().lowFactor;
  const t0 = frames[0].t, tEnd = frames[frames.length - 1].t;
  const ticks = [];
  let fi = 0;
  const frameSnap = [];
  for (let t = t0; t <= tEnd; t += GRID) {
    while (fi < frames.length && frames[fi].t <= t) {
      const ds = frames[fi].r.dets.filter(d => d.conf >= S * lowF);
      T.update(ds, frames[fi].t);
      fi++;
    }
    T.step(t);
    const vis = T.visible(t).filter(o => ex.indexOf(o.cls) < 0);
    const snap = { t, fi: fi - 1, vis: vis.map(o => ({ id: o.id, cls: o.cls, alpha: o.alpha, box: o.box, poly: o.poly })) };
    ticks.push(snap);
  }
  return ticks;
}

function evaluate(rec, S, stab, ex) {
  const frames = rec.frames, W = frames[0].r.w, H = frames[0].r.h;
  const objs = gtObjects(frames, ex, S);
  const ticks = simulate(frames, S, stab, ex);
  const dur = (frames[frames.length - 1].t - frames[0].t) / 1000;
  const res = { objs: objs.length, rawTr: 0, trkTr: 0, ids: 0, flipRaw: 0, flipTrk: 0, presRaw: [], presTrk: [], presRawLow: [], lag: [], lagRaw: [], jitRaw: [], jitTrk: [], dupTicks: 0, ticks: ticks.length, rawDupFrames: 0, newIds: 0 };
  const seen = {};
  ticks.forEach(k => k.vis.forEach(o => { if (!seen[o.id]) { seen[o.id] = 1; res.newIds++; } }));
  ticks.forEach(k => { let dup = false; for (let i = 0; i < k.vis.length; i++) for (let j = i + 1; j < k.vis.length; j++) if (k.vis[i].alpha > 0.3 && k.vis[j].alpha > 0.3 && iou(k.vis[i].box, k.vis[j].box) > 0.5) dup = true; if (dup) res.dupTicks++; });
  frames.forEach(f => { const ds = f.r.dets.filter(d => d.conf >= S && ex.indexOf(d.cls) < 0); let dup = false; for (let i = 0; i < ds.length; i++) for (let j = i + 1; j < ds.length; j++) if (iou(bx(ds[i]), bx(ds[j])) > 0.5) dup = true; if (dup) res.rawDupFrames++; });
  objs.forEach(o => {
    const f0 = o.dets[0].fi, f1 = o.dets[o.dets.length - 1].fi;
    const byF = {}; o.dets.forEach(x => byF[x.fi] = x.d);
    // raw visibility per frame: det present at >= S ; hold last box
    let prevRaw = null, prevTrk = null, lastBox = null, lastId = null, trkFrames = 0, presentFrames = 0, rawFrames = 0, totalF = f1 - f0 + 1;
    let rawLabels = [], trkLabels = [];
    for (let fi = f0; fi <= f1; fi++) {
      const d = byF[fi];
      if (d) { lastBox = bx(d); presentFrames++; }
      const rv = !!(d && d.conf >= S);
      if (prevRaw !== null && rv !== prevRaw) res.rawTr++;
      prevRaw = rv; if (rv) { rawFrames++; rawLabels.push(d.cls); }
    }
    const sp = []; for (let i = 1; i < o.dets.length; i++) { const a = o.dets[i - 1].d, b = o.dets[i].d, dfi = o.dets[i].fi - o.dets[i - 1].fi; sp.push(Math.hypot((a.x1 + a.x2 - b.x1 - b.x2) / 2, (a.y1 + a.y2 - b.y1 - b.y2) / 2) / dfi); }
    sp.sort((a, b) => a - b); const medSp = sp[sp.length >> 1] || 0, isStatic = medSp < 1.5, isMoving = medSp > 4;
    // tracked visibility on the 60 Hz grid within lifespan
    let cur = null, trkOn = 0, trkN = 0, lastTid = null, lagN = [], lagRawN = [];
    // ideal position: linear interpolation of the object's detections at their capture times (~ previous reply time)
    const ct = o.dets.map(x => ({ t: x.fi > 0 ? frames[x.fi - 1].t : frames[0].t - 150, c: [(x.d.x1 + x.d.x2) / 2, (x.d.y1 + x.d.y2) / 2] }));
    const truthAt = t => { for (let i = 0; i + 1 < ct.length; i++) if (t >= ct[i].t && t <= ct[i + 1].t) { const u = (t - ct[i].t) / Math.max(1, ct[i + 1].t - ct[i].t); return [ct[i].c[0] + u * (ct[i + 1].c[0] - ct[i].c[0]), ct[i].c[1] + u * (ct[i + 1].c[1] - ct[i].c[1])]; } return null; };
    let lastDet = null;
    ticks.forEach(k => {
      if (k.fi < f0 || k.fi > f1) return;
      if (byF[k.fi]) lastDet = byF[k.fi];
      const lb = bx(lastDet || o.dets[0].d);
      let best = null, bv = 0;
      k.vis.forEach(v => { if (v.alpha <= 0.0) return; const q = iou(v.box, lb); if (q >= 0.3 && q > bv) { bv = q; best = v; } });
      const on = !!best; trkN++; if (on) trkOn++;
      if (prevTrk !== null && on !== prevTrk) res.trkTr++;
      prevTrk = on;
      if (best) { if (lastTid !== null && lastTid !== best.id) res.ids++; lastTid = best.id; trkLabels.push(best.cls); if (isMoving) { const tc = truthAt(k.t); if (tc) { lagN.push(Math.hypot((best.box[0] + best.box[2]) / 2 - tc[0], (best.box[1] + best.box[3]) / 2 - tc[1])); lagRawN.push(Math.hypot((lb[0] + lb[2]) / 2 - tc[0], (lb[1] + lb[3]) / 2 - tc[1])); } } }
    });
    const flips = a => { let n = 0; for (let i = 1; i < a.length; i++) if (a[i] !== a[i - 1]) n++; return n; };
    res.flipRaw += flips(rawLabels); res.flipTrk += flips(trkLabels);
    res.presRaw.push(rawFrames / totalF); res.presTrk.push(trkN ? trkOn / trkN : 0); res.presRawLow.push(presentFrames / totalF);
    if (lagN.length) { res.lag.push(mean(lagN)); res.lagRaw.push(mean(lagRawN)); }
    if (isStatic) { // vertex jitter: mean per-vertex displacement between successive frames (raw polys vs tracked polys)
      let pr = null; const rj = [], rawChain = [], trkChain = []; const hf = ch => { const o2 = []; for (let i = 1; i + 1 < ch.length; i++) o2.push(mean(ch[i].map((q, k) => Math.hypot(q[0] - (ch[i - 1][k][0] + ch[i + 1][k][0]) / 2, q[1] - (ch[i - 1][k][1] + ch[i + 1][k][1]) / 2)))); return o2; };
      o.dets.forEach(x => { if (x.d.conf < S || !x.d.poly) return; let r = Tracker.resample(x.d.poly, 64); if (!r) return; if (pr) r = Tracker.align(r, pr); rawChain.push(r); pr = r; });
      let tp = null; const tj = [];
      frames.forEach((f, idx) => { if (idx < f0 || idx > f1) return; const k = ticks.find(z => z.fi === idx); });
      let ti = 0;
      for (let idx = f0; idx <= f1; idx++) {
        while (ti < ticks.length - 1 && (ticks[ti + 1].fi <= idx)) ti++;
        const k = ticks[ti]; if (!k || k.fi !== idx) continue;
        const lb = bx(byF[idx] || lastDet || o.dets[0].d); let best = null, bv = 0;
        k.vis.forEach(v => { const q = iou(v.box, lb); if (q >= 0.3 && q > bv && v.poly) { bv = q; best = v; } });
        if (best) { if (!(tp && tp.id === best.id)) { if (trkChain.length) tj.push(...hf(trkChain)); trkChain.length = 0; } trkChain.push(best.poly); tp = { id: best.id, poly: best.poly }; } else tp = null;
      }
      rj.push(...hf(rawChain)); if (trkChain.length) tj.push(...hf(trkChain)); if (rj.length) res.jitRaw.push(mean(rj)); if (tj.length) res.jitTrk.push(mean(tj));
    }
  });
  res.dur = dur;
  return res;
}

const rows = [];
files.forEach(fp => {
  const rec = JSON.parse(fs.readFileSync(fp, 'utf8'));
  const m = rec.meta || {}, exm = opt.ex || (m.exclude && !m.exclude.length ? 'none' : '0');
  const exs = exm === 'none' ? [[]] : exm === 'both' ? [[0], []] : [[0]];
  const stab = opt.stab || (m.stability && m.stability !== 'off' ? m.stability : 'medium');
  (opt.thr || (m.slider ? String(m.slider) : '0.35,0.5')).split(',').forEach(Sx => exs.forEach(ex => {
    const S = parseFloat(Sx), r = evaluate(rec, S, stab, ex);
    const nm = path.basename(fp, '.json').replace('base_', '').replace('fin_', '');
    rows.push({ name: nm + (ex.length ? '' : '+p') + '@' + S, r });
  }));
});
const f1 = x => x.toFixed(1), f0 = x => String(Math.round(x));
const agg = a => a.length ? mean(a) : NaN;
const out = rows.map(({ name, r }) => ({
  scenario: name, objs: r.objs, rawTr: r.rawTr, trkTr: r.trkTr, red: r.rawTr ? Math.round(100 * (1 - r.trkTr / r.rawTr)) + '%' : '-',
  newId_s: +(r.newIds / r.dur).toFixed(2), idsw: r.ids, dup: (100 * r.dupTicks / r.ticks).toFixed(1) + '%', rawDup: (100 * r.rawDupFrames / (r.ticks / 60 * 7)).toFixed(0) + '%',
  flipR: r.flipRaw, flipT: r.flipTrk, jitR: isNaN(agg(r.jitRaw)) ? '-' : f1(agg(r.jitRaw)), jitT: isNaN(agg(r.jitTrk)) ? '-' : f1(agg(r.jitTrk)),
  lagR: isNaN(agg(r.lagRaw)) ? '-' : f1(agg(r.lagRaw)), lagT: isNaN(agg(r.lag)) ? '-' : f1(agg(r.lag)), presR: f0(100 * agg(r.presRaw)) + '%', presT: f0(100 * agg(r.presTrk)) + '%', presGT: f0(100 * agg(r.presRawLow)) + '%'
}));
if (opt.json) console.log(JSON.stringify(out)); else console.table(out);
