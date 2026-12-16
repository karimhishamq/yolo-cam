const test = require('node:test'), assert = require('node:assert');
const T = require('../../web/tracker.js');
let seed = 12345; const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
const det = (x, y, conf, cls = 39, poly = null, s = 100) => ({ x1: x, y1: y, x2: x + s, y2: y + s, conf, cls, name: 'c' + cls, poly });
const circle = (cx, cy, r, n, start = 0) => { const p = []; for (let i = 0; i < n; i++) { const a = 2 * Math.PI * ((i + start) % n) / n; p.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]); } return p; };
const mk = o => T.create(Object.assign({ stability: 'medium', threshold: 0.35 }, o));
function run(tr, n, dt, f) { let t = 0; for (let i = 0; i < n; i++) { t = i * dt; tr.update(f(i), t); tr.step(t); } return t; }

test('association keeps ID across frames', () => {
  const tr = mk(); const ids = new Set();
  run(tr, 10, 150, i => [det(10 + i * 3, 10, 0.8)]);
  tr.visible(1500).forEach(o => ids.add(o.id));
  assert.equal(ids.size, 1); assert.equal(tr.count(), 1);
});
test('hysteresis: flickering confidence', () => {
  const tr = mk(); let rawT = 0, trT = 0, pr = null, pt = null, shownFrames = 0, first = -1;
  const N = 200;
  for (let i = 0; i < N; i++) {
    const c = rnd() < 0.5 ? 0.28 : 0.45, t = i * 150;
    const raw = c >= 0.35; if (pr !== null && raw !== pr) rawT++; pr = raw;
    // server returns candidates >= low (0.21), so both values are delivered
    tr.update([det(50, 50, c)], t); tr.step(t);
    const vis = tr.visible(t).length > 0; if (vis && first < 0) first = i;
    if (first >= 0) { if (pt !== null && vis !== pt) trT++; pt = vis; if (vis) shownFrames++; }
    else if (pt !== null && vis !== pt) trT++;
  }
  console.log('visibility transitions raw=' + rawT + ' tracked=' + trT + ' firstShown=' + first);
  assert.ok(first >= 0 && first < 30); assert.ok(trT <= 1); assert.ok(rawT > 20);
  assert.equal(shownFrames, N - first);
});
test('coasting holds, then fades, revives and is removed', () => {
  const tr = mk(); run(tr, 5, 150, () => [det(0, 0, 0.8)]);
  assert.equal(tr.visible(600).length, 1);
  tr.update([], 750); tr.step(750);
  let v = tr.visible(900); tr.step(900); v = tr.visible(900); assert.equal(v.length, 1); assert.equal(v[0].alpha, 1);  // holds fully opaque first
  for (let t = 920; t <= 1100; t += 20) tr.step(t); v = tr.visible(1100); assert.equal(v.length, 1); assert.ok(v[0].alpha < 1 && v[0].alpha > 0);
  const id = v[0].id;
  tr.update([det(0, 0, 0.8)], 1250); tr.step(1250);
  v = tr.visible(1250); assert.equal(v[0].id, id);
  tr.step(1400); assert.equal(tr.visible(1400)[0].alpha, 1);
  tr.update([], 1400); tr.step(1400); tr.step(1400 + 250); assert.equal(tr.visible(1650).length, 1);
  tr.step(1400 + tr.graceMs() + 1); assert.equal(tr.visible(1400 + tr.graceMs() + 1).length, 0);
  assert.ok(tr.graceMs() >= 4 * 100);  // grace is at least a few frames worth
});
test('tentative tracks dropped silently; confident single detection shows at once', () => {
  const tr = mk(); tr.update([det(0, 0, 0.5)], 0); assert.equal(tr.visible(0).length, 0);
  tr.update([], 150); tr.step(150); tr.update([], 300); tr.step(500); assert.equal(tr.count(), 0);
  const tr2 = mk(); tr2.update([det(0, 0, 0.2)], 0); tr2.update([det(0, 0, 0.2)], 100); assert.equal(tr2.visible(100).length, 0);
  const tr3 = mk(); tr3.update([det(0, 0, 0.9)], 0); tr3.step(0); tr3.step(100); assert.equal(tr3.visible(100).length, 1);
});
test('near-duplicate detections of one object never make a second track', () => {
  const tr = mk(); let dup = 0;
  for (let i = 0; i < 40; i++) {
    const t = i * 150; tr.update([det(50, 50, 0.85), det(51, 50, i % 2 ? 0.3 : 0.5), det(50, 52, 0.4, 41)], t); tr.step(t);
    if (tr.visible(t).length > 1) dup++;
  }
  assert.equal(dup, 0); assert.equal(tr.count(), 1);
});
test('fast motion keeps one track (velocity prediction / centre gate)', () => {
  const tr = mk(); const ids = new Set();
  for (let i = 0; i < 20; i++) { const t = i * 200; tr.update([det(i * 55, 40, 0.8)], t); tr.step(t); tr.visible(t).forEach(o => ids.add(o.id)); }
  assert.equal(ids.size, 1);
});
test('class switch needs a clear margin and dwell time', () => {
  const tr = mk(); const seen = new Set();
  for (let i = 0; i < 400; i++) { const t = i * 100; tr.update([det(10, 10, 0.7, rnd() < 0.55 ? 39 : 41)], t); tr.step(t); tr.visible(t).forEach(o => seen.add(o.cls)); }
  let flips = 0, prev = null;
  const tr2 = mk();
  for (let i = 0; i < 400; i++) { const t = i * 100; tr2.update([det(10, 10, 0.7, rnd() < 0.55 ? 39 : 41)], t); tr2.step(t); const v = tr2.visible(t); if (v.length) { if (prev !== null && v[0].cls !== prev) flips++; prev = v[0].cls; } }
  console.log('class flips in 400 frames of a 55/45 split: ' + flips);
  assert.ok(flips <= 4);  // first pass: 25
  // a genuine change of majority class is followed
  const tr3 = mk(); let last = null;
  for (let i = 0; i < 80; i++) { const t = i * 100; tr3.update([det(10, 10, 0.7, i < 30 ? 39 : 41)], t); tr3.step(t); const v = tr3.visible(t); if (v.length) last = v[0].cls; }
  assert.equal(last, 41);
});
test('non-finite input is ignored', () => {
  const tr = mk(); run(tr, 5, 100, () => [det(0, 0, 0.9)]);
  tr.update([det(NaN, 0, 0.9), det(0, 0, NaN), { x1: 0, y1: 0, x2: Infinity, y2: 5, conf: 0.9, cls: 1 }, null, det(0, 0, 0.9, 39, [[0, 0], null, [NaN, 1], [5, 5], [0, 9], [9, 0]])], 600); tr.step(600);
  const v = tr.visible(600); assert.equal(v.length, 1); assert.ok(v[0].box.every(Number.isFinite));
  tr.update(null, 700); tr.update(undefined, 800); tr.step(NaN); tr.step(800);
  assert.equal(T.resample([[0, 0], null, [NaN, 1], [10, 0], [10, 10], [0, 10]], 8).length, 8);
  assert.equal(T.resample([[0, 0], null, [1, 1]], 8), null);
});
test('class votes are stable', () => {
  const tr = mk(); const names = new Set();
  run(tr, 60, 150, i => [det(10, 10, 0.7, i % 4 === 3 ? 41 : 39)]);
  for (let i = 0; i < 60; i++) { tr.update([det(10, 10, 0.7, i % 4 === 3 ? 41 : 39)], 9000 + i * 150); tr.step(9000 + i * 150); tr.visible(9000 + i * 150).forEach(o => names.add(o.cls)); }
  assert.deepEqual([...names], [39]);
});
test('polygon resample, winding, alignment, degenerate', () => {
  const p = circle(100, 100, 50, 23), r = T.resample(p, 64);
  assert.equal(r.length, 64); assert.ok(T.signedArea(r) > 0);
  const rev = T.resample(p.slice().reverse(), 64); assert.ok(T.signedArea(rev) > 0);
  assert.equal(T.resample(null), null); assert.equal(T.resample([[0, 0], [1, 1]]), null); assert.equal(T.resample([[1, 1], [1, 1], [1, 1]]), null);
  // rotated start index -> near identical smoothed output
  const A = mk(), Bt = mk();
  const pa = circle(100, 100, 50, 80, 0), pb = circle(100, 100, 50, 80, 37);
  for (let i = 0; i < 12; i++) { const t = i * 100; A.update([det(50, 50, 0.9, 39, pa)], t); A.step(t); Bt.update([det(50, 50, 0.9, 39, i < 3 ? pa : pb)], t); Bt.step(t); }
  const va = A.visible(1100)[0].poly, vb = Bt.visible(1100)[0].poly; let m = 0;
  for (let k = 0; k < 64; k++) m = Math.max(m, Math.hypot(va[k][0] - vb[k][0], va[k][1] - vb[k][1]));
  assert.ok(m < 2, 'max vertex diff ' + m);
  const D = mk(); run(D, 4, 100, () => [det(0, 0, 0.9, 39, [[1, 1], [2, 2]])]);
  const o = D.visible(300)[0]; assert.equal(o.poly, null); assert.ok(o.box);
});
test('smoothing is FPS independent', () => {
  const res = [5, 20].map(fps => {
    const tr = mk({ stability: 'medium' }); const dt = 1000 / fps; let t = 0;
    tr.update([det(0, 0, 0.9)], 0); tr.update([det(0, 0, 0.9)], 1); tr.update([det(0, 0, 0.9)], 2);
    tr.step(2); const step0 = 1000; tr.step(step0);
    for (t = step0 + dt; t <= step0 + 200 + 1e-6; t += dt) { tr.update([det(10, 0, 0.9)], t); tr.step(t); }
    return tr.visible(t)[0].box[0];
  });
  console.log('x after 200ms @5fps=' + res[0].toFixed(2) + ' @20fps=' + res[1].toFixed(2));
  assert.ok(Math.abs(res[0] - res[1]) < 1.5);
});
test('fast motion catches up quickly', () => {
  const tr = mk(); run(tr, 5, 100, () => [det(0, 0, 0.9)]);
  let t = 500; let x = 0;
  for (let i = 0; i < 3; i++) { t += 100; tr.update([det(40, 0, 0.9)], t); tr.step(t); x = tr.visible(t)[0].box[0]; }
  console.log('after jump of 40px (IoU<0.5), x after 3 frames=' + x.toFixed(1)); assert.ok(x > 36);
});
test('jitter reduction', () => {
  const noisy = () => circle(200, 200, 60, 64).map(p => [p[0] + 3 * gauss(), p[1] + 3 * gauss()]);
  const tr = mk(); const before = [], after = [];
  for (let i = 0; i < 150; i++) {
    const t = i * 100, p = noisy(), d = det(140 + 3 * gauss(), 140 + 3 * gauss(), 0.9, 39, p, 120);
    tr.update([d], t); tr.step(t);
    if (i >= 30) { const v = tr.visible(t)[0]; const clean = circle(200, 200, 60, 64);
      before.push(...p.map((q, k) => q[0] - 200 - (clean[k][0] - 200)).slice(0, 0));
      before.push(d.x1); after.push(v.box[0]); }
  }
  const sd = a => { const m = a.reduce((x, y) => x + y) / a.length; return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length); };
  // vertex jitter: displayed polygon centroid-radius std
  const tr2 = mk(); const rb = [], ra = [];
  for (let i = 0; i < 150; i++) {
    const t = i * 100, p = noisy(); tr2.update([det(140, 140, 0.9, 39, p, 120)], t); tr2.step(t);
    if (i >= 30) { const v = tr2.visible(t)[0].poly; const r = T.resample(p, 64);
      for (let k = 0; k < 64; k += 8) { rb.push(Math.hypot(r[k][0] - 200, r[k][1] - 200)); ra.push(Math.hypot(v[k][0] - 200, v[k][1] - 200)); } }
  }
  console.log('box x std raw=' + sd(before).toFixed(2) + ' smoothed=' + sd(after).toFixed(2) + '; vertex radius std raw=' + sd(rb).toFixed(2) + ' smoothed=' + sd(ra).toFixed(2));
  assert.ok(sd(after) < sd(before) * 0.8); assert.ok(sd(ra) < sd(rb) * 0.8);
});
test('excluded classes never shown', () => {
  const tr = mk({ exclude: [0] }); run(tr, 8, 100, () => [det(0, 0, 0.9, 0)]);
  assert.equal(tr.visible(800).length, 0);
});
test('per-object thresholds: each class is shown against its own threshold', () => {
  // slider 0.35, but class 1 needs 0.6 and class 2 only 0.2: steady detections at 0.45 (cls 1) and 0.3 (cls 2)
  const tr = mk({ classThreshold: [0.35, 0.6, 0.2] });
  const t = run(tr, 8, 150, () => [det(0, 0, 0.45, 1), det(300, 300, 0.3, 2)]);
  assert.deepStrictEqual(tr.visible(t).map(o => o.cls), [2]);
  tr.configure({ classThreshold: null }); tr.reset();                                  // back to one threshold (slider 0.35)
  const t2 = run(tr, 8, 150, () => [det(0, 0, 0.45, 1), det(300, 300, 0.3, 2)]);
  assert.deepStrictEqual(tr.visible(t2).map(o => o.cls), [1]);
  assert.ok(Math.abs(mk({ classThreshold: [0.5] }).lowThreshold() - 0.35 * 0.6) < 1e-9); // default low stays slider-based
});

test('per-object overrides: the tracker uses each class\'s effective (manual or automatic) threshold', () => {
  const D = require('../../web/detectlib.js');
  const m = { id: 'custom:m', kind: 'custom', name: 'm', classes: ['a', 'b', 'c'], thresholds: { b: 0.6 } };
  const dets = () => [det(0, 0, 0.45, 1), det(300, 300, 0.3, 2)];
  // automatic: b needs 0.6 -> hidden; c follows the slider 0.35 -> hidden
  let tr = mk({ classThreshold: D.classThresholds(m, 0.35, {}) });
  assert.deepStrictEqual(tr.visible(run(tr, 8, 150, dets)).map(o => o.cls), []);
  // manual b 0.4 and c 0.25: both shown; the slider moving up does not shift them
  tr = mk({ threshold: 0.5, classThreshold: D.classThresholds(m, 0.5, { b: 0.4, c: 0.25 }) });
  assert.deepStrictEqual(tr.visible(run(tr, 8, 150, dets)).map(o => o.cls).sort(), [1, 2]);
  // reset b to automatic at slider 0.5 -> b needs 0.75 again
  tr = mk({ threshold: 0.5, classThreshold: D.classThresholds(m, 0.5, D.resetOverride({ b: 0.4, c: 0.25 }, 'b')) });
  assert.deepStrictEqual(tr.visible(run(tr, 8, 150, dets)).map(o => o.cls), [2]);
});
