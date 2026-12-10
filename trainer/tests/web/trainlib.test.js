const test = require('node:test');
const assert = require('node:assert/strict');
const L = require('../../web/trainlib.js');

test('fmtDur / fmtEta / fmtBytes / fmtPct', () => {
  assert.equal(L.fmtDur(null), '–'); assert.equal(L.fmtDur(-1), '–'); assert.equal(L.fmtDur(42), '42 s');
  assert.equal(L.fmtDur(125), '2 min 05 s'); assert.equal(L.fmtDur(1320), '22 min'); assert.equal(L.fmtDur(3900), '1 h 05 min');
  assert.equal(L.fmtDur(7199), '2 h 00 min');
  assert.equal(L.fmtEta(1320), 'ETA 22 min'); assert.equal(L.fmtEta(undefined), 'ETA –');
  assert.equal(L.fmtBytes(512), '512 B'); assert.equal(L.fmtBytes(5 * 1048576), '5.0 MB'); assert.equal(L.fmtBytes(null), '–');
  assert.equal(L.fmtPct(37.4), '37%'); assert.equal(L.fmtPct(2.18), '2.2%'); assert.equal(L.clampPct(140), 100);
});

test('jobBadgeText shows only for active jobs', () => {
  const j = { type: 'train', state: 'training', progress: { pct_total: 37.2, eta_s: 1320 } };
  assert.equal(L.jobBadgeText(j), 'Training 37% - ETA 22 min');
  assert.equal(L.jobBadgeText({ type: 'propagate', state: 'training', progress: { pct_total: 5 } }), 'Labelling 5.0%');
  assert.equal(L.jobBadgeText({ type: 'train', state: 'done', progress: {} }), '');
  assert.equal(L.jobBadgeText(null), '');
});

test('pickActiveJob / pickTrainJob', () => {
  const list = [{ id: 'a', type: 'select', state: 'done' }, { id: 'b', type: 'train', state: 'done' }, { id: 'c', type: 'train', state: 'training' }];
  assert.equal(L.pickActiveJob(list).id, 'c'); assert.equal(L.pickTrainJob(list).id, 'c');
  assert.equal(L.pickTrainJob(list.slice(0, 2)).id, 'b'); assert.equal(L.pickActiveJob(list.slice(0, 2)), null); assert.equal(L.pickTrainJob([]), null);
});

test('SSE message parsing', () => {
  const job = { id: 'train-1', state: 'training', progress: { pct_total: 3 } };
  assert.deepEqual(L.parseJobEvent('progress', JSON.stringify(job)), { type: 'progress', job });
  assert.deepEqual(L.parseJobEvent('end', '{}'), { type: 'end' });
  assert.equal(L.parseJobEvent('progress', '{broken').type, 'bad');
  assert.equal(L.parseJobEvent('progress', '{"x":1}').type, 'bad');
  assert.equal(L.parseJobEvent('other', '').type, 'ignore');
  const raw = ': keepalive\n\nevent: progress\ndata: {"id":"j","state":"done"}\n\nevent: end\ndata: {}\n\nevent: progr';
  const r = L.parseSSE(raw);
  assert.equal(r.events.length, 2); assert.equal(r.events[0].event, 'progress'); assert.equal(r.events[1].event, 'end'); assert.equal(r.rest, 'event: progr');
  assert.deepEqual(L.parseSSE('data: a\ndata: b\n\n').events, [{ event: 'message', data: 'a\nb' }]);
});

test('speedVsEstimate wording and tone', () => {
  assert.equal(L.speedVsEstimate(88, 100).text, 'running 12% faster than estimated');
  assert.equal(L.speedVsEstimate(130, 100).text, 'running 30% slower than estimated'); assert.equal(L.speedVsEstimate(130, 100).tone, 'warn');
  assert.equal(L.speedVsEstimate(101, 100).tone, 'ok'); assert.equal(L.speedVsEstimate(101, 100).pct, 0);
  assert.equal(L.speedVsEstimate(null, 100).tone, 'idle'); assert.equal(L.speedVsEstimate(10, 0).tone, 'idle');
});

test('chartSeries pulls loss / mAP and tolerates gaps', () => {
  const h = [{ epoch: 1, loss: { box: 1, seg: 2, cls: 3 }, val_loss: { box: 1.5 }, metrics: { mAP50_box: 0.5, mAP50_95_mask: 0.2 } }, { epoch: 2, loss: { box: 0.5 }, metrics: {} }];
  const s = L.chartSeries(h);
  assert.deepEqual(s.epochs, [1, 2]); assert.deepEqual(s.loss.box, [1, 0.5]); assert.deepEqual(s.loss.seg, [2, null]);
  assert.deepEqual(s.map.box50, [0.5, null]); assert.deepEqual(s.map.mask, [0.2, null]); assert.deepEqual(L.chartSeries(null).epochs, []);
});

test('flag sorting puts flagged frames first, worst first', () => {
  const labels = [{ fid: '000001', flags: [] }, { fid: '000002', flags: ['edge_touch'] }, { fid: '000003', flags: ['lost'] }, { fid: '000004', flags: [] }, { fid: '000005', flags: ['area_jump', 'low_iou'] }];
  assert.deepEqual(L.sortLabels(labels).map(l => l.fid), ['000005', '000003', '000002', '000001', '000004']);
  assert.equal(labels[0].fid, '000001');  // input not mutated
  assert.equal(L.flagInfo('too_large').label, 'too large'); assert.equal(L.flagInfo('weird_new').label, 'weird new');
});

test('labelCounts: kept = accepted + auto; range selection', () => {
  const c = L.labelCounts([{ status: 'auto', flags: [] }, { status: 'accepted', flags: ['edge_touch'] }, { status: 'rejected', flags: ['lost'] }]);
  assert.deepEqual(c, { total: 3, accepted: 1, rejected: 1, auto: 1, flagged: 2, kept: 2 });
  assert.deepEqual(L.fidsInRange(['a', 'b', 'c', 'd'], 'c', 'a'), ['a', 'b', 'c']); assert.deepEqual(L.fidsInRange(['a'], 'a', 'zz'), []);
});

test('polygon scaling and click mapping to image coordinates', () => {
  assert.deepEqual(L.scalePoly([[0, 0], [640, 360]], 640, 360, 320, 180), [[0, 0], [320, 180]]);
  assert.deepEqual(L.scalePoly([[10, 20]], 100, 100, 200, 50), [[20, 10]]);
  const rect = { left: 100, top: 50, width: 400, height: 300 };
  assert.deepEqual(L.clientToImage(300, 200, rect, 800, 600), { x: 400, y: 300 });
  assert.deepEqual(L.clientToImage(0, 0, rect, 800, 600), { x: 0, y: 0 });    // outside -> clamped
  assert.deepEqual(L.clientToImage(900, 900, rect, 800, 600), { x: 800, y: 600 });
  const c = L.polyCentroid([[0, 0], [10, 0], [10, 10], [0, 10]]); assert.ok(Math.abs(c.x - 5) < 1e-9 && Math.abs(c.y - 5) < 1e-9);
  assert.deepEqual(L.fitSize(1920, 1080, 960), { w: 960, h: 540 }); assert.deepEqual(L.fitSize(640, 480, 960), { w: 640, h: 480 });
});

const obj = (t, v) => ({ id: 'o', name: 'o', sessions: [t && Object.assign({ role: 'train' }, t), v && Object.assign({ role: 'val' }, v)].filter(Boolean) });

test('object status and next step', () => {
  assert.equal(L.objectStatus(obj()).key, 'new'); assert.deepEqual(L.nextStepFor(obj()), { step: 'record', role: 'train' });
  assert.equal(L.objectStatus(obj({ state: 'recording' })).key, 'recording');
  assert.equal(L.objectStatus(obj({ state: 'finished', selected: 0 })).key, 'select');
  const sel = obj({ state: 'finished', selected: 60, labelled: 0 }); assert.equal(L.objectStatus(sel).key, 'outline'); assert.equal(L.nextStepFor(sel).step, 'outline');
  const rdy = obj({ state: 'finished', selected: 60, labelled: 60, accepted: 10, auto: 40, rejected: 10 }, { state: 'finished', selected: 40, labelled: 40, auto: 30, rejected: 10 });
  assert.equal(L.objectStatus(rdy).key, 'ready'); assert.match(L.objectStatus(rdy).text, /50 labelled frames \+ 30 validation/); assert.ok(L.isReady(rdy));
  assert.equal(L.labelledFrames(rdy), 80);
  const needVal = obj({ state: 'finished', selected: 60, labelled: 60, auto: 50 }, { state: 'finished', selected: 40, labelled: 0 });
  assert.deepEqual(L.nextStepFor(needVal), { step: 'outline', role: 'val' });
  assert.equal(L.objectStatus(obj({ state: 'finished', selected: 5, labelled: 5, rejected: 5 })).key, 'review');
});

test('estimate card logic and warnings', () => {
  const est = { measured: true, minutes_total: 22.4, seconds_total: 1344, sec_per_epoch: 22.4, iters_per_epoch: 14, preflight: { ok: true, est_need_mb: 1900, free_mem_mb: 3000, warnings: ['low disk'] } };
  const v = L.estimateView(est, ['extra']);
  assert.equal(v.badge, 'measured'); assert.equal(v.text, '22 min'); assert.equal(v.memOk, true); assert.match(v.memText, /1900 MB.*3000 MB free/);
  assert.deepEqual(v.warnings, ['low disk', 'extra']);
  const d = L.estimateView({ measured: false, minutes_total: 40, preflight: { ok: false, errors: ['only 500 MB free'] } });
  assert.equal(d.badge, 'default estimate'); assert.equal(d.memOk, false); assert.match(d.warnings[0], /benchmark/i); assert.match(d.warnings[1], /only 500 MB free/);
  assert.equal(L.estimateView(null), null); assert.equal(L.estimateView({ measured: true, minutes_total: 0.4 }).text, '< 1 min');
  const ready = obj({ state: 'finished', selected: 60, labelled: 60, auto: 50 }, { state: 'finished', selected: 40, labelled: 40, auto: 30 });
  assert.equal(L.approxTrainImages([ready], { copy_paste_per_image: 3, bg_only_fraction: 0.1 }), Math.round(200 * 1.1)); assert.equal(L.approxValImages([ready]), 30);
  const w = L.classWarnings([obj({ state: 'finished', accepted: 10 }), ready]);
  assert.ok(w.some(x => /only 10 labelled/.test(x))); assert.ok(w.some(x => /no labelled validation/.test(x))); assert.ok(w.some(x => /imbalanced/.test(x))); assert.ok(w.some(x => /same kind/.test(x)));
});

test('coaching tips rotate every 7 s and quality hints', () => {
  assert.equal(L.coachTip(0), L.TIPS[0]); assert.equal(L.coachTip(6.9), L.TIPS[0]); assert.equal(L.coachTip(7), L.TIPS[1]); assert.equal(L.coachTip(7 * L.TIPS.length), L.TIPS[0]);
  assert.match(L.lumaHint(20), /dark/); assert.match(L.lumaHint(240), /bright/); assert.equal(L.lumaHint(120), '');
  assert.match(L.blurHint(10, 100), /blur/); assert.equal(L.blurHint(80, 100), '');
  const flat = new Uint8Array(100).fill(100), edge = Uint8Array.from({ length: 100 }, (_, i) => (i % 10) < 5 ? 0 : 255);
  assert.equal(L.lapVar(flat, 10, 10), 0); assert.ok(L.lapVar(edge, 10, 10) > 1000);
});

test('escaping and error texts', () => {
  assert.equal(L.esc('<img src=x onerror="a">&\''), '&lt;img src=x onerror=&quot;a&quot;&gt;&amp;&#39;');
  assert.equal(L.esc(null), '');
  assert.match(L.errText(0, null), /Cannot reach the trainer/); assert.match(L.errText(409, { busy: 'job x is running', active_job: 'x' }), /Another job is running/);
  assert.match(L.errText(413, null), /too large/); assert.equal(L.errText(422, { error: 'bad name' }), 'bad name'); assert.match(L.errText(502, null), /not available/);
});

test('publish helpers: model key, customers, installed text', () => {
  assert.equal(L.modelKey('Pen+Mouse'), 'pen-mouse'); assert.equal(L.modelKey('  Héllo  Wörld '), 'h-llo-w-rld');
  assert.equal(L.modelKey(''), 'model'); assert.equal(L.modelKey('+++'), 'model'); assert.equal(L.modelKey('a'.repeat(99)).length, 40);
  assert.ok(L.validKey('pen-mouse')); assert.ok(!L.validKey('-x')); assert.ok(!L.validKey('Pen')); assert.ok(!L.validKey('a'.repeat(41)));
  assert.deepEqual(L.parseCustomers(' a, b ,,a'), ['a', 'b']); assert.deepEqual(L.parseCustomers(''), []);
  assert.equal(L.installedText([{ key: 'pen', release: 2 }, { key: 'cup', release: 1 }], { pen: 3, cup: 1 }), 'pen r2 (latest r3), cup r1');
  assert.equal(L.installedText([], {}), 'none');
});
