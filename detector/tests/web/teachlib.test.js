const test = require('node:test');
const assert = require('node:assert/strict');
// Ported from trainer/tests/web/trainlib.test.js (the recording/outline/review helpers moved to the detector).
const L = require('../../web/teachlib.js');

test('fmtDur / fmtEta / fmtBytes / fmtPct', () => {
  assert.equal(L.fmtDur(null), '–'); assert.equal(L.fmtDur(-1), '–'); assert.equal(L.fmtDur(42), '42 s');
  assert.equal(L.fmtDur(125), '2 min 05 s'); assert.equal(L.fmtDur(1320), '22 min'); assert.equal(L.fmtDur(3900), '1 h 05 min');
  assert.equal(L.fmtDur(7199), '2 h 00 min');
  assert.equal(L.fmtEta(1320), 'ETA 22 min'); assert.equal(L.fmtEta(undefined), 'ETA –');
  assert.equal(L.fmtBytes(512), '512 B'); assert.equal(L.fmtBytes(5 * 1048576), '5.0 MB'); assert.equal(L.fmtBytes(null), '–');
  assert.equal(L.fmtPct(37.4), '37%'); assert.equal(L.fmtPct(2.18), '2.2%'); assert.equal(L.clampPct(140), 100);
});

test('jobBadgeText shows only for active jobs', () => {
  const j = { type: 'propagate', state: 'training', progress: { pct_total: 37.2, eta_s: 1320 } };
  assert.equal(L.jobBadgeText(j), 'Outlining all frames 37% - ETA 22 min');
  assert.equal(L.jobBadgeText({ type: 'select', state: 'preparing', progress: { pct_total: 5 } }), 'Selecting frames 5.0%');
  assert.equal(L.jobBadgeText({ type: 'propagate', state: 'done', progress: {} }), '');
  assert.equal(L.jobBadgeText(null), '');
});

test('SSE message parsing', () => {
  const job = { id: 'propagate-1', state: 'training', progress: { pct_total: 3 } };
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
  assert.deepEqual(L.nextStepFor(rdy), { step: 'send' });
  assert.equal(L.objectStatus(obj({ state: 'finished', selected: 5, labelled: 5, rejected: 5 })).key, 'review');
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
  assert.match(L.errText(0, null), /Cannot reach the detector/); assert.match(L.errText(409, { busy: 'job x is running', active_job: 'x' }), /Another teaching job is running/);
  assert.match(L.errText(413, null), /too large/); assert.equal(L.errText(422, { error: 'bad name' }), 'bad name'); assert.match(L.errText(502, null), /not available/);
});

test('send helpers: usable labels, summary and sent list', () => {
  assert.ok(L.usableLabel({ status: 'accepted', flags: ['too_large'] })); assert.ok(L.usableLabel({ status: 'auto', flags: [] }));
  assert.ok(!L.usableLabel({ status: 'auto', flags: ['too_large'] })); assert.ok(!L.usableLabel({ status: 'rejected', flags: [] })); assert.ok(!L.usableLabel(null));
  assert.equal(L.sendSummaryText({ frames: 70, train: 50, val: 20, bytes: 5 * 1048576 }), '70 labelled frames (50 training, 20 validation, 5.0 MB)');
  assert.match(L.sendSummaryText({ frames: 50, train: 50, val: 0, bytes: 1024 }), /no validation session/); assert.equal(L.sendSummaryText(null), '');
  assert.deepEqual(L.sentRows([{ name: 'cup', sent: '2026-01-02T03:04:05Z', submission_id: 'id1', frames: 9 }]), [{ name: 'cup', date: '2026-01-02 03:04', id: 'id1', frames: 9 }]);
  assert.deepEqual(L.sentRows(null), []);
});
