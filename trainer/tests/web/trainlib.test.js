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
  assert.equal(L.jobBadgeText({ type: 'dataset', state: 'training', progress: { pct_total: 5 } }), 'Building dataset 5.0%');
  assert.equal(L.jobBadgeText({ type: 'train', state: 'done', progress: {} }), '');
  assert.equal(L.jobBadgeText(null), '');
});

test('pickActiveJob / pickTrainJob', () => {
  const list = [{ id: 'a', type: 'dataset', state: 'done' }, { id: 'b', type: 'train', state: 'done' }, { id: 'c', type: 'train', state: 'training' }];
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

const obj = (t, v) => ({ id: 'o', name: 'o', sessions: [t && Object.assign({ role: 'train' }, t), v && Object.assign({ role: 'val' }, v)].filter(Boolean) });

test('object status, session summary, labels for imported objects', () => {
  assert.equal(L.objectStatus(obj()).key, 'empty'); assert.equal(L.objectStatus(obj({ state: 'finished', selected: 0 })).key, 'empty');
  assert.equal(L.objectStatus(obj({ state: 'finished', selected: 5, labelled: 5, rejected: 5 })).key, 'empty');
  const rdy = obj({ state: 'finished', frames: 60, selected: 60, labelled: 60, accepted: 10, auto: 40, rejected: 10 }, { state: 'finished', frames: 40, selected: 40, labelled: 40, auto: 30, rejected: 10 });
  assert.equal(L.objectStatus(rdy).key, 'ready'); assert.match(L.objectStatus(rdy).text, /50 labelled frames \+ 30 validation/); assert.ok(L.isReady(rdy));
  assert.equal(L.labelledFrames(rdy), 80);
  assert.equal(L.sessionSummary(rdy), 'train 50 labelled / 60 frames · validation 30 labelled / 40 frames'); assert.equal(L.sessionSummary(obj()), 'no sessions');
  assert.equal(L.objectLabel({ id: 'pen-1a2b', name: 'Pen', customer: 'acme' }), 'Pen · acme'); assert.equal(L.objectLabel({ id: 'x-1', name: 'Cup' }), 'Cup');
  assert.equal(L.fmtDate('2026-12-12T10:01:00Z'), '2026-12-12 10:01'); assert.equal(L.fmtDate(null), '–');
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
  assert.ok(w.some(x => /only 10 labelled/.test(x))); assert.ok(w.some(x => /no labelled validation/.test(x))); assert.ok(w.some(x => /imbalanced/.test(x)));
  const dup = L.classWarnings([Object.assign(obj(), { name: 'Pen', class_name: 'pen', customer: 'a' }), Object.assign(obj(), { name: 'pen', customer: 'b' })]);
  assert.ok(dup.some(x => /numbered in the model/.test(x))); assert.ok(!L.classWarnings([ready]).some(x => /numbered in the model/.test(x)));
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

test('fmtCheckTime: time only today, date + time otherwise', () => {
  assert.equal(L.fmtCheckTime('2026-12-14T13:21:05Z', '2026-12-14T18:00:00.000Z'), '13:21');
  assert.equal(L.fmtCheckTime('2026-12-13T13:21:05Z', '2026-12-14T18:00:00.000Z'), '2026-12-13 13:21');
  assert.equal(L.fmtCheckTime(null, '2026-12-14T18:00:00.000Z'), 'not yet');
});

test('thresholdView: Results card "Detection thresholds" (V5 models only)', () => {
  assert.equal(L.thresholdView({ name: 'old', classes: ['pen'] }), null);                       // trained before V5
  const m = { classes: ['Pen', 'Mouse'], thresholds: { Pen: 0.52, Mouse: 0.35 }, threshold_info: { basis: 'validation_session', classes: {
    Pen: { threshold: 0.52, precision: 0.91, recall: 0.86, f1: 0.88, val_instances: 40, status: 'ok' },
    Mouse: { threshold: 0.35, precision: 1, recall: 0.5, f1: 0.66, val_instances: 5, status: 'not_enough_data' } } } };
  const v = L.thresholdView(m);
  assert.equal(v.error, ''); assert.equal(v.note, '');
  assert.deepEqual(v.rows.map(r => [r.cls, r.threshold, r.precision, r.recall, r.instances, r.status]),
    [['Pen', 0.52, 0.91, 0.86, 40, 'ok'], ['Mouse', 0.35, 1, 0.5, 5, 'not_enough_data']]);
  assert.match(v.rows[1].statusText, /default/);
  const held = L.thresholdView(Object.assign({}, m, { threshold_info: Object.assign({}, m.threshold_info, { basis: 'held_out_frames' }) }));
  assert.match(held.note, /^estimated on frames from the training recording - record a validation video on another background/);
  const err = L.thresholdView({ classes: ['Pen'], threshold_info: { error: 'RuntimeError: boom' } });
  assert.deepEqual(err.rows, []); assert.match(err.error, /boom/); assert.match(err.error, /Conf slider/);
});

// ---- Backgrounds tab (V6 photo library) ----
test('fetchCount clamps to 1..3000, junk -> 1000', () => {
  assert.equal(L.fetchCount('250'), 250); assert.equal(L.fetchCount(0), 1); assert.equal(L.fetchCount(9999), 3000);
  assert.equal(L.fetchCount(''), 1000); assert.equal(L.fetchCount('abc'), 1000); assert.equal(L.fetchCount(12.6), 13);
});

test('library photo helpers', () => {
  assert.equal(L.toggleState('pending'), 'approved'); assert.equal(L.toggleState('filtered'), 'approved'); assert.equal(L.toggleState('approved'), 'pending');
  assert.equal(L.photoInfo({ state: 'filtered', reason: 'person (confidence 0.90)', coco: ['person', 'chair'], w: 640, h: 480 }),
    'Filtered: person (confidence 0.90) · seen: person, chair · 640x480');
  assert.equal(L.photoInfo({ state: 'pending', note: 'not checked for people (x)' }), 'pending · not checked for people (x)');
  assert.equal(L.pageText({ total: 0 }), 'No photos');
  assert.equal(L.pageText({ total: 61, page: 1, pages: 2 }), 'Page 2 of 2 (61 photos)');
  assert.equal(L.fetchResultText({ added: 980, filtered: 300, skipped: 41, person_check: 'ok' }), 'Added 980 photos for review, 300 filtered, 41 skipped.');
  assert.match(L.fetchResultText({ added: 1, person_check: 'unavailable: no torch' }), /^Added 1 photo for review\. People check unavailable/);
  assert.equal(L.jobBadgeText({ type: 'library', state: 'training', progress: { pct_total: 40 } }), 'Fetching photos 40%');
});

test('testView: Results card "Test (held-out frames)" (V6)', () => {
  assert.deepEqual(L.testView({ name: 'old', classes: ['Pen'] }), { rows: [], warn: [], none: 'No test set (trained before V6).' });
  assert.match(L.testView({ classes: ['Pen'], test_info: { error: 'RuntimeError: boom' } }).none, /^Could not be computed \(RuntimeError: boom\)/);
  const m = { classes: ['Pen', 'Mouse', 'Cup'], metrics: { recall_mask: 0.9 },
    threshold_info: { classes: { Pen: { recall: 0.98 }, Mouse: { recall: 0.9 } } },
    test_info: { images: 70, classes: {
      Pen: { basis: 'separate_session', status: 'ok', threshold: 0.45, instances: 50, found: 47, missed: 3, false: 1, precision: 0.979, recall: 0.94 },
      Mouse: { basis: 'time_block', status: 'ok', threshold: 0.35, instances: 20, found: 12, missed: 8, false: 0, precision: 1, recall: 0.6 },
      Cup: { basis: 'too_few', status: 'too_few' } } } };
  const v = L.testView(m);
  assert.equal(v.none, '');
  assert.deepEqual(v.rows.map(r => [r.cls, r.text, r.basis, r.recall, r.valRecall, r.worse]), [
    ['Pen', 'found 47/50 · 1 false', 'separate recording', 0.94, 0.98, false],
    ['Mouse', 'found 12/20', 'separate time block', 0.6, 0.9, true],
    ['Cup', 'too few frames for a test set', '', null, 0.9, false]]);
  assert.deepEqual(v.warn, ['Mouse']);
  // no per-class validation recall (thresholds failed) -> the overall validation recall
  const noThr = L.testView(Object.assign({}, m, { threshold_info: { error: 'x' } }));
  assert.deepEqual(noThr.rows.map(r => r.valRecall), [0.9, 0.9, 0.9]); assert.deepEqual(noThr.warn, ['Mouse']);
  // trained on a dataset without test frames
  assert.equal(L.testView({ classes: ['Pen'], test_info: { images: 0, classes: { Pen: { basis: 'off', status: 'off' } } } }).none, 'No test set (turned off for this dataset).');
  assert.equal(L.testView({ classes: ['Pen'], test_info: { images: 0, classes: { Pen: { basis: 'too_few', status: 'too_few' } } } }).none, 'No test set (too few frames).');
});
