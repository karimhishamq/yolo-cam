const test = require('node:test');
const assert = require('node:assert/strict');
const D = require('../../web/detectlib.js');

const resp = {
  allow_import: true, default_custom: 'custom:m2',
  models: [
    { id: 'fast', kind: 'coco', name: 'COCO Fast (n)', classes: new Array(80).fill('x') },
    { id: 'accurate', kind: 'coco', name: 'COCO Accurate (s)', classes: new Array(80).fill('x') },
    { id: 'custom:m2', kind: 'custom', model_id: 'm2', name: 'bottle', version: '3', classes: ['bottle', 'cup'], imgsz: 480, installed: '2026-12-10T12:00:00Z' }
  ]
};

test('model options: COCO first, then custom with version + class tooltip', () => {
  const o = D.modelOptions(resp);
  assert.deepEqual(o.map(x => x.value), ['fast', 'accurate', 'custom:m2']);
  assert.equal(o[2].label, 'bottle v3'); assert.match(o[2].title, /2 classes: bottle, cup \(input 480 px\)/); assert.equal(o[2].custom, true);
  assert.deepEqual(D.modelOptions(null), []);
});

test('reconcile keeps installed choice, falls back when removed', () => {
  assert.deepEqual(D.reconcile(resp, 'custom:m2'), { model: 'custom:m2', fellBack: false });
  assert.deepEqual(D.reconcile(resp, 'accurate'), { model: 'accurate', fellBack: false });
  assert.deepEqual(D.reconcile(resp, 'custom:gone'), { model: 'fast', fellBack: true });
  assert.deepEqual(D.reconcile(null, 'fast'), { model: 'fast', fellBack: false });
});

test('exclude is COCO-only; reply label; import errors', () => {
  assert.deepEqual(D.excludeFor('fast', true), [0]); assert.deepEqual(D.excludeFor('custom:m2', true), []); assert.deepEqual(D.excludeFor('accurate', false), []);
  assert.equal(D.replyLabel(resp, { model: 'custom', model_id: 'm2' }), 'custom: bottle');
  assert.equal(D.replyLabel(resp, { model: 'custom', model_id: 'zz' }), 'custom: zz');
  assert.equal(D.replyLabel(resp, { model: 'fast' }), 'fast');
  assert.equal(D.importError(422, { error: 'imgsz mismatch' }), 'imgsz mismatch');
  assert.match(D.importError(403, null), /disabled/); assert.match(D.importError(0, null), /reach/);
});

test('update banner items: new / update / neutral after rollback; nothing when disabled', () => {
  const view = { enabled: true, available: [
    { key: 'helmets', release: 1, kind: 'new', name: 'Helmets', version: '20261210.1', classes: ['helmet'], package_bytes: 3 * 1048576, notes: 'hi', published: '2026-12-10T12:00:00Z' },
    { key: 'pen-mouse', release: 3, kind: 'update', name: 'Pen+Mouse', installed_release: 2 },
    { key: 'cups', release: 5, kind: 'update', name: 'Cups', installed_release: 4, rolled_back: true }] };
  const it = D.updateItems(view);
  assert.equal(it[0].title, 'New model available: Helmets (release 1)'); assert.equal(it[0].button, 'Install now');
  assert.match(it[0].meta, /1 classes: helmet · 3\.0 MB · published 2026-12-10 12:00/); assert.equal(it[0].notes, 'hi');
  assert.equal(it[1].title, 'Update available: Pen+Mouse (release 3) - installed: release 2'); assert.equal(it[1].button, 'Update now');
  assert.match(it[2].title, /^Newer release available: Cups \(release 5\) - you are using release 4/);
  assert.deepEqual(D.updateItems({ enabled: false, available: view.available }), []);
  assert.deepEqual(D.updateItems(null), []);
});

test('version rows mark installed and classify rollback / update; prompts and errors', () => {
  const m = { key: 'pen-mouse', name: 'Pen+Mouse', installed_release: 2, latest: 3, releases: [
    { release: 3, version: 'c', published: '2026-12-15T10:00:00Z', notes: 'better', package_bytes: 2048 },
    { release: 2, version: 'b', installed: true }, { release: 1, version: 'a' }] };
  const rows = D.versionRows(m);
  assert.deepEqual(rows.map(r => [r.release, r.action, r.installed, r.latest]), [[3, 'update', false, true], [2, null, true, false], [1, 'rollback', false, false]]);
  assert.equal(rows[0].label, 'Release 3 (vc)'); assert.equal(rows[0].size, '2 KB'); assert.equal(rows[0].date, '2026-12-15 10:00');
  assert.match(D.switchPrompt(m, rows[2]), /^Go back to an older version of "Pen\+Mouse": release 1 \(now: release 2\)/);
  assert.match(D.switchPrompt(m, rows[0]), /^Switch to a newer version/);
  assert.deepEqual(D.versionRows(null), []);
  assert.equal(D.updateError(422, { error: 'checksum' }), 'checksum'); assert.match(D.updateError(0, null), /reach/); assert.match(D.updateError(500, null), /HTTP 500/);
  assert.equal(D.fmtBytes(10), '10 B'); assert.equal(D.fmtBytes(null), '');
});

// ---- per-object thresholds (V5 trainer packages) ----
const thrModel = { id: 'custom:m5', kind: 'custom', name: 'pen-mouse', classes: ['Pen', 'Mouse', 'Cup'], thresholds: { Pen: 0.52, Mouse: 0.31 } };
const close = (a, b) => a.forEach((x, i) => assert.ok(Math.abs(x - b[i]) < 1e-9, a + ' vs ' + b));

test('per-object thresholds: effective value per class id = t + slider - 0.35, clamped; missing -> slider', () => {
  close(D.classThresholds(thrModel, 0.35), [0.52, 0.31, 0.35]);
  close(D.classThresholds(thrModel, 0.55), [0.72, 0.51, 0.55]);
  close(D.classThresholds(thrModel, 0.05), [0.22, 0.05, 0.05]);
  close(D.classThresholds(thrModel, 0.95), [0.95, 0.91, 0.95]);
  assert.equal(D.classThresholds(resp.models[0], 0.35), null);                         // COCO
  assert.equal(D.classThresholds(resp.models[2], 0.35), null);                         // custom model without thresholds
  assert.equal(D.classThresholds({ kind: 'custom', classes: ['a'], thresholds: { b: 0.5, a: 'x' } }, 0.35), null);
  assert.equal(D.classThresholds(null, 0.35), null);
});
test('per-object thresholds: note next to the Conf slider', () => {
  assert.equal(D.thresholdNote(thrModel), 'Auto per object (Pen 0.52, Mouse 0.31) · slider shifts all');
  assert.equal(D.thresholdNote(resp.models[2]), '');
  assert.equal(D.thresholdNote(resp.models[0]), '');
  const many = { kind: 'custom', classes: ['a', 'b', 'c', 'd', 'e', 'f'], thresholds: { a: 0.5, b: 0.4, c: 0.3, d: 0.2, e: 0.6, f: 0.7 } };
  assert.equal(D.thresholdNote(many), 'Auto per object (a 0.50, b 0.40, c 0.30, d 0.20, +2 more) · slider shifts all');
  assert.equal(D.hasThresholds(thrModel), true); assert.equal(D.hasThresholds(resp.models[2]), false);
});
