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
  assert.equal(D.thresholdNote(thrModel), 'Auto per object (learned) · slider shifts all');
  assert.equal(D.thresholdNote(resp.models[2]), '');
  assert.equal(D.thresholdNote(resp.models[0]), '');
  assert.equal(D.thresholdNote(thrModel, { Pen: 0.6, Ghost: 0.2 }), '1 manual · slider shifts the others');
  assert.equal(D.thresholdNote(resp.models[2], { bottle: 0.6 }), '1 manual · slider shifts the others');
  assert.equal(D.thresholdNote(resp.models[2], { bottle: 0.6, cup: 0.4 }), 'All objects set manually · slider not used');
  assert.equal(D.thresholdNote(resp.models[0], { x: 0.5 }), '');                     // COCO: no per-object values
  assert.equal(D.hasThresholds(thrModel), true); assert.equal(D.hasThresholds(resp.models[2]), false);
});

// ---- per-object overrides (V6 Settings "Per object") ----
test('per-object overrides: effective thresholds, manual values not shifted, stale / bad ignored', () => {
  const ov = { Pen: 0.7, Ghost: 0.9, Mouse: 'x' };
  close(D.classThresholds(thrModel, 0.35, ov), [0.7, 0.31, 0.35]);
  close(D.classThresholds(thrModel, 0.55, ov), [0.7, 0.51, 0.55]);                   // slider shifts only the automatic ones
  close(D.classThresholds(thrModel, 0.35, { Cup: 1.4, Mouse: -1 }), [0.52, 0.05, 0.95]);   // clamped
  close(D.classThresholds(resp.models[2], 0.4, { cup: 0.2 }), [0.4, 0.2]);           // model without learned values
  assert.equal(D.classThresholds(resp.models[2], 0.4, { ghost: 0.2 }), null);        // only stale names: one threshold
  assert.equal(D.classThresholds(resp.models[0], 0.4, { x: 0.2 }), null);            // COCO
  assert.deepEqual(D.cleanOverrides(thrModel, ov), { Pen: 0.7 });
  assert.deepEqual(D.cleanOverrides(thrModel, null), {});
  assert.deepEqual(D.classConfMsg(thrModel, ov), { Pen: 0.7 });
  assert.equal(D.classConfMsg(thrModel, { Ghost: 0.5 }), null);
  const rows = D.perObjectRows(thrModel, 0.45, ov);
  assert.deepEqual(rows.map(r => [r.name, +r.value.toFixed(2), +r.auto.toFixed(2), r.manual]), [['Pen', 0.7, 0.62, true], ['Mouse', 0.41, 0.41, false], ['Cup', 0.45, 0.45, false]]);
  assert.deepEqual(D.perObjectRows(resp.models[0], 0.35, {}), []);
  assert.deepEqual(D.perObjectRows(resp.models[2], 0.3, {}).map(r => r.value), [0.3, 0.3]);   // no learned values: the slider
});

test('per-object overrides: set / reset / reset all', () => {
  let ov = D.setOverride({}, 'Pen', 0.456);
  assert.deepEqual(ov, { Pen: 0.46 });
  assert.deepEqual(D.setOverride(ov, 'Mouse', 1.2), { Pen: 0.46, Mouse: 0.95 });
  assert.deepEqual(D.setOverride(ov, 'Mouse', NaN), { Pen: 0.46 });
  const two = D.setOverride(ov, 'Cup', 0.2);
  assert.deepEqual(D.resetOverride(two, 'Pen'), { Cup: 0.2 });
  assert.deepEqual(two, { Pen: 0.46, Cup: 0.2 });                                    // helpers never mutate
  close(D.classThresholds(thrModel, 0.35, D.resetOverride(two, 'Cup')), [0.46, 0.31, 0.35]);
  assert.equal(D.classThresholds(resp.models[2], 0.35, {}), null);                   // reset all ({}) -> automatic
});

test('per-object overrides: persistence key per model line, load / save', () => {
  const r1 = { id: 'custom:pm-r1', model_id: 'pm-r1', kind: 'custom', name: 'Pen+Mouse', key: 'pen-mouse', release: 1, classes: ['Pen', 'Mouse'] };
  const r2 = Object.assign({}, r1, { id: 'custom:pm-r2', model_id: 'pm-r2', release: 2, classes: ['Pen'] });
  assert.equal(D.overrideKey(r1), 'yc_objconf:key:pen-mouse');
  assert.equal(D.overrideKey(r2), D.overrideKey(r1));                                // survives a new release of the line
  assert.equal(D.overrideKey(resp.models[2]), 'yc_objconf:name:bottle');              // imported (no update key): by name
  assert.equal(D.overrideKey({ kind: 'custom', model_id: 'x1' }), 'yc_objconf:id:x1');
  assert.equal(D.overrideKey(resp.models[0]), null); assert.equal(D.overrideKey(null), null);
  const mem = {}, st = { getItem: k => (k in mem ? mem[k] : null), setItem: (k, v) => { mem[k] = String(v); }, removeItem: k => { delete mem[k]; } };
  D.saveOverrides(st, r1, { Pen: 0.6, Mouse: 0.2 });
  assert.deepEqual(D.loadOverrides(st, r2), { Pen: 0.6, Mouse: 0.2 });
  assert.deepEqual(D.cleanOverrides(r2, D.loadOverrides(st, r2)), { Pen: 0.6 });   // class gone in release 2: ignored
  D.saveOverrides(st, r1, {});
  assert.deepEqual(mem, {});                                                         // reset all removes the entry
  mem['yc_objconf:name:bottle'] = '{bad'; assert.deepEqual(D.loadOverrides(st, resp.models[2]), {});
  mem['yc_objconf:name:bottle'] = '[1,2]'; assert.deepEqual(D.loadOverrides(st, resp.models[2]), {});
  assert.deepEqual(D.loadOverrides(st, resp.models[0]), {}); assert.deepEqual(D.loadOverrides(null, r1), {});
  D.saveOverrides({ setItem() { throw new Error('quota'); }, removeItem() {} }, r1, { Pen: 0.5 });   // never throws
});
