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
