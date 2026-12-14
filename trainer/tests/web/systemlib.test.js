// trainer/web/systemlib.js: the "System updates" helpers shared with the detector (byte-identical copy of
// detector/web/systemlib.js, which has its own full tests in detector/tests/web/systemlib.test.js). Here: the copy is
// identical, trainer wording, and the trainer's job-running block (view.blocked).
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const S = require('../../web/systemlib.js');

const B = 'py3.11-t';
function view(over) {
  return Object.assign({
    enabled: true, reason: null, version: 'V10', builtin_version: 'V10', base: B, running: 'builtin', switching: null, last_failure: null,
    installed: [{ version: 'V4', installable: true, reason: null, notes: '' }],
    available: [{ version: 'V11', requires_base: B, installable: true, reason: null, notes: 'Faster', published: '2026-12-13T09:00:00Z' }],
    update_available: { version: 'V11', notes: 'Faster' }, blocked: null, job_running: null
  }, over || {});
}

test('identical to the detector copy (one shared file, shipped in both packages)', { skip: !fs.existsSync(path.join(__dirname, '../../../detector/web/systemlib.js')) && 'no detector tree' }, () => {
  const norm = p => fs.readFileSync(p, 'utf8').replace(/\r\n/g, '\n');
  assert.equal(norm(path.join(__dirname, '../../web/systemlib.js')), norm(path.join(__dirname, '../../../detector/web/systemlib.js')),
    'trainer/web/systemlib.js and detector/web/systemlib.js differ: change both');
});

test('trainer wording', () => {
  const W = S.words('trainer'), v = view(), o = S.options(v), v11 = S.find(o, 'V11');
  const t = S.confirmText(v, v11, W);
  assert.match(t, /^Switch to version V11 \(now: V10\)\?/);
  assert.match(t, /The trainer then restarts on it/); assert.match(t, /the trainer goes back to V10 by itself/);
  assert.doesNotMatch(t, /detector|detection/);
  assert.equal(S.applyError(0, null, W), 'Cannot reach the trainer.');
  assert.equal(S.switchState('V11', null, false, W).text, 'The trainer is restarting…');
  assert.equal(S.switchState('V11', view({ switching: { target: 'V11', phase: 'requested' } }), true, W).text, 'Stopping the trainer…');
  assert.equal(S.words('nope').noun, 'detector');
  assert.match(S.confirmText(v, v11), /The detector then restarts/);                                // default wording: detector
});

test('a running job blocks every switch, the running version stays listed', () => {
  const v = view({ blocked: 'A training (pens) is running: switching the trainer version is blocked until it has finished', job_running: { id: 'j', type: 'train' } });
  const o = S.options(v);
  assert.deepEqual(o.map(x => [x.value, x.disabled]), [['V11', true], ['builtin', true], ['V4', true]]);
  assert.equal(S.find(o, 'V11').reason, 'blocked while a job runs');
  assert.equal(S.defaultChoice(v, o), 'builtin');                                                   // nothing selectable: the running one
  assert.equal(S.find(S.options(view()), 'V11').disabled, false);                                   // not blocked: selectable again
});
