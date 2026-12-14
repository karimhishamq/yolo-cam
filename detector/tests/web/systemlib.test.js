const test = require('node:test');
const assert = require('node:assert/strict');
const S = require('../../web/systemlib.js');

const B = 'py3.11-x';
function view(over) {
  return Object.assign({
    enabled: true, reason: null, version: '1.2.0', builtin_version: '1.2.0', base: B, running: 'builtin', switching: null, last_failure: null,
    installed: [{ version: '1.0.3', installable: true, reason: null, notes: 'old fix' }],
    available: [
      { version: '1.4.0', requires_base: 'other', installable: false, reason: 'needs a new detector installation (built for other libraries)', notes: '', published: '2026-12-14T10:00:00Z' },
      { version: '1.3.0', requires_base: B, installable: true, reason: null, notes: 'Faster', published: '2026-12-13T09:00:00Z', package_sha256: 'a', package_bytes: 10 },
      { version: '1.2.0', requires_base: B, installable: false, reason: 'this version is running' },
      { version: '1.0.3', requires_base: B, installable: true, reason: null, notes: 'server notes' }
    ],
    update_available: { version: '1.3.0', notes: 'Faster' }
  }, over || {});
}

test('semver compare', () => {
  assert.equal(S.cmp('1.10.0', '1.9.9'), 1); assert.equal(S.cmp('1.2.0', '1.2.0'), 0); assert.equal(S.cmp('x', '0.0.1'), -1);
});

test('options: all versions newest first, built-in wins, running disabled, incompatible disabled with reason', () => {
  const o = S.options(view());
  assert.deepEqual(o.map(x => x.value), ['1.4.0', '1.3.0', 'builtin', '1.0.3']);
  assert.equal(o[0].label, '1.4.0 — newest (needs a new detector installation (built for other libraries))');
  assert.equal(o[0].disabled, true);
  assert.equal(o[1].label, '1.3.0 — newer'); assert.equal(o[1].disabled, false); assert.equal(o[1].download, true); assert.equal(o[1].notes, 'Faster');
  assert.equal(o[2].label, '1.2.0 — built-in · running'); assert.equal(o[2].disabled, true); assert.equal(o[2].running, true);
  assert.equal(o[3].label, '1.0.3 — older'); assert.equal(o[3].disabled, false); assert.equal(o[3].download, false);
  assert.equal(o[3].direction, 'older'); assert.equal(o[3].notes, 'server notes');
  assert.deepEqual(S.options(null), []);
});

test('options when running an installed version: built-in selectable as a revert', () => {
  const v = view({ version: '1.3.0', running: '1.3.0', installed: [{ version: '1.3.0', installable: false, reason: 'this version is running' }], available: [], update_available: null });
  const o = S.options(v);
  assert.deepEqual(o.map(x => [x.value, x.label, x.disabled]), [['1.3.0', '1.3.0 — newest · running', true], ['builtin', '1.2.0 — built-in · older', false]]);
  assert.equal(S.actionLabel(o[1]), 'Revert to selected version');
  assert.match(S.confirmText(v, o[1]), /^Go back to the built-in version 1\.2\.0 \(now: 1\.3\.0\)\?/);
  assert.match(S.confirmText(v, o[1]), /restarts/);
  assert.equal(S.defaultChoice(v, o), 'builtin');
  assert.equal(S.runningText(v), 'Running: installed from the update server');
});

test('disabled updates: everything disabled with the reason, running version still listed', () => {
  const v = view({ enabled: false, reason: 'no key', available: [], installed: [], update_available: null });
  const o = S.options(v);
  assert.deepEqual(o.map(x => [x.value, x.disabled]), [['builtin', true]]);
  assert.equal(S.defaultChoice(v, o), 'builtin');
});

test('default choice, banner, action label, confirm text', () => {
  const v = view(), o = S.options(v);
  assert.equal(S.defaultChoice(v, o), '1.3.0');
  assert.deepEqual(S.banner(v), { version: '1.3.0', text: 'Update available: version 1.3.0 (you have 1.2.0)', notes: 'Faster' });
  assert.equal(S.banner(view({ switching: { target: '1.3.0' } })), null);
  assert.equal(S.banner(view({ update_available: null })), null);
  assert.equal(S.banner(view({ last_failure: { version: '1.3.0', reason: 'x' } })), null);       // the offered version just failed
  { const o = S.options(view({ available: [{ version: '1.3.0', requires_base: 'b', installable: true, failed: { time: '2026-12-14T11:56:17Z', reason: 'x' } }] })).filter(x => x.version === '1.3.0')[0];
    assert.ok(/failed to start here 2026-12-14 11:56/.test(o.label) && !o.disabled && o.failed); }
  assert.equal(S.actionLabel(S.find(o, '1.3.0')), 'Install selected version');
  assert.match(S.confirmText(v, S.find(o, '1.3.0')), /downloaded from the update server/);
  assert.doesNotMatch(S.confirmText(v, S.find(o, '1.0.3')), /downloaded/);
  assert.equal(S.runningText(v), 'Running: built-in version (came with this installation)');
});

test('failure text and switch progress', () => {
  const f = { version: '1.3.0', reason: 'did not become healthy within 60 s', rolled_back_to: 'builtin', time: '2026-12-14T10:00:00Z' };
  assert.equal(S.failureText(view({ last_failure: f })), 'Version 1.3.0 could not start and was rolled back to the built-in version (did not become healthy within 60 s) · 2026-12-14 10:00.');
  assert.match(S.failureText(view({ last_failure: Object.assign({}, f, { rolled_back_to: '1.0.3' }) })), /rolled back to version 1\.0\.3/);
  assert.equal(S.failureText(view()), '');
  assert.equal(S.switchState('1.3.0', null, false).done, false);
  assert.equal(S.switchState('1.3.0', view({ switching: { target: '1.3.0', phase: 'starting' } }), true).done, false);
  let st = S.switchState('1.3.0', view({ running: '1.3.0', version: '1.3.0' }), true);
  assert.deepEqual([st.done, st.ok, st.text], [true, true, 'Now running version 1.3.0.']);
  st = S.switchState('1.3.0', view({ last_failure: f }), true);
  assert.equal(st.done, true); assert.equal(st.ok, false); assert.match(st.text, /could not start/);
  assert.equal(S.switchState('builtin', view(), true).ok, true);
  assert.equal(S.applyError(409, { error: 'a teaching job is running' }), 'a teaching job is running');
  assert.equal(S.applyError(0, null), 'Cannot reach the detector.');
});
