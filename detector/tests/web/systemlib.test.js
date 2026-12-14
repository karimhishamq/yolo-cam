const test = require('node:test');
const assert = require('node:assert/strict');
const S = require('../../web/systemlib.js');

const B = 'py3.11-x';
function view(over) {
  return Object.assign({
    enabled: true, reason: null, version: 'V10', builtin_version: 'V10', base: B, running: 'builtin', switching: null, last_failure: null,
    installed: [{ version: 'V4', installable: true, reason: null, notes: 'old fix' }],
    available: [
      { version: 'V12', requires_base: 'other', installable: false, reason: 'needs a new detector installation (built for other libraries)', notes: '', published: '2026-12-14T10:00:00Z' },
      { version: 'V11', requires_base: B, installable: true, reason: null, notes: 'Faster', published: '2026-12-13T09:00:00Z', package_sha256: 'a', package_bytes: 10 },
      { version: 'V10', requires_base: B, installable: false, reason: 'this version is running' },
      { version: 'V4', requires_base: B, installable: true, reason: null, notes: 'server notes' }
    ],
    update_available: { version: 'V11', notes: 'Faster' }
  }, over || {});
}

// built-in V10 with an older V4 and newer V11/V12: the list must sort by number (as text 'V4' > 'V10')
test('version names V<n>: parse + numeric compare', () => {
  assert.equal(S.cmp('V10', 'V9'), 1); assert.equal(S.cmp('V9', 'V10'), -1); assert.equal(S.cmp('V10', 'V10'), 0);
  assert.equal(S.cmp('x', 'V1'), -1); assert.equal(S.cmp('1.2.0', 'V1'), -1); assert.equal(S.cmp('builtin', 'junk'), 0);
  ['V1', 'V2', 'V10', 'V9999'].forEach(v => assert.equal(S.parse(v), +v.slice(1), v));
  ['v1', 'V0', 'V01', 'V1.2', '1.2.0', 'V10000', 'V', 'V1 ', ' V1', 'V1\n', 'builtin', '', null, undefined, 1].forEach(v => assert.equal(S.parse(v), null, String(v)));
});

test('legacy x.y.z versions from an old volume / server are not listed', () => {
  const o = S.options(view({ installed: [{ version: '1.2.1', installable: true }, { version: 'V4', installable: true }],
    available: [{ version: '1.2.2', requires_base: 'py3.11-x', installable: true }], update_available: null }));
  assert.deepEqual(o.map(x => x.value), ['builtin', 'V4']);
});

test('options: all versions newest first, built-in wins, running disabled, incompatible disabled with reason', () => {
  const o = S.options(view());
  assert.deepEqual(o.map(x => x.value), ['V12', 'V11', 'builtin', 'V4']);
  assert.equal(o[0].label, 'V12 — newest (needs a new detector installation (built for other libraries))');
  assert.equal(o[0].disabled, true);
  assert.equal(o[1].label, 'V11 — newer'); assert.equal(o[1].disabled, false); assert.equal(o[1].download, true); assert.equal(o[1].notes, 'Faster');
  assert.equal(o[2].label, 'V10 — built-in · running'); assert.equal(o[2].disabled, true); assert.equal(o[2].running, true);
  assert.equal(o[3].label, 'V4 — older'); assert.equal(o[3].disabled, false); assert.equal(o[3].download, false);
  assert.equal(o[3].direction, 'older'); assert.equal(o[3].notes, 'server notes');
  assert.deepEqual(S.options(null), []);
});

test('options when running an installed version: built-in selectable as a revert', () => {
  const v = view({ version: 'V11', running: 'V11', installed: [{ version: 'V11', installable: false, reason: 'this version is running' }], available: [], update_available: null });
  const o = S.options(v);
  assert.deepEqual(o.map(x => [x.value, x.label, x.disabled]), [['V11', 'V11 — newest · running', true], ['builtin', 'V10 — built-in · older', false]]);
  assert.equal(S.actionLabel(o[1]), 'Revert to selected version');
  assert.match(S.confirmText(v, o[1]), /^Go back to the built-in version V10 \(now: V11\)\?/);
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

test('default choice never preselects a version that failed to start here', () => {
  const v = view({ update_available: null, installed: [],
    available: [{ version: 'V12', requires_base: B, installable: true, failed: { time: '2026-12-14T11:56:17Z', reason: 'x' } },
                { version: 'V11', requires_base: B, installable: true }] });
  assert.equal(S.defaultChoice(v, S.options(v)), 'V11');
  const only = view({ update_available: null, installed: [], available: [{ version: 'V12', requires_base: B, installable: true, failed: { time: 't', reason: 'x' } }] });
  assert.equal(S.defaultChoice(only, S.options(only)), 'builtin');   // falls back to the running version
});

test('default choice, banner, action label, confirm text', () => {
  const v = view(), o = S.options(v);
  assert.equal(S.defaultChoice(v, o), 'V11');
  assert.deepEqual(S.banner(v), { version: 'V11', text: 'Update available: version V11 (you have V10)', notes: 'Faster' });
  assert.equal(S.banner(view({ switching: { target: 'V11' } })), null);
  assert.equal(S.banner(view({ update_available: null })), null);
  assert.equal(S.banner(view({ last_failure: { version: 'V11', reason: 'x' } })), null);       // the offered version just failed
  { const o = S.options(view({ available: [{ version: 'V11', requires_base: 'b', installable: true, failed: { time: '2026-12-14T11:56:17Z', reason: 'x' } }] })).filter(x => x.version === 'V11')[0];
    assert.ok(/failed to start here 2026-12-14 11:56/.test(o.label) && !o.disabled && o.failed); }
  assert.equal(S.actionLabel(S.find(o, 'V11')), 'Install selected version');
  assert.match(S.confirmText(v, S.find(o, 'V11')), /downloaded from the update server/);
  assert.doesNotMatch(S.confirmText(v, S.find(o, 'V4')), /downloaded/);
  assert.equal(S.runningText(v), 'Running: built-in version (came with this installation)');
});

test('failure text and switch progress', () => {
  const f = { version: 'V11', reason: 'did not become healthy within 60 s', rolled_back_to: 'builtin', time: '2026-12-14T10:00:00Z' };
  assert.equal(S.failureText(view({ last_failure: f })), 'Version V11 could not start and was rolled back to the built-in version (did not become healthy within 60 s) · 2026-12-14 10:00.');
  assert.match(S.failureText(view({ last_failure: Object.assign({}, f, { rolled_back_to: 'V4' }) })), /rolled back to version V4/);
  assert.equal(S.failureText(view()), '');
  assert.equal(S.switchState('V11', null, false).done, false);
  assert.equal(S.switchState('V11', view({ switching: { target: 'V11', phase: 'starting' } }), true).done, false);
  let st = S.switchState('V11', view({ running: 'V11', version: 'V11' }), true);
  assert.deepEqual([st.done, st.ok, st.text], [true, true, 'Now running version V11.']);
  st = S.switchState('V11', view({ last_failure: f }), true);
  assert.equal(st.done, true); assert.equal(st.ok, false); assert.match(st.text, /could not start/);
  assert.equal(S.switchState('builtin', view(), true).ok, true);
  assert.equal(S.applyError(409, { error: 'a teaching job is running' }), 'a teaching job is running');
  assert.equal(S.applyError(0, null), 'Cannot reach the detector.');
});
