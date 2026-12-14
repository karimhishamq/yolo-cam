/* Pure helpers for the "System updates" tab (software versions; GET /api/detect/system or /api/train/system). No DOM.
   UMD: window.SystemLib / require().
   SHARED FILE: detector/web/systemlib.js and trainer/web/systemlib.js are byte-identical copies (each module's package
   carries its own web/ tree); trainer/tests/web/systemlib.test.js fails when they differ. Module wording comes from the
   optional `words` argument (default: the detector's), e.g. SystemLib.words('trainer'). */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.SystemLib = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  // Versions are named like the git branch they are built from: 'V' + 1..9999 (V1, V2 ... V10), no leading zeros.
  // Returns the number, or null for anything else ('builtin', legacy 'x.y.z' names, junk).
  function parse(v) {
    var m = /^V([1-9][0-9]{0,3})$/.exec(typeof v === 'string' ? v : '');
    return m ? +m[1] : null;
  }
  // compare by the number (V10 > V9); unparsable versions sort lowest
  function cmp(a, b) {
    var x = parse(a), y = parse(b);
    if (x === null) x = -1;
    if (y === null) y = -1;
    return x === y ? 0 : x < y ? -1 : 1;
  }
  function fmtDate(iso) { return iso ? String(iso).replace('T', ' ').slice(0, 16) : ''; }
  // module wording: noun + what a switch interrupts
  var WORDS = {
    detector: { noun: 'detector', interrupts: 'live detection and teaching are interrupted' },
    trainer: { noun: 'trainer', interrupts: 'the Train page is unavailable (no job can run during a switch)' }
  };
  function words(w) { return typeof w === 'string' ? (WORDS[w] || WORDS.detector) : (w || WORDS.detector); }
  function isRunning(view, value) { return !!view && (value === view.running || (value !== 'builtin' && value === view.version)); }

  // Every version the customer can see: the built-in one, versions installed in the volume, versions offered by the
  // update server (newest first, one entry per version number; the built-in copy wins over a download of the same number).
  function options(view) {
    if (!view) return [];
    var byVer = {}, list = [];
    function add(value, version, extra) {
      if (!parse(version)) return;
      var e = byVer[version];
      if (!e) { e = byVer[version] = { value: value, version: version, builtin: false, installed: false, offered: false, installable: true, reason: null, notes: '', published: null }; list.push(e); }
      for (var k in extra) if (extra[k] != null && extra[k] !== '' && !(k === 'installable' && e.builtin)) e[k] = extra[k];
      return e;
    }
    if (view.builtin_version) add('builtin', view.builtin_version, { builtin: true });
    (view.installed || []).forEach(function (i) {
      if (byVer[i.version] && byVer[i.version].builtin) return;
      add(i.version, i.version, { installed: true, installable: !!i.installable, reason: i.reason, notes: i.notes, failed: i.failed });
    });
    (view.available || []).forEach(function (a) {
      if (byVer[a.version] && byVer[a.version].builtin) return;
      var e = add(a.version, a.version, { offered: true, notes: a.notes, published: a.published, failed: a.failed });
      if (e && !e.installed) { e.installable = !!a.installable; e.reason = a.reason || null; }
    });
    if (view.running && view.running !== 'builtin' && !byVer[view.running]) add(view.running, view.running, { installed: true });
    list.sort(function (a, b) { return cmp(b.version, a.version); });
    var cur = view.version;
    return list.map(function (e, idx) {
      var running = isRunning(view, e.value) || (e.builtin && view.running === 'builtin');
      var tags = [];
      if (idx === 0 && list.length > 1) tags.push('newest');
      if (e.builtin) tags.push('built-in');
      if (e.failed && !running) tags.push('failed to start here ' + fmtDate(e.failed.time));
      if (running) tags.push('running');
      else if (idx !== 0 && cmp(e.version, cur) < 0) tags.push('older');
      else if (idx !== 0 && cmp(e.version, cur) > 0) tags.push('newer');
      // view.blocked (trainer: a job is running): nothing can be switched to until it has finished
      var reason = running ? 'running now' : !view.enabled ? (view.reason || 'software updates are off') : view.blocked ? 'blocked while a job runs' : (e.builtin ? null : e.reason);
      var disabled = running || !view.enabled || !!view.blocked || (!e.builtin && !e.installable);
      return { value: e.value, version: e.version, label: e.version + (tags.length ? ' — ' + tags.join(' · ') : '') + (disabled && !running && reason ? ' (' + reason + ')' : ''),
        disabled: disabled, reason: reason, notes: e.notes || '', published: fmtDate(e.published), builtin: e.builtin, running: running,
        direction: cmp(e.version, cur) < 0 ? 'older' : cmp(e.version, cur) > 0 ? 'newer' : 'same', download: !e.builtin && !e.installed, failed: e.failed || null };
    });
  }
  // the option to preselect: the offered update, else the first selectable one, else the running one
  function defaultChoice(view, opts) {
    var up = view && view.update_available, i;
    if (up) for (i = 0; i < opts.length; i++) if (opts[i].value === up.version && !opts[i].disabled) return up.version;
    for (i = 0; i < opts.length; i++) if (!opts[i].disabled && !opts[i].failed) return opts[i].value;   // never preselect a version that failed here
    for (i = 0; i < opts.length; i++) if (opts[i].running) return opts[i].value;
    return opts.length ? opts[0].value : null;
  }
  function find(opts, value) { return opts.filter(function (o) { return o.value === value; })[0] || null; }
  function runningText(view) {
    if (!view) return '';
    return view.running === 'builtin' ? 'Running: built-in version (came with this installation)' : 'Running: installed from the update server';
  }
  function banner(view) {
    var u = view && view.update_available;
    if (!u || view.switching) return null;
    if (view.last_failure && view.last_failure.version === u.version) return null;   // just failed: no nagging, still in the list
    return { version: u.version, text: 'Update available: version ' + u.version + ' (you have ' + view.version + ')', notes: u.notes || '' };
  }
  function actionLabel(opt) {
    if (!opt) return 'Install selected version';
    return opt.direction === 'older' ? 'Revert to selected version' : 'Install selected version';
  }
  function confirmText(view, opt, w) {
    w = words(w);
    var what = opt.builtin ? 'the built-in version ' + opt.version : 'version ' + opt.version;
    return (opt.direction === 'older' ? 'Go back to ' : 'Switch to ') + what + ' (now: ' + view.version + ')?\n\n' +
      (opt.download ? 'It is downloaded from the update server and checked first. ' : '') +
      'The ' + w.noun + ' then restarts on it: this takes a few seconds, ' + w.interrupts + '. ' +
      'If the new version does not start, the ' + w.noun + ' goes back to ' + view.version + ' by itself.';
  }
  function failureText(view) {
    var f = view && view.last_failure;
    if (!f) return '';
    var back = f.rolled_back_to === 'builtin' ? 'the built-in version' : f.rolled_back_to ? 'version ' + f.rolled_back_to : 'the previous version';
    return 'Version ' + f.version + ' could not start and was rolled back to ' + back + ' (' + (f.reason || 'unknown reason') + ')' + (f.time ? ' · ' + fmtDate(f.time) : '') + '.';
  }
  // switching: done once the launcher has finished (no request / pending left) and the module answers health again
  function switchState(target, sys, healthy, w) {
    w = words(w);
    if (!sys || !healthy) return { done: false, text: 'The ' + w.noun + ' is restarting…' };
    if (sys.switching) return { done: false, text: sys.switching.phase === 'starting' ? 'Starting version ' + sys.switching.target + ' and checking that it works…' : 'Stopping the ' + w.noun + '…' };
    var ok = target === 'builtin' ? sys.running === 'builtin' : sys.running === target;
    return { done: true, ok: ok, text: ok ? 'Now running version ' + sys.version + '.' : failureText(sys) || 'The switch did not complete; still running ' + sys.version + '.' };
  }
  function applyError(status, body, w) {
    var e = body && body.error;
    if (status === 0) return 'Cannot reach the ' + words(w).noun + '.';
    return e ? String(e) : 'Switching failed (HTTP ' + status + ').';
  }
  return { parse: parse, cmp: cmp, options: options, defaultChoice: defaultChoice, find: find, runningText: runningText, banner: banner, actionLabel: actionLabel,
    confirmText: confirmText, failureText: failureText, switchState: switchState, applyError: applyError, fmtDate: fmtDate, words: words };
});
