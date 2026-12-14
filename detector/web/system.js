/* "System updates" tab: the detector's own software version (not models). Shows the running version, an update banner,
   a list of ALL versions (newer and older, built-in included) and switches through POST /api/detect/system/apply. The
   launcher then restarts the detector on the chosen version (or rolls back by itself); this page polls until the
   detector is back and reloads (the UI files may have changed). app.js dispatches 'yc:system' {open} on tab changes. */
(function () {
  'use strict';
  var L = window.SystemLib;
  var root = document.getElementById('viewSystem'), tab = document.getElementById('tabSystem');
  var view = null, visible = false, pollT = 0, busy = null, msg = '', msgBad = false, choice = null, checking = false;

  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  function toast(t, bad) {
    var e = document.getElementById('toast'); if (!e) return;
    e.textContent = t; e.className = 'toast' + (bad ? ' err' : ''); e.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(function () { e.hidden = true; }, 7000);
  }
  async function getJSON(url, opt) {
    var r, j = null;
    try { r = await fetch(url, Object.assign({ cache: 'no-store' }, opt || {})); } catch (x) { return { status: 0, body: null }; }
    try { j = await r.json(); } catch (x) { j = null; }
    return { status: r.status, ok: r.ok, body: j };
  }
  function markTab() { tab.classList.toggle('dot', !!(view && (view.update_available || view.last_failure))); }

  async function refresh() {
    var r = await getJSON('/api/detect/system');
    if (r.ok && r.body) { view = r.body; markTab(); if (visible && !busy) render(); }
  }
  function loop() { clearTimeout(pollT); if (!document.hidden) refresh(); pollT = setTimeout(loop, visible ? 30000 : 300000); }

  function render() {
    root.textContent = '';
    var box = el('div', 'sys');
    root.append(box);
    box.append(el('h2', null, 'System updates'));
    if (!view) { box.append(el('p', 'muted', 'Loading…')); return; }
    var head = el('div', 'sysver');
    head.append(el('span', 'big', view.version), el('span', 'muted', L.runningText(view) + (view.running !== 'builtin' && view.builtin_version ? ' · built-in version: ' + view.builtin_version : '')));
    box.append(head);
    var fail = L.failureText(view);
    if (fail) box.append(el('div', 'sysfail', fail));
    if (busy) {
      var p = el('div', 'sysprog'); p.append(el('span', 'spin'), busy.text);
      box.append(p, el('p', 'small muted', 'Live detection and teaching are interrupted for a few seconds. This page reloads by itself when the detector is back.'));
      return;
    }
    if (!view.enabled) box.append(el('div', 'sysinfo', view.reason || 'Software updates are switched off on this detector.'));
    if (view.switching) box.append(el('div', 'sysprog', 'A switch to version ' + view.switching.target + ' is in progress - the detector restarts in a moment.'));
    var b = view.enabled && L.banner(view);
    if (b) {
      var ban = el('div', 'sysbanner'), up = el('button', 'pri', 'Update now');
      ban.append(el('b', null, b.text), up);
      if (b.notes) ban.append(el('span', 'notes', b.notes));
      up.onclick = function () { start(b.version); };
      box.append(ban);
    }
    var opts = L.options(view);
    if (!choice || !L.find(opts, choice)) choice = L.defaultChoice(view, opts);
    var row = el('div', 'sysrow'), lab = el('label', null, 'All versions '), sel = el('select');
    sel.id = 'sysVersion';
    opts.forEach(function (o) { var e = el('option', null, o.label); e.value = o.value; e.disabled = o.disabled; if (o.reason) e.title = o.reason; sel.append(e); });
    sel.value = choice || '';
    lab.append(sel);
    var cur = L.find(opts, choice), go = el('button', 'pri', L.actionLabel(cur));
    go.disabled = !cur || cur.disabled || !!view.switching;
    sel.onchange = function () { choice = sel.value; render(); };
    go.onclick = function () { start(choice); };
    row.append(lab, go);
    box.append(row);
    if (cur) {
      var info = [cur.published ? 'published ' + cur.published : '', cur.builtin ? 'came with this installation' : cur.download ? 'will be downloaded from the update server' : cur.running ? '' : 'already on this detector']
        .filter(Boolean).join(' · ');
      if (info) box.append(el('p', 'small muted', info));
      if (cur.notes) box.append(el('p', 'notes', cur.notes));
      if (cur.disabled && !cur.running && cur.reason) box.append(el('p', 'small muted', 'Not selectable: ' + cur.reason));
    }
    if (msg) box.append(el('div', msgBad ? 'uerr' : 'sysok', msg));
    var srv = el('div', 'syssrv');
    if (view.server) {
      var chk = el('button', null, checking ? 'Checking…' : 'Check for updates');
      chk.disabled = checking;
      chk.onclick = checkNow;
      srv.append(chk, el('span', 'small muted', view.last_check ? 'Last check: ' + L.fmtDate(view.last_check) : 'Not checked yet'));
      if (view.check_error) srv.append(el('span', 'uerr', 'Update server: ' + view.check_error));
    } else {
      srv.append(el('span', 'small muted', 'No update server is configured: only the built-in version and versions already on this detector can be chosen.'));
    }
    box.append(srv);
    box.append(el('p', 'small muted', 'Model updates are on the Detect page. Detector base: ' + (view.base || '-') +
      ' (a version made for another base needs a new detector installation).'));
  }

  async function checkNow() {
    checking = true; msg = ''; render();
    var r = await getJSON('/api/detect/system/check', { method: 'POST' });
    checking = false;
    if (r.ok) { view = r.body; markTab(); } else { msg = L.applyError(r.status, r.body); msgBad = true; }
    render();
  }

  async function start(value) {
    var opts = L.options(view), opt = L.find(opts, value);
    if (!opt || opt.disabled || busy) return;
    if (!confirm(L.confirmText(view, opt))) return;
    msg = '';
    busy = { text: opt.download ? 'Downloading and checking version ' + opt.version + '…' : 'Preparing version ' + opt.version + '…' };
    render();
    var r = await getJSON('/api/detect/system/apply', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ version: value }) });
    if (r.status !== 202) {
      busy = null; msg = L.applyError(r.status, r.body); msgBad = true; render(); toast('Switching failed: ' + msg, true);
      return;
    }
    try { sessionStorage.setItem('yc_switch', JSON.stringify({ target: value, version: opt.version, from: view.version })); } catch (x) { /* private mode */ }
    busy = { text: 'Restarting the detector on version ' + opt.version + '…' };
    render();
    var t0 = Date.now(), limit = ((view.switch_timeout_s || 60) + 90) * 1000;
    (async function wait() {
      var h = await getJSON('/api/detect/health'), s = h.ok ? await getJSON('/api/detect/system') : { ok: false };
      var st = L.switchState(value, s.ok ? s.body : null, !!h.ok);
      if (st.done) { location.reload(); return; }
      busy.text = st.text + (Date.now() - t0 > limit ? ' This is taking longer than expected - the detector keeps trying.' : '');
      render();
      setTimeout(wait, 1500);
    })();
  }

  // after the reload that ends a switch: say how it went
  async function afterSwitch() {
    var raw = null;
    try { raw = sessionStorage.getItem('yc_switch'); sessionStorage.removeItem('yc_switch'); } catch (x) { return; }
    if (!raw) return;
    var sw; try { sw = JSON.parse(raw); } catch (x) { return; }
    await refresh();
    if (!view) return;
    var st = L.switchState(sw.target, view, true);
    msg = st.text; msgBad = !st.ok;
    toast(st.text, !st.ok);
    if (visible) render();
  }

  window.addEventListener('yc:system', function (ev) {
    var open = !!(ev.detail && ev.detail.open);
    if (open === visible) return;
    visible = open;
    if (open) { render(); loop(); } else { loop(); }
  });
  document.addEventListener('visibilitychange', function () { if (!document.hidden && visible) refresh(); });
  loop();
  afterSwitch();
})();
