/* Trainer UI shell: section tabs "Train" / "Backgrounds" (hash #backgrounds) / "System updates" (hash #updates, like the
   detector's tabs), the Train section's
   three pages (Objects, Train, Results), state restore, global job poller + tab-bar badge, Objects page.
   Train and Results live in train-train.js; Backgrounds in train-library.js ('yc:library' event); System updates in
   system.js (opened / closed through the 'yc:system' event).
   Objects are taught by customers in their detector and arrive through the update server; the trainer has no camera and
   no labelling. */
(function () {
  'use strict';
  var TU = TrainUI, L = TU.L, api = TU.api, h = TU.h, S = TU.S;
  var root = document.getElementById('viewTrain'), badge = document.getElementById('jobBadge');
  var STEPS = [['objects', 'Objects'], ['train', 'Train'], ['results', 'Results']];
  var cleanup = null, visible = true, bannerEl = null, renderTok = 0, hadStored = false, firstPoll = true, pollT = 0;

  try { var st = JSON.parse(localStorage.getItem('yc_train') || 'null'); if (st) { hadStored = true; ['step', 'sel', 'jobId', 'pending'].forEach(function (k) { if (st[k] !== undefined) S[k] = st[k]; }); } } catch (e) { /* ignore */ }
  if (!STEPS.some(function (s) { return s[0] === S.step; })) S.step = 'objects';
  TU.persist = function () { try { localStorage.setItem('yc_train', JSON.stringify({ step: S.step, sel: S.sel, jobId: S.jobId, pending: S.pending })); } catch (e) { /* ignore */ } };
  TU.obj = function (id) { return S.objects.filter(function (o) { return o.id === id; })[0] || null; };
  TU.refreshObjects = async function () { S.objects = await api.objects(); S.sel = (S.sel || []).filter(function (id) { return TU.obj(id); }); return S.objects; };
  TU.go = function (step, patch) { Object.assign(S, patch || {}, { step: step }); TU.persist(); render(); };
  var toastEl = document.getElementById('toast'), toastT = 0;
  TU.toast = function (t, ms) { toastEl.textContent = t; toastEl.hidden = false; clearTimeout(toastT); toastT = setTimeout(function () { toastEl.hidden = true; }, ms || 4500); };
  TU.errBox = function () { var el = h('div', { class: 'err', role: 'alert', hidden: true }); el.show = function (e) { el.textContent = typeof e === 'string' ? e : (e && e.message) || 'Something went wrong.'; el.hidden = false; }; el.clear = function () { el.hidden = true; }; return el; };
  TU.visible = function () { return visible; };

  function stepper() {
    return h('ol', { class: 'steps', 'aria-label': 'Pages' }, STEPS.map(function (s, i) {
      return h('li', { class: S.step === s[0] ? 'on' : '' },
        h('button', { 'aria-current': S.step === s[0] ? 'page' : null, onclick: function () { TU.go(s[0]); } }, h('b', { text: String(i + 1) }), s[1]));
    }));
  }
  function updateBanner() {
    if (!bannerEl) return;
    bannerEl.hidden = !S.down;
    if (S.down) { bannerEl.textContent = 'Cannot reach the trainer service. Retrying… (is the yolo-cam-trainer container running?)'; }
  }
  async function render() {
    var tok = ++renderTok;
    if (cleanup) { try { cleanup(); } catch (e) { /* ignore */ } cleanup = null; }
    root.textContent = '';
    var wrap = h('div', { class: 'tw' }), body = h('div');
    bannerEl = h('div', { class: 'err', role: 'alert', hidden: true });
    TU.put(wrap, stepper(), bannerEl, body); TU.put(root, wrap); updateBanner();
    try { await TU.refreshObjects(); S.down = false; updateBanner(); }
    catch (e) { if (tok !== renderTok) return; if (e.status === 0 || e.status >= 500) { S.down = true; updateBanner(); TU.put(body, h('div', { class: 'card' }, h('p', { text: 'The trainer is not reachable yet - this page retries automatically.' }), h('button', { class: 'btn', onclick: render }, 'Retry now'))); return; } }
    if (tok !== renderTok) return;
    var mod = TU.steps[S.step];
    try { cleanup = mod.render(body) || null; } catch (e) { console.error('page render', e); TU.put(body, h('div', { class: 'err', text: 'Could not draw this page: ' + e.message })); }
  }
  TU.render = render;

  // ---- sections: Train / Backgrounds / System updates (System updates stops nothing; switching the trainer version there restarts it) ----
  var tabTrain = document.getElementById('tabTrain'), tabSystem = document.getElementById('tabSystem'), viewSystem = document.getElementById('viewSystem');
  var tabLib = document.getElementById('tabLibrary'), viewLib = document.getElementById('viewLibrary');
  var SECTIONS = { train: [tabTrain, root, ''], backgrounds: [tabLib, viewLib, '#backgrounds'], updates: [tabSystem, viewSystem, '#updates'] };
  function sectionOf(hash) { return hash === '#updates' ? 'updates' : hash === '#backgrounds' ? 'backgrounds' : 'train'; }
  function showSection(name) {
    if (!SECTIONS[name]) name = 'train';
    var train = name === 'train', was = visible;
    Object.keys(SECTIONS).forEach(function (k) { SECTIONS[k][0].setAttribute('aria-selected', String(k === name)); SECTIONS[k][1].hidden = k !== name; });
    var hash = SECTIONS[name][2];
    if (location.hash !== hash) history.replaceState(null, '', hash || location.pathname + location.search);
    visible = train;
    if (!train && was && cleanup) { try { cleanup(); } catch (e) { /* ignore */ } cleanup = null; }   // stop the page's timers / streams
    if (train && !was) render();
    window.dispatchEvent(new CustomEvent('yc:system', { detail: { open: name === 'updates' } }));
    window.dispatchEvent(new CustomEvent('yc:library', { detail: { open: name === 'backgrounds' } }));
  }
  TU.showSection = showSection;
  tabTrain.onclick = function () { showSection('train'); };
  tabLib.onclick = function () { showSection('backgrounds'); };
  tabSystem.onclick = function () { showSection('updates'); };
  window.addEventListener('hashchange', function () { showSection(sectionOf(location.hash)); });

  // ---- global job poll (header badge, restore after reload) ----
  function restore(active) {
    if (hadStored && S.step !== 'objects') return;
    if (!active) return;
    if (active.type === 'train' || active.type === 'dataset' || active.type === 'benchmark') { S.step = 'train'; if (active.type === 'train') S.jobId = active.id; }
    TU.persist(); if (visible) render();
  }
  async function poll() {
    clearTimeout(pollT);
    var wasDown = S.down;
    if (!document.hidden) {
      try {
        var r = await api.jobs(null, 20); S.jobs = r.jobs || [];
        var a = L.pickActiveJob(S.jobs); S.active = a ? await api.job(a.id) : null;
        S.down = false;
        if (firstPoll) { firstPoll = false; restore(S.active); }
        if (wasDown && visible) render();
      } catch (e) { S.down = true; S.active = null; }
      var t = L.jobBadgeText(S.active); badge.hidden = !t || !S.active; badge.textContent = t;
      if (visible) updateBanner();
    }
    pollT = setTimeout(poll, visible ? 3000 : 5000);
  }
  badge.onclick = function () {
    if (!S.active) return;
    if (S.active.type === 'library') { showSection('backgrounds'); return; }
    if (!visible) showSection('train'); TU.go('train');
  };

  // ---- Objects page: objects received from customers ----
  // one compact row per object (first sample as a small picture); "Show frames" opens the full strip, loaded only then
  var openStrips = {};   // object id -> strip open (kept across redraws of this page)
  TU.steps.objects = { render: function (root) {
    var err = TU.errBox(), list = h('div', { class: 'objs' }), dead = false;
    var objs = S.objects, ready = objs.filter(L.isReady), statusLine = h('span', { class: 'small muted', id: 'subStatus', text: '' });
    S.sel = (S.sel || []).filter(function (id) { return ready.some(function (o) { return o.id === id; }); });
    var trainBtn = h('button', { class: 'btn pri', id: 'toTrain', onclick: function () { TU.go('train'); } }, '');
    var checkBtn = h('button', { class: 'btn pri', id: 'checkSubs', onclick: checkNow }, 'Check for new objects');
    function upd() { trainBtn.textContent = 'Train a model with the selected (' + S.sel.length + ')'; trainBtn.disabled = !S.sel.length; TU.persist(); }
    function showStatus(st) {
      if (!st) return;
      if (!st.enabled) { statusLine.textContent = st.hint || 'Fetching customer objects is off.'; checkBtn.disabled = true; return; }
      checkBtn.disabled = !!st.checking;
      statusLine.textContent = 'Last check ' + L.fmtCheckTime(st.last_check, new Date().toISOString()) + (st.last_error ? ' · last problem: ' + st.last_error : '');
    }
    async function checkNow() {
      err.clear(); checkBtn.disabled = true; var old = checkBtn.textContent; checkBtn.textContent = ''; TU.put(checkBtn, TU.spinner(), 'Checking…');
      try {
        var r = await api.checkSubmissions();
        TU.toast(r.imported.length ? 'Received ' + r.imported.length + ' new object' + (r.imported.length > 1 ? 's' : '') + ': ' + r.imported.map(function (x) { return x.name + ' (' + x.customer + ')'; }).join(', ') : 'No new objects.', 6000);
        if (r.errors && r.errors.length) err.show(r.errors.length + ' submission(s) could not be imported: ' + r.errors.join(' | '));
        if (r.imported.length) { await TU.refreshObjects(); TU.go('objects'); return; }
        showStatus(r.status);
      } catch (e) { err.show(e); }
      checkBtn.textContent = old; checkBtn.disabled = false;
    }
    function strip(o) {
      return h('div', { class: 'film', 'aria-label': 'Labelled frames of ' + o.name }, (o.samples || []).map(function (x) {
        return h('img', { src: api.previewUrl(o.id, x.sid, x.fid, 160), loading: 'lazy', alt: 'labelled frame ' + x.fid, title: 'frame ' + x.fid + ' (outline as labelled by the customer)' });
      }));
    }
    function row(o) {
      var s = L.objectStatus(o), isReady = s.key === 'ready', ss = o.samples || [], film = null;
      var cb = h('input', { type: 'checkbox', disabled: !isReady, checked: S.sel.indexOf(o.id) >= 0, 'aria-label': 'Include ' + o.name + ' in training', onchange: function () { S.sel = S.sel.filter(function (x) { return x !== o.id; }); if (cb.checked) S.sel.push(o.id); upd(); } });
      var thumb = ss.length ? h('img', { class: 'othumb', src: api.previewUrl(o.id, ss[0].sid, ss[0].fid, 160), loading: 'lazy', alt: 'labelled frame of ' + o.name, title: 'frame ' + ss[0].fid + ' (outline as labelled by the customer)' }) : h('span', { class: 'othumb', 'aria-hidden': 'true' });
      var card = h('div', { class: 'card orow', 'data-oid': o.id });
      var toggle = ss.length ? h('button', { class: 'btn sm', 'aria-expanded': 'false', onclick: function () { setOpen(!openStrips[o.id]); } }, 'Show frames') : null;
      function setOpen(open) {
        openStrips[o.id] = open;
        if (open && !film) { film = strip(o); TU.put(card, film); }   // lazy: the strip's images load on first open only
        if (film) film.hidden = !open;
        toggle.textContent = open ? 'Hide frames' : 'Show frames'; toggle.setAttribute('aria-expanded', String(open));
      }
      TU.put(card,
        h('div', { class: 'row sp' },
          h('div', { class: 'row grow' }, cb, thumb, h('div', null,
            h('div', { class: 'row' }, h('span', { class: 'oname', text: o.name }), o.class_name && o.class_name !== o.name ? h('span', { class: 'small muted', text: 'class "' + o.class_name + '"' }) : null,
              h('span', { class: 'pill info', title: 'Customer who taught this object', text: o.customer || 'unknown customer' })),
            h('div', { class: 'small muted', text: 'received ' + L.fmtDate(o.received || o.created) }))),
          h('span', { class: 'pill ' + (isReady ? 'ok' : 'warn'), text: s.text }),
          h('div', { class: 'row' }, toggle,
            h('button', { class: 'btn danger', onclick: async function () { if (await TU.confirm('Delete "' + o.name + '" from ' + (o.customer || 'this customer') + ' and all of its frames and labels?', 'Delete', true)) { try { await api.deleteObject(o.id); await TU.refreshObjects(); TU.go('objects'); } catch (e) { err.show(e); } } } }, 'Delete'))));
      if (toggle && openStrips[o.id]) setOpen(true);
      return card;
    }
    TU.put(root, h('div', { class: 'row sp' }, h('div', null, h('h2', { text: 'Objects from customers' }), h('p', { class: 'muted', text: 'Customers teach objects in their detector (record, outline, review) and send them to us. Pick objects and train a model with them.' })), checkBtn), err,
      h('p', null, statusLine),
      objs.length ? list : h('div', { class: 'card muted', text: 'No objects yet. Customers teach objects in their detector (Teach a new object -> Send); they appear here after the next check.' }),
      h('div', { class: 'stickybar' }, trainBtn));
    objs.forEach(function (o) { TU.put(list, row(o)); });
    upd();
    // the trainer also imports in the background (every interval_s): watch its counter and redraw when objects arrive
    var seenTotal = null, watchT = null;
    function watch() {
      api.submissionsStatus().then(function (st) {
        if (dead || !st) return;
        if (seenTotal !== null && st.imported_total > seenTotal) {
          var n = st.imported_total - seenTotal, names = (st.recent || []).slice(0, n).map(function (x) { return x.name + ' (' + x.customer + ')'; });
          TU.toast('Received ' + n + ' new object' + (n > 1 ? 's' : '') + (names.length ? ': ' + names.join(', ') : ''), 6000);
          TU.refreshObjects().then(function () { if (!dead) TU.go('objects'); }).catch(function () {});
          return;
        }
        seenTotal = st.imported_total; showStatus(st);
      }).catch(function () {}).then(function () { if (!dead) watchT = setTimeout(watch, document.hidden ? 30000 : 10000); });
    }
    watch();
    return function () { dead = true; clearTimeout(watchT); };
  } };

  var first = sectionOf(location.hash);
  if (first !== 'train') { visible = false; Object.keys(SECTIONS).forEach(function (k) { SECTIONS[k][0].setAttribute('aria-selected', String(k === first)); SECTIONS[k][1].hidden = k !== first; }); }
  else render();
  poll();
  // train-library.js and system.js are loaded after this file: tell them whether their section is open
  document.addEventListener('DOMContentLoaded', function () {
    if (first === 'updates') window.dispatchEvent(new CustomEvent('yc:system', { detail: { open: true } }));
    if (first === 'backgrounds') window.dispatchEvent(new CustomEvent('yc:library', { detail: { open: true } }));
  });
})();
