/* Train tab shell: stepper, state restore, global job poller + header badge, Objects step. Other steps live in train-*.js */
(function () {
  'use strict';
  var TU = TrainUI, L = TU.L, api = TU.api, h = TU.h, S = TU.S;
  var root = document.getElementById('viewTrain'), badge = document.getElementById('jobBadge');
  var STEPS = [['objects', 'Objects'], ['record', 'Record'], ['select', 'Select'], ['outline', 'Outline'], ['review', 'Review'], ['train', 'Train'], ['results', 'Results']];
  var cleanup = null, visible = true, bannerEl = null, renderTok = 0, hadStored = false, firstPoll = true, pollT = 0;

  try { var st = JSON.parse(localStorage.getItem('yc_train') || 'null'); if (st) { hadStored = true; ['step', 'oid', 'role', 'sel', 'extra', 'jobId', 'pending'].forEach(function (k) { if (st[k] !== undefined) S[k] = st[k]; }); } } catch (e) { /* ignore */ }
  if (!STEPS.some(function (s) { return s[0] === S.step; })) S.step = 'objects';
  TU.persist = function () { try { localStorage.setItem('yc_train', JSON.stringify({ step: S.step, oid: S.oid, role: S.role, sel: S.sel, extra: S.extra, jobId: S.jobId, pending: S.pending })); } catch (e) { /* ignore */ } };
  TU.obj = function (id) { id = id || S.oid; return S.objects.filter(function (o) { return o.id === id; })[0] || null; };
  TU.refreshObjects = async function () { S.objects = await api.objects(); S.sel = (S.sel || []).filter(function (id) { return TU.obj(id); }); return S.objects; };
  TU.go = function (step, patch) { Object.assign(S, patch || {}, { step: step }); TU.persist(); render(); };
  var toastEl = document.getElementById('toast'), toastT = 0;
  TU.toast = function (t, ms) { toastEl.textContent = t; toastEl.hidden = false; clearTimeout(toastT); toastT = setTimeout(function () { toastEl.hidden = true; }, ms || 4500); };
  TU.errBox = function () { var el = h('div', { class: 'err', role: 'alert', hidden: true }); el.show = function (e) { el.textContent = typeof e === 'string' ? e : (e && e.message) || 'Something went wrong.'; el.hidden = false; }; el.clear = function () { el.hidden = true; }; return el; };
  TU.visible = function () { return visible; };

  function stepDone(step) {
    var o = TU.obj(), t = o && L.trainSession(o);
    if (step === 'objects') return false;
    if (!t) return false;
    if (step === 'record') return t.state === 'finished';
    if (step === 'select') return t.selected > 0;
    if (step === 'outline') return t.labelled > 0;
    if (step === 'review') return L.isReady(o);
    return false;
  }
  function stepper() {
    return h('ol', { class: 'steps', 'aria-label': 'Steps' }, STEPS.map(function (s, i) {
      var need = ['record', 'select', 'outline', 'review'].indexOf(s[0]) >= 0 && !S.oid;
      var li = h('li', { class: (S.step === s[0] ? 'on ' : '') + (stepDone(s[0]) && S.step !== s[0] ? 'done' : '') },
        h('button', { disabled: need, 'aria-current': S.step === s[0] ? 'step' : null, title: need ? 'Pick or create an object first' : '', onclick: function () { TU.go(s[0]); } }, h('b', { text: stepDone(s[0]) && S.step !== s[0] ? '✓' : String(i + 1) }), s[1]));
      return li;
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
    if (['record', 'select', 'outline', 'review'].indexOf(S.step) >= 0 && !TU.obj()) { S.step = 'objects'; TU.persist(); return render(); }
    var mod = TU.steps[S.step];
    try { cleanup = mod.render(body) || null; } catch (e) { console.error('step render', e); TU.put(body, h('div', { class: 'err', text: 'Could not draw this step: ' + e.message })); }
  }
  TU.render = render;

  // ---- global job poll (header badge, restore after reload) ----
  function restore(active) {
    if (hadStored && S.step !== 'objects') return;
    if (!active) return;
    var p = active.params || {};
    if (active.type === 'train' || active.type === 'dataset' || active.type === 'benchmark') { S.step = 'train'; if (active.type === 'train') S.jobId = active.id; }
    else if (p.object_id && (active.type === 'select' || active.type === 'propagate')) { S.oid = p.object_id; S.role = String(p.session_id || '').indexOf('val') === 0 ? 'val' : 'train'; S.step = active.type === 'select' ? 'select' : 'outline'; }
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
  badge.onclick = function () { if (S.active && (S.active.type === 'train' || S.active.type === 'dataset' || S.active.type === 'benchmark')) TU.go('train'); };

  // ---- Objects step ----
  TU.steps.objects = { render: function (root) {
    var err = TU.errBox(), list = h('div', { class: 'objs' }), stor = h('p', { class: 'muted small', text: '' });
    var formBox = h('div'), objs = S.objects, ready = objs.filter(L.isReady);
    S.sel = (S.sel || []).filter(function (id) { return ready.some(function (o) { return o.id === id; }); });
    var trainBtn = h('button', { class: 'btn pri', onclick: function () { TU.go('train'); } }, '');
    var newBtn = h('button', { class: 'btn pri big', onclick: function () { showForm(); } }, '+ Teach a new object');
    function upd() { trainBtn.textContent = 'Train a model with the selected (' + S.sel.length + ')'; trainBtn.disabled = !S.sel.length; TU.persist(); }
    function showForm() {
      if (objs.length >= 5) { err.show('You can teach at most 5 objects at a time. Delete one first.'); return; }
      var inp = h('input', { type: 'text', maxlength: '40', placeholder: 'e.g. bottle', id: 'objName', 'aria-label': 'Object name', autocomplete: 'off' });
      var go = async function () {
        var name = inp.value.trim();
        if (!/^[A-Za-z0-9 _.\-]{1,40}$/.test(name)) { err.show('Use 1-40 letters, digits, spaces, "-", "_" or ".".'); return; }
        err.clear(); okb.disabled = true;
        try { var o = await api.createObject(name); TU.go('record', { oid: o.id, role: 'train' }); } catch (e) { err.show(e); okb.disabled = false; }
      };
      var okb = h('button', { class: 'btn pri', id: 'objCreate', onclick: go }, 'Create & record');
      inp.addEventListener('keydown', function (e) { if (e.key === 'Enter') go(); });
      formBox.textContent = ''; TU.put(formBox, h('div', { class: 'card' }, h('h3', { text: 'What object do you want to teach?' }), h('p', { class: 'muted small', text: 'One clear, everyday object that fits in your hand. You will show it to the camera for about 30 seconds.' }),
        h('div', { class: 'row' }, inp, okb, h('button', { class: 'btn', onclick: function () { formBox.textContent = ''; } }, 'Cancel'))));
      inp.focus();
    }
    function row(o) {
      var s = L.objectStatus(o), isReady = s.key === 'ready', nx = L.nextStepFor(o);
      var cb = h('input', { type: 'checkbox', disabled: !isReady, checked: S.sel.indexOf(o.id) >= 0, 'aria-label': 'Include ' + o.name + ' in training', onchange: function () { S.sel = S.sel.filter(function (x) { return x !== o.id; }); if (cb.checked) S.sel.push(o.id); upd(); } });
      return h('div', { class: 'card row sp', 'data-oid': o.id },
        h('div', { class: 'row' }, cb, h('div', null, h('div', { class: 'oname', text: o.name }), h('div', { class: 'small muted', text: (o.sessions || []).length + ' session' + ((o.sessions || []).length === 1 ? '' : 's') + ' · ' + L.labelledFrames(o) + ' labelled frames' }))),
        h('span', { class: 'pill ' + (isReady ? 'ok' : 'warn'), text: s.text }),
        h('div', { class: 'row' },
          h('button', { class: 'btn', onclick: function () { TU.go(nx.step, { oid: o.id, role: nx.role || 'train' }); } }, isReady ? 'Review / add' : 'Continue'),
          h('button', { class: 'btn danger', onclick: async function () { if (await TU.confirm('Delete "' + o.name + '" and all of its recordings and labels?', 'Delete', true)) { try { await api.deleteObject(o.id); await TU.refreshObjects(); TU.go('objects'); } catch (e) { err.show(e); } } } }, 'Delete')));
    }
    TU.put(root, h('div', { class: 'row sp' }, h('div', null, h('h2', { text: 'Teach the app new objects' }), h('p', { class: 'muted', text: 'Record an object, click it once to outline it, and the app learns to detect it live.' })), newBtn), err,
      h('div', { class: 'card warn small' }, h('b', { text: 'Heads-up: shared CPU. ' }), 'Labelling and training use most of the CPU, so a detector on the same machine runs about 50% slower while they run (measured). Only one labelling/training job runs at a time; you can keep using the page meanwhile.'),
      formBox, objs.length ? list : h('div', { class: 'card muted', text: 'No objects yet. Press "Teach a new object" to start.' }),
      h('div', { class: 'row' }, trainBtn, h('button', { class: 'btn', onclick: function () { TU.go('results'); } }, 'My trained models')), stor);
    objs.forEach(function (o) { TU.put(list, row(o)); });
    upd();
    if (!objs.length) showForm();
    var dead = false;
    api.storage().then(function (s) {
      if (dead) return; var used = (s.objects || []).reduce(function (n, o) { return n + (o.bytes || 0); }, 0);
      stor.textContent = 'Storage: objects ' + L.fmtBytes(used) + ' · models ' + L.fmtBytes(s.models_bytes) + ' · free disk ' + L.fmtBytes((s.free_disk_mb || 0) * 1048576);
    }).catch(function () {});
    return function () { dead = true; };
  } };

  render();
  poll();
})();
