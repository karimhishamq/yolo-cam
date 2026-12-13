/* "Teach a new object" shell: stepper, state restore, job poll, Objects step and Send step.
   Record/Select live in teach-record.js, Outline/Review in teach-label.js. Ported from the trainer's train.js.
   The section is drawn only while visible (app.js dispatches 'yc:teach' with {open: bool}). */
(function () {
  'use strict';
  var TU = TeachUI, L = TU.L, api = TU.api, h = TU.h, S = TU.S;
  var root = document.getElementById('viewTeach'), badge = document.getElementById('teachBadge');
  var STEPS = [['objects', 'Objects'], ['record', 'Record'], ['select', 'Select'], ['outline', 'Outline'], ['review', 'Review'], ['send', 'Send']];
  var NEED_OBJ = ['record', 'select', 'outline', 'review', 'send'];
  var cleanup = null, visible = false, bannerEl = null, renderTok = 0, hadStored = false, firstPoll = true, pollT = 0;

  try { var st = JSON.parse(localStorage.getItem('yc_teach') || 'null'); if (st) { hadStored = true; ['step', 'oid', 'role', 'extra'].forEach(function (k) { if (st[k] !== undefined) S[k] = st[k]; }); } } catch (e) { /* ignore */ }
  if (!STEPS.some(function (s) { return s[0] === S.step; })) S.step = 'objects';
  TU.persist = function () { try { localStorage.setItem('yc_teach', JSON.stringify({ step: S.step, oid: S.oid, role: S.role, extra: S.extra })); } catch (e) { /* ignore */ } };
  TU.obj = function (id) { id = id || S.oid; return S.objects.filter(function (o) { return o.id === id; })[0] || null; };
  TU.refreshObjects = async function () { S.objects = await api.objects(); return S.objects; };
  TU.go = function (step, patch) { Object.assign(S, patch || {}, { step: step }); TU.persist(); render(); };
  var toastEl = document.getElementById('toast'), toastT = 0;
  TU.toast = function (t, ms) { toastEl.textContent = t; toastEl.classList.remove('err'); toastEl.hidden = false; clearTimeout(toastT); toastT = setTimeout(function () { toastEl.hidden = true; }, ms || 4500); };
  TU.errBox = function () { var el = h('div', { class: 'err', role: 'alert', hidden: true }); el.show = function (e) { el.textContent = typeof e === 'string' ? e : (e && e.message) || 'Something went wrong.'; el.hidden = false; }; el.clear = function () { el.hidden = true; }; return el; };
  TU.visible = function () { return visible; };

  function stepDone(step) {
    var o = TU.obj(), t = o && L.trainSession(o);
    if (step === 'objects' || step === 'send' || !t) return false;
    if (step === 'record') return t.state === 'finished';
    if (step === 'select') return t.selected > 0;
    if (step === 'outline') return t.labelled > 0;
    if (step === 'review') return L.isReady(o);
    return false;
  }
  function stepper() {
    return h('ol', { class: 'steps', 'aria-label': 'Steps' }, STEPS.map(function (s, i) {
      var need = NEED_OBJ.indexOf(s[0]) >= 0 && !S.oid, done = stepDone(s[0]) && S.step !== s[0];
      return h('li', { class: (S.step === s[0] ? 'on ' : '') + (done ? 'done' : '') },
        h('button', { disabled: need, 'aria-current': S.step === s[0] ? 'step' : null, title: need ? 'Pick or create an object first' : '', onclick: function () { TU.go(s[0]); } }, h('b', { text: done ? '✓' : String(i + 1) }), s[1]));
    }));
  }
  function updateBanner() {
    if (!bannerEl) return;
    bannerEl.hidden = !S.down;
    if (S.down) bannerEl.textContent = 'Cannot reach the detector service. Retrying… (is the yolo-cam-detector container running?)';
  }
  function disabledView(st) {
    return h('div', { class: 'tw' }, h('h2', { text: 'Teach a new object' }),
      h('div', { class: 'card warn disabled-note' },
        h('p', null, h('b', { text: 'Teaching is not available on this detector. ' }), (st && st.reason) || 'This detector cannot send taught objects to the company.'),
        h('p', { class: 'small muted', text: 'Taught objects are sent to the company, which trains the new model and publishes it back to this detector as an update. That needs the update server address (UPDATE_SERVER_URL) and this detector\'s key (UPDATE_CLIENT_KEY) in the detector\'s settings. Ask your administrator to set them up.' })));
  }
  async function render() {
    var tok = ++renderTok;
    if (cleanup) { try { cleanup(); } catch (e) { /* ignore */ } cleanup = null; }
    root.textContent = '';
    if (!visible) return;
    try { S.status = await api.status(); } catch (e) { S.status = null; }
    if (tok !== renderTok) return;
    if (S.status && !S.status.enabled) { TU.put(root, disabledView(S.status)); return; }
    var wrap = h('div', { class: 'tw' }), body = h('div');
    bannerEl = h('div', { class: 'err', role: 'alert', hidden: true });
    TU.put(wrap, stepper(), bannerEl, body); TU.put(root, wrap); updateBanner();
    try { await TU.refreshObjects(); S.down = false; updateBanner(); }
    catch (e) { if (tok !== renderTok) return; if (e.status === 0 || e.status >= 500) { S.down = true; updateBanner(); TU.put(body, h('div', { class: 'card' }, h('p', { text: 'The detector is not reachable yet - this page retries automatically.' }), h('button', { class: 'btn', onclick: render }, 'Retry now'))); return; } }
    if (tok !== renderTok) return;
    if (NEED_OBJ.indexOf(S.step) >= 0 && !TU.obj()) { S.step = 'objects'; TU.persist(); return render(); }
    var mod = TU.steps[S.step];
    try { cleanup = mod.render(body) || null; } catch (e) { console.error('step render', e); TU.put(body, h('div', { class: 'err', text: 'Could not draw this step: ' + e.message })); }
  }
  TU.render = render;

  // ---- job poll (badge + restore after reload); runs only while the section is open ----
  function restore(active) {
    if (hadStored && S.step !== 'objects') return;
    if (!active) return;
    var p = active.params || {};
    if (p.object_id && (active.type === 'select' || active.type === 'propagate')) { S.oid = p.object_id; S.role = String(p.session_id || '').indexOf('val') === 0 ? 'val' : 'train'; S.step = active.type === 'select' ? 'select' : 'outline'; }
    TU.persist(); if (visible) render();
  }
  async function poll() {
    clearTimeout(pollT);
    if (!visible) return;
    var wasDown = S.down;
    if (!document.hidden && S.status && S.status.enabled) {
      try {
        var r = await api.jobs(null, 20); S.jobs = r.jobs || [];
        var a = L.pickActiveJob(S.jobs); S.active = a ? await api.job(a.id) : null;
        S.down = false;
        if (firstPoll) { firstPoll = false; restore(S.active); }
        if (wasDown && visible) render();
      } catch (e) { S.down = true; S.active = null; }
      var t = L.jobBadgeText(S.active); badge.hidden = !t || !S.active || !visible; badge.textContent = t;
      updateBanner();
    }
    pollT = setTimeout(poll, 3000);
  }
  badge.onclick = function () { var a = S.active, p = (a && a.params) || {}; if (p.object_id) TU.go(a.type === 'select' ? 'select' : 'outline', { oid: p.object_id }); };

  function sentList(dead) {
    var box = h('div', { class: 'card' }, h('h3', { text: 'Sent to the company' }), h('p', { class: 'muted small', text: 'Loading…' }));
    api.sent().then(function (list) {
      if (dead()) return;
      box.textContent = ''; TU.put(box, h('h3', { text: 'Sent to the company' }));
      if (!list.length) { TU.put(box, h('p', { class: 'muted small', text: 'Nothing sent yet.' })); return; }
      TU.put(box, h('p', { class: 'muted small', text: 'The company trains a model with these objects and publishes it to this detector as an update. Sent objects are deleted from this computer.' }),
        h('table', { class: 'sentlist' }, h('tbody', null, L.sentRows(list).map(function (r) {
          return h('tr', null, h('td', null, h('b', { text: r.name })), h('td', { class: 'small muted', text: r.date }), h('td', { class: 'small', text: r.frames + ' frames' }), h('td', { class: 'small muted', title: 'Submission id', text: r.id }));
        }))));
    }).catch(function () { if (!dead()) { box.textContent = ''; TU.put(box, h('h3', { text: 'Sent to the company' }), h('p', { class: 'muted small', text: 'Could not load the list.' })); } });
    return box;
  }

  // ---- Objects step ----
  TU.steps.objects = { render: function (root) {
    var err = TU.errBox(), list = h('div', { class: 'objs' }), formBox = h('div'), objs = S.objects, dead = false;
    var max = (S.status && S.status.limits && S.status.limits.max_objects) || 5;
    var newBtn = h('button', { class: 'btn pri big', onclick: function () { showForm(); } }, '+ Teach a new object');
    function showForm() {
      if (objs.length >= max) { err.show('You can teach at most ' + max + ' objects at a time. Send or delete one first.'); return; }
      var inp = h('input', { type: 'text', maxlength: '40', placeholder: 'e.g. bottle', id: 'objName', 'aria-label': 'Object name', autocomplete: 'off' });
      var go = async function () {
        var name = inp.value.trim();
        if (!/^[A-Za-z0-9 _.\-]{1,40}$/.test(name)) { err.show('Use 1-40 letters, digits, spaces, "-", "_" or ".".'); return; }
        err.clear(); okb.disabled = true;
        try { var o = await api.createObject(name); TU.go('record', { oid: o.id, role: 'train' }); } catch (e) { err.show(e); okb.disabled = false; }
      };
      var okb = h('button', { class: 'btn pri', id: 'objCreate', onclick: go }, 'Create & record');
      inp.addEventListener('keydown', function (e) { if (e.key === 'Enter') go(); });
      formBox.textContent = ''; TU.put(formBox, h('div', { class: 'card' }, h('h3', { text: 'What object do you want to teach?' }), h('p', { class: 'muted small', text: 'One clear, everyday object that fits in your hand. You will show it to the camera for about 30 seconds. The name is the label the new model will show.' }),
        h('div', { class: 'row' }, inp, okb, h('button', { class: 'btn', onclick: function () { formBox.textContent = ''; } }, 'Cancel'))));
      inp.focus();
    }
    function row(o) {
      var s = L.objectStatus(o), isReady = s.key === 'ready', nx = L.nextStepFor(o);
      return h('div', { class: 'card row sp', 'data-oid': o.id },
        h('div', null, h('div', { class: 'oname', text: o.name }), h('div', { class: 'small muted', text: (o.sessions || []).length + ' session' + ((o.sessions || []).length === 1 ? '' : 's') + ' · ' + L.labelledFrames(o) + ' labelled frames' })),
        h('span', { class: 'pill ' + (isReady ? 'ok' : 'warn'), text: s.text }),
        h('div', { class: 'row' },
          isReady ? h('button', { class: 'btn pri', onclick: function () { TU.go('send', { oid: o.id }); } }, 'Send') : null,
          h('button', { class: 'btn', onclick: function () { TU.go(nx.step === 'send' ? 'review' : nx.step, { oid: o.id, role: nx.role || 'train' }); } }, isReady ? 'Review' : 'Continue'),
          h('button', { class: 'btn danger', onclick: async function () { if (await TU.confirm('Delete "' + o.name + '" and all of its recordings and labels?', 'Delete', true)) { try { await api.deleteObject(o.id); await TU.refreshObjects(); TU.go('objects'); } catch (e) { err.show(e); } } } }, 'Delete')));
    }
    TU.put(root, h('div', { class: 'row sp' }, h('div', null, h('h2', { text: 'Teach a new object' }), h('p', { class: 'muted', text: 'Record an object, click it to outline it, check the result and send it to the company. The company trains a new model and sends it back to this detector as an update.' })), newBtn), err,
      formBox, objs.length ? list : h('div', { class: 'card muted', text: 'No objects in progress. Press "Teach a new object" to start.' }), sentList(function () { return dead; }));
    objs.forEach(function (o) { TU.put(list, row(o)); });
    if (!objs.length) showForm();
    return function () { dead = true; };
  } };

  // ---- Send step ----
  TU.steps.send = { render: function (root) {
    var o = TU.obj(), err = TU.errBox(), dead = false, info = h('div', { class: 'card' }, h('p', { class: 'muted', text: 'Checking what will be sent…' }));
    var sendBtn = h('button', { class: 'btn pri big', id: 'sendBtn', disabled: true, onclick: doSend }, 'Send to the company');
    TU.put(root, h('div', null, h('h2', { text: 'Send: ' + o.name }), h('p', { class: 'muted', text: 'The labelled frames go to the company over this detector\'s update connection.' })), err, info);
    // TODO(privacy): show a consent notice (what is sent, who receives it, retention) and record the customer's consent
    // before the Send button is enabled. Owner decision: not implemented yet.
    TU.put(root, h('div', { class: 'card' },
      h('p', { text: 'After the company confirms that it received everything (the checksum is checked), the recordings and labels of "' + o.name + '" are deleted from this computer. If sending fails, nothing is deleted and you can try again.' }),
      h('div', { class: 'row' }, sendBtn, h('button', { class: 'btn', onclick: function () { TU.go('review'); } }, 'Back to review'))));
    api.sendPreview(o.id).then(function (p) {
      if (dead) return; info.textContent = '';
      var ok = p.train > 0;
      TU.put(info, h('h3', { text: 'What will be sent' }), h('p', { text: ok ? L.sendSummaryText(p) : 'Nothing usable yet: the training session has no accepted labelled frames.' }),
        !p.val && ok ? h('p', { class: 'small muted', text: 'No validation session: the company will test the model on part of session 1 (less honest scores). You can still record session 2 first.' }) : null,
        h('p', { class: 'small muted', text: 'Only the frames marked as used (green) in Review are sent. Rejected frames stay here and are deleted with the rest.' }));
      sendBtn.disabled = !ok;
    }).catch(function (e) { if (!dead) err.show(e); });
    async function doSend() {
      if (!await TU.confirm('Send "' + o.name + '" to the company now? It is deleted from this computer once the company confirms receipt.', 'Send')) return;
      err.clear(); sendBtn.disabled = true; sendBtn.textContent = 'Sending…'; TU.put(sendBtn, TU.spinner());
      try {
        var r = await api.send(o.id), e = r.sent || {};
        TU.toast('"' + e.name + '" was sent (' + e.frames + ' frames) and deleted from this computer.', 7000);
        S.oid = null; TU.go('objects');
      } catch (e) { if (dead) return; err.show(e); sendBtn.disabled = false; sendBtn.textContent = 'Try again'; }
    }
    return function () { dead = true; };
  } };

  // app.js opens/closes the section (detection is stopped while it is open)
  window.addEventListener('yc:teach', function (ev) {
    var open = !!(ev.detail && ev.detail.open);
    if (open === visible) return;
    visible = open;
    if (open) { render(); poll(); }
    else { clearTimeout(pollT); badge.hidden = true; render(); }
  });
})();
