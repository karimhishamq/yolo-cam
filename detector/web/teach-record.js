/* Teach section: RECORD step (camera capture + upload) and SELECT step (selection progress + frame grid) */
(function () {
  'use strict';
  var TU = TeachUI, L = TU.L, api = TU.api, h = TU.h, S = TU.S, cfg = TU.cfg;
  var sleep = function (ms) { return new Promise(function (r) { setTimeout(r, ms); }); };
  var ROLE_TITLE = { train: 'Session 1 (training)', val: 'Session 2 (validation): move to a DIFFERENT background' };

  function sessionOf(o, role) { return (o.sessions || []).filter(function (s) { return s.role === role; })[0] || null; }

  TU.steps.record = { render: function (root) {
    var o = TU.obj(), role = S.role === 'val' ? 'val' : 'train', sess = sessionOf(o, role);
    var err = TU.errBox(), state = 'idle', aborted = false, timers = [];
    var pv = h('video', { playsinline: true, muted: true, class: 'mirror', 'aria-label': 'Camera preview' }); pv.muted = true;
    var coach = h('div', { class: 'coach', text: '' }), count = h('div', { class: 'count', hidden: true }), ph = h('div', { class: 'ph', text: 'Starting the camera…' });
    var hint = h('span', { class: 'hint', hidden: true }), fc = h('b', { text: '0 frames' }), tl = h('span', { text: '' });
    var pbar = TU.bar('mini'), upbar = TU.bar('green'), upl = h('div', { class: 'small muted', text: '' });
    var box = h('div', { class: 'rec', id: 'recBox' }, pv, coach, ph, count, h('div', { class: 'hud' }, h('span', { id: 'recDot', hidden: true }, h('span', { class: 'dot' }), 'REC'), fc, tl, pbar, hint));
        var recBtn = h('button', { class: 'btn pri big', id: 'recStart', disabled: true, onclick: begin }, 'Start recording (' + cfg.recSeconds + ' s)');
    var stopBtn = h('button', { class: 'btn', id: 'recStop', hidden: true, onclick: function () { endEarly = true; } }, 'Stop early');
    var endEarly = false;

    function uiState(s) {
      state = s; var rec = s === 'recording';
      recBtn.hidden = s !== 'idle' && s !== 'error'; stopBtn.hidden = !rec;
      box.querySelector('#recDot').hidden = !rec; coach.textContent = rec ? L.coachTip(0) : (s === 'idle' ? 'Get the object ready. ' + (role === 'val' ? 'Go to a DIFFERENT background.' : 'Hold it in front of the camera.') : coach.textContent);
    }
    // own camera (detection is stopped while teaching); picker + brightness live here too
    var camSel = h('select', { id: 'recCam', 'aria-label': 'Camera', onchange: function () { camera(camSel.value); } });
    var brIn = h('input', { type: 'range', min: '0.6', max: '2.5', step: '0.1', id: 'recBright', 'aria-label': 'Brightness' }), brV = h('b');
    function setBright(x) { brIn.value = x; brV.textContent = (+x).toFixed(1); pv.style.setProperty('--b', x); try { localStorage.setItem('yc_bright', x); } catch (e) { /* ignore */ } }
    brIn.addEventListener('input', function () { setBright(parseFloat(brIn.value)); });
    setBright(parseFloat(localStorage.getItem('yc_bright') || '1.4'));
    async function camera(deviceId) {
      recBtn.disabled = true; ph.hidden = false; ph.textContent = 'Starting the camera…';
      try {
        var st = await TU.camera.start(deviceId);
        if (aborted) { TU.camera.stop(); return; }
        pv.srcObject = st; await pv.play(); ph.hidden = true; recBtn.disabled = false; uiState('idle');
        var cams = await TU.camera.list(), cur = TU.camera.current();
        camSel.textContent = ''; cams.forEach(function (c) { TU.put(camSel, h('option', { value: c.id, text: c.label })); }); if (cur) camSel.value = cur;
      } catch (e) { ph.textContent = (e.message || String(e)) + ' '; TU.put(ph, h('div', null, h('button', { class: 'btn', onclick: function () { camera(); } }, 'Retry'))); }
    }
    async function begin() {
      err.clear(); recBtn.disabled = true; aborted = false; endEarly = false;
      try {
        if (!sess) sess = await api.createSession(o.id, role);
        else if (sess.state === 'finished') { err.show('This session is already recorded - use Re-record.'); return; }
        var sid = sess.id, grab = document.createElement('canvas'), small = document.createElement('canvas'), gx = grab.getContext('2d'), sx = small.getContext('2d', { willReadFrequently: true });
        small.width = 64; small.height = 48;
        var bright = parseFloat(localStorage.getItem('yc_bright') || '1.4'), queue = [], captured = 0, uploaded = 0, uploading = false, failed = null, sharps = [];
        uiState('countdown'); count.hidden = false;
        for (var i = cfg.countdown; i > 0 && !aborted; i--) { count.textContent = String(i); coach.textContent = 'Get ready…'; await sleep(1000); }
        count.hidden = true; if (aborted) return;
        uiState('recording');
        var t0 = performance.now(), total = cfg.recSeconds * 1000, pending = 0;
        async function drain() {
          if (uploading) return; uploading = true;
          try {
            while (queue.length && !aborted) {
              var batch = queue.splice(0, 10);
              try { await api.upload(o.id, sid, batch); uploaded += batch.length; } catch (e) { failed = e; queue.length = 0; break; }
              upbar.set(captured ? uploaded / captured * 100 : 0, 'uploaded ' + uploaded + ' / ' + captured);
            }
          } finally { uploading = false; }
        }
        function capture() {
          if (aborted || !pv.videoWidth || captured + pending >= 400) return;
          var sz = L.fitSize(pv.videoWidth, pv.videoHeight, 960); grab.width = sz.w; grab.height = sz.h;
          gx.filter = 'brightness(' + bright + ')'; gx.drawImage(pv, 0, 0, sz.w, sz.h);   // same brightness filter the Detect UI applies before sending frames
          var t = Math.round(performance.now() - t0); pending++;
          if (captured % 3 === 0) {
            sx.drawImage(pv, 0, 0, 64, 48); var d = sx.getImageData(0, 0, 64, 48).data, g = new Uint8Array(64 * 48), sum = 0;
            for (var k = 0; k < g.length; k++) { g[k] = 0.299 * d[k * 4] + 0.587 * d[k * 4 + 1] + 0.114 * d[k * 4 + 2]; sum += g[k]; }
            var sh = L.lapVar(g, 64, 48); sharps.push(sh); if (sharps.length > 30) sharps.shift();
            var ref = sharps.slice().sort(function (a, b) { return a - b; })[Math.floor(sharps.length * 0.8)] || 0;
            var msg = L.lumaHint(sum / g.length) || (sharps.length > 8 ? L.blurHint(sh, ref) : ''); hint.textContent = msg; hint.hidden = !msg;
          }
          grab.toBlob(function (b) { pending--; if (b && !aborted) { captured++; queue.push({ blob: b, t: t }); fc.textContent = captured + ' frames'; drain(); } }, 'image/jpeg', 0.85);
        }
        var capT = setInterval(capture, 1000 / cfg.fps); timers.push(capT);
        var uiT = setInterval(function () { var el = performance.now() - t0; pbar.set(el / total * 100, ''); tl.textContent = Math.max(0, Math.ceil((total - el) / 1000)) + ' s left'; coach.textContent = L.coachTip(el / 1000); }, 250); timers.push(uiT);
        while (performance.now() - t0 < total && !aborted && !endEarly && !failed) await sleep(100);
        clearInterval(capT); clearInterval(uiT);
        if (aborted) return;
        uiState('uploading'); coach.textContent = 'Uploading the last frames…'; tl.textContent = '';
        while ((pending || queue.length || uploading) && !failed && !aborted) { drain(); await sleep(150); }
        if (failed) throw failed;
        if (aborted) return;
        pbar.set(100, '');
        coach.textContent = 'Saving and picking the best frames…';
        var fin = await api.finish(o.id, sid, { auto_select: true });
        if (fin.job) S.active = fin.job;
        TU.toast('Recorded ' + fin.frames + ' frames.');
        TU.go('select', { role: role });
      } catch (e) {
        if (aborted) return;
        uiState('error'); recBtn.disabled = false; err.show(e.status === 422 ? e.message + ' Record again and keep moving the object for the whole time.' : e); recBtn.textContent = 'Record again';
        if (sess) { var sid2 = sess.id; sess = null; try { await api.deleteSession(o.id, sid2); } catch (x) { /* ignore */ } }
      }
    }
    async function reRecord() {
      if (!await TU.confirm('Delete this recording and record it again?', 'Delete & re-record', true)) return;
      try { await api.deleteSession(o.id, sess.id); TU.go('record', {}); } catch (e) { err.show(e); }
    }
    var info;
    if (sess && sess.state === 'finished') info = h('div', { class: 'card good' }, h('p', { text: ROLE_TITLE[role] + ' is already recorded (' + sess.frames + ' frames, ' + sess.selected + ' selected).' }), h('div', { class: 'row' }, h('button', { class: 'btn', onclick: reRecord }, 'Re-record'), h('button', { class: 'btn pri', onclick: function () { TU.go('select'); } }, 'Continue')));
    else if (sess) info = h('div', { class: 'card warn' }, h('p', { text: 'An earlier recording of this session was not finished (' + sess.frames + ' frames).' }), h('div', { class: 'row' },
      h('button', { class: 'btn danger', onclick: reRecord }, 'Delete it & record again'),
      sess.frames >= 30 ? h('button', { class: 'btn', onclick: async function () { try { var f = await api.finish(o.id, sess.id, { auto_select: true }); if (f.job) S.active = f.job; TU.go('select'); } catch (e) { err.show(e); } } }, 'Use these ' + sess.frames + ' frames') : null));
    TU.put(root, h('div', { class: 'row sp' }, h('div', null, h('h2', { text: 'Record: ' + o.name }), h('p', { class: 'muted', text: ROLE_TITLE[role] })),
      role === 'val' ? h('button', { class: 'btn', onclick: function () { TU.go('select'); } }, 'Skip session 2') : null), err);
    if (role === 'val') TU.put(root, h('div', { class: 'card warn small', text: 'Use a different place and background than session 1 (different table, wall, lighting). This is how the app checks honestly whether it learned the object and not the background. You can skip it, but then the scores will look better than they really are.' }));
    if (info && sess.state === 'finished') { TU.put(root, info); return function () {}; }
    if (info) TU.put(root, info);
    TU.put(root, h('div', { class: 'row', style: { marginBottom: '8px' } }, h('label', { class: 'row small' }, 'Camera ', camSel), h('label', { class: 'row small', title: 'Match the brightness setting of the detector that will use the model' }, 'Brightness ', brIn, brV)),
      box, h('div', { class: 'row' }, recBtn, stopBtn, h('span', { class: 'small muted', text: 'About ' + cfg.fps + ' pictures per second for ' + cfg.recSeconds + ' seconds. No audio is recorded. Keep only this object in view.' })), h('div', { class: 'card' }, upbar, upl));
    upbar.set(0, 'uploaded 0 / 0');
    camera();
    return function () {
      aborted = true; timers.forEach(clearInterval); pv.srcObject = null;
      TU.camera.stop();     // the camera light goes off as soon as the Record step is left
    };
  } };

  // ---------- SELECT ----------
  TU.steps.select = { render: function (root) {
    var o = TU.obj(), err = TU.errBox(), watchers = [], dead = false, sections = {};
    var sess = ['train', 'val'].map(function (r) { return sessionOf(o, r); }).filter(Boolean);
    TU.put(root, h('div', { class: 'row sp' }, h('div', null, h('h2', { text: 'Select the best frames: ' + o.name }), h('p', { class: 'muted', text: 'Blurry and duplicate frames are dropped automatically; the rest are picked to cover many views.' }))), err);
    var secWrap = h('div', { class: 'sess' }), foot = h('div');
    TU.put(root, secWrap, foot);
    function section(s) {
      var title = s.role === 'train' ? 'Session 1 (training)' : 'Session 2 (validation)';
      var body = h('div'), el = h('div', { class: 'card', 'data-sid': s.id }, h('h3', { text: title }), body);
      sections[s.id] = { el: el, body: body }; return el;
    }
    sess.forEach(function (s) { TU.put(secWrap, section(s)); });
    async function fillDone(s) {
      var b = sections[s.id].body; b.textContent = '';
      var c = (s.selection) || {}; try { var sel = await api.selection(o.id, s.id); c = sel.counts || c; } catch (e) { /* none yet */ }
      var fr = []; try { fr = await api.frames(o.id, s.id, 'selected'); } catch (e) { /* ignore */ }
      if (dead) return;
      var stat = function (k, v, cls) { return h('span', { class: 'pill ' + (cls || ''), text: k + ' ' + (v == null ? '–' : v) }); };
      TU.put(b, h('div', { class: 'row', style: { marginBottom: '8px' } }, stat('captured', c.captured != null ? c.captured : s.frames), stat('dropped blur', c.dropped_blur), stat('dropped duplicate', c.dropped_dup), stat('selected', c.selected != null ? c.selected : s.selected, 'ok')),
        h('div', { class: 'grid' }, fr.slice(0, 120).map(function (f) { return h('img', { src: api.thumbUrl(o.id, s.id, f.fid), loading: 'lazy', alt: 'frame ' + f.fid }); })),
        h('div', { class: 'row', style: { marginTop: '8px' } }, h('button', { class: 'btn sm', onclick: async function () { if (await TU.confirm('Delete this recording and record it again?', 'Delete & re-record', true)) { try { await api.deleteSession(o.id, s.id); TU.go('record', { role: s.role }); } catch (e) { err.show(e); } } } }, 'Re-record')));
    }
    function fillJob(s, job) {
      var b = sections[s.id].body, p = job.progress || {};
      if (!b.__bar) { b.textContent = ''; b.__bar = TU.bar('big'); b.__txt = h('p', { class: 'muted small' }); TU.put(b, b.__bar, b.__txt); }
      b.__bar.set(p.pct_total, L.fmtPct(p.pct_total)); b.__txt.textContent = (p.phase || job.phase || 'working') + ' · ' + L.fmtEta(p.eta_s);
    }
    function fillIdle(s) {
      var b = sections[s.id].body; b.textContent = '';
      TU.put(b, h('p', { class: 'muted', text: s.state === 'finished' ? 'Frame selection has not run yet.' : 'This recording was not finished.' }),
        s.state === 'finished' ? h('button', { class: 'btn pri', onclick: async function () { try { var j = await api.select(o.id, s.id, {}); S.active = j; TU.go('select'); } catch (e) { err.show(e); } } }, 'Select frames now') : null);
    }
    function footer() {
      foot.textContent = '';
      var t = sessionOf(TU.obj(), 'train'), v = sessionOf(TU.obj(), 'val'), ok = t && t.selected > 0;
      if (!v) TU.put(foot, h('div', { class: 'card' }, h('h3', { text: 'Session 2 (validation) - recommended' }), h('p', { class: 'muted', text: 'Record about ' + cfg.recSeconds + ' seconds with the object on a DIFFERENT background, so the app can test itself honestly. If you skip it, the end of session 1 is used for testing (same background, so scores look better than they really are).' }),
        h('div', { class: 'row' }, h('button', { class: 'btn pri', id: 'recVal', disabled: !ok, onclick: function () { TU.go('record', { role: 'val' }); } }, 'Record session 2'))));
      TU.put(foot, h('div', { class: 'row' }, h('button', { class: 'btn pri big', id: 'toOutline', disabled: !ok, onclick: function () { TU.go('outline', { role: 'train', extra: false }); } }, v ? 'Continue to outline' : 'Skip session 2 & continue to outline')));
    }
    (async function () {
      var act = S.active && S.active.type === 'select' ? S.active : null;
      try { var jl = await api.jobs('select', 5); var a = L.pickActiveJob(jl.jobs); if (a) act = await api.job(a.id); else if (act && !L.isActive(act.state)) act = null; } catch (e) { if (e.status === 0) err.show(e); }
      if (dead) return;
      var actSid = act && act.params && act.params.session_id;
      sess.forEach(function (s) {
        if (actSid === s.id && L.isActive(act.state)) {
          fillJob(s, act);
          watchers.push(TU.watchJob(act.id, function (j) {
            if (!j || dead) return; if (L.isActive(j.state)) fillJob(s, j);
            else { TU.refreshObjects().then(function () { if (!dead) TU.go('select'); }); }
          }));
        } else if (s.selected > 0) fillDone(s); else fillIdle(s);
      });
      footer();
    })();
    return function () { dead = true; watchers.forEach(function (w) { w.close(); }); };
  } };
})();
