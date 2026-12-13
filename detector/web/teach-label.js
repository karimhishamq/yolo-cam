/* Teach section: OUTLINE step (click once -> SAM2 seed -> propagate) and REVIEW step (accept/reject grid) */
(function () {
  'use strict';
  var TU = TeachUI, L = TU.L, api = TU.api, h = TU.h, S = TU.S;
  var samWarm = false;
  function sessionOf(o, role) { return (o.sessions || []).filter(function (s) { return s.role === role; })[0] || null; }
  function roleTabs(o, cur, step) {
    var ss = (o.sessions || []).filter(function (s) { return s.selected > 0; });
    if (ss.length < 2) return null;
    return h('div', { class: 'ctab' }, ss.map(function (s) { return h('button', { class: 'btn ' + (s.role === cur ? 'on' : ''), onclick: function () { TU.go(step, { role: s.role, extra: false }); } }, s.role === 'train' ? 'Session 1 (training)' : 'Session 2 (validation)'); }));
  }

  // ---------------- OUTLINE ----------------
  TU.steps.outline = { render: function (root) {
    var o = TU.obj(), role = S.role === 'val' ? 'val' : 'train', sess = sessionOf(o, role), err = TU.errBox(), dead = false, watcher = null, labelTimer = 0;
    TU.put(root, h('div', { class: 'row sp' }, h('div', null, h('h2', { text: 'Outline: ' + o.name }), h('p', { class: 'muted', text: S.extra ? 'Second outline: pick a frame where the automatic result looked wrong and click the object there.' : 'Click once on the object. The AI draws its outline; the app then labels every frame automatically.' }))), roleTabs(o, role, 'outline'), err);
    if (!sess || !sess.selected) { TU.put(root, h('div', { class: 'card warn' }, h('p', { text: 'There are no selected frames for this session yet.' }), h('button', { class: 'btn', onclick: function () { TU.go('select'); } }, 'Back to frame selection'))); return; }
    var oid = o.id, sid = sess.id, frames = [], idx = 0, points = [], poly = null, inflight = false, natW = 0, natH = 0;
    var img = h('img', { alt: 'Frame to outline', draggable: 'false' }), cv = h('canvas'), busy = h('div', { class: 'busy', hidden: true });
    var stage = h('div', { class: 'ostage', id: 'ostage', tabindex: '0', 'aria-label': 'Click the object. Right click or Shift+click marks background.' }, img, cv, busy);
    var film = h('div', { class: 'film' }), ptxt = h('p', { class: 'muted small', id: 'ptxt', text: '' });
    var undoBtn = h('button', { class: 'btn', id: 'undoPt', onclick: undo, disabled: true }, 'Undo last point'), resetBtn = h('button', { class: 'btn', id: 'resetPt', onclick: reset, disabled: true }, 'Reset');
    var okBtn = h('button', { class: 'btn pri big', id: 'labelAll', disabled: true, onclick: propagate }, 'Looks good - label all frames');
    var main = h('div'), prog = h('div', { hidden: true });

    function draw() {
      if (!natW) return; cv.width = natW; cv.height = natH; var c = cv.getContext('2d'), k = natW / Math.max(1, img.clientWidth || natW);
      c.clearRect(0, 0, natW, natH);
      if (poly && poly.length > 2) {
        c.beginPath(); poly.forEach(function (p, i) { i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]); }); c.closePath();
        c.fillStyle = 'rgba(40,200,90,.28)'; c.fill(); c.lineWidth = 3 * k; c.lineJoin = 'round'; c.strokeStyle = '#19e65a'; c.stroke();
      }
      points.forEach(function (p) {
        c.beginPath(); c.arc(p.x, p.y, 9 * k, 0, 6.283); c.fillStyle = p.label ? '#19c457' : '#e5483a'; c.fill(); c.lineWidth = 2.5 * k; c.strokeStyle = '#fff'; c.stroke();
        c.beginPath(); c.moveTo(p.x - 5 * k, p.y); c.lineTo(p.x + 5 * k, p.y); if (p.label) { c.moveTo(p.x, p.y - 5 * k); c.lineTo(p.x, p.y + 5 * k); } c.lineWidth = 2.5 * k; c.strokeStyle = '#fff'; c.stroke();
      });
    }
    function sync(msg) {
      undoBtn.disabled = resetBtn.disabled = !points.length || inflight; okBtn.disabled = !poly || inflight;
      ptxt.textContent = msg != null ? msg : (points.length ? points.length + ' point' + (points.length > 1 ? 's' : '') + ' (' + points.filter(function (p) { return p.label; }).length + ' on the object, ' + points.filter(function (p) { return !p.label; }).length + ' background).' + (poly ? ' Outline found - add a point to refine, or continue.' : '') : 'Click on the object to start.');
    }
    async function seedNow() {
      inflight = true; err.clear(); sync(); busy.hidden = false;
      busy.textContent = samWarm ? 'Outlining…' : 'Loading the AI model (first click only)… this can take 10-15 seconds.';
      var sentPts = points.slice();
      try {
        var r = await api.seed(oid, sid, { frame_id: frames[idx].fid, points: sentPts.map(function (p) { return { x: p.x, y: p.y, label: p.label }; }), extra: !!S.extra });
        samWarm = true; poly = r.polygon; if (r.multi_blob) err.show('The outline has several separate parts - add a "background" point (right-click) on the extra part, or click again.');
        film.querySelectorAll('button').forEach(function (b, i) { b.classList.toggle('seed', i === idx); });
      } catch (e) { if (sentPts.length > 1 || poly) points.pop(); else points = []; err.show(e); }
      inflight = false; busy.hidden = true; if (!dead) { draw(); sync(); }
    }
    function add(label, ev) {
      if (inflight) return;
      if (points.length >= 5) { err.show('At most 5 points - use Undo or Reset.'); return; }
      var p = L.clientToImage(ev.clientX, ev.clientY, img.getBoundingClientRect(), natW, natH);
      points.push({ x: p.x, y: p.y, label: label }); draw(); seedNow();
    }
    function undo() { if (inflight || !points.length) return; points.pop(); err.clear(); if (points.length) seedNow(); else { poly = null; draw(); sync(); } }
    function reset() { if (inflight) return; points = []; poly = null; err.clear(); draw(); sync(); }
    stage.addEventListener('click', function (e) { add(e.shiftKey ? 0 : 1, e); });
    stage.addEventListener('contextmenu', function (e) { e.preventDefault(); add(0, e); });
    function pick(i) {
      idx = i; points = []; poly = null; err.clear(); natW = 0; img.src = api.frameUrl(oid, sid, frames[i].fid);
      film.querySelectorAll('button').forEach(function (b, k) { b.classList.toggle('sel', k === i); }); sync();
    }
    img.addEventListener('load', function () { natW = img.naturalWidth; natH = img.naturalHeight; draw(); });
    window.addEventListener('resize', draw);

    async function propagate() {
      okBtn.disabled = true; err.clear();
      try {
        var body = S.extra ? { direction: 'both', imgsz: 512 } : { seed_frame_id: frames[idx].fid, points: points.map(function (p) { return { x: p.x, y: p.y, label: p.label }; }), direction: 'both', imgsz: 512 };
        var j = await api.propagate(oid, sid, body); S.active = j; showProgress(j);
      } catch (e) { err.show(e); sync(); }
    }
    function showProgress(job) {
      main.hidden = true; prog.hidden = false; prog.textContent = '';
      var b = TU.bar('big'), txt = h('p', { class: 'muted', id: 'propTxt', text: 'Starting…' }), strip = h('div', { class: 'grid', id: 'propStrip', style: { marginTop: '10px' } });
      TU.put(prog, h('div', { class: 'card' }, h('h3', null, TU.spinner(), 'Labelling all frames with the AI'), b, txt, h('p', { class: 'small muted', text: 'This takes a few minutes. Frames light up as the AI finishes them. You can leave this page; progress is kept.' }), TU.cpuHint(), strip));
      var order = [], by = {}, lastDone = -1, seedFid = job.params && job.params.seeds && job.params.seeds[0] && job.params.seeds[0].frame_id;
      function mark(done) { lastDone = done; order.forEach(function (f, i) { if (by[f.fid]) by[f.fid].className = i < done ? 'fin' : 'pend'; }); }
      api.frames(oid, sid, 'selected').then(function (fr) {
        if (dead) return; var si = Math.max(0, fr.findIndex(function (f) { return f.fid === (seedFid || (frames[idx] && frames[idx].fid)); }));
        order = fr.slice(si).concat(fr.slice(0, si).reverse());   // the tracker goes forward from the seed, then backward
        fr.forEach(function (f) { by[f.fid] = h('img', { src: api.thumbUrl(oid, sid, f.fid), class: 'pend', alt: '' }); TU.put(strip, by[f.fid]); }); mark(Math.max(0, lastDone));
      }).catch(function () {});
      function upd(j) {
        var p = j.progress || {}; b.set(p.pct_total, (p.done != null ? p.done + ' / ' + p.total + ' frames' : L.fmtPct(p.pct_total)));
        txt.textContent = (p.phase || j.phase || 'working') + ' · ' + L.fmtEta(p.eta_s) + ' · elapsed ' + L.fmtDur(p.elapsed_s);
        if (p.done != null) mark(p.done);
      }
      upd(job);
      watcher = TU.watchJob(job.id, function (j) {
        if (!j || dead) return;
        if (L.isActive(j.state)) { upd(j); return; }
        watcher.close();
        if (j.state === 'done') { TU.toast('All frames labelled - now review them.'); TU.refreshObjects().then(function () { TU.go('review', { extra: false }); }); }
        else { prog.textContent = ''; TU.put(prog, h('div', { class: 'err', text: 'Labelling ' + j.state + (j.error ? ': ' + j.error : '') + '.' }), h('button', { class: 'btn', onclick: function () { TU.go('outline'); } }, 'Back to the outline')); }
      });
    }

    var side = h('div', null, h('div', { class: 'card' }, h('h3', { text: 'How it works' }), h('ul', { class: 'small', style: { margin: '0 0 6px', paddingLeft: '18px' } },
      h('li', null, h('b', { text: 'Click' }), ' the object = include it.'), h('li', null, h('b', { text: 'Right-click or Shift+click' }), ' = exclude (for example your hand).'), h('li', { text: 'Usually 1-3 points are enough (max 5).' })), ptxt,
      h('div', { class: 'row' }, undoBtn, resetBtn)), h('div', { class: 'card' }, okBtn, sess.labelled ? h('p', { class: 'small', style: { marginTop: '8px' } }, 'This session is already labelled. ', h('a', { href: '#', onclick: function (e) { e.preventDefault(); TU.go('review'); } }, 'Go to review →')) : null));
    TU.put(main, TU.cpuHint(), h('div', { class: 'cols', style: { gridTemplateColumns: 'minmax(0,2fr) minmax(260px,1fr)' } }, h('div', null, stage, h('p', { class: 'small muted', text: 'Pick another frame if the object is hard to see in this one:' }), film), side));
    TU.put(root, main, prog);
    api.frames(oid, sid, 'selected').then(async function (fr) {
      if (dead) return; frames = fr; if (!fr.length) { err.show('No selected frames found.'); return; }
      fr.forEach(function (f, i) { TU.put(film, h('button', { 'aria-label': 'Frame ' + (i + 1), onclick: function () { if (!inflight) pick(i); } }, h('img', { src: api.thumbUrl(oid, sid, f.fid), loading: 'lazy', alt: '' }))); });
      var start = Math.floor(fr.length / 2);
      if (S.pickFid) { var k = fr.findIndex(function (f) { return f.fid === S.pickFid; }); if (k >= 0) start = k; S.pickFid = null; }
      pick(start);
      if (!S.extra) { try { var sd = await api.seeds(oid, sid); var pr = sd && sd.primary; if (pr && pr.frame_id) { var q = fr.findIndex(function (f) { return f.fid === pr.frame_id; }); if (q >= 0 && !dead) { pick(q); points = (pr.points || []).map(function (p) { return { x: p.x, y: p.y, label: p.label }; }); poly = pr.polygon || null; img.addEventListener('load', draw, { once: true }); sync(); } } } catch (e) { /* no saved seed */ } }
    }).catch(function (e) { err.show(e); });
    // a propagate job may already be running for this session (page reload)
    (async function () {
      try { var jl = await api.jobs('propagate', 5), a = L.pickActiveJob(jl.jobs); if (a) { var j = await api.job(a.id); if (j.params && j.params.session_id === sid && !dead) showProgress(j); } } catch (e) { /* ignore */ }
    })();
    return function () { dead = true; clearInterval(labelTimer); if (watcher) watcher.close(); window.removeEventListener('resize', draw); };
  } };

  // ---------------- REVIEW ----------------
  TU.steps.review = { render: function (root) {
    var o = TU.obj(), role = S.role === 'val' ? 'val' : 'train', sess = sessionOf(o, role), err = TU.errBox(), dead = false;
    TU.put(root, h('div', { class: 'row sp' }, h('div', null, h('h2', { text: 'Review: ' + o.name }), h('p', { class: 'muted', text: 'Green = used for training, red = ignored. Click a frame to flip it. Flagged frames come first.' }))), roleTabs(o, role, 'review'), err);
    if (!sess || !sess.labelled) { TU.put(root, h('div', { class: 'card warn' }, h('p', { text: 'This session has no labels yet.' }), h('button', { class: 'btn', onclick: function () { TU.go('outline'); } }, 'Go to the outline step'))); return; }
    var oid = o.id, sid = sess.id, labels = [], tiles = {}, anchor = null, rangeMode = false, rangeFids = null;
    var counts = h('div', { class: 'row', id: 'revCounts' }), grid = h('div', { class: 'grid', id: 'revGrid' }), rangeRow = h('div', { class: 'row', hidden: true });
    var big = h('img', { alt: 'Large preview', id: 'bigPv' }), cap = h('p', { class: 'small', text: 'Hover over a frame to enlarge it.' });
    var rangeBtn = h('button', { class: 'btn sm', id: 'rangeBtn', onclick: function () { rangeMode = !rangeMode; anchor = null; rangeBtn.classList.toggle('pri', rangeMode); rangeRow.hidden = true; cap.textContent = rangeMode ? 'Range mode: click the first frame, then the last frame (in time order).' : 'Hover over a frame to enlarge it.'; } }, 'Select range');
    function sumUp() {
      var c = L.labelCounts(labels); counts.textContent = '';
      TU.put(counts, h('span', { class: 'pill ok', id: 'cAcc', text: (c.kept) + ' used' }), h('span', { class: 'pill bad', id: 'cRej', text: c.rejected + ' rejected' }), h('span', { class: 'pill warn', id: 'cFlag', text: c.flagged + ' flagged' }), h('span', { class: 'muted small', text: 'of ' + c.total + ' frames' }));
      var fc = {}; labels.forEach(function (l) { (l.flags || []).forEach(function (f) { fc[f] = (fc[f] || 0) + 1; }); });
      Object.keys(fc).forEach(function (f) { TU.put(counts, h('span', { class: 'small muted', title: L.flagInfo(f).hint, text: L.flagInfo(f).label + ' ×' + fc[f] })); });
    }
    function tile(l) {
      var t = h('button', { class: 'tile ' + (l.status === 'rejected' ? 'rejected' : ''), 'data-fid': l.fid, 'aria-label': 'Frame ' + l.fid + ' ' + l.status + (l.flags.length ? ', flags: ' + l.flags.join(', ') : '') },
        h('img', { src: api.previewUrl(oid, sid, l.fid, 240), loading: 'lazy', alt: '' }),
        h('div', { class: 'badges' }, (l.flags || []).map(function (f) { return h('span', { class: L.flagInfo(f).sev >= 3 ? 'hard' : '', title: L.flagInfo(f).hint, text: L.flagInfo(f).label }); })),
        h('span', { class: 'st', text: l.status === 'rejected' ? '✕' : '✓' }));
      t.addEventListener('mouseenter', function () { show(l); }); t.addEventListener('focus', function () { show(l); });
      t.addEventListener('click', function () { onTile(l); });
      return t;
    }
    function show(l) {
      big.src = api.previewUrl(oid, sid, l.fid, 800);
      cap.textContent = 'Frame ' + l.fid + ' · ' + (l.status === 'rejected' ? 'rejected' : 'used') + (l.flags.length ? ' · ' + l.flags.map(function (f) { return L.flagInfo(f).label + ' (' + L.flagInfo(f).hint + ')'; }).join('; ') : ' · no problems detected');
    }
    function paint(l) { var t = tiles[l.fid]; if (!t) return; t.classList.toggle('rejected', l.status === 'rejected'); t.querySelector('.st').textContent = l.status === 'rejected' ? '✕' : '✓'; }
    async function setStatus(fids, status) {
      var by = {}; labels.forEach(function (l) { by[l.fid] = l; }); var prev = fids.map(function (f) { return [f, by[f].status]; });
      fids.forEach(function (f) { by[f].status = status; paint(by[f]); }); sumUp();
      try { if (fids.length === 1) await api.patchLabel(oid, sid, fids[0], status); else await api.bulk(oid, sid, fids, status); }
      catch (e) { prev.forEach(function (p) { by[p[0]].status = p[1]; paint(by[p[0]]); }); sumUp(); err.show(e); }
    }
    function onTile(l) {
      if (rangeMode) {
        if (!anchor) { anchor = l.fid; tiles[l.fid].classList.add('anchor'); return; }
        var order = labels.map(function (x) { return x.fid; }).sort(), r = L.fidsInRange(order, anchor, l.fid); tiles[anchor].classList.remove('anchor'); anchor = null; rangeFids = r;
        rangeRow.hidden = false; rangeRow.textContent = ''; TU.put(rangeRow, h('span', { text: r.length + ' frames selected: ' }), h('button', { class: 'btn sm', onclick: function () { setStatus(rangeFids, 'accepted'); rangeRow.hidden = true; } }, 'Accept range'), h('button', { class: 'btn sm danger', onclick: function () { setStatus(rangeFids, 'rejected'); rangeRow.hidden = true; } }, 'Reject range'));
        return;
      }
      setStatus([l.fid], l.status === 'rejected' ? 'accepted' : 'rejected');
    }
    function build() {
      grid.textContent = ''; tiles = {};
      L.sortLabels(labels).forEach(function (l) { var t = tile(l); tiles[l.fid] = t; TU.put(grid, t); }); sumUp();
    }
    async function load() { try { var r = await api.labels(oid, sid); if (dead) return; labels = r.labels; build(); } catch (e) { err.show(e); } }
    var rejFlag = h('button', { class: 'btn', id: 'rejFlagged', onclick: function () { var f = labels.filter(function (l) { return l.flags.length && l.status !== 'rejected'; }).map(function (l) { return l.fid; }); if (f.length) setStatus(f, 'rejected'); } }, 'Reject all flagged');
    var accAll = h('button', { class: 'btn', id: 'accAll', onclick: function () { var f = labels.filter(function (l) { return l.status === 'rejected'; }).map(function (l) { return l.fid; }); if (f.length) setStatus(f, 'accepted'); } }, 'Accept all');
    var other = (o.sessions || []).filter(function (s) { return s.role === 'val' && s.selected > 0 && !s.labelled; })[0];
    var done = other
      ? h('button', { class: 'btn pri big', id: 'revNext', onclick: function () { TU.go('outline', { role: 'val', extra: false }); } }, 'Next: outline session 2 →')
      : h('button', { class: 'btn pri big', id: 'revDone', onclick: function () { TU.toast('"' + o.name + '" is ready to send.'); TU.go('send'); } }, 'Next: send to the company →');
    TU.put(root, h('div', { class: 'card' }, counts, h('div', { class: 'row', style: { marginTop: '8px' } }, rejFlag, accAll, rangeBtn, h('button', { class: 'btn', id: 'extraOutline', title: 'Add one more click on a frame where the result is wrong, then re-label', onclick: function () { var bad = labels.filter(function (l) { return l.flags.length; })[0]; TU.go('outline', { extra: true, role: role }); S.pickFid = bad && bad.fid; } }, 'Add a second outline on another frame')), rangeRow),
      h('div', { class: 'card warn small', text: 'Only the object you outlined is labelled. If other objects of the same kind are visible in a frame, reject that frame - unlabelled copies would teach the model that they are background.' }),
      h('div', { class: 'rv' }, grid, h('div', { class: 'bigpv' }, big, cap)), h('div', { class: 'row', style: { marginTop: '14px' } }, done, h('button', { class: 'btn', onclick: function () { TU.go('objects'); } }, 'Back to objects')));
    load();
    return function () { dead = true; };
  } };
})();
