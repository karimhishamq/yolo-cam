/* Trainer REST client + small UI toolkit. Defines window.TrainUI (shared namespace for the Train tab modules). */
(function () {
  'use strict';
  var L = TrainLib, BASE = '/api/train';

  function ApiError(status, body) {
    var e = new Error(L.errText(status, body)); e.status = status; e.body = body; return e;
  }
  async function req(method, path, body) {
    var opt = { method: method, cache: 'no-store' };
    if (body instanceof FormData) opt.body = body;
    else if (body !== undefined) { opt.headers = { 'Content-Type': 'application/json' }; opt.body = JSON.stringify(body); }
    var r;
    try { r = await fetch(BASE + path, opt); } catch (e) { throw ApiError(0, null); }
    var j = null;
    if ((r.headers.get('content-type') || '').indexOf('json') >= 0) { try { j = await r.json(); } catch (e) { j = null; } }
    if (!r.ok) { if (j && j.detail && !j.error) j = { error: typeof j.detail === 'string' ? j.detail : 'Invalid request' }; throw ApiError(r.status, j); }
    return j;
  }
  var sp = function (o, s) { return '/objects/' + encodeURIComponent(o) + '/sessions/' + encodeURIComponent(s); };
  var api = {
    status: function () { return req('GET', '/status'); },
    storage: function () { return req('GET', '/storage'); },
    objects: function () { return req('GET', '/objects').then(function (r) { return r.objects || []; }); },
    object: function (o) { return req('GET', '/objects/' + encodeURIComponent(o)); },
    createObject: function (name) { return req('POST', '/objects', { name: name }); },
    deleteObject: function (o) { return req('DELETE', '/objects/' + encodeURIComponent(o)); },
    createSession: function (o, role) { return req('POST', '/objects/' + encodeURIComponent(o) + '/sessions', { role: role }); },
    session: function (o, s) { return req('GET', sp(o, s)); },
    deleteSession: function (o, s) { return req('DELETE', sp(o, s)); },
    upload: async function (o, s, items) {   // items: [{blob, t}] -> POST multipart, retried
      var last;
      for (var a = 0; a < 4; a++) {
        var fd = new FormData();
        items.forEach(function (it) { fd.append('file', it.blob, 'f.jpg'); fd.append('t', String(it.t)); });
        try { return await req('POST', sp(o, s) + '/frames', fd); } catch (e) { last = e; if (e.status && e.status < 500 && e.status !== 0) throw e; await new Promise(function (r) { setTimeout(r, 400 * (a + 1)); }); }
      }
      throw last;
    },
    finish: function (o, s, body) { return req('POST', sp(o, s) + '/finish', body || { auto_select: true }); },
    select: function (o, s, body) { return req('POST', sp(o, s) + '/select', body || {}); },
    selection: function (o, s) { return req('GET', sp(o, s) + '/selection'); },
    frames: function (o, s, set) { return req('GET', sp(o, s) + '/frames?set=' + (set || 'selected')).then(function (r) { return r.frames || []; }); },
    seed: function (o, s, body) { return req('POST', sp(o, s) + '/seed', body); },
    seeds: function (o, s) { return req('GET', sp(o, s) + '/seeds'); },
    propagate: function (o, s, body) { return req('POST', sp(o, s) + '/propagate', body || {}); },
    labels: function (o, s) { return req('GET', sp(o, s) + '/labels'); },
    patchLabel: function (o, s, fid, status) { return req('PATCH', sp(o, s) + '/labels/' + encodeURIComponent(fid), { status: status }); },
    bulk: function (o, s, fids, status) { return req('POST', sp(o, s) + '/labels/bulk', { fids: fids, status: status }); },
    frameUrl: function (o, s, fid) { return BASE + sp(o, s) + '/frames/' + encodeURIComponent(fid) + '.jpg?set=selected'; },
    thumbUrl: function (o, s, fid) { return BASE + sp(o, s) + '/thumbs/' + encodeURIComponent(fid) + '.jpg'; },
    previewUrl: function (o, s, fid, w) { return BASE + sp(o, s) + '/preview/' + encodeURIComponent(fid) + '.jpg?w=' + (w || 480); },
    jobs: function (type, limit) { return req('GET', '/jobs?limit=' + (limit || 20) + (type ? '&type=' + type : '')); },
    job: function (id) { return req('GET', '/jobs/' + encodeURIComponent(id)); },
    cancel: function (id) { return req('POST', '/jobs/' + encodeURIComponent(id) + '/cancel'); },
    resume: function (id) { return req('POST', '/jobs/' + encodeURIComponent(id) + '/resume'); },
    build: function (body) { return req('POST', '/datasets/build', body); },
    dataset: function (id) { return req('GET', '/datasets/' + encodeURIComponent(id)); },
    contactUrl: function (id) { return BASE + '/datasets/' + encodeURIComponent(id) + '/contact.jpg'; },
    estimate: function (q) { return req('GET', '/estimate?' + Object.keys(q).filter(function (k) { return q[k] != null; }).map(function (k) { return k + '=' + encodeURIComponent(q[k]); }).join('&')); },
    benchmark: function (body) { return req('POST', '/benchmark', body); },
    startTrain: function (body) { return req('POST', '/jobs', body); },
    models: function () { return req('GET', '/models'); },
    exportUrl: function (id) { return BASE + '/models/' + encodeURIComponent(id) + '/export'; },
    deleteModel: function (id) { return req('DELETE', '/models/' + encodeURIComponent(id)); },
    publishStatus: function () { return req('GET', '/publish'); },
    publish: function (id, body) { return req('POST', '/models/' + encodeURIComponent(id) + '/publish', body); },
    releases: function () { return req('GET', '/publish/releases'); },
    unpublish: function (key, rel) { return req('DELETE', '/publish/releases/' + encodeURIComponent(key) + '/' + encodeURIComponent(rel)); },
    clients: function () { return req('GET', '/publish/clients'); }
  };

  // Live job updates: SSE with automatic fallback to polling. cb(job|null, err). Returns {close}.
  function watchJob(id, cb) {
    var es = null, timer = 0, closed = false, errs = 0;
    function deliver(j) { if (!closed) cb(j, null); }
    function poll() {
      if (timer || closed) return;
      var tick = async function () {
        timer = 0;
        try { var j = await api.job(id); deliver(j); if (!L.isActive(j.state)) return; } catch (e) { if (!closed) cb(null, e); }
        if (!closed) timer = setTimeout(tick, 2000);
      };
      tick();
    }
    function close() { closed = true; if (es) es.close(); es = null; clearTimeout(timer); }
    if (window.EventSource && !window.__noSSE) {
      es = new EventSource(BASE + '/jobs/' + encodeURIComponent(id) + '/events');
      es.addEventListener('progress', function (e) { var m = L.parseJobEvent('progress', e.data); if (m.type === 'progress') { errs = 0; deliver(m.job); } });
      es.addEventListener('end', async function () { if (es) es.close(); es = null; try { deliver(await api.job(id)); } catch (e) { /* ignore */ } });
      es.onerror = function () { if (closed) return; errs++; if (es && (es.readyState === 2 || errs > 3)) { es.close(); es = null; poll(); } };
    } else poll();
    return { close: close };
  }

  // ---- tiny DOM toolkit (text goes through textContent / text nodes only) ----
  function h(tag, attrs) {
    var el = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach(function (k) {
      var v = attrs[k];
      if (v == null || v === false) return;
      if (k === 'class') el.className = v;
      else if (k === 'text') el.textContent = v;
      else if (k.slice(0, 2) === 'on' && typeof v === 'function') el.addEventListener(k.slice(2), v);
      else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
      else if (v === true) el.setAttribute(k, '');
      else el.setAttribute(k, v);
    });
    for (var i = 2; i < arguments.length; i++) add(el, arguments[i]);
    return el;
  }
  function add(el, c) {
    if (c == null || c === false) return;
    if (Array.isArray(c)) c.forEach(function (x) { add(el, x); });
    else el.appendChild(typeof c === 'object' ? c : document.createTextNode(String(c)));
  }
  function put(el) { add(el, Array.prototype.slice.call(arguments, 1)); return el; }   // like el.append(), but null/false children are skipped (native append would print "null")
  function bar(cls) { var i = h('i'), lbl = h('span', { class: 'lbl' }), el = h('div', { class: 'bar ' + (cls || '') }, i, lbl); el.set = function (p, t) { i.style.width = L.clampPct(p) + '%'; lbl.textContent = t == null ? '' : t; }; return el; }
  function spinner() { return h('span', { class: 'spin' }); }
  function confirmDlg(text, okText, danger) {
    return new Promise(function (res) {
      var prev = document.activeElement;
      var done = function (v) { m.remove(); if (prev && prev.focus) prev.focus(); res(v); };
      var ok = h('button', { class: 'btn ' + (danger ? 'danger' : 'pri'), onclick: function () { done(true); } }, okText || 'OK');
      var m = h('div', { class: 'modal', role: 'dialog', 'aria-modal': 'true', onkeydown: function (e) { if (e.key === 'Escape') done(false); } },
        h('div', { class: 'box' }, h('p', { text: text }), h('div', { class: 'row' }, h('button', { class: 'btn', onclick: function () { done(false); } }, 'Cancel'), ok)));
      document.body.appendChild(m); ok.focus();
    });
  }
  function kpi(label, cls) { var v = h('div', { class: 'v', text: '–' }), s = h('div', { class: 's' }), el = h('div', { class: 'kpi ' + (cls || '') }, h('div', { class: 'k', text: label }), v, s); el.set = function (val, sub) { v.textContent = val == null ? '–' : val; s.textContent = sub || ''; }; return el; }

  var q = new URLSearchParams(location.search);
  window.TrainUI = {
    L: L, api: api, watchJob: watchJob, h: h, put: put, bar: bar, spinner: spinner, kpi: kpi, confirm: confirmDlg, steps: {},
    // test hooks: ?rec_s=12 shortens the recording (default 30 s), ?countdown=0 skips the 3-2-1
    cfg: { recSeconds: Math.max(3, +q.get('rec_s') || 30), countdown: q.get('countdown') != null ? +q.get('countdown') : 3, fps: 5 },
    S: { objects: [], step: 'objects', oid: null, role: 'train', sel: [], extra: false, down: false, jobs: [], active: null }
  };
})();
