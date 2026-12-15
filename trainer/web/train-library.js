/* "Backgrounds" tab: the background photo library (GET/POST /api/train/library...). Counts, "Fetch photos" (a trainer job,
   one at a time like training), a paged grid of thumbnails to review: click a picture = approve / take back, x = reject
   (deletes the file). Only approved photos are used by dataset builds. train.js dispatches 'yc:library' {open}. */
(function () {
  'use strict';
  var TU = TrainUI, L = TU.L, api = TU.api, h = TU.h;
  var root = document.getElementById('viewLibrary');
  var PER = 60, FILTERS = [['pending', 'Pending'], ['approved', 'Approved'], ['filtered', 'Filtered'], ['all', 'All']];
  var st = { filter: 'pending', page: 0, count: 1000 }, visible = false, dead = true, watch = null, timer = 0, lastJob = null;
  try { Object.assign(st, JSON.parse(localStorage.getItem('yc_library') || '{}')); } catch (e) { /* ignore */ }
  function persist() { try { localStorage.setItem('yc_library', JSON.stringify({ filter: st.filter, count: st.count })); } catch (e) { /* ignore */ } }

  var err, kpis, jobBox, grid, pager, fetchBtn, countIn, info, rejFilt;
  function build() {
    root.textContent = '';
    err = TU.errBox();
    kpis = { approved: TU.kpi('Approved', 'hero'), pending: TU.kpi('Pending'), filtered: TU.kpi('Filtered'), rejected: TU.kpi('Rejected') };
    countIn = h('input', { type: 'number', id: 'libCount', min: '1', max: '3000', value: st.count, 'aria-label': 'Number of photos to fetch' });
    countIn.addEventListener('change', function () { st.count = L.fetchCount(countIn.value); countIn.value = st.count; persist(); });
    fetchBtn = h('button', { class: 'btn pri', id: 'libFetch', onclick: startFetch }, 'Fetch photos');
    jobBox = h('div', { id: 'libJob', hidden: true });
    info = h('span', { class: 'small muted', id: 'libPage' });
    grid = h('div', { class: 'libgrid', id: 'libGrid' });
    rejFilt = h('button', { class: 'btn sm danger', id: 'libRejFilt', hidden: true, onclick: async function () {
      if (!(await TU.confirm('Reject all filtered photos? Their files are deleted.', 'Reject all', true))) return;
      try { await api.libraryRejectFiltered(); refresh(); } catch (e) { err.show(e); }
    } }, 'Reject all filtered');
    var tabs = h('div', { class: 'ctab', role: 'group', 'aria-label': 'Show' }, FILTERS.map(function (f) {
      return h('button', { class: 'btn sm' + (st.filter === f[0] ? ' on' : ''), 'data-f': f[0], 'aria-pressed': String(st.filter === f[0]), onclick: function () { st.filter = f[0]; st.page = 0; persist(); build(); refresh(); } }, f[1]);
    }));
    pager = h('div', { class: 'row' },
      h('button', { class: 'btn sm', id: 'libPrev', onclick: function () { if (st.page > 0) { st.page--; loadPage(); } } }, '‹ Prev'), info,
      h('button', { class: 'btn sm', id: 'libNext', onclick: function () { st.page++; loadPage(); } }, 'Next ›'));
    TU.put(root, h('div', { class: 'tw' },
      h('h2', { text: 'Background photos' }),
      h('p', { class: 'muted small', text: 'Empty everyday photos (Megalith-10m, CC0) used behind pasted objects and as "nothing here" images. Only approved photos are used.' }),
      err,
      h('div', { class: 'card' }, h('div', { class: 'kpis' }, kpis.approved, kpis.pending, kpis.filtered, kpis.rejected),
        h('div', { class: 'row', style: { marginTop: '12px' } }, countIn, fetchBtn), jobBox),
      h('div', { class: 'row sp' }, tabs, h('div', { class: 'row' },
        h('button', { class: 'btn sm', id: 'libApprovePage', onclick: function () { pageAll('approved'); } }, 'Approve all on this page'),
        h('button', { class: 'btn sm danger', id: 'libRejectPage', onclick: function () { pageAll('rejected'); } }, 'Reject all on this page'), rejFilt)),
      grid, pager));
  }

  function setCounts(c) {
    if (!c) return;
    kpis.approved.set(c.approved || 0, '');
    kpis.pending.set(c.pending || 0, c.unchecked ? c.unchecked + ' not checked for people' : '');
    kpis.filtered.set(c.filtered || 0, 'automatic pre-filter');
    kpis.rejected.set(c.rejected || 0, '');
    rejFilt.hidden = !(c.filtered > 0) || st.filter !== 'filtered';
  }

  var shown = [];
  function tile(p) {
    var img = h('img', { src: p.thumb, loading: 'lazy', alt: L.photoInfo(p), title: L.photoInfo(p) + ' · click: ' + (p.state === 'approved' ? 'take approval back' : 'approve') });
    var t = h('div', { class: 'libt ' + p.state, 'data-id': p.id },
      h('button', { class: 'pic', 'aria-label': (p.state === 'approved' ? 'Take approval back: ' : 'Approve: ') + L.photoInfo(p), onclick: function () { review([p.id], L.toggleState(p.state)); } }, img),
      h('div', { class: 'cap' }, h('span', { class: 'small', text: p.state === 'filtered' ? (p.reason || 'filtered') : p.note ? 'not checked' : p.state }),
        h('span', { class: 'acts' },
          p.state !== 'approved' ? h('button', { class: 'btn sm ok', title: 'Approve', 'aria-label': 'Approve', onclick: function () { review([p.id], 'approved'); } }, '✓') : null,
          h('button', { class: 'btn sm danger', title: 'Reject (deletes the photo)', 'aria-label': 'Reject', onclick: function () { review([p.id], 'rejected'); } }, '✕'),
          p.page ? h('a', { class: 'small', href: p.page, target: '_blank', rel: 'noopener noreferrer', title: 'Source photo on Flickr' }, 'src') : null)));
    return t;
  }
  async function loadPage() {
    var r;
    try { r = await api.libraryPhotos(st.filter, st.page, PER); } catch (e) { err.show(e); return; }
    if (dead) return;
    err.clear(); st.page = r.page; shown = r.photos || [];
    grid.textContent = '';
    if (!shown.length) TU.put(grid, h('p', { class: 'muted', text: st.filter === 'pending' ? 'Nothing to review. Fetch photos to add some.' : 'No photos here.' }));
    shown.forEach(function (p) { TU.put(grid, tile(p)); });
    info.textContent = L.pageText(r);
    document.getElementById('libPrev').disabled = r.page <= 0; document.getElementById('libNext').disabled = r.page >= r.pages - 1;
  }
  async function review(ids, state) {
    if (!ids.length) return;
    try { var r = await api.libraryReview(ids, state); setCounts(r.counts); if (r.skipped && r.skipped.length) TU.toast(r.skipped.length + ' rejected photo(s) cannot be restored.'); }
    catch (e) { err.show(e); }
    loadPage();
  }
  async function pageAll(state) {
    var ids = shown.filter(function (p) { return p.state !== state && p.state !== 'rejected'; }).map(function (p) { return p.id; });
    if (!ids.length) return;
    if (state === 'rejected' && !(await TU.confirm('Reject ' + ids.length + ' photos on this page? Their files are deleted.', 'Reject', true))) return;
    review(ids, state);
  }

  // ---- fetch job ----
  function showJob(j) {
    var running = j && L.isActive(j.state);
    fetchBtn.disabled = !!running || !!(TU.S.active && TU.S.active.type !== 'library' && L.isActive(TU.S.active.state));
    fetchBtn.title = fetchBtn.disabled && !running ? 'Another job is running' : '';
    if (!j) { jobBox.hidden = true; return; }
    jobBox.hidden = false; jobBox.textContent = '';
    var p = j.progress || {};
    if (running) {
      var bar = TU.bar('big'); bar.set(p.total ? 100 * p.done / p.total : 0, p.total ? p.done + ' / ' + p.total : '');
      TU.put(jobBox, h('div', { style: { marginTop: '12px' } }, bar, h('div', { class: 'row sp' }, h('span', { class: 'small muted', text: (p.phase || j.phase || '') + ' · ' + L.fmtEta(p.eta_s) }),
        h('button', { class: 'btn sm danger', id: 'libCancel', onclick: async function () { try { await api.cancel(j.id); } catch (e) { err.show(e); } } }, 'Cancel'))));
    } else if (j.state === 'done') {
      TU.put(jobBox, h('p', { class: 'ok-note small', style: { marginTop: '12px' }, text: L.fetchResultText(j.result) }));
    } else {
      TU.put(jobBox, h('p', { class: 'err small', style: { marginTop: '12px' }, text: 'Fetch ' + j.state + (j.error ? ': ' + j.error : '') }));
    }
  }
  function watchFetch(id) {
    if (watch) watch.close();
    var wasActive = true;
    watch = TU.watchJob(id, function (j) {
      if (!j || dead) return;
      lastJob = j; showJob(j);
      if (!L.isActive(j.state) && wasActive) { wasActive = false; watch.close(); watch = null; refresh(); }
      else if (L.isActive(j.state) && j.progress && j.progress.done) { throttledRefresh(); }
    });
  }
  var lastRefresh = 0;
  function throttledRefresh() { var now = Date.now(); if (now - lastRefresh > 8000) { lastRefresh = now; refresh(); } }
  async function startFetch() {
    st.count = L.fetchCount(countIn.value); countIn.value = st.count; persist();
    try { var j = await api.libraryFetch(st.count); lastJob = j; showJob(j); watchFetch(j.id); } catch (e) { err.show(e); }
  }

  async function refresh() {
    try {
      var s = await api.library(); if (dead) return;
      setCounts(s.counts);
      if (s.active_job && !watch) watchFetch(s.active_job);
      else if (!s.active_job && !watch) showJob(lastJob && lastJob.type === 'library' ? lastJob : null);
    } catch (e) { if (!dead) err.show(e); }
    loadPage();
  }
  async function open() {
    dead = false; build();
    try { var r = await api.jobs('library', 1); if (!lastJob && r.jobs && r.jobs[0]) lastJob = await api.job(r.jobs[0].id); } catch (e) { /* ignore */ }
    refresh();
    clearInterval(timer); timer = setInterval(function () { if (!document.hidden && !watch) { api.library().then(function (s) { if (!dead) { setCounts(s.counts); if (s.active_job) watchFetch(s.active_job); else showJob(lastJob); } }).catch(function () {}); } }, 10000);
  }
  function close() { dead = true; clearInterval(timer); if (watch) watch.close(); watch = null; }
  window.addEventListener('yc:library', function (ev) {
    var o = !!(ev.detail && ev.detail.open);
    if (o === visible) return;
    visible = o;
    if (o) open(); else close();
  });
})();
