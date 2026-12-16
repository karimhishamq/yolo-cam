/* Train tab: TRAIN step (settings, benchmark, estimate, dataset build, live dashboard) and RESULTS step (models, export,
   publish to the update server + Published / Customers admin sections) */
(function () {
  'use strict';
  var TU = TrainUI, L = TU.L, api = TU.api, h = TU.h, S = TU.S, TC = window.TrainCharts;
  var DEF = { name: '', imgsz: 480, epochs: 60, batch: 8, patience: 15, freeze: 10, base: 'yolo26n-seg.pt', time_hours: '', workers: 2, copy: 3, bgfrac: 0.1, flip: true, hsv: true, smin: 0.6, smax: 1.4, rot: 15, realistic: true, shadow: 0.35, libbg: true, libshare: 0.5, testsplit: true };
  function loadSet() { try { return Object.assign({}, DEF, JSON.parse(localStorage.getItem('yc_settings') || '{}')); } catch (e) { return Object.assign({}, DEF); } }
  function saveSet(s) { try { localStorage.setItem('yc_settings', JSON.stringify(s)); } catch (e) { /* ignore */ } }
  var STATE_PILL = { queued: 'info', preparing: 'info', training: 'info', exporting: 'info', done: 'ok', failed: 'bad', cancelled: 'warn', interrupted: 'warn' };
  var f2 = function (v, d) { return v == null || !isFinite(v) ? '–' : (+v).toFixed(d == null ? 3 : d); };

  function augOf(s) {
    return { copy_paste_per_image: +s.copy, bg_only_fraction: +s.bgfrac, flip: !!s.flip, hsv: !!s.hsv, scale_range: [+s.smin, +s.smax], rotate_deg: +s.rot,
      realistic_paste: s.realistic !== false, shadow_prob: s.shadow === '' || s.shadow == null || !isFinite(+s.shadow) ? 0.35 : +s.shadow,
      library_bg: s.libbg !== false, library_bg_share: s.libshare === '' || s.libshare == null || !isFinite(+s.libshare) ? 0.5 : +s.libshare };
  }

  // ====================== TRAIN step ======================
  TU.steps.train = { render: function (root) {
    var cleanups = [], dead = false;
    var jobId = null, mode = 'setup';
    var act = S.active;
    if (act && act.type === 'dataset') mode = 'build', jobId = act.id;
    else if (act && act.type === 'train') mode = 'dash', jobId = act.id;
    else if (S.pending && S.pending.buildJobId) mode = 'build', jobId = S.pending.buildJobId;
    else if (S.jobId) mode = 'dash', jobId = S.jobId;
    var body = h('div'); TU.put(root, body);
    var fn = mode === 'build' ? buildView : mode === 'dash' ? dashView : setupView;
    var c = fn(body, jobId); if (c) cleanups.push(c);
    return function () { dead = true; cleanups.forEach(function (x) { try { x(); } catch (e) { /* ignore */ } }); };
  } };

  // ---------- setup ----------
  function setupView(root) {
    var set = loadSet(), err = TU.errBox(), dead = false, est = null, estT = 0, benchWatch = null, ready = S.objects.filter(L.isReady);
    S.sel = (S.sel || []).filter(function (id) { return ready.some(function (o) { return o.id === id; }); });
    if (!S.sel.length && ready.length === 1) S.sel = [ready[0].id];
    var objsSel = function () { return S.objects.filter(function (o) { return S.sel.indexOf(o.id) >= 0; }); };
    var fld = {}, advBox = h('details', { id: 'advanced' });
    function field(key, label, type, attrs, adv) {
      var inp = type === 'select' ? h('select', { id: 'f_' + key }, attrs.options.map(function (o) { return h('option', { value: o[0], selected: String(o[0]) === String(set[key]) }, o[1]); })) : h('input', Object.assign({ id: 'f_' + key, type: type, value: type === 'checkbox' ? null : set[key], checked: type === 'checkbox' ? !!set[key] : null }, attrs || {}));
      var ev = type === 'checkbox' || type === 'select' ? 'change' : 'input';
      inp.addEventListener(ev, function () { set[key] = type === 'checkbox' ? inp.checked : (type === 'number' ? (inp.value === '' ? '' : +inp.value) : inp.value); saveSet(set); refreshEst(); });
      fld[key] = inp; return h('label', { class: 'field' }, label, inp);
    }
    var objCard = h('div', { class: 'card', id: 'objPick' });
    function drawObjs() {
      objCard.textContent = ''; TU.put(objCard, h('h3', { text: 'Objects to teach' }));
      if (!ready.length) { TU.put(objCard, h('p', { class: 'muted', text: 'No usable object yet. Objects arrive from customers (Objects page, "Check for new objects").' }), h('button', { class: 'btn', onclick: function () { TU.go('objects'); } }, 'Go to objects')); return; }
      TU.put(objCard, h('div', { class: 'row' }, ready.map(function (o) {
        var cb = h('input', { type: 'checkbox', checked: S.sel.indexOf(o.id) >= 0, onchange: function () { S.sel = S.sel.filter(function (x) { return x !== o.id; }); if (cb.checked) S.sel.push(o.id); TU.persist(); nameDefault(); refreshEst(); drawWarn(); } });
        return h('label', { class: 'row' }, cb, h('b', { text: L.objectLabel(o) }), h('span', { class: 'small muted', text: L.objectStatus(o).text }));
      })));
    }
    function nameDefault() { if (!set.name || set.__auto) { set.name = objsSel().map(function (o) { return o.name; }).join('+').slice(0, 40); set.__auto = true; if (fld.name) fld.name.value = set.name; } }
    var estCard = h('div', { class: 'card', id: 'estCard' }), warnBox = h('div'), benchBox = h('div', { class: 'card', id: 'benchCard' });
    function drawWarn() {
      warnBox.textContent = ''; var ws = L.classWarnings(objsSel()); if (!objsSel().length) return;
      TU.put(warnBox, h('ul', { class: 'small', style: { margin: '0', paddingLeft: '18px' } }, ws.map(function (x) { return h('li', { text: x }); })));
    }
    function perClassTable() {
      var os = objsSel(); if (!os.length) return null;
      return h('table', { class: 't' }, h('thead', null, h('tr', null, ['Class', 'Train frames', 'Validation frames'].map(function (x) { return h('th', { text: x }); }))),
        h('tbody', null, os.map(function (o) { var t = L.trainSession(o), v = L.valSession(o); return h('tr', null, h('td', { text: L.objectLabel(o) }), h('td', { text: t ? (t.accepted || 0) + (t.auto || 0) : 0 }), h('td', { text: v ? (v.accepted || 0) + (v.auto || 0) : 'none (time-block fallback)' })); })));
    }
    async function loadEst() {
      var os = objsSel(); if (!os.length) { estCard.textContent = ''; TU.put(estCard, h('p', { class: 'muted', text: 'Pick an object to see the estimate.' })); return; }
      var imgs = Math.max(1, L.approxTrainImages(os, augOf(set))), vi = L.approxValImages(os);
      try { est = await api.estimate({ images: imgs, epochs: set.epochs || 1, imgsz: set.imgsz, batch: set.batch, val_images: vi || undefined }); } catch (e) { est = null; estCard.textContent = ''; TU.put(estCard, h('p', { class: 'err', text: e.message })); return; }
      if (dead) return;
      var v = L.estimateView(est, []);
      estCard.textContent = '';
      TU.put(estCard, h('div', { class: 'row sp' }, h('h3', { text: 'Before you start' }), h('span', { class: 'pill ' + (v.measured ? 'ok' : 'warn'), id: 'estBadge', text: v.badge })),
        h('div', { class: 'kpis' }, h('div', { class: 'kpi hero' }, h('div', { class: 'k', text: 'Expected training time' }), h('div', { class: 'v', id: 'estMin', text: v.text }), h('div', { class: 's', text: 'up to ' + (set.epochs || 0) + ' epochs (early stop may finish sooner)' })),
          h('div', { class: 'kpi' }, h('div', { class: 'k', text: 'Per epoch' }), h('div', { class: 'v', text: v.secPerEpoch ? Math.round(v.secPerEpoch) + ' s' : '–' }), h('div', { class: 's', text: (v.itersPerEpoch || '–') + ' iterations' })),
          h('div', { class: 'kpi' }, h('div', { class: 'k', text: 'Images (approx.)' }), h('div', { class: 'v', text: imgs + ' train' }), h('div', { class: 's', text: (vi ? vi : 'time-block') + ' validation' })),
          h('div', { class: 'kpi' }, h('div', { class: 'k', text: 'Memory' }), h('div', { class: 'v', text: v.memOk ? 'OK' : 'Too low' }), h('div', { class: 's', text: v.memText }))),
        v.warnings.length ? h('ul', { class: 'small', style: { paddingLeft: '18px' } }, v.warnings.map(function (x) { return h('li', { text: x }); })) : null, perClassTable());
    }
    function refreshEst() { clearTimeout(estT); estT = setTimeout(loadEst, 350); }

    // benchmark
    var full = h('input', { type: 'checkbox', id: 'benchFull' });
    function drawBench(job) {
      benchBox.textContent = ''; var p = job && job.progress || {}, rows = p.bench || (job && job.result && job.result.rows) || [];
      var running = job && L.isActive(job.state);
      var btn = h('button', { class: 'btn', id: 'benchBtn', disabled: running || (S.active && L.isActive(S.active.state)), onclick: runBench }, 'Benchmark my machine');
      TU.put(benchBox, h('div', { class: 'row sp' }, h('div', null, h('h3', { text: 'Benchmark' }), h('p', { class: 'muted small', text: 'Measures how fast this computer trains, so the estimate is accurate. About 1.5 minutes per setting.' })), h('div', { class: 'row' }, h('label', { class: 'row small' }, full, 'full (6 settings, ~9 min)'), btn)));
      if (running) { var b = TU.bar(); b.set(p.pct_total != null ? p.pct_total : (p.total ? p.done / p.total * 100 : 0), (p.phase || 'starting') + ''); TU.put(benchBox, b); }
      if (job && job.state === 'failed') TU.put(benchBox, h('p', { class: 'err', text: 'Benchmark failed: ' + (job.error || 'unknown') }));
      if (rows.length) TU.put(benchBox, h('table', { class: 't', id: 'benchTbl' }, h('thead', null, h('tr', null, ['imgsz', 'batch', 'sec / iteration', 'peak memory'].map(function (x) { return h('th', { text: x }); }))),
        h('tbody', null, rows.filter(function (r) { return !r.error; }).map(function (r) { return h('tr', null, h('td', { text: r.imgsz }), h('td', { text: r.batch }), h('td', { text: f2(r.sec_per_iter, 2) }), h('td', { text: r.peak_cgroup_mb ? Math.round(r.peak_cgroup_mb) + ' MB' : (r.peak_rss_mb ? Math.round(r.peak_rss_mb) + ' MB' : '–') })); }))));
    }
    async function runBench() {
      err.clear();
      try { var body = full.checked ? { imgsz_list: [640, 480, 416], batch: [4, 8], images: 32 } : { imgsz_list: [+set.imgsz], batch: [+set.batch], images: 32 }; var j = await api.benchmark(body); S.active = j; watchBench(j.id); drawBench(j); } catch (e) { err.show(e); }
    }
    function watchBench(id) {
      if (benchWatch) benchWatch.close();
      benchWatch = TU.watchJob(id, function (j) { if (!j || dead) return; if (!L.isActive(j.state) && S.active && S.active.id === j.id) S.active = null; drawBench(j); if (!L.isActive(j.state)) { benchWatch.close(); loadEst(); } });
    }

    // start
    var startBtn = h('button', { class: 'btn pri big', id: 'startTrain', onclick: start }, 'Build dataset & start training');
    async function start() {
      err.clear(); var os = objsSel();
      if (!os.length) { err.show('Pick at least one object.'); return; }
      if (!set.name || !String(set.name).trim()) { err.show('Give the model a name.'); return; }
      if (S.active && L.isActive(S.active.state)) { err.show('Another job is running (' + S.active.type + '). Wait for it to finish first.'); return; }
      var allVal = os.every(function (o) { var v = L.valSession(o); return v && (v.accepted || 0) + (v.auto || 0) > 0; });
      startBtn.disabled = true;
      try {
        var j = await api.build({ object_ids: os.map(function (o) { return o.id; }), name: String(set.name).trim().slice(0, 60), imgsz_hint: +set.imgsz, augmentation: augOf(set), val_policy: allVal ? 'val_sessions' : 'time_blocks', test_split: set.testsplit !== false });
        S.pending = { buildJobId: j.id, set: Object.assign({}, set), force: false }; S.active = j; TU.persist(); TU.go('train');
      } catch (e) { err.show(e); startBtn.disabled = false; }
    }

    var prof = h('div', { class: 'card' }, h('h3', { text: 'Training settings' }),
      h('div', { class: 'fields' }, field('name', 'Model name', 'text', { maxlength: '40' }),
        field('imgsz', 'Image size', 'select', { options: [[416, '416 (fastest)'], [480, '480 (recommended)'], [640, '640 (most detail)']] }),
        field('epochs', 'Epochs (max)', 'number', { min: '1', max: '300' }), field('batch', 'Batch size', 'number', { min: '1', max: '32' }),
        field('patience', 'Early-stop patience', 'number', { min: '0', max: '100' }), field('freeze', 'Frozen layers', 'number', { min: '0', max: '23' })));
    TU.put(advBox, h('summary', { text: 'Advanced' }), h('div', { class: 'fields' },
      field('base', 'Base model', 'select', { options: [['yolo26n-seg.pt', 'nano (fast)'], ['yolo26s-seg.pt', 'small (slower, more accurate)']] }),
      field('time_hours', 'Time limit (hours, optional)', 'number', { min: '0.05', max: '24', step: '0.05', placeholder: 'none' }), field('workers', 'Data workers', 'number', { min: '0', max: '8' }),
      field('copy', 'Copy-paste per image', 'number', { min: '0', max: '10' }), field('bgfrac', 'Background-only fraction', 'number', { min: '0', max: '0.5', step: '0.05' }),
      field('smin', 'Scale min', 'number', { min: '0.2', max: '1', step: '0.1' }), field('smax', 'Scale max', 'number', { min: '1', max: '3', step: '0.1' }), field('rot', 'Rotate (deg)', 'number', { min: '0', max: '90' }),
      field('flip', 'Flips', 'checkbox'), field('hsv', 'Colour jitter', 'checkbox'),
      field('realistic', 'Realistic pasting', 'checkbox'), field('shadow', 'Shadow probability', 'number', { min: '0', max: '1', step: '0.05' }),
      field('libbg', 'Library backgrounds', 'checkbox'), field('libshare', 'Library share', 'number', { min: '0', max: '1', step: '0.05' }),
      field('testsplit', 'Held-out test set', 'checkbox')));
    TU.put(prof, advBox);
    if (!set.name) { set.__auto = true; } nameDefault();
    fld.name && fld.name.addEventListener('input', function () { set.__auto = false; });
    TU.put(root, h('div', { class: 'row sp' }, h('div', null, h('h2', { text: 'Train the model' }), h('p', { class: 'muted', text: 'Builds a training set from the frames the customers labelled (with extra augmented copies) and trains a small model on this computer. No cloud.' }))), err,
      h('div', { class: 'card warn small' }, h('b', { text: 'Shared CPU: ' }), 'training uses most of the processor; a detector on the same machine runs about 50% slower while it trains (measured). Training is safe to leave running - progress shows in the header.'),
      objCard, prof, benchBox, estCard, h('div', { class: 'card' }, h('h3', { text: 'Heads-up about your data' }), warnBox), h('div', { class: 'row' }, startBtn, h('button', { class: 'btn', onclick: function () { TU.go('results'); } }, 'My trained models')));
    drawObjs(); drawWarn(); drawBench(null); loadEst();
    // benchmark job already running / last one
    api.jobs('benchmark', 1).then(function (r) { var j = r.jobs[0]; if (!j || dead) return; api.job(j.id).then(function (full) { if (dead) return; drawBench(full); if (L.isActive(full.state)) watchBench(full.id); }); }).catch(function () {});
    return function () { dead = true; clearTimeout(estT); if (benchWatch) benchWatch.close(); };
  }

  // ---------- dataset build ----------
  function buildView(root, jobId) {
    var err = TU.errBox(), dead = false, watch = null, bar = TU.bar('big'), txt = h('p', { class: 'muted', id: 'buildTxt', text: 'Starting…' }), card = h('div', { class: 'card' });
    TU.put(card, h('h3', null, TU.spinner(), 'Building the training set'), bar, txt, h('p', { class: 'small muted', text: 'Cutting the labelled objects out of the frames and pasting it on many backgrounds (with flips, colour and size changes).' }));
    TU.put(root, h('h2', { text: 'Preparing training data' }), err, card);
    var fin = false;
    watch = TU.watchJob(jobId, function (j) {
      if (!j || dead || fin) return;
      var p = j.progress || {};
      if (L.isActive(j.state)) { bar.set(p.pct_total, (p.done != null ? p.done + ' / ' + p.total : L.fmtPct(p.pct_total))); txt.textContent = (p.phase || j.phase || '') + ' · ' + L.fmtEta(p.eta_s); return; }
      fin = true; watch.close();
      if (j.state !== 'done') { S.pending = null; TU.persist(); card.textContent = ''; TU.put(card, h('div', { class: 'err', text: 'Dataset build ' + j.state + (j.error ? ': ' + j.error : '') }), h('button', { class: 'btn', onclick: function () { TU.go('train'); } }, 'Back to settings')); return; }
      launch(j.result || {});
    });
    async function launch(res) {
      bar.set(100, 'dataset ready'); var pend = S.pending || {}, set = pend.set || loadSet();
      txt.textContent = 'Dataset ready (' + res.train_images + ' train / ' + res.val_images + ' validation' + (res.test_images ? ' / ' + res.test_images + ' test' : '') + ' images' + (res.library_photos_used ? ', ' + res.library_photos_used + ' library photos' : '') + '). Starting training…';
      try {
        var tj = await api.startTrain({ type: 'train', dataset_id: res.dataset_id, name: String(set.name).slice(0, 60), imgsz: +set.imgsz, epochs: +set.epochs, batch: +set.batch, freeze: +set.freeze, patience: +set.patience, time_hours: set.time_hours === '' || set.time_hours == null ? null : +set.time_hours, workers: +set.workers, base: set.base, force: !!pend.force });
        S.pending = null; S.jobId = tj.id; S.active = tj; TU.persist(); TU.go('train');
      } catch (e) {
        card.textContent = '';
        var rep = e.body && e.body.report;
        TU.put(card, h('div', { class: 'err', text: e.message }), rep && rep.errors ? h('ul', { class: 'small' }, rep.errors.map(function (x) { return h('li', { text: x }); })) : null,
          h('div', { class: 'row' }, e.status === 409 && e.body && e.body.preflight && !e.body.active_job ? h('button', { class: 'btn danger', onclick: function () { S.pending = Object.assign({}, S.pending, { force: true }); launch(res); } }, 'Start anyway (risk of running out of memory)') : null,
            h('button', { class: 'btn', onclick: function () { S.pending = null; TU.go('train'); } }, 'Back to settings')));
      }
    }
    return function () { dead = true; if (watch) watch.close(); };
  }

  // ---------- live dashboard ----------
  function dashView(root, jobId) {
    var dead = false, watch = null, err = TU.errBox(), est = null, estAsked = false, lastHist = -1, lastJob = null, auto = 0;
    var hero = TU.bar('big'), pill = h('span', { class: 'pill info', id: 'dState', text: '…' }), phaseTxt = h('span', { class: 'muted', id: 'dPhase', text: '' });
    var k = {
      eta: TU.kpi('Time left', 'hero'), elapsed: TU.kpi('Elapsed'), epoch: TU.kpi('Epoch'), ips: TU.kpi('Speed'), spe: TU.kpi('Seconds / epoch'),
      loss: TU.kpi('Train loss'), vloss: TU.kpi('Validation loss'), map50m: TU.kpi('mAP50 (mask)'), map5095m: TU.kpi('mAP50-95 (mask)'), map50b: TU.kpi('mAP50 (box)'), map5095b: TU.kpi('mAP50-95 (box)'),
      best: TU.kpi('Best epoch'), lr: TU.kpi('Learning rate'), mem: TU.kpi('Memory'), stop: TU.kpi('Early stop'), tl: TU.kpi('Time limit')
    };
    var batchBar = TU.bar('mini'), cvLoss = h('canvas', { id: 'chLoss', 'aria-label': 'Loss per epoch' }), cvMap = h('canvas', { id: 'chMap', 'aria-label': 'mAP per epoch' });
    var gauge = h('div', { class: 'gauge' }, h('b'), h('i', { style: { left: '50%' } })), gtxt = h('p', { class: 'small', id: 'dGauge', text: 'waiting for the first epoch…' });
    var log = h('pre', { class: 'log', id: 'dLog' }), actions = h('div', { class: 'row', id: 'dActions' }), done = h('div');
    var cancelBtn = h('button', { class: 'btn danger', id: 'cancelBtn', onclick: async function () { if (await TU.confirm('Stop this training? You can resume it later from the last saved epoch.', 'Cancel training', true)) { try { await api.cancel(jobId); } catch (e) { err.show(e); } } } }, 'Cancel training');
    var resumeBtn = h('button', { class: 'btn pri', id: 'resumeBtn', hidden: true, onclick: async function () { try { var j = await api.resume(jobId); S.jobId = j.id; S.active = j; TU.persist(); TU.go('train'); } catch (e) { err.show(e); } } }, 'Resume training');
    var newBtn = h('button', { class: 'btn', id: 'newTrain', hidden: true, onclick: function () { S.jobId = null; TU.go('train'); } }, 'Set up another training');
    var resBtn = h('button', { class: 'btn pri', id: 'seeResults', hidden: true, onclick: function () { goResults(lastJob); } }, 'See the results');
    TU.put(actions, cancelBtn, resumeBtn, resBtn, newBtn);
    var cpuWarn = h('div', { class: 'card warn small', id: 'cpuWarn' }, h('b', { text: 'Shared CPU: ' }), 'while training runs, a detector on the same machine is about 50% slower (measured). You can leave this page - progress stays in the header.');
    var charts = h('div', { class: 'charts' }, h('div', null, cvLoss, TC.legend([{ name: 'train box', color: '#2f7df6' }, { name: 'train seg', color: '#e5483a' }, { name: 'train cls', color: '#8a56d8' }, { name: 'val box', color: '#2f7df6', dash: 1 }, { name: 'val seg', color: '#e5483a', dash: 1 }])),
      h('div', null, cvMap, TC.legend([{ name: 'mask mAP50', color: '#1a9b4b' }, { name: 'mask mAP50-95', color: '#7fc98f' }, { name: 'box mAP50', color: '#e08a00' }, { name: 'box mAP50-95', color: '#f2c26b' }])));
    TU.put(root, h('div', { class: 'row sp' }, h('h2', { id: 'dTitle', text: 'Training' }), h('div', { class: 'row' }, pill, phaseTxt)), err, cpuWarn,
      h('div', { class: 'card' }, hero, h('div', { class: 'row sp', style: { margin: '8px 0 12px' } }, h('div', { class: 'small muted', text: 'Overall progress' }), actions),
        h('div', { class: 'kpis' }, k.eta, k.elapsed, k.epoch, k.ips, k.spe), h('div', { style: { margin: '8px 0 0' } }, h('div', { class: 'small muted', text: 'Current epoch' }), batchBar)),
      h('div', { class: 'card' }, h('h3', { text: 'Quality so far' }), h('div', { class: 'kpis' }, k.map50m, k.map5095m, k.map50b, k.map5095b, k.loss, k.vloss)), h('div', { class: 'card' }, charts),
      h('div', { class: 'card' }, h('h3', { text: 'Speed check' }), gauge, gtxt, h('div', { class: 'kpis' }, k.best, k.lr, k.mem, k.stop, k.tl)),
      h('details', { class: 'card' }, h('summary', { text: 'Log (last lines)' }), log), done);
    function drawCharts(j) {
      var hist = (j.progress && j.progress.history) || [], s = L.chartSeries(hist), be = j.progress && j.progress.best && j.progress.best.epoch;
      TC.draw(cvLoss, { title: 'Loss per epoch', x: s.epochs, bestX: be, series: [{ color: '#2f7df6', data: s.loss.box }, { color: '#e5483a', data: s.loss.seg }, { color: '#8a56d8', data: s.loss.cls }, { color: '#2f7df6', dash: [5, 4], data: s.valLoss.box }, { color: '#e5483a', dash: [5, 4], data: s.valLoss.seg }] });
      TC.draw(cvMap, { title: 'mAP per epoch (higher is better)', x: s.epochs, bestX: be, yMax: 1, series: [{ color: '#1a9b4b', data: s.map.mask50 }, { color: '#7fc98f', data: s.map.mask }, { color: '#e08a00', data: s.map.box50 }, { color: '#f2c26b', data: s.map.box }] });
    }
    function update(j) {
      lastJob = j; var p = j.progress || {}, m = p.metrics || {}, loss = p.loss || {}, vl = p.val_loss || {}, active = L.isActive(j.state);
      document.getElementById('dTitle').textContent = 'Training: ' + (j.params && j.params.name || '');
      pill.textContent = j.state; pill.className = 'pill ' + (STATE_PILL[j.state] || ''); phaseTxt.textContent = (p.phase || j.phase || '');
      hero.set(p.pct_total, L.fmtPct(p.pct_total));
      k.eta.set(active ? L.fmtDur(p.eta_s) : (j.state === 'done' ? 'done' : '–'), j.state === 'training' ? 'estimated remaining' : j.phase || ''); k.elapsed.set(L.fmtDur(p.elapsed_s));
      k.epoch.set((p.epoch || 0) + ' / ' + (p.epochs_total || '?'), p.batches_total ? 'batch ' + (p.batch || 0) + ' / ' + p.batches_total : ''); batchBar.set(p.batches_total ? (p.batch || 0) / p.batches_total * 100 : 0, '');
      k.ips.set(p.it_per_s != null ? f2(p.it_per_s, 2) + ' it/s' : '–'); k.spe.set(p.sec_per_epoch != null ? Math.round(p.sec_per_epoch) + ' s' : '–');
      var ls = ['box', 'seg', 'cls', 'dfl'].filter(function (x) { return loss[x] != null; }); k.loss.set(ls.length ? f2(loss[ls[0]], 2) : '–', ls.map(function (x) { return x + ' ' + f2(loss[x], 2); }).join(' · '));
      var vs = ['box', 'seg', 'cls', 'dfl'].filter(function (x) { return vl[x] != null; }); k.vloss.set(vs.length ? f2(vl[vs[0]], 2) : '–', vs.map(function (x) { return x + ' ' + f2(vl[x], 2); }).join(' · '));
      k.map50m.set(f2(m.mAP50_mask)); k.map5095m.set(f2(m.mAP50_95_mask)); k.map50b.set(f2(m.mAP50_box)); k.map5095b.set(f2(m.mAP50_95_box));
      k.best.set(p.best && p.best.epoch ? 'epoch ' + p.best.epoch : '–', p.best && p.best.fitness != null ? 'fitness ' + f2(p.best.fitness, 3) : ''); k.lr.set(p.lr != null ? (+p.lr).toExponential(1) : '–');
      k.mem.set(p.rss_mb != null ? Math.round(p.rss_mb) + ' MB' : '–', p.peak_cgroup_mb ? 'peak ' + Math.round(p.peak_cgroup_mb) + ' MB (limit 4096)' : '');
      var es = p.early_stop || {}; k.stop.set(es.stopped ? 'stopped' : (es.patience ? (es.epochs_without_improvement || 0) + ' / ' + es.patience : 'off'), es.stopped ? (es.reason || 'no more improvement') : (es.patience ? 'epochs without improvement' : ''));
      k.tl.set(p.time_limit ? L.fmtDur(p.time_limit.remaining_s) : 'none', p.time_limit ? 'of ' + p.time_limit.hours + ' h' : 'training runs for all epochs unless it stops early');
      log.textContent = (j.log_tail || []).join('\n'); 
      var nh = (p.history || []).length; if (nh !== lastHist) { lastHist = nh; drawCharts(j); }
      if (!estAsked && j.params && p.train_images) { estAsked = true; api.estimate({ images: p.train_images, epochs: j.params.epochs, imgsz: j.params.imgsz, batch: j.params.batch, val_images: p.val_images || undefined }).then(function (e) { est = e; if (lastJob) gaugeUpd(lastJob); }).catch(function () {}); }
      gaugeUpd(j);
      cancelBtn.hidden = !active; cpuWarn.hidden = !active;
      var canResume = !active && j.state !== 'done' && j.resumable; resumeBtn.hidden = !canResume;
      resBtn.hidden = j.state !== 'done'; newBtn.hidden = active;
      done.textContent = '';
      if (j.state === 'done') {
        TU.put(done, h('div', { class: 'card good', id: 'doneCard' }, h('b', { text: 'Training finished. ' }), 'The model is saved. Next: check the results and export it for a detector.'));
        if (!auto) auto = setTimeout(function () { if (!dead) goResults(j); }, 4000);
      } else if (!active) TU.put(done, h('div', { class: 'card warn' }, h('b', { text: 'Training ' + j.state + '. ' }), j.error ? String(j.error) + ' ' : '', canResume ? 'Press "Resume training" to continue from the last saved epoch.' : ''));
    }
    function gaugeUpd(j) {
      var p = j.progress || {}, sv = L.speedVsEstimate(p.sec_per_epoch, est && est.sec_per_epoch);
      var pos = sv.pct == null ? 50 : 50 + Math.max(-45, Math.min(45, sv.pct)); gauge.querySelector('i').style.left = pos + '%';
      gtxt.textContent = sv.text + (est && est.sec_per_epoch ? ' (estimate ' + Math.round(est.sec_per_epoch) + ' s/epoch' + (est.measured ? ', measured benchmark' : ', default') + '; live ' + (p.sec_per_epoch ? Math.round(p.sec_per_epoch) : '–') + ' s/epoch)' : '');
      gtxt.style.color = sv.tone === 'warn' ? '#8a5a00' : '';
    }
    function goResults(j) { if (j && j.model_id) { S.resultModel = j.model_id; } S.jobId = null; TU.go('results', { resultModel: j && j.model_id }); }
    watch = TU.watchJob(jobId, function (j, e) {
      if (dead) return;
      if (e) { if (e.status === 404) { S.jobId = null; TU.persist(); err.show('That training job no longer exists.'); } else err.show(e); return; }
      err.clear(); update(j);
    });
    var onResize = function () { if (lastJob) drawCharts(lastJob); }; window.addEventListener('resize', onResize);
    return function () { dead = true; clearTimeout(auto); if (watch) watch.close(); window.removeEventListener('resize', onResize); };
  }

  // ====================== RESULTS step ======================
  var MET = [['mAP50_mask', 'mAP50 (mask)'], ['mAP50_95_mask', 'mAP50-95 (mask)'], ['mAP50_box', 'mAP50 (box)'], ['mAP50_95_box', 'mAP50-95 (box)'], ['precision_mask', 'Precision (mask)'], ['recall_mask', 'Recall (mask)'], ['precision_box', 'Precision (box)'], ['recall_box', 'Recall (box)']];
  function metricVal(m, key) { if (!m) return null; if (m[key] != null) return m[key]; var alt = { mAP50_mask: ['metrics/mAP50(M)'], mAP50_95_mask: ['metrics/mAP50-95(M)'], mAP50_box: ['metrics/mAP50(B)'], mAP50_95_box: ['metrics/mAP50-95(B)'], precision_mask: ['metrics/precision(M)'], recall_mask: ['metrics/recall(M)'], precision_box: ['metrics/precision(B)'], recall_box: ['metrics/recall(B)'] }[key] || []; for (var i = 0; i < alt.length; i++) if (m[alt[i]] != null) return m[alt[i]]; return null; }
  // ---- publish to the update server (company admin side; detectors poll the server, customers decide to install) ----
  function publishDlg(m, known) {
    return new Promise(function (res) {
      var prev = document.activeElement;
      var key = h('input', { id: 'pubKey', value: L.modelKey(m.name), maxlength: '40', spellcheck: 'false' });
      var notes = h('textarea', { id: 'pubNotes', maxlength: '500', rows: '3', placeholder: 'What changed - customers see this next to "Update now"' });
      // prefilled with the customer(s) whose objects trained this model (from the dataset); still editable, empty = all
      var cust = h('input', { id: 'pubCustomers', placeholder: 'empty = all customers', value: (m.customers || []).join(', ') });
      var e = h('div', { class: 'err', hidden: true });
      var go = h('button', { class: 'btn pri', id: 'pubGo' }, 'Publish');
      var done = function (v) { box.remove(); if (prev && prev.focus) prev.focus(); res(v); };
      go.onclick = async function () {
        var k = key.value.trim();
        if (!L.validKey(k)) { e.textContent = 'Key: 1-40 characters a-z, 0-9 and "-" (starting with a letter or digit).'; e.hidden = false; return; }
        go.disabled = true; TU.put(go, TU.spinner());
        try { done(await api.publish(m.id, { key: k, notes: notes.value.trim(), customers: L.parseCustomers(cust.value) })); }
        catch (x) { e.textContent = x.message; e.hidden = false; go.disabled = false; go.textContent = 'Publish'; }
      };
      var box = h('div', { class: 'modal', role: 'dialog', 'aria-modal': 'true', onkeydown: function (ev) { if (ev.key === 'Escape') done(null); } },
        h('div', { class: 'box' }, h('h3', { text: 'Publish "' + m.name + '" to customers' }),
          h('p', { class: 'small muted', text: 'Uploads the same package as Export to the update server. Detectors see it at their next check and the customer decides whether to install it.' }),
          h('label', { class: 'field' }, 'Model key (model line - a retrained model with the same key becomes the next release)', key),
          h('label', { class: 'field' }, 'Release notes (optional, max 500)', notes),
          h('label', { class: 'field' }, 'Customers (comma separated' + (known && known.length ? '; known: ' + known.join(', ') : '') + ')', cust),
          h('p', { class: 'small muted', id: 'pubCustHint', text: (m.customers || []).length ? 'Prefilled with the customer(s) who sent the trained objects; empty = all customers.' : 'Empty = all customers.' }),
          e, h('div', { class: 'row' }, h('button', { class: 'btn', onclick: function () { done(null); } }, 'Cancel'), go)));
      document.body.appendChild(box); key.focus();
    });
  }
  function publishedCard(rel) {
    var keys = rel.keys || [];
    var card = h('div', { class: 'card', id: 'publishedCard' }, h('h3', { text: 'Published (update server)' }));
    if (!keys.length) return TU.put(card, h('p', { class: 'muted', text: 'Nothing published yet. Use "Publish" on a model above.' }));
    TU.put(card, h('table', { class: 't' }, h('thead', null, h('tr', null, ['Key', 'Release', 'Model', 'Published', 'Customers', 'Notes', ''].map(function (x) { return h('th', { text: x }); }))),
      h('tbody', null, keys.map(function (k) {
        return k.releases.map(function (r) {
          var man = r.manifest || {};
          return h('tr', { 'data-key': k.key, 'data-release': r.release }, h('td', null, h('b', { text: k.key })),
            h('td', null, 'r' + r.release + ' ', r.release === k.latest ? h('span', { class: 'pill ok', text: 'latest' }) : null),
            h('td', { text: (man.name || '') + (man.version ? ' v' + man.version : '') + ' · ' + L.fmtBytes(r.package_bytes) }),
            h('td', { text: (r.published || '').replace('T', ' ').slice(0, 16) }), h('td', { text: (r.customers || []).length ? r.customers.join(', ') : 'all' }),
            h('td', { class: 'small', text: r.notes || '' }),
            h('td', null, h('button', { class: 'btn danger sm', onclick: async function () {
              if (!(await TU.confirm('Unpublish ' + k.key + ' release ' + r.release + '? Detectors that have not installed it will no longer be offered it (installed copies stay). Customers can no longer switch to it.', 'Unpublish', true))) return;
              try { await api.unpublish(k.key, r.release); TU.toast('Unpublished ' + k.key + ' release ' + r.release + '.'); TU.render(); } catch (x) { TU.toast(x.message); }
            } }, 'Unpublish')));
        });
      }))));
    return card;
  }
  function customersCard(cl, rel) {
    var latest = {};
    (rel && rel.keys || []).forEach(function (k) { latest[k.key] = k.latest; });
    var rows = cl.clients || [];
    var card = h('div', { class: 'card', id: 'customersCard' }, h('h3', { text: 'Customers' }),
      h('p', { class: 'small muted', text: 'Last check-in of each customer detector. A release lower than the latest means the customer has not updated yet or switched back to an older version.' }));
    if (!rows.length) return TU.put(card, h('p', { class: 'muted', text: 'No customers configured (UPDATE_CLIENT_KEYS on the update server).' }));
    TU.put(card, h('table', { class: 't' }, h('thead', null, h('tr', null, ['Customer', 'Last check-in', 'Detector version', 'Installed (key + release)', 'IP'].map(function (x) { return h('th', { text: x }); }))),
      h('tbody', null, rows.map(function (c) {
        return h('tr', { 'data-customer': c.customer }, h('td', null, h('b', { text: c.customer }), c.configured === false ? h('span', { class: 'pill warn', text: 'key removed' }) : null),
          h('td', { text: c.last_seen ? c.last_seen.replace('T', ' ').slice(0, 16) : 'never' }), h('td', { text: c.detector_version || '–' }),
          h('td', { text: L.installedText(c.installed, latest) }), h('td', { class: 'small', text: c.ip || '' }));
      }))));
    return card;
  }
  async function renderPublishing(box, pub) {
    box.textContent = '';
    if (!pub || !pub.enabled) { TU.put(box, h('div', { class: 'card small muted', id: 'publishOff', text: (pub && pub.hint) || 'Publishing to the update server is not available.' })); return null; }
    var rel = null, cl = null, e1 = null, e2 = null;
    try { rel = await api.releases(); } catch (x) { e1 = x; }
    try { cl = await api.clients(); } catch (x) { e2 = x; }
    box.textContent = '';
    TU.put(box, rel ? publishedCard(rel) : h('div', { class: 'card bad', text: 'Published releases: ' + e1.message }),
      cl ? customersCard(cl, rel) : h('div', { class: 'card bad', text: 'Customers: ' + e2.message }));
    return rel;
  }
  TU.steps.results = { render: function (root) {
    var err = TU.errBox(), dead = false, list = h('div'), top = h('div'), pubBox = h('div', { id: 'publishing' }), sel = S.resultModel || null, pub = null, known = [];
    TU.put(root, h('div', { class: 'row sp' }, h('div', null, h('h2', { text: 'Results & models' }))), err, top, list, pubBox);
    function metricsCard(m, prev) {
      var rows = MET.filter(function (r) { return metricVal(m.metrics, r[0]) != null; });
      var card = h('div', { class: 'card', id: 'resultCard' }, h('div', { class: 'row sp' }, h('h3', { text: 'Result: ' + m.name }), h('span', { class: 'pill info', text: 'best epoch ' + (m.best_epoch || '?') + ' · ' + L.fmtDur(m.seconds) })));
      var cn = m.dataset_counts && m.dataset_counts.per_class;
      TU.put(card, h('table', { class: 't' }, h('thead', null, h('tr', null, h('th', { text: 'Metric' }), h('th', { text: 'This model' }), prev ? h('th', { text: 'Previous (' + prev.name + ')' }) : null, prev ? h('th', { text: 'Change' }) : null)),
        h('tbody', null, rows.map(function (r) {
          var a = metricVal(m.metrics, r[0]), b = prev ? metricVal(prev.metrics, r[0]) : null, d = a != null && b != null ? a - b : null;
          return h('tr', null, h('td', { text: r[1] }), h('td', { text: f2(a) }), prev ? h('td', { text: f2(b) }) : null, prev ? h('td', { style: { color: d == null ? '' : d >= 0 ? '#12683a' : '#a3200f' }, text: d == null ? '–' : (d >= 0 ? '+' : '') + d.toFixed(3) }) : null);
        }))));
      TU.put(card, h('p', { class: 'small muted', text: 'Scores are measured on the validation images' + (m.dataset_counts && m.dataset_counts.val_background != null ? '' : '') + '. The trainer reports overall scores only (not per class); with several classes the dataset counts below show how balanced they were.' }));
      if (cn) TU.put(card, h('table', { class: 't' }, h('thead', null, h('tr', null, ['Class', 'Training instances (incl. augmented)', 'Validation instances'].map(function (x) { return h('th', { text: x }); }))), h('tbody', null, Object.keys(cn).map(function (c) { var x = cn[c]; return h('tr', null, h('td', { text: c }), h('td', { text: x.train != null ? x.train : (x.train_original || 0) + (x.train_augmented || 0) }), h('td', { text: x.val != null ? x.val : (x.val_original != null ? x.val_original : '–') })); }))));
      var tv = L.thresholdView(m);
      if (tv) {
        TU.put(card, h('h3', { text: 'Detection thresholds' }));
        if (tv.error) TU.put(card, h('p', { class: 'small muted', id: 'thrError', text: tv.error }));
        if (tv.rows.length) TU.put(card, h('table', { class: 't', id: 'thrTbl' }, h('thead', null, h('tr', null, ['Class', 'Threshold', 'Precision', 'Recall', 'Validation instances', 'Status'].map(function (x) { return h('th', { text: x }); }))),
          h('tbody', null, tv.rows.map(function (r) { return h('tr', null, h('td', { text: r.cls }), h('td', null, h('b', { text: f2(r.threshold, 2) })), h('td', { text: f2(r.precision, 2) }), h('td', { text: f2(r.recall, 2) }), h('td', { text: r.instances != null ? r.instances : '–' }), h('td', { text: r.statusText })); }))),
          h('p', { class: 'small muted', text: 'Each object gets its own confidence threshold (best balance of precision and recall on the validation images). Detectors use it automatically; their Conf slider shifts all thresholds together.' }));
        if (tv.note) TU.put(card, h('p', { class: 'small', id: 'thrNote', style: { color: '#8a5a00' }, text: 'Note: ' + tv.note + '.' }));
      }
      var te = L.testView(m);
      TU.put(card, h('h3', { text: 'Test (held-out frames)' }));
      if (te.none) TU.put(card, h('p', { class: 'small muted', id: 'testNone', text: te.none }));
      else TU.put(card, h('table', { class: 't', id: 'testTbl' }, h('thead', null, h('tr', null, ['Class', 'Result', 'Precision', 'Recall', 'Validation recall', 'Test frames from'].map(function (x) { return h('th', { text: x }); }))),
        h('tbody', null, te.rows.map(function (r) { return h('tr', null, h('td', { text: r.cls }), h('td', { text: r.text }), h('td', { text: f2(r.precision, 2) }), h('td', null, h('b', { text: f2(r.recall, 2) })), h('td', { text: f2(r.valRecall, 2) }), h('td', { class: 'small', text: r.basis })); }))),
        h('p', { class: 'small muted', text: 'Real frames the model never saw in training, epoch selection or thresholds, checked once at each object\'s threshold.' }));
      if (te.warn.length) TU.put(card, h('p', { class: 'small', id: 'testWarn', style: { color: '#a3200f' }, text: te.warn.join(', ') + ': much worse than validation — the model may have learned the recordings, not the object.' }));
      return card;
    }
    (async function () {
      var r; try { r = await api.models(); } catch (e) { err.show(e); return; }
      try { pub = await api.publishStatus(); } catch (e) { pub = { enabled: false, hint: 'Publish status unavailable: ' + e.message }; }
      if (dead) return; var ms = r.models || [];
      top.textContent = '';
      var cur = ms.filter(function (m) { return m.id === sel; })[0] || ms[0];
      // compare only with an OLDER model of the same objects (same class list): comparing a cup model with a pen model means nothing
      var sameObjs = function (a, b) { return (a.classes || []).slice().sort().join('\n').toLowerCase() === (b.classes || []).slice().sort().join('\n').toLowerCase(); };
      if (cur) { var prev = ms.slice(ms.indexOf(cur) + 1).filter(function (m) { return sameObjs(m, cur); })[0] || null; TU.put(top, metricsCard(cur, prev)); }
      list.textContent = '';
      if (!ms.length) { TU.put(list, h('div', { class: 'card muted', text: 'No trained models yet.' }), h('button', { class: 'btn pri', onclick: function () { TU.go('objects'); } }, 'Go to objects')); renderPublishing(pubBox, pub); return; }
      TU.put(list, h('div', { class: 'card' }, h('h3', { text: 'Model versions' }), h('table', { class: 't', id: 'modelsTbl' },
        h('thead', null, h('tr', null, ['Name', 'Created', 'mAP50 (mask)', 'Size', 'Input', 'Classes', ''].map(function (x) { return h('th', { text: x }); }))),
        h('tbody', null, ms.map(function (m) {
          var map = metricVal(m.metrics, 'mAP50_mask'); if (map == null) map = metricVal(m.metrics, 'mAP50_box');
          return h('tr', { 'data-mid': m.id, class: cur && m.id === cur.id ? 'selrow' : null }, h('td', null, h('b', { text: m.name })), h('td', { text: (m.created || '').replace('T', ' ').slice(0, 16) }), h('td', { text: f2(map) }), h('td', { text: L.fmtBytes(m.onnx_bytes) }), h('td', { text: m.imgsz + ' px' }), h('td', { text: (m.classes || []).join(', ') }),
            h('td', null, h('div', { class: 'row' }, h('button', { class: 'btn sm res', disabled: !!(cur && m.id === cur.id), title: cur && m.id === cur.id ? 'Shown above' : 'Show this model\'s scores above', onclick: function () { S.resultModel = m.id; TU.persist(); TU.render(); window.scrollTo(0, 0); } }, cur && m.id === cur.id ? 'Shown' : 'Results'),
              h('a', { class: 'btn pri sm exp', href: api.exportUrl(m.id), download: '', title: 'Download the model package (.zip) to install on a detector', onclick: function () { TU.toast('Exporting "' + m.name + '"… the download starts in a moment.'); } }, 'Export'),
              h('button', { class: 'btn sm pub', disabled: !(pub && pub.enabled), title: pub && pub.enabled ? 'Publish this model to the update server (customers are offered it)' : (pub && pub.hint) || '', onclick: async function () {
                var rel = await publishDlg(m, known);
                if (rel) { TU.toast('Published "' + m.name + '" as ' + rel.key + ' release ' + rel.release + '.' + (rel.warnings && rel.warnings.length ? ' ' + rel.warnings.join(' ') : ''), 7000); if (!dead) renderPublishing(pubBox, pub); }
              } }, 'Publish'),
              h('button', { class: 'btn danger sm', onclick: async function () { if (await TU.confirm('Delete model "' + m.name + '"?', 'Delete', true)) { try { await api.deleteModel(m.id); if (S.resultModel === m.id) S.resultModel = null; TU.render(); } catch (e) { err.show(e); } } } }, 'Delete'))));
        })))));
      var rel = await renderPublishing(pubBox, pub);
      if (rel) known = rel.customers || [];
    })();
    return function () { dead = true; };
  } };
})();
