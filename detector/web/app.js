(() => {
const $ = id => document.getElementById(id);
const v = $('v'), c = $('c'), ctx = c.getContext('2d'), msg = $('msg');
const grab = document.createElement('canvas'), gctx = grab.getContext('2d');
let stream = null, ws = null, model = 'fast', models = null, allowImport = false, modelsT = 0, conf = 0.35, busy = false, running = false, dets = null, mirror = true, exact = true, rafId = 0;
const stab = localStorage.getItem('yc_stab') || 'medium';
const tracker = Tracker.create({ stability: stab, threshold: conf, exclude: [0] });
function stabOn() { return $('stab').value !== 'off'; }
function sendConf() { return stabOn() ? Math.max(0.05, conf * tracker.preset().lowFactor) : conf; }
function excl() { return DetectLib.excludeFor(model, noPerson); }   // COCO ids only: a custom model has its own class ids
function curModel() { return DetectLib.find(models, model); }
// per-object overrides of the selected custom model's line ({class name: value}, localStorage); stale names are ignored
let objOv = {}, objKey = null, poSig = '';
function loadObjOv() { const m = curModel(), k = DetectLib.overrideKey(m); if (k === objKey) return false; objKey = k; objOv = DetectLib.loadOverrides(localStorage, m); return true; }
// effective per-object thresholds of the selected custom model (learned / manual; null: one threshold = the slider), by class id
function classThr() { return DetectLib.classThresholds(curModel(), conf, objOv); }
function syncTracker() { loadObjOv(); tracker.configure({ stability: stabOn() ? $('stab').value : 'medium', threshold: conf, classThreshold: classThr(), exclude: excl() }); }
function syncConfNote() { const t = DetectLib.thresholdNote(curModel(), objOv); $('confNote').textContent = t; $('confNote').hidden = !t; renderPerObj(); }
// Settings "Per object": one slider per class of the selected custom model; rebuilt only when model / classes change
function renderPerObj() {
  const m = curModel(), rows = DetectLib.perObjectRows(m, conf, objOv), list = $('perObjList');
  $('perObj').hidden = !rows.length;
  const sig = rows.length ? m.id + '\n' + rows.map(r => r.name).join('\n') : '';
  if (sig !== poSig) {
    poSig = sig; list.textContent = '';
    for (const r of rows) {
      const row = el('span', 'po'), inp = el('input'), name = r.name;
      inp.type = 'range'; inp.min = '0.05'; inp.max = '0.95'; inp.step = '0.01'; inp.setAttribute('aria-label', name + ' confidence');
      inp.oninput = () => setObj(DetectLib.setOverride(objOv, name, parseFloat(inp.value)));
      const auto = el('button', null, 'auto'); auto.title = 'Back to automatic'; auto.onclick = () => setObj(DetectLib.resetOverride(objOv, name));
      const nm = el('span', 'pon', name); nm.title = name;
      row.append(nm, inp, el('b'), el('small', 'pom', 'manual'), auto);
      list.append(row);
    }
  }
  rows.forEach((r, i) => {
    const row = list.children[i]; if (!row) return;
    const [, inp, val, mark, auto] = row.children;
    if (document.activeElement !== inp || !r.manual) inp.value = r.value;
    val.textContent = r.value.toFixed(2); mark.hidden = auto.hidden = !r.manual; row.classList.toggle('manual', r.manual);
  });
  $('perObjReset').hidden = !rows.some(r => r.manual);
}
function setObj(ov) { objOv = ov; DetectLib.saveOverrides(localStorage, curModel(), objOv); syncTracker(); syncConfNote(); sendCfg(); }
let errN = 0, errT = 0, rec = null, lastReplyAt = 0, drawErrAt = 0, lastBlob = null;
let frames = [], lat = 0, reconnectT = null, noPerson = true, bright = parseFloat(localStorage.getItem('yc_bright') || '1.4');

function say(t, info) { msg.textContent = t || ''; msg.className = 'msg' + (info ? ' info' : ''); }
const colors = {};
function color(cls) { return colors[cls] ||= 'hsl(' + ((cls * 47) % 360) + ',85%,55%)'; }

function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(proto + '://' + location.host + '/api/detect/ws');
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => { say(running ? '' : 'Connected to detector.', true); sendCfg(); busy = false; if (running) pump(); };
  ws.onmessage = e => {
    busy = false;
    let delay = 0;
    try {
      let m; try { m = JSON.parse(e.data); } catch { m = null; }
      if (m && m.error === 'custom model unavailable') { customGone(); return; }
      if (!m || m.error || !Array.isArray(m.dets)) { errN++; delay = Math.min(1000, 150 * 2 ** (errN - 1)); return; }  // back off, keep last good frame
      errN = 0; dets = m;
      lat = dets.ms; const now = performance.now(); frames.push(now);
      frames = frames.filter(t => now - t < 2000);
      const fps = frames.length > 1 ? (frames.length - 1) * 1000 / (now - frames[0]) : 0;
      $('stats').textContent = 'FPS ' + fps.toFixed(1) + ' · latency ' + (+dets.ms || 0).toFixed(0) + ' ms · model ' + DetectLib.replyLabel(models, dets);
      if (rec) recFrame(now, m);
      lastReplyAt = now;
      if (stabOn()) tracker.update(dets.dets, now);
    } catch (err) { console.error('frame error', err); }
    finally { if (delay) { clearTimeout(errT); errT = setTimeout(pump, delay); } else pump(); }
  };
  ws.onclose = () => {
    busy = false; resetTracks(); say('Detector connection lost – reconnecting…');
    clearTimeout(reconnectT); reconnectT = setTimeout(connect, 1500);
  };
  ws.onerror = () => ws.close();
}
// slider: lets the detector scale per-object thresholds by the same stabiliser factor as conf (sendConf);
// class_conf: the user's manual per-object values (scaled the same way by the detector)
function sendCfg() { if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'config', model, conf: sendConf(), slider: conf, class_conf: DetectLib.classConfMsg(curModel(), objOv), exclude: excl() })); }

function pump() {
  if (!running || busy || !ws || ws.readyState !== 1 || v.readyState < 2 || !v.videoWidth) return;
  const s = Math.min(1, 640 / Math.max(v.videoWidth, v.videoHeight));
  grab.width = Math.round(v.videoWidth * s); grab.height = Math.round(v.videoHeight * s);
  gctx.filter = 'brightness(' + bright + ')';
  gctx.drawImage(v, 0, 0, grab.width, grab.height);
  busy = true;
  grab.toBlob(b => { if (b && ws.readyState === 1) { lastBlob = DEBUG ? b : null; ws.send(b); } else busy = false; }, 'image/jpeg', 0.7);
}

function items() {
  const now = performance.now();
  // no reply for >1.5 s (detector stalled / only error replies): drop tracks instead of freezing them on screen
  if (stabOn() && lastReplyAt && now - lastReplyAt > 1500) { tracker.reset(); lastReplyAt = 0; }
  if (stabOn()) { tracker.step(now); return tracker.visible(now); }
  if (!dets || !dets.dets) return [];
  return dets.dets.map(d => ({ cls: d.cls, name: d.name, conf: d.conf, alpha: 1, box: [d.x1, d.y1, d.x2, d.y2], poly: d.poly }));
}
function draw() {
  const W = v.clientWidth, H = v.clientHeight, dpr = window.devicePixelRatio || 1;
  if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
  if (!dets || !dets.w) return;
  const sx = W / dets.w, sy = H / dets.h;
  ctx.font = '600 13px system-ui,sans-serif'; ctx.textBaseline = 'middle'; ctx.lineWidth = 2;
  const list = items(); dbgTick(list);
  for (const d of list) {
    if (excl().length && d.cls === 0) continue;
    let x = d.box[0] * sx, y = d.box[1] * sy, w = (d.box[2] - d.box[0]) * sx, h = (d.box[3] - d.box[1]) * sy;
    const col = color(d.cls), poly = exact && Array.isArray(d.poly) && d.poly.length >= 3 ? d.poly : null;
    ctx.globalAlpha = d.alpha;
    if (poly) {
      // exact outline: translucent fill + stroke following the object boundary
      let top = poly[0];
      ctx.beginPath();
      poly.forEach((p, i) => { const px = p[0] * sx, py = p[1] * sy; i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); if (p[1] < top[1]) top = p; });
      ctx.closePath();
      ctx.globalAlpha = 0.18 * d.alpha; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha = d.alpha;
      ctx.lineWidth = 2.5; ctx.lineJoin = 'round'; ctx.strokeStyle = col; ctx.stroke();
      x = top[0] * sx; y = top[1] * sy; w = 0; h = 0;  // anchor label above the topmost outline point
    } else { ctx.lineWidth = 2; ctx.strokeStyle = col; ctx.strokeRect(x, y, w, h); }
    const label = d.name + ' ' + Math.round(d.conf * 100) + '%';
    const tw = ctx.measureText(label).width + 8, th = 20;
    let ty = y - th; if (ty < 0) ty = y;  // flip inside box if off the top
    let tx = Math.min(Math.max(x, 0), Math.max(0, W - tw));
    // when mirrored, canvas is CSS-flipped; counter-flip the text so it stays readable
    ctx.fillStyle = col;
    if (mirror) { ctx.save(); ctx.translate(tx + tw / 2, 0); ctx.scale(-1, 1); ctx.translate(-(tx + tw / 2), 0); }
    ctx.fillRect(tx, ty, tw, th); ctx.fillStyle = '#000'; ctx.fillText(label, tx + 4, ty + th / 2 + 1);
    if (mirror) ctx.restore();
    ctx.globalAlpha = 1;
  }
}
function loop() {
  if (!running) { rafId = 0; return; }
  try { draw(); } catch (err) { const t = performance.now(); if (t - drawErrAt > 2000) { drawErrAt = t; console.error('draw error', err); } }
  rafId = requestAnimationFrame(loop);
}
function resetTracks() { tracker.reset(); }

// ?debug=1: live counters + "Record 20s" (downloads raw detector replies for offline replay: detector/tools/eval/replay.js)
const DEBUG = new URLSearchParams(location.search).get('debug') === '1';
let dbgEl = null, recBtn = null, dbgIds = '', dbgChanges = [];
if (DEBUG) {
  dbgEl = document.createElement('div');
  dbgEl.id = 'dbg'; dbgEl.style.cssText = 'position:fixed;left:8px;bottom:8px;z-index:9;background:#000b;color:#9f9;font:12px/1.4 monospace;padding:6px 8px;border-radius:6px;white-space:pre';
  recBtn = document.createElement('button'); recBtn.id = 'recBtn'; recBtn.textContent = 'Record 20s'; recBtn.style.cssText = 'display:block;margin-top:4px;font:12px system-ui';
  recBtn.onclick = () => rec ? finishRec() : startRec();
  document.body.append(dbgEl); dbgEl.append(recBtn);
  dbgEl.insertBefore(document.createTextNode(''), recBtn);
}
function dbgTick(list) {
  if (!DEBUG) return;
  const now = performance.now(), ids = list.filter(d => !(excl().length && d.cls === 0)).map(d => d.id !== undefined ? d.id : d.name + Math.round(d.box[0] / 40) + Math.round(d.box[1] / 40)).sort().join(',');
  if (ids !== dbgIds) { if (dbgIds !== '' || ids !== '') dbgChanges.push(now); dbgIds = ids; }
  dbgChanges = dbgChanges.filter(t => now - t < 60000);
  const ct = classThr(), raw = dets && dets.dets ? dets.dets.filter(d => d.conf >= (ct && ct[d.cls] != null ? ct[d.cls] : conf) && !(excl().length && d.cls === 0)).length : 0;
  const per = dbgChanges.length * 60000 / Math.max(5000, Math.min(60000, now - dbgT0));
  dbgEl.firstChild.textContent = 'raw dets ' + raw + '  shown ' + list.length + '  transitions/min ' + per.toFixed(1) + (rec ? '  REC ' + ((now - rec.t0) / 1000).toFixed(0) + 's' : '');
}
const dbgT0 = performance.now();
function startRec() {
  rec = { t0: performance.now(), frames: [], meta: { model, slider: conf, sentConf: sendConf(), classConf: DetectLib.classConfMsg(curModel(), objOv), stability: stabOn() ? $('stab').value : 'off', exclude: excl(), mirror, brightness: bright, ua: navigator.userAgent, started: new Date().toISOString() } };
  recBtn.textContent = 'Stop & save'; rec.timer = setTimeout(finishRec, 20000);
}
// each frame also keeps the exact JPEG that was sent to the detector (base64) so real scenes can be re-run offline with other models/settings
function recFrame(now, m) { rec.frames.push({ t: +(now - rec.t0).toFixed(1), r: { w: m.w, h: m.h, ms: m.ms, model: m.model, dets: m.dets }, blob: lastBlob }); }
function blobB64(b) { return new Promise(res => { if (!b) return res(null); const fr = new FileReader(); fr.onload = () => res(String(fr.result).split(',')[1] || null); fr.onerror = () => res(null); fr.readAsDataURL(b); }); }
async function finishRec() {
  if (!rec) return;
  const r = rec; rec = null; clearTimeout(r.timer); recBtn.textContent = 'Saving…';
  const frames = [];
  for (const f of r.frames) { const { blob, ...rest } = f; rest.jpg = await blobB64(blob); frames.push(rest); }
  recBtn.textContent = 'Record 20s';
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify({ meta: r.meta, frames })], { type: 'application/json' }));
  a.download = 'yolo-cam-rec-' + Date.now() + '.json'; document.body.append(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 2000);
}
window.__yc = { get rec() { return rec; }, startRec: () => DEBUG && startRec(), finishRec };

function errMsg(e) {
  if (!window.isSecureContext) return 'Camera needs a secure context. Open this page via http://localhost:<port> (or HTTPS), not a LAN IP.';
  switch (e && e.name) {
    case 'NotAllowedError': case 'SecurityError': return 'Camera permission denied. Allow camera access in the browser address bar and press Start again.';
    case 'NotFoundError': case 'OverconstrainedError': return 'No camera found. Plug in a webcam or pick another one from the list.';
    case 'NotReadableError': return 'Camera is in use by another application. Close it and try again.';
    default: return 'Could not start camera: ' + ((e && e.message) || e);
  }
}

async function listCams() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  const cur = $('cam').value; const ds = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput');
  $('cam').innerHTML = ds.map((d, i) => '<option value="' + d.deviceId + '">' + (d.label || 'Camera ' + (i + 1)).replace(/</g, '&lt;') + '</option>').join('');
  if (cur) $('cam').value = cur;
}

async function start() {
  say('');
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { say(errMsg()); return; }
  try {
    stop(true);
    const id = $('cam').value;
    stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { deviceId: id ? { exact: id } : undefined, width: { ideal: 1280 }, height: { ideal: 720 } } });
    v.srcObject = stream; await v.play();
    await listCams();
    const t = stream.getVideoTracks()[0]; if (t && t.getSettings().deviceId) $('cam').value = t.getSettings().deviceId;
    running = true; resetTracks(); if (!rafId) rafId = requestAnimationFrame(loop); $('startBtn').textContent = 'Stop camera'; $('camPh').hidden = true; busy = false; pump();
  } catch (e) { say(errMsg(e)); stop(true); }
}
function stop(quiet) {
  running = false; if (stream) stream.getTracks().forEach(t => t.stop()); stream = null; v.srcObject = null;
  dets = null; clearTimeout(errT); errN = 0; resetTracks(); ctx.clearRect(0, 0, c.width, c.height); $('startBtn').textContent = 'Start camera'; $('camPh').hidden = false;
  if (!quiet) $('stats').textContent = 'FPS – · latency – · model –';
}

$('startBtn').onclick = () => running ? stop() : start();
$('bigStart').onclick = () => { if (!running) start(); };   // big button in the empty video area (hidden while the camera runs)
$('cam').onchange = () => running && start();
function setModel(m) {
  model = m; resetTracks(); syncTracker(); syncConfNote();
  $('model').value = m; $('noPersonLbl').hidden = !DetectLib.isCoco(m);
  $('removeBtn').hidden = !allowImport || DetectLib.isCoco(m); sendCfg();
}
function toast(t, ms, bad) { const el = $('toast'); el.textContent = t; el.className = 'toast' + (bad ? ' err' : ''); el.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => { el.hidden = true; }, ms || 4500); }
// ---- model list (COCO + installed custom models), polled so models installed meanwhile show up ----
function fillModels() {
  const sel = $('model'), opts = DetectLib.modelOptions(models);
  sel.textContent = '';
  for (const o of opts) { const el = document.createElement('option'); el.value = o.value; el.textContent = o.label; el.title = o.title; sel.append(el); }
  sel.value = model;
  $('modelTools').hidden = !allowImport;
  $('removeBtn').hidden = !allowImport || DetectLib.isCoco(model);
}
async function refreshModels() {
  try {
    const r = await fetch('/api/detect/models', { cache: 'no-store' });
    if (!r.ok) return;
    models = await r.json(); allowImport = !!models.allow_import;
    const st = DetectLib.reconcile(models, model);
    if (st.fellBack) { setModel(st.model); toast('The selected custom model is no longer installed - back to COCO Fast.'); }
    fillModels(); const ovChanged = loadObjOv(); syncTracker(); syncConfNote(); if (ovChanged) sendCfg();
  } catch (e) { /* detector restarting: keep the last known list */ }
}
function modelsLoop() { clearTimeout(modelsT); if (!document.hidden) refreshModels(); modelsT = setTimeout(modelsLoop, 10000); }
function customGone() { if (!DetectLib.isCoco(model)) { setModel('fast'); toast('Custom model unavailable - back to COCO Fast.', 0, true); refreshModels(); } }
$('model').onchange = e => setModel(e.target.value);
// ---- temporary import / remove (hidden when the detector runs with DETECTOR_ALLOW_IMPORT=0) ----
$('importBtn').onclick = () => $('importFile').click();
$('importFile').onchange = async e => {
  const f = e.target.files && e.target.files[0]; e.target.value = '';
  if (!f) return;
  const b = $('importBtn'); b.disabled = true; b.textContent = 'Importing…';
  try {
    let r, j = null;
    try { r = await fetch('/api/detect/models/import', { method: 'POST', headers: { 'Content-Type': 'application/zip' }, body: f }); } catch (x) { r = { ok: false, status: 0 }; }
    try { j = r.status ? await r.json() : null; } catch (x) { j = null; }
    if (!r.ok) { toast('Import failed: ' + DetectLib.importError(r.status, j), 9000, true); return; }
    await refreshModels();
    const m = j && j.installed;
    if (m && m.id) setModel(m.id);
    toast('Imported "' + (m && m.name || f.name) + '"' + (m && m.classes ? ' (' + m.classes.join(', ') + ')' : '') + ' - now selected.');
  } finally { b.disabled = false; b.textContent = 'Import model'; }
};
$('removeBtn').onclick = async () => {
  const m = DetectLib.find(models, model);
  if (!m || DetectLib.isCoco(model) || !confirm('Remove the model "' + m.name + '" from this detector?')) return;
  try {
    const r = await fetch('/api/detect/models/' + encodeURIComponent(model), { method: 'DELETE' });
    let j = null; try { j = await r.json(); } catch (x) { /* ignore */ }
    if (!r.ok) { toast('Remove failed: ' + DetectLib.importError(r.status, j), 9000, true); return; }
    setModel('fast'); await refreshModels(); toast('Removed "' + m.name + '".');
  } catch (e) { toast('Remove failed: cannot reach the detector.', 9000, true); }
};
// ---- remote model updates (only when the detector runs with UPDATE_SERVER_URL; otherwise nothing is shown) ----
let otherOpen = false, upd = null, updT = 0, applying = null, updErr = {}, showVersions = false;
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
function renderUpdates() {
  const box = $('updates'), items = DetectLib.updateItems(upd);
  box.textContent = '';
  for (const it of items) {
    const row = el('div', 'item');
    row.append(el('b', null, it.title), el('span', 'meta', it.meta));
    const btn = el('button', 'pri', applying && applying.key === it.key ? '' : it.button);
    if (applying && applying.key === it.key) { btn.append(el('span', 'spin'), 'Installing…'); }
    btn.disabled = !!applying; btn.onclick = () => applyUpdate(it.key, null);
    row.append(btn);
    if (it.notes) row.append(el('span', 'notes', it.notes));
    if (updErr[it.key]) row.append(el('span', 'uerr', updErr[it.key]));
    box.append(row);
  }
  box.hidden = !items.length || otherOpen;
  const ms = (upd && upd.enabled && upd.models) || [];
  $('versionsBtn').hidden = !ms.length;
  const vb = $('versions'); vb.textContent = ''; vb.hidden = !showVersions || !ms.length || otherOpen;
  if (vb.hidden) return;
  for (const m of ms) {
    vb.append(el('b', null, (m.name || m.key) + ' - installed: release ' + m.installed_release + (m.rollback_from ? ' (switched back from release ' + m.rollback_from + ')' : '')));
    const rows = DetectLib.versionRows(m), t = el('table');
    if (!rows.length) vb.append(el('span', 'meta', upd.last_error ? 'Release list unavailable: ' + upd.last_error : 'No release list yet (the update server has not been reached).'));
    for (const r of rows) {
      const tr = el('tr'), act = el('td');
      if (r.installed) act.append(el('span', 'cur', 'installed'));
      else {
        const b = el('button', null, applying && applying.key === m.key && applying.release === r.release ? 'Installing…' : 'Switch to this version');
        b.disabled = !!applying; b.onclick = () => { if (confirm(DetectLib.switchPrompt(m, r))) applyUpdate(m.key, r.release); };
        act.append(b);
      }
      tr.append(el('td', r.installed ? 'cur' : null, r.label + (r.latest ? ' · latest' : '')), el('td', 'meta', [r.date, r.size].filter(Boolean).join(' · ')), el('td', 'notes', r.notes), act);
      t.append(tr);
    }
    vb.append(t);
    if (updErr[m.key]) vb.append(el('div', 'uerr', updErr[m.key]));
  }
}
async function refreshUpdates() {
  try {
    const r = await fetch('/api/detect/updates', { cache: 'no-store' });
    if (!r.ok) return;
    upd = await r.json();
    renderUpdates();
  } catch (e) { /* detector restarting: keep the last state */ }
}
function updatesLoop() { clearTimeout(updT); if (!document.hidden) refreshUpdates(); updT = setTimeout(updatesLoop, 30000); }
async function applyUpdate(key, release) {
  if (applying) return;
  const cur = DetectLib.find(models, model), curKey = cur && cur.key;
  applying = { key, release }; delete updErr[key]; renderUpdates();
  try {
    let r, j = null;
    try { r = await fetch('/api/detect/updates/' + encodeURIComponent(key) + '/apply', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(release ? { release } : {}) }); }
    catch (x) { r = { ok: false, status: 0 }; }
    try { j = r.status ? await r.json() : null; } catch (x) { j = null; }
    if (!r.ok) { updErr[key] = DetectLib.updateError(r.status, j); toast('Update failed: ' + updErr[key], 9000, true); return; }
    if (j.updates) upd = j.updates;
    const m = j.installed || {};
    if (curKey === key && m.id) setModel(m.id);          // the replaced release was selected: keep using this model line
    await refreshModels();
    toast('Installed "' + (m.name || key) + '" release ' + (m.release || release || '') + (curKey === key ? ' - now selected.' : '.'));
  } finally { applying = null; renderUpdates(); }
}
$('versionsBtn').onclick = () => { showVersions = !showVersions; renderUpdates(); if (showVersions) refreshUpdates(); };
$('conf').oninput = e => { conf = parseFloat(e.target.value); $('confV').textContent = conf.toFixed(2); syncTracker(); syncConfNote(); sendCfg(); };
$('perObjReset').onclick = () => setObj({});
$('noPerson').onchange = e => { noPerson = e.target.checked; syncTracker(); sendCfg(); draw(); };
function setBright(x) { bright = x; v.style.setProperty('--b', x); $('bright').value = x; $('brightV').textContent = x.toFixed(1); localStorage.setItem('yc_bright', x); }
$('bright').oninput = e => setBright(parseFloat(e.target.value));
setBright(bright);
$('stab').value = ['off', 'low', 'medium', 'high'].includes(stab) ? stab : 'medium';
$('stab').onchange = e => { localStorage.setItem('yc_stab', e.target.value); resetTracks(); syncTracker(); sendCfg(); };
syncTracker();
// "Settings" panel under the toolbar (Conf, Hide persons, Brightness, Outline, Stability, Mirror); open / closed is remembered
function setSettings(open) { $('settingsPanel').hidden = !open; $('settingsBtn').setAttribute('aria-expanded', String(open)); $('settingsBtn').classList.toggle('on', open); localStorage.setItem('yc_settings', open ? '1' : '0'); }
$('settingsBtn').onclick = () => setSettings($('settingsPanel').hidden);
setSettings(localStorage.getItem('yc_settings') === '1');
$('outline').onchange = e => { exact = e.target.value === 'exact'; draw(); };
$('mirror').onchange = e => { mirror = e.target.checked; v.classList.toggle('mirror', mirror); c.classList.toggle('mirror', mirror); draw(); };
v.classList.add('mirror'); c.classList.add('mirror');
window.addEventListener('resize', draw); v.addEventListener('resize', draw);
// the video is as large as the space under the toolbar allows (that space changes with the Settings panel and messages)
if (window.ResizeObserver) new ResizeObserver(() => { document.documentElement.style.setProperty('--stageh', ($('viewDetect').clientHeight - 16) + 'px'); }).observe($('viewDetect'));
if (!window.isSecureContext) say(errMsg());
else if (!navigator.mediaDevices) say('This browser does not support camera access.');
else listCams();
connect();
modelsLoop();
updatesLoop();
document.addEventListener('visibilitychange', () => { if (!document.hidden) { refreshModels(); refreshUpdates(); } });

// ---- sections: Detect / Teach a new object / System updates ----
// Only one camera stream at a time: opening Teach stops detection (and its camera); teach.js opens its own stream.
// System updates (system.js) stops nothing; switching the detector version there restarts the detector.
const HASH = { detect: '', teach: '#teach', updates: '#updates' };
function sectionOf(hash) { return hash === '#teach' ? 'teach' : hash === '#updates' ? 'updates' : 'detect'; }
function showSection(name) {
  const teach = name === 'teach';
  otherOpen = name !== 'detect';
  if (teach && running) { stop(); toast('Live detection is paused while you teach a new object.'); }
  $('tabDetect').setAttribute('aria-selected', String(name === 'detect')); $('tabTeach').setAttribute('aria-selected', String(teach));
  $('tabSystem').setAttribute('aria-selected', String(name === 'updates'));
  ['detectBar', 'viewDetect'].forEach(id => { $(id).hidden = name !== 'detect'; });
  renderUpdates();
  $('viewTeach').hidden = !teach; $('viewSystem').hidden = name !== 'updates';
  if (location.hash !== HASH[name]) history.replaceState(null, '', HASH[name] || location.pathname + location.search);
  window.dispatchEvent(new CustomEvent('yc:teach', { detail: { open: teach } }));
  window.dispatchEvent(new CustomEvent('yc:system', { detail: { open: name === 'updates' } }));
}
$('tabDetect').onclick = () => showSection('detect');
$('tabTeach').onclick = () => showSection('teach');
$('tabSystem').onclick = () => showSection('updates');
window.addEventListener('hashchange', () => showSection(sectionOf(location.hash)));
document.addEventListener('DOMContentLoaded', () => { if (sectionOf(location.hash) !== 'detect') showSection(sectionOf(location.hash)); });   // after teach.js / system.js are loaded
})();
