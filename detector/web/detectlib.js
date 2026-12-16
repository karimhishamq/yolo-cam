/* Pure helpers for the Detect UI model selector / import / remote updates (no DOM). UMD: window.DetectLib / require(). */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.DetectLib = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  var COCO = ['fast', 'accurate'];

  function isCoco(model) { return COCO.indexOf(model) >= 0; }
  // the page's exclude list holds COCO ids ("hide persons" = 0); a custom model has its own class ids
  function excludeFor(model, noPerson) { return isCoco(model) && noPerson ? [0] : []; }

  // GET /api/detect/models -> <option>s: COCO first, then each installed custom model
  function modelOptions(resp) {
    var ms = (resp && resp.models) || [];
    return ms.map(function (m) {
      var cls = m.classes || [], custom = m.kind === 'custom';
      var label = custom ? m.name + (m.version ? ' v' + m.version : '') : m.name;
      var title = custom ? cls.length + ' classes: ' + cls.join(', ') + (m.imgsz ? ' (input ' + m.imgsz + ' px)' : '') + (m.installed ? ' · installed ' + String(m.installed).replace('T', ' ').slice(0, 16) : '')
        : '80 COCO classes';
      return { value: m.id, label: label, title: title, custom: custom };
    });
  }
  // keep the current choice if it is still installed; otherwise fall back to COCO Fast (fellBack -> tell the user)
  function reconcile(resp, current) {
    var ids = modelOptions(resp).map(function (o) { return o.value; });
    if (isCoco(current) || ids.indexOf(current) >= 0) return { model: current, fellBack: false };
    return { model: 'fast', fellBack: true };
  }
  // ---- per-object confidence thresholds (custom models from a V5 trainer: model.thresholds = {class name: 0..1}) ----
  var DEFAULT_CONF = 0.35;   // the Conf slider's default: the computed thresholds apply exactly there
  function num(v) { return typeof v === 'number' && isFinite(v); }
  function hasThresholds(m) {
    var t = m && m.kind === 'custom' && m.thresholds;
    return !!t && typeof t === 'object' && (m.classes || []).some(function (n) { return num(t[n]); });
  }
  // automatic threshold of class `name` at Conf slider `slider` (same formula as the detector: t + slider - 0.35, clamped
  // to 0.05..0.95; classes without a learned value use the slider)
  function autoThreshold(m, name, slider) {
    var t = m && m.thresholds && m.thresholds[name];
    return num(t) ? Math.min(Math.max(t + slider - DEFAULT_CONF, 0.05), 0.95) : slider;
  }
  // ---- per-object overrides set by the user (custom models only; {class name: 0.05..0.95}, kept in localStorage) ----
  function clamp01(v) { return Math.min(Math.max(v, 0.05), 0.95); }
  // the user's overrides that apply to model m: known classes, finite numbers (clamped); stale names are ignored
  function cleanOverrides(m, ov) {
    var out = {};
    if (!m || m.kind !== 'custom' || !ov || typeof ov !== 'object') return out;
    (m.classes || []).forEach(function (n) { if (Object.prototype.hasOwnProperty.call(ov, n) && num(ov[n])) out[n] = clamp01(ov[n]); });
    return out;
  }
  // localStorage key of a model line: update-managed models by their update key (survives new releases), imported
  // ones by their name; null for COCO
  function overrideKey(m) {
    if (!m || m.kind !== 'custom') return null;
    return 'yc_objconf:' + (m.key ? 'key:' + m.key : m.name ? 'name:' + m.name : 'id:' + m.model_id);
  }
  function loadOverrides(storage, m) {
    var k = overrideKey(m), v = null;
    if (!k || !storage) return {};
    try { v = JSON.parse(storage.getItem(k) || 'null'); } catch (e) { v = null; }
    return v && typeof v === 'object' && !Array.isArray(v) ? v : {};
  }
  // stale names (classes the model no longer has) are kept: they apply again if the class comes back
  function saveOverrides(storage, m, ov) {
    var k = overrideKey(m);
    if (!k || !storage) return;
    try { if (ov && Object.keys(ov).length) storage.setItem(k, JSON.stringify(ov)); else storage.removeItem(k); } catch (e) { /* storage full / blocked */ }
  }
  function setOverride(ov, name, v) { var o = Object.assign({}, ov); if (num(v)) o[name] = clamp01(Math.round(v * 100) / 100); return o; }
  function resetOverride(ov, name) { var o = Object.assign({}, ov); delete o[name]; return o; }
  // effective threshold per class id at Conf slider `slider` (overrides first, then the automatic rule), or null for
  // COCO / custom models without learned thresholds and without overrides (one threshold = the slider)
  function classThresholds(m, slider, ov) {
    var o = cleanOverrides(m, ov);
    if (!hasThresholds(m) && !Object.keys(o).length) return null;
    return (m.classes || []).map(function (n) { return n in o ? o[n] : autoThreshold(m, n, slider); });
  }
  // rows of the Settings "Per object" list: [{name, value, auto, manual}] (custom models only)
  function perObjectRows(m, slider, ov) {
    if (!m || m.kind !== 'custom') return [];
    var o = cleanOverrides(m, ov);
    return (m.classes || []).map(function (n) {
      var a = autoThreshold(m, n, slider);
      return { name: n, value: n in o ? o[n] : a, auto: a, manual: n in o };
    });
  }
  // what the page sends as "class_conf": the overrides that apply to m (null when none)
  function classConfMsg(m, ov) { var o = cleanOverrides(m, ov); return Object.keys(o).length ? o : null; }
  // note next to the Conf slider ('' = no note)
  function thresholdNote(m, ov) {
    if (!m || m.kind !== 'custom') return '';
    var k = Object.keys(cleanOverrides(m, ov)).length, n = (m.classes || []).length;
    if (k && k >= n) return 'All objects set manually · slider not used';
    if (k) return k + ' manual · slider shifts the others';
    return hasThresholds(m) ? 'Auto per object (learned) · slider shifts all' : '';
  }
  function find(resp, id) { return ((resp && resp.models) || []).filter(function (m) { return m.id === id; })[0] || null; }
  // stats line: "custom: bottle" for custom replies, the COCO key otherwise
  function replyLabel(resp, reply) {
    if (!reply) return '–';
    if (reply.model === 'custom') { var m = find(resp, 'custom:' + reply.model_id); return 'custom: ' + (m ? m.name : reply.model_id); }
    return reply.model;
  }
  function importError(status, body) {
    var e = body && body.error;
    if (status === 0) return 'Cannot reach the detector.';
    if (status === 403) return e || 'Model import is disabled on this detector.';
    if (status === 413) return e || 'That file is too large.';
    return e ? String(e) : 'Import failed (HTTP ' + status + ').';
  }
  // ---- remote model updates (GET /api/detect/updates) ----
  function fmtBytes(n) {
    if (n == null || !isFinite(n)) return '';
    if (n < 1024) return n + ' B';
    if (n < 1048576) return (n / 1024).toFixed(0) + ' KB';
    return (n / 1048576).toFixed(1) + ' MB';
  }
  function fmtDate(iso) { return iso ? String(iso).replace('T', ' ').slice(0, 16) : ''; }
  // banner rows for the offers ("new" model / "update"); after a rollback a newer release is still offered, worded neutrally
  function updateItems(view) {
    if (!view || !view.enabled) return [];
    return (view.available || []).map(function (o) {
      var name = o.name || o.key, rel = ' (release ' + o.release + ')';
      var title = o.kind === 'new' ? 'New model available: ' + name + rel
        : o.rolled_back ? 'Newer release available: ' + name + rel + ' - you are using release ' + o.installed_release
          : 'Update available: ' + name + rel + (o.installed_release ? ' - installed: release ' + o.installed_release : '');
      var meta = [o.version ? 'version ' + o.version : '', o.classes ? o.classes.length + ' classes: ' + o.classes.join(', ') : '', fmtBytes(o.package_bytes), o.published ? 'published ' + fmtDate(o.published) : '']
        .filter(Boolean).join(' · ');
      return { key: o.key, release: o.release, title: title, meta: meta, notes: o.notes || '', button: o.kind === 'new' ? 'Install now' : 'Update now' };
    });
  }
  // "Versions" list of one update-managed model: every release the server offers, installed one marked
  function versionRows(m) {
    var cur = m && m.installed_release;
    return ((m && m.releases) || []).map(function (r) {
      var action = r.installed || r.release === cur ? null : r.release < cur ? 'rollback' : 'update';
      return { release: r.release, label: 'Release ' + r.release + (r.version ? ' (v' + r.version + ')' : ''), date: fmtDate(r.published), notes: r.notes || '',
        size: fmtBytes(r.package_bytes), installed: !action, action: action, latest: r.release === m.latest };
    });
  }
  function switchPrompt(m, row) {
    return (row.action === 'rollback' ? 'Go back to an older version of "' : 'Switch to a newer version of "') + (m.name || m.key) + '": release ' + row.release +
      ' (now: release ' + m.installed_release + ')? It is downloaded from the update server and installed; the current version is removed afterwards.';
  }
  function updateError(status, body) {
    var e = body && body.error;
    if (status === 0) return 'Cannot reach the detector.';
    if (status === 409) return e || 'Another update is being installed.';
    return e ? String(e) : 'Update failed (HTTP ' + status + ').';
  }
  return { fmtBytes: fmtBytes, updateItems: updateItems, versionRows: versionRows, switchPrompt: switchPrompt, updateError: updateError,
    isCoco: isCoco, excludeFor: excludeFor, hasThresholds: hasThresholds, classThresholds: classThresholds, thresholdNote: thresholdNote,
    autoThreshold: autoThreshold, cleanOverrides: cleanOverrides, overrideKey: overrideKey, loadOverrides: loadOverrides, saveOverrides: saveOverrides,
    setOverride: setOverride, resetOverride: resetOverride, perObjectRows: perObjectRows, classConfMsg: classConfMsg, modelOptions: modelOptions, reconcile: reconcile, find: find, replyLabel: replyLabel, importError: importError };
});
