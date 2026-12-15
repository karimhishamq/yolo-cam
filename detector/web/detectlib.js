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
  // effective threshold per class id at Conf slider `slider` (same formula as the detector: t + slider - 0.35, clamped
  // to 0.05..0.95; classes without a value use the slider), or null for COCO / models without thresholds
  function classThresholds(m, slider) {
    if (!hasThresholds(m)) return null;
    return (m.classes || []).map(function (n) { var t = m.thresholds[n]; return num(t) ? Math.min(Math.max(t + slider - DEFAULT_CONF, 0.05), 0.95) : slider; });
  }
  // note next to the Conf slider: "Auto per object (Pen 0.52, Mouse 0.31) · slider shifts all" ('' = no note)
  function thresholdNote(m, max) {
    if (!hasThresholds(m)) return '';
    max = max || 4;
    var items = (m.classes || []).filter(function (n) { return num(m.thresholds[n]); }).map(function (n) { return n + ' ' + m.thresholds[n].toFixed(2); });
    var more = items.length > max ? ', +' + (items.length - max) + ' more' : '';
    return 'Auto per object (' + items.slice(0, max).join(', ') + more + ') · slider shifts all';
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
    isCoco: isCoco, excludeFor: excludeFor, hasThresholds: hasThresholds, classThresholds: classThresholds, thresholdNote: thresholdNote, modelOptions: modelOptions, reconcile: reconcile, find: find, replyLabel: replyLabel, importError: importError };
});
