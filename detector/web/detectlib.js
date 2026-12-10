/* Pure helpers for the Detect UI model selector / import (no DOM). UMD: window.DetectLib / require(). */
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
  return { isCoco: isCoco, excludeFor: excludeFor, modelOptions: modelOptions, reconcile: reconcile, find: find, replyLabel: replyLabel, importError: importError };
});
