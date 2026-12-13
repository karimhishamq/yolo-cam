/* Teach UI camera (own getUserMedia). Detection is stopped while the Teach section is open, so only one
   camera stream exists at a time. Defines TeachUI.camera. */
(function () {
  'use strict';
  var stream = null, KEY = 'yc_teach_cam';

  function errMsg(e) {
    if (!window.isSecureContext) return 'The camera needs a secure context: open this page via http://localhost:<port> (or HTTPS), not a LAN IP.';
    switch (e && e.name) {
      case 'NotAllowedError': case 'SecurityError': return 'Camera permission denied. Allow camera access in the browser address bar, then press Retry.';
      case 'NotFoundError': case 'OverconstrainedError': return 'No camera found. Plug in a webcam or pick another one.';
      case 'NotReadableError': return 'The camera is in use by another application (or another tab). Close it and press Retry.';
      default: return 'Could not start the camera: ' + ((e && e.message) || e);
    }
  }
  async function list() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return [];
    return (await navigator.mediaDevices.enumerateDevices()).filter(function (d) { return d.kind === 'videoinput'; })
      .map(function (d, i) { return { id: d.deviceId, label: d.label || 'Camera ' + (i + 1) }; });
  }
  function stop() { if (stream) stream.getTracks().forEach(function (t) { t.stop(); }); stream = null; }
  // (re)start the camera; deviceId undefined = last used one. Throws an Error with a user-facing message.
  async function start(deviceId) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw new Error(errMsg());
    if (deviceId !== undefined) { try { localStorage.setItem(KEY, deviceId || ''); } catch (e) { /* ignore */ } }
    var id = deviceId !== undefined ? deviceId : (localStorage.getItem(KEY) || '');
    stop();
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { deviceId: id ? { exact: id } : undefined, width: { ideal: 1280 }, height: { ideal: 720 } } });
    } catch (e) {
      if (id && (e.name === 'NotFoundError' || e.name === 'OverconstrainedError')) return start('');   // remembered camera unplugged
      throw new Error(errMsg(e));
    }
    return stream;
  }
  function current() { var t = stream && stream.getVideoTracks()[0]; return t && t.getSettings ? t.getSettings().deviceId || '' : ''; }
  window.TeachUI.camera = { start: start, stop: stop, list: list, current: current, get stream() { return stream; } };
  window.addEventListener('pagehide', stop);
})();
