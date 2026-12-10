/* Minimal canvas line charts (no libraries). TrainCharts.draw(canvas, {title, x:[...], series:[{name,color,data,dash}], yMax, yMin, bestX}) */
(function () {
  'use strict';
  function niceMax(v) { if (!(v > 0)) return 1; var p = Math.pow(10, Math.floor(Math.log10(v))), n = v / p; return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * p; }
  function draw(cv, o) {
    var dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    if (!W || !H) return;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    var c = cv.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
    var m = { l: 44, r: 12, t: 26, b: 26 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
    c.font = '12px system-ui,sans-serif'; c.fillStyle = '#1b1f24'; c.textBaseline = 'alphabetic'; c.textAlign = 'left';
    c.font = '600 13px system-ui,sans-serif'; c.fillText(o.title || '', m.l, 16); c.font = '11px system-ui,sans-serif';
    var xs = o.x || [], n = xs.length, vals = [];
    (o.series || []).forEach(function (s) { s.data.forEach(function (v) { if (v != null) vals.push(v); }); });
    var ymin = o.yMin != null ? o.yMin : 0, ymax = o.yMax != null ? o.yMax : niceMax(Math.max.apply(null, vals.concat([0])) * 1.05);
    if (!(ymax > ymin)) ymax = ymin + 1;
    var x0 = n ? xs[0] : 0, x1 = n > 1 ? xs[n - 1] : x0 + 1;
    var X = function (x) { return m.l + (x - x0) / (x1 - x0) * pw; }, Y = function (y) { return m.t + ph - (y - ymin) / (ymax - ymin) * ph; };
    c.strokeStyle = '#e4e8ee'; c.fillStyle = '#5b6572'; c.lineWidth = 1; c.textAlign = 'right';
    for (var i = 0; i <= 4; i++) { var yy = ymin + (ymax - ymin) * i / 4, py = Math.round(Y(yy)) + 0.5; c.beginPath(); c.moveTo(m.l, py); c.lineTo(W - m.r, py); c.stroke(); c.fillText(yy >= 10 ? yy.toFixed(0) : yy.toFixed(2), m.l - 5, py + 4); }
    c.textAlign = 'center'; c.fillText('epoch', m.l + pw / 2, H - 4);
    if (n) { var step = Math.max(1, Math.ceil(n / 8)); for (var k = 0; k < n; k += step) c.fillText(String(xs[k]), X(xs[k]), H - 14 + 0); }
    if (!n || !vals.length) { c.fillStyle = '#8a93a0'; c.font = '13px system-ui,sans-serif'; c.fillText('waiting for the first epoch…', m.l + pw / 2, m.t + ph / 2); return; }
    if (o.bestX != null && o.bestX >= x0 && o.bestX <= x1) { c.strokeStyle = '#1a9b4b66'; c.setLineDash([4, 4]); c.beginPath(); c.moveTo(X(o.bestX), m.t); c.lineTo(X(o.bestX), m.t + ph); c.stroke(); c.setLineDash([]); }
    o.series.forEach(function (s) {
      c.strokeStyle = s.color; c.fillStyle = s.color; c.lineWidth = 2; c.lineJoin = 'round'; c.setLineDash(s.dash || []); c.beginPath();
      var pen = false, last = null;
      s.data.forEach(function (v, j) { if (v == null) { pen = false; return; } var px = X(xs[j]), py = Y(v); if (pen) c.lineTo(px, py); else c.moveTo(px, py); pen = true; last = [px, py]; });
      c.stroke(); c.setLineDash([]);
      s.data.forEach(function (v, j) { if (v != null && n < 60) { c.beginPath(); c.arc(X(xs[j]), Y(v), 2.5, 0, 6.283); c.fill(); } });
      if (last) { c.beginPath(); c.arc(last[0], last[1], 4, 0, 6.283); c.fill(); }
    });
  }
  function legend(items) {
    var d = document.createElement('div'); d.className = 'legend';
    items.forEach(function (it) { var s = document.createElement('span'), i = document.createElement('i'); i.style.background = it.color; s.appendChild(i); s.appendChild(document.createTextNode(it.name)); d.appendChild(s); });
    return d;
  }
  window.TrainCharts = { draw: draw, legend: legend };
})();
