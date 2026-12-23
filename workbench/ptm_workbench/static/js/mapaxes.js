// Axes of the map and the plan view: ticks and labels along the left and bottom edges of the
// view, drawn on a 2-D canvas over the WebGL canvas. On a longitude-latitude map the edge of the
// map (180 deg, 90 deg) is outlined.

// Width of the left axis strip and height of the bottom one [CSS px].
export const AXES_LEFT = 58;
export const AXES_BOTTOM = 36;

function niceStep(span, target) {
  const raw = span / Math.max(1, target);
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= raw) return m * p;
  return 10 * p;
}

// Decimals that write every multiple of `step` exactly (0.25 -> 2, 2.5 -> 1, 500 -> 0).
export function tickDecimals(step) {
  for (let d = 0; d < 7; d++) {
    const scaled = step * Math.pow(10, d);
    if (Math.abs(scaled - Math.round(scaled)) < 1e-9 * Math.max(1, scaled)) return d;
  }
  return 7;
}

// Tick label: the decimals of the step, thousands separated, a true minus sign.
export function tickText(v, step) {
  const digits = tickDecimals(step);
  const t = Math.abs(v) < step * 1e-6 ? 0 : v;
  return t.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits }).replace('-', '\u2212');
}

// map: { kind, x_label, y_label, scale }: world units times scale are the axis units.
export function drawMapAxes(canvas, camera, map, dark) {
  const r = canvas.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(r.width)), h = Math.max(1, Math.round(r.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const [x0, x1, y0, y1] = camera.visible(w / h);
  const sx = x => (x - x0) / (x1 - x0) * w, sy = y => (y1 - y) / (y1 - y0) * h;
  const fg = dark ? '#e3e5e8' : '#1b1d20', bg = dark ? 'rgba(23,25,28,0.78)' : 'rgba(255,255,255,0.82)';
  const scale = map.scale || 1;
  ctx.font = '11px -apple-system, Helvetica, Arial, sans-serif';
  ctx.lineWidth = 1;

  if (map.kind === 'lonlat') {
    ctx.strokeStyle = dark ? 'rgba(227,229,232,0.7)' : 'rgba(27,29,32,0.7)';
    ctx.strokeRect(sx(-180), sy(90), sx(180) - sx(-180), sy(-90) - sy(90));
  }
  // Edge strips
  ctx.fillStyle = bg;
  ctx.fillRect(0, h - AXES_BOTTOM, w, AXES_BOTTOM);
  ctx.fillRect(0, 0, AXES_LEFT, h - AXES_BOTTOM);
  ctx.fillStyle = fg; ctx.strokeStyle = fg;

  const xs = niceStep((x1 - x0) * scale, Math.max(2, w / 90)), ys = niceStep((y1 - y0) * scale, Math.max(2, h / 60));
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (let t = Math.ceil(x0 * scale / xs) * xs; t <= x1 * scale; t += xs) {
    const px = sx(t / scale);
    if (px < AXES_LEFT + 4) continue;
    if (map.kind === 'lonlat' && Math.abs(t) > 180 + 1e-9) continue;
    ctx.beginPath(); ctx.moveTo(px + 0.5, h - AXES_BOTTOM); ctx.lineTo(px + 0.5, h - AXES_BOTTOM + 5); ctx.stroke();
    ctx.fillText(tickText(t, xs), px, h - AXES_BOTTOM + 6);
  }
  ctx.fillText(map.x_label, AXES_LEFT + (w - AXES_LEFT) / 2, h - 15);
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (let t = Math.ceil(y0 * scale / ys) * ys; t <= y1 * scale; t += ys) {
    const py = sy(t / scale);
    if (py > h - AXES_BOTTOM - 6 || py < 8) continue;
    if (map.kind === 'lonlat' && Math.abs(t) > 90 + 1e-9) continue;
    ctx.beginPath(); ctx.moveTo(AXES_LEFT, py + 0.5); ctx.lineTo(AXES_LEFT - 5, py + 0.5); ctx.stroke();
    ctx.fillText(tickText(t, ys), AXES_LEFT - 7, py);
  }
  ctx.save();
  ctx.translate(9, (h - AXES_BOTTOM) / 2); ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText(map.y_label, 0, 0);
  ctx.restore();
}
