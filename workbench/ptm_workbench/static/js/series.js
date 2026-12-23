// Time series of one facet on a 2-D canvas, in the serif face of the exported figures: the values
// at the written steps against hours after step 0, a line broken at non-finite values, and a
// marker at the step on screen.

import { niceTicks, formatTick } from './colorbar.js';

export function drawSeries(canvas, { hours, values, marker, ylabel }) {
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 300, height = canvas.clientHeight || 190;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, width, height);
  const style = getComputedStyle(canvas);
  const fg = style.getPropertyValue('--fg').trim() || '#222';
  const grid = style.getPropertyValue('--line').trim() || '#ddd';
  const line = style.getPropertyValue('--accent').trim() || '#1f4e9a';
  const mark = style.getPropertyValue('--warn').trim() || '#9a3412';

  let lo = Infinity, hi = -Infinity;
  for (const v of values) if (isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
  g.font = '12px "Times New Roman", Times, Georgia, serif';
  g.fillStyle = fg;
  if (!(hi >= lo)) {
    g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText('No finite value at this facet.', width / 2, height / 2);
    return;
  }
  // A span below float32 resolution is drawn flat, not stretched into a false oscillation.
  const minSpan = 1e-6 * Math.max(Math.abs(lo), Math.abs(hi), 1e-30);
  if (hi - lo < minSpan) { const c = 0.5 * (lo + hi), half = Math.max(0.5 * minSpan, 1e-6 * Math.abs(c), 0.5); lo = c - half; hi = c + half; }
  const pad = 0.05 * (hi - lo);
  lo -= pad; hi += pad;
  const x0 = hours[0], x1 = hours[hours.length - 1] > x0 ? hours[hours.length - 1] : x0 + 1;
  const L = 52, R = 8, T = 8, B = 34;
  const X = h => L + (width - L - R) * (h - x0) / (x1 - x0);
  const Y = v => T + (height - T - B) * (1 - (v - lo) / (hi - lo));

  g.strokeStyle = grid; g.lineWidth = 1;
  g.textAlign = 'right'; g.textBaseline = 'middle';
  const yt = niceTicks(lo, hi, 4);
  for (const v of yt) {
    const y = Y(v);
    g.beginPath(); g.moveTo(L, y); g.lineTo(width - R, y); g.stroke();
    g.fillText(formatTick(v, yt), L - 4, y);
  }
  g.textAlign = 'center'; g.textBaseline = 'top';
  const xt = niceTicks(x0, x1, 5);
  for (const h of xt) {
    const x = X(h);
    g.beginPath(); g.moveTo(x, T); g.lineTo(x, height - B); g.stroke();
    g.fillText(formatTick(h, xt), x, height - B + 3);
  }
  g.fillText('Hours after step 0', L + (width - L - R) / 2, height - 15);
  g.save();
  g.translate(11, T + (height - T - B) / 2);
  g.rotate(-Math.PI / 2);
  g.textBaseline = 'middle';
  g.fillText(ylabel, 0, 0);
  g.restore();

  g.strokeStyle = line; g.lineWidth = 1.3;
  g.beginPath();
  let pen = false;
  for (let i = 0; i < values.length; i++) {
    if (!isFinite(values[i])) { pen = false; continue; }
    const x = X(hours[i]), y = Y(values[i]);
    if (pen) g.lineTo(x, y); else g.moveTo(x, y);
    pen = true;
  }
  g.stroke();
  // A finite value with no finite neighbor has no line, so it is drawn as a dot.
  g.fillStyle = line;
  for (let i = 0; i < values.length; i++) {
    const alone = isFinite(values[i]) && !(i > 0 && isFinite(values[i - 1])) && !(i + 1 < values.length && isFinite(values[i + 1]));
    if (alone) { g.beginPath(); g.arc(X(hours[i]), Y(values[i]), 2.5, 0, 2 * Math.PI); g.fill(); }
  }

  // The marker is drawn only inside the span of the written steps.
  if (marker !== null && marker !== undefined && marker.hours >= x0 && marker.hours <= x1) {
    const x = X(marker.hours);
    g.strokeStyle = mark; g.lineWidth = 1;
    g.beginPath(); g.moveTo(x, T); g.lineTo(x, height - B); g.stroke();
    if (marker.value !== null && isFinite(marker.value)) {
      g.fillStyle = mark; g.beginPath(); g.arc(x, Y(marker.value), 3, 0, 2 * Math.PI); g.fill();
    }
  }
}
