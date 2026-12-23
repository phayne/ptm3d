// Time series of one facet on a 2-D canvas, in the serif face of the exported figures: the values
// at the written steps against hours after step 0, a line broken at non-finite values, and a
// marker at the step on screen. The Compare page passes a second series (run B), drawn dashed in
// another color on the same axes, with a legend naming both.

import { niceTicks, formatTick } from './colorbar.js';

export function drawSeries(canvas, { hours, values, marker, ylabel, second = null, legend = null, xlabel = 'Hours after step 0' }) {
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

  const other = style.getPropertyValue('--accent2').trim() || '#b4530f';
  let lo = Infinity, hi = -Infinity;
  for (const v of values) if (isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (second) for (const v of second.values) if (isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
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
  let x0 = hours[0], xEnd = hours[hours.length - 1];
  if (second && second.hours.length) { x0 = Math.min(x0, second.hours[0]); xEnd = Math.max(xEnd, second.hours[second.hours.length - 1]); }
  const x1 = xEnd > x0 ? xEnd : x0 + 1;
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
  g.fillText(xlabel, L + (width - L - R) / 2, height - 15);
  g.save();
  g.translate(11, T + (height - T - B) / 2);
  g.rotate(-Math.PI / 2);
  g.textBaseline = 'middle';
  g.fillText(ylabel, 0, 0);
  g.restore();

  const trace = (hs, vs, color, dash) => {
    g.strokeStyle = color; g.lineWidth = 1.3; g.setLineDash(dash);
    g.beginPath();
    let pen = false;
    for (let i = 0; i < vs.length; i++) {
      if (!isFinite(vs[i])) { pen = false; continue; }
      const x = X(hs[i]), y = Y(vs[i]);
      if (pen) g.lineTo(x, y); else g.moveTo(x, y);
      pen = true;
    }
    g.stroke();
    g.setLineDash([]);
    // A finite value with no finite neighbor has no line, so it is drawn as a dot.
    g.fillStyle = color;
    for (let i = 0; i < vs.length; i++) {
      const alone = isFinite(vs[i]) && !(i > 0 && isFinite(vs[i - 1])) && !(i + 1 < vs.length && isFinite(vs[i + 1]));
      if (alone) { g.beginPath(); g.arc(X(hs[i]), Y(vs[i]), 2.5, 0, 2 * Math.PI); g.fill(); }
    }
  };
  trace(hours, values, line, []);
  if (second) trace(second.hours, second.values, other, [5, 3]);
  if (legend) {
    g.font = '11px "Times New Roman", Times, Georgia, serif';
    g.textAlign = 'left'; g.textBaseline = 'middle';
    legend.forEach((text, k) => {
      const y = T + 7 + 13 * k, color = k === 0 ? line : other;
      g.strokeStyle = color; g.lineWidth = 1.3; g.setLineDash(k === 0 ? [] : [5, 3]);
      g.beginPath(); g.moveTo(L + 6, y); g.lineTo(L + 24, y); g.stroke();
      g.setLineDash([]);
      g.fillStyle = fg; g.fillText(text, L + 28, y);
    });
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
  if (second && second.marker && second.marker.hours >= x0 && second.marker.hours <= x1) {
    const x = X(second.marker.hours);
    g.strokeStyle = mark; g.lineWidth = 1; g.setLineDash([2, 2]);
    g.beginPath(); g.moveTo(x, T); g.lineTo(x, height - B); g.stroke();
    g.setLineDash([]);
    if (second.marker.value !== null && isFinite(second.marker.value)) {
      g.fillStyle = mark; g.beginPath(); g.arc(x, Y(second.marker.value), 3, 0, 2 * Math.PI); g.fill();
    }
  }
}
