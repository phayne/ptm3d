// Temperature against depth at one facet and one step, on a 2-D canvas: depth below the surface
// downward, a filled marker at each depth the engine sampled, an open marker at 0 m for the surface
// temperature field, and thin dashed lines joining them. The lines are only a guide: the run holds
// values at the sampled depths and nothing between them. The temperature axis is fixed by `range`
// (the facet's range through the run), widened if a value falls outside it, or fitted to the
// step's values without one.

import { niceTicks, formatTick } from './colorbar.js';

// points: [{ depth, value, surface }], finite values only; xlabel: axis label with units.
// Returns true if a value fell outside `range` and widened the axis.
export function drawProfile(canvas, { points, xlabel, range }) {
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 300, height = canvas.clientHeight || 220;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, width, height);
  const style = getComputedStyle(canvas);
  const fg = style.getPropertyValue('--fg').trim() || '#222';
  const grid = style.getPropertyValue('--line').trim() || '#ddd';
  const line = style.getPropertyValue('--accent').trim() || '#1f4e9a';
  const bg = style.getPropertyValue('--panel').trim() || '#fff';
  g.font = '12px "Times New Roman", Times, Georgia, serif';
  g.fillStyle = fg;
  if (!points.length) {
    g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText('No finite value at this step.', width / 2, height / 2);
    return false;
  }
  let lo = Infinity, hi = -Infinity, zmax = 0;
  for (const p of points) { lo = Math.min(lo, p.value); hi = Math.max(hi, p.value); zmax = Math.max(zmax, p.depth); }
  let widened = false;
  if (range && range.lo !== null && range.hi !== null) {
    widened = lo < range.lo || hi > range.hi;
    lo = Math.min(lo, range.lo); hi = Math.max(hi, range.hi);
  }
  // A span below float32 resolution is drawn flat, not stretched.
  const minSpan = Math.max(1e-6 * Math.max(Math.abs(lo), Math.abs(hi)), 1e-6);
  if (hi - lo < minSpan) { const c = 0.5 * (lo + hi); lo = c - 0.5; hi = c + 0.5; }
  const pad = 0.08 * (hi - lo);
  lo -= pad; hi += pad;
  if (!(zmax > 0)) zmax = 1;
  const z1 = zmax * 1.06;
  const L = 46, R = 10, T = 36, B = 10;
  const X = v => L + (width - L - R) * (v - lo) / (hi - lo);
  const Y = z => T + (height - T - B) * z / z1;

  g.strokeStyle = grid; g.lineWidth = 1;
  g.textAlign = 'center'; g.textBaseline = 'bottom';
  const xt = niceTicks(lo, hi, 4);
  for (const v of xt) {
    const x = X(v);
    g.beginPath(); g.moveTo(x, T); g.lineTo(x, height - B); g.stroke();
    g.fillText(formatTick(v, xt), x, T - 2);
  }
  g.textAlign = 'right'; g.textBaseline = 'middle';
  const zt = niceTicks(0, z1, 5).filter(z => z >= 0 && z <= z1);
  for (const z of zt) {
    const y = Y(z);
    g.beginPath(); g.moveTo(L, y); g.lineTo(width - R, y); g.stroke();
    g.fillText(formatTick(z, zt), L - 4, y);
  }
  g.save();
  g.translate(11, T + (height - T - B) / 2);
  g.rotate(-Math.PI / 2);
  g.textAlign = 'center';
  g.fillText('Depth (m)', 0, 0);
  g.restore();
  g.textAlign = 'left'; g.textBaseline = 'top';
  g.fillText(xlabel, L, 0);

  const sorted = [...points].sort((a, b) => a.depth - b.depth);
  g.strokeStyle = line; g.lineWidth = 0.8;
  g.setLineDash([3, 3]);
  g.beginPath();
  sorted.forEach((p, i) => (i ? g.lineTo(X(p.value), Y(p.depth)) : g.moveTo(X(p.value), Y(p.depth))));
  g.stroke();
  g.setLineDash([]);
  for (const p of sorted) {
    g.beginPath(); g.arc(X(p.value), Y(p.depth), 3.2, 0, 2 * Math.PI);
    if (p.surface) { g.fillStyle = bg; g.fill(); g.lineWidth = 1.4; g.stroke(); }
    else { g.fillStyle = line; g.fill(); }
  }
  return widened;
}
