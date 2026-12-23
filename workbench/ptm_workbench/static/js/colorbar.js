// Horizontal colorbar on a 2-D canvas: the colormap between the limits, ticks at round values,
// and the field label with its units underneath, in the serif face of the exported figures.

export function niceTicks(lo, hi, maxTicks) {
  const span = hi - lo;
  if (!(span > 0) || !isFinite(span)) return [lo];
  const raw = span / maxTicks;
  const magnitude = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * magnitude).find(s => span / s <= maxTicks) || 10 * magnitude;
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * span; v += step) ticks.push(+v.toPrecision(12));
  return ticks;
}

export function formatTick(v, ticks) {
  const step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) : Math.abs(v) || 1;
  if (Math.abs(v) >= 1e5 || (Math.abs(v) > 0 && Math.abs(v) < 1e-3)) return v.toExponential(1);
  const decimals = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
  return v.toFixed(decimals);
}

export function drawColorbar(canvas, rgb, lo, hi, label) {
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 300, height = canvas.clientHeight || 64;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const style = getComputedStyle(canvas);
  const fg = style.getPropertyValue('--fg').trim() || '#222';
  g.clearRect(0, 0, width, height);

  const x0 = 12, x1 = width - 12, top = 4, barHeight = 14;
  // Entry i is the color of t within half a step of i / 255, as in the shader.
  for (let i = 0; i < 256; i++) {
    const a = Math.max(0, (i - 0.5) / 255), b = Math.min(1, (i + 0.5) / 255);
    g.fillStyle = `rgb(${rgb[3 * i]},${rgb[3 * i + 1]},${rgb[3 * i + 2]})`;
    g.fillRect(x0 + (x1 - x0) * a, top, (x1 - x0) * (b - a) + 0.7, barHeight);
  }
  g.strokeStyle = fg;
  g.lineWidth = 0.8;
  g.strokeRect(x0, top, x1 - x0, barHeight);

  g.font = '12px "Times New Roman", Times, Georgia, serif';
  g.fillStyle = fg;
  g.textAlign = 'center';
  g.textBaseline = 'top';
  if (hi > lo) {
    const ticks = niceTicks(lo, hi, 5);
    for (const v of ticks) {
      const x = x0 + (x1 - x0) * (v - lo) / (hi - lo);
      g.beginPath(); g.moveTo(x, top + barHeight); g.lineTo(x, top + barHeight + 4); g.stroke();
      g.fillText(formatTick(v, ticks), x, top + barHeight + 6);
    }
  }
  g.font = '13px "Times New Roman", Times, Georgia, serif';
  g.fillText(label, (x0 + x1) / 2, top + barHeight + 24);
}
