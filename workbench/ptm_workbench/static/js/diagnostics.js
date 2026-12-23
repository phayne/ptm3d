// Client diagnostics: tells the server which display, browser and GPU this page runs on, and how
// smoothly the view draws while the user works it. Records follow ptm_workbench/diagnostics.py
// (schema ptm-workbench-diagnostics/1); the server prints them and may append them to a local
// session log. Nothing here changes what the page shows.
//
// Sent: on load; on a window resize (once it settles); when the device pixel ratio changes (the
// window moved to another display, or the zoom changed); when a run opens or the view switches
// between 3-D and 2-D; and a frame-time summary every FRAME_WINDOW_S seconds of interaction, and
// when an interaction ends. Interaction = pointer held on the view, a wheel or key turn in the
// last INPUT_HOLD_MS, or playing. Frame interval = time between consecutive animation frames
// during interaction; draw = time in the renderer's draw call (CPU side only).

import { postJson } from './api.js';

const SCHEMA = 'ptm-workbench-diagnostics/1';
const FRAME_WINDOW_S = 10;
const MIN_SAMPLES = 30;          // fewer frames than this are not summarized
const INPUT_HOLD_MS = 500;
const RESIZE_SETTLE_MS = 1000;
const POLL_MS = 500;
const KEYS = new Set(['ArrowLeft', 'ArrowRight', ' ']);
const VIEWS = new Set(['3d', 'map', 'plan']);

function gpuNames() {
  // A throwaway context: the Runs page has no view yet, and the record should name the GPU anyway.
  try {
    const gl = document.createElement('canvas').getContext('webgl2') || document.createElement('canvas').getContext('webgl');
    if (!gl) return { vendor: null, renderer: null };
    const debug = gl.getExtension('WEBGL_debug_renderer_info');
    const names = {
      vendor: String(gl.getParameter(debug ? debug.UNMASKED_VENDOR_WEBGL : gl.VENDOR)),
      renderer: String(gl.getParameter(debug ? debug.UNMASKED_RENDERER_WEBGL : gl.RENDERER)),
    };
    const lose = gl.getExtension('WEBGL_lose_context');
    if (lose) lose.loseContext();
    return names;
  } catch (e) {
    return { vendor: null, renderer: null };
  }
}

// Keeps text to what the server accepts: printable ASCII, at most n characters.
function ascii(text, n) {
  return text == null ? null : String(text).replace(/[^\x20-\x7e]/g, '?').slice(0, n);
}

function quantile(sorted, q) {
  if (!sorted.length) return 0;
  const i = Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1));
  return sorted[i];
}

// Median and 95th percentile by nearest rank (the value at rank ceil(q N)).
export function summarize(values) {
  const s = Float64Array.from(values).sort();
  return { median: quantile(s, 0.5), p95: quantile(s, 0.95) };
}

const round3 = x => Math.round(x * 1000) / 1000;

export function startDiagnostics(getViewer) {
  const gpu = gpuNames();
  let shownKey = null;           // run/view last reported
  let down = false, lastInput = -Infinity;
  let looping = false, prevTs = null, windowStart = null;
  let intervals = [], draws = [];
  let resizeTimer = null;

  const openViewer = () => {
    const v = getViewer();
    return v && !v.closed && v.canvas && v.detail ? v : null;
  };

  const record = (event, frames = null) => {
    const v = openViewer();
    const c = v ? v.canvas : null;
    const cssW = c ? Math.round(c.clientWidth) : 0;
    return {
      schema: SCHEMA, event, page_ms: round3(performance.now()),
      screen: { width: screen.width, height: screen.height, avail_width: screen.availWidth, avail_height: screen.availHeight },
      device_pixel_ratio: window.devicePixelRatio || 1,
      window: { inner_width: window.innerWidth, inner_height: window.innerHeight },
      canvas: c ? { css_width: cssW, css_height: Math.round(c.clientHeight), width: c.width, height: c.height,
        pixel_ratio: round3(c.width / Math.max(1, cssW)) } : null,
      gpu_vendor: ascii(gpu.vendor, 256), gpu_renderer: ascii(gpu.renderer, 256),
      user_agent: ascii(navigator.userAgent, 512),
      run: v ? v.id : null, view: v && VIEWS.has(v.mode) ? v.mode : null,
      frames,
    };
  };

  // A record the server refuses is said once in the top bar, and no more are sent: the page's
  // scripts do not write to the console, and a refusal would repeat for every record.
  let stopped = false;
  const send = (event, frames = null) => {
    if (stopped) return;
    postJson('/api/diagnostics', record(event, frames)).catch(e => {
      stopped = true;
      const note = document.getElementById('diagnostics-note');
      if (note) {
        note.textContent = `Display diagnostics not recorded: ${e.message || e}`;
        note.hidden = false;
      }
    });
  };

  const interacting = now => down || now - lastInput < INPUT_HOLD_MS || !!(openViewer() || {}).playing;

  const flush = () => {
    if (intervals.length >= MIN_SAMPLES) {
      const i = summarize(intervals), d = summarize(draws);
      send('frames', {
        window_s: round3(windowStart === null ? 0 : (performance.now() - windowStart) / 1000),
        count: intervals.length,
        interval_median_ms: round3(i.median), interval_p95_ms: round3(i.p95),
        render_count: draws.length,
        render_median_ms: round3(draws.length ? d.median : 0), render_p95_ms: round3(draws.length ? d.p95 : 0),
      });
    }
    intervals = []; draws = []; windowStart = null;
  };

  const frame = ts => {
    if (!interacting(performance.now())) {
      looping = false; prevTs = null;
      flush();
      return;
    }
    if (prevTs !== null) {
      intervals.push(ts - prevTs);
      if (windowStart === null) windowStart = performance.now();
    }
    prevTs = ts;
    if (windowStart !== null && performance.now() - windowStart >= FRAME_WINDOW_S * 1000) flush();
    requestAnimationFrame(frame);
  };

  const wake = () => {
    if (looping || !openViewer()) return;
    looping = true; prevTs = null;
    requestAnimationFrame(frame);
  };

  const inView = e => e.target instanceof Element && !!e.target.closest('#view');
  document.addEventListener('pointerdown', e => { if (inView(e)) { down = true; wake(); } }, true);
  window.addEventListener('pointerup', () => { down = false; }, true);
  window.addEventListener('pointercancel', () => { down = false; }, true);
  document.addEventListener('wheel', e => { if (inView(e)) { lastInput = performance.now(); wake(); } }, { capture: true, passive: true });
  window.addEventListener('keydown', e => {
    if (KEYS.has(e.key) && !(e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement)) {
      lastInput = performance.now(); wake();
    }
  }, true);

  // Draw-call times come from the viewer (RunViewer.onDraw), counted only during interaction.
  const hook = v => { v.onDraw = ms => { if (looping) draws.push(ms); }; };

  // A run opened, or the view switched between 3-D and 2-D; playback started; the device pixel
  // ratio changed. The ratio is read rather than watched with matchMedia: Chrome's device
  // emulation changes it without a media-query change event, and a read cannot miss a change.
  let ratio = window.devicePixelRatio || 1;
  setInterval(() => {
    if ((window.devicePixelRatio || 1) !== ratio) {
      ratio = window.devicePixelRatio || 1;
      // Two frames later, so the record shows the view as the viewer left it after the change.
      requestAnimationFrame(() => requestAnimationFrame(() => send('display')));
    }
    const v = openViewer();
    const key = v ? `${v.id}/${v.mode}` : null;
    if (key !== shownKey) {
      shownKey = key;
      if (v) { hook(v); send('view'); }
    }
    if (v && v.playing) wake();
  }, POLL_MS);

  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => send('resize'), RESIZE_SETTLE_MS);
  });

  window.addEventListener('pagehide', flush);

  send('load');
}
