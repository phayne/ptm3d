// The Run page: 3-D view of one run with a field selector, colormap and limits, colorbar, and a
// step slider with playback. A new step replaces the facet values only; the mesh stays on the GPU.

import { api, ApiError } from './api.js';
import { OrbitCamera } from './camera.js';
import { drawColorbar } from './colorbar.js';
import { createRenderer, TEXTURE_WIDTH } from './renderer.js';

const SPEEDS = [['1', 1], ['2', 2], ['5', 5], ['10', 10], ['30', 30], ['as loaded', 0]];
const MAX_DPR = 2;

export class RunViewer {
  constructor(els, colormaps, { onError, dark }) {
    this.els = els;
    this.colormaps = colormaps;
    this.onError = onError;
    this.dark = dark;
    this.closed = false;
    this.playing = false;
    this.dirty = false;
    this.loading = false;
    this.prefetched = new Map();
    this.colormapRow = 0;
    this.speed = 5;
    this._loop = this._loop.bind(this);
    this.listeners = [];
  }

  // --- opening and closing -------------------------------------------------------------------

  async open(id) {
    const els = this.els;
    this.id = id;
    this._message('Reading the run ...');
    const detail = await api.run(id);
    if (this.closed) return;
    if (detail.status !== 'run') throw new Error(`${detail.name} did not open: ${detail.reason}`);
    if (!detail.fields.length) throw new Error(`${detail.name} has no per-step fields to show.`);
    this.detail = detail;
    els.name.textContent = detail.name;
    els.facts.textContent = `${detail.faces.toLocaleString('en-US')} facets, ${detail.steps.toLocaleString('en-US')} steps` +
      (detail.layout === 'chunked' ? `, ${detail.segments} chunks` : '') +
      `, ${detail.fields.length} field${detail.fields.length === 1 ? '' : 's'}`;

    this._fillSelect(els.field, detail.fields.map(f => [f.name, f.label + (f.complete ? '' : ` (${f.written} of ${detail.steps} steps)`)]));
    const preferred = detail.fields.find(f => f.name === 'temperature') || detail.fields[0];
    els.field.value = preferred.name;
    this._fillSelect(els.colormap, this.colormaps.names.map((n, i) => [String(i), n]));
    els.colormap.value = String(this.colormapRow);
    this._fillSelect(els.speed, SPEEDS.map(([label, v]) => [String(v), label === 'as loaded' ? label : `${label} steps/s`]));
    els.speed.value = String(this.speed);
    els.slider.min = 0;
    els.slider.max = detail.steps - 1;
    els.slider.value = 0;

    this._message(`Loading the mesh (${detail.faces.toLocaleString('en-US')} facets) ...`);
    const geometry = await api.geometry(id);
    if (this.closed) return;
    if (geometry.nFaces !== detail.faces) throw new Error(`geometry has ${geometry.nFaces} facets, the run ${detail.faces}`);
    await this._startRenderer(geometry);
    if (this.closed) return;
    this._bindControls();
    this.step = 0;
    this.shownKey = null;
    await this._setField(preferred.name);
    requestAnimationFrame(this._loop);
  }

  async _startRenderer(geometry) {
    const els = this.els;
    const canvas = document.createElement('canvas');
    canvas.className = 'view-canvas';
    els.view.prepend(canvas);
    const [w, h] = this._viewSize();
    this.renderer = createRenderer();
    await this.renderer.init(canvas, { cssWidth: w, cssHeight: h, dpr: Math.min(window.devicePixelRatio || 1, MAX_DPR),
      colormaps: this.colormaps });
    this.renderer.setMesh(geometry.vertices, geometry.faces);
    this.renderer.setColormap(this.colormapRow);
    this.renderer.setShading(els.shading.checked);
    this.renderer.setBackground(this.dark);
    this.camera = new OrbitCamera(geometry.extent);
    this.canvas = canvas;
    const info = this.renderer.info();
    els.rendererInfo.textContent = `${info.api}; ${info.gpu}.` + (geometry.rotated
      ? ' Regional mesh: turned so that the radial direction through its center points up. Its azimuth is arbitrary; up the screen is not north.'
      : '');
    this.resizeObserver = new ResizeObserver(() => this._resize());
    this.resizeObserver.observe(els.view);
    this._bindPointer(canvas);
  }

  close() {
    this.closed = true;
    this.playing = false;
    if (this.resizeObserver) this.resizeObserver.disconnect();
    for (const [el, type, fn] of this.listeners) el.removeEventListener(type, fn);
    this.listeners = [];
    if (this.renderer) this.renderer.dispose();
    if (this.canvas) this.canvas.remove();
    this.prefetched.clear();
  }

  // --- controls ------------------------------------------------------------------------------

  _on(el, type, fn, options) {
    el.addEventListener(type, fn, options);
    this.listeners.push([el, type, fn]);
  }

  _fillSelect(select, options) {
    select.replaceChildren(...options.map(([value, text]) => {
      const o = document.createElement('option');
      o.value = value; o.textContent = text;
      return o;
    }));
  }

  _bindControls() {
    const els = this.els;
    this._on(els.field, 'change', () => this._setField(els.field.value).catch(e => this.onError(e)));
    this._on(els.colormap, 'change', () => {
      this.colormapRow = parseInt(els.colormap.value, 10);
      this.renderer.setColormap(this.colormapRow);
      this._colorbar();
      this.dirty = true;
    });
    // The boxes show the limits to 6 digits; only the box that was edited is read back.
    const applyLimit = which => {
      const typed = parseFloat(which === 'lo' ? els.lo.value : els.hi.value);
      const lo = which === 'lo' ? typed : this.lo, hi = which === 'hi' ? typed : this.hi;
      if (!isFinite(typed) || !(hi > lo)) {
        els.limitsMethod.textContent = 'Limits not applied: the maximum must be a number above the minimum.';
        els.limitsMethod.classList.add('warn');
        return;
      }
      this._setLimits(lo, hi, 'Set by hand.');
    };
    this._on(els.lo, 'change', () => applyLimit('lo'));
    this._on(els.hi, 'change', () => applyLimit('hi'));
    this._on(els.auto, 'click', () => this._autoLimits().catch(e => this.onError(e)));
    this._on(els.shading, 'change', () => { this.renderer.setShading(els.shading.checked); this.dirty = true; });
    this._on(els.slider, 'input', () => { this.playing = false; this._syncPlay(); this.requestStep(parseInt(els.slider.value, 10)); });
    this._on(els.first, 'click', () => this.requestStep(0));
    this._on(els.last, 'click', () => this.requestStep(this.detail.steps - 1));
    this._on(els.prev, 'click', () => this.requestStep(this.step - 1));
    this._on(els.next, 'click', () => this.requestStep(this.step + 1));
    this._on(els.play, 'click', () => { this.playing = !this.playing; this._syncPlay(); });
    this._on(els.speed, 'change', () => { this.speed = parseFloat(els.speed.value); });
    this._on(window, 'keydown', e => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      // A focused button already acts on space and Enter.
      if (e.target instanceof HTMLButtonElement && (e.key === ' ' || e.key === 'Enter')) return;
      if (e.key === 'ArrowRight') { this.requestStep(this.step + 1); e.preventDefault(); }
      else if (e.key === 'ArrowLeft') { this.requestStep(this.step - 1); e.preventDefault(); }
      else if (e.key === ' ') { this.playing = !this.playing; this._syncPlay(); e.preventDefault(); }
    });
  }

  _bindPointer(canvas) {
    let down = null;
    this._on(canvas, 'contextmenu', e => e.preventDefault());
    this._on(canvas, 'pointerdown', e => {
      canvas.setPointerCapture(e.pointerId);
      down = { x: e.clientX, y: e.clientY, pan: e.button !== 0 || e.shiftKey };
    });
    this._on(canvas, 'pointermove', e => {
      if (!down) return;
      const dx = e.clientX - down.x, dy = e.clientY - down.y;
      if (down.pan) this.camera.pan(dx, dy, this._viewSize()[1]);
      else this.camera.orbit(dx, dy);
      down.x = e.clientX; down.y = e.clientY;
      this.dirty = true;
    });
    this._on(canvas, 'pointerup', () => { down = null; });
    this._on(canvas, 'wheel', e => {
      e.preventDefault();
      this.camera.zoom(Math.exp(e.deltaY * 0.0012));
      this.dirty = true;
    }, { passive: false });
    this._on(canvas, 'dblclick', () => { this.camera.reset(); this.dirty = true; });
  }

  _syncPlay() {
    this.els.play.textContent = this.playing ? 'Pause' : 'Play';
  }

  // --- field, limits, colorbar ------------------------------------------------------------------

  async _setField(name) {
    const spec = this.detail.fields.find(f => f.name === name);
    this.fieldSpec = spec;
    this.writtenSteps = spec.complete ? null : new Set(spec.steps);
    this.prefetched.clear();
    this.range = null;
    this.els.fieldNote.textContent = spec.note || '';
    this.els.fieldNote.hidden = !spec.note;
    let range;
    try {
      range = await api.range(this.id, name);
    } catch (e) {
      if (this.closed || this.fieldSpec !== spec) return;
      // No limits: show no colors rather than the previous field's frame under this label.
      this.renderer.setNoData(true);
      this.shownKey = null;
      this.dirty = true;
      this._message(`No color limits for ${spec.label}: ${e.message || e}`);
      throw e;
    }
    if (this.closed || this.fieldSpec !== spec) return;
    this.range = { ...range, field: name };
    this._applyRange();
    this.shownKey = null;
    this.requestStep(this.step);
  }

  _applyRange() {
    const r = this.range;
    if (r.lo === null || r.hi === null) {
      this._setLimits(0, 1, 'No finite value in the sampled steps; limits set to 0 and 1.');
      return;
    }
    const hi = r.hi > r.lo ? r.hi : r.lo + Math.max(Math.abs(r.lo) * 1e-6, 1e-6);
    this._setLimits(r.lo, hi, `Auto: ${r.method}.`);
  }

  async _autoLimits() {
    const name = this.fieldSpec.name;
    if (!this.range || this.range.field !== name) {
      const range = await api.range(this.id, name);
      if (this.closed || this.fieldSpec.name !== name) return;
      this.range = { ...range, field: name };
    }
    this._applyRange();
  }

  _setLimits(lo, hi, method) {
    this.lo = lo; this.hi = hi;
    this.renderer.setLimits(lo, hi);
    this.els.lo.value = +lo.toPrecision(6);
    this.els.hi.value = +hi.toPrecision(6);
    this.els.limitsMethod.textContent = `${method} Values outside the limits are drawn in the end colors, NaN in magenta.`;
    this.els.limitsMethod.classList.remove('warn');
    this._colorbar();
    this.dirty = true;
  }

  _colorbar() {
    if (!this.fieldSpec) return;
    const name = this.colormaps.names[this.colormapRow];
    drawColorbar(this.els.colorbar, this.colormaps.rgb[name], this.lo, this.hi, this.fieldSpec.axis_label);
  }

  setDark(dark) {
    this.dark = dark;
    if (this.renderer) { this.renderer.setBackground(dark); this.dirty = true; }
    this._colorbar();
  }

  // --- steps -----------------------------------------------------------------------------------

  requestStep(step) {
    const n = this.detail.steps;
    this.step = Math.max(0, Math.min(n - 1, step));
    this.els.slider.value = this.step;
    this._stepLabel();
    this._pump();
  }

  _stepLabel() {
    const d = this.detail, s = this.step;
    const hours = d.elapsed_hours[s];
    this.els.stepLabel.textContent = `Step ${s} / ${d.steps - 1}   ${d.utc[s]} UTC   ${hours.toFixed(hours < 100 ? 3 : 2)} h after step 0`;
  }

  _fetch(field, step) {
    const key = `${field}/${step}`;
    let p = this.prefetched.get(key);
    if (!p) {
      p = api.frame(this.id, field, step, TEXTURE_WIDTH);
      this.prefetched.set(key, p);
      p.catch(() => {});
    }
    return p;
  }

  // Shows the latest requested step. One frame is fetched at a time, and a request made while
  // a frame is on its way replaces any older one, so scrubbing never queues stale frames.
  async _pump() {
    if (this.loading) return;
    this.loading = true;
    try {
      for (;;) {
        const field = this.fieldSpec.name, step = this.step, key = `${field}/${step}`;
        if (key === this.shownKey || this.closed) break;
        if (this.writtenSteps && !this.writtenSteps.has(step)) {
          this.renderer.setNoData(true);
          this.shownValues = null;
          this._message(`${this.fieldSpec.label} was not written at step ${step} ` +
            `(written at ${this.fieldSpec.written} of ${this.detail.steps} steps).`);
        } else {
          let frame;
          try {
            frame = await this._fetch(field, step);
          } catch (e) {
            this.prefetched.delete(key);
            this.playing = false; this._syncPlay();
            this.renderer.setNoData(true);
            this.shownValues = null;
            this._message(e instanceof ApiError ? e.message : String(e));
            this.shownKey = key;
            this.dirty = true;
            continue;
          }
          if (this.closed) break;
          if (field !== this.fieldSpec.name) continue;
          this.renderer.setValues(frame.values);
          this.shownValues = frame.values;
          this._message(null);
        }
        this.prefetched.delete(key);
        this.shownKey = key;
        this.dirty = true;
      }
    } finally {
      this.loading = false;
    }
  }

  _loop(ts) {
    if (this.closed) return;
    requestAnimationFrame(this._loop);
    if (this.playing && !this.loading && this.shownKey === `${this.fieldSpec.name}/${this.step}`) {
      const interval = this.speed > 0 ? 1000 / this.speed : 0;
      if (ts - (this.lastAdvance || 0) >= interval) {
        this.lastAdvance = ts;
        const n = this.detail.steps, next = (this.step + 1) % n;
        this.requestStep(next);
        const ahead = (next + 1) % n;
        if (!this.writtenSteps || this.writtenSteps.has(ahead)) this._fetch(this.fieldSpec.name, ahead);
      }
    }
    if (this.dirty && this.renderer) {
      this.dirty = false;
      this.renderer.render(this.camera);
    }
  }

  // --- layout ------------------------------------------------------------------------------------

  _viewSize() {
    const r = this.els.view.getBoundingClientRect();
    return [Math.max(200, Math.floor(r.width)), Math.max(150, Math.floor(r.height))];
  }

  _resize() {
    if (!this.renderer) return;
    const [w, h] = this._viewSize();
    this.renderer.resize(w, h, Math.min(window.devicePixelRatio || 1, MAX_DPR));
    this.dirty = true;
  }

  _message(text) {
    this.els.viewMessage.textContent = text || '';
    this.els.viewMessage.hidden = !text;
  }
}
