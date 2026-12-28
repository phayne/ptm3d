// The Run page: 3-D view of one run with a field selector, colormap and limits, colorbar, and a
// step slider with playback. A new step replaces the facet values only; the mesh stays on the GPU.
// A toggle switches to a 2-D view: a longitude-latitude map of a global run or a plan view of a
// regional one. Both views draw the same value texture, so limits, colormap, step and pick are
// shared, and a pick in either view drives the same series panel.

import { api, ApiError } from './api.js';
import { M4, MapCamera, OrbitCamera } from './camera.js';
import { AXES_BOTTOM, AXES_LEFT, drawMapAxes } from './mapaxes.js';
import { drawColorbar } from './colorbar.js';
import { drawSeries } from './series.js';
import { drawProfile } from './profile.js';
import { buildScript } from './script.js';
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
    const detail = await this._loadDetail(id);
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
    this.mapReady = this._loadMapInfo();
    this._loadRecord();
    // The view as it was left in this browser, if the run still has that field and step.
    const saved = this._savedState();
    const field = detail.fields.find(f => f.name === saved.field) || preferred;
    els.field.value = field.name;
    if (saved.colormapRow >= 0 && saved.colormapRow < this.colormaps.names.length) {
      this.colormapRow = saved.colormapRow;
      els.colormap.value = String(this.colormapRow);
      this.renderer.setColormap(this.colormapRow);
    }
    this.step = Number.isInteger(saved.step) && saved.step >= 0 && saved.step < detail.steps ? saved.step : 0;
    this.shownKey = null;
    this.restoring = true;
    try {
      await this._setField(field.name);
      if (this.closed) return;
      if (field.name === saved.field && saved.byHand && saved.hi > saved.lo) this._setLimits(saved.lo, saved.hi, 'Set by hand (restored).');
      if (Number.isInteger(saved.face) && saved.face >= 0 && saved.face < detail.faces) await this._restorePick(saved.face);
      if (saved.mode && saved.mode !== '3d') await this.mapReady.then(() => this.setView('2d'));
    } finally {
      this.restoring = false;
    }
    this._saveState();
    requestAnimationFrame(this._loop);
  }

  // --- view state kept in this browser, per run --------------------------------------------------

  _stateKey() { return `ptm-workbench-view-${this.id}`; }

  _savedState() {
    try { return JSON.parse(localStorage.getItem(this._stateKey()) || '{}') || {}; } catch (e) { return {}; }
  }

  _saveState() {
    if (this.restoring || this.closed || !this.fieldSpec) return;
    localStorage.setItem(this._stateKey(), JSON.stringify({
      field: this.fieldSpec.name, step: this.step, colormapRow: this.colormapRow, lo: this.lo, hi: this.hi,
      byHand: /^Set by hand/.test(this.limitsNote || ''), mode: this.mode, face: this.face,
    }));
  }

  // What the folder records about how the run was made: completeness of the frames, engine, route.
  async _loadRecord() {
    const els = this.els;
    if (!els.record) return;
    els.record.textContent = 'Reading the run record ...';
    els.recordDetails.hidden = true;
    let rec;
    try {
      rec = await api.record(this.id);
    } catch (e) {
      if (!this.closed) els.record.textContent = `Run record not read: ${e.message || e}`;
      return;
    }
    if (this.closed) return;
    const missing = rec.frames.filter(f => f.found !== f.expected);
    const frames = missing.length
      ? 'INCOMPLETE: not every field has a stored frame at every step. A step without a frame is drawn without colors, not interpolated.'
      : `Frames complete: ${rec.frames.map(f => `${f.field} ${f.found}/${f.expected}`).join(', ')}.`;
    // The completion state and the checks for older runs, each stated once, here only
    const done = `Completion: ${rec.completion.text}.`;
    // The text names what was read and checked (ptm.completion.legacy_checks)
    const legacy = rec.legacy.ran ? ` ${rec.legacy.text}` : '';
    els.record.textContent = `${done}${legacy} ${frames} Engine ${rec.engine}. View factors: ${rec.view_factors}.`
      + (rec.markers.length ? ` Markers: ${rec.markers.join(', ')}.` : ' No marker files.')
      + (rec.unknown ? ` ${rec.unknown} item(s) the run does not record (see the record).` : '');
    els.record.classList.toggle('warn', missing.length > 0 || rec.legacy.findings > 0
      || !['complete', 'no record'].includes(rec.completion.state));
    if (missing.length) this._listStoredFrames(rec.frames_summary);
    els.recordLines.textContent = rec.lines.join('\n');
    els.recordDetails.hidden = false;
  }

  // The one place the page states which frames the folder lacks: one short line per field, the
  // missing steps themselves behind a toggle, so a long list never pushes the controls below off
  // the panel. Scrubbing to a step with no frame adds only a quiet note under the colorbar.
  _listStoredFrames(summary) {
    const list = document.createElement('ul');
    list.className = 'record-frames';
    for (const line of summary.lines) {
      const li = document.createElement('li');
      li.textContent = line;
      list.append(li);
    }
    this.els.record.append(list);
    if (!summary.missing.length) return;
    const more = document.createElement('details');
    more.className = 'record-missing';
    const label = document.createElement('summary');
    label.textContent = 'show missing steps';
    const pre = document.createElement('pre');
    pre.className = 'sidecar';
    pre.textContent = summary.missing.map(m => `${m.field}: ${m.ranges}`).join('\n');
    more.append(label, pre);
    this.els.record.append(more);
  }

  // The run's description; the Compare page narrows it to the fields both runs hold.
  _loadDetail(id) {
    return api.run(id);
  }

  async _startRenderer(geometry) {
    const els = this.els;
    const canvas = document.createElement('canvas');
    canvas.className = 'view-canvas';
    els.view.prepend(canvas);
    const [w, h] = this._viewSize();
    this.renderer = createRenderer();
    this.appliedRatio = window.devicePixelRatio || 1;
    await this.renderer.init(canvas, { cssWidth: w, cssHeight: h, dpr: Math.min(this.appliedRatio, MAX_DPR),
      colormaps: this.colormaps });
    this.renderer.setMesh(geometry.vertices, geometry.faces);
    // The indexed mesh (12 bytes per vertex and per facet) is kept for facet centers: the pick
    // ring and its occlusion test need the center of any facet. The expanded copy is not kept.
    this.meshArrays = { vertices: geometry.vertices, faces: geometry.faces };
    this.face = -1;
    this.renderer.setColormap(this.colormapRow);
    this.renderer.setShading(els.shading.checked);
    this.renderer.setBackground(this.dark);
    this.camera3d = new OrbitCamera(geometry.extent);
    this.camera = this.camera3d;
    this.mode = '3d';
    this.extent = geometry.extent;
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
      this._refreshScript();
      this._saveState();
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
    this._on(els.shading, 'change', () => { this.renderer.setShading(els.shading.checked && this.mode !== 'map'); this.dirty = true; });
    this._on(els.slider, 'input', () => { this.playing = false; this._syncPlay(); this.requestStep(parseInt(els.slider.value, 10)); });
    this._on(els.first, 'click', () => this.requestStep(0));
    this._on(els.last, 'click', () => this.requestStep(this.detail.steps - 1));
    this._on(els.prev, 'click', () => this.requestStep(this.step - 1));
    this._on(els.next, 'click', () => this.requestStep(this.step + 1));
    this._on(els.play, 'click', () => { this.playing = !this.playing; this._syncPlay(); });
    this._on(els.speed, 'change', () => { this.speed = parseFloat(els.speed.value); });
    this._on(els.pickClear, 'click', () => this.clearPick());
    this._on(els.profileFit, 'change', () => this._drawProfile());
    this._on(els.scriptShow, 'click', () => {
      const open = els.scriptSection.hidden;
      els.scriptSection.hidden = !open;
      els.scriptShow.setAttribute('aria-expanded', String(open));
      els.scriptStatus.textContent = '';
      this._refreshScript();
    });
    this._on(els.scriptCopy, 'click', () => this._copyScript());
    this._on(els.view3d, 'click', () => this.setView('3d').catch(e => this.onError(e)));
    this._on(els.view2d, 'click', () => this.setView('2d').catch(e => this.onError(e)));
    this._on(window, 'keydown', e => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      // A focused button already acts on space and Enter.
      if (e.target instanceof HTMLButtonElement && (e.key === ' ' || e.key === 'Enter')) return;
      if (e.key === 'ArrowRight') { this.requestStep(this.step + 1); e.preventDefault(); }
      else if (e.key === 'ArrowLeft') { this.requestStep(this.step - 1); e.preventDefault(); }
      else if (e.key === ' ') { this.playing = !this.playing; this._syncPlay(); e.preventDefault(); }
      else if (e.key === 'Escape') this.clearPick();
      else if (e.key.toLowerCase() === 'm' && !e.metaKey && !e.ctrlKey && !e.altKey && this.mapInfo && this.mapInfo.kind !== 'none') {
        this.setView(this.mode === '3d' ? '2d' : '3d').catch(err => this.onError(err));
      }
    });
  }

  _bindPointer(canvas) {
    let down = null;
    this._on(canvas, 'contextmenu', e => e.preventDefault());
    this._on(canvas, 'pointerdown', e => {
      canvas.setPointerCapture(e.pointerId);
      down = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, button: e.button,
               pan: e.button !== 0 || e.shiftKey, moved: false };
    });
    this._on(canvas, 'pointermove', e => {
      if (!down) return;
      const dx = e.clientX - down.x, dy = e.clientY - down.y;
      if (Math.abs(e.clientX - down.x0) + Math.abs(e.clientY - down.y0) > 3) down.moved = true;
      if (!down.moved) return;
      if (down.pan) this.camera.pan(dx, dy, this._viewSize()[1]);
      else this.camera.orbit(dx, dy, this._viewSize()[1]);
      down.x = e.clientX; down.y = e.clientY;
      this.dirty = true;
    });
    // A click that does not move the view picks the facet under the pointer.
    this._on(canvas, 'pointerup', e => {
      if (down && !down.moved && down.button === 0) {
        // The pick held before a run of clicks, restored if the clicks were a double-click.
        const now = performance.now();
        if (now - (this.lastClickAt || 0) > 500) this.pickBeforeClicks = this.face;
        this.lastClickAt = now;
        const r = canvas.getBoundingClientRect();
        this.pickAt(e.clientX - r.left, e.clientY - r.top).catch(err => this.onError(err));
      }
      down = null;
    });
    this._on(canvas, 'wheel', e => {
      e.preventDefault();
      const factor = Math.exp(e.deltaY * 0.0012);
      if (this.camera.zoomAt) {
        const r = canvas.getBoundingClientRect();
        this.camera.zoomAt(factor, e.clientX - r.left, e.clientY - r.top, r.width, r.height);
      } else {
        this.camera.zoom(factor);
      }
      this.dirty = true;
    }, { passive: false });
    // Double-click resets the view and keeps the pick held before it.
    this._on(canvas, 'dblclick', () => {
      this._resetCamera();
      this.dirty = true;
      this._restorePick(this.pickBeforeClicks === undefined ? -1 : this.pickBeforeClicks).catch(err => this.onError(err));
    });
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
    this._frameNote(false);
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
    if (this.face >= 0) await this._loadSeries();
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
    this.limitsNote = method.replace(/\.$/, '');
    this.renderer.setLimits(lo, hi);
    this.els.lo.value = +lo.toPrecision(6);
    this.els.hi.value = +hi.toPrecision(6);
    this.els.limitsMethod.textContent = `${method} Values outside the limits are drawn in the end colors, NaN in magenta.`;
    this.els.limitsMethod.classList.remove('warn');
    this._colorbar();
    this.dirty = true;
    this._refreshScript();
    this._saveState();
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
    this._drawPick();
  }

  // --- 3-D view and 2-D view ------------------------------------------------------------------

  // Which 2-D view the run gets, asked once the 3-D view is up.
  async _loadMapInfo() {
    const els = this.els;
    els.view2d.disabled = true;
    els.view2d.textContent = 'Map';
    try {
      this.mapInfo = await api.map(this.id);
    } catch (e) {
      if (this.closed) return;
      this.mapInfo = { kind: 'none', reason: `The 2-D view could not be prepared: ${e.message || e}` };
    }
    if (this.closed) return;
    const info = this.mapInfo;
    els.view2d.textContent = info.kind === 'plan' ? 'Plan' : 'Map';
    els.view2d.disabled = info.kind === 'none';
    els.view2d.title = info.kind === 'none' ? info.reason
      : info.kind === 'plan' ? 'Plan view from above, in meters (M)' : 'Longitude-latitude map (M)';
    if (info.kind === 'none') {
      els.mapNotes.textContent = `No 2-D view: ${info.reason}`;
      els.mapNotes.hidden = false;
    }
  }

  async setView(mode) {
    const els = this.els, info = this.mapInfo;
    if (mode === this.mode || (mode === '2d' && this.mode !== '3d')) return;
    if (mode === '3d') {
      this.mode = '3d';
      this.renderer.setMode('3d');
      this.camera = this.camera3d;
    } else {
      if (!info || info.kind === 'none') throw new Error(info ? `No 2-D view: ${info.reason}` : 'The 2-D view is not ready yet.');
      const [w, h] = this._viewSize();
      if (info.kind === 'lonlat') {
        if (!this.renderer.hasMapMesh()) {
          // One download, however many times the toggle is pressed while it runs.
          if (this.mapLoading) return;
          this._message('Loading the map ...');
          let map;
          this.mapLoading = true;
          try {
            map = await api.mapMesh(this.id);
          } finally {
            this.mapLoading = false;
            // Only this message is cleared; on failure the error is shown in the alert bar.
            if (this.els.viewMessage.textContent === 'Loading the map ...') this._message(null);
          }
          if (this.closed) return;
          if (map.nFaces !== this.detail.faces) throw new Error(`map has ${map.nFaces} facets, the run ${this.detail.faces}`);
          let zmin = Infinity, zmax = -Infinity;
          for (let i = 2; i < map.corners.length; i += 3) { const z = map.corners[i]; if (z < zmin) zmin = z; if (z > zmax) zmax = z; }
          this.mapCenters = map.centers;
          if (map.counts.not_drawn) {
            info.notes = [...info.notes, `${map.counts.not_drawn.toLocaleString('en-US')} facets have two or more `
              + 'vertices on the polar axis and are not drawn on the map; they can be picked in 3-D only.'];
          }
          this.renderer.setMapMesh(map.corners, map.faceOf, [-180, -90, 180, 90]);
          this.mapCamera = new MapCamera([-180, 180, -90, 90], [zmin, zmax]);
          this.mapCamera.reset(w / h, { w, h, left: AXES_LEFT, bottom: AXES_BOTTOM });
        }
        this.renderer.setMode('map');
        this.camera = this.mapCamera;
      } else {
        if (!this.planCamera) {
          const [ex, ey, ez] = this.extent;
          this.planCamera = new MapCamera([-ex / 2, ex / 2, -ey / 2, ey / 2], [-ez / 2, ez / 2]);
          this.planCamera.reset(w / h, { w, h, left: AXES_LEFT, bottom: AXES_BOTTOM });
        }
        this.renderer.setMode('plan');
        this.camera = this.planCamera;
      }
      this.mode = info.kind === 'lonlat' ? 'map' : 'plan';
    }
    const flat = this.mode !== '3d';
    els.view3d.classList.toggle('on', !flat);
    els.view2d.classList.toggle('on', flat);
    els.view3d.setAttribute('aria-pressed', String(!flat));
    els.view2d.setAttribute('aria-pressed', String(flat));
    els.mapAxes.hidden = !flat;
    els.mapNotes.hidden = !flat;
    if (flat) {
      els.mapNotes.replaceChildren(...info.notes.map(n => { const p = document.createElement('span'); p.textContent = n + ' '; return p; }));
    }
    // Shading needs the surface's own normals, which the plan view keeps and the map does not.
    els.shading.disabled = this.mode === 'map';
    this.renderer.setShading(this.mode !== 'map' && els.shading.checked);
    this.occlusionKey = null;
    this.dirty = true;
    this._refreshScript();
    this._saveState();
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
    this._drawPick();
    this._requestProfile();
    this._refreshScript();
    this._saveState();
  }

  // --- facet pick and its time series ------------------------------------------------------------

  async pickAt(x, y) {
    const face = this.renderer.pick(this.camera, x, y);
    this.dirty = true;
    if (face < 0) {
      this.els.pickHint.textContent = 'No facet under the pointer.';
      return -1;
    }
    this.face = face;
    this.renderer.setHighlight(face);
    await this._loadSeries();
    return face;
  }

  async _restorePick(face) {
    if (face === this.face) return;
    if (face < 0) { this.clearPick(); return; }
    this.face = face;
    this.renderer.setHighlight(face);
    this.dirty = true;
    await this._loadSeries();
  }

  clearPick() {
    this.face = -1;
    this.series = null;
    this.renderer.setHighlight(-1);
    this.els.pickSection.hidden = true;
    this.els.pickMarker.hidden = true;
    this.profile = null;
    this.profileWant = this.profileShown = null;
    this.els.profileNone.hidden = true;
    this.els.pickHint.textContent = 'Click a facet to show its values through the run.';
    this.dirty = true;
    this._refreshScript();
    this._saveState();
  }

  async _loadSeries() {
    const face = this.face, field = this.fieldSpec.name, els = this.els;
    this.series = null;
    els.pickSection.hidden = false;
    els.pickFace.textContent = `Facet ${face.toLocaleString('en-US')}`;
    els.pickValue.textContent = 'Reading its values ...';
    els.pickStats.textContent = '';
    els.seriesPlot.getContext('2d').clearRect(0, 0, els.seriesPlot.width, els.seriesPlot.height);
    let series;
    try {
      series = await api.series(this.id, field, face);
    } catch (e) {
      if (this.closed || this.face !== face || this.fieldSpec.name !== field) return;
      els.pickValue.textContent = `Could not read the values of this facet: ${e.message || e}`;
      throw e;
    }
    if (this.closed || this.face !== face || this.fieldSpec.name !== field) return;
    const hours = Float64Array.from(series.steps, s => this.detail.elapsed_hours[s]);
    const index = new Map();
    series.steps.forEach((s, i) => index.set(s, i));
    let lo = Infinity, hi = -Infinity, nonFinite = 0;
    for (const v of series.values) {
      if (isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; } else nonFinite++;
    }
    this.series = { ...series, hours, index, lo, hi, nonFinite };
    els.pickHint.textContent = '';
    this._saveState();
    this._drawPick();
    this._requestProfile();
    this._refreshScript();
  }

  _drawPick() {
    const series = this.series, els = this.els;
    if (!series || series.face !== this.face || !this.fieldSpec || series.field !== this.fieldSpec.name) return;
    const i = series.index.get(this.step);
    const value = i === undefined ? null : series.values[i];
    const units = this.fieldSpec.units === null ? ' (units unknown)'
      : this.fieldSpec.units_display ? ` ${this.fieldSpec.units_display}` : '';
    els.pickValue.textContent = value === null
      ? `No stored frame at step ${this.step}.`
      : `${this.fieldSpec.label} at step ${this.step}: ${formatValue(value)}${units}`;
    const { lo, hi, nonFinite } = series;
    els.pickStats.textContent = (hi >= lo ? `Minimum ${formatValue(lo)}${units}, maximum ${formatValue(hi)}${units}` : 'No finite value') +
      ` over ${series.values.length} stored step${series.values.length === 1 ? '' : 's'}` +
      (nonFinite ? `, ${nonFinite} not finite.` : '.');
    drawSeries(els.seriesPlot, { hours: series.hours, values: series.values, ylabel: this.fieldSpec.axis_label,
      marker: { hours: this.detail.elapsed_hours[this.step], value } });
  }

  // --- temperature profile of the picked facet -----------------------------------------------

  // Asks for the profile at the picked facet and the step on screen. One request at a time; a
  // newer facet or step replaces the one waiting, so scrubbing never queues old profiles.
  _requestProfile() {
    const els = this.els, depth = this.detail.depth;
    if (this.face < 0) return;
    if (!depth || !depth.fields.length) {
      els.profileSection.hidden = true;
      els.profileNone.hidden = false;
      els.profileNone.textContent = 'This run wrote no depth frames (per-step temperature_z<depth>m fields, '
        + 'written with output.map_depths_per_step), so no temperature profile is shown.';
      return;
    }
    els.profileNone.hidden = true;
    els.profileSection.hidden = false;
    if (this.profileRangeFace !== this.face) this._loadProfileRange(this.face);
    this.profileWant = `${this.face}/${this.step}`;
    if (!this.profileBusy) this._pumpProfile();
  }

  // The facet's range through the run, so the temperature axis holds still while scrubbing.
  async _loadProfileRange(face) {
    this.profileRangeFace = face;
    this.profileRange = null;
    try {
      const range = await api.profileRange(this.id, face);
      if (this.closed || this.profileRangeFace !== face) return;
      this.profileRange = range;
    } catch (e) {
      if (this.closed || this.profileRangeFace !== face) return;
      this.profileRange = { lo: null, hi: null, method: `not read (${e.message || e}); the axis is fitted to each step` };
    }
    this._drawProfile();
  }

  async _pumpProfile() {
    this.profileBusy = true;
    try {
      while (this.profileWant && this.profileWant !== this.profileShown && !this.closed) {
        const key = this.profileWant, [face, step] = key.split('/').map(Number);
        let profile = null, error = null;
        try {
          profile = await api.profile(this.id, face, step);
        } catch (e) {
          error = e;
        }
        if (this.closed) return;
        // A reply for a facet other than the picked one is dropped and not marked shown, so
        // picking that facet again asks again.
        if (face !== this.face) continue;
        this.profileShown = key;
        this.profile = profile;
        if (error) {
          const els = this.els;
          els.profileStep.textContent = `Facet ${face.toLocaleString('en-US')} at step ${step}.`;
          els.profileBody.replaceChildren();
          els.profileNote.textContent = `Could not read the profile: ${error.message || error}`;
          drawProfile(els.profilePlot, { points: [], xlabel: 'Temperature (K)' });
          continue;
        }
        this._drawProfile();
      }
    } finally {
      this.profileBusy = false;
    }
  }

  _drawProfile() {
    const p = this.profile, els = this.els, depth = this.detail.depth;
    if (!p || p.face !== this.face) return;
    const rows = [], points = [];
    p.names.forEach((name, i) => {
      const surface = name === depth.surface;
      const v = p.values[i], written = p.written[i] === 1;
      const m = depth.manifest[name];
      // The manifest's sampled depth is exact; the field name rounds it to 1 mm.
      const z = surface ? 0 : (m && typeof m.resolved_m === 'number' ? m.resolved_m : depth.depth_m[depth.fields.indexOf(name)]);
      let why = surface ? (v === 50 ? 'surface temperature field; may be the 50 K fill' : 'surface temperature field') : '';
      if (m && typeof m.requested_m === 'number' && typeof m.resolved_m === 'number' && Math.abs(m.residual_m) > 0) {
        why = `asked for ${+m.requested_m.toPrecision(4)} m; sampled at the grid node at ${+m.resolved_m.toPrecision(4)} m`;
      } else if (m && m.on_node === false) {
        why = 'interpolated between grid nodes';
      } else if (m && m.on_node === true && z !== 0) {
        why = 'at a grid node';
      }
      if (!surface && z === 0 && !why) why = 'depth field at 0 m, the surface node';
      if (!written) why = 'no stored frame at this step';
      else if (!isFinite(v)) why = `${v} in the file`;
      else points.push({ depth: z, value: v, surface });
      rows.push([String(+z.toPrecision(4)), written ? formatValue(v) : '\u2014', why]);
    });
    els.profileStep.textContent = `Facet ${this.face.toLocaleString('en-US')} at step ${p.step}.`;
    const fit = els.profileFit.checked || !this.profileRange || this.profileRangeFace !== this.face
      || this.profileRange.lo === null;
    const widened = drawProfile(els.profilePlot, { points, xlabel: 'Temperature (K)', range: fit ? null : this.profileRange });
    els.profileBody.replaceChildren(...rows.map(([z, v, why]) => {
      const tr = document.createElement('tr');
      for (const [text, cls] of [[z, 'num'], [v, 'num'], [why, 'why']]) {
        const td = document.createElement('td'); td.textContent = text; td.className = cls; tr.appendChild(td);
      }
      return tr;
    }));
    const axis = fit ? 'The temperature axis is fitted to this step.'
      : `The temperature axis spans the ${this.profileRange.method}`
        + (widened ? ', widened at this step to a value outside it.' : '.');
    els.profileNote.textContent = `${axis} Depths are those the engine sampled, from its depth manifest or else the field names (to 1 mm). `
      + 'The dashed lines only join the written depths; the run holds no values between them. '
      + 'Depth frames are written only where the solver stored every facet and step, so they hold '
      + 'no fill values; the surface field may hold the 50 K fill.'
      + (depth.manifest_note ? ` ${depth.manifest_note}` : '');
  }

  // --- copy as script ------------------------------------------------------------------------------

  _refreshScript() {
    const els = this.els;
    if (!els.scriptSection || els.scriptSection.hidden || !this.fieldSpec || this.lo === undefined) return;
    const d = this.detail, depth = d.depth, s = this.step, hours = d.elapsed_hours[s];
    let profile = null;
    if (depth && depth.fields.length) {
      const names = [...(depth.surface ? [depth.surface] : []), ...depth.fields];
      const depths = [...(depth.surface ? [0] : []), ...depth.fields.map((n, i) => {
        const m = depth.manifest[n];
        return m && typeof m.resolved_m === 'number' ? m.resolved_m : depth.depth_m[i];
      })];
      profile = { names, depths };
    }
    els.scriptText.textContent = buildScript({
      run: { name: d.name, steps: d.steps }, field: this.fieldSpec, step: s, utc: d.utc[s],
      hours: hours.toFixed(hours < 100 ? 3 : 2), lo: this.lo, hi: this.hi, limits: this.limitsNote,
      colormap: this.colormaps.names[this.colormapRow], face: this.face, mode: this.mode, profile,
      frame: this.mapInfo && this.mapInfo.frame,
    });
  }

  async _copyScript() {
    const els = this.els;
    try {
      await navigator.clipboard.writeText(els.scriptText.textContent);
      els.scriptStatus.textContent = 'Copied.';
    } catch (e) {
      // Not silent: say what happened and select the text for a manual copy.
      const range = document.createRange();
      range.selectNodeContents(els.scriptText);
      const sel = window.getSelection(); sel.removeAllRanges(); sel.addRange(range);
      els.scriptStatus.textContent = `The browser refused the clipboard (${e.message || e}); the text is selected, copy it with the keyboard.`;
    }
  }

  _center(f) {
    const { vertices, faces } = this.meshArrays, c = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      const v = faces[3 * f + k] * 3;
      c[0] += vertices[v] / 3; c[1] += vertices[v + 1] / 3; c[2] += vertices[v + 2] / 3;
    }
    return c;
  }

  // Keeps the ring over the picked facet's center as the view moves. Once the view has been
  // still for a moment, the ring is hidden if the facet is behind other terrain.
  _placeMarker() {
    const els = this.els;
    clearTimeout(this.occlusionTimer);
    if (this.face < 0) { els.pickMarker.hidden = true; return; }
    const [w, h] = this._viewSize();
    const center = this.mode === 'map'
      ? [this.mapCenters[2 * this.face], this.mapCenters[2 * this.face + 1], 1] : this._center(this.face);
    const p = M4.project(this.camera.matrices(w / h).viewProj, center, w, h);
    els.pickMarker.hidden = !p;
    if (!p) return;
    els.pickMarker.style.transform = `translate(${p[0]}px, ${p[1]}px)`;
    // A map has no far side: the ring is shown wherever the center is in view.
    if (this.mode === 'map') { els.pickMarker.hidden = p[0] < 0 || p[1] < 0 || p[0] > w || p[1] > h; return; }
    // Tested again only when the view or the pick changed, not on a new step.
    const key = `${this.face} ${p[0]} ${p[1]} ${this.camera.distance}`;
    if (key !== this.occlusionKey) {
      els.pickMarker.hidden = false;
      this.occlusionTimer = setTimeout(() => { this.occlusionKey = key; this._checkOcclusion(p); }, 150);
    } else {
      els.pickMarker.hidden = this.occlusionHidden;
    }
  }

  // The facet seen at the ring's pixel must be the picked one, or within a few facet sizes or
  // pixels of it (a facet smaller than a pixel may not own the pixel at its own center).
  _checkOcclusion(p) {
    if (this.closed || this.face < 0) return;
    const seen = this.renderer.pick(this.camera, p[0], p[1]);
    this.occlusionHidden = false;
    if (seen === this.face) { this.els.pickMarker.hidden = false; return; }
    const a = this._center(this.face), b = seen >= 0 ? this._center(seen) : null;
    const { vertices, faces } = this.meshArrays, f = this.face;
    let edge = 0;
    for (let k = 0; k < 3; k++) {
      const i = faces[3 * f + k] * 3, j = faces[3 * f + (k + 1) % 3] * 3;
      edge = Math.max(edge, Math.hypot(vertices[i] - vertices[j], vertices[i + 1] - vertices[j + 1], vertices[i + 2] - vertices[j + 2]));
    }
    const eye = this.camera.eye(), [, h] = this._viewSize();
    const pixel = this.camera.pixelSize ? this.camera.pixelSize(h)
      : 2 * Math.hypot(a[0] - eye[0], a[1] - eye[1], a[2] - eye[2]) * Math.tan(this.camera.fov / 2) / h;
    const near = b && Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) <= Math.max(3 * edge, 3 * pixel);
    this.occlusionHidden = !near;
    this.els.pickMarker.hidden = !near;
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
          // No frame stored: draw nothing, and say so only in the note under the colorbar. The
          // run record states the missing frames once; nothing pops up or repeats while scrubbing.
          this.renderer.setNoData(true);
          this.shownValues = null;
          this._message(null);
          this._frameNote(true);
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
            this._frameNote(false);
            this.shownKey = key;
            this.dirty = true;
            continue;
          }
          if (this.closed) break;
          if (field !== this.fieldSpec.name) continue;
          this.renderer.setValues(frame.values);
          this.shownValues = frame.values;
          this._message(null);
          this._frameNote(false);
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
    // The device pixel ratio changes without a resize when the window moves to a display of
    // another pixel density or the zoom changes, and a ResizeObserver does not see that; without
    // this check the view kept the drawing-buffer size of the display it opened on.
    if ((window.devicePixelRatio || 1) !== this.appliedRatio) this._resize();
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
      const t0 = performance.now();
      this.renderer.render(this.camera);
      if (this.onDraw) this.onDraw(performance.now() - t0);   // client diagnostics (diagnostics.js)
      if (this.mode !== '3d') this._drawAxes();
      this._placeMarker();
    }
  }

  // --- layout ------------------------------------------------------------------------------------

  _viewSize() {
    const r = this.els.view.getBoundingClientRect();
    return [Math.max(1, Math.floor(r.width)), Math.max(1, Math.floor(r.height))];
  }

  _resize() {
    if (!this.renderer) return;
    const [w, h] = this._viewSize();
    this.appliedRatio = window.devicePixelRatio || 1;
    this.renderer.resize(w, h, Math.min(this.appliedRatio, MAX_DPR));
    this.dirty = true;
  }

  _resetCamera() {
    const [w, h] = this._viewSize();
    this.camera.reset(w / h, { w, h, left: AXES_LEFT, bottom: AXES_BOTTOM });
  }

  _drawAxes() {
    const info = this.mapInfo;
    drawMapAxes(this.els.mapAxes, this.camera, { kind: info.kind, x_label: info.x_label, y_label: info.y_label,
      scale: info.kind === 'plan' ? info.meters_per_unit : 1 }, this.dark);
  }

  _message(text) {
    this.els.viewMessage.textContent = text || '';
    this.els.viewMessage.hidden = !text;
  }

  // The note under the colorbar for a field that lacks frames. Its text depends on the field
  // only, and its space is kept while the field is shown, so playing does not shift the panel.
  _frameNote(noFrame) {
    const note = this.els.frameNote, spec = this.fieldSpec;
    if (!note) return;
    if (!spec || !this.writtenSteps) {
      note.hidden = true;
      return;
    }
    note.textContent = `No stored frame at this step (${spec.label}: ${spec.written} of ${this.detail.steps} ` +
      'steps stored; see the run record). The view is drawn without colors; nothing is interpolated.';
    note.hidden = false;
    note.style.visibility = noFrame ? 'visible' : 'hidden';
  }
}

// Seven significant digits, about the precision of a float32 value.
export function formatValue(v) {
  if (!isFinite(v)) return String(v);
  return Math.abs(v) >= 1e6 || (v !== 0 && Math.abs(v) < 1e-3) ? v.toExponential(6) : String(+v.toPrecision(7));
}
