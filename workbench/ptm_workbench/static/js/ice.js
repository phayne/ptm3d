// The Ice stability page: the run's own ice products, read in the server with ptm.runs Run.stat
// at the retention age of 1 Gyr, which refuses a product its record does not vouch for. Water ice
// is stable where a model layer still holds ice after that age. Two maps, in 3-D and on the map
// or plan view: the depth of the ice table below the surface, with facets that keep no ice within
// the column in gray, and the retention class, with a categorical legend. A refused or absent
// product is listed with the reason and nothing is drawn in its place.

import { api } from './api.js';
import { drawColorbar } from './colorbar.js';
import { TEXTURE_WIDTH } from './renderer.js';
import { RunViewer, formatValue } from './viewer.js';

// Single-hue ramp, light (shallow) to dark (deep): steps 250 to 700 of the blue ramp.
const DEPTH_STOPS = ['#86b6ef', '#3987e5', '#256abf', '#184f95', '#0d366b'];
const NONE_COLOR = '#bdbcb6';    // no stable ice within the column: an absence, drawn neutral
// Class codes of ice_retention_class.bin (src/cpp/ice/ice_retention.h), in legend order. Top
// layer (0) and at depth (1) take categorical slots 1 and 2; class 3, top layer with a surface
// too cold for a representable rate, is a lighter shade of class 0; "none" is neutral gray. Not evaluated (255)
// and any code the engine does not write are NaN on screen, drawn in the renderer's magenta.
const CLASS_ORDER = [0, 3, 1, 2];
const CLASS_COLORS = ['#2a78d6', '#86b6ef', '#eb6834', NONE_COLOR];
const NAN_COLOR = '#ff00ff';

function hexRgb(hex) {
  return [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
}

// Depth colormap row: entries 0-254 run through the ramp, entry 255 is the "none" gray. With
// hi = zBot * 255 / 254 every depth in [0, zBot] lands on entries 0-254, and +Infinity (put on
// the facets of class 2) on entry 255.
function depthRow() {
  const stops = DEPTH_STOPS.map(hexRgb), rgb = new Array(768);
  for (let i = 0; i < 255; i++) {
    const x = i / 254 * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(x)), f = x - k;
    for (let c = 0; c < 3; c++) rgb[3 * i + c] = Math.round(stops[k][c] * (1 - f) + stops[k + 1][c] * f);
  }
  hexRgb(NONE_COLOR).forEach((v, c) => { rgb[3 * 255 + c] = v; });
  return rgb;
}

// Class colormap row: with lo = 0 and hi = 3, index k lands on entry round(k * 85), and entry i
// belongs to class index round(i * 3 / 255), so each index gets one flat color.
function classRow() {
  const rgb = new Array(768), colors = CLASS_COLORS.map(hexRgb);
  for (let i = 0; i < 256; i++) {
    const k = Math.round(i * (CLASS_ORDER.length - 1) / 255);
    for (let c = 0; c < 3; c++) rgb[3 * i + c] = colors[k][c];
  }
  return rgb;
}

const PRODUCT_TEXT = {
  ice_depth: 'Depth to retained ice (the ice table)',
  ice_retention_class: 'Retention class',
  ice_table_layer: 'Layer of the ice table (shown for a picked facet)',
  ice_exposed_loss_tau: 'Exposed ice lost in the age (shown for a picked facet)',
};

// Mean solar day and year of a body [days], to compare with the averaging window of the rates.
const SOLAR_DAY_DAYS = { Moon: 29.53 };
const YEAR_DAYS = { Moon: 365.26 };

// Three significant digits: the readout, not the value as written.
function short(v) {
  return Math.abs(v) >= 1e4 || (v !== 0 && Math.abs(v) < 1e-3) ? v.toExponential(2) : String(+v.toPrecision(3));
}

export class IceViewer extends RunViewer {
  constructor(els, colormaps, options) {
    const names = [...colormaps.names, 'ice depth', 'ice class'];
    const rgb = { ...colormaps.rgb, 'ice depth': depthRow(), 'ice class': classRow() };
    super(els, { ...colormaps, names, rgb }, options);
    this.depthRowIndex = names.length - 2;
    this.classRowIndex = names.length - 1;
    this.raw = {};
    this.rawPromises = new Map();
  }

  async _loadDetail(id) {
    const [detail, summary] = await Promise.all([api.run(id), api.ice(id)]);
    this.summary = summary;
    this._fillHeader(detail);
    const status = Object.fromEntries(summary.products.map(p => [p.field, p]));
    const fields = [];
    const cls = status.ice_retention_class, depth = status.ice_depth;
    if (depth.status === 'shown') {
      if (cls.status !== 'shown') {
        depth.status = 'refused';
        depth.reason = 'the depth map needs ice_retention_class.bin to tell facets with no ice within the column '
          + `(which hold the column bottom) from a depth, and that file was not read: ${cls.reason}`;
      } else if (summary.z_bot_m === null) {
        depth.status = 'refused';
        depth.reason = 'the record gives no column bottom (z_bot), so the depth scale is unknown';
      } else {
        fields.push({ name: 'ice_depth', label: 'Depth to retained ice', axis_label: 'Depth of the ice table below the surface after 1 Gyr (m)',
          units: 'm', units_display: 'm', complete: true, kind: 'depth' });
      }
    }
    if (cls.status === 'shown') {
      fields.push({ name: 'ice_retention_class', label: 'Retention class', axis_label: 'Retention class', units: '',
        units_display: '', complete: true, kind: 'class' });
    }
    this._fillProducts();
    if (!fields.length) {
      const why = summary.products.filter(p => p.status !== 'shown')
        .map(p => `${p.field}.bin ${p.status === 'absent' ? 'absent' : 'refused'}: ${p.reason.replace(/\.$/, '')}.`).join(' ');
      throw new Error(`No ice map for ${detail.name}. ${why}`);
    }
    detail.fields = fields;
    return detail;
  }

  async open(id) {
    const els = this.els;
    els.iceSection.hidden = false;
    els.iceBack.href = `#/run/${id}`;
    els.scriptSection.hidden = true;
    els.pickHint.textContent = 'Click a facet to show its depth to stable ice.';
    await super.open(id);
  }

  // --- header: what the product is ------------------------------------------------------------

  _fillHeader(detail) {
    const s = this.summary, r = s.record, els = this.els;
    const first = detail.utc[0], last = detail.utc[detail.steps - 1];
    const hours = detail.elapsed_hours;
    const days = (hours[detail.steps - 1] - hours[0]) / 24;
    const solarDay = SOLAR_DAY_DAYS[r.body];
    const parts = [];
    this.shortWindow = false;
    if (Object.keys(r).length) {
      parts.push(`Ice stability, retention criterion: ${s.volatile} is stable where a model layer still holds ice `
        + `after ${s.age_gyr} Gyr of ice-table retreat (record: ${r.criterion || 'criterion not stated'}; age_gyr ${r.age_gyr || 'not stated'}). `
        + 'The ice table is still retreating at that age: this is retained ice, not an equilibrium ice table.');
      parts.push('No flux threshold: the legacy flux threshold is not used. The cuts are the age, the column bottom z_bot '
        + '(below it the result is censored) and the thickness of the top layer (top layer or at depth).');
      parts.push(`Depth increases downward from the surface (0 m), in meters. The column holds the top layer from 0 to `
        + `${s.top_layer_mm === null ? '(not recorded)' : formatValue(s.top_layer_mm) + ' mm'} and ends at z_bot = `
        + `${s.z_bot_m === null ? '(not recorded)' : formatValue(s.z_bot_m) + ' m'}. Where the ice table passes z_bot within the age, `
        + 'the run keeps no stable ice within the column; that is a lower bound on the depth, not a depth.');
      parts.push(`Starting inventory: ${r.inventory || 'not stated'}. Body: ${r.body || 'not stated'}. `
        + `Transport: ${r.transport_length || 'not stated'}. Below its deep value the porosity does not decrease further with the `
        + 'weight of the overburden, and the transport length is constant, so the deeper ice-table depths are provisional.');
      const samples = r.n_samples ? `${r.n_samples} samples` : 'samples not recorded';
      const stepNote = r.n_samples && Number(r.n_samples) !== detail.steps ? `; the run has ${detail.steps} output steps` : '';
      parts.push(`Sublimation rates are the run's own means over its output window, ${first} to ${last} UTC, `
        + `${short(days)} days (${samples}${stepNote}). The ${s.age_gyr} Gyr retention extrapolates that mean rate, `
        + 'and the rate is exponential in temperature.');
      // The window length is the engine's time axis (elapsed time); the UTC strings are labels.
      // Labels that span another length are stated, not silently printed beside it.
      const asUtc = t => Date.parse(/(Z|[+-]\d\d:?\d\d)$/.test(t) ? t : `${t}Z`);
      const labelDays = (asUtc(last) - asUtc(first)) / 86400e3;
      const stepDays = detail.steps > 1 ? days / (detail.steps - 1) : 0;
      if (!Number.isFinite(labelDays)) {
        parts.push('The UTC labels could not be read as times; the window length is from the elapsed time.');
      } else if (Math.abs(labelDays - days) > stepDays + 1e-9) {
        parts.push(`The UTC labels span ${short(labelDays)} days, not ${short(days)}; the window length is from the `
          + 'elapsed time.');
      }
      // Sums over one sample per output step, plus the initial one, cover the window; other counts do not say which
      // span they cover.
      if (r.n_samples && Math.abs(Number(r.n_samples) - detail.steps) > 1) {
        parts.push(`The record's ${r.n_samples} samples and the run's ${detail.steps} output steps differ by more than `
          + 'one, so the span the mean rates cover is not established from the folder.');
      }
      if (solarDay && days < solarDay) {
        this.shortWindow = true;
        parts.push(`WARNING: the window is shorter than one solar day of the ${r.body} (${solarDay} days), so these rates are `
          + 'neither a diurnal nor a seasonal mean; depths and classes may differ several-fold from a long-term mean.');
      } else if (!solarDay) {
        parts.push('A window shorter than the body\'s solar day or year is not a diurnal or seasonal mean.');
      } else if (!(days >= YEAR_DAYS[r.body])) {
        parts.push('A window shorter than a year is not a seasonal mean.');
      }
      parts.push(`Only ${s.volatile}: the engine's retention criterion models no other volatile.`);
    } else {
      parts.push(`No ice product of this run was verified against statistics/ice_retention.txt, so nothing is stated about its criterion.`);
    }
    els.iceHead.textContent = parts.join(' ');
    els.iceHead.classList.toggle('warn', this.shortWindow);
    els.iceRecord.textContent = Object.entries(r).map(([k, v]) => `${k}: ${v}`).join('\n') || '(no verified record)';
    els.iceLegacy.hidden = !s.legacy_flux;
    els.iceLegacy.textContent = s.legacy_flux
      ? 'The run also holds statistics/ice_depth_flux.bin, the legacy flux-threshold depth. It is not ice stability under '
        + 'the retention criterion and is not drawn here.' : '';
  }

  _fillProducts() {
    const els = this.els;
    els.iceProducts.replaceChildren(...this.summary.products.map(p => {
      const li = document.createElement('li');
      const what = `${PRODUCT_TEXT[p.field]} (${p.field}.bin): `;
      if (p.status === 'shown') {
        li.textContent = what + `read with Run.stat; ${p.provenance.verified_by}. The record describes it as: ${p.provenance.meaning || '(not described)'}.`;
      } else {
        li.className = 'refused';
        li.textContent = what + (p.status === 'absent' ? 'not in the run. ' : 'REFUSED, not drawn. ') + p.reason;
      }
      return li;
    }));
  }

  // --- the two maps -------------------------------------------------------------------------------

  async _setField(name) {
    const spec = this.detail.fields.find(f => f.name === name);
    this.fieldSpec = spec;
    this.writtenSteps = null;
    this.prefetched.clear();
    this.colormapRow = spec.kind === 'depth' ? this.depthRowIndex : this.classRowIndex;
    this.renderer.setColormap(this.colormapRow);
    if (spec.kind === 'depth') this._setLimits(0, this.summary.z_bot_m * 255 / 254, '');
    else this._setLimits(0, CLASS_ORDER.length - 1, '');
    this.shownKey = null;
    this.requestStep(this.step);
    if (this.face >= 0) await this._loadSeries();
  }

  _setLimits(lo, hi) {
    this.lo = lo; this.hi = hi;
    this.limitsNote = 'fixed by the product';
    this.renderer.setLimits(lo, hi);
    this._colorbar();
    this.dirty = true;
    this._saveState();
  }

  async _autoLimits() {}

  _raw(field) {
    let p = this.rawPromises.get(field);
    if (!p) {
      p = api.iceValues(this.id, field, TEXTURE_WIDTH).then(frame => {
        this.raw[field] = frame.values.subarray(0, frame.faces);
        return frame.values;
      });
      this.rawPromises.set(field, p);
      p.catch(() => this.rawPromises.delete(field));
    }
    return p;
  }

  // The values drawn: depths with +Infinity on facets of class 2 (the gray entry), or each class
  // code turned into its legend index, NaN for 255 and any code the engine does not write.
  _fetch(field) {
    const key = `${field}/0`;
    let p = this.prefetched.get(key);
    if (!p) {
      p = Promise.all([this._raw(field), this._raw('ice_retention_class')]).then(([values, codes]) => {
        const shown = new Float32Array(values.length);
        if (field === 'ice_depth') {
          // Class 2 is the gray entry; a depth is drawn only for classes 0, 1 and 3, so 255 and
          // any code the engine does not write are NaN (magenta), never a depth.
          shown.set(values);
          for (let i = 0; i < this.detail.faces; i++) {
            const c = codes[i];
            if (c === 2) shown[i] = Infinity;
            else if (c !== 0 && c !== 1 && c !== 3) shown[i] = NaN;
          }
        } else {
          for (let i = 0; i < this.detail.faces; i++) {
            const k = CLASS_ORDER.indexOf(codes[i]);
            shown[i] = k >= 0 ? k : NaN;
          }
        }
        return { values: shown, field, step: 0 };
      });
      this.prefetched.set(key, p);
      p.catch(() => {});
    }
    return p;
  }

  // --- legend --------------------------------------------------------------------------------------

  _colorbar() {
    const els = this.els, spec = this.fieldSpec;
    if (!spec || !this.summary) return;
    const counts = this.summary.counts;
    const byCode = counts ? Object.fromEntries(counts.classes.map(c => [c.code, c])) : {};
    const row = (color, text, c) => {
      const li = document.createElement('li');
      const sw = document.createElement('span');
      sw.className = 'swatch';
      sw.style.background = color;
      const label = document.createElement('span');
      label.textContent = text;
      li.append(sw, label);
      if (c) {
        const n = document.createElement('span');
        n.className = 'count';
        n.textContent = `${c.facets.toLocaleString('en-US')} facet${c.facets === 1 ? '' : 's'}` + (c.area_fraction === null ? '' : `, ${(100 * c.area_fraction).toFixed(1)}% of the area`);
        li.append(n);
      }
      return li;
    };
    const items = [];
    const zBot = this.summary.z_bot_m;
    const noneText = `No stable ice within the column (ice table below z_bot = ${formatValue(zBot)} m after ${this.summary.age_gyr} Gyr)`;
    if (spec.kind === 'depth') {
      els.colorbar.hidden = false;
      const rgb = this.colormaps.rgb['ice depth'], bar = new Array(768);
      // The bar spans 0 to z_bot over entries 0-254 only; entry 255 is the gray class below.
      for (let i = 0; i < 256; i++) { const j = Math.round(i * 254 / 255); for (let c = 0; c < 3; c++) bar[3 * i + c] = rgb[3 * j + c]; }
      drawColorbar(els.colorbar, bar, 0, zBot, spec.axis_label);
      items.push(row(NONE_COLOR, noneText, byCode[2]));
      items.push(row(NAN_COLOR, 'Not evaluated (no value)', byCode[255]));
      if (counts && counts.unknown_codes) {
        items.push(row(NAN_COLOR, 'A class code the engine does not write (no depth drawn)', { facets: counts.unknown_codes, area_fraction: null }));
      }
    } else {
      els.colorbar.hidden = true;
      const text = {
        0: 'Retained in the top layer' + (this.summary.top_layer_mm === null ? '' : ` (0 to ${formatValue(this.summary.top_layer_mm)} mm)`),
        3: 'Retained in the top layer; the surface stayed below about 56 K throughout the window (rate too small to represent)',
        1: 'Retained at depth: the ice table is below the top layer',
        2: noneText,
      };
      CLASS_ORDER.forEach((code, k) => items.push(row(CLASS_COLORS[k], text[code], byCode[code])));
      items.push(row(NAN_COLOR, 'Not evaluated (no valid sublimation-rate sums)', byCode[255]));
      if (counts && counts.unknown_codes) {
        items.push(row(NAN_COLOR, 'A class code the engine does not write (not interpreted)', { facets: counts.unknown_codes, area_fraction: null }));
      }
    }
    els.iceLegend.replaceChildren(...items);
    const note = !counts ? '' : counts.agree_with_record
      ? 'Facet counts per class equal those in the record.'
      : counts.recorded ? 'WARNING: facet counts per class differ from those in the record.' : 'The record gives no class counts to check against.';
    const p = document.createElement('li');
    p.className = counts && !counts.agree_with_record ? 'warn' : 'muted';
    p.textContent = `${note} Colors are not interpolated between facets; each facet has one value.`;
    els.iceLegend.append(p);
  }

  // --- picked facet --------------------------------------------------------------------------------

  async _loadSeries() {
    const face = this.face, els = this.els;
    els.pickSection.hidden = false;
    els.pickFace.textContent = `Facet ${face.toLocaleString('en-US')}`;
    els.pickValue.textContent = 'Reading its values ...';
    els.pickStats.textContent = '';
    const shown = this.summary.products.filter(p => p.status === 'shown').map(p => p.field);
    const results = await Promise.allSettled(shown.map(f => this._raw(f)));
    if (this.closed || this.face !== face) return;
    results.forEach((r, i) => { if (r.status === 'rejected') this.raw[shown[i]] = undefined; });
    this.series = { face };
    els.pickHint.textContent = '';
    this._saveState();
    this._drawPick();
  }

  _drawPick() {
    const els = this.els, face = this.face, s = this.summary;
    if (face < 0 || !this.series || this.series.face !== face) return;
    const at = f => (this.raw[f] ? this.raw[f][face] : undefined);
    const depth = at('ice_depth'), code = at('ice_retention_class'), layer = at('ice_table_layer');
    const loss = at('ice_exposed_loss_tau');
    const age = `${s.age_gyr} Gyr`, m = v => `${short(v)} m`;
    // Below 1 nm a retreat is no measurable retreat; the value as written is in the line below.
    const NM = 1e-9;
    const layerText = layer === undefined ? '' : ` (layer ${formatValue(layer)})`;
    const lossText = loss === undefined ? ''
      : ` Exposed ice at this surface would lose ${loss < NM ? 'under 1 nm' : m(loss)} in ${age}.`;
    let text;
    if (code === undefined) text = 'The retention class was not read, so the depth is not interpreted.';
    else if (code === 0 || code === 3) {
      text = `Water ice retained in the top layer after ${age} (pore ice, not exposed frost): ice table `
        + (depth === undefined ? '(depth not read)' : depth < NM ? `at the surface (retreat under 1 nm in ${age})` : `at ${m(depth)} below the surface`)
        + `${layerText}.`
        + (code === 3 ? ' The surface stayed below about 56 K throughout the window, a rate too small to represent.' : '')
        + lossText;
    } else if (code === 1) {
      text = `Depth to retained ice (the ice table) after ${age}: ${depth === undefined ? '(depth not read)' : m(depth)} below the surface${layerText}.`;
    } else if (code === 2) {
      text = `No stable ice within the column: the ice table passes the column bottom, z_bot = ${m(s.z_bot_m)}, within ${age}. `
        + `The file holds ${depth === undefined ? 'z_bot' : m(depth)} here, a lower bound, not a depth.`;
    } else if (code === 255) {
      text = 'Not evaluated: the run has no valid sublimation-rate sums for this facet, so it has no ice value.';
    } else {
      text = `Class code ${formatValue(code)} is not one the engine writes; it is not interpreted.`;
    }
    els.pickValue.textContent = text;
    const raw = [['ice_depth', depth], ['ice_retention_class', code], ['ice_table_layer', layer], ['ice_exposed_loss_tau', loss]]
      .map(([f, v]) => `${f}.bin ${v === undefined ? 'not read' : formatValue(v)}`);
    els.pickStats.textContent = `Values as written: ${raw.join(', ')}.`;
  }

  _requestProfile() {}

  _refreshScript() {}

  _loadRecord() {}

  // A statistics product has one value per facet, not one per step.
  requestStep() {
    this.step = 0;
    this._stepLabel();
    this._pump();
  }

  _stepLabel() {
    this._drawPick();
  }

  // The field, view and pick are kept per run; nothing else applies here.
  _stateKey() { return `ptm-workbench-ice-${this.id}`; }

  _saveState() {
    if (this.restoring || this.closed || !this.fieldSpec) return;
    localStorage.setItem(this._stateKey(), JSON.stringify({ field: this.fieldSpec.name, mode: this.mode, face: this.face }));
  }

  close() {
    super.close();
    this.els.iceSection.hidden = true;
    this.els.colorbar.hidden = false;
  }
}
