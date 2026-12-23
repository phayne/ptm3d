// The Compare page: B - A of one field on run A's mesh, from ptm.compare in the server, with a
// diverging colormap and limits symmetric about 0. A picked facet shows both runs' series.
// Steps pair one to one when the two time axes are equal. Otherwise ptm.compare's reason is
// shown and nothing is drawn until the user gives a pair of steps, which sets a fixed offset
// between the two runs' steps; nothing is interpolated in time.

import { api, ApiError } from './api.js';
import { drawSeries } from './series.js';
import { TEXTURE_WIDTH } from './renderer.js';
import { RunViewer, formatValue } from './viewer.js';

const DIVERGING = 'coolwarm';

export class CompareViewer extends RunViewer {
  constructor(els, colormaps, options, idB) {
    super(els, colormaps, options);
    this.idB = idB;
    this.offset = null;
    this.diffInfo = new Map();
    const row = colormaps.names.indexOf(DIVERGING);
    this.colormapRow = row >= 0 ? row : 0;
  }

  async _loadDetail(idA) {
    const [detail, detailB, check] = await Promise.all([api.run(idA), api.run(this.idB), api.compareCheck(idA, this.idB)]);
    this.detailB = detailB;
    this.check = check;
    this.offset = check.times_equal ? 0 : null;
    // Only fields both runs hold; the label names the difference, the series keep the field's.
    detail.fields = detail.fields.filter(f => check.fields.includes(f.name)).map(f => ({
      ...f, series_label: f.axis_label, complete: true, steps: null,
      label: `Difference in ${f.label}, B - A`,
      axis_label: `B - A, ${f.axis_label}`,
    }));
    return detail;
  }

  async open(idA) {
    const els = this.els;
    els.scriptSection.hidden = true;
    await super.open(idA);
    if (this.closed) return;
    const c = this.check, a = c.a, b = c.b;
    els.name.textContent = 'B - A';
    els.facts.textContent = `A: ${a.name} (${a.steps} steps). B: ${b.name} (${b.steps} steps). `
      + `${a.faces.toLocaleString('en-US')} facets, the same mesh in both (sha256 ${c.mesh_sha256.slice(0, 12)}...).`;
    els.compareSection.hidden = false;
    this._on(els.pairApply, 'click', () => this._applyPair());
    this._showPairing();
    this._loadRecords();
  }

  // What each folder records about how its run was made: an incomplete run, another engine or
  // another view-factor route changes what B - A means, so differences are flagged.
  async _loadRecords() {
    const els = this.els, base = els.facts.textContent;
    let ra, rb;
    try {
      [ra, rb] = await Promise.all([api.record(this.id), api.record(this.idB)]);
    } catch (e) {
      if (!this.closed) els.facts.textContent = `${base} Run records not read: ${e.message || e}`;
      return;
    }
    if (this.closed) return;
    const line = (tag, r) => {
      const missing = r.frames.filter(f => f.found !== f.expected);
      return `${tag}: ${missing.length ? `INCOMPLETE (${missing.map(f => `${f.field} ${f.found}/${f.expected}`).join(', ')})` : 'frames complete'}; `
        + `engine ${r.engine}; view factors ${r.view_factors}.`;
    };
    const notes = [];
    if (ra.engine !== rb.engine) notes.push('The two runs record different engines.');
    if (ra.view_factors !== rb.view_factors) notes.push('The two runs record different view-factor routes.');
    if (!ra.complete || !rb.complete) notes.push('A run is incomplete: steps without frames cannot be compared.');
    els.facts.textContent = `${base} ${line('A', ra)} ${line('B', rb)}${notes.length ? ' ' + notes.join(' ') : ''}`;
    els.facts.classList.toggle('warn', notes.length > 0);
  }

  _showPairing() {
    const els = this.els, c = this.check;
    if (c.times_equal) {
      els.compareHead.textContent = 'The two time axes are equal, so step i of A is compared with step i of B.';
      els.compareRefusal.hidden = true;
      els.comparePair.hidden = true;
      return;
    }
    els.comparePair.hidden = false;
    els.compareRefusal.hidden = false;
    els.compareRefusal.textContent = `ptm.compare: ${c.times_reason}`;
    els.compareHead.textContent = this.offset === null
      ? `A runs ${c.a.first_utc} to ${c.a.last_utc} UTC, B ${c.b.first_utc} to ${c.b.last_utc} UTC. `
        + 'Give a pair of steps below; nothing is compared until then.'
      : `Paired by hand: step s of A with step s ${this.offset < 0 ? '-' : '+'} ${Math.abs(this.offset)} of B.`;
  }

  _applyPair() {
    const els = this.els;
    const sa = parseInt(els.pairA.value, 10), sb = parseInt(els.pairB.value, 10);
    if (!(sa >= 0 && sa < this.detail.steps && sb >= 0 && sb < this.detailB.steps)) {
      els.compareRefusal.hidden = false;
      els.compareRefusal.textContent = `Not paired: the step of A must be 0 to ${this.detail.steps - 1} and the step of B 0 to ${this.detailB.steps - 1}.`
        + (this.check.times_reason ? ` ptm.compare: ${this.check.times_reason}` : '');
      return;
    }
    this.offset = sb - sa;
    this.prefetched.clear();
    this.diffInfo.clear();
    this.limitsFixed = false;
    this.shownKey = null;
    this._showPairing();
    this.requestStep(sa);
    if (this.face >= 0) this._loadSeries().catch(e => this.onError(e));
  }

  async _setField(name) {
    const spec = this.detail.fields.find(f => f.name === name);
    this.fieldSpec = spec;
    this.writtenSteps = null;
    this.prefetched.clear();
    this.limitsFixed = false;
    this.els.fieldNote.textContent = spec.note || '';
    this.els.fieldNote.hidden = !spec.note;
    // Limits until the first difference arrives; replaced by the symmetric ones then.
    this._setLimits(-1, 1, 'Waiting for the first difference.');
    this.shownKey = null;
    this.requestStep(this.step);
    if (this.face >= 0) await this._loadSeries();
  }

  _symmetric(info) {
    this.limitsFixed = true;
    this._setLimits(-info.limit, info.limit, `Auto: ${info.limit_method}; ${info.n_beyond_limit.toLocaleString('en-US')} facets beyond, drawn in the end colors.`);
  }

  async _autoLimits() {
    const info = this.diffInfo.get(`${this.fieldSpec.name}/${this.step}`);
    if (info) { this._symmetric(info); return; }
    this.els.limitsMethod.textContent = `Limits not changed: there is no difference at step ${this.step} to fit them to.`;
    this.els.limitsMethod.classList.add('warn');
  }

  _pairOf(step) {
    if (this.offset === null) return null;
    return step + this.offset;
  }

  _fetch(field, step) {
    const key = `${field}/${step}`;
    let p = this.prefetched.get(key);
    if (!p) {
      const sb = this._pairOf(step), nB = this.detailB.steps;
      if (sb === null) {
        p = Promise.reject(new ApiError(409, 'No step of B is paired with A: the time axes differ. Give a pair of steps in the panel.'));
      } else if (sb < 0 || sb >= nB) {
        p = Promise.reject(new ApiError(404, `Step ${step} of A pairs with step ${sb} of B, and B has steps 0 to ${nB - 1} only.`));
      } else {
        // On unequal time axes every pair is the user's, even (s, s).
        p = api.compareFrame(this.id, this.idB, field, step, sb, TEXTURE_WIDTH, !this.check.times_equal).then(frame => {
          this.diffInfo.set(key, frame.info);
          if (!this.closed && this.fieldSpec.name === field) {
            if (!this.limitsFixed) this._symmetric(frame.info);
            if (step === this.step) this._showStats();
          }
          return frame;
        });
      }
      this.prefetched.set(key, p);
      p.catch(() => {});
    }
    return p;
  }

  _stepLabel() {
    super._stepLabel();
    const sb = this._pairOf(this.step), d = this.detailB;
    this.els.stepLabel.textContent += sb === null ? '   B: not paired'
      : sb >= 0 && sb < d.steps ? `   B: step ${sb}, ${d.utc[sb]} UTC` : `   B: step ${sb} (outside B)`;
    this._showStats();
  }

  _showStats() {
    const els = this.els;
    if (!els.compareStats || !this.fieldSpec) return;
    const info = this.diffInfo.get(`${this.fieldSpec.name}/${this.step}`);
    if (!info) { els.compareStats.textContent = ''; return; }
    const u = this.fieldSpec.units_display ? ` ${this.fieldSpec.units_display}` : '';
    const f = v => (v === null ? 'none' : formatValue(v) + u);
    const dt = info.dt_seconds === null ? '' : `, ${formatValue(info.dt_seconds / 3600)} h apart`;
    const fill = info.n_at_fill_a === null ? ''
      : ` Facets at exactly 50 K, the engine's fill for a temperature it could not compute (a real temperature can equal it): A ${info.n_at_fill_a.toLocaleString('en-US')}, B ${info.n_at_fill_b.toLocaleString('en-US')}.`;
    els.compareStats.textContent = `${info.selection}: A at ${info.utc_a} UTC, B at ${info.utc_b} UTC${dt}. `
      + `Over ${info.n_finite.toLocaleString('en-US')} of ${info.n_faces.toLocaleString('en-US')} facets with a finite difference: `
      + `mean ${f(info.mean)}, area-weighted mean ${f(info.area_weighted_mean)}, median ${f(info.median)}, `
      + `5th to 95th percentile ${f(info.p5)} to ${f(info.p95)}, minimum ${f(info.min)}, maximum ${f(info.max)}. `
      + (info.n_nonfinite ? `${info.n_nonfinite.toLocaleString('en-US')} facets have no finite difference and are drawn in magenta `
        + `(not finite in A: ${info.n_nonfinite_a.toLocaleString('en-US')}; in B: ${info.n_nonfinite_b.toLocaleString('en-US')}). ` : '')
      + (info.exact ? 'Each difference is exact (computed in float64 from the float32 values written). ' : 'Some differences are rounded once in float64. ')
      + fill;
  }

  _requestProfile() {
    const els = this.els;
    if (this.face < 0) return;
    els.profileSection.hidden = true;
    els.profileNone.hidden = false;
    els.profileNone.textContent = 'Temperature profiles are not compared here; open run A or B for them.';
  }

  _refreshScript() {}

  _loadRecord() {}

  // A comparison is not restored: its limits follow the difference at the first step shown.
  _savedState() { return {}; }

  _saveState() {}

  async _loadSeries() {
    const face = this.face, field = this.fieldSpec.name, els = this.els;
    this.series = null;
    els.pickSection.hidden = false;
    els.pickFace.textContent = `Facet ${face.toLocaleString('en-US')}`;
    els.pickValue.textContent = 'Reading its values in A and B ...';
    els.pickStats.textContent = '';
    let sa, sb;
    try {
      [sa, sb] = await Promise.all([api.series(this.id, field, face), api.series(this.idB, field, face)]);
    } catch (e) {
      if (this.closed || this.face !== face || this.fieldSpec.name !== field) return;
      els.pickValue.textContent = `Could not read the values of this facet: ${e.message || e}`;
      throw e;
    }
    if (this.closed || this.face !== face || this.fieldSpec.name !== field) return;
    const shift = this.check.offset_hours;
    const pack = (s, hoursOf, add) => {
      const index = new Map();
      s.steps.forEach((st, i) => index.set(st, i));
      return { ...s, hours: Float64Array.from(s.steps, st => hoursOf[st] + add), index };
    };
    this.series = { face, field, a: pack(sa, this.detail.elapsed_hours, 0), b: pack(sb, this.detailB.elapsed_hours, shift) };
    els.pickHint.textContent = '';
    this._drawPick();
  }

  _drawPick() {
    const series = this.series, els = this.els;
    if (!series || series.face !== this.face || !this.fieldSpec || series.field !== this.fieldSpec.name) return;
    const valueAt = (s, step) => { const i = step === null ? undefined : s.index.get(step); return i === undefined ? null : s.values[i]; };
    const stepB = this._pairOf(this.step);
    const va = valueAt(series.a, this.step), vb = valueAt(series.b, stepB);
    const u = this.fieldSpec.units_display ? ` ${this.fieldSpec.units_display}` : '';
    const show = v => (v === null ? 'not written' : formatValue(v) + u);
    // Both are float32 values; their difference in JavaScript's float64 is the one ptm.compare computes.
    const diff = va !== null && vb !== null ? formatValue(vb - va) + u : 'none';
    els.pickValue.textContent = `A at step ${this.step}: ${show(va)}. B at step ${stepB === null ? 'not paired' : stepB}: ${show(vb)}. B - A: ${diff}.`;
    els.pickStats.textContent = `Series of A (solid) and B (dashed), against hours after step 0 of A; B's first output is ${formatValue(this.check.offset_hours)} h after A's.`;
    drawSeries(els.seriesPlot, {
      hours: series.a.hours, values: series.a.values, ylabel: this.fieldSpec.series_label,
      marker: { hours: this.detail.elapsed_hours[this.step], value: va },
      second: { hours: series.b.hours, values: series.b.values,
        marker: stepB === null || stepB < 0 || stepB >= this.detailB.steps ? null
          : { hours: this.detailB.elapsed_hours[stepB] + this.check.offset_hours, value: vb } },
      legend: ['A', 'B'], xlabel: 'Hours after step 0 of A',
    });
  }

  close() {
    super.close();
    if (this.els.compareSection) this.els.compareSection.hidden = true;
    this.els.facts.classList.remove('warn');
  }
}
