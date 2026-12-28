// The Compare page: B - A of one field on run A's mesh, from ptm.compare in the server, with a
// diverging colormap and limits symmetric about 0. A picked facet shows both runs' series.
// Steps pair by a rule ptm.pairing applies in the server: by default the output times both runs
// share; when they share none, ptm.pairing's reason is shown and nothing is drawn until the user
// names a rule (elapsed time, sub-solar longitude, nearest epoch, or a pair of steps). Nothing is
// interpolated in time. Next to the difference the page gives the rule and the solar geometry of
// the pair (sub-solar point and Sun distance of the two steps, Sun elevation at a picked facet),
// and says plainly when the two steps are not at the same solar geometry.

import { api, ApiError } from './api.js';
import { drawSeries } from './series.js';
import { TEXTURE_WIDTH } from './renderer.js';
import { RunViewer, formatValue } from './viewer.js';

const DIVERGING = 'coolwarm';

export class CompareViewer extends RunViewer {
  constructor(els, colormaps, options, idB) {
    super(els, colormaps, options);
    this.idB = idB;
    this.pairQuery = '';        // the rule's query for the server, '' for the default
    this.pairMap = null;        // step of A -> step of B, null when nothing is paired
    this.sunCache = new Map();
    this.diffInfo = new Map();
    const row = colormaps.names.indexOf(DIVERGING);
    this.colormapRow = row >= 0 ? row : 0;
  }

  async _loadDetail(idA) {
    const [detail, detailB, check] = await Promise.all([api.run(idA), api.run(this.idB), api.compareCheck(idA, this.idB)]);
    this.detailB = detailB;
    this._usePairing(check);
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
    this._on(els.pairApply, 'click', () => this._applyPair().catch(e => this.onError(e)));
    this._on(els.pairRule, 'change', () => this._syncRuleInputs());
    this._syncRuleInputs();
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
      return `${tag}: completion ${r.completion.label}; `
        + `${missing.length ? `INCOMPLETE (${missing.map(f => `${f.field} ${f.found}/${f.expected}`).join(', ')})` : 'frames complete'}; `
        + `engine ${r.engine}; view factors ${r.view_factors}.`;
    };
    const notes = [];
    if (ra.engine !== rb.engine) notes.push('The two runs record different engines.');
    if (ra.view_factors !== rb.view_factors) notes.push('The two runs record different view-factor routes.');
    if (!ra.frames_complete || !rb.frames_complete) notes.push('A run is incomplete: steps without frames cannot be compared.');
    if (!ra.completion.complete || !rb.completion.complete) notes.push('A run is not recorded as complete (see its run record).');
    els.facts.textContent = `${base} ${line('A', ra)} ${line('B', rb)}${notes.length ? ' ' + notes.join(' ') : ''}`;
    els.facts.classList.toggle('warn', notes.length > 0);
  }

  _usePairing(check) {
    this.check = check;
    const p = check.pairing;
    this.pairMap = null;
    this.pairIndex = null;
    if (p && !p.refused) {
      this.pairMap = new Map(p.step_a.map((sa, i) => [sa, p.step_b[i]]));
      this.pairIndex = new Map(p.step_a.map((sa, i) => [sa, i]));
    }
  }

  // Which inputs the chosen rule needs: a tolerance (with its unit) or a pair of steps.
  _syncRuleInputs() {
    const els = this.els, rule = els.pairRule.value;
    const units = { elapsed: 's', solar: 'deg of sub-solar longitude', epoch: 's' };
    els.pairTolRow.hidden = !(rule in units);
    els.pairTolUnit.textContent = units[rule] || '';
    els.pairStepsRow.hidden = rule !== 'step';
  }

  _showPairing() {
    const els = this.els, c = this.check, p = c.pairing;
    els.compareRefusal.hidden = true;
    if (!p || p.refused) {
      els.compareHead.textContent = `A runs ${c.a.first_utc} to ${c.a.last_utc} UTC, B ${c.b.first_utc} to ${c.b.last_utc} UTC. `
        + 'Choose how to pair steps below; nothing is compared until then.';
      els.compareRefusal.hidden = false;
      els.compareRefusal.textContent = p ? p.refused : 'No pairing.';
      els.compareRule.textContent = '';
      els.compareGeometry.textContent = '';
      this._showGeometryWarning(null);
      return;
    }
    const params = Object.entries(p.parameters).map(([k, v]) => `${k} = ${v}`).join(', ');
    els.compareHead.textContent = `Pairing rule: ${p.rule}${params ? ` (${params})` : ''}. ${p.definition}`;
    els.compareRule.textContent = `${p.step_a.length.toLocaleString('en-US')} pairs; ${p.unpaired_a} of ${c.a.steps} steps of A `
      + `and ${p.unpaired_b} of ${c.b.steps} of B unpaired. ${p.notes.join(' ')}`;
    const g = p.geometry;
    if (!g.available) {
      els.compareGeometry.textContent = `Solar geometry: ${g.reason}`;
      els.compareGeometry.classList.add('warn');
    } else if (p.step_a.length) {
      els.compareGeometry.classList.remove('warn');
      els.compareGeometry.textContent = `Solar geometry over the pairs, B - A: the Sun directions differ by up to `
        + `${fmtDeg(g.max_angle_deg)} (sub-solar longitude by up to ${fmtDeg(g.max_abs_d_lon_deg)}, latitude by up to `
        + `${fmtDeg(g.max_abs_d_lat_deg)}), the Sun distance by up to a fraction ${g.max_abs_1_minus_ratio.toExponential(2)}; `
        + `${g.n_different.toLocaleString('en-US')} of ${p.step_a.length.toLocaleString('en-US')} pairs are not at the same solar geometry. `
        + `${g.tolerance_note} Sun positions ${g.source}.`;
    }
    this._showGeometryWarning(this._pairGeometryProblems());
  }

  // Why the shown pair is not at the same solar geometry: [] if it is, null if unknown.
  _pairGeometryProblems() {
    const p = this.check.pairing;
    if (!p || p.refused || !p.geometry.available || !this.pairIndex) return null;
    const i = this.pairIndex.get(this.step);
    if (i === undefined) return null;
    const g = p.geometry, tol = g.tolerance_deg, out = [];
    if (g.angle_deg[i] > tol) {
      out.push(`the Sun directions differ by ${fmtDeg(g.angle_deg[i])} (sub-solar longitude ${fmtDeg(g.d_lon_deg[i], true)}, `
        + `latitude ${fmtDeg(g.d_lat_deg[i], true)}; tolerance ${tol} deg)`);
    }
    if (Math.abs(1 - g.distance_ratio[i]) > g.tolerance_distance_ratio) {
      out.push(`the Sun distance ratio B/A is ${g.distance_ratio[i].toFixed(6)} (tolerance 1 +/- ${g.tolerance_distance_ratio})`);
    }
    const sun = this.sunShown;
    if (sun && sun.available && sun.step_a === this.step) {
      const f = `facet ${sun.face.toLocaleString('en-US')}`;
      if (Math.abs(sun.d_elevation_deg) > tol) out.push(`the Sun elevation at ${f} differs by ${fmtDeg(sun.d_elevation_deg, true)} (tolerance ${tol} deg)`);
      if (Math.abs(sun.d_incidence_deg) > tol) out.push(`the Sun incidence on ${f} differs by ${fmtDeg(sun.d_incidence_deg, true)} (tolerance ${tol} deg)`);
    }
    return out;
  }

  _showGeometryWarning(problems) {
    const els = this.els;
    if (!problems || !problems.length) { els.compareGeometryWarning.hidden = true; return; }
    els.compareGeometryWarning.hidden = false;
    els.compareGeometryWarning.textContent = `${this.check.not_same_geometry} At this pair, ${problems.join('; ')}.`;
  }

  async _applyPair() {
    const els = this.els, rule = els.pairRule.value;
    let query = '', start = null;
    if (rule === 'step') {
      const sa = parseInt(els.pairA.value, 10), sb = parseInt(els.pairB.value, 10);
      if (!(sa >= 0 && sa < this.detail.steps && sb >= 0 && sb < this.detailB.steps)) {
        els.compareRefusal.hidden = false;
        els.compareRefusal.textContent = `Not paired: the step of A must be 0 to ${this.detail.steps - 1} and the step of B 0 to ${this.detailB.steps - 1}.`;
        return;
      }
      query = `rule=step&sa=${sa}&sb=${sb}`;
      start = sa;
    } else if (rule !== 'shared') {
      const tol = parseFloat(els.pairTol.value);
      if (!(tol >= 0)) {
        els.compareRefusal.hidden = false;
        els.compareRefusal.textContent = `Not paired: rule ${rule} needs a tolerance, a number of ${els.pairTolUnit.textContent} at or above 0.`;
        return;
      }
      query = `rule=${rule}&tol=${tol}`;
    }
    const check = await api.compareCheck(this.id, this.idB, query);
    if (this.closed) return;
    this.pairQuery = query;
    this._usePairing(check);
    this.prefetched.clear();
    this.diffInfo.clear();
    this.sunCache.clear();
    this.limitsFixed = false;
    this.shownKey = null;
    this._showPairing();
    const paired = check.pairing && !check.pairing.refused ? check.pairing.step_a : [];
    if (start === null) start = paired.includes(this.step) ? this.step : (paired.length ? paired[0] : this.step);
    this.requestStep(start);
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
    if (!this.pairMap) return null;
    const sb = this.pairMap.get(step);
    return sb === undefined ? null : sb;
  }

  _fetch(field, step) {
    const key = `${field}/${step}`;
    let p = this.prefetched.get(key);
    if (!p) {
      const sb = this._pairOf(step);
      if (sb === null) {
        p = Promise.reject(new ApiError(409, this.pairMap
          ? `Step ${step} of A is in no pair under this rule; the slider's paired steps are drawn.`
          : 'No step of B is paired with A. Choose how to pair steps in the panel.'));
      } else {
        p = api.compareFrame(this.id, this.idB, field, step, sb, TEXTURE_WIDTH, this.pairQuery).then(frame => {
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
    this.els.stepLabel.textContent += sb === null ? '   B: not paired' : `   B: step ${sb}, ${d.utc[sb]} UTC`;
    this._showStats();
    if (this.check) this._showGeometryWarning(this._pairGeometryProblems());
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
    const g = info.geometry;
    const geo = !g.available ? `Solar geometry of this pair unknown: ${g.reason} `
      : `Sun at this pair (B - A): directions ${fmtDeg(g.angle_deg)} apart; sub-solar longitude ${fmtDeg(g.d_lon_deg, true)} `
        + `(A at ${fmtDeg(g.lon_a)} east), latitude ${fmtDeg(g.d_lat_deg, true)} (A at ${fmtDeg(g.lat_a)}), distance ratio B/A ${g.distance_ratio.toFixed(6)}. `;
    els.compareStats.textContent = `${info.selection}, rule ${info.rule}: A at ${info.utc_a} UTC, B at ${info.utc_b} UTC${dt}. ` + geo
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
    const show = v => (v === null ? 'no stored frame' : formatValue(v) + u);
    // Both are float32 values; their difference in JavaScript's float64 is the one ptm.compare computes.
    const diff = va !== null && vb !== null ? formatValue(vb - va) + u : 'none';
    els.pickValue.textContent = `A at step ${this.step}: ${show(va)}. B at step ${stepB === null ? 'not paired' : stepB}: ${show(vb)}. B - A: ${diff}.`;
    els.pickStats.textContent = `Series of A (solid) and B (dashed), against hours after step 0 of A; B's first output is ${formatValue(this.check.offset_hours)} h after A's.`;
    this._showSun(stepB);
    drawSeries(els.seriesPlot, {
      hours: series.a.hours, values: series.a.values, ylabel: this.fieldSpec.series_label,
      marker: { hours: this.detail.elapsed_hours[this.step], value: va },
      second: { hours: series.b.hours, values: series.b.values,
        marker: stepB === null || stepB < 0 || stepB >= this.detailB.steps ? null
          : { hours: this.detailB.elapsed_hours[stepB] + this.check.offset_hours, value: vb } },
      legend: ['A', 'B'], xlabel: 'Hours after step 0 of A',
    });
  }

  // Sun elevation at the picked facet in A and in B at the shown pair, and its difference.
  async _showSun(stepB) {
    const els = this.els, face = this.face, step = this.step;
    if (face < 0 || stepB === null) { els.compareSun.hidden = true; this.sunShown = null; return; }
    const key = `${face}/${step}/${stepB}`;
    let p = this.sunCache.get(key);
    if (!p) { p = api.compareSun(this.id, this.idB, face, step, stepB); this.sunCache.set(key, p); }
    let sun;
    try { sun = await p; } catch (e) { this.sunCache.delete(key); sun = { available: false, reason: e.message || String(e) }; }
    if (this.closed || this.face !== face || this.step !== step) return;
    this.sunShown = sun;
    els.compareSun.hidden = false;
    els.compareSun.classList.toggle('warn', !sun.available || !sun.same);
    const az = v => (v === null ? 'undefined at the pole' : fmtDeg(v));
    els.compareSun.textContent = !sun.available ? `Sun at facet ${face.toLocaleString('en-US')}: not known (${sun.reason}).`
      : `Sun at facet ${face.toLocaleString('en-US')}, A / B / B - A: elevation (radial vertical) ${fmtDeg(sun.elevation_a_deg)} / `
        + `${fmtDeg(sun.elevation_b_deg)} / ${fmtDeg(sun.d_elevation_deg, true)}; incidence on the facet ${fmtDeg(sun.incidence_a_deg)} / `
        + `${fmtDeg(sun.incidence_b_deg)} / ${fmtDeg(sun.d_incidence_deg, true)}; azimuth from north ${az(sun.azimuth_a_deg)} / `
        + `${az(sun.azimuth_b_deg)}${sun.d_azimuth_deg === null ? '' : ' / ' + fmtDeg(sun.d_azimuth_deg, true)}. Definitions: ${sun.definition}.`;
    this._showGeometryWarning(this._pairGeometryProblems());
  }

  close() {
    super.close();
    if (this.els.compareSection) this.els.compareSection.hidden = true;
    this.els.facts.classList.remove('warn');
  }
}

// Degrees to 4 decimals, with an explicit sign for a difference.
function fmtDeg(v, signed = false) {
  if (v === null || v === undefined || !isFinite(v)) return 'unknown';
  const text = `${Math.abs(v) < 5e-5 ? '0.0000' : Math.abs(v).toFixed(4)} deg`;
  return (v < 0 && Math.abs(v) >= 5e-5 ? '-' : signed ? '+' : '') + text;
}
