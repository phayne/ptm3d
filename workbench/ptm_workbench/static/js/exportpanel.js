// Figure and Animation exports of the Run page, written by ptm.export in the workbench server
// into a folder the user names, and the list of this server's exports. An export runs in the
// server, so closing the page does not stop it; the list shows it again when the page reopens.

import { api } from './api.js';

const FOLDER_KEY = 'ptm-workbench-export-folder';
const POLL_MS = 1000;

function safeName(text) {
  return text.replace(/[^A-Za-z0-9_.-]+/g, '_').replace(/^[^A-Za-z0-9]+/, '').slice(0, 100) || 'export';
}

// Python literals: JSON's strings are valid Python strings; null is None.
const py = v => (v === null || v === undefined ? 'None' : typeof v === 'string' ? JSON.stringify(v)
  : Array.isArray(v) ? `(${v.map(py).join(', ')})` : typeof v === 'boolean' ? (v ? 'True' : 'False') : String(v));

// The export's call, from its provenance record, as a script that writes it again.
export function exportScript(job, runName) {
  const c = job.provenance.call, out = job.files[0];
  const folder = out.slice(0, out.lastIndexOf('/')), stem = out.slice(out.lastIndexOf('/') + 1).replace(/\.(png|pdf|mp4)$/, '');
  const run = runName === '.' ? 'ROOT' : `ROOT / ${py(runName)}`;
  const L = ['from pathlib import Path', 'from ptm import export', '',
    'ROOT = Path("/path/given/to/--root")', `OUT = Path(${py(folder)})`, ''];
  if (c.function === 'ptm.export.figure') {
    L.push(`export.figure(${run}, ${py(c.field)}, OUT / ${py(stem + '_again')}, step=${py(c.step)}, stat=${py(c.stat)},`,
      `              view=${py(c.view)}, cmap=${py(c.cmap)}, limits=${py(c.limits)}, title=${py(c.title)},`,
      `              width_in=${py(c.width_in)}, dpi=${py(c.dpi)})`);
  } else {
    L.push(`export.animation(${run}, ${py(c.field)}, ${py(c.steps).replace(/^\(/, '[').replace(/\)$/, ']')}, OUT / ${py(stem + '_again')},`,
      `                 fps=${py(c.fps)}, view=${py(c.view)}, cmap=${py(c.cmap)}, limits=${py(c.limits)},`,
      `                 width_in=${py(c.width_in)}, dpi=${py(c.dpi)})`);
  }
  return L.join('\n') + '\n';
}

export class ExportPanel {
  // `viewer` is the open RunViewer: run id, field, step, colormap and limits are read from it.
  constructor(els, viewer, colormaps) {
    this.els = els;
    this.viewer = viewer;
    this.colormaps = colormaps;
    this.kind = null;
    this.closed = false;
    this.listeners = [];
    const on = (el, type, fn) => { el.addEventListener(type, fn); this.listeners.push([el, type, fn]); };
    on(els.figureShow, 'click', () => this.open('figure'));
    on(els.animationShow, 'click', () => this.open('animation'));
    on(els.exportClose, 'click', () => { els.exportSection.hidden = true; this.kind = null; });
    on(els.exportGo, 'click', () => this.write());
    for (const el of [els.exportFirst, els.exportLast, els.exportStride]) on(el, 'input', () => this._count());
    els.exportSection.hidden = true;
    this.refreshJobs();
  }

  close() {
    this.closed = true;
    clearTimeout(this.pollTimer);
    for (const [el, type, fn] of this.listeners) el.removeEventListener(type, fn);
  }

  async open(kind) {
    const els = this.els, v = this.viewer, d = v.detail;
    this.kind = kind;
    els.exportSection.hidden = false;
    els.exportResult.hidden = true;
    els.exportStatus.textContent = '';
    els.exportTitle.textContent = kind === 'figure' ? 'Figure' : 'Animation (MP4)';
    els.exportFigureOpts.hidden = kind !== 'figure';
    els.exportMovieOpts.hidden = kind !== 'animation';
    els.exportFolder.value = localStorage.getItem(FOLDER_KEY) || '';
    const base = safeName(`${d.name.split('/').pop()}_${v.fieldSpec.name}`);
    if (kind === 'figure') {
      els.exportName.value = `${base}_step${v.step}`;
      els.exportWhat.textContent = `${v.fieldSpec.label}, drawn by ptm.export as PNG and PDF in the figure style, `
        + 'with a caption draft and a provenance record (the call, the software, digests of the inputs). '
        + 'Facets with no finite value are gray in the file (magenta on screen). The on-screen limits were fit to '
        + 'the per-step frames; a statistic map drawn with them may lie partly outside them, in the end colors.';
    } else {
      const last = Math.min(d.steps - 1, v.step + 99);
      els.exportFirst.value = v.step; els.exportLast.value = last; els.exportStride.value = 1;
      els.exportName.value = `${base}_steps${v.step}-${last}`;
      els.exportWhat.textContent = `${v.fieldSpec.label}, one movie frame per step with one color scale, `
        + 'encoded by ptm.export; the frames in the file are counted and must equal the steps asked for. '
        + 'Facets with no finite value are gray in the movie (magenta on screen).';
      this._count();
    }
    this._refuse(null);
    els.exportGo.disabled = false;
    try {
      const caps = await api.capabilities();
      if (this.kind !== kind) return;
      const ok = kind === 'figure' ? caps.figure : caps.movie;
      if (!ok) {
        this._refuse(`This server cannot write ${kind === 'figure' ? 'figures' : 'movies'}: `
          + (kind === 'figure' ? caps.figure_reason : caps.movie_reason));
        els.exportGo.disabled = true;
      }
    } catch (e) {
      this._refuse(`Could not ask the server what it can export: ${e.message || e}`);
    }
  }

  _count() {
    const els = this.els;
    const first = parseInt(els.exportFirst.value, 10), last = parseInt(els.exportLast.value, 10);
    const stride = parseInt(els.exportStride.value, 10);
    els.exportCount.textContent = isFinite(first) && isFinite(last) && stride >= 1 && last >= first
      ? `${Math.floor((last - first) / stride) + 1} frames.` : 'Give first <= last and a stride of 1 or more.';
  }

  _refuse(text) {
    this.els.exportRefusal.textContent = text || '';
    this.els.exportRefusal.hidden = !text;
  }

  _body() {
    const els = this.els, v = this.viewer;
    const body = { run: v.id, field: v.fieldSpec.name, folder: els.exportFolder.value.trim(),
      name: els.exportName.value.trim(), view: els.exportView.value || null };
    if (els.exportScreen.checked) {
      body.cmap = this.colormaps.names[v.colormapRow];
      body.limits = [v.lo, v.hi];
    }
    if (this.kind === 'figure') {
      if (els.exportSource.value === 'step') body.step = v.step; else body.stat = els.exportSource.value;
    } else {
      body.first = parseInt(els.exportFirst.value, 10);
      body.last = parseInt(els.exportLast.value, 10);
      body.stride = parseInt(els.exportStride.value, 10);
      body.fps = parseFloat(els.exportFps.value);
    }
    return body;
  }

  async write() {
    const els = this.els, kind = this.kind;
    if (!kind) return;
    this._refuse(null);
    els.exportResult.hidden = true;
    const body = this._body();
    if (body.folder) localStorage.setItem(FOLDER_KEY, body.folder);
    els.exportStatus.textContent = 'Asking the server ...';
    let job;
    try {
      job = await api.startExport(kind, body);
    } catch (e) {
      els.exportStatus.textContent = '';
      this._refuse(`Refused: ${e.message || e}`);
      return;
    }
    this.watching = job.id;
    this._show(job);
    this._poll();
  }

  async _poll() {
    clearTimeout(this.pollTimer);
    if (this.closed) return;
    let jobs;
    try {
      jobs = (await api.jobs()).jobs;
    } catch (e) {
      if (!this.closed) this.els.jobsSection.hidden = true;
      return;
    }
    if (this.closed) return;
    this._list(jobs);
    const mine = jobs.find(j => j.id === this.watching);
    if (mine) this._show(mine);
    if (jobs.some(j => j.state === 'queued' || j.state === 'running')) this.pollTimer = setTimeout(() => this._poll(), POLL_MS);
  }

  refreshJobs() { this._poll(); }

  _show(job) {
    const els = this.els;
    if (job.state === 'queued' || job.state === 'running') {
      els.exportStatus.textContent = `${job.description}: ${job.state} ...`;
      return;
    }
    if (job.state === 'failed') {
      els.exportStatus.textContent = '';
      this._refuse(`${job.description} failed: ${job.error}`);
      return;
    }
    els.exportStatus.textContent = `${job.description}: written in ${job.seconds} s.`;
    els.exportFiles.replaceChildren(...job.files.map(f => { const li = document.createElement('li'); li.textContent = f; return li; }));
    els.exportSidecarName.textContent = job.sidecar || '(none)';
    els.exportSidecar.textContent = JSON.stringify(job.provenance, null, 2);
    els.exportScript.textContent = exportScript(job, this.viewer.detail.name);
    els.exportResult.hidden = false;
  }

  _list(jobs) {
    const els = this.els;
    els.jobsSection.hidden = jobs.length === 0;
    els.jobs.replaceChildren(...jobs.map(j => {
      const li = document.createElement('li');
      const end = j.state === 'done' ? `done in ${j.seconds} s; ${j.files.filter(f => !/\.(caption\.md|provenance\.json)$/.test(f)).map(f => f.split('/').pop()).join(', ')}`
        : j.state === 'failed' ? `failed: ${j.error}` : `${j.state} ...`;
      li.textContent = `${j.description}: ${end}`;
      return li;
    }));
  }
}
