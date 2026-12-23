// Page entry: token, theme, routing between the Runs page (#/) and a Run page (#/run/<id>).

import { api, takeTokenFromUrl } from './api.js';
import { startDiagnostics } from './diagnostics.js';
import { webgl2Available } from './renderer.js';
import { RunViewer } from './viewer.js';

const $ = id => document.getElementById(id);
let colormaps = null;
let viewer = null;
let runsCache = null;

function showAlert(error) {
  const box = $('alert');
  box.textContent = error ? (error.message || String(error)) : '';
  box.hidden = !error;
}

function setDark(dark) {
  document.body.classList.toggle('dark', dark);
  localStorage.setItem('ptm-workbench-dark', dark ? '1' : '0');
  if (viewer) viewer.setDark(dark);
}

function cell(row, text, className) {
  const td = document.createElement('td');
  td.textContent = text;
  if (className) td.className = className;
  row.appendChild(td);
  return td;
}

function fieldList(run) {
  return run.fields.map(f => f.complete ? f.name : `${f.name} (${f.written}/${run.steps})`).join(', ') || 'none';
}

// --- Runs page --------------------------------------------------------------------------------

function renderRuns(data) {
  const runs = data.runs.filter(r => r.status === 'run');
  const refused = data.runs.filter(r => r.status === 'refused');
  const other = data.runs.filter(r => r.status === 'not_a_run');

  const body = $('runs-body');
  body.replaceChildren();
  for (const run of runs) {
    const tr = document.createElement('tr');
    tr.className = 'clickable';
    tr.tabIndex = 0;
    const link = document.createElement('a');
    link.href = `#/run/${run.id}`;
    link.textContent = run.name;
    cell(tr, '').appendChild(link);
    cell(tr, run.faces.toLocaleString('en-US'), 'num');
    cell(tr, run.steps.toLocaleString('en-US'), 'num');
    cell(tr, fieldList(run));
    cell(tr, run.first_utc);
    cell(tr, run.last_utc);
    cell(tr, run.layout === 'chunked' ? `chunked (${run.segments})` : 'single');
    tr.addEventListener('click', e => { if (e.target.tagName !== 'A') window.location.hash = `#/run/${run.id}`; });
    tr.addEventListener('keydown', e => { if (e.key === 'Enter') window.location.hash = `#/run/${run.id}`; });
    body.appendChild(tr);
  }
  $('runs-empty').hidden = runs.length > 0;

  const fill = (section, tbody, list) => {
    tbody.replaceChildren();
    for (const r of list) {
      const tr = document.createElement('tr');
      cell(tr, r.name);
      cell(tr, r.reason || '', 'reason');
      tbody.appendChild(tr);
    }
    section.hidden = list.length === 0;
  };
  fill($('refused-section'), $('refused-body'), refused);
  fill($('other-section'), $('other-body'), other);
  $('other-count').textContent = other.length;
  $('refused-count').textContent = refused.length;
  $('runs-count').textContent = `${runs.length} run${runs.length === 1 ? '' : 's'}, ` +
    `${refused.length} refused, ${other.length} other folder${other.length === 1 ? '' : 's'}` +
    (data.truncated ? '. The listing stopped at its folder limit.' : '');
}

async function showRuns(rescan = false) {
  $('page-run').hidden = true;
  $('page-runs').hidden = false;
  $('crumb').textContent = '';
  document.title = 'Runs - PTM3D workbench';
  if (!runsCache || rescan) {
    $('runs-count').textContent = 'Reading the folders ...';
    runsCache = await api.runs(rescan);
  }
  renderRuns(runsCache);
}

// --- Run page ---------------------------------------------------------------------------------

async function showRun(id) {
  $('page-runs').hidden = true;
  $('page-run').hidden = false;
  if (!webgl2Available()) throw new Error('This browser offers no WebGL2, which the 3-D view needs.');
  if (!colormaps) {
    const response = await fetch('/static/third_party/colormaps.json');
    colormaps = await response.json();
  }
  const els = {
    view: $('view'), viewMessage: $('view-message'), name: $('run-name'), facts: $('run-facts'),
    field: $('field'), fieldNote: $('field-note'), colormap: $('colormap'), lo: $('lo'), hi: $('hi'),
    auto: $('auto'), limitsMethod: $('limits-method'), colorbar: $('colorbar'), frameNote: $('frame-note'), shading: $('shading'),
    rendererInfo: $('renderer-info'), slider: $('step'), stepLabel: $('step-label'), play: $('play'),
    first: $('first'), prev: $('prev'), next: $('next'), last: $('last'), speed: $('speed'),
    pickSection: $('pick-section'), pickFace: $('pick-face'), pickValue: $('pick-value'),
    pickStats: $('pick-stats'), seriesPlot: $('series-plot'), pickClear: $('pick-clear'),
    pickHint: $('pick-hint'), pickMarker: $('pick-marker'),
    profileSection: $('profile-section'), profileStep: $('profile-step'), profilePlot: $('profile-plot'),
    profileBody: $('profile-body'), profileFit: $('profile-fit'), profileNote: $('profile-note'), profileNone: $('profile-none'),
    scriptShow: $('script-show'), scriptSection: $('script-section'), scriptText: $('script-text'),
    scriptCopy: $('script-copy'), scriptStatus: $('script-status'),
    view3d: $('view-3d'), view2d: $('view-2d'), mapNotes: $('map-notes'), mapAxes: $('map-axes'),
  };
  const own = new RunViewer(els, colormaps, { onError: showAlert, dark: document.body.classList.contains('dark') });
  viewer = own;
  await own.open(id);
  if (viewer !== own) return;   // the page moved on while the run was loading
  $('crumb').textContent = own.detail.name;
  document.title = `${own.detail.name} - PTM3D workbench`;
}

let routeCount = 0;

async function route() {
  const mine = ++routeCount;
  showAlert(null);
  if (viewer) { viewer.close(); viewer = null; }
  const match = window.location.hash.match(/^#\/run\/([0-9a-f]+)$/);
  try {
    if (match) await showRun(match[1]);
    else await showRuns();
  } catch (e) {
    if (mine === routeCount) showAlert(e);
  }
}

// For the browser console: ptmWorkbench.viewer is the open Run page, if any.
window.ptmWorkbench = { get viewer() { return viewer; } };

function start() {
  const token = takeTokenFromUrl();
  setDark(localStorage.getItem('ptm-workbench-dark') === '1');
  $('dark').checked = document.body.classList.contains('dark');
  $('dark').addEventListener('change', () => setDark($('dark').checked));
  $('rescan').addEventListener('click', () => showRuns(true).catch(showAlert));
  if (!token) {
    showAlert(new Error('No access token. Open the address printed in the terminal when the workbench started; it ends in ?token=...'));
    return;
  }
  window.addEventListener('hashchange', route);
  route();
  startDiagnostics(() => viewer);
}

start();
