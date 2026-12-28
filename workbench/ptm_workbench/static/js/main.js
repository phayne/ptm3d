// Page entry: token, theme, routing between the Runs page (#/) and a Run page (#/run/<id>).

import { api, takeTokenFromUrl } from './api.js';
import { startDiagnostics } from './diagnostics.js';
import { webgl2Available } from './renderer.js';
import { RunViewer } from './viewer.js';
import { CompareViewer } from './compare.js';
import { IceViewer } from './ice.js';
import { ExportPanel } from './exportpanel.js';

const $ = id => document.getElementById(id);
let colormaps = null;
let viewer = null;
let exportPanel = null;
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
    const done = cell(tr, run.completion.label,
      ['complete', 'no record'].includes(run.completion.state) ? '' : 'warn');
    done.title = run.completion.text;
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
  // The page last open in this browser, so a closed browser picks up where it was.
  const last = localStorage.getItem('ptm-workbench-last') || '';
  const m = last.match(/^#\/(run|compare)\/([0-9a-f]+)(?:\/([0-9a-f]+))?$/);
  const byId = new Map(runsCache.runs.map(r => [r.id, r.name]));
  const box = $('last-open');
  box.replaceChildren();
  box.hidden = !(m && byId.has(m[2]) && (!m[3] || byId.has(m[3])));
  if (!box.hidden) {
    const link = document.createElement('a');
    link.href = last;
    link.id = 'last-open-link';
    link.textContent = m[1] === 'run' ? byId.get(m[2]) : `${byId.get(m[3])} - ${byId.get(m[2])}`;
    box.append('Last opened in this browser: ', link, m[1] === 'run' ? ' (the view is restored as it was left).' : '.');
  }
}

// --- Run page ---------------------------------------------------------------------------------

function runEls() {
  return {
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
    compareSection: $('compare-section'), compareHead: $('compare-head'), compareRefusal: $('compare-refusal'),
    comparePair: $('compare-pair'), pairA: $('pair-a'), pairB: $('pair-b'), pairApply: $('pair-apply'),
    pairRule: $('pair-rule'), pairTol: $('pair-tol'), pairTolUnit: $('pair-tol-unit'), pairTolRow: $('pair-tol-row'),
    pairStepsRow: $('pair-steps-row'), compareRule: $('compare-rule'), compareGeometry: $('compare-geometry'),
    compareGeometryWarning: $('compare-geometry-warning'), compareSun: $('compare-sun'),
    compareStats: $('compare-stats'),
    record: $('run-record'), recordDetails: $('record-details'), recordLines: $('record-lines'),
    iceSection: $('ice-section'), iceBack: $('ice-back'), iceLegend: $('ice-legend'), iceHead: $('ice-head'),
    iceProducts: $('ice-products'), iceLegacy: $('ice-legacy'), iceRecord: $('ice-record'),
  };
}

function exportEls() {
  return {
    figureShow: $('figure-show'), animationShow: $('animation-show'), exportSection: $('export-section'),
    exportTitle: $('export-title'), exportWhat: $('export-what'), exportFolder: $('export-folder'),
    exportName: $('export-name'), exportFigureOpts: $('export-figure-opts'), exportSource: $('export-source'),
    exportMovieOpts: $('export-movie-opts'), exportFirst: $('export-first'), exportLast: $('export-last'),
    exportStride: $('export-stride'), exportFps: $('export-fps'), exportCount: $('export-count'),
    exportView: $('export-view'), exportScreen: $('export-screen'), exportRefusal: $('export-refusal'),
    exportGo: $('export-go'), exportClose: $('export-close'), exportStatus: $('export-status'),
    exportResult: $('export-result'), exportFiles: $('export-files'), exportSidecarName: $('export-sidecar-name'),
    exportSidecar: $('export-sidecar'), exportScript: $('export-script'), jobsSection: $('jobs-section'), jobs: $('jobs'),
  };
}

async function loadColormaps() {
  if (!colormaps) {
    const response = await fetch('/static/third_party/colormaps.json');
    colormaps = await response.json();
  }
}

// The run picker of "Compare...": every other run, those with the same facet count first.
async function fillComparePicker(idA, faces) {
  if (!runsCache) runsCache = await api.runs();
  const others = runsCache.runs.filter(r => r.status === 'run' && r.id !== idA);
  others.sort((x, y) => (y.faces === faces) - (x.faces === faces) || x.name.localeCompare(y.name));
  $('compare-b').replaceChildren(...others.map(r => {
    const o = document.createElement('option');
    o.value = r.id;
    o.textContent = `${r.name} (${r.faces.toLocaleString('en-US')} facets${r.faces === faces ? '' : ', a different mesh'})`;
    return o;
  }));
  $('compare-go').disabled = others.length === 0;
}

async function showRun(id) {
  $('page-runs').hidden = true;
  $('page-run').hidden = false;
  $('page-run').classList.remove('compare-mode', 'ice-mode', 'ice-refused');
  $('compare-section').hidden = true;
  $('compare-pick').hidden = true;
  if (!webgl2Available()) throw new Error('This browser offers no WebGL2, which the 3-D view needs.');
  await loadColormaps();
  const own = new RunViewer(runEls(), colormaps, { onError: showAlert, dark: document.body.classList.contains('dark') });
  viewer = own;
  await own.open(id);
  if (viewer !== own) return;   // the page moved on while the run was loading
  $('crumb').textContent = own.detail.name;
  document.title = `${own.detail.name} - PTM3D workbench`;
  exportPanel = new ExportPanel(exportEls(), own, colormaps);
}

async function showCompare(a, b) {
  $('page-runs').hidden = true;
  $('page-run').hidden = false;
  $('page-run').classList.remove('ice-mode', 'ice-refused');
  $('page-run').classList.add('compare-mode');
  $('export-section').hidden = true;
  $('compare-pick').hidden = true;
  if (!webgl2Available()) throw new Error('This browser offers no WebGL2, which the 3-D view needs.');
  await loadColormaps();
  const own = new CompareViewer(runEls(), colormaps, { onError: showAlert, dark: document.body.classList.contains('dark') }, b);
  viewer = own;
  try {
    await own.open(a);
  } catch (e) {
    // A refusal (different meshes) is shown on the page with a way back to run A.
    $('view-message').hidden = false;
    $('view-message').textContent = `Not compared. ${e.message || e}`;
    throw e;
  }
  if (viewer !== own) return;
  $('crumb').textContent = `${own.check.b.name} - ${own.check.a.name}`;
  document.title = `Compare - PTM3D workbench`;
}

// The Ice stability page: the run's ice products through Run.stat, or why they are not shown.
async function showIce(id) {
  $('page-runs').hidden = true;
  $('page-run').hidden = false;
  $('page-run').classList.remove('compare-mode', 'ice-refused');
  $('page-run').classList.add('ice-mode');
  $('export-section').hidden = true;
  $('compare-pick').hidden = true;
  $('compare-section').hidden = true;
  if (!webgl2Available()) throw new Error('This browser offers no WebGL2, which the 3-D view needs.');
  await loadColormaps();
  const own = new IceViewer(runEls(), colormaps, { onError: showAlert, dark: document.body.classList.contains('dark') });
  viewer = own;
  try {
    await own.open(id);
  } catch (e) {
    // No map: the reason is shown in the view, the header and each product's refusal stay in
    // the panel, and nothing is drawn.
    if (viewer !== own) return;
    $('page-run').classList.add('ice-refused');
    $('view-message').hidden = false;
    $('view-message').textContent = e.message || String(e);
    $('crumb').textContent = 'ice stability: no map';
    return;
  }
  if (viewer !== own) return;
  $('crumb').textContent = `${own.detail.name}: ice stability`;
  document.title = `Ice stability - ${own.detail.name} - PTM3D workbench`;
}

let routeCount = 0;

async function route() {
  const mine = ++routeCount;
  showAlert(null);
  if (viewer) { viewer.close(); viewer = null; }
  if (exportPanel) { exportPanel.close(); exportPanel = null; }
  const match = window.location.hash.match(/^#\/run\/([0-9a-f]+)$/);
  const cmp = window.location.hash.match(/^#\/compare\/([0-9a-f]+)\/([0-9a-f]+)$/);
  const ice = window.location.hash.match(/^#\/ice\/([0-9a-f]+)$/);
  if (match || cmp) localStorage.setItem('ptm-workbench-last', window.location.hash);
  try {
    if (match) await showRun(match[1]);
    else if (cmp) await showCompare(cmp[1], cmp[2]);
    else if (ice) await showIce(ice[1]);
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
  $('compare-show').addEventListener('click', () => {
    if (!viewer || !viewer.detail) return;
    $('compare-pick').hidden = false;
    fillComparePicker(viewer.id, viewer.detail.faces).catch(showAlert);
  });
  $('ice-show').addEventListener('click', () => { if (viewer) window.location.hash = `#/ice/${viewer.id}`; });
  $('compare-close').addEventListener('click', () => { $('compare-pick').hidden = true; });
  $('compare-go').addEventListener('click', () => {
    const b = $('compare-b').value;
    if (viewer && b) window.location.hash = `#/compare/${viewer.id}/${b}`;
  });
  if (!token) {
    showAlert(new Error('No access token. Open the address printed in the terminal when the workbench started; it ends in ?token=...'));
    return;
  }
  window.addEventListener('hashchange', route);
  route();
  startDiagnostics(() => viewer);
}

start();
