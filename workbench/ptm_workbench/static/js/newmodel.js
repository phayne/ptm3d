// New-model page: body -> model type -> window -> key choices -> review (with the Advanced
// editor of every engine key) -> run detached.
// Every body, model type, window, choice, default, value and reason shown here comes from the
// server (ptm.presets, ptm.config, ptm.jobs.plan, ptm.estimate); this file holds none of them.
// Data from the server is only ever set as text, never parsed as HTML.

import { getJson, postJson, takeTokenFromUrl } from './api.js';

const $ = id => document.getElementById(id);
const POLL_MS = 2000;
// Polls after which a job the monitor does not list is reported, and polling stops.
const UNLISTED_POLLS = 30;

let presets = null;              // GET /api/presets
let pick = { body: null, type: null, window: null };
let review = null;               // the last POST /api/setup/build answer
let reviewedRequest = null;      // the request that answer was built from
let job = null;                  // the job launched from this page
let pollTimer = null;
let unlisted = 0;                // polls in a row that did not find the job
let suggested = null;            // the job name the server chose, never sent back on a new review
let edits = {};                  // Advanced edits: key -> the text typed for it (read by ptm, not here)

// --- small helpers ------------------------------------------------------------

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function td(row, text, className) {
  const cell = el('td', className, text);
  row.appendChild(cell);
  return cell;
}

function showAlert(error) {
  const box = $('alert');
  box.textContent = error ? (error.message || String(error)) : '';
  box.hidden = !error;
}

// The unit a choice name ends in (ptm.presets writes a unit as a last part that starts with a
// capital, e.g. a criterion in K), or '' if the name carries none.
function nameUnit(name) {
  const last = name.split('_').pop();
  return name.includes('_') && /^[A-Z]/.test(last) ? last : '';
}

// The unit of a choice of model type mt: the one in its name, else the schema's unit of the
// engine key it sets (choice_units from the server), else ''.
function unitOf(mt, name) {
  return nameUnit(name) || (mt && mt.choice_units && mt.choice_units[name]) || '';
}

// A name as a label: words, first letter capital, the unit (if given) in parentheses. A last
// name part that is the unit, or spells it out (duration_days in d: "Duration (d)"), is not
// repeated in the words.
function label(name, unit = '') {
  const parts = name.split('_');
  const last = parts[parts.length - 1];
  if (parts.length > 1 && (nameUnit(name) || (unit && last.startsWith(unit)))) parts.pop();
  const words = parts.join(' ');
  return words.charAt(0).toUpperCase() + words.slice(1) + (unit ? ` (${unit})` : '');
}

// A value as the YAML writer would show it, for the tables.
function shown(value) {
  if (value === null || value === undefined) return '';
  return typeof value === 'string' ? value : JSON.stringify(value);
}

// The text of a choice field as a JSON value: an integer, a number, or text. The preset checks
// the type and range and says what it expects.
function parseChoice(text) {
  const t = text.trim();
  if (/^[+-]?\d+$/.test(t)) return parseInt(t, 10);
  if (/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(t)) return parseFloat(t);
  return t;
}

function bytes(n) {
  if (n === null || n === undefined) return 'unknown';
  if (n < 1024) return `${n} B`;
  const units = ['KiB', 'MiB', 'GiB', 'TiB'];
  let v = n / 1024, i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i += 1; }
  return `${v.toFixed(v < 10 ? 2 : 1)} ${units[i]} (${n.toLocaleString('en-US')} bytes)`;
}

function optionButton(name, detail, on, disabled, onClick) {
  const b = el('button', 'option' + (on ? ' on' : ''));
  b.type = 'button';
  b.setAttribute('role', 'radio');
  b.setAttribute('aria-checked', on ? 'true' : 'false');
  b.appendChild(el('span', 'oname', name));
  if (detail) b.appendChild(el('span', 'odetail', detail));
  b.disabled = !!disabled;
  b.addEventListener('click', onClick);
  return b;
}

// --- choosing -----------------------------------------------------------------

function bodies() {
  const names = [];
  for (const mt of presets.model_types) {
    for (const b of mt.bodies) if (!names.includes(b.name)) names.push(b.name);
  }
  return names;
}

function typesFor(body) {
  return presets.model_types.filter(mt => mt.bodies.some(b => b.name === body));
}

function bodyEntry() {
  const mt = presets.model_types.find(m => m.id === pick.type);
  return { mt, entry: mt ? mt.bodies.find(b => b.name === pick.body) : null };
}

function windowEntry() {
  const { entry } = bodyEntry();
  return entry ? entry.windows.find(w => w.kind === pick.window) : null;
}

function clearReview() {
  review = null;
  reviewedRequest = null;
  $('step-review').hidden = true;
  $('step-run').hidden = true;
}

function renderBodies() {
  const box = $('bodies');
  box.replaceChildren();
  for (const name of bodies()) {
    box.appendChild(optionButton(name, null, pick.body === name, false, () => {
      pick = { body: name, type: null, window: null };
      const types = typesFor(name);
      if (types.length === 1) pick.type = types[0].id;
      render();
    }));
  }
}

function renderTypes() {
  $('step-type').hidden = !pick.body;
  const box = $('types');
  box.replaceChildren();
  if (!pick.body) return;
  for (const mt of typesFor(pick.body)) {
    box.appendChild(optionButton(mt.title, mt.summary, pick.type === mt.id, false, () => {
      pick.type = mt.id;
      pick.window = null;
      render();
    }));
  }
}

function renderWindows() {
  const { entry } = bodyEntry();
  $('step-window').hidden = !entry;
  const box = $('windows');
  box.replaceChildren();
  if (!entry) return;
  for (const w of entry.windows) {
    const head = w.duration_days === null ? label(w.kind)
      : `${label(w.kind)}: ${w.duration_days} d, ${w.timesteps} output steps`;
    const detail = w.offered ? w.reason : `Not offered: ${w.reason}`;
    const b = optionButton(head, detail, pick.window === w.kind, !w.offered, () => {
      pick.window = w.kind;
      render();
    });
    b.dataset.window = w.kind;
    box.appendChild(b);
  }
}

function renderChoices() {
  const { mt, entry } = bodyEntry();
  const win = windowEntry();
  $('step-choices').hidden = !win;
  const box = $('choices');
  const before = {};
  for (const input of box.querySelectorAll('input[data-choice]')) before[input.dataset.choice] = input.value;
  const placeBefore = box.querySelector('input[data-place]');
  box.replaceChildren();
  if (!win) return;
  // A model type put at a place on the body asks for it (the server's description of where)
  if (mt.where) {
    const row = el('label', 'choice');
    row.appendChild(el('span', 'cname', mt.where.text));
    const input = el('input');
    input.type = 'text';
    input.spellcheck = false;
    input.dataset.place = '1';
    input.value = placeBefore ? placeBefore.value : '';
    input.placeholder = mt.where.syntax;
    row.appendChild(input);
    row.appendChild(el('span', 'muted small', 'required'));
    box.appendChild(row);
  }
  for (const name of mt.choices) {
    const setByWindow = mt.window_choices.includes(name) && win[name] !== null;
    const row = el('label', 'choice');
    const unit = unitOf(mt, name) ? ` ${unitOf(mt, name)}` : '';
    row.appendChild(el('span', 'cname', label(name, unitOf(mt, name))));
    if (setByWindow) {
      row.appendChild(el('span', 'val', shown(win[name]) + unit));
      row.appendChild(el('span', 'muted small', `set by the ${win.kind} window`));
    } else {
      const input = el('input');
      input.type = 'text';
      input.spellcheck = false;
      input.dataset.choice = name;
      input.value = before[name] || '';
      const preset = entry.defaults[name];
      input.placeholder = preset === undefined ? 'preset decides' : shown(preset);
      row.appendChild(input);
      row.appendChild(el('span', 'muted small',
        preset === undefined ? '' : `blank: ${shown(preset)}${unit} (preset default)`));
    }
    box.appendChild(row);
  }
}

function render() {
  // A new body, model type or window starts without edits: they were made for another setup
  edits = {};
  clearReview();
  renderBodies();
  renderTypes();
  renderWindows();
  renderChoices();
}

function currentRequest() {
  const choices = {};
  for (const input of $('choices').querySelectorAll('input[data-choice]')) {
    if (input.value.trim() !== '') choices[input.dataset.choice] = parseChoice(input.value);
  }
  const request = { model_type: pick.type, body: pick.body, window: pick.window, choices };
  // The place is sent as typed; ptm reads it
  const place = $('choices').querySelector('input[data-place]');
  if (place && place.value.trim() !== '') request.where = place.value.trim();
  if (Object.keys(edits).length) request.edits = Object.assign({}, edits);
  const name = $('job-name').value.trim();
  // A name the server chose for an earlier review is chosen again, for these choices
  if (name && name !== suggested) request.name = name;
  return request;
}

// --- review ---------------------------------------------------------------------

async function doReview(event) {
  if (event) event.preventDefault();
  showAlert(null);
  clearReview();
  const request = currentRequest();
  try {
    review = await postJson('/api/setup/build', request);
  } catch (error) {
    showAlert(error);
    return;
  }
  reviewed(request);
}

// Show the answer to a review request.
function reviewed(request) {
  reviewedRequest = Object.assign({}, request, { name: review.name });
  if (request.name === undefined) {
    $('job-name').value = review.name;
    suggested = review.name;
  }
  renderReview(review);
}

// Apply the Advanced edits: review again. A refused edit keeps the review shown (Run stays off)
// so that it can be corrected; the server's message names the key and why.
async function applyEdits() {
  showAlert(null);
  const request = currentRequest();
  $('run').disabled = true;
  try {
    review = await postJson('/api/setup/build', request);
  } catch (error) {
    showAlert(error);
    $('adv-pending').textContent = 'Not applied: see the message at the top. Run uses the last review only after the edits are applied.';
    $('adv-pending').className = 'small warn';
    return;
  }
  const open = $('advanced').open;
  reviewed(request);
  $('advanced').open = open;
}

function renderReview(r) {
  const s = r.setup;
  const errors = r.issues.filter(i => i.severity === 'error').length;
  $('review-facts').textContent = `${s.body}, ${s.model_type}, ${s.window} window. `
    + `${r.issues.length} issue(s), ${errors} error(s). Config SHA-256 ${r.sha256}.`;
  // The preset's own summary: the spin-up criterion and length, what it covers, the albedo law
  $('summary').textContent = r.header;

  const ib = $('issues-body');
  ib.replaceChildren();
  for (const i of r.issues) {
    const row = el('tr');
    td(row, '').appendChild(el('span', `sev-${i.severity}`, i.severity));
    td(row, i.key, 'key');
    td(row, i.message);
    td(row, i.action);
    ib.appendChild(row);
  }
  $('issues-none').hidden = r.issues.length > 0;

  const cb = $('changed-body');
  cb.replaceChildren();
  for (const c of r.changed) {
    const row = el('tr');
    row.dataset.key = c.key;
    const key = td(row, c.key, 'key');
    if (c.doc) key.appendChild(el('span', 'doc', c.doc));
    const units = c.units ? ` ${c.units}` : '';
    td(row, shown(c.value) + units, 'val');
    td(row, c.has_default ? shown(c.default) + units : 'no default', 'val');
    td(row, c.source);
    td(row, c.reason);
    cb.appendChild(row);
  }

  renderAdvanced(r);

  $('config-file').textContent = r.config_file;
  $('yaml').textContent = r.yaml;

  const p = r.plan;
  const refusals = $('refusals');
  refusals.replaceChildren();
  for (const x of p.refusals) refusals.appendChild(el('li', null, `Refused (${x.check}): ${x.message}`));
  const warns = $('plan-warnings');
  warns.replaceChildren();
  for (const w of p.warnings) warns.appendChild(el('li', 'warn', w));
  $('command').textContent = p.command || 'no command: see the refusals above';
  const rec = p.record || {};
  const passed = (rec.environment && rec.environment.passed) || {};
  $('environment').textContent = Object.keys(passed).sort().map(k => `${k}=${passed[k]}`).join('\n');
  const eng = rec.engine || {};
  const src = eng.source || {};
  const fromHead = src.built_from_head === true ? 'yes' : src.built_from_head === false ? 'NO' : 'unknown';
  const why = [src.head_sha ? `checkout HEAD ${src.head_sha}` : null,
    src.dirty ? `checkout dirty (${(src.dirty_paths || []).length} path(s))` : null,
    src.unknown].filter(Boolean).join('; ');
  $('engine').textContent = eng.path === undefined ? 'Engine: not identified (see the refusals).'
    : `Engine ${eng.path}, md5 ${eng.md5}. Built from its checkout's HEAD: ${fromHead}`
      + `${why ? ` (${why})` : ''}.`;

  const inb = $('inputs-body');
  inb.replaceChildren();
  for (const x of rec.inputs || []) {
    const row = el('tr');
    td(row, x.key, 'key');
    td(row, x.role);
    td(row, x.status);
    td(row, x.size_bytes === undefined ? '' : x.size_bytes.toLocaleString('en-US'), 'num');
    td(row, x.sha256 || '', 'val');
    inb.appendChild(row);
  }
  $('inputs-none').hidden = (rec.inputs || []).length > 0;

  const e = r.estimate;
  const eb = $('estimate-body');
  eb.replaceChildren();
  const rows = [
    ['Facets', e.faces === null ? `unknown (${e.faces_source})` : `${e.faces.toLocaleString('en-US')} (${e.faces_source})`],
    ['Output steps', e.steps.toLocaleString('en-US')],
    ['Per-step fields', e.fields.map(f => `${f.name} (${f.frames} frames)`).join(', ') || 'none'],
    ['Output size', bytes(e.output_bytes)],
    ['Output size with conditional fields', bytes(e.output_bytes_max)],
    ['View factors', e.view_factors ? JSON.stringify(e.view_factors) : e.view_factors_note],
    ['Wall time', r.wall],
  ];
  for (const [k, v] of rows) {
    const row = el('tr');
    td(row, k);
    td(row, v, 'val');
    eb.appendChild(row);
  }
  const notes = $('estimate-notes');
  notes.replaceChildren();
  for (const a of e.assumptions) notes.appendChild(el('li', null, a));
  for (const a of e.not_counted) notes.appendChild(el('li', null, `Not counted: ${a}`));

  $('script').textContent = r.script;
  $('copied').textContent = '';

  const blocked = $('blocked');
  blocked.replaceChildren();
  for (const b of r.run.blocked_by) blocked.appendChild(el('li', null, b));
  $('run').disabled = !r.run.possible;
  $('run-note').textContent = r.run.possible
    ? `Writes ${r.config_file} as shown and launches the job into ${r.run_folder}.` : 'Run is not possible: see above.';
  $('step-review').hidden = false;
  $('step-run').hidden = false;
  $('job').hidden = true;
}

// --- Advanced: every engine key -------------------------------------------------

// The edits typed but not yet applied: differ from those of the last review.
function pendingEdits() {
  const applied = (reviewedRequest && reviewedRequest.edits) || {};
  const keys = new Set(Object.keys(applied).concat(Object.keys(edits)));
  return [...keys].filter(k => applied[k] !== edits[k]);
}

function showPending() {
  const pending = pendingEdits();
  const note = $('adv-pending');
  note.className = pending.length ? 'small warn' : 'small muted';
  note.textContent = pending.length
    ? `${pending.length} edit(s) not applied: apply them to review the config before Run.`
    : `${Object.keys(edits).length} edit(s) applied.`;
  if (review) $('run').disabled = !review.run.possible || pending.length > 0;
  for (const row of $('adv-body').querySelectorAll('tr')) {
    row.classList.toggle('pending', pending.includes(row.dataset.key));
  }
}

function filterAdvanced() {
  const words = $('adv-search').value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const written = $('adv-written').checked;
  let shownRows = 0;
  for (const row of $('adv-body').querySelectorAll('tr')) {
    const hay = row.dataset.search;
    const ok = words.every(w => hay.includes(w)) && (!written || row.dataset.written === '1');
    row.hidden = !ok;
    if (ok) shownRows += 1;
  }
  const total = $('adv-body').querySelectorAll('tr').length;
  $('adv-count').textContent = `(${shownRows} of ${total} shown, ${Object.keys(edits).length} edited)`;
}

function renderAdvanced(r) {
  const body = $('adv-body');
  body.replaceChildren();
  for (const k of r.keys) {
    const row = el('tr');
    row.dataset.key = k.key;
    row.dataset.written = k.written ? '1' : '0';
    row.dataset.search = [k.key, k.section, k.doc, k.source, k.read_when].join(' ').toLowerCase();
    if (k.edited) row.classList.add('edited');
    const units = k.units ? ` ${k.units}` : '';
    const key = td(row, k.key, 'key');
    if (k.doc) key.appendChild(el('span', 'doc', k.doc));
    if (k.read_when) key.appendChild(el('span', 'doc', `Read when: ${k.read_when}`));
    td(row, k.type);
    const meaning = k.meaning ? ` (${k.meaning})` : '';
    td(row, k.has_value ? shown(k.value) + units + meaning : 'no value', 'val');
    td(row, k.has_default ? shown(k.default) + units : 'no default', 'val');
    const src = td(row, k.source, 'src');
    if (k.reason) src.appendChild(el('span', 'doc', k.reason));
    const cell = td(row, '');
    if (k.editable) {
      const input = el('input');
      input.type = 'text';
      input.spellcheck = false;
      input.dataset.key = k.key;
      input.setAttribute('aria-label', `Edit ${k.key}`);
      input.value = edits[k.key] !== undefined ? edits[k.key] : '';
      input.placeholder = k.has_value ? shown(k.value) : '';
      input.addEventListener('input', () => {
        if (input.value.trim() === '') delete edits[k.key];
        else edits[k.key] = input.value;
        showPending();
        filterAdvanced();
      });
      cell.appendChild(input);
      if (k.minimum !== null && k.minimum !== undefined) {
        cell.appendChild(el('span', 'lock', `may be raised, not lowered: at least ${shown(k.minimum)}${units}`));
      }
      if (k.edited) cell.appendChild(el('span', 'lock', `before the edit: ${k.preset_value === null ? 'no value' : shown(k.preset_value) + units}`));
    } else {
      cell.appendChild(el('span', 'lock', k.locked));
    }
    body.appendChild(row);
  }
  filterAdvanced();
  showPending();
}

async function copyScript() {
  try {
    await navigator.clipboard.writeText(review.script);
    $('copied').textContent = 'Copied.';
  } catch (e) {
    const range = document.createRange();
    range.selectNodeContents($('script'));
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
    $('copied').textContent = 'Selected: copy with the keyboard.';
  }
}

// --- run --------------------------------------------------------------------------

async function doRun() {
  if (!review || !reviewedRequest) return;
  showAlert(null);
  $('run').disabled = true;
  try {
    job = await postJson('/api/setup/submit', Object.assign({}, reviewedRequest, { sha256: review.sha256 }));
  } catch (error) {
    showAlert(error);
    $('run').disabled = false;
    return;
  }
  $('run-note').textContent = `Launched: ${job.config_file} written (SHA-256 ${job.sha256}).`;
  $('job').hidden = false;
  $('job-name-shown').textContent = job.name;
  showJob({ state: job.state, reason: 'launched' });
  unlisted = 0;
  poll();
}

function showJob(item) {
  $('job-state').textContent = item.state === null || item.state === undefined ? 'not read' : item.state;
  $('job-state').dataset.state = item.state || '';
  $('job-reason').textContent = item.reason || '';
  const link = $('job-run');
  if (item.run_link) {
    link.href = `/#/run/${item.run_link}`;
    link.hidden = false;
  } else {
    link.hidden = true;
  }
}

async function poll() {
  clearTimeout(pollTimer);
  if (!job) return;
  try {
    const snap = await getJson('/api/monitor');
    const item = snap.jobs.find(j => j.id === job.id);
    if (item) {
      unlisted = 0;
      showJob(item);
      // Final: FAILED and LOST, and DONE once the run is linked or the monitor says why not.
      // EXITED is not final: the output checks are still to be written.
      if (item.state === 'FAILED' || item.state === 'LOST') return;
      if (item.state === 'DONE' && (item.run_link || item.run_note)) {
        if (!item.run_link) $('job-reason').textContent += `. Run page: ${item.run_note}`;
        return;
      }
    } else {
      unlisted += 1;
      if (unlisted >= UNLISTED_POLLS) {
        showJob({ state: null, reason: `The monitor does not list this job (searched ${snap.depth} levels below its root); it is in ${job.name}. Polling stopped.` });
        return;
      }
      showJob({ state: null, reason: 'not listed by the monitor yet' });
    }
  } catch (error) {
    showAlert(error);
  }
  pollTimer = setTimeout(poll, POLL_MS);
}

// --- start ------------------------------------------------------------------------

function setDark(dark) {
  document.body.classList.toggle('dark', dark);
  localStorage.setItem('ptm-workbench-dark', dark ? '1' : '0');
}

async function init() {
  const token = takeTokenFromUrl();
  setDark(localStorage.getItem('ptm-workbench-dark') === '1');
  $('dark').checked = document.body.classList.contains('dark');
  $('dark').addEventListener('change', () => setDark($('dark').checked));
  $('choices-form').addEventListener('submit', doReview);
  $('copy-script').addEventListener('click', copyScript);
  $('run').addEventListener('click', doRun);
  $('job-name').addEventListener('input', clearReview);
  $('choices').addEventListener('input', clearReview);
  $('adv-search').addEventListener('input', filterAdvanced);
  $('adv-written').addEventListener('change', filterAdvanced);
  $('adv-apply').addEventListener('click', applyEdits);
  $('adv-clear').addEventListener('click', () => {
    edits = {};
    applyEdits();
  });
  if (!token) {
    showAlert(new Error('No access token. Open the address printed in the terminal when the monitor started; it ends in ?token=...'));
    return;
  }
  try {
    presets = await getJson('/api/presets');
  } catch (error) {
    showAlert(error);
    return;
  }
  document.body.dataset.ready = '1';
  render();
}

init();
