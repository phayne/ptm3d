// Monitor page: jobs and campaigns under the root folder, updated live from the server's event
// stream. Every state is the one ptm.jobs or ptm.campaign judged; the page only displays it.
// The stream is read with fetch, so that the token travels in the header (EventSource cannot
// send one). Data from the server is only ever set as text, never parsed as HTML.

import { takeTokenFromUrl } from './api.js';

const $ = id => document.getElementById(id);
const TOKEN_HEADER = 'X-PTM-Token';
const RETRY_MS = 3000;

// Word, symbol and meaning of each state, in the order of the legend.
const STATES = [
  ['RUNNING', '▶', 'heartbeat fresh, progress or CPU time within the stall limit'],
  ['DONE', '✓', 'completion record, every output check passed'],
  ['EXITED', '◐', 'engine exited with code 0, output checks not complete'],
  ['STALLED', '‖', 'no progress and no CPU time past the stall limit'],
  ['LOST', '!', 'heartbeat stale, processes gone, no exit recorded'],
  ['FAILED', '✗', 'nonzero exit, a failed output check, or no output check recorded'],
  ['REFUSED', '⊘', 'submit refused before a job started'],
  ['PENDING', '○', 'not submitted yet'],
  ['HELD', '◌', 'waits for a view-factor file another cell builds'],
  ['UNKNOWN', '?', 'not judged: no job record or no heartbeat, a stale heartbeat while a process runs, or another host'],
];
const STATE_INFO = Object.fromEntries(STATES.map(([s, sym, meaning]) => [s, { sym, meaning }]));
// States that raise an alert; their reason is shown in the warning color.
const ALERT_STATES = new Set(['STALLED', 'LOST', 'FAILED', 'REFUSED', null, undefined]);
const UNITS_DISPLAY = { 'W/m^2': 'W m⁻²' };

let token = null;
let snapshot = null;
let selected = null;           // "<campaign>/<cell>" whose row is highlighted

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

function stateKey(state) {
  return state === null || state === undefined ? 'NOTREAD' : state;
}

function stateLabel(state) {
  if (state === null || state === undefined) return '! not read';
  const info = STATE_INFO[state];
  return info ? `${info.sym} ${state}` : state;
}

function age(seconds) {
  if (seconds === null || seconds === undefined) return 'none written';
  if (seconds < 90) return `${seconds.toFixed(0)} s ago`;
  if (seconds < 5400) return `${(seconds / 60).toFixed(0)} min ago`;
  return `${(seconds / 3600).toFixed(1)} h ago`;
}

function duration(seconds) {
  if (seconds < 90) return `${seconds.toFixed(0)} s`;
  if (seconds < 5400) return `${(seconds / 60).toFixed(0)} min`;
  return `${(seconds / 3600).toFixed(1)} h`;
}

function gib(bytes) {
  return `${(bytes / 2 ** 30).toFixed(1)} GiB`;
}

export function units(text) {
  return UNITS_DISPLAY[text] || text || '';
}

// A gate's number with its units. The server chose the digits so that the shown measured value
// and threshold compare as the values do.
function withUnits(text, gate) {
  const u = gate.units_display || units(gate.units);
  return u && text && text !== 'not measured' ? `${text} ${u}` : text;
}

const ENDED = new Set(['DONE', 'FAILED', 'EXITED', 'LOST']);

function progress(job) {
  const p = job && job.progress;
  if (!p) return 'none read';
  const text = `${p.phase ? p.phase + ': ' : ''}${p.done} / ${p.total}`;
  return ENDED.has(job.state) ? `last reported ${text}` : text;
}

async function request(path, options = {}) {
  const headers = Object.assign({ [TOKEN_HEADER]: token || '' }, options.headers || {});
  const response = await fetch(path, Object.assign({}, options, { headers, cache: 'no-store' }));
  let body = null;
  try { body = await response.json(); } catch (e) { /* not JSON */ }
  if (!response.ok) throw new Error((body && body.error) || `HTTP ${response.status}`);
  return body;
}

// --- actions --------------------------------------------------------------------

function openRun(job) {
  window.location.href = `/#/run/${job.run_link}`;
}

async function showCommand(job) {
  try {
    const result = await request(`/api/monitor/command/${job.id}`);
    $('command-name').textContent = result.name;
    $('command-note').textContent = result.note;
    $('command-text').value = result.command;
    $('command-copied').textContent = '';
    $('command-dialog').showModal();
  } catch (error) {
    showAlert(error);
  }
}

let stopTarget = null;

function askStop(job) {
  stopTarget = job;
  $('stop-name').textContent = job.name;
  $('stop-note').textContent = (snapshot && snapshot.stop_note) || '';
  $('stop-error').hidden = true;
  $('stop-dialog').showModal();
}

async function confirmStop() {
  if (!stopTarget) return;
  try {
    await request('/api/monitor/stop', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job: stopTarget.id, confirm: stopTarget.name }),
    });
    $('stop-dialog').close();
    stopTarget = null;
  } catch (error) {
    $('stop-error').textContent = error.message;
    $('stop-error').hidden = false;
  }
}

function actions(cell, job) {
  if (!job) return;
  if (job.state === 'DONE') {
    if (job.run_link) {
      const a = el('a', null, 'Open run');
      a.href = `/#/run/${job.run_link}`;
      a.dataset.focus = `${job.id}:open`;
      cell.appendChild(a);
    } else if (job.run_note) {
      cell.appendChild(el('span', 'muted small', `Run page: ${job.run_note}`));
    }
  }
  if (job.has_record) {
    const copy = el('button', null, 'Copy as command');
    copy.type = 'button';
    copy.dataset.focus = `${job.id}:copy`;
    copy.addEventListener('click', () => showCommand(job));
    cell.appendChild(copy);
  }
  if (job.can_stop) {
    const stop = el('button', 'danger', 'Stop at boundary');
    stop.type = 'button';
    stop.dataset.focus = `${job.id}:stop`;
    stop.addEventListener('click', () => askStop(job));
    cell.appendChild(stop);
  }
  if (job.stop_requested) cell.appendChild(el('span', 'muted small', ' stop requested'));
}

// --- rendering ------------------------------------------------------------------

function renderFacts(snap) {
  const d = snap.disk;
  const disk = d.free_bytes === null ? (d.error || 'free space unknown')
    : `${gib(d.free_bytes)} free of ${gib(d.total_bytes)} (GiB = 2\u00B3\u2070 bytes)`;
  const mode = snap.allow_stop ? 'Stop at boundary offered (--allow-stop)' : 'Read only';
  const floor = d.floor_source.replace(/\.?$/, '.');
  $('facts').textContent = `Root folder, ${snap.depth} levels searched. Disk: ${disk}. `
    + `Disk floor: ${floor} ${mode}.`;
}

function renderAlerts(snap) {
  const list = $('alerts');
  list.replaceChildren();
  for (const a of snap.alerts) {
    const li = el('li', `sev-${a.severity}`);
    li.appendChild(el('span', 'kind', `${a.severity === 'critical' ? '✗' : '!'} ${a.kind}`));
    li.appendChild(el('span', 'where', a.where));
    li.appendChild(el('span', 'text', a.text));
    list.appendChild(li);
  }
  $('alerts-none').hidden = snap.alerts.length > 0;
}

function renderLegend() {
  const box = $('legend');
  if (box.childElementCount) return;
  for (const [state, sym, meaning] of STATES) {
    const item = el('span', 'item');
    item.appendChild(el('span', `swatch s-${state}`));
    item.appendChild(el('span', 'state', `${sym} ${state}`));
    item.appendChild(el('span', 'meaning', meaning));
    box.appendChild(item);
  }
}

function cellMeta(cell) {
  const job = cell.job;
  if (cell.state === 'DONE') {
    const verdicts = cell.gates.map(g => g.verdict);
    const pass = verdicts.filter(v => v === 'PASS').length;
    const gates = verdicts.length ? `gates ${pass}/${verdicts.length} pass` : 'no gate results';
    return `${cell.wall_s !== null ? duration(cell.wall_s) + ', ' : ''}${gates}`;
  }
  if (job && (cell.state === 'RUNNING' || cell.state === 'STALLED')) {
    return `${progress(job)}; heartbeat ${age(job.heartbeat_age_s)}`;
  }
  return cell.attempt > 1 ? `attempt ${cell.attempt}` : '';
}

function renderGrid(camp, container) {
  const grid = el('div', 'grid');
  grid.setAttribute('role', 'list');
  for (const cell of camp.cells) {
    const key = `${camp.name}/${cell.name}`;
    const done = cell.state === 'DONE' && cell.job && cell.job.run_link;
    const tile = el('button', `cell s-${stateKey(cell.state)}${selected === key ? ' selected' : ''}`);
    tile.type = 'button';
    tile.setAttribute('role', 'listitem');
    tile.title = done ? 'Open this run in the Run page' : 'Show this cell in the table below';
    tile.dataset.cell = cell.name;
    tile.dataset.state = stateKey(cell.state);
    tile.dataset.focus = `tile:${key}`;
    tile.appendChild(el('span', 'cname', cell.name));
    tile.appendChild(el('span', 'cstate', stateLabel(cell.state)));
    tile.appendChild(el('span', 'cmeta', cellMeta(cell)));
    tile.addEventListener('click', () => {
      if (done) return openRun(cell.job);
      selected = key;
      render(snapshot);
      const row = document.querySelector(`tr[data-key="${CSS.escape(key)}"]`);
      if (row) row.scrollIntoView({ block: 'center' });
    });
    grid.appendChild(tile);
  }
  container.appendChild(grid);
}

function renderCellTable(camp, container) {
  const table = el('table', 'table');
  const head = el('tr');
  for (const h of ['Cell', 'State', 'Try', 'Heartbeat', 'Progress', 'Time left or wall time',
    'Why this state', 'Actions']) head.appendChild(el('th', null, h));
  table.appendChild(el('thead')).appendChild(head);
  const body = el('tbody');
  for (const cell of camp.cells) {
    const key = `${camp.name}/${cell.name}`;
    const row = el('tr', selected === key ? 'selected' : null);
    row.dataset.key = key;
    const job = cell.job;
    td(row, cell.name);
    td(row, stateLabel(cell.state), 'state');
    td(row, cell.attempt, 'num');
    td(row, job ? age(job.heartbeat_age_s) : '');
    td(row, job ? progress(job) : '');
    td(row, cell.state === 'DONE' && cell.wall_s !== null ? `took ${duration(cell.wall_s)}`
      : (job ? job.eta : ''));
    td(row, cell.reason, ALERT_STATES.has(cell.state) ? 'reason' : 'why');
    actions(td(row, null, 'actions'), job);
    body.appendChild(row);
  }
  table.appendChild(body);
  container.appendChild(table);
}

// An area fraction to 0.1%, never rounded to 0% or 100% when it is neither.
function percent(fraction) {
  const text = (100 * fraction).toFixed(1);
  if (text === '100.0' && fraction < 1) return '>99.9%';
  if (text === '0.0' && fraction > 0) return '<0.1%';
  return `${text}%`;
}

function testedText(g) {
  const evaluated = g.verdict === 'PASS' || g.verdict === 'FAIL';
  if (!evaluated && !g.n_region) return 'not evaluated';
  const where = g.region ? `region ${g.region}` : 'mesh';
  let text = `${g.n_population} of ${g.n_region} facets of the ${where}`;
  if (g.area_fraction_of_region !== null && g.area_fraction_of_region !== undefined) {
    const area = `${percent(g.area_fraction_of_region)} of its area`;
    text = g.weighting === 'area' ? `${area} (${text})` : `${text}, ${area}`;
  }
  if (g.weighting !== 'area' && g.weighting !== 'facet') {
    text += ' (weighting not recorded: the gate has no definition in campaign.json)';
  }
  return text;
}

function renderGates(camp, container) {
  if (!camp.gates.length) {
    container.appendChild(el('p', 'muted', 'This campaign has no gate.'));
    return;
  }
  const defs = Object.fromEntries(camp.gates.map(g => [g.key, g]));
  container.appendChild(el('h4', 'subhead', 'Gate results per cell'));
  const table = el('table', 'table gates');
  const head = el('tr');
  for (const h of ['Cell', 'Gate', 'Measured', 'Passes if', 'Measured \u2212 threshold', 'Verdict',
    'Facets tested', 'Excluded facets (reason)']) head.appendChild(el('th', null, h));
  table.appendChild(el('thead')).appendChild(head);
  const body = el('tbody');
  let rows = 0;
  for (const cell of camp.cells) {
    for (const g of cell.gates) {
      rows += 1;
      const row = el('tr');
      row.dataset.gate = `${cell.name}/${g.key}`;
      td(row, cell.name);
      const name = td(row, g.key);
      name.appendChild(el('div', 'rule', g.rule));
      td(row, withUnits(g.measured_text, g), 'num');
      td(row, `${g.passes_if} ${withUnits(g.threshold_text, g)}`, 'num');
      td(row, g.margin_text ? withUnits(g.margin_text, g) : '', 'num');
      const verdict = td(row, g.verdict === 'PASS' ? '✓ PASS'
        : g.verdict === 'FAIL' ? '✗ FAIL' : '? NOT EVALUATED',
      `state verdict-${(g.verdict || 'NOT').split(' ')[0]}`);
      verdict.title = g.reason || '';
      td(row, testedText(g));
      const excluded = td(row, null);
      const list = g.exclusions.length ? g.exclusions
        : ((defs[g.key] && defs[g.key].exclude) || []).map(x => ({ name: x.name, reason: x.reason }));
      if (list.length) {
        if (list.length > 1) excluded.appendChild(el('div', 'muted small', 'Sets may overlap.'));
        const ul = el('ul', 'excluded');
        for (const x of list) {
          const k = x.n_removed_from_region;
          const n = k !== undefined ? `: ${k} facet${k === 1 ? '' : 's'} removed` : '';
          ul.appendChild(el('li', null, `${x.name}${n} (${x.reason})`));
        }
        excluded.appendChild(ul);
      } else {
        excluded.textContent = 'none';
      }
      body.appendChild(row);
    }
  }
  table.appendChild(body);
  if (rows) container.appendChild(table);
  else container.appendChild(el('p', 'muted', 'No gate results yet: gates are evaluated on DONE cells.'));
}

function renderCampaigns(snap) {
  const box = $('campaigns');
  box.replaceChildren();
  for (const camp of snap.campaigns) {
    const section = el('section', 'campaign');
    section.dataset.campaign = camp.name;
    section.appendChild(el('h3', null, camp.name));
    if (camp.error) {
      section.appendChild(el('p', 'warn', camp.error));
      box.appendChild(section);
      continue;
    }
    const counts = Object.entries(camp.counts).map(([s, n]) => `${n} ${s}`).join(', ');
    section.appendChild(el('p', 'muted', `${camp.cells.length} cells: ${counts}. Jobs at once: `
      + `${camp.max_concurrent}.`));
    section.appendChild(el('p', 'eta', camp.eta.text));
    if (camp.eta.seconds === 0 && camp.eta.cells_left > 0) {
      section.appendChild(el('p', 'note', 'A running cell has passed the mean wall time of the '
        + 'DONE cells, so the time it has left is not known; the estimate above counts it as 0.'));
    }
    for (const note of camp.notes) section.appendChild(el('p', 'note', note));
    renderGrid(camp, section);
    renderCellTable(camp, section);
    renderGates(camp, section);
    box.appendChild(section);
  }
  $('campaigns-none').hidden = snap.campaigns.length > 0;
}

function renderJobs(snap) {
  const body = $('jobs-body');
  body.replaceChildren();
  for (const job of snap.jobs) {
    const row = el('tr');
    row.dataset.job = job.name;
    td(row, job.name);
    td(row, stateLabel(job.state), `state s-${stateKey(job.state)}`);
    td(row, job.state === null ? '' : age(job.heartbeat_age_s));
    td(row, progress(job));
    td(row, job.eta || '');
    td(row, job.submitted_utc || '');
    td(row, job.reason, ALERT_STATES.has(job.state) ? 'reason' : 'why');
    actions(td(row, null, 'actions'), job);
    body.appendChild(row);
  }
  $('jobs-none').hidden = snap.jobs.length > 0;
}

function renderPolicy(snap) {
  const p = snap.machine_policy;
  const box = $('gpu-policy');
  box.dataset.state = p.state;
  const required = p.require_machine_policy ? ' The user settings require a machine policy.' : '';
  box.textContent = `GPU jobs on this machine: ${p.gpu_jobs} (${p.text}).${required}`;
  box.classList.toggle('warn', p.gpu_jobs !== 'allowed' || p.state === 'invalid');
}

function hostStatus(host) {
  const read = host.read_age_s === null ? ''
    : `Last read ${age(host.read_age_s)} (took ${host.took_s.toFixed(1)} s). `;
  const every = `Read every ${duration(host.every_s)}, ${duration(host.timeout_s)} allowed per request.`;
  if (host.state === 'not read') return `Not read yet. ${every}`;
  if (host.state === 'reading') return `First reading under way (${duration(host.reading_for_s)} so far). ${every}`;
  if (host.state === 'error') {
    return `${read}Last attempt ${age(host.error_age_s)} failed${host.read_age_s === null
      ? '; never read' : '; the jobs below are from the last good reading'}. ${every}`;
  }
  return `${read}${every}`;
}

function renderRemote(snap) {
  const box = $('remote');
  box.replaceChildren();
  for (const host of snap.remote) {
    const section = el('section', 'host');
    section.dataset.host = host.name;
    section.dataset.state = host.state;
    section.appendChild(el('h3', null, `${host.name}: ${host.roots.join(', ')}`));
    section.appendChild(el('p', 'muted', hostStatus(host)));
    if (host.error) section.appendChild(el('p', 'warn host-error', host.error));
    if (host.jobs.length) {
      const table = el('table', 'table');
      const head = el('tr');
      for (const h of ['Job', 'State', 'Heartbeat', 'Progress', 'Time left', 'Submitted (UTC)',
        'Why this state']) head.appendChild(el('th', null, h));
      table.appendChild(el('thead')).appendChild(head);
      const body = el('tbody');
      for (const job of host.jobs) {
        const row = el('tr');
        row.dataset.job = `${host.name}:${job.root}/${job.name}`;
        td(row, host.roots.length > 1 ? `${job.root}/${job.name}` : job.name);
        td(row, stateLabel(job.state), `state s-${stateKey(job.state)}`);
        td(row, age(job.heartbeat_age_s));
        td(row, progress(job));
        td(row, job.eta || '');
        td(row, job.submitted_utc || '');
        td(row, job.reason, ALERT_STATES.has(job.state) ? 'reason' : 'why');
        body.appendChild(row);
      }
      table.appendChild(body);
      section.appendChild(table);
    } else if (host.read_age_s !== null) {
      section.appendChild(el('p', 'muted', 'No job (job/job.json) in the folders directly under these roots.'));
    }
    box.appendChild(section);
  }
  $('remote-none').hidden = snap.remote.length > 0;
}

function render(snap) {
  if (!snap) return;
  // The tables are rebuilt on each update; the focused control is focused again after it
  const focused = document.activeElement && document.activeElement.dataset
    ? document.activeElement.dataset.focus : null;
  renderFacts(snap);
  renderAlerts(snap);
  renderLegend();
  renderCampaigns(snap);
  renderJobs(snap);
  renderPolicy(snap);
  renderRemote(snap);
  if (focused) {
    const again = document.querySelector(`[data-focus="${CSS.escape(focused)}"]`);
    if (again) again.focus({ preventScroll: true });
  }
}

// --- the event stream -------------------------------------------------------------

function setLive(text, down) {
  const live = $('live');
  live.textContent = text;
  live.classList.toggle('down', !!down);
}

function handleEvent(block) {
  let event = 'message';
  const data = [];
  for (const line of block.split('\n')) {
    if (line.startsWith('event:')) event = line.slice(6).trim();
    else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
  }
  if (event !== 'snapshot' || !data.length) return;
  snapshot = JSON.parse(data.join('\n'));
  document.body.dataset.updates = String(Number(document.body.dataset.updates || 0) + 1);
  render(snapshot);
  setLive(`live, updated ${new Date(snapshot.time_unix * 1000).toLocaleTimeString()}`);
}

async function stream() {
  for (;;) {
    try {
      const response = await fetch('/api/monitor/events',
        { headers: { [TOKEN_HEADER]: token }, cache: 'no-store' });
      if (!response.ok) {
        let message = `HTTP ${response.status}`;
        try { message = (await response.json()).error || message; } catch (e) { /* not JSON */ }
        if (response.status === 401 || response.status === 403) {
          setLive('not connected', true);
          showAlert(new Error(message));
          return;
        }
        throw new Error(message);
      }
      showAlert(null);
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n?/g, '\n');
        let cut;
        while ((cut = buffer.indexOf('\n\n')) >= 0) {
          handleEvent(buffer.slice(0, cut));
          buffer = buffer.slice(cut + 2);
        }
      }
      setLive('disconnected, reconnecting', true);
    } catch (error) {
      setLive(`disconnected (${error.message}), reconnecting`, true);
    }
    await new Promise(resolve => setTimeout(resolve, RETRY_MS));
  }
}

function setDark(dark) {
  document.body.classList.toggle('dark', dark);
  localStorage.setItem('ptm-workbench-dark', dark ? '1' : '0');
}

function init() {
  token = takeTokenFromUrl();
  setDark(localStorage.getItem('ptm-workbench-dark') === '1');
  $('dark').checked = document.body.classList.contains('dark');
  $('dark').addEventListener('change', () => setDark($('dark').checked));
  $('stop-confirm').addEventListener('click', confirmStop);
  $('command-copy').addEventListener('click', async () => {
    const text = $('command-text');
    try {
      await navigator.clipboard.writeText(text.value);
      $('command-copied').textContent = 'Copied.';
    } catch (e) {
      text.select();
      $('command-copied').textContent = 'Select and copy with the keyboard.';
    }
  });
  renderLegend();
  if (!token) {
    setLive('not connected', true);
    showAlert(new Error('No access token. Open the address printed in the terminal when the monitor started; it ends in ?token=...'));
    return;
  }
  stream();
}

init();
