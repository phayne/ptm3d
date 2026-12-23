// "Copy as script": the Python, with ptm.runs, that reads the values the view shows: the frame
// behind the colors, the color limits, the picked facet's series and, if the run wrote depth
// frames, its profile. The page does not know where the runs are (no absolute path reaches it),
// so the script starts from ROOT, the folder given to --root, for the reader to fill in.

// A Python string literal. JSON's escapes (\" \\ \n \uXXXX) are valid in Python strings.
const py = s => JSON.stringify(String(s));

// A float as Python reads it back to the same double: the shortest round-trip form.
const pyFloat = v => (Number.isFinite(v) ? String(v) : (Number.isNaN(v) ? 'float("nan")' : (v > 0 ? 'float("inf")' : '-float("inf")')));

// Text as '#' comment lines of at most `width` characters.
function commentLines(text, width = 96) {
  const out = [];
  let line = '#';
  for (const word of String(text).split(/\s+/).filter(Boolean)) {
    if (line.length + 1 + word.length > width && line !== '#') { out.push(line); line = '#'; }
    line += ' ' + word;
  }
  if (line !== '#') out.push(line);
  return out;
}

export function buildScript(state) {
  const { run, field, step, utc, hours, lo, hi, limits, colormap, face, mode, profile, frame } = state;
  const L = [];
  L.push('# Values shown in the PTM3D workbench, read with ptm.runs.');
  L.push(`# Run ${run.name === '.' ? '(the root folder)' : run.name}: ${field.label}${field.units_display ? ` (${field.units_display})` : ''}, step ${step} (steps 0 to ${run.steps - 1}), ${utc} UTC, ${hours} h after step 0.`);
  L.push('from pathlib import Path');
  L.push('');
  L.push('import numpy as np');
  L.push('from ptm import runs');
  L.push('');
  L.push('# The folder given to --root when the workbench started. The page is not told it: fill it in.');
  L.push('ROOT = Path("/path/to/the/root/folder")');
  L.push(run.name === '.' ? 'run = runs.open(ROOT)' : `run = runs.open(ROOT / ${py(run.name)})`);
  L.push('');
  L.push(`FIELD, STEP = ${py(field.name)}, ${step}`);
  if (field.complete || (field.steps || []).includes(step)) {
    L.push('values = run.frame(FIELD, STEP)  # float32, one value per facet, the values behind the colors');
    if (field.note) L.push(...commentLines(field.note));
  } else {
    L.push(`values = None  # ${field.name} has no stored frame at this step`);
  }
  const how = limits ? limits.charAt(0).toLowerCase() + limits.slice(1) : 'as shown';
  L.push(`LO, HI = ${pyFloat(lo)}, ${pyFloat(hi)}  # color limits (${how}); colormap ${py(colormap)}`);
  if (face >= 0) {
    L.push('');
    L.push(`FACE = ${face}  # the picked facet`);
    L.push('steps = list(run.field(FIELD).steps)');
    L.push('series = run.series(FIELD, FACE, steps=steps)  # the series panel');
    L.push('hours = run.times().elapsed_hours[steps]  # its x axis [h after step 0]');
    if (mode === 'map') {
      L.push('geometry = run.geometry()');
      L.push('lon, lat = geometry.lon[FACE], geometry.lat[FACE]  # facet center, the ring on the map');
      L.push(...commentLines(`East longitude in [-180, 180] and latitude, degrees, from the body-centered mesh: ${frame || 'the mesh frame'}.`));
    }
    if (profile) {
      L.push('');
      L.push('# Temperature against depth at this facet and step: the surface field, then the depth fields.');
      L.push(`PROFILE = [${profile.names.map(py).join(', ')}]`);
      L.push(`DEPTH_M = [${profile.depths.map(pyFloat).join(', ')}]  # as in the table`);
      if (profile.depths.filter(z => z === 0).length > 1) {
        L.push('# 0 m appears twice: the surface field, then the depth field at the grid\'s top node.');
      }
      L.push('profile = np.array([run.series(name, FACE, steps=[STEP])[0] if STEP in run.field(name).steps');
      L.push('                    else np.nan for name in PROFILE], dtype=np.float32)');
    }
  }
  return L.join('\n') + '\n';
}
