# PTM3D workbench

A browser viewer for PTM3D run folders. A small Python server on this machine
lists the runs under a folder and serves their meshes and per-step fields to
a page that draws them in 3-D. It is to replace the results viewing of the old
`gui/`, which is frozen.

## Running it

From the repository root, with `ptm` installed (`pip install -e .`) or not:

```sh
PYTHONPATH=workbench python3 -m ptm_workbench --root /path/to/runs
```

Run from a checkout, the workbench uses that checkout's `src/python/ptm`, even
when the Python environment can import another (older) `ptm`, and its first
line names the copy used. If the copy Python actually imports is a different
one, or lacks `ptm.runs`, it stops and prints that copy's path and version and
how to fix it.

Open the address it prints in Chrome or Safari. The address carries an access
token made for this launch. `--port N` picks the port (default: the first
free one from 8780), `--depth N` how many levels of folders are searched
below the root (default 2), and `--open` opens the page in the default
browser. Stop the server with Ctrl-C.

`--session-log FILE` appends the page's diagnostics records to FILE, one JSON
object per line (see below); the folder must exist.

The server needs Python 3.8 or later and numpy; figures need matplotlib and
movies imageio-ffmpeg (`pip install -e '.[export]'`). The page
loads three.js from `ptm_workbench/static/third_party/` (see `VENDOR.md` there)
and nothing from the network. There is no build step.

## What it shows

- **Runs**: every folder under the root. Folders that open through
  `ptm.runs.open` are runs, with their facet count, steps, per-step fields
  and output times. Folders that look like runs but do not open are listed
  with the reason. Other folders are listed too. The Completion column says
  whether the engine recorded that it finished the run (`run_complete.txt`):
  complete, no record (the run predates the record or did not finish),
  NOT complete, an interrupted write, or recorded in some chunks only.
- **Run**: the mesh in 3-D with each facet colored by the field at one step.
  The run record above the view states the completion record once and, for
  a run not recorded as complete, what the checks for older runs found
  (heuristics for the values older engines wrote where they computed no
  temperature).
  Drag to rotate, right-drag or shift-drag to pan, scroll to zoom. The step
  slider, the arrow keys and Play change the step. A new step replaces the
  facet values on the GPU and leaves the mesh in place. Colormap and limits
  change only shader constants. The colorbar gives the field and its units.
  A field written at some steps only says so at the other steps, rather than
  showing old values.
- **Map or plan**: the toggle above the field (or the M key) switches to a
  2-D view of the same values, with the same colormap, limits, step and
  picked facet. A global run gets an equirectangular map in east longitude
  and latitude; a facet on the 180 degree meridian is drawn on both sides
  and a facet at a pole reaches the pole line (see `ptm_workbench/maps.py`).
  A regional run gets a plan view from above, in meters from the center of
  the mesh, with no coordinates.
- **Pick**: click a facet to show its values through the run, and, if the
  run wrote per-step depth frames (`output.map_depths_per_step`), its
  temperature against depth at the step on screen, with the depth each was
  asked for when the engine moved it to a grid node. A run without depth
  frames says so.
- **Run record**: what the folder records about how the run was made
  (`ptm.runs.Run.record`): frames found against frames expected per field,
  with an incomplete run labeled INCOMPLETE, the engine version and git sha,
  and the view-factor route, each UNKNOWN with the reason when the run does
  not record it.
- **Figure... and Animation...**: `ptm.export.figure` (PNG, PDF, caption
  draft) and `ptm.export.animation` (MP4) run in the server and write into a
  folder named on the page, which must exist and lie outside the served
  folder and outside every run folder. The page lists the files, shows the
  provenance record as written, and the same call as a script. A movie needs
  imageio-ffmpeg in the server's Python; without it the page says so and
  nothing is written. One export runs at a time; it goes on if the page is
  closed, and the page lists it again when reopened.
- **Compare...**: B - A of one field on run A's mesh (`ptm.compare`), with a
  diverging colormap and limits symmetric about 0, and the statistics of the
  difference at each step. Runs on different meshes are refused with
  ptm.compare's reason. Steps pair one to one only when the two time axes
  are equal; otherwise the page shows ptm.compare's reason and draws nothing
  until a pair of steps is given, which then moves both runs together. A
  picked facet shows both runs' series.
- **Ice stability**: the run's own ice products, read with `Run.stat` at the
  retention age of 1 Gyr (water ice is stable where a model layer still
  holds ice after 1 Gyr). The depth of the ice table below the surface, with
  facets that keep no ice within the column in gray, and the retention class
  with a categorical legend, in 3-D and in the 2-D view. A header states the
  criterion, the age, the column and the inventory from
  `statistics/ice_retention.txt`; a picked facet gives its depth to stable
  ice, "no stable ice within the column" or "not evaluated". A product that
  `Run.stat` refuses (no record, another age, a checksum that does not match)
  or that is absent is listed with the reason, and nothing is drawn in its
  place. The legacy flux-threshold depth is named, not drawn.
- **Restored view**: field, step, colormap, limits set by hand, 2-D or 3-D,
  and the picked facet are kept per run in the browser, and the Runs page
  links the page last open, so a closed browser picks up where it was.

Values are the float32 values the engine wrote, sent unchanged. The mesh is
moved into a local frame for display: its bounding box is centered on the
origin, and a regional mesh is turned so that the radial direction through its center
points up (its azimuth is arbitrary, so up the screen is not north).
Absolute positions are not sent to the page. Longitudes and latitudes are
sent only for the map of a global run; a regional run's plan view uses the
local frame alone.

## New model

`python -m ptm_workbench.monitor --root DIR` serves, besides the monitor at
`/monitor`, the New-model page at `/new`: pick a body, a model type and a
time window, give the few choices the preset asks for, and review exactly
what will run before anything does. The review shows the config as it will
be written, every key the preset wrote with its value, the engine default,
the source and the reason, the issues `ptm.config.validate` found (an error
blocks the run), the command and environment from `ptm.jobs.plan`, the
engine binary and whether it was built from its checkout's HEAD, the input
files with their SHA-256, the size from `ptm.estimate` (the wall time is
not predicted; the monitor shows the time left in each phase once the run
starts), and a Python script that writes the same config bytes and prints
the same command. Choice labels and values carry the unit of the engine key
the choice sets, from `ptm.config.schema`.

Run writes the config to `DIR/<name>/config.yaml`, exactly as reviewed, and
launches it with `ptm.jobs.submit` into `DIR/<name>/run`; the monitor then
lists the job and, once it is DONE from its completion record, links its
run. A run needs the server started with `--allow-run`; without it the page
reviews only. `--engine` and `--engine-cwd` choose the engine binary and
its working folder (default: as `ptm.run.resolve_engine` finds them). A
run is refused when the config built from the choices does not have the
SHA-256 the page showed, when an issue is an error, or when the folder
already holds other files.

Every model type, body, window, default, value and reason on the page comes
from `ptm.presets`, `ptm.config`, `ptm.jobs.plan` and `ptm.estimate` through
the endpoints `GET /api/presets`, `GET /api/schema`, `POST /api/setup/build`
and `POST /api/setup/submit`; a test fails if the page or its server code
writes a config key or a preset value of its own.

## Access

The server listens on 127.0.0.1 only. Every API request must carry the
launch token. Requests whose `Host` is not the loopback address, or whose
`Origin` is another site, are refused, so other web pages open in the same
browser cannot read run data. The API reads runs and never writes to the
served folder. The POST requests are the two exports, which need the token,
a JSON body, and an output folder outside the served folder and the run
folders, and the page's diagnostics record (below). The monitor's server
adds the New-model page's two POST requests (above); only a run, with
`--allow-run`, writes under the served folder, and only into the job's own folder.

## Client diagnostics

So that a report such as "the view is smooth" can be tied to a display, the
page posts a small record (`POST /api/diagnostics`, schema in
`ptm_workbench/diagnostics.py`) when it loads, when the window is resized,
when the device pixel ratio changes (the window moved to another display, or
the zoom changed), when a run opens or the view switches between 3-D and 2-D,
and every 10 s while the view is being turned, zoomed or played. A record
holds the screen size in CSS pixels, the device pixel ratio, the window and
view sizes in CSS and device pixels, the GPU and browser names the browser
reports, and, while the view is worked, the median and 95th percentile of
the time between animation frames and of the draw call. The server prints
one line per record on standard error and, with `--session-log FILE`,
appends the record to FILE. Nothing leaves the machine. Records are checked
against the schema (no other keys, ASCII text of bounded length, at most
4 kB) and need the access token.

## Layout

| Path | Contents |
|---|---|
| `ptm_workbench/server.py` | HTTP server, access checks, endpoints |
| `ptm_workbench/library.py` | run folders under the root, opened through `ptm.runs` |
| `ptm_workbench/formats.py` | binary formats of the geometry, frame and series endpoints |
| `ptm_workbench/diagnostics.py` | the page's diagnostics record: schema, check, one-line summary, session log |
| `ptm_workbench/maps.py` | longitude-latitude map mesh of a global run, and which 2-D view a run gets |
| `ptm_workbench/actions.py` | exports (checked requests, one background job at a time) and comparisons |
| `ptm_workbench/ice.py` | ice products of the Ice stability page, through `Run.stat` |
| `ptm_workbench/newmodel.py` | the New-model page: presets, schema, review (`ptm.presets`, `ptm.jobs.plan`, `ptm.estimate`) and launch (`ptm.jobs.submit`) |
| `ptm_workbench/monitor/` | the monitor page and the server that also serves the New-model page |
| `ptm_workbench/static/` | page, styles, scripts; `js/renderer.js` is the renderer interface and `js/renderer_three.js` its three.js implementation |
| `tests/test_workbench.py` | HTTP tests against run folders written in a temporary directory (`python3 workbench/tests/test_workbench.py`) |
| `tests/test_ptm_import.py` | which `ptm` is imported when an older one is first on the path: this checkout's, or a refusal naming the one imported (`python3 workbench/tests/test_ptm_import.py`) |
| `tests/test_newmodel.py` | the New-model endpoints with a fake engine: the review equals `ptm`'s answers, the script writes the same bytes, launch and refusals, and a guard against config keys and preset values in the page (`python3 workbench/tests/test_newmodel.py`) |
| `tests/browser/smoke_newmodel.py` | the New-model page in headless Chrome or Chromium, with the fake engine (or a real one, `--engine`): setup, review, one Advanced edit, run to DONE, the monitor and the Run page, and no console error (`python3 workbench/tests/browser/smoke_newmodel.py`). CI runs it in the non-blocking `browser smoke` workflow; `tests/browser/cdp.py` is its standard-library DevTools client |
| `tests/test_diagnostics.py` | the diagnostics endpoint: token, size cap, validation, standard error and session log (`python3 workbench/tests/test_diagnostics.py`) |
