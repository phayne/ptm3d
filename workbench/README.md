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

Open the address it prints in Chrome or Safari. The address carries an access
token made for this launch. `--port N` picks the port (default: the first
free one from 8780), `--depth N` how many levels of folders are searched
below the root (default 2), and `--open` opens the page in the default
browser. Stop the server with Ctrl-C.

The server needs Python 3.8 or later and numpy, and nothing else. The page
loads three.js from `ptm_workbench/static/third_party/` (see `VENDOR.md` there)
and nothing from the network. There is no build step.

## What it shows

- **Runs**: every folder under the root. Folders that open through
  `ptm.runs.open` are runs, with their facet count, steps, per-step fields
  and output times. Folders that look like runs but do not open are listed
  with the reason. Other folders are listed too.
- **Run**: the mesh in 3-D with each facet colored by the field at one step.
  Drag to rotate, right-drag or shift-drag to pan, scroll to zoom. The step
  slider, the arrow keys and Play change the step. A new step replaces the
  facet values on the GPU and leaves the mesh in place. Colormap and limits
  change only shader constants. The colorbar gives the field and its units.
  A field written at some steps only says so at the other steps, rather than
  showing old values.

Values are the float32 values the engine wrote, sent unchanged. The mesh is
moved into a local frame for display: its bounding box is centered on the
origin, and a regional mesh is turned so that the radial direction through its center
points up (its azimuth is arbitrary, so up the screen is not north).
Absolute positions and latitudes and longitudes are not sent to the page.

## Access

The server listens on 127.0.0.1 only. Every API request must carry the
launch token. Requests whose `Host` is not the loopback address, or whose
`Origin` is another site, are refused, so other web pages open in the same
browser cannot read run data. The API is read-only.

## Layout

| Path | Contents |
|---|---|
| `ptm_workbench/server.py` | HTTP server, access checks, endpoints |
| `ptm_workbench/library.py` | run folders under the root, opened through `ptm.runs` |
| `ptm_workbench/formats.py` | binary formats of the geometry, frame and series endpoints |
| `ptm_workbench/static/` | page, styles, scripts; `js/renderer.js` is the renderer interface and `js/renderer_three.js` its three.js implementation |
| `tests/test_workbench.py` | HTTP tests against run folders written in a temporary directory (`python3 workbench/tests/test_workbench.py`) |
