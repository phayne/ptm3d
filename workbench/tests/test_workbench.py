#!/usr/bin/env python3
"""The workbench server against run folders written in a temporary directory.

No engine, no browser, no network beyond 127.0.0.1. The test writes the
files the engine writes (``mesh.ply``, ``time_steps.txt``, ``metadata.txt``
and per-step frames of a uint32 count followed by one float32 per facet),
starts the server on a free loopback port, and reads everything back over
HTTP.

What is checked:

1. access: no token or a wrong token is refused on the API, a foreign
   ``Host`` or ``Origin`` is refused everywhere, only GET and HEAD are served;
2. the run library lists runs, refused folders with their reason, and other
   folders, and no response carries an absolute path;
3. binary layouts: geometry header offsets, vertices in the local display
   frame, frame bodies equal to the frame files after their count header,
   bit for bit, padding, uint16 codes with offset and scale, series bodies;
4. values: frames, series and default limits equal what :mod:`ptm.runs`
   reads, across chunk boundaries and for fields written at some steps;
   the run record says in one short line per field how many of its steps
   are stored, claims "every Nth step" only for steps exactly N apart,
   groups the fields with no frame in one line, and keeps the missing
   steps for a list shown on request;
5. the vendored three.js files match the hashes recorded in VENDOR.md;
6. the longitude-latitude map covers the sphere once, whatever the poles
   and the date line cut, each point in the facet a ray from the center
   meets or one next to it, and a regional run gets a plan view in meters;
7. a facet's temperature profile: the surface and depth fields in depth
   order, values bit for bit, steps a field was not written at marked;
8. comparisons: B - A equal to :func:`ptm.compare.compare` bit for bit,
   different meshes refused with its message, different time axes paired
   only by an explicit pair of steps;
9. exports: written by :mod:`ptm.export` into a folder outside the served
   folder, the provenance record returned equal to the file, every bad
   request refused with a reason, a movie refused loudly without
   imageio-ffmpeg and, with it, holding one frame per step;
10. ice: each product of the Ice stability page bit for bit what
    ``Run.stat`` reads at 1 Gyr, class counts and areas, and a legacy
    product, a product for another age, a stale file and a run without
    ice products each refused or reported absent with the reason.
11. completion: each run's completion record (complete, none, NOT
    complete, an interrupted write) is listed, a run whose marker records a
    failure is listed with that state, the record carries the state and the
    checks for older runs, no warning leaves the library, and the page
    states each in one place.

Run directly (no pytest needed)::

    python3 workbench/tests/test_workbench.py
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT / "workbench"))
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

import numpy as np                                              # noqa: E402

from ptm import runs                                            # noqa: E402
from ptm import compare as ptm_compare                          # noqa: E402
from ptm import readers as ptm_readers                          # noqa: E402
from ptm_workbench import actions, formats, maps                # noqa: E402
from ptm_workbench.library import Library, axis_label, field_notes, scrub_paths  # noqa: E402
from ptm_workbench.server import STATIC_DIR, TOKEN_HEADER, WorkbenchServer  # noqa: E402

RADIUS_M = 1.7374e6
START_ET = 1.0e9 + 0.123456
CADENCE_S = 3600.0


# --- writing run folders as the engine does ----------------------------------

def icosphere(radius, levels=1):
    """Icosahedron subdivided ``levels`` times, scaled to ``radius``."""
    phi = (1.0 + 5.0 ** 0.5) / 2.0
    verts = [np.array(v, dtype=float) for v in (
        (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0), (0, -1, phi), (0, 1, phi),
        (0, -1, -phi), (0, 1, -phi), (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1))]
    verts = [v / np.linalg.norm(v) for v in verts]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
             (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
             (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(levels):
        midpoint, new_faces = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in midpoint:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                midpoint[key] = len(verts) - 1
            return midpoint[key]

        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    return np.array(verts) * radius, np.array(faces, dtype=np.int32)


def regional_patch(radius, direction):
    """Facets of a level-3 icosphere within 15 degrees of ``direction``."""
    vertices, faces = icosphere(radius, levels=3)
    centers = vertices[faces].mean(axis=1)
    unit = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    keep = centers @ unit / np.linalg.norm(centers, axis=1) > np.cos(np.radians(15.0))
    faces = faces[keep]
    used = np.unique(faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(used.size)
    return vertices[used], remap[faces].astype(np.int32)


def write_ply(path, vertices, faces):
    """``mesh.ply`` as the engine writes it: 6 float64 per vertex, then per face a
    uchar 3, three int32 indices and float32 latitude and longitude [deg]."""
    centers = vertices[faces].mean(axis=1)
    radius = np.linalg.norm(centers, axis=1)
    lat = np.degrees(np.arcsin(centers[:, 2] / radius))
    lon = np.degrees(np.arctan2(centers[:, 1], centers[:, 0]))
    with open(path, "wb") as handle:
        handle.write(
            b"ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
            b"property double x\nproperty double y\nproperty double z\n"
            b"property double nx\nproperty double ny\nproperty double nz\n"
            b"element face %d\nproperty list uchar int vertex_indices\n"
            b"property float latitude\nproperty float longitude\nend_header\n"
            % (len(vertices), len(faces)))
        block = np.zeros((len(vertices), 6), dtype="<f8")
        block[:, :3] = vertices
        handle.write(block.tobytes())
        for i, (a, b, c) in enumerate(faces):
            handle.write(struct.pack("<B3iff", 3, a, b, c, lat[i], lon[i]))


def write_frame(path, values):
    """A frame file: uint32 count, then float32 values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype="<f4")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<I", values.size))
        handle.write(values.tobytes())


def write_times(path, ets):
    """``time_steps.txt`` as the engine writes it, UTC labels with milliseconds."""
    with open(path, "w") as handle:
        handle.write("# Time steps metadata\n# Column 1: Ephemeris time, seconds past J2000 (TDB)\n"
                     "# Column 2: UTC time\n")
        for et in ets:
            s = et - START_ET
            handle.write("%.6f\t2031-09-09T%02d:%02d:%06.3f\n"
                         % (et, int(s // 3600) % 24, int(s % 3600 // 60), s % 60 + 0.125))


def field_values(field, step, n_faces, salt=0.0):
    """Distinct float32 values per (field, step, facet), with a NaN and an inf."""
    rng = np.random.default_rng(zlib.crc32(f"{field}/{step}/{salt!r}".encode()))
    base = {"temperature": 250.0, "direct_solar": 600.0}.get(field, 10.0)
    values = (base + 100.0 * rng.standard_normal(n_faces)).astype(np.float32)
    if field == "temperature" and step == 1:
        values[3] = np.nan
        values[5] = np.inf
    return values


def make_run(root, vertices, faces, n_steps=5, fields=("temperature", "direct_solar"),
             first_et=START_ET, mesh=True, steps_of=None):
    """A run folder; ``steps_of`` maps a field to the steps it is written at."""
    root.mkdir(parents=True, exist_ok=True)
    if mesh:
        write_ply(root / "mesh.ply", vertices, faces)
    ets = first_et + CADENCE_S * np.arange(n_steps)
    write_times(root / "time_steps.txt", ets)
    (root / "metadata.txt").write_text(f"faces={len(faces)}\ntime_steps={n_steps}\n")
    for field in fields:
        for step in (steps_of or {}).get(field, range(n_steps)):
            write_frame(root / field / f"{field}_{step:06d}.bin",
                        field_values(field, step, len(faces), salt=first_et))
    return ets


def make_chunked(root, vertices, faces, chunk_steps=(3, 2)):
    """A chunked run as the chunked runner leaves it."""
    all_ets, et0 = [], START_ET
    for k, n in enumerate(chunk_steps):
        ets = make_run(root / f"chunk_{k:03d}", vertices, faces, n_steps=n,
                       fields=("temperature",), first_et=et0, mesh=(k == 0))
        all_ets.extend(ets)
        et0 = ets[-1] + CADENCE_S
    shutil.copyfile(root / "chunk_000" / "mesh.ply", root / "mesh.ply")
    write_times(root / "time_steps.txt", all_ets)


def make_library(tmp):
    """A root folder with runs, a refused folder, a plain folder and a group folder."""
    root = tmp / "library"
    globe = icosphere(RADIUS_M, levels=1)
    make_run(root / "global_run", *globe, steps_of={"direct_solar": [0, 2, 4]})
    for step in range(5):
        values = np.zeros(len(globe[1]), dtype=np.float32)
        values[0] = 7.0 if step == 4 else 0.0
        write_frame(root / "global_run" / "primary_reflected" / f"primary_reflected_{step:06d}.bin", values)
    make_chunked(root / "chunked_run", *globe)
    make_run(root / "group" / "regional_run", *regional_patch(RADIUS_M, (0.3, -0.2, -0.93)))
    broken = root / "broken_run"
    make_run(broken, *globe)
    (broken / "mesh.ply").write_bytes(b"ply\nformat ascii 1.0\nend_header\n")
    (root / "notes").mkdir()
    (root / "notes" / "readme.txt").write_text("not a run")
    return root


# --- talking to the server ---------------------------------------------------

class Client:
    """HTTP client for one server, adding the token unless told not to."""

    def __init__(self, server):
        self.server = server

    def get(self, path, token=True, headers=None, method="GET", body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=20)
        all_headers = {}
        if token:
            all_headers[TOKEN_HEADER] = self.server.token if token is True else token
        all_headers.update(headers or {})
        conn.request(method, path, body=body, headers=all_headers)
        response = conn.getresponse()
        body = response.read()
        conn.close()
        return response.status, dict(response.getheaders()), body

    def json(self, path):
        status, _, body = self.get(path)
        assert status == 200, f"{path}: HTTP {status} {body[:300]!r}"
        return json.loads(body)

    def post(self, path, obj, token=True, content_type="application/json"):
        data = json.dumps(obj).encode()
        status, headers, body = self.get(path, token=token, method="POST", body=data,
                                         headers={"Content-Type": content_type})
        return status, json.loads(body) if body else None


def start(root):
    """Server on a free port, serving in a daemon thread."""
    server = WorkbenchServer(Library(root), port=0)
    server.log_failures = False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def entry_ids(client):
    return {r["name"]: r for r in client.json("/api/runs")["runs"]}


def same_bits(a, b):
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


# --- tests: helpers ------------------------------------------------------------

def test_geometry_layout_and_local_frame(tmp):
    vertices, faces = icosphere(RADIUS_M, levels=1)
    body = formats.encode_geometry(vertices, faces)
    assert body[:8] == b"PTMWGEO1"
    assert struct.unpack_from("<III", body, 8) == (len(vertices), len(faces), 0)
    extent = struct.unpack_from("<3f", body, 20)
    assert len(body) == 32 + 12 * len(vertices) + 12 * len(faces)
    local = np.frombuffer(body, "<f4", 3 * len(vertices), 32).reshape(-1, 3)
    idx = np.frombuffer(body, "<u4", 3 * len(faces), 32 + 12 * len(vertices)).reshape(-1, 3)
    assert np.array_equal(idx, faces)
    # A global mesh keeps its axes and is only moved to its box center.
    center = 0.5 * (vertices.min(0) + vertices.max(0))
    assert np.array_equal(local, (vertices - center).astype(np.float32))
    assert np.allclose(extent, vertices.max(0) - vertices.min(0), rtol=1e-6)
    v2, f2, flags, ext2 = formats.decode_geometry(body)
    assert flags == 0 and np.array_equal(v2, local) and np.array_equal(f2, faces)

    # A regional patch is rotated so that its outward direction is +z, and
    # the rotation keeps every edge length.
    direction = np.array([0.3, -0.2, -0.93])
    pv, pf = regional_patch(RADIUS_M, direction)
    local, rotated = formats.local_frame(pv)
    assert rotated
    a, b, c = (local[pf[:, i]] for i in range(3))
    normals = np.cross(b - a, c - a)
    outward = normals.sum(axis=0) / np.linalg.norm(normals.sum(axis=0))
    assert outward[2] > 0.999, f"patch outward direction {outward} is not +z"
    for i, j in ((0, 1), (1, 2), (2, 0)):
        before = np.linalg.norm(pv[pf[:, i]] - pv[pf[:, j]], axis=1)
        after = np.linalg.norm(local[pf[:, i]] - local[pf[:, j]], axis=1)
        assert np.allclose(before, after, rtol=1e-9, atol=1e-6)
    lo, hi = local.min(0), local.max(0)
    assert np.allclose(0.5 * (lo + hi), 0.0, atol=1e-6)
    assert struct.unpack_from("<I", formats.encode_geometry(pv, pf), 16)[0] == formats.FLAG_ROTATED


def test_series_layout(tmp):
    steps = np.array([0, 2, 7])
    values = np.array([1.5, np.nan, -np.inf], dtype=np.float32)
    body = formats.encode_series(steps, values)
    assert struct.unpack_from("<I", body)[0] == 3 and len(body) == 4 + 8 * 3
    assert list(np.frombuffer(body, "<u4", 3, 4)) == [0, 2, 7]
    assert same_bits(np.frombuffer(body, "<f4", 3, 16), values)
    s, v = formats.decode_series(body)
    assert list(s) == [0, 2, 7] and same_bits(v, values)


def test_scrub_paths_and_labels(tmp):
    root = Path("/data/some/root")
    text = ("/data/some/root/run_a/mesh.ply is bad; /data/some/root is not a run; "
            "see /elsewhere/private/thing.txt, units W/m^2 and 1/2")
    out = scrub_paths(text, root)
    assert "/data" not in out and "/elsewhere" not in out, out
    assert "run_a/mesh.ply is bad" in out and ". is not a run" in out and "thing.txt" in out, out
    assert "W/m^2" in out and "1/2" in out, out

    spec = runs.FieldSpec("temperature", "Temperature", "K", (0,), 1)
    assert axis_label(spec) == "Temperature (K)"
    spec = runs.FieldSpec("direct_solar", "Direct Solar", "W/m^2", (0,), 1, flux="incident")
    assert axis_label(spec) == "Direct Solar, incident (W m⁻²)"
    spec = runs.FieldSpec("albedo_x", "albedo_x", None, (0,), 1)
    assert axis_label(spec) == "albedo_x (units unknown)"
    spec = runs.FieldSpec("ratio", "Ratio", "", (0,), 1)
    assert axis_label(spec) == "Ratio"
    spec = runs.FieldSpec("illumination", "Total Illumination", "W/m^2", (0,), 1, flux="incident")
    assert axis_label(spec) == ("Illumination (direct solar + primary reflected), incident "
                                "(W m\u207b\u00b2)"), axis_label(spec)
    for name in ("temperature", "illumination", "primary_reflected", "primary_ir",
                 "indirect_solar", "indirect_ir"):
        assert field_notes(name), f"no note for {name}"
    assert "primary body" in field_notes("primary_ir") and "50 K" in field_notes("temperature")
    # Older engines filled frames outside (0, 10000) K, 0 K included, and wrote 200 K
    # for a failed CPU column; their statistics took what the solve left
    note = field_notes("temperature")
    assert "at or below 0 K, or at or above 10000 K" in note, note
    assert "200 K at every step for a failed CPU column" in note, note
    assert ("0 K where a GPU batch failed or a streamed step was missing, 50 K where a "
            "CPU facet failed or an in-memory step was missing, 200 K for a failed CPU "
            "column, and a NaN or infinite mean") in note, note
    assert "built from the main branch since the completion record was added" in note, note


def test_vendored_files_match_vendor_record(tmp):
    record = (STATIC_DIR / "third_party" / "VENDOR.md").read_text()
    rows = [line.split("|") for line in record.splitlines() if line.startswith("| ") and "sha256" not in line]
    checked = 0
    for row in rows:
        name, digest = row[1].strip(), row[-2].strip()
        if not name or set(name) == {"-"}:
            continue
        actual = hashlib.sha256((STATIC_DIR / "third_party" / name).read_bytes()).hexdigest()
        assert actual == digest, f"{name}: sha256 {actual}, VENDOR.md records {digest}"
        checked += 1
    assert checked == 4, f"expected 4 vendored files in VENDOR.md, checked {checked}"
    assert "REVISION = '188'" in (STATIC_DIR / "third_party" / "three.core.js").read_text()


# --- tests: over HTTP ------------------------------------------------------------

def test_step_without_frame_is_a_quiet_note(tmp):
    """A step with no stored frame: no colors, one steady note under the colorbar, no overlay."""
    viewer = (STATIC_DIR / "js" / "viewer.js").read_text()
    # The branch of the frame pump for a step the field has no frame at.
    branch = re.search(r"if \(this\.writtenSteps && !this\.writtenSteps\.has\(step\)\) \{(.*?)\} else \{",
                       viewer, re.S)
    assert branch, "frame pump branch for a step without a frame not found"
    body = branch.group(1)
    assert "setNoData(true)" in body, "a step without a frame must be drawn without colors, not interpolated"
    assert "this._frameNote(true)" in body
    assert re.search(r"this\._message\(null\)", body) and not re.search(r"this\._message\((?!null)", body), \
        "a step without a frame must not put a message over the view"
    # The note's text depends on the field only, so it does not change from step to step.
    note = re.search(r"\n  _frameNote\(noFrame\) \{(.*?)\n  \}", viewer, re.S)
    assert note and "this.step" not in note.group(1) and "visibility" in note.group(1), "note must be steady"
    # Fields with every frame stored hide it.
    assert "!this.writtenSteps" in note.group(1)
    page = (STATIC_DIR / "index.html").read_text()
    assert re.search(r'<canvas id="colorbar"[^>]*></canvas>\s*<p id="frame-note" class="muted small[^"]*" hidden>',
                     page), "the note sits under the colorbar"
    # Nothing in the page's own scripts logs to the console or opens a dialog.
    for path in sorted((STATIC_DIR / "js").glob("*.js")):
        text = path.read_text()
        assert not re.search(r"\bconsole\.(log|warn|error|info)\(|\balert\(|\bconfirm\(", text), path.name


def test_record_frames_summary(tmp):
    """Incomplete runs are summarized in short lines, a stride stated only when exact."""
    globe = icosphere(RADIUS_M, levels=1)
    root = tmp / "library"
    n = 501
    fields = ("temperature", "direct_solar", "illumination")
    # The polar case: every 4th step from step 1, none of the last three steps.
    make_run(root / "stride", *globe, n_steps=n, fields=fields,
             steps_of={"direct_solar": range(1, 498, 4), "illumination": [3, 5, 7]})
    # Irregular gaps: one step off the stride of 4 is no stride at all.
    make_run(root / "irregular", *globe, n_steps=n, fields=fields,
             steps_of={"direct_solar": [0, 4, 8, 13, 16], "illumination": [10, 11, 12]})
    # Declared by the engine, no frame written: grouped in one line.
    make_run(root / "none", *globe, n_steps=n, fields=("temperature",))
    with open(root / "none" / "metadata.txt", "a") as handle:
        handle.write("components=temperature,indirect_ir,primary_ir,illumination\n")
    make_run(root / "complete", *globe, n_steps=4, fields=fields)
    server = start(root)
    try:
        client = Client(server)
        ids = {name: r["id"] for name, r in entry_ids(client).items()}

        rec = client.json(f"/api/run/{ids['stride']}/record")
        summary = rec["frames_summary"]
        assert summary["incomplete"] and not rec["frames_complete"]
        # Complete fields first, then one line per field with some frames.
        assert summary["lines"][0] == "temperature: all 501 steps", summary["lines"]
        assert sorted(summary["lines"][1:]) == [
            "direct_solar: 125 of 501 steps (every 4th step, steps 1 to 497)",
            "illumination: 3 of 501 steps (every 2nd step, steps 3 to 7)"], summary["lines"]
        by_field = {m["field"]: m["ranges"] for m in summary["missing"]}
        assert by_field["direct_solar"].startswith("0, 2-4, 6-8") and by_field["direct_solar"].endswith("494-496, 498-500")
        assert by_field["illumination"] == "0-2, 4, 6, 8-500"
        assert max(len(line) for line in summary["lines"]) < 80, "a summary line is as long as the list"

        summary = client.json(f"/api/run/{ids['irregular']}/record")["frames_summary"]
        assert sorted(summary["lines"][1:]) == [
            "direct_solar: 5 of 501 steps, gaps listed",
            "illumination: 3 of 501 steps (steps 10 to 12 only)"], summary["lines"]
        assert not any("every" in line for line in summary["lines"]), summary["lines"]
        assert {m["field"] for m in summary["missing"]} == {"direct_solar", "illumination"}

        summary = client.json(f"/api/run/{ids['none']}/record")["frames_summary"]
        assert summary["incomplete"]
        assert summary["lines"] == [
            "temperature: all 501 steps",
            "Not stored (0 of 501 steps): illumination, indirect_ir, primary_ir"], summary["lines"]
        assert summary["missing"] == [], "fields with no frame need no list of missing steps"

        rec = client.json(f"/api/run/{ids['complete']}/record")
        assert rec["frames_complete"] and rec["frames_summary"] == {"incomplete": False, "lines": [], "missing": []}

        # The page shows the lines, the missing steps behind a toggle a keyboard reaches.
        status, _, script = client.get("/static/js/viewer.js", token=False)
        assert b"frames_summary" in script and b"show missing steps" in script
        # The note under the colorbar at a step without a frame points here, the one place
        # that lists the missing frames.
        assert b"see the run record" in script
        assert b"createElement('details')" in script and b"createElement('summary')" in script
        status, _, page = client.get("/", token=False)
        assert b'<div id="run-record"' in page
    finally:
        server.shutdown()
        server.server_close()


def test_written_pattern_claims_stride_only_when_exact(tmp):
    """The stride rule on its own: exact arithmetic sequences only, three steps or more."""
    from ptm_workbench.library import _written_pattern, frames_summary
    assert _written_pattern([5]) == "step 5 only"
    assert _written_pattern([2, 9]) == "steps 2 and 9 only"
    assert _written_pattern([0, 1, 2, 3]) == "steps 0 to 3 only"
    assert _written_pattern([0, 3, 6, 9]) == "every 3rd step, steps 0 to 9"
    assert _written_pattern(list(range(0, 300, 11))) == "every 11th step, steps 0 to 297"
    assert _written_pattern(list(range(0, 300, 21))) == "every 21st step, steps 0 to 294"
    assert _written_pattern([0, 3, 6, 10]) == "gaps listed"
    assert _written_pattern([0, 2, 4, 6, 8, 9]) == "gaps listed"
    # The record's count and the steps on disk disagree: no pattern is claimed.
    frames = [{"field": "a", "found": 3, "expected": 10, "missing": "1-2, 4-5, 7-9"}]
    assert frames_summary(frames, {"a": [0, 3]})["lines"] == ["a: 3 of 10 steps, gaps listed"]


def test_start_does_no_name_lookup(tmp):
    # http.server looks up the host name of 127.0.0.1 when it binds, which took 35 s on a
    # Mac the first time in a process. The workbench binds without it.
    calls = []
    real = socket.getfqdn
    socket.getfqdn = lambda *a, **k: calls.append(a) or real(*a, **k)
    try:
        started = time.monotonic()
        server = WorkbenchServer(Library(make_library(tmp)), port=0)
        elapsed = time.monotonic() - started
        server.server_close()
    finally:
        socket.getfqdn = real
    assert calls == [], f"the server looked up a host name: {calls}"
    assert server.server_name == "127.0.0.1" and elapsed < 5.0, (server.server_name, elapsed)


def test_access_checks(tmp):
    server = start(make_library(tmp))
    client = Client(server)
    try:
        status, _, body = client.get("/api/runs", token=False)
        assert status == 401 and b"X-PTM-Token" in body, (status, body)
        status, _, _ = client.get("/api/runs", token="wrong")
        assert status == 401
        status, headers, _ = client.get("/api/runs")
        assert status == 200
        assert "default-src 'self'" in headers["Content-Security-Policy"]
        assert headers["Cache-Control"] == "no-store"

        for path, token in (("/api/runs", True), ("/", False)):
            status, _, _ = client.get(path, token=token, headers={"Host": "evil.example"})
            assert status == 403, f"foreign Host on {path}: {status}"
            status, _, _ = client.get(path, token=token, headers={"Origin": "http://evil.example"})
            assert status == 403, f"foreign Origin on {path}: {status}"
            status, _, _ = client.get(path, token=token, headers={"Origin": "null"})
            assert status == 403, f"null Origin on {path}: {status}"
        status, _, _ = client.get("/api/runs", headers={"Origin": f"http://127.0.0.1:{server.port}"})
        assert status == 200
        status, _, _ = client.get("/api/runs", headers={"Host": f"localhost:{server.port}"})
        assert status == 200

        for method in ("POST", "PUT", "DELETE"):
            status, headers, _ = client.get("/api/runs", method=method)
            assert status == 405, f"{method}: {status}"
            assert headers.get("Connection") == "close", f"{method}: body left unread on a kept connection"
        status, _, body = client.get("/api/runs", method="HEAD")
        assert status == 200 and body == b""

        status, headers, body = client.get("/", token=False)
        assert status == 200 and b"PTM3D workbench" in body
        assert headers["Content-Type"].startswith("text/html")
        status, _, body = client.get("/static/js/main.js", token=False)
        assert status == 200 and b"takeTokenFromUrl" in body
        for path in ("/static/../server.py", "/static/%2e%2e/server.py", "/server.py",
                     "/static/third_party/../../library.py"):
            status, _, _ = client.get(path, token=False)
            assert status == 404, f"{path}: {status}"
        assert server.server_address[0] == "127.0.0.1"
    finally:
        server.shutdown()
        server.server_close()


def test_library_listing_and_no_paths(tmp):
    root = make_library(tmp)
    server = start(root)
    client = Client(server)
    try:
        status, _, raw = client.get("/api/runs")
        data = json.loads(raw)
        by_name = {r["name"]: r for r in data["runs"]}
        assert set(by_name) == {"global_run", "chunked_run", os.path.join("group", "regional_run"),
                                "broken_run", "notes"}, sorted(by_name)
        assert data["counts"] == {"run": 3, "refused": 1, "not_a_run": 1}, data["counts"]
        assert by_name["broken_run"]["status"] == "refused"
        assert "not a binary little-endian PLY" in by_name["broken_run"]["reason"]
        assert by_name["notes"]["status"] == "not_a_run"
        assert "no time_steps.txt" in by_name["notes"]["reason"]

        run = by_name["global_run"]
        assert run["faces"] == 80 and run["steps"] == 5 and run["layout"] == "single"
        fields = {f["name"]: f for f in run["fields"]}
        assert fields["temperature"]["complete"] and fields["temperature"]["steps"] is None
        assert fields["temperature"]["axis_label"] == "Temperature (K)"
        assert fields["temperature"]["units_display"] == "K"
        assert fields["direct_solar"]["units_display"] == "W m\u207b\u00b2"
        assert "50 K" in fields["temperature"]["note"]
        assert "Older engines wrote 50 K" in fields["temperature"]["note"]
        assert fields["direct_solar"]["written"] == 3 and fields["direct_solar"]["steps"] == [0, 2, 4]
        assert fields["direct_solar"]["flux"] == "incident"
        chunked = by_name["chunked_run"]
        assert chunked["layout"] == "chunked" and chunked["segments"] == 2 and chunked["steps"] == 5

        detail = client.json(f"/api/run/{run['id']}")
        opened = runs.open(root / "global_run")
        assert detail["utc"] == list(opened.times().utc)
        assert detail["utc"][1].endswith(".125")
        assert detail["elapsed_hours"] == [float(h) for h in opened.times().elapsed_hours]

        # No response, including errors, carries an absolute path of the machine.
        texts = [raw]
        for path in (f"/api/run/{run['id']}", f"/api/run/{by_name['broken_run']['id']}",
                     f"/api/run/{run['id']}/frame/direct_solar/1",
                     f"/api/run/{run['id']}/frame/nofield/0",
                     f"/api/run/{by_name['broken_run']['id']}/geometry"):
            texts.append(client.get(path)[2])
        for text in texts:
            for secret in (str(tmp), os.path.realpath(str(tmp)), str(Path.home())):
                assert secret.encode() not in text, f"{secret} in {text[:400]!r}"
    finally:
        server.shutdown()
        server.server_close()


def test_completion_record_is_listed_and_stated_once(tmp):
    import warnings
    from ptm.completion import CompletionWarning
    root = tmp / "library"
    globe = icosphere(RADIUS_M, levels=1)
    n = len(globe[1])
    for name in ("done", "failed", "old", "filled", "writing"):
        make_run(root / name, *globe, fields=("direct_solar",))
        for step in range(5):
            values = (150.0 + np.arange(n) + step).astype(np.float32)
            if name == "filled":
                values[:] = 50.0
            write_frame(root / name / "temperature" / f"temperature_{step:06d}.bin", values)
    marker = "status=complete\nexit_code={}\nengine=abc1234\n"
    (root / "done" / "run_complete.txt").write_text(marker.format(0))
    (root / "failed" / "run_complete.txt").write_text(marker.format(1))
    (root / "writing" / "temperature" / "temperature_000005.bin.partial").write_bytes(b"x")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        library = Library(root)
        listed = {e.name: library.summary(e) for e in library.entries()}
        records = {name: library.record(listed[name]["id"]) for name in listed}
        for name in listed:          # a frame read after the record warns nothing either
            library.run(listed[name]["id"]).frame("temperature", 0)
    leaked = [str(w.message) for w in caught if issubclass(w.category, CompletionWarning)]
    assert leaked == [], leaked

    assert {k: v["status"] for k, v in listed.items()} == dict.fromkeys(listed, "run")
    labels = {k: v["completion"]["label"] for k, v in listed.items()}
    assert labels == {"done": "complete", "failed": "NOT complete", "old": "no record",
                      "filled": "no record", "writing": "interrupted write"}, labels
    assert listed["done"]["completion"]["complete"] is True
    assert not any(listed[k]["completion"]["complete"] for k in listed if k != "done")
    assert "exit_code=1" in listed["failed"]["completion"]["text"]
    assert listed["old"]["completion"]["text"] == (
        "no completion record (the run predates it or did not finish)")

    assert records["done"]["completion"]["state"] == "complete"
    assert records["done"]["legacy"]["ran"] is False
    assert records["old"]["legacy"]["ran"] and records["old"]["legacy"]["findings"] == 0
    assert "(0 K, 50 K, 200 K, a uniform field)" in records["old"]["legacy"]["text"]
    filled = records["filled"]["legacy"]
    assert filled["findings"] >= 2 and "exactly 50 K" in filled["text"], filled
    assert "heuristics" in filled["text"]
    assert records["failed"]["completion"]["state"] == "not complete"
    assert any(line.strip().startswith("completion: NOT complete")
               for line in records["failed"]["lines"]), records["failed"]["lines"]
    assert "frames_complete" in records["done"] and "complete" not in records["done"]
    for rec in records.values():
        assert str(tmp) not in json.dumps(rec) and os.path.realpath(str(tmp)) not in json.dumps(rec)

    # The page states the completion and the checks in one place: the run record line
    viewer = (STATIC_DIR / "js" / "viewer.js").read_text()
    others = "".join((STATIC_DIR / "js" / f).read_text() for f in os.listdir(STATIC_DIR / "js")
                     if f.endswith(".js") and f != "viewer.js")
    assert viewer.count("rec.completion.text") == 1 and viewer.count("rec.legacy.text") == 1
    start_at = viewer.index("async _loadRecord()")
    body = viewer[start_at:viewer.index("\n  }\n", start_at)]
    assert "rec.completion.text" in body and "rec.legacy.text" in body
    # No other page reads the record's checks (the Ice tab's legacy flux product is another thing)
    assert not re.search(r"\.legacy\b", others) and "completion.text" in others   # only the table's tooltip
    assert others.count("completion.text") == 1
    # The record's frames key is frames_complete; no page reads a record's old key
    for name in os.listdir(STATIC_DIR / "js"):
        text = (STATIC_DIR / "js" / name).read_text()
        assert not re.search(r"\b(rec|ra|rb|record)\.complete\b", text), name


def test_binary_endpoints_are_exact(tmp):
    root = make_library(tmp)
    server = start(root)
    client = Client(server)
    try:
        ids = entry_ids(client)
        for name in ("global_run", "chunked_run", os.path.join("group", "regional_run")):
            run_id = ids[name]["id"]
            run = runs.open(root / name)

            status, _, body = client.get(f"/api/run/{run_id}/geometry")
            assert status == 200
            vertices, faces, flags, _ = formats.decode_geometry(body)
            geometry = run.geometry()
            assert np.array_equal(faces, geometry.faces)
            local, rotated = formats.local_frame(geometry.vertices)
            assert np.array_equal(vertices, local.astype(np.float32))
            assert flags == (1 if rotated else 0)
            assert rotated == (name.endswith("regional_run")), name

            for step in range(run.n_steps):
                status, headers, body = client.get(f"/api/run/{run_id}/frame/temperature/{step}")
                assert status == 200 and headers["X-PTM-Dtype"] == "f32"
                assert int(headers["X-PTM-Faces"]) == run.n_faces
                path = run._frame_file("temperature", step)
                assert body == path.read_bytes()[4:], f"{name} step {step}: body differs from the file"
                assert same_bits(np.frombuffer(body, "<f4"), run.frame("temperature", step))

                status, _, padded = client.get(f"/api/run/{run_id}/frame/temperature/{step}?pad=64")
                n_pad = formats.padded_length(run.n_faces, 64)
                assert len(padded) == 4 * n_pad and padded[:len(body)] == body
                assert padded[len(body):] == bytes(4 * (n_pad - run.n_faces))

            status, headers, body = client.get(f"/api/run/{run_id}/frame/temperature/1?dtype=u16")
            assert status == 200 and headers["X-PTM-Dtype"] == "u16"
            expected = run.frame("temperature", 1, dtype="u16")
            assert np.array_equal(np.frombuffer(body, "<u2"), expected.codes)
            assert float(headers["X-PTM-Offset"]) == expected.offset
            assert float(headers["X-PTM-Scale"]) == expected.scale

            for face in (0, 3, run.n_faces - 1):
                status, _, body = client.get(f"/api/run/{run_id}/series/temperature/{face}")
                steps, values = formats.decode_series(body)
                assert list(steps) == list(range(run.n_steps))
                assert same_bits(values, run.series("temperature", face))

            limits = client.json(f"/api/run/{run_id}/range/temperature")
            sample = np.concatenate([np.asarray(run.frame("temperature", s), np.float64)
                                     for s in range(run.n_steps)])
            lo, hi = np.percentile(sample[np.isfinite(sample)], [1.0, 99.0])
            assert limits["lo"] == float(lo) and limits["hi"] == float(hi), limits
            assert "1st to 99th percentile" in limits["method"]

        # Mostly zero: the percentiles are equal, so the limits are the minimum and maximum.
        limits = client.json(f"/api/run/{ids['global_run']['id']}/range/primary_reflected")
        assert limits["lo"] == 0.0 and limits["hi"] == 7.0, limits
        assert limits["method"].startswith("minimum to maximum"), limits

        # The NaN and inf written at step 1 pass through unchanged.
        values = np.frombuffer(client.get(f"/api/run/{ids['global_run']['id']}/frame/temperature/1")[2], "<f4")
        assert np.isnan(values[3]) and values[5] == np.inf

        # A field written at some steps: its series has those steps, other steps are 404.
        run_id = ids["global_run"]["id"]
        run = runs.open(root / "global_run")
        steps, values = formats.decode_series(client.get(f"/api/run/{run_id}/series/direct_solar/7")[2])
        assert list(steps) == [0, 2, 4]
        assert same_bits(values, run.series("direct_solar", 7, steps=[0, 2, 4]))
        status, _, body = client.get(f"/api/run/{run_id}/frame/direct_solar/1")
        assert status == 404 and b"no frame at step 1" in body, body

        for path, code in ((f"/api/run/{run_id}/frame/temperature/99", 404),
                           (f"/api/run/{run_id}/frame/nofield/0", 404),
                           (f"/api/run/{run_id}/frame/temperature/0?dtype=f64", 400),
                           (f"/api/run/{run_id}/frame/temperature/0?pad=0", 400),
                           (f"/api/run/{run_id}/frame/temperature/0?pad=x", 400),
                           (f"/api/run/{run_id}/series/temperature/80", 404),
                           ("/api/run/0123456789ab", 404),
                           (f"/api/run/{ids['broken_run']['id']}/geometry", 409),
                           ("/api/nothing", 404)):
            status, headers, body = client.get(path)
            assert status == code, f"{path}: {status} {body!r}"
            assert headers["Content-Type"] == "application/json" and json.loads(body)["error"]
    finally:
        server.shutdown()
        server.server_close()


def test_root_that_is_a_run(tmp):
    root = tmp / "single"
    make_run(root, *icosphere(RADIUS_M))
    server = start(root)
    try:
        data = Client(server).json("/api/runs")
        assert [r["name"] for r in data["runs"]] == ["."] and data["runs"][0]["status"] == "run"
    finally:
        server.shutdown()
        server.server_close()


def test_closed_connection_prints_no_traceback(tmp):
    server = start(make_library(tmp))
    captured = io.StringIO()
    try:
        with contextlib.redirect_stderr(captured):
            # A client that sends part of a request line and resets the connection.
            sock = socket.create_connection(("127.0.0.1", server.port))
            sock.sendall(b"GET /api/ru")
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            sock.close()
            time.sleep(0.5)
            status, _, _ = Client(server).get("/api/runs")
        assert status == 200, status
        assert "Traceback" not in captured.getvalue(), captured.getvalue()
    finally:
        server.shutdown()
        server.server_close()


def test_refused_root_still_lists_runs_below(tmp):
    root = tmp / "campaign"
    make_run(root / "run_a", *icosphere(RADIUS_M))
    (root / "metadata.txt").write_text("faces=80\n")
    server = start(root)
    try:
        runs_listed = {r["name"]: r["status"] for r in Client(server).json("/api/runs")["runs"]}
        assert runs_listed == {".": "refused", "run_a": "run"}, runs_listed
    finally:
        server.shutdown()
        server.server_close()


def rotation_to_z(direction):
    """Rotation matrix taking ``direction`` onto +z."""
    u = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    axis = np.cross(u, [0.0, 0.0, 1.0])
    s, c = np.linalg.norm(axis), u[2]
    k = axis / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def ray_facets(vertices, faces, directions):
    """Facet met by a ray from the origin along each direction (Moller-Trumbore)."""
    p = vertices[faces]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    h = np.cross(directions[:, None, :], e2[None])
    det = np.einsum("pfk,fk->pf", h, e1)
    s = -p[:, 0]
    u = np.einsum("fk,pfk->pf", s, h) / det
    q = np.cross(s, e1)
    w = np.einsum("pk,fk->pf", directions, q) / det
    t = np.einsum("fk,fk->f", e2, q)[None] / det
    hit = (u >= -1e-12) & (w >= -1e-12) & (u + w <= 1 + 1e-12) & (t > 0)
    assert hit.any(axis=1).all()
    return np.argmax(hit, axis=1)


def test_lonlat_map_covers_sphere_once(tmp):
    vertices, faces = icosphere(RADIUS_M, levels=3)
    rng = np.random.default_rng(7)
    n = 3000
    lon = rng.uniform(-180.0, 180.0, n)
    lat = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    # Points on the frame edges and at the poles, where the special cases are.
    lon[:6] = [-180.0, 179.999, -179.999, 0.0, 90.0, -90.0]
    lat[:6] = [10.0, -20.0, 30.0, 89.999, -89.999, 89.9]
    points = np.column_stack([lon, lat])
    directions = np.column_stack([np.cos(np.radians(lat)) * np.cos(np.radians(lon)),
                                  np.cos(np.radians(lat)) * np.sin(np.radians(lon)),
                                  np.sin(np.radians(lat))])
    # As built (vertices on the polar axis), turned so a pole is inside a facet, and
    # turned so a vertex is at the pole and a facet edge lies along the date line.
    cases = {"axis vertices": np.eye(3),
             "tilted": rotation_to_z([0.3, 0.1, 1.0]),
             "vertex at pole": rotation_to_z(vertices[0]),
             "vertex at pole, float32": rotation_to_z(vertices[0])}
    seen = {}
    for name, rotation in cases.items():
        v = vertices @ rotation.T
        if "float32" in name:
            # A mesh built in float32 puts its pole vertex about 6e-8 R off the axis.
            v = (v / RADIUS_M).astype(np.float32).astype(np.float64) * RADIUS_M
            v[np.argmax(v[:, 2])] += [RADIUS_M * 4e-8, -RADIUS_M * 3e-8, 0.0]
        mesh = maps.lonlat_mesh(v, faces)
        c = mesh.counts
        assert c["plain"] + c["seam"] + c["pole_vertex"] + c["pole_enclosing"] + c["not_drawn"] == len(faces), c
        assert c["not_drawn"] == 0 and c["seam"] > 0, (name, c)
        seen[name] = c
        # Every facet is drawn, and each copy is inside the frame once clipped.
        assert set(np.unique(mesh.face_of)) == set(range(len(faces))), name
        tri = mesh.corners[:, :, :2]
        a, b, cc = tri[:, 0], tri[:, 1], tri[:, 2]

        def cross(o, s, q):
            return ((s[None, :, 0] - o[None, :, 0]) * (q[:, None, 1] - o[None, :, 1])
                    - (s[None, :, 1] - o[None, :, 1]) * (q[:, None, 0] - o[None, :, 0]))

        d1, d2, d3 = cross(a, b, points), cross(b, cc, points), cross(cc, a, points)
        inside = ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))
        owners = [np.unique(mesh.face_of[row]) for row in inside]
        # Points exactly on a shared edge belong to both facets; elsewhere one facet owns a point.
        interior = np.array([o.size for o in owners])
        assert (interior >= 1).all(), f"{name}: {np.count_nonzero(interior == 0)} points on no facet"
        assert np.count_nonzero(interior > 1) <= 6, f"{name}: {np.count_nonzero(interior > 1)} points on two facets"
        expected = ray_facets(v, faces, directions)
        exact = np.array([expected[i] in owners[i] for i in range(n)])
        near = np.array([exact[i] or any(set(faces[o]) & set(faces[expected[i]]) for o in owners[i])
                         for i in range(n)])
        assert near.all(), f"{name}: {np.count_nonzero(~near)} points on a facet not next to the ray's"
        assert exact.mean() > 0.93, f"{name}: map facet equals the ray's facet at only {exact.mean():.3f}"
        # The center of each facet is that of ptm.runs.Geometry.
        centers = v[faces].mean(axis=1)
        r = np.linalg.norm(centers, axis=1)
        assert np.allclose(mesh.centers[:, 1], np.degrees(np.arcsin(centers[:, 2] / r)))
        assert np.allclose(mesh.centers[:, 0], np.degrees(np.arctan2(centers[:, 1], centers[:, 0])))
    assert seen["axis vertices"]["pole_vertex"] > 0 and seen["axis vertices"]["pole_enclosing"] == 0
    assert seen["tilted"]["pole_enclosing"] == 2 and seen["tilted"]["pole_vertex"] == 0
    assert seen["vertex at pole"]["pole_vertex"] == 10
    assert seen["vertex at pole, float32"]["pole_vertex"] == 10, seen["vertex at pole, float32"]


def test_map_endpoints(tmp):
    root = make_library(tmp)
    server = start(root)
    try:
        client = Client(server)
        ids = {name: r["id"] for name, r in entry_ids(client).items()}
        info = client.json(f"/api/run/{ids['global_run']}/map")
        assert info["kind"] == "lonlat" and info["frame"].startswith("Moon"), info
        assert info["x_label"] == "East longitude (deg)" and info["y_label"] == "Latitude (deg)"
        assert "counts" not in info   # the info is cheap: the mesh is built only when asked for
        status, headers, body = client.get(f"/api/run/{ids['global_run']}/mapmesh")
        assert status == 200 and headers["Content-Type"] == "application/octet-stream"
        counts = json.loads(headers["X-PTM-Map-Counts"])
        assert sum(counts[k] for k in ("plain", "seam", "pole_vertex", "pole_enclosing",
                                       "not_drawn")) == counts["faces"] == 80
        magic, n_tri, n_faces = struct.unpack_from("<8sII", body)
        assert magic == b"PTMWMAP1" and n_faces == 80 and len(body) == 16 + 40 * n_tri + 8 * n_faces
        corners, face_of, centers = maps.decode_map_mesh(body)
        assert np.array_equal(face_of, np.frombuffer(body, "<u4", n_tri, 16 + 36 * n_tri))
        geometry = runs.open(root / "global_run").geometry()
        assert np.allclose(centers[:, 0], geometry.lon, atol=1e-4)
        assert np.allclose(centers[:, 1], geometry.lat, atol=1e-4)
        expected = maps.lonlat_mesh(geometry.vertices, geometry.faces)
        assert same_bits(corners, expected.corners.astype(np.float32))
        assert np.array_equal(face_of, expected.face_of)

        plan = client.json(f"/api/run/{ids['group/regional_run']}/map")
        assert plan["kind"] == "plan" and plan["meters_per_unit"] == 1.0, plan
        assert plan["x_label"] == "x (m)" and "not north" in " ".join(plan["notes"])
        assert "lat" not in json.dumps(plan).lower().replace("translat", ""), plan
        status, _, body = client.get(f"/api/run/{ids['group/regional_run']}/mapmesh")
        assert status == 409 and b"no longitude-latitude map" in body, (status, body)

        # The cached view is dropped on a rescan, and no response names the root.
        client.json("/api/runs?rescan=1")
        for name in ("global_run", "group/regional_run"):
            _, _, body = client.get(f"/api/run/{ids[name]}/map")
            assert str(root).encode() not in body and str(Path.home()).encode() not in body
    finally:
        server.shutdown()
        server.server_close()


def test_local_origin_patch_gets_no_2d_view(tmp):
    # A 400 km DEM in its own frame, its near corner 17 km from the origin (within 5 % of its
    # extent), elevations near 900 m. Every facet center is beyond 10 km, so its unit is
    # meters by the engine's rule, and its box center lies outside its half diagonal, so
    # without the guard it would get a plan view whose "radial" is 45 deg from vertical. No
    # 2-D view is offered, and the page is told why.
    n = 12
    x, y = np.meshgrid(np.linspace(12000, 412000, n), np.linspace(12000, 412000, n))
    z = 900.0 + 20.0 * np.sin(x / 45000.0)
    vertices = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            faces += [(a, b, d), (a, d, c)]
    make_run(tmp / "dem", vertices, np.array(faces, dtype=np.int32), n_steps=2)
    info = maps.describe_map(runs.open(tmp / "dem"))
    assert info["kind"] == "none" and "inside the terrain" in info["reason"], info


def test_profile_endpoint(tmp):
    root = tmp / "library"
    vertices, faces = icosphere(RADIUS_M, levels=1)
    # Depth order (0.01, 2, 10 m) differs from name order (z0p010m, z10p000m, z2p000m).
    depth_fields = ("temperature_z10p000m", "temperature_z0p010m", "temperature_z2p000m")
    make_run(root / "deep", vertices, faces, n_steps=4, fields=("temperature",) + depth_fields,
             steps_of={"temperature_z2p000m": [0, 2]})
    (root / "deep" / "statistics").mkdir()
    (root / "deep" / "statistics" / "depth_map_z.json").write_text(json.dumps({"depths": [
        {"field": "temperature_z0p010m", "requested_m": 0.012, "resolved_m": 0.01,
         "residual_m": -0.002, "on_node": True},
        {"field": "temperature_z10p000m", "requested_m": 10.0, "resolved_m": 10.0,
         "residual_m": 0.0, "on_node": True}]}))
    make_run(root / "shallow", vertices, faces, n_steps=2)
    server = start(root)
    try:
        client = Client(server)
        ids = {name: r["id"] for name, r in entry_ids(client).items()}
        depth = client.json(f"/api/run/{ids['deep']}")["depth"]
        assert depth["fields"] == ["temperature_z0p010m", "temperature_z2p000m", "temperature_z10p000m"]
        assert depth["depth_m"] == [0.01, 2.0, 10.0] and depth["surface"] == "temperature"
        assert depth["manifest"]["temperature_z0p010m"]["requested_m"] == 0.012
        assert "temperature_z2p000m" in depth["manifest_note"], depth["manifest_note"]
        run = runs.open(root / "deep")
        names = ["temperature"] + depth["fields"]
        for face, step in ((0, 0), (17, 1), (79, 3)):
            status, headers, body = client.get(f"/api/run/{ids['deep']}/profile/{face}/{step}")
            assert status == 200 and headers["X-PTM-Fields"] == ",".join(names), headers
            (n,) = struct.unpack_from("<I", body)
            assert n == 4 and len(body) == 4 + 8 * n
            written = np.frombuffer(body, "<u4", n, 4)
            values = np.frombuffer(body, "<f4", n, 4 + 4 * n)
            for i, name in enumerate(names):
                if step in run.field(name).steps:
                    assert written[i] == 1 and same_bits(values[i:i + 1], run.frame(name, step)[face:face + 1]), (name, step)
                else:
                    assert written[i] == 0 and np.isnan(values[i]), (name, step)
            assert formats.decode_profile(body)[0].tolist() == written.astype(bool).tolist()
        # The NaN and +inf of the surface field at step 1 come through as written.
        _, _, body = client.get(f"/api/run/{ids['deep']}/profile/3/1")
        assert np.isnan(np.frombuffer(body, "<f4", 4, 20)[0])
        _, _, body = client.get(f"/api/run/{ids['deep']}/profile/5/1")
        assert np.frombuffer(body, "<f4", 4, 20)[0] == np.inf
        # The fixed axis of a facet: every written step here (fewer than 48), all four fields.
        for face in (0, 5):
            got = client.json(f"/api/run/{ids['deep']}/profilerange/{face}")
            values = np.concatenate([run.series(n, face, steps=run.field(n).steps) for n in names])
            values = values[np.isfinite(values)].astype(np.float64)
            assert (got["lo"], got["hi"]) == (values.min(), values.max()), (face, got)
        # Out of range is refused, and a run with no depth frames says so.
        assert client.get(f"/api/run/{ids['deep']}/profile/80/0")[0] == 404
        assert client.get(f"/api/run/{ids['deep']}/profile/0/4")[0] == 404
        shallow = client.json(f"/api/run/{ids['shallow']}")["depth"]
        assert shallow["fields"] == [] and shallow["manifest"] == {}
        status, _, body = client.get(f"/api/run/{ids['shallow']}/profile/0/0")
        assert status == 409 and b"wrote no depth frames" in body, (status, body)
        assert client.get(f"/api/run/{ids['shallow']}/profilerange/0")[0] == 409
    finally:
        server.shutdown()
        server.server_close()


def test_copy_as_script_calls_exist(tmp):
    # The page's "Copy as script" writes calls to ptm.runs (static/js/script.js). Each must
    # exist, so a renamed method fails here and not in a reader's pasted script.
    text = (STATIC_DIR / "js" / "script.js").read_text()
    module_calls = set(re.findall(r"\bruns\.(\w+)\(", text))
    run_calls = set(re.findall(r"\brun\.(\w+)\(", text))
    attributes = set(re.findall(r"\brun\.\w+\(\)\.(\w+)", text))
    assert module_calls == {"open"}, module_calls
    assert run_calls >= {"frame", "series", "field", "times", "geometry"}, run_calls
    for name in module_calls:
        assert callable(getattr(runs, name)), name
    for name in run_calls:
        assert callable(getattr(runs.Run, name, None)), f"ptm.runs.Run has no method {name}"
    assert attributes <= {"elapsed_hours", "lon", "lat"}, attributes
    assert {"elapsed_hours"} <= set(runs.RunTimes.__dataclass_fields__)
    assert {"lon", "lat"} <= set(runs.Geometry.__dataclass_fields__)
    assert "steps" in runs.FieldSpec.__dataclass_fields__
    # The script's placeholder for the root is the one the page tells the reader to fill in.
    assert 'ROOT = Path("/path/to/the/root/folder")' in text


# --- tests: compare and export ---------------------------------------------------------

SUN_KM = 1.496e8
SOLAR_DAY_S = 29.53 * 86400.0
SUBSOLAR_LAT_DEG = 1.5


def sun_vector(et, lon0_deg=10.0):
    """Sun position [km, body-fixed] with the sub-solar point moving west a full turn
    per SOLAR_DAY_S from lon0_deg at START_ET, at latitude SUBSOLAR_LAT_DEG."""
    lon = np.radians(lon0_deg - 360.0 * (et - START_ET) / SOLAR_DAY_S)
    lat = np.radians(SUBSOLAR_LAT_DEG)
    return SUN_KM * np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def write_body_positions(root, vectors):
    """``body_positions.csv`` as ``exportBodyPositions`` writes it: header, then the UTC label
    of each step (from the run's time_steps.txt) and six-significant-digit vectors (%g)."""
    utc = runs.open(root).times().utc
    rows = ["time,sun_x,sun_y,sun_z,primary_x,primary_y,primary_z"]
    rows += [f"{label},{x:g},{y:g},{z:g},384400,0,0" for label, (x, y, z) in zip(utc, vectors)]
    (Path(root) / "body_positions.csv").write_text("\n".join(rows) + "\n")


def make_compare_library(tmp):
    """Run A, run B on the same mesh and times with other values, run C one window
    later on the same mesh, and a regional run on another mesh. A, B and C carry
    body_positions.csv on one westward Sun track."""
    root = tmp / "library"
    globe = icosphere(RADIUS_M, levels=1)
    for name, first in (("run_a", START_ET), ("run_b", START_ET), ("run_c", START_ET + 5 * CADENCE_S + 900.0)):
        ets = make_run(root / name, *globe, first_et=first)
        write_body_positions(root / name, [sun_vector(et) for et in ets])
    for field in ("temperature", "direct_solar"):
        for step in range(5):
            values = field_values(field, step, len(globe[1]), salt=("b", step))
            write_frame(root / "run_b" / field / f"{field}_{step:06d}.bin", values)
    make_run(root / "regional", *regional_patch(RADIUS_M, (0.3, -0.2, -0.93)))
    return root


def test_compare_endpoints(tmp):
    root = make_compare_library(tmp)
    server = start(root)
    client = Client(server)
    try:
        ids = {name: r["id"] for name, r in entry_ids(client).items()}
        a, b, c, reg = ids["run_a"], ids["run_b"], ids["run_c"], ids["regional"]

        check = client.json(f"/api/compare/{a}/{b}")
        assert check["times_equal"], check
        assert check["fields"] == ["direct_solar", "temperature"], check["fields"]
        assert check["offset_hours"] == 0.0
        geo = runs.open(root / "run_a").geometry()
        assert check["mesh_sha256"] == ptm_compare.mesh_digest(geo)
        pairing = check["pairing"]
        assert pairing["rule"] == "shared" and pairing["step_a"] == pairing["step_b"] == [0, 1, 2, 3, 4], pairing
        assert pairing["dt_seconds"] == [0.0] * 5 and pairing["unpaired_a"] == 0
        assert pairing["geometry"]["available"] and pairing["geometry"]["n_different"] == 0, pairing["geometry"]

        for field, step in (("temperature", 1), ("temperature", 3), ("direct_solar", 4)):
            status, headers, body = client.get(f"/api/compare/{a}/{b}/frame/{field}/{step}/{step}?pad=8")
            assert status == 200, (status, body[:200])
            n = len(geo.faces)
            assert len(body) == 4 * formats.padded_length(n, 8)
            got = np.frombuffer(body, "<f4", n)
            want = ptm_compare.compare(root / "run_a", root / "run_b", field, step=step)
            assert same_bits(got, want.values.astype(np.float32)), f"{field} step {step}: not ptm.compare's B - A"
            assert not np.any(np.frombuffer(body, "<f4")[n:]), "padding is not zero"
            info = json.loads(headers["X-PTM-Diff"])
            assert info["selection"] == f"step {step}" and info["dt_seconds"] == 0.0
            assert info["rule"] == "shared" and info["pairing"] == want.pairing.description
            assert info["geometry"]["d_lon_deg"] == 0.0 and info["geometry"]["same"] is True, info["geometry"]
            assert info["n_finite"] == want.stats.n_finite and info["max_abs"] == want.stats.max_abs
            assert info["median"] == want.stats.median
            finite = np.abs(want.values[np.isfinite(want.values)])
            assert info["limit"] == float(np.percentile(finite, 99.0))
            assert info["n_beyond_limit"] == int((finite > info["limit"]).sum())
            if field == "temperature":
                assert info["n_at_fill_a"] == int((want.a == 50.0).sum())
            else:
                assert info["n_at_fill_a"] is None
        # Step 1 of the temperature holds a NaN and an inf in both runs: no finite difference there.
        info = json.loads(client.get(f"/api/compare/{a}/{b}/frame/temperature/1/1")[1]["X-PTM-Diff"])
        assert info["n_nonfinite"] == 2 and info["n_nonfinite_a"] == 2, info

        # Different meshes: refused, with ptm.compare's reason and no path.
        status, _, body = client.get(f"/api/compare/{a}/{reg}")
        message = json.loads(body)["error"]
        assert status == 409 and "Refused by ptm.compare" in message and "facets" in message, (status, message)
        assert str(tmp) not in message and "/" + "library" not in message, message
        status, _, body = client.get(f"/api/compare/{a}/{reg}/frame/temperature/0/0")
        assert status == 409 and "Refused by ptm.compare" in json.loads(body)["error"]

        # Consecutive windows: by default nothing pairs; ptm.pairing's reason lists the rules.
        check = client.json(f"/api/compare/{a}/{c}")
        assert not check["times_equal"] and "share no output time" in check["pairing"]["refused"], check
        assert abs(check["offset_hours"] - (5 * CADENCE_S + 900.0) / 3600.0) < 1e-12
        status, _, body = client.get(f"/api/compare/{a}/{c}/frame/temperature/2/2")
        assert status == 409 and "share no output time" in json.loads(body)["error"], body

        # A pair of steps by hand (rule 'step', a fixed offset): (4, 0) pairs only step 4 of A.
        check = client.json(f"/api/compare/{a}/{c}?rule=step&sa=4&sb=0")
        assert check["pairing"]["step_a"] == [4] and check["pairing"]["step_b"] == [0], check["pairing"]
        assert check["pairing"]["parameters"] == {"offset": -4}
        status, headers, body = client.get(f"/api/compare/{a}/{c}/frame/temperature/4/0?rule=step&sa=4&sb=0")
        assert status == 200, body[:200]
        want = ptm_compare.compare(root / "run_a", root / "run_c", "temperature", step=(4, 0))
        assert same_bits(np.frombuffer(body, "<f4"), want.values.astype(np.float32))
        info = json.loads(headers["X-PTM-Diff"])
        assert info["selection"] == "step 4 (A) vs step 0 (B)" and info["dt_seconds"] == CADENCE_S + 900.0, info
        # The pair's geometry is that of step 4 of A and step 0 of C, from the files.
        lat_a4, lon_a4 = ptm_readers.subsolar_latlon(ptm_readers.read_body_positions(root / "run_a" / "body_positions.csv"), 4)
        lat_c0, lon_c0 = ptm_readers.subsolar_latlon(ptm_readers.read_body_positions(root / "run_c" / "body_positions.csv"), 0)
        assert abs(info["geometry"]["d_lon_deg"] - (lon_c0 - lon_a4)) < 1e-9, (info["geometry"], lon_c0 - lon_a4)
        assert abs(info["geometry"]["lat_a"] - lat_a4) < 1e-9
        status, _, body = client.get(f"/api/compare/{a}/{c}/frame/temperature/2/2?rule=step&sa=4&sb=0")
        assert status == 409 and "in no pair" in json.loads(body)["error"], body
        # A page holding another pairing's step of B is refused, not shown another pair.
        status, _, body = client.get(f"/api/compare/{a}/{c}/frame/temperature/4/1?rule=step&sa=4&sb=0")
        assert status == 409 and "Reload" in json.loads(body)["error"], body

        for bad in ("rule=nearest", "rule=elapsed", "rule=elapsed&tol=-1", "rule=elapsed&tol=nan",
                    "rule=step&sa=1"):
            status, _, _ = client.get(f"/api/compare/{a}/{c}?{bad}")
            assert status == 400, (bad, status)
        status, _, body = client.get(f"/api/compare/{a}/{a}")
        assert status == 409 and "same run" in json.loads(body)["error"]
        status, _, _ = client.get(f"/api/compare/{a}/{b}/frame/temperature/9/9")
        assert status == 404
        status, _, _ = client.get(f"/api/compare/{a}/ffffffffffff")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()


def test_compare_solar_geometry(tmp):
    """Elapsed-time pairing of consecutive windows is not the same solar geometry, and the
    server says so with each pair's sub-solar differences, computed independently here."""
    root = make_compare_library(tmp)
    server = start(root)
    client = Client(server)
    try:
        ids = {name: r["id"] for name, r in entry_ids(client).items()}
        a, c = ids["run_a"], ids["run_c"]
        check = client.json(f"/api/compare/{a}/{c}?rule=elapsed&tol=0")
        p, g = check["pairing"], check["pairing"]["geometry"]
        assert p["rule"] == "elapsed" and p["step_a"] == p["step_b"] == [0, 1, 2, 3, 4], p
        assert p["dt_seconds"] == [5 * CADENCE_S + 900.0] * 5
        assert "ptm.pairing.pair_steps(run_a, run_b, rule='elapsed', tolerance_s=0.0)" == p["call"], p["call"]
        assert check["not_same_geometry"] == ("These steps are not at the same solar geometry: B - A mixes "
                                              "the change in illumination with any difference between the "
                                              "models; it is not a model-to-model difference alone.")
        # Independent: ptm.readers on each file, one step at a time.
        pos_a = ptm_readers.read_body_positions(root / "run_a" / "body_positions.csv")
        pos_c = ptm_readers.read_body_positions(root / "run_c" / "body_positions.csv")
        for k in range(5):
            lat_a, lon_a = ptm_readers.subsolar_latlon(pos_a, k)
            lat_c, lon_c = ptm_readers.subsolar_latlon(pos_c, k)
            d_lon = (lon_c - lon_a + 180.0) % 360.0 - 180.0
            assert abs(g["d_lon_deg"][k] - d_lon) < 1e-9 and abs(g["d_lat_deg"][k] - (lat_c - lat_a)) < 1e-9
        # The track turns 360 deg per 29.53 days; 5.25 h later is about 2.67 deg further west.
        expect = -360.0 * (5 * CADENCE_S + 900.0) / SOLAR_DAY_S
        assert all(abs(d - expect) < 2e-3 for d in g["d_lon_deg"]), (g["d_lon_deg"], expect)
        assert g["n_different"] == 5 and g["same"] == [False] * 5
        # The test is the angle between the Sun directions: here the longitude difference times
        # cos(1.5 deg), the sub-solar latitude of this track.
        for d, ang in zip(g["d_lon_deg"], g["angle_deg"]):
            assert abs(ang - abs(d) * np.cos(np.radians(SUBSOLAR_LAT_DEG))) < 1e-3, (d, ang)
        assert abs(g["max_abs_d_lon_deg"] - abs(expect)) < 2e-3
        status, headers, _ = client.get(f"/api/compare/{a}/{c}/frame/temperature/2/2?rule=elapsed&tol=0")
        assert status == 200
        info = json.loads(headers["X-PTM-Diff"])
        assert info["rule"] == "elapsed" and info["geometry"]["same"] is False
        assert abs(info["geometry"]["d_lon_deg"] - g["d_lon_deg"][2]) == 0.0

        # Solar rule: equal sub-solar longitude within 0.01 deg pairs nothing across 2.67 deg ...
        check = client.json(f"/api/compare/{a}/{c}?rule=solar&tol=0.01")
        assert check["pairing"]["step_a"] == [] and check["pairing"]["unpaired_a"] == 5, check["pairing"]
        # ... and the epoch rule pairs A's last step with C's first, 4500 s and 0.63 deg apart.
        check = client.json(f"/api/compare/{a}/{c}?rule=epoch&tol=4500")
        p, g = check["pairing"], check["pairing"]["geometry"]
        assert p["step_a"] == [4] and p["step_b"] == [0] and p["dt_seconds"] == [CADENCE_S + 900.0], p
        assert abs(g["d_lon_deg"][0] + 360.0 * (CADENCE_S + 900.0) / SOLAR_DAY_S) < 2e-3 and g["same"] == [False]
        assert client.json(f"/api/compare/{a}/{c}?rule=epoch&tol=4499.9")["pairing"]["step_a"] == []
    finally:
        server.shutdown()
        server.server_close()


def test_compare_sun_elevation_and_missing_record(tmp):
    root = make_compare_library(tmp)
    globe = icosphere(RADIUS_M, levels=1)
    centers_km = runs.open(root / "run_a").geometry().centers * 1e-3
    face = 7
    up = centers_km[face] / np.linalg.norm(centers_km[face])
    # Step 0 of D: the Sun straight above facet 7 (elevation 90 deg). Step 1: the Sun in the
    # plane of its horizontal, seen from the body center, so from the facet it sits lower by
    # the parallax asin(|c| / |S - c|), 6.2e-4 deg here (facet centers of this coarse sphere
    # lie at 0.93 R): a wrong mesh unit (m read as km) gives about -90 deg, and no parallax 0.
    side = np.cross(up, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    ets = make_run(root / "run_d", *globe)
    vectors = [sun_vector(et) for et in ets]
    vectors[0], vectors[1] = SUN_KM * up, SUN_KM * side
    write_body_positions(root / "run_d", vectors)
    # Step 2 of D: the Sun along facet 7's outward normal, from the facet (incidence 0).
    # Step 3: due east of facet 7 on its horizon (azimuth 90). Step 4: due north (azimuth 0).
    geo_d = runs.open(root / "run_a").geometry()
    v0, v1, v2 = (geo_d.vertices[i] * 1e-3 for i in geo_d.faces[face])
    normal = np.cross(v1 - v0, v2 - v0)
    normal = normal / np.linalg.norm(normal) * (1 if np.dot(normal, centers_km[face]) > 0 else -1)
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    vectors[2] = centers_km[face] + SUN_KM * normal
    vectors[3] = centers_km[face] + SUN_KM * east
    vectors[4] = centers_km[face] + SUN_KM * north
    write_body_positions(root / "run_d", vectors)
    # G and H: same times, Sun near the pole (latitude 89.9 deg), sub-solar longitudes 5 deg
    # apart across the 180 deg meridian: the Sun directions are 0.0087 deg apart, the same
    # solar geometry. I: G's directions at 1.002 times the distance, not the same.
    for name, lon0, dist in (("run_g", 178.0, 1.0), ("run_h", -177.0, 1.0), ("run_i", 178.0, 1.002)):
        ets_gh = make_run(root / name, *globe)
        lat = np.radians(89.9)
        write_body_positions(root / name, [dist * SUN_KM * np.array([np.cos(lat) * np.cos(np.radians(lon0)),
                                                                      np.cos(lat) * np.sin(np.radians(lon0)), np.sin(lat)])
                                           for _ in ets_gh])
    make_run(root / "run_e", *globe)                                 # no body_positions.csv
    ets = make_run(root / "run_f", *globe)
    write_body_positions(root / "run_f", [sun_vector(et) for et in ets])
    text = (root / "run_f" / "body_positions.csv").read_text().replace("2031-09-09T02:00:00.125", "2031-09-09T02:00:00.000")
    (root / "run_f" / "body_positions.csv").write_text(text)
    server = start(root)
    client = Client(server)
    try:
        ids = {name: r["id"] for name, r in entry_ids(client).items()}
        a, d, e, f, b_same = ids["run_a"], ids["run_d"], ids["run_e"], ids["run_f"], ids["run_b"]
        sun = client.json(f"/api/compare/{a}/{d}/sun/{face}/0/0")
        assert sun["available"] and sun["mesh_unit"] == "m", sun
        assert abs(sun["elevation_b_deg"] - 90.0) < 1e-4, sun
        parallax = np.degrees(np.arcsin(np.linalg.norm(centers_km[face]) / np.hypot(SUN_KM, np.linalg.norm(centers_km[face]))))
        sun = client.json(f"/api/compare/{a}/{d}/sun/{face}/1/1")
        assert abs(sun["elevation_b_deg"] + parallax) < 2e-6 and 5e-4 < parallax < 7e-4, (sun, parallax)
        assert sun["same"] is False and abs(sun["d_elevation_deg"] - (sun["elevation_b_deg"] - sun["elevation_a_deg"])) < 1e-12
        # Known answers to the resolution of the record (six significant digits, 4e-4 deg).
        res = 5e-4
        sun = client.json(f"/api/compare/{a}/{d}/sun/{face}/2/2")
        assert abs(sun["incidence_b_deg"]) < res, sun
        sun = client.json(f"/api/compare/{a}/{d}/sun/{face}/3/3")
        assert abs(sun["azimuth_b_deg"] - 90.0) < res and abs(sun["elevation_b_deg"]) < res, sun
        sun = client.json(f"/api/compare/{a}/{d}/sun/{face}/4/4")
        assert min(sun["azimuth_b_deg"], 360.0 - sun["azimuth_b_deg"]) < res and abs(sun["elevation_b_deg"]) < res, sun
        sun = client.json(f"/api/compare/{a}/{b_same}/sun/{face}/1/1")
        assert sun["same"] is True and sun["d_elevation_deg"] == 0.0 and sun["d_incidence_deg"] == 0.0, sun
        g = client.json(f"/api/compare/{ids['run_g']}/{ids['run_h']}")["pairing"]["geometry"]
        assert all(abs(d - 5.0) < 1e-3 for d in g["d_lon_deg"]) and max(g["angle_deg"]) < 0.0088, g
        assert g["same"] == [True] * 5 and g["n_different"] == 0, g
        g = client.json(f"/api/compare/{ids['run_g']}/{ids['run_i']}")["pairing"]["geometry"]
        assert max(g["angle_deg"]) < 1e-3 and abs(g["distance_ratio"][0] - 1.002) < 1e-5 and g["same"] == [False] * 5, g
        status, _, _ = client.get(f"/api/compare/{a}/{d}/sun/{len(globe[1])}/0/0")
        assert status == 404

        # No record, or a record of other steps: no geometry, the reason given, the difference still shown.
        for other, why in ((e, "has no body_positions.csv"), (f, "row 3 is labeled")):
            check = client.json(f"/api/compare/{a}/{other}")
            g = check["pairing"]["geometry"]
            assert not g["available"] and why in g["reason"] and "B (" in g["reason"], g
            assert str(tmp) not in g["reason"]
            status, headers, _ = client.get(f"/api/compare/{a}/{other}/frame/temperature/0/0")
            assert status == 200 and json.loads(headers["X-PTM-Diff"])["geometry"]["available"] is False
            sun = client.json(f"/api/compare/{a}/{other}/sun/{face}/0/0")
            assert sun["available"] is False and why in sun["reason"], sun
    finally:
        server.shutdown()
        server.server_close()


def snapshot(folder):
    """Every file below a folder with its digest."""
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def wait_job(client, job_id, seconds=120.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        job = client.json(f"/api/job/{job_id}")
        if job["state"] in ("done", "failed"):
            return job
        time.sleep(0.1)
    raise AssertionError(f"export {job_id} did not finish in {seconds} s")


def test_export_endpoints(tmp):
    root = make_compare_library(tmp)
    out = tmp / "exports"
    out.mkdir()
    server = start(root)
    client = Client(server)
    try:
        a = entry_ids(client)["run_a"]["id"]
        before = snapshot(root)
        caps = client.json("/api/export/capabilities")
        assert caps["figure"] is True, caps

        body = {"run": a, "field": "temperature", "step": 2, "folder": str(out), "name": "fig_a",
                "cmap": "viridis", "limits": [200.0, 300.0]}
        status, job = client.post("/api/export/figure", body)
        assert status == 202 and job["state"] in ("queued", "running", "done"), (status, job)
        job = wait_job(client, job["id"])
        assert job["state"] == "done", job
        names = sorted(Path(f).name for f in job["files"])
        assert names == ["fig_a.caption.md", "fig_a.pdf", "fig_a.png", "fig_a.provenance.json"], names
        sidecar = json.loads((out / "fig_a.provenance.json").read_text())
        assert job["sidecar"] == str((out / "fig_a.provenance.json").resolve()), job["sidecar"]
        assert job["provenance"] == sidecar, "the page is shown another record than the file"
        (out / "fig_a.provenance.json").write_text("{}")
        assert client.json(f"/api/job/{job['id']}")["provenance"] == sidecar, "the record shown changed with the file"
        assert sidecar["call"]["step"] == 2 and sidecar["call"]["cmap"] == "viridis"
        assert sidecar["rendered"]["limits"] == [200.0, 300.0]
        frame = root / "run_a" / "temperature" / "temperature_000002.bin"
        assert sidecar["inputs"][0]["sha256"] == hashlib.sha256(frame.read_bytes()).hexdigest()
        assert str(root) not in json.dumps(sidecar), "the run folder's path is in the record"
        listed = client.json("/api/jobs")["jobs"]
        assert listed[0]["id"] == job["id"] and listed[0]["state"] == "done"

        # The same name again: ptm.export refuses to overwrite, and the job says so.
        status, job = client.post("/api/export/figure", body)
        job = wait_job(client, job["id"])
        assert job["state"] == "failed" and "already exist" in job["error"], job

        refusals = [
            (dict(body, folder=str(root / "run_a")), "inside the folder the workbench serves"),
            (dict(body, folder=str(root)), "inside the folder the workbench serves"),
            (dict(body, folder=str(out / "missing")), "does not exist"),
            (dict(body, folder="relative/path"), "absolute path"),
            (dict(body, name="../escape"), "file name"),
            (dict(body, name=".hidden"), "file name"),
            (dict(body, field="no_such_field"), "no field"),
            (dict(body, step=99), "no stored frame at step 99"),
            (dict(body, limits=[300.0, 200.0]), "must be above"),
            (dict(body, cmap="jet"), "color map must be one of"),
            (dict(body, view="globe"), "view must be"),
        ]
        for request, expect in refusals:
            status, reply = client.post("/api/export/figure", request)
            assert status == 409 and expect in reply["error"], (request, status, reply)
        # A run listed through a symbolic link lives outside the served folder; still refused.
        outside = tmp / "outside_run"
        make_run(outside, *icosphere(RADIUS_M, levels=1), n_steps=2)
        (root / "linked").symlink_to(outside, target_is_directory=True)
        client.json("/api/runs?rescan=1")
        (outside / "sub").mkdir()
        for folder in (outside, outside / "sub"):
            status, reply = client.post("/api/export/figure", dict(body, folder=str(folder)))
            assert status == 409 and "inside the run folder linked" in reply["error"], (folder, status, reply)
        status, reply = client.post("/api/export/figure", dict(body, run="ffffffffffff"))
        assert status == 404, (status, reply)
        assert snapshot(root) == before, "an export changed the served folder"

        status, reply = client.post("/api/export/figure", body, token=False)
        assert status == 401, status
        status, reply = client.post("/api/export/figure", body, content_type="text/plain")
        assert status == 415, (status, reply)
        status, _, _ = client.get("/api/runs", method="POST", body=b"{}", headers={"Content-Type": "application/json"})
        assert status == 405
        status, _, _ = client.get("/api/export/figure", method="POST", body=b"{}",
                                  headers={"Content-Type": "application/json", "Origin": "http://evil.example",
                                           TOKEN_HEADER: server.token})
        assert status == 403

        movie = {"run": a, "field": "temperature", "first": 0, "last": 4, "stride": 2, "fps": 5,
                 "folder": str(out), "name": "movie_a"}
        # Without imageio-ffmpeg the movie is refused before anything runs, naming the package.
        saved = sys.modules.get("imageio_ffmpeg", "absent")
        sys.modules["imageio_ffmpeg"] = None
        try:
            caps = client.json("/api/export/capabilities")
            assert caps["movie"] is False and "imageio-ffmpeg" in caps["movie_reason"], caps
            status, reply = client.post("/api/export/animation", movie)
            assert status == 409 and "imageio-ffmpeg" in reply["error"], (status, reply)
            assert not list(out.glob("movie_a*")), "a refused movie left files"
        finally:
            if saved == "absent":
                del sys.modules["imageio_ffmpeg"]
            else:
                sys.modules["imageio_ffmpeg"] = saved
        status, reply = client.post("/api/export/animation", dict(movie, last=40))
        assert status == 409 and "first <= last" in reply["error"], reply
        if actions.export_capabilities()["movie"]:
            status, job = client.post("/api/export/animation", movie)
            assert status == 202, (status, job)
            job = wait_job(client, job["id"])
            assert job["state"] == "done", job
            record = json.loads((out / "movie_a.provenance.json").read_text())
            assert record["call"]["steps"] == [0, 2, 4] and record["rendered"]["frames_counted"] == 3, record
            assert job["provenance"] == record
        else:
            print("     note: imageio-ffmpeg is not installed; the movie was checked as refused only")

        # One export at a time.
        jobs = actions.ExportJobs(server.library)
        gate = threading.Event()
        request = actions.parse_export_request("figure", dict(body, name="slow"), server.library)
        jobs.submit(request, runner=lambda r: gate.wait(10))
        try:
            jobs.submit(request, runner=lambda r: None)
            raise AssertionError("a second export started while one was running")
        except actions.BusyError:
            pass
        finally:
            gate.set()
    finally:
        server.shutdown()
        server.server_close()


# --- the Ice stability page ------------------------------------------------------

ICE_FILES = ("ice_depth", "ice_table_layer", "ice_retention_class", "ice_toplayer_lifetime",
             "ice_column_lifetime", "ice_exposed_loss_tau")
Z_BOT = 2.51003


def ice_arrays(n_faces):
    """Retention products with every class: 0 top, 3 top (rate underflow), 1 at depth,
    2 none within the column (depth = z_bot, layer -1), 255 not evaluated (NaN)."""
    codes = np.array([0, 3, 1, 2, 255] * (n_faces // 5 + 1), dtype=np.float32)[:n_faces]
    rng = np.random.default_rng(7)
    depth = np.where(codes == 1, rng.uniform(0.002, 2.4, n_faces), rng.uniform(0.0, 0.0016, n_faces))
    depth = depth.astype(np.float32)
    depth[codes == 2] = np.float32(Z_BOT)
    depth[codes == 255] = np.nan
    layer = np.where(codes == 1, 5.0, 0.0).astype(np.float32)
    layer[codes == 2] = -1.0
    layer[codes == 255] = np.nan
    other = rng.uniform(0.1, 9.0, n_faces).astype(np.float32)
    # Class 3 has a surface rate of 0, so no exposed ice is lost there.
    return {"ice_depth": depth, "ice_table_layer": layer, "ice_retention_class": codes,
            "ice_toplayer_lifetime": other, "ice_column_lifetime": other + 1,
            "ice_exposed_loss_tau": np.where(codes == 3, 0.0, other / 100).astype(np.float32)}


def write_ice(run_dir, n_faces, age="1", record=True, crc=True):
    """Retention products and ``ice_retention.txt`` as writeIceRetentionProducts writes them."""
    stats = run_dir / "statistics"
    arrays = ice_arrays(n_faces)
    for name in ICE_FILES:
        write_frame(stats / f"{name}.bin", arrays[name])
    if not record:
        return arrays
    codes = arrays["ice_retention_class"]
    count = {c: int((codes == c).sum()) for c in (0, 1, 2, 3, 255)}
    lines = ["criterion: ice retention after an age (retention-v2)", "body: Moon",
             f"age_gyr: {age}", "inventory: pore_filling (ice fills the pore space)",
             f"grid: 43 nodes, z_1 = 3.30791 mm, z_bot = {Z_BOT} m; top layer 0 to 1.65395 mm",
             "n_samples: 6",
             f"classes: {count[0]} top layer, {count[1]} at depth, {count[2]} none within the column "
             f"(censored), {count[3]} top layer with surface rate below float range, {count[255]} not evaluated",
             "files: ice_depth.bin (m; ice-table depth at the age, z_bot where none), ice_table_layer.bin "
             "(layer index, -1 none), ice_retention_class.bin (0 top layer, 1 at depth, 2 none within the "
             "column, 3 top layer with surface rate below float range, 255 not evaluated); all uint32 N + N float32"]
    if crc:
        for name in ICE_FILES:
            data = (stats / f"{name}.bin").read_bytes()
            lines.append(f"file_crc32: {name}.bin {zlib.crc32(data):08x}")
    (stats / "ice_retention.txt").write_text("\n".join(lines) + "\n")
    return arrays


def make_ice_library(tmp):
    """Runs with valid, legacy, other-age, stale and missing ice products."""
    root = tmp / "library"
    globe = icosphere(RADIUS_M, levels=1)
    n = len(globe[1])
    for name in ("valid", "legacy", "age_0p1", "stale_class", "missing", "counts_off"):
        make_run(root / name, *globe)
    write_ice(root / "valid", n)
    # The record's class counts differ from the file (the checksums still match): flagged.
    write_ice(root / "counts_off", n)
    record = root / "counts_off" / "statistics" / "ice_retention.txt"
    text = record.read_text()
    record.write_text(text.replace("classes: 16 top layer", "classes: 15 top layer", 1))
    assert record.read_text() != text
    write_frame(root / "valid" / "statistics" / "ice_depth_flux.bin", np.ones(n, np.float32))
    # Legacy: an ice_depth.bin from before the retention criterion, no record beside it.
    write_frame(root / "legacy" / "statistics" / "ice_depth.bin", np.full(n, 0.3, np.float32))
    write_ice(root / "age_0p1", n, age="0.1")
    write_ice(root / "stale_class", n)
    write_frame(root / "stale_class" / "statistics" / "ice_retention_class.bin",
                np.zeros(n, np.float32))              # rewritten after its record: stale
    write_frame(root / "missing" / "statistics" / "temperature_avg.bin", np.ones(n, np.float32))
    return root


def test_ice_endpoints(tmp):
    root = make_ice_library(tmp)
    server = start(root)
    client = Client(server)
    try:
        ids = {name: r["id"] for name, r in entry_ids(client).items()}
        n = len(icosphere(RADIUS_M, levels=1)[1])

        # Valid: every product shown, values bit for bit what Run.stat reads, counts checked.
        summary = client.json(f"/api/run/{ids['valid']}/ice")
        run = runs.open(root / "valid")
        assert summary["age_gyr"] == 1.0 and summary["volatile"] == "water ice (H2O)", summary
        assert [p["status"] for p in summary["products"]] == ["shown"] * 4, summary["products"]
        for item in summary["products"]:
            stat = run.stat(item["field"], age_gyr=1.0)
            assert item["label"] == stat.spec.label and item["units"] == stat.spec.units
            assert item["provenance"]["criterion"] == "retention" and item["provenance"]["age_gyr"] == "1"
            status, headers, body = client.get(f"/api/run/{ids['valid']}/ice/{item['field']}?pad=8")
            assert status == 200, (status, body[:200])
            assert len(body) == 4 * formats.padded_length(n, 8)
            assert same_bits(np.frombuffer(body, "<f4", n), stat.values), f"{item['field']}: not Run.stat's values"
            assert not np.any(np.frombuffer(body, "<f4")[n:]), "padding is not zero"
            assert headers["X-PTM-Age-Gyr"] == "1.0"
        assert summary["z_bot_m"] == Z_BOT and summary["top_layer_mm"] == 1.65395
        assert summary["record"]["age_gyr"] == "1" and summary["record"]["body"] == "Moon"
        counts = summary["counts"]
        assert counts["agree_with_record"] and counts["unknown_codes"] == 0, counts
        codes = ice_arrays(n)["ice_retention_class"]
        areas = run.geometry().areas
        for c in counts["classes"]:
            mask = codes == c["code"]
            assert c["facets"] == int(mask.sum()), c
            assert c["area_fraction"] == float(areas[mask].sum() / areas.sum()), c
        assert summary["legacy_flux"] is True
        # Not a product of this page: the legacy flux depth and the lifetimes are not served here.
        for field in ("ice_depth_flux", "ice_column_lifetime", "temperature_avg"):
            status, _, body = client.get(f"/api/run/{ids['valid']}/ice/{field}")
            assert status == 404, (field, status, body[:200])

        # Class counts that differ from the record are flagged, the map still shown.
        summary = client.json(f"/api/run/{ids['counts_off']}/ice")
        assert summary["counts"]["recorded"] and not summary["counts"]["agree_with_record"], summary["counts"]

        # Legacy ice_depth.bin without a record: refused with Run.stat's reason, never drawn.
        summary = client.json(f"/api/run/{ids['legacy']}/ice")
        depth = summary["products"][0]
        assert depth["status"] == "refused" and "flux threshold it was made with is not recorded" in depth["reason"], depth
        assert [p["status"] for p in summary["products"][1:]] == ["absent"] * 3
        assert summary["record"] == {} and summary["counts"] is None and summary["z_bot_m"] is None
        status, _, body = client.get(f"/api/run/{ids['legacy']}/ice/ice_depth")
        assert status == 409 and b"flux threshold" in body, (status, body[:300])

        # A retention product for another age: refused, the age named; no record stated.
        summary = client.json(f"/api/run/{ids['age_0p1']}/ice")
        assert all(p["status"] == "refused" and "age of 0.1 Gyr" in p["reason"] and "not 1 Gyr" in p["reason"]
                   for p in summary["products"]), summary["products"]
        assert summary["record"] == {} and summary["counts"] is None
        status, _, body = client.get(f"/api/run/{ids['age_0p1']}/ice/ice_retention_class")
        assert status == 409 and b"0.1 Gyr" in body, (status, body[:300])

        # A class file rewritten after its record: refused by checksum; the others still shown.
        summary = client.json(f"/api/run/{ids['stale_class']}/ice")
        status_of = {p["field"]: p for p in summary["products"]}
        assert status_of["ice_retention_class"]["status"] == "refused", status_of
        assert "checksum" in status_of["ice_retention_class"]["reason"]
        assert status_of["ice_depth"]["status"] == "shown" and summary["counts"] is None
        status, _, _ = client.get(f"/api/run/{ids['stale_class']}/ice/ice_retention_class")
        assert status == 409

        # No ice products at all: each absent, with the reason.
        summary = client.json(f"/api/run/{ids['missing']}/ice")
        assert [p["status"] for p in summary["products"]] == ["absent"] * 4, summary
        assert summary["legacy_flux"] is False
        status, _, body = client.get(f"/api/run/{ids['missing']}/ice/ice_depth")
        assert status == 404, (status, body[:200])

        # No response carries an absolute path.
        for name in ids:
            status, _, body = client.get(f"/api/run/{ids[name]}/ice")
            assert str(tmp) not in body.decode() and str(root) not in body.decode(), name
            for field in ("ice_depth", "ice_retention_class"):
                status, _, body = client.get(f"/api/run/{ids[name]}/ice/{field}")
                if status != 200:
                    assert str(tmp) not in body.decode(), (name, field, body[:300])
        # The page offers the Ice stability tab and the script that draws it.
        status, _, page = client.get("/", token=False)
        assert b'id="ice-show"' in page and b'id="ice-legend"' in page
        status, _, script = client.get("/static/js/ice.js", token=False)
        assert status == 200 and b"class IceViewer" in script
    finally:
        server.shutdown()
        server.server_close()


TESTS = [
    test_geometry_layout_and_local_frame,
    test_series_layout,
    test_scrub_paths_and_labels,
    test_vendored_files_match_vendor_record,
    test_step_without_frame_is_a_quiet_note,
    test_record_frames_summary,
    test_written_pattern_claims_stride_only_when_exact,
    test_start_does_no_name_lookup,
    test_access_checks,
    test_library_listing_and_no_paths,
    test_completion_record_is_listed_and_stated_once,
    test_binary_endpoints_are_exact,
    test_root_that_is_a_run,
    test_refused_root_still_lists_runs_below,
    test_closed_connection_prints_no_traceback,
    test_lonlat_map_covers_sphere_once,
    test_map_endpoints,
    test_local_origin_patch_gets_no_2d_view,
    test_profile_endpoint,
    test_copy_as_script_calls_exist,
    test_compare_endpoints,
    test_compare_solar_geometry,
    test_compare_sun_elevation_and_missing_record,
    test_export_endpoints,
    test_ice_endpoints,
]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ptm_workbench_"))
    failures = 0
    try:
        for test in TESTS:
            case = tmp / test.__name__
            case.mkdir()
            try:
                test(case)
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {test.__name__}\n     {exc}")
            except Exception as exc:                   # noqa: BLE001
                failures += 1
                print(f"ERROR {test.__name__}: {type(exc).__name__}: {exc}")
            else:
                print(f"PASS {test.__name__}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    total = len(TESTS)
    print(f"\n[test_workbench] {total - failures}/{total} passed")
    if failures:
        print("[test_workbench] FAIL")
        return 1
    print("[test_workbench] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
