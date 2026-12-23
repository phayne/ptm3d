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
5. the vendored three.js files match the hashes recorded in VENDOR.md.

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
from ptm_workbench import formats                               # noqa: E402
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

    def get(self, path, token=True, headers=None, method="GET"):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=20)
        all_headers = {}
        if token:
            all_headers[TOKEN_HEADER] = self.server.token if token is True else token
        all_headers.update(headers or {})
        conn.request(method, path, headers=all_headers)
        response = conn.getresponse()
        body = response.read()
        conn.close()
        return response.status, dict(response.getheaders()), body

    def json(self, path):
        status, _, body = self.get(path)
        assert status == 200, f"{path}: HTTP {status} {body[:300]!r}"
        return json.loads(body)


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


TESTS = [
    test_geometry_layout_and_local_frame,
    test_series_layout,
    test_scrub_paths_and_labels,
    test_vendored_files_match_vendor_record,
    test_start_does_no_name_lookup,
    test_access_checks,
    test_library_listing_and_no_paths,
    test_binary_endpoints_are_exact,
    test_root_that_is_a_run,
    test_refused_root_still_lists_runs_below,
    test_closed_connection_prints_no_traceback,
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
