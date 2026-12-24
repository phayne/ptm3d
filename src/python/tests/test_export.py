#!/usr/bin/env python3
"""ptm.export against run folders written in a temporary directory.

No engine, no SPICE, no GPU, no network, no display: matplotlib draws on an
Agg canvas. Each test writes the files the engine writes (``mesh.ply``,
``time_steps.txt``, per-step frames and ``statistics/*.bin``) and exports
figures or a movie from them.

What is checked:

1. a figure writes PNG, PDF, a caption draft and a provenance record, and
   the record holds the call, the digests of the input frame and of the
   outputs, and the color limits, but not the run folder's path;
2. a whole-body mesh is drawn as a map and a local patch in plan view, plan
   distances point east and north, and a plan view of a whole body is
   refused;
3. the facet polygons cover the map with no gap, on a mesh with vertices on
   both poles and edges on the 180 deg meridian;
4. facets without a finite value and facets outside chosen limits are
   counted and named in the caption;
5. existing outputs, a missing output folder, bad arguments and a missing
   statistics file are refused;
6. a movie holds one frame per step, its frame count is checked after
   writing, and a missing imageio-ffmpeg is refused with its name. The movie
   checks skip, saying so, when imageio-ffmpeg is not installed;
7. exporting writes nothing in the run folder.

Run directly (no pytest needed)::

    python3 src/python/tests/test_export.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import zlib
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

import numpy as np                                              # noqa: E402

from ptm import export                                           # noqa: E402
from ptm import runs                                             # noqa: E402

MOON_RADIUS_KM = 1737.4
START_ET = 1.0e9 + 0.123456
CADENCE_S = 900.0
SKIPPED = []


# --- meshes and run folders written as the engine writes them -------------------

def subdivided(vertices, faces, times, radius):
    """Sphere mesh by repeated midpoint subdivision, scaled to ``radius``."""
    verts = [np.array(v, dtype=float) / np.linalg.norm(v) for v in vertices]
    for _ in range(times):
        midpoint, new_faces = {}, []

        def _mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in midpoint:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                midpoint[key] = len(verts) - 1
            return midpoint[key]

        for a, b, c in faces:
            ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    return np.array(verts) * radius, np.array(faces, dtype=np.int32)


def icosphere(radius):
    """Icosahedron subdivided once: 42 vertices, 80 faces, no vertex on a pole."""
    phi = (1.0 + 5.0 ** 0.5) / 2.0
    verts = [(-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
             (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
             (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
             (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
             (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    return subdivided(verts, faces, 1, radius)


def octasphere(radius):
    """Octahedron subdivided twice: vertices on both poles and on lon 180 deg."""
    verts = [(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    faces = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4),
             (1, 0, 5), (2, 1, 5), (3, 2, 5), (0, 3, 5)]
    return subdivided(verts, faces, 2, radius)


def patch(radius_m, lat_deg=10.0, lon_deg=20.0, half_deg=0.05, n=6):
    """A local mesh: an n x n vertex grid on the sphere around (lat, lon)."""
    lats = np.radians(lat_deg + np.linspace(-half_deg, half_deg, n))
    lons = np.radians(lon_deg + np.linspace(-half_deg, half_deg, n))
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    vertices = radius_m * np.column_stack([
        (np.cos(la) * np.cos(lo)).ravel(), (np.cos(la) * np.sin(lo)).ravel(),
        np.sin(la).ravel()])
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            faces += [(a, b, d), (a, d, c)]
    return vertices, np.array(faces, dtype=np.int32)


def write_ply(path, vertices, faces):
    """``mesh.ply`` in the engine's layout: 6 float64 per vertex, then per face
    a uchar 3 and three int32 indices."""
    with open(path, "wb") as handle:
        handle.write(
            b"ply\nformat binary_little_endian 1.0\n"
            b"element vertex %d\n"
            b"property double x\nproperty double y\nproperty double z\n"
            b"property double nx\nproperty double ny\nproperty double nz\n"
            b"element face %d\n"
            b"property list uchar int vertex_indices\n"
            b"end_header\n" % (len(vertices), len(faces)))
        block = np.zeros((len(vertices), 6), dtype="<f8")
        block[:, :3] = vertices
        handle.write(block.tobytes())
        for a, b, c in faces:
            handle.write(struct.pack("<B3i", 3, a, b, c))


def write_values(path, values):
    """A per-facet file: uint32 count, then float32."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype="<f4")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<I", values.size))
        handle.write(values.tobytes())


def write_times(path, ets):
    """``time_steps.txt`` as the engine writes it."""
    with open(path, "w") as handle:
        handle.write("# Time steps metadata\n"
                     "# Column 1: Ephemeris time, seconds past J2000 (TDB)\n"
                     "# Column 2: UTC time\n")
        for k, et in enumerate(ets):
            handle.write("%.6f\t2031-09-09T%02d:%02d:00.125\n" % (et, k // 4, 15 * (k % 4)))


def field_values(field, step, n_faces):
    """Distinct float32 values for each (field, step, face), not round numbers."""
    rng = np.random.default_rng(zlib.crc32(f"{field}/{step}".encode()))
    base = {"temperature": 250.0, "direct_solar": 600.0}.get(field, 10.0)
    return (base + 50.0 * rng.standard_normal(n_faces)).astype(np.float32)


def make_run(root, mesh, n_steps=3, unit=None, fields=("temperature", "direct_solar")):
    """A run folder with frames and statistics. Returns the folder and the values."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    vertices, faces = mesh
    write_ply(root / "mesh.ply", vertices, faces)
    write_times(root / "time_steps.txt", START_ET + CADENCE_S * np.arange(n_steps))
    if unit is not None:
        (root / "provenance.txt").write_text(
            f"schema=ptm3d-provenance-1\nmesh_length_unit={unit}\n")
    written = {}
    for field in fields:
        for step in range(n_steps):
            values = field_values(field, step, len(faces))
            write_values(root / field / f"{field}_{step:04d}.bin", values)
            written[(field, step)] = values
        for stat in ("avg", "max", "min"):
            values = field_values(field, stat, len(faces))
            write_values(root / "statistics" / f"{field}_{stat}.bin", values)
            written[(field, stat)] = values
    return root, written


def sha256(path):
    """SHA-256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(folder):
    """Names, sizes and modification times of every file under a folder."""
    return sorted((str(p.relative_to(folder)), p.stat().st_size, p.stat().st_mtime_ns)
                  for p in Path(folder).rglob("*"))


def expect_raises(kind, fragment, call):
    """Call and require an exception of ``kind`` whose message has ``fragment``."""
    try:
        call()
    except kind as exc:
        assert fragment in str(exc), f"{kind.__name__} without {fragment!r}: {exc}"
        return exc
    raise AssertionError(f"expected {kind.__name__} containing {fragment!r}")


def have_ffmpeg():
    """True if imageio-ffmpeg is importable. Otherwise the skip is recorded."""
    try:
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        return False
    return True


# --- figures ---------------------------------------------------------------------

def test_figure_writes_four_files_and_a_record(tmp):
    root, written = make_run(tmp / "run", icosphere(MOON_RADIUS_KM))
    out = tmp / "out"
    out.mkdir()
    result = export.figure(root, "temperature", out / "fig.png", step=1)
    names = sorted(p.name for p in result.files)
    assert names == ["fig.caption.md", "fig.pdf", "fig.png", "fig.provenance.json"]
    assert all(p.is_file() and p.stat().st_size > 0 for p in result.files)
    assert (out / "fig.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (out / "fig.pdf").read_bytes()[:5] == b"%PDF-"

    record = json.loads((out / "fig.provenance.json").read_text())
    assert record == result.provenance
    assert record["call"]["function"] == "ptm.export.figure"
    assert record["call"]["step"] == 1 and record["call"]["stat"] is None
    assert record["inputs"] == [{
        "file": "temperature/temperature_0001.bin",
        "bytes": (root / "temperature" / "temperature_0001.bin").stat().st_size,
        "sha256": sha256(root / "temperature" / "temperature_0001.bin")}]
    for name in ("fig.png", "fig.pdf", "fig.caption.md"):
        assert record["outputs"][name] == sha256(out / name), name
    resolved = str(Path(root).resolve())
    assert record["run"]["path_sha256"] == hashlib.sha256(resolved.encode()).hexdigest()
    assert record["run"]["n_faces"] == 80 and record["run"]["n_steps"] == 3
    values = written[("temperature", 1)]
    assert record["rendered"]["limits"] == [float(values.min()), float(values.max())]
    assert record["rendered"]["limits_source"] == "data"
    assert record["rendered"]["view"] == "map"
    assert record["time"]["utc"] == "2031-09-09T00:15:00.125"

    caption = (out / "fig.caption.md").read_text()
    assert "Temperature (K) at 2031-09-09 00:15:00.125 UTC, output step 1 of 3" in caption
    assert "no interpolation" in caption and "50 K" in caption
    assert record["rendered"]["n_at_fill"] == 0
    assert record["inputs_context"]["time_steps.txt"] == sha256(root / "time_steps.txt")


def test_run_path_is_not_written(tmp):
    root, _ = make_run(tmp / "a_private_folder_name", icosphere(MOON_RADIUS_KM))
    out = tmp / "out"
    out.mkdir()
    result = export.figure(root, "direct_solar", out / "fig", stat="max")
    for path in result.files:
        data = path.read_bytes()
        assert b"a_private_folder_name" not in data, path.name
        assert str(tmp).encode() not in data, path.name


def test_statistic_figure(tmp):
    root, written = make_run(tmp / "run", icosphere(MOON_RADIUS_KM))
    result = export.figure(root, "temperature", tmp / "tmax", stat="max")
    record = result.provenance
    assert record["inputs"][0]["file"] == "statistics/temperature_max.bin"
    assert record["rendered"]["label"] == "Maximum Temperature"
    values = written[("temperature", "max")]
    assert record["rendered"]["limits"] == [float(values.min()), float(values.max())]
    caption = (tmp / "tmax.caption.md").read_text()
    assert "computed from the values the solve left, without a check: 0 K" in caption
    assert "or a streamed step was missing, 50 K where a CPU facet failed" in caption
    assert "200 K for a failed CPU column, and a NaN or infinite mean" in caption


def test_local_patch_is_drawn_in_plan_view(tmp):
    root, _ = make_run(tmp / "run", patch(MOON_RADIUS_KM * 1000.0), unit="meters")
    result = export.figure(root, "temperature", tmp / "plan", step=0)
    rendered = result.provenance["rendered"]
    assert rendered["view"] == "plan" and rendered["distance_unit"] == "m"
    assert rendered["mesh_length_unit_source"] == "provenance.txt"
    assert "Plan view" in (tmp / "plan.caption.md").read_text()
    # the same patch can be drawn as a map when that is asked for
    result = export.figure(root, "temperature", tmp / "map", step=0, view="map")
    assert result.provenance["rendered"]["view"] == "map"


def test_plan_axes_point_east_and_north(tmp):
    radius = MOON_RADIUS_KM * 1000.0
    vertices, faces = patch(radius, lat_deg=0.0, lon_deg=0.0, half_deg=0.01, n=3)
    root, _ = make_run(tmp / "run", (vertices, faces), unit="meters")
    geometry = runs.open(root).geometry()
    polygons, radius_deg, axes = export._plan_polygons(geometry, 1.0)
    assert axes == "east-north"
    xy = {}
    for f, tri in enumerate(geometry.faces):
        for k, v in enumerate(tri):
            xy[int(v)] = polygons[f, k]
    # Grid vertex 5 is at lat 0, lon +0.01 deg (east), vertex 7 at lat +0.01
    # deg, lon 0 (north). Vertex 4 is the center.
    step = radius * np.radians(0.01)
    assert np.allclose(xy[4], [0.0, 0.0], atol=1e-6)
    assert np.allclose(xy[5], [step, 0.0], rtol=1e-6, atol=1e-6), xy[5]
    assert np.allclose(xy[7], [0.0, step], rtol=1e-6, atol=1e-6), xy[7]
    # The radius is over facet centers, so it is inside the 0.0141 deg of
    # the corners
    assert 0.005 < radius_deg < 0.0141


def test_automatic_view_keeps_the_plan_limit(tmp):
    radius = MOON_RADIUS_KM * 1000.0
    root, _ = make_run(tmp / "run", patch(radius, half_deg=15.0, n=8), unit="meters")
    result = export.figure(root, "temperature", tmp / "auto", step=0)
    assert result.provenance["rendered"]["view"] == "map", \
        "a patch reaching past the plan limit is drawn as a map"
    expect_raises(ValueError, "Use view='map'",
                  lambda: export.figure(root, "temperature", tmp / "p", step=0,
                                        view="plan"))


def test_plan_axes_at_the_south_pole(tmp):
    radius = MOON_RADIUS_KM * 1000.0
    d = np.linspace(-300.0, 300.0, 4)
    x, y = np.meshgrid(d, d, indexing="ij")
    vertices = np.column_stack([x.ravel(), y.ravel(),
                                -np.sqrt(radius ** 2 - x.ravel() ** 2 - y.ravel() ** 2)])
    faces = []
    for i in range(3):
        for j in range(3):
            a, b, c, e = 4 * i + j, 4 * i + j + 1, 4 * (i + 1) + j, 4 * (i + 1) + j + 1
            faces += [(a, c, e), (a, e, b)]
    root, _ = make_run(tmp / "run", (vertices, np.array(faces, dtype=np.int32)),
                       unit="meters")
    geometry = runs.open(root).geometry()
    polygons, _, axes = export._plan_polygons(geometry, 1.0)
    assert axes == "polar-south"
    corner = {int(v): polygons[f, k] for f, tri in enumerate(geometry.faces)
              for k, v in enumerate(tri)}
    # Vertex 15 is at mesh (+300, +300), vertex 3 at (-300, +300).
    assert corner[15][0] > 0 and corner[3][0] < 0, "first axis is mesh +x"
    assert corner[15][1] < 0 and corner[3][1] < 0, "second axis is mesh -y at the south pole"
    result = export.figure(root, "temperature", tmp / "pole", step=0)
    assert result.provenance["rendered"]["plan_axes"] == "polar-south"
    caption = (tmp / "pole.caption.md").read_text()
    assert "toward longitude 0" in caption and "toward longitude 90 W" in caption


def test_plan_view_of_a_whole_body_is_refused(tmp):
    root, _ = make_run(tmp / "run", icosphere(MOON_RADIUS_KM))
    expect_raises(ValueError, "Use view='map'",
                  lambda: export.figure(root, "temperature", tmp / "x", step=0,
                                        view="plan"))
    assert not list(tmp.glob("x.*"))


def uncovered_pixels(root):
    """White pixels inside the axes of a map of a constant field."""
    run = runs.open(root)
    constant = np.full(run.n_faces, 100.0, dtype=np.float32)
    scene = export._scene(run, "map", None, "K", "T (K)", 50.0, 150.0, constant,
                          4.0, constant)
    scene.fig.set_dpi(100)
    scene.fig.canvas.draw()
    rgb = np.asarray(scene.fig.canvas.buffer_rgba())[:, :, :3]
    box = scene.ax.get_window_extent()
    height = rgb.shape[0]
    rows = slice(int(height - box.y1) + 2, int(height - box.y0) - 2)
    cols = slice(int(box.x0) + 2, int(box.x1) - 2)
    inside = rgb[rows, cols].reshape(-1, 3)
    assert inside.size
    return int(np.all(inside >= 250, axis=1).sum())


def test_map_polygons_cover_the_map(tmp):
    vertices, faces = octasphere(MOON_RADIUS_KM)
    root, _ = make_run(tmp / "run", (vertices, faces), fields=("temperature",))
    run = runs.open(root)
    polygons, facet = export._map_polygons(run.geometry())
    assert polygons[:, :, 1].min() == -90.0 and polygons[:, :, 1].max() == 90.0
    assert len(facet) > run.n_faces, "facets on the 180 deg meridian are drawn twice"
    assert uncovered_pixels(root) == 0


def test_pole_inside_a_facet_is_covered(tmp):
    vertices, faces = icosphere(MOON_RADIUS_KM)
    vertices, faces = subdivided(vertices / MOON_RADIUS_KM, faces, 1, MOON_RADIUS_KM)
    # Tilt by 0.3 deg about x so that no vertex lies on either pole.
    c, s = np.cos(np.radians(0.3)), np.sin(np.radians(0.3))
    vertices = vertices @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).T
    horizontal = np.hypot(vertices[:, 0], vertices[:, 1])
    assert horizontal.min() > 1.0, "the test needs no vertex on a pole"
    root, _ = make_run(tmp / "run", (vertices, faces), fields=("temperature",))
    assert uncovered_pixels(root) == 0
    # The pole now lies on an edge. A second tilt, about y, puts it strictly
    # inside a facet.
    c, s = np.cos(np.radians(0.2)), np.sin(np.radians(0.2))
    turned = vertices @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
    root, _ = make_run(tmp / "turned", (turned, faces), fields=("temperature",))
    polygons, _ = export._map_polygons(runs.open(root).geometry())
    widths = np.ptp(polygons[:, :, 0], axis=1)
    assert (widths >= 359.0).sum() >= 2, "a facet around each pole spans 360 deg"
    assert uncovered_pixels(root) == 0


def test_nonfinite_and_clipped_facets_are_counted(tmp):
    root, written = make_run(tmp / "run", icosphere(MOON_RADIUS_KM))
    values = written[("temperature", 2)].copy()
    values[[0, 1]] = np.nan
    values[5] = 50.0
    write_values(root / "temperature" / "temperature_0002.bin", values)
    finite = values[np.isfinite(values)]
    lo, hi = float(np.percentile(finite, 10)), float(np.percentile(finite, 90))
    result = export.figure(root, "temperature", tmp / "clip", step=2, limits=(lo, hi))
    rendered = result.provenance["rendered"]
    assert rendered["n_nonfinite"] == 2
    assert rendered["n_below_limits"] == int((finite < lo).sum()) > 0
    assert rendered["n_above_limits"] == int((finite > hi).sum()) > 0
    assert rendered["limits_source"] == "user"
    caption = (tmp / "clip.caption.md").read_text()
    assert "2 facets without a finite value are gray" in caption
    assert rendered["n_at_fill"] == 1
    assert "1 facet is at exactly 50 K" in caption
    assert f"{rendered['n_below_limits']} facets below" in caption


def test_refusals(tmp):
    root, _ = make_run(tmp / "run", icosphere(MOON_RADIUS_KM))
    export.figure(root, "temperature", tmp / "fig", step=0)
    expect_raises(FileExistsError, "overwrite=True",
                  lambda: export.figure(root, "temperature", tmp / "fig", step=0))
    export.figure(root, "temperature", tmp / "fig", step=0, overwrite=True)
    expect_raises(FileNotFoundError, "is not a folder",
                  lambda: export.figure(root, "temperature", tmp / "no" / "fig", step=0))
    expect_raises(ValueError, "either step or stat",
                  lambda: export.figure(root, "temperature", tmp / "a"))
    expect_raises(ValueError, "either step or stat",
                  lambda: export.figure(root, "temperature", tmp / "a", step=0, stat="max"))
    expect_raises(ValueError, "view must be one of",
                  lambda: export.figure(root, "temperature", tmp / "a", step=0, view="globe"))
    expect_raises(ValueError, "limits must be",
                  lambda: export.figure(root, "temperature", tmp / "a", step=0, limits=(5, 1)))
    expect_raises(ValueError, "stat must be one of",
                  lambda: export.figure(root, "temperature", tmp / "a", stat="median"))
    os.remove(root / "statistics" / "temperature_avg.bin")
    expect_raises(FileNotFoundError, "temperature_avg.bin",
                  lambda: export.figure(root, "temperature", tmp / "a", stat="avg"))
    expect_raises(KeyError, "no per-step field",
                  lambda: export.figure(root, "indirect_ir", tmp / "a", step=0))
    assert not list(tmp.glob("a.*")), "a refused call writes nothing"


def test_export_writes_nothing_in_the_run(tmp):
    root, _ = make_run(tmp / "run", icosphere(MOON_RADIUS_KM))
    before = snapshot(root)
    export.figure(root, "temperature", tmp / "f", step=0)
    export.figure(root, "temperature", tmp / "g", stat="min")
    if have_ffmpeg():
        export.animation(root, "temperature", [0, 1], tmp / "m", fps=4)
    assert snapshot(root) == before


# --- movies ----------------------------------------------------------------------

def test_missing_imageio_ffmpeg_is_refused(tmp):
    root, _ = make_run(tmp / "run", icosphere(MOON_RADIUS_KM))
    saved = sys.modules.get("imageio_ffmpeg")
    sys.modules["imageio_ffmpeg"] = None          # import now raises ImportError
    try:
        expect_raises(export.MissingDependencyError, "imageio-ffmpeg",
                      lambda: export.animation(root, "temperature", [0, 1], tmp / "m"))
    finally:
        if saved is None:
            del sys.modules["imageio_ffmpeg"]
        else:
            sys.modules["imageio_ffmpeg"] = saved
    assert not list(tmp.glob("m*")), "nothing is written without imageio-ffmpeg"


def test_movie_has_one_frame_per_step(tmp):
    if not have_ffmpeg():
        SKIPPED.append("test_movie_has_one_frame_per_step: imageio-ffmpeg is not installed")
        return
    import imageio_ffmpeg
    root, written = make_run(tmp / "run", icosphere(MOON_RADIUS_KM), n_steps=4)
    steps = [3, 0, 2, 1, 2]
    result = export.animation(root, "temperature", steps, tmp / "movie.mp4", fps=5)
    movie = tmp / "movie.mp4"
    assert sorted(p.name for p in result.files) == [
        "movie.caption.md", "movie.mp4", "movie.provenance.json"]
    assert not (tmp / "movie.partial.mp4").exists()
    n_frames, _ = imageio_ffmpeg.count_frames_and_secs(str(movie))
    assert n_frames == len(steps)
    record = result.provenance
    assert record["rendered"]["frames_counted"] == len(steps)
    assert record["call"]["steps"] == steps
    assert [r["file"] for r in record["inputs"]] == [
        f"temperature/temperature_{s:04d}.bin" for s in steps]
    assert record["outputs"]["movie.mp4"] == sha256(movie)
    every = np.concatenate([written[("temperature", s)] for s in steps])
    assert record["rendered"]["limits"] == [float(every.min()), float(every.max())]
    w, h = record["rendered"]["frame_pixels"]
    assert w % 2 == 0 and h % 2 == 0


def test_wrong_frame_count_is_refused(tmp):
    if not have_ffmpeg():
        SKIPPED.append("test_wrong_frame_count_is_refused: imageio-ffmpeg is not installed")
        return
    import imageio_ffmpeg

    class ShortCount:
        """imageio_ffmpeg with a frame counter that loses one frame."""

        def __getattr__(self, name):
            return getattr(imageio_ffmpeg, name)

        @staticmethod
        def count_frames_and_secs(path):
            n, secs = imageio_ffmpeg.count_frames_and_secs(path)
            return n - 1, secs

    root, _ = make_run(tmp / "run", icosphere(MOON_RADIUS_KM))
    original = export._imageio_ffmpeg
    export._imageio_ffmpeg = lambda: ShortCount()
    try:
        expect_raises(export.ExportError, "holds 2 frames, not the 3 steps",
                      lambda: export.animation(root, "temperature", [0, 1, 2], tmp / "m"))
    finally:
        export._imageio_ffmpeg = original
    assert (tmp / "m.partial.mp4").is_file()
    assert not (tmp / "m.mp4").exists() and not (tmp / "m.provenance.json").exists()



# --- the run's completion record ------------------------------------------------------

def _marker(root, code=0):
    """run_complete.txt as the engine writes it."""
    (Path(root) / "run_complete.txt").write_text(
        f"status=complete\nexit_code={code}\nengine=abc1234\n")


def test_completion_state_is_in_the_caption_and_record(tmp):
    import warnings
    root, _ = make_run(tmp / "old", icosphere(MOON_RADIUS_KM))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = export.figure(root, "temperature", tmp / "old_fig", step=1)
    done = result.provenance["run"]["completion"]
    assert done["state"] == "no record" and done["complete"] is False, done
    caption = (tmp / "old_fig.caption.md").read_text()
    assert ("Completion record: no completion record (the run predates it or did not "
            "finish).") in caption, caption
    assert "An engine without the completion record wrote 50 K, unmarked" in caption
    assert "200 K at every step for a failed CPU column" in caption

    root, _ = make_run(tmp / "done", icosphere(MOON_RADIUS_KM))
    _marker(root)
    result = export.figure(root, "temperature", tmp / "done_fig", step=1)
    done = result.provenance["run"]["completion"]
    assert done["state"] == "complete" and done["engines"] == ["abc1234"], done
    caption = (tmp / "done_fig.caption.md").read_text()
    assert "Completion record:" not in caption and "50 K, unmarked" not in caption
    assert ("The run records that it finished (engine abc1234). Engines built from the "
            "main branch since fc531c7 write no placeholder temperature; a build of "
            "209774d before that merge could.") in caption, caption
    result = export.figure(root, "temperature", tmp / "done_stat", stat="max")
    assert "The run records that it finished" in (tmp / "done_stat.caption.md").read_text()
    assert result.provenance["call"]["allow_incomplete"] is False


def test_run_that_did_not_finish_is_refused_unless_asked(tmp):
    import warnings
    from ptm import runs
    root, _ = make_run(tmp / "failed", icosphere(MOON_RADIUS_KM))
    _marker(root, code=1)
    # A path is refused by the reader, an opened run by the export
    expect_raises(runs.RunIncompleteError, "exit_code=1",
                  lambda: export.figure(root, "temperature", tmp / "a", step=0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = runs.open(root, allow_incomplete=True)
    exc = expect_raises(runs.RunIncompleteError, "allow_incomplete=True",
                        lambda: export.figure(run, "temperature", tmp / "b", step=0))
    assert "NOT complete" in str(exc)
    assert not list(tmp.glob("b.*")), "a refused figure wrote files"
    if have_ffmpeg():
        expect_raises(runs.RunIncompleteError, "allow_incomplete=True",
                      lambda: export.animation(run, "temperature", [0, 1], tmp / "m.mp4"))
        assert not list(tmp.glob("m.*"))
    result = export.figure(run, "temperature", tmp / "c", step=0, allow_incomplete=True)
    assert result.provenance["call"]["allow_incomplete"] is True
    assert export._marked_title("T", result.provenance["run"]["completion"]) == \
        "T (run NOT complete)"
    assert export._marked_title("", result.provenance["run"]["completion"]) == \
        "(run NOT complete)"
    assert export._marked_title("T", {"state": "no record"}) == "T"
    assert result.provenance["rendered"]["title"].endswith("(run NOT complete)")
    result = export.figure(run, "temperature", tmp / "e", step=0, title="",
                           allow_incomplete=True)
    assert result.provenance["rendered"]["title"] == "(run NOT complete)"
    assert result.provenance["run"]["completion"]["state"] == "not complete"
    caption = (tmp / "c.caption.md").read_text()
    assert "Completion record: NOT complete: run_complete.txt records" in caption, caption

    # A partial file: a write stopped part way, or the run is still writing
    root, _ = make_run(tmp / "writing", icosphere(MOON_RADIUS_KM))
    (root / "statistics" / "temperature_avg.bin.partial").write_bytes(b"x")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = runs.open(root)
    expect_raises(runs.RunIncompleteError, "interrupted write",
                  lambda: export.figure(run, "temperature", tmp / "d", step=0))

TESTS = [obj for name, obj in sorted(globals().items())
         if name.startswith("test_") and callable(obj)]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ptm_export_"))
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
    for line in SKIPPED:
        print(f"SKIP {line}. Install it with pip install imageio-ffmpeg to run "
              f"the movie checks.")
    total = len(TESTS)
    print(f"\n[test_export] {total - failures}/{total} passed"
          f"{f', {len(SKIPPED)} of them skipped their movie checks' if SKIPPED else ''}")
    if failures:
        print("[test_export] FAIL")
        return 1
    print("[test_export] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
