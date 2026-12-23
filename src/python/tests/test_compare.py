#!/usr/bin/env python3
"""ptm.compare against run folders written in a temporary directory.

No engine, no SPICE, no GPU, no network. Each test writes the files the engine
writes (``mesh.ply``, ``time_steps.txt`` and per-step frames of a uint32 count
followed by one float32 per facet, and ``statistics/*.bin`` in the same
format) and compares two such runs.

What is checked:

1. the difference is B - A in float64, equal bit for bit to the float64
   subtraction of the float32 values written, and its statistics are those
   of the finite facets;
2. a subtraction that rounds is reported as not exact;
3. non-finite values are counted per run and left out of the statistics,
   and a 50 K temperature is counted as a possible fill;
4. meshes that differ in facet count, vertex count, triangle numbering or a
   vertex position are refused with a message that says which;
5. an integer step is refused when the time axes differ, and an explicit
   pair of steps is accepted and its time offset recorded;
6. statistics files are compared, and a missing or malformed one, or one
   over different output times, is refused;
7. comparing writes nothing in either run folder.

Run directly (no pytest needed)::

    python3 src/python/tests/test_compare.py
"""

from __future__ import annotations

import os
import shutil
import struct
import sys
import tempfile
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

import numpy as np                                              # noqa: E402

from ptm import compare as cmp                                   # noqa: E402
from ptm import runs                                             # noqa: E402

MOON_RADIUS_KM = 1737.4
START_ET = 1.0e9 + 0.123456
CADENCE_S = 900.0


# --- writing run folders as the engine does ----------------------------------

def icosphere(radius, subdivide=True):
    """Icosahedron, subdivided once by default (42 vertices, 80 faces)."""
    phi = (1.0 + 5.0 ** 0.5) / 2.0
    verts = [(-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
             (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
             (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
             (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
             (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(v, dtype=float) / np.linalg.norm(v) for v in verts]
    if not subdivide:
        return np.array(verts) * radius, np.array(faces, dtype=np.int32)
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
    return np.array(verts) * radius, np.array(new_faces, dtype=np.int32)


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


def write_values(path, values, count=None):
    """A per-facet file: uint32 count (default the number of values), then float32."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype="<f4")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<I", values.size if count is None else count))
        handle.write(values.tobytes())


def write_times(path, ets):
    """``time_steps.txt`` as the engine writes it."""
    with open(path, "w") as handle:
        handle.write("# Time steps metadata\n"
                     "# Column 1: Ephemeris time, seconds past J2000 (TDB)\n"
                     "# Column 2: UTC time\n")
        for k, et in enumerate(ets):
            handle.write("%.6f\t2031-09-09T%02d:%02d:00.125\n"
                         % (et, int(et - START_ET) // 3600 % 24, k % 60))


def field_values(field, step, n_faces, salt):
    """Distinct float32 values for each (field, step, face), not round numbers."""
    rng = np.random.default_rng(zlib.crc32(f"{field}/{step}/{salt}".encode()))
    base = {"temperature": 250.0, "direct_solar": 600.0}.get(field, 10.0)
    return (base + 100.0 * rng.standard_normal(n_faces)).astype(np.float32)


def make_run(root, salt, n_steps=4, first_et=START_ET, mesh=None,
             fields=("temperature", "direct_solar"), stats=True):
    """A run folder. Returns the folder and ``{(field, step or stat): values}``."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    vertices, faces = mesh if mesh is not None else icosphere(MOON_RADIUS_KM)
    write_ply(root / "mesh.ply", vertices, faces)
    write_times(root / "time_steps.txt", first_et + CADENCE_S * np.arange(n_steps))
    written = {}
    for field in fields:
        for step in range(n_steps):
            values = field_values(field, step, len(faces), salt)
            write_values(root / field / f"{field}_{step:06d}.bin", values)
            written[(field, step)] = values
        if stats:
            for stat in ("avg", "max", "min"):
                values = field_values(field, stat, len(faces), salt)
                write_values(root / "statistics" / f"{field}_{stat}.bin", values)
                written[(field, stat)] = values
    return root, written


def same_bits(a, b):
    """True if two arrays of one dtype are equal bit for bit, NaN included."""
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return (a.dtype == b.dtype and a.shape == b.shape
            and a.tobytes() == b.tobytes())


def expect_raises(kind, fragment, call):
    """Call and require an exception of ``kind`` whose message has ``fragment``."""
    try:
        call()
    except kind as exc:
        assert fragment in str(exc), f"{kind.__name__} without {fragment!r}: {exc}"
        return exc
    raise AssertionError(f"expected {kind.__name__} containing {fragment!r}")


def snapshot(folder):
    """Names, sizes and modification times of every file under a folder."""
    return sorted((str(p.relative_to(folder)), p.stat().st_size, p.stat().st_mtime_ns)
                  for p in Path(folder).rglob("*"))


# --- difference and statistics -------------------------------------------------

def test_difference_is_b_minus_a_in_float64(tmp):
    root_a, wa = make_run(tmp / "a", salt="a")
    root_b, wb = make_run(tmp / "b", salt="b")
    diff = cmp.compare(root_a, root_b, "temperature", 2)
    a, b = wa[("temperature", 2)], wb[("temperature", 2)]
    assert diff.values.dtype == np.float64
    assert same_bits(diff.values, b.astype(np.float64) - a.astype(np.float64))
    assert not np.array_equal(diff.values, a.astype(np.float64) - b.astype(np.float64))
    assert same_bits(diff.a, a) and same_bits(diff.b, b)
    assert diff.exact, "temperature differences of float32 values are exact"
    assert diff.selection == "step 2" and diff.step_a == diff.step_b == 2
    assert diff.dt_seconds == 0.0 and diff.utc_a == diff.utc_b
    assert diff.label == "Temperature" and diff.units == "K"
    assert len(diff.mesh_sha256) == 64


def test_statistics_of_the_finite_facets(tmp):
    root_a, wa = make_run(tmp / "a", salt="a")
    root_b, wb = make_run(tmp / "b", salt="b")
    a, b = wa[("direct_solar", 1)].copy(), wb[("direct_solar", 1)].copy()
    a[3], b[5], b[7] = np.nan, np.inf, -np.inf
    write_values(root_a / "direct_solar" / "direct_solar_000001.bin", a)
    write_values(root_b / "direct_solar" / "direct_solar_000001.bin", b)
    diff = cmp.compare(runs.open(root_a), runs.open(root_b), "direct_solar", 1)
    d = b.astype(np.float64) - a.astype(np.float64)
    good = np.isfinite(d)
    areas = runs.open(root_a).geometry().areas
    s = diff.stats
    assert (s.n_faces, s.n_finite, s.n_nonfinite) == (80, 77, 3)
    assert (diff.n_nonfinite_a, diff.n_nonfinite_b) == (1, 2)
    assert s.mean == float(d[good].mean())
    assert s.median == float(np.median(d[good]))
    assert s.p5 == float(np.percentile(d[good], 5.0))
    assert s.p95 == float(np.percentile(d[good], 95.0))
    assert s.max_abs == float(np.abs(d[good]).max())
    assert (s.min, s.max) == (float(d[good].min()), float(d[good].max()))
    assert np.isclose(s.area_weighted_mean,
                      np.average(d[good], weights=areas[good]), rtol=1e-12, atol=0)
    assert not np.isclose(s.area_weighted_mean, s.mean, rtol=1e-9, atol=0), \
        "facet areas of the fixture differ, so the two means must differ"
    assert diff.n_at_fill_a is None, "a flux field has no fill count"


def test_rounded_subtraction_is_not_exact(tmp):
    root_a, wa = make_run(tmp / "a", salt="a")
    root_b, wb = make_run(tmp / "b", salt="b")
    a, b = wa[("direct_solar", 0)].copy(), wb[("direct_solar", 0)].copy()
    a[0], b[0] = np.float32(1.0e-30), np.float32(1.0e10)
    write_values(root_a / "direct_solar" / "direct_solar_000000.bin", a)
    write_values(root_b / "direct_solar" / "direct_solar_000000.bin", b)
    assert not cmp.compare(root_a, root_b, "direct_solar", 0).exact


def test_temperature_fill_is_counted(tmp):
    root_a, wa = make_run(tmp / "a", salt="a")
    root_b, _ = make_run(tmp / "b", salt="b")
    a = wa[("temperature", 0)].copy()
    a[[1, 2]] = cmp.TEMPERATURE_FILL_K
    a[3] = 0.0            # the engine keeps an exact 0 K as 0, not as a fill
    a[4] = np.nan         # frames never hold NaN, but a damaged file might
    write_values(root_a / "temperature" / "temperature_000000.bin", a)
    diff = cmp.compare(root_a, root_b, "temperature", 0)
    assert (diff.n_at_fill_a, diff.n_at_fill_b) == (2, 0)
    assert (diff.n_nonfinite_a, diff.stats.n_nonfinite) == (1, 1)
    assert diff.diff_label == "Difference in Temperature, B - A"


# --- meshes -------------------------------------------------------------------

def test_different_facet_count_is_refused(tmp):
    root_a, _ = make_run(tmp / "a", salt="a")
    root_b, _ = make_run(tmp / "b", salt="b",
                         mesh=icosphere(MOON_RADIUS_KM, subdivide=False))
    expect_raises(cmp.MeshMismatchError, "A has 80 facets and B has 20",
                  lambda: cmp.compare(root_a, root_b, "temperature", 0))


def test_moved_vertex_is_refused(tmp):
    vertices, faces = icosphere(MOON_RADIUS_KM)
    root_a, _ = make_run(tmp / "a", salt="a", mesh=(vertices, faces))
    moved = vertices.copy()
    moved[17, 2] += 1e-9
    root_b, _ = make_run(tmp / "b", salt="b", mesh=(moved, faces))
    expect_raises(cmp.MeshMismatchError, "1 of 42 vertices differ",
                  lambda: cmp.compare(root_a, root_b, "temperature", 0))


def test_renumbered_facets_are_refused(tmp):
    vertices, faces = icosphere(MOON_RADIUS_KM)
    root_a, _ = make_run(tmp / "a", salt="a", mesh=(vertices, faces))
    swapped = faces.copy()
    swapped[[4, 9]] = swapped[[9, 4]]
    root_b, _ = make_run(tmp / "b", salt="b", mesh=(vertices, swapped))
    expect_raises(cmp.MeshMismatchError, "for 2 of 80 facets, first facet 4",
                  lambda: cmp.compare(root_a, root_b, "temperature", 0))


def test_extra_vertex_is_refused(tmp):
    vertices, faces = icosphere(MOON_RADIUS_KM)
    root_a, _ = make_run(tmp / "a", salt="a", mesh=(vertices, faces))
    extra = np.vstack([vertices, vertices[:1]])
    root_b, _ = make_run(tmp / "b", salt="b", mesh=(extra, faces))
    expect_raises(cmp.MeshMismatchError, "A has 42 vertices and B has 43",
                  lambda: cmp.compare(root_a, root_b, "temperature", 0))


# --- time axes ------------------------------------------------------------------

def test_step_index_needs_equal_time_axes(tmp):
    root_a, wa = make_run(tmp / "a", salt="a")
    root_b, wb = make_run(tmp / "b", salt="b", first_et=START_ET + 1.0)
    expect_raises(cmp.TimeAxisMismatchError, "step 0 is",
                  lambda: cmp.compare(root_a, root_b, "temperature", 1))
    diff = cmp.compare(root_a, root_b, "temperature", (1, 3))
    assert diff.selection == "step 1 (A) vs step 3 (B)"
    assert (diff.step_a, diff.step_b) == (1, 3)
    assert diff.dt_seconds == 2 * CADENCE_S + 1.0
    expected = (wb[("temperature", 3)].astype(np.float64)
                - wa[("temperature", 1)].astype(np.float64))
    assert same_bits(diff.values, expected)


def test_different_step_counts_are_refused(tmp):
    root_a, _ = make_run(tmp / "a", salt="a", n_steps=4)
    root_b, _ = make_run(tmp / "b", salt="b", n_steps=5)
    expect_raises(cmp.TimeAxisMismatchError, "A has 4 output steps",
                  lambda: cmp.compare(root_a, root_b, "temperature", 0))
    expect_raises(cmp.TimeAxisMismatchError, "Statistics over different",
                  lambda: cmp.compare(root_a, root_b, "temperature", stat="max"))


# --- statistics files -------------------------------------------------------------

def test_statistics_files_are_compared(tmp):
    root_a, wa = make_run(tmp / "a", salt="a")
    root_b, wb = make_run(tmp / "b", salt="b")
    diff = cmp.compare(root_a, root_b, "temperature", stat="max")
    expected = (wb[("temperature", "max")].astype(np.float64)
                - wa[("temperature", "max")].astype(np.float64))
    assert same_bits(diff.values, expected)
    assert diff.label == "Maximum Temperature" and diff.units == "K"
    assert diff.diff_label == "Difference in Maximum Temperature, B - A"
    assert diff.stat == "max" and diff.step_a is None and diff.utc_a is None
    assert diff.n_at_fill_a is None and diff.n_at_fill_b is None, \
        "statistics are computed before the 50 K fill, so no fill count"


def test_malformed_statistics_are_refused(tmp):
    root_a, wa = make_run(tmp / "a", salt="a")
    root_b, _ = make_run(tmp / "b", salt="b")
    write_values(root_b / "statistics" / "temperature_min.bin",
                 wa[("temperature", "min")], count=79)
    expect_raises(runs.FrameFormatError, "count header 79",
                  lambda: cmp.compare(root_a, root_b, "temperature", stat="min"))
    os.remove(root_b / "statistics" / "temperature_avg.bin")
    expect_raises(FileNotFoundError, "temperature_avg.bin",
                  lambda: cmp.compare(root_a, root_b, "temperature", stat="avg"))


# --- arguments and side effects ----------------------------------------------------

def test_argument_errors(tmp):
    root_a, _ = make_run(tmp / "a", salt="a")
    root_b, _ = make_run(tmp / "b", salt="b")
    expect_raises(ValueError, "either step or stat",
                  lambda: cmp.compare(root_a, root_b, "temperature"))
    expect_raises(ValueError, "either step or stat",
                  lambda: cmp.compare(root_a, root_b, "temperature", 0, stat="max"))
    expect_raises(ValueError, "stat must be one of",
                  lambda: cmp.compare(root_a, root_b, "temperature", stat="median"))
    expect_raises(TypeError, "step must be an integer or a pair",
                  lambda: cmp.compare(root_a, root_b, "temperature", True))
    expect_raises(TypeError, "step must be an integer or a pair",
                  lambda: cmp.compare(root_a, root_b, "temperature", (1.5, 2)))
    expect_raises(TypeError, "step must be an integer or a pair",
                  lambda: cmp.compare(root_a, root_b, "temperature", (1, 2, 3)))
    expect_raises(KeyError, "no per-step field",
                  lambda: cmp.compare(root_a, root_b, "indirect_ir", 0))
    expect_raises(IndexError, "outside",
                  lambda: cmp.compare(root_a, root_b, "temperature", 9))


def test_compare_writes_nothing(tmp):
    root_a, _ = make_run(tmp / "a", salt="a")
    root_b, _ = make_run(tmp / "b", salt="b")
    before = (snapshot(root_a), snapshot(root_b))
    cmp.compare(root_a, root_b, "temperature", 0)
    cmp.compare(root_a, root_b, "temperature", stat="avg")
    assert (snapshot(root_a), snapshot(root_b)) == before


def test_a_run_against_itself_is_zero(tmp):
    root_a, _ = make_run(tmp / "a", salt="a")
    diff = cmp.compare(root_a, root_a, "direct_solar", 3)
    assert not np.any(diff.values) and diff.exact
    assert diff.stats.max_abs == 0.0


TESTS = [obj for name, obj in sorted(globals().items())
         if name.startswith("test_") and callable(obj)]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ptm_compare_"))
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
    print(f"\n[test_compare] {total - failures}/{total} passed")
    if failures:
        print("[test_compare] FAIL")
        return 1
    print("[test_compare] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
