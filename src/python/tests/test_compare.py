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
5. an integer step of A is compared with the step of B at the same output
   time, and refused, with the rules to choose from, when the runs share
   none; an explicit pair of steps is accepted and its time offset recorded;
6. statistics files are compared, and a missing or malformed one, or one
   over different output times, is refused;
7. comparing writes nothing in either run folder;
8. steps are paired by a stated rule (ptm.pairing): shared output times,
   explicit pairs, elapsed time, sub-solar longitude from body_positions.csv
   written as the engine writes it, or nearest epoch, each step at most
   once, the tolerance inclusive to the microsecond, and a run without what
   a rule needs is refused. Every difference records its pairing.

Run directly (no pytest needed)::

    python3 src/python/tests/test_compare.py
"""

from __future__ import annotations

import datetime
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
from ptm import pairing                                          # noqa: E402
from ptm import runs                                             # noqa: E402

MOON_RADIUS_KM = 1737.4
START_ET = 1.0e9 + 0.123456
CADENCE_S = 900.0
J2000 = datetime.datetime(2000, 1, 1, 11, 58, 55, 816000)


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


def utc_label(et):
    """A UTC label that is a function of ephemeris time, as the engine's is
    (J2000 plus ``et`` seconds to the millisecond; no leap seconds)."""
    when = J2000 + datetime.timedelta(seconds=float(et))
    return when.strftime("%Y-%m-%dT%H:%M:%S.") + "%03d" % (when.microsecond // 1000)


def write_times(path, ets):
    """``time_steps.txt`` as the engine writes it (``%.6f``, a tab, UTC)."""
    with open(path, "w") as handle:
        handle.write("# Time steps metadata\n"
                     "# Column 1: Ephemeris time, seconds past J2000 (TDB)\n"
                     "# Column 2: UTC time\n")
        for et in ets:
            handle.write("%.6f\t%s\n" % (et, utc_label(et)))


def field_values(field, step, n_faces, salt):
    """Distinct float32 values for each (field, step, face), not round numbers."""
    rng = np.random.default_rng(zlib.crc32(f"{field}/{step}/{salt}".encode()))
    base = {"temperature": 250.0, "direct_solar": 600.0}.get(field, 10.0)
    return (base + 100.0 * rng.standard_normal(n_faces)).astype(np.float32)


def make_run(root, salt, n_steps=4, first_et=START_ET, mesh=None,
             fields=("temperature", "direct_solar"), stats=True, ets=None):
    """A run folder. Returns the folder and ``{(field, step or stat): values}``.

    ``ets`` gives the ephemeris times; by default ``n_steps`` from
    ``first_et`` at ``CADENCE_S``.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    vertices, faces = mesh if mesh is not None else icosphere(MOON_RADIUS_KM)
    write_ply(root / "mesh.ply", vertices, faces)
    ets = (first_et + CADENCE_S * np.arange(n_steps) if ets is None
           else np.asarray(ets, dtype=np.float64))
    n_steps = ets.size
    write_times(root / "time_steps.txt", ets)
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

def test_step_index_needs_a_shared_time(tmp):
    root_a, wa = make_run(tmp / "a", salt="a")
    root_b, wb = make_run(tmp / "b", salt="b", first_et=START_ET + 1.0)
    exc = expect_raises(cmp.NoCommonTimesError, "share no output time",
                        lambda: cmp.compare(root_a, root_b, "temperature", 1))
    assert isinstance(exc, cmp.TimeAxisMismatchError)
    for rule in ("'step'", "'elapsed'", "'solar'", "'epoch'"):
        assert rule in str(exc), f"refusal does not offer {rule}: {exc}"
    diff = cmp.compare(root_a, root_b, "temperature", (1, 3))
    assert diff.selection == "step 1 (A) vs step 3 (B)"
    assert (diff.step_a, diff.step_b) == (1, 3)
    assert diff.dt_seconds == 2 * CADENCE_S + 1.0
    assert diff.pairing.rule == "step"
    assert diff.pairing.parameters == (("pairs", [(1, 3)]),)
    assert (diff.pair.step_a, diff.pair.step_b, diff.pair.offset) == (1, 3, 2 * CADENCE_S + 1.0)
    expected = (wb[("temperature", 3)].astype(np.float64)
                - wa[("temperature", 1)].astype(np.float64))
    assert same_bits(diff.values, expected)


def test_different_step_counts_pair_steps_not_statistics(tmp):
    root_a, wa = make_run(tmp / "a", salt="a", n_steps=4)
    root_b, wb = make_run(tmp / "b", salt="b", n_steps=5)
    diff = cmp.compare(root_a, root_b, "temperature", 3)
    assert (diff.step_a, diff.step_b, diff.dt_seconds) == (3, 3, 0.0)
    assert diff.pairing.rule == "shared" and diff.pairing.unpaired_b == (4,)
    expect_raises(cmp.TimeAxisMismatchError, "A has 4 output steps",
                  lambda: cmp.compare(root_a, root_b, "temperature", stat="max"))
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


# --- pairing rules ----------------------------------------------------------------

SOLAR_DAY_S = 8 * CADENCE_S          # synthetic body: 45 deg of longitude per step
SUN_KM = 1.496e8


def sun_vector(et, west=True, lat_deg=1.5, lon0_deg=10.0):
    """Sun vector [km] in the body-fixed frame, sub-solar longitude moving
    360 deg per SOLAR_DAY_S (westward by default) from ``lon0_deg`` at
    START_ET."""
    turn = 360.0 * (et - START_ET) / SOLAR_DAY_S
    lon = np.radians(lon0_deg - turn if west else lon0_deg + turn)
    lat = np.radians(lat_deg)
    return SUN_KM * np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                              np.sin(lat)])


def write_body_positions(root, ets, west=True, lat_deg=1.5, labels=None,
                         lon0_deg=10.0):
    """``body_positions.csv`` as ``exportBodyPositions`` writes it: the header,
    then the UTC label and six-significant-digit vectors (C++ default
    stream precision, ``%g``)."""
    rows = ["time,sun_x,sun_y,sun_z,primary_x,primary_y,primary_z"]
    for k, et in enumerate(ets):
        x, y, z = sun_vector(et, west, lat_deg, lon0_deg)
        label = utc_label(et) if labels is None else labels[k]
        rows.append(f"{label},{x:g},{y:g},{z:g},384400,0,0")
    (Path(root) / "body_positions.csv").write_text("\n".join(rows) + "\n")


def make_solar_run(root, salt, ets, **kwargs):
    root, written = make_run(root, salt, ets=ets, stats=False)
    write_body_positions(root, ets, **kwargs)
    return root, written


def steps_et(first_step, n, cadence=CADENCE_S, start=START_ET):
    return start + cadence * (first_step + np.arange(n))


def pair_tuples(result):
    return [(p.step_a, p.step_b) for p in result.pairs]


def test_shared_times_are_the_default(tmp):
    root_a, wa = make_run(tmp / "a", salt="a", ets=steps_et(0, 6))
    root_b, wb = make_run(tmp / "b", salt="b", ets=steps_et(2, 6))
    result = pairing.pair_steps(root_a, root_b)
    assert result.rule == "shared" and result.parameters == ()
    assert pair_tuples(result) == [(2, 0), (3, 1), (4, 2), (5, 3)]
    assert result.unpaired_a == (0, 1) and result.unpaired_b == (4, 5)
    assert all(p.offset == 0.0 and p.dt_seconds == 0.0 for p in result.pairs)
    assert result.pairs[0].time_a == result.pairs[0].time_b
    diff = cmp.compare(root_a, root_b, "temperature", 3)
    assert (diff.step_a, diff.step_b) == (3, 1) and diff.pairing == result
    assert diff.selection == "step 3 (A) vs step 1 (B)"
    expected = (wb[("temperature", 1)].astype(np.float64)
                - wa[("temperature", 3)].astype(np.float64))
    assert same_bits(diff.values, expected)
    expect_raises(cmp.TimeAxisMismatchError, "Step 0 of A is in no pair",
                  lambda: cmp.compare(root_a, root_b, "temperature", 0))


def test_shared_means_the_printed_microsecond(tmp):
    # One microsecond apart in the record: not shared.
    root_a, _ = make_run(tmp / "a", salt="a", ets=steps_et(0, 3))
    root_b, _ = make_run(tmp / "b", salt="b", ets=steps_et(0, 3) + 1e-6)
    expect_raises(pairing.NoCommonTimesError, "No pairing is guessed",
                  lambda: pairing.pair_steps(root_a, root_b))
    # Equal times with different UTC text: refused, not paired.
    root_c, _ = make_run(tmp / "c", salt="c", ets=steps_et(0, 3))
    lines = (root_c / "time_steps.txt").read_text().splitlines()
    lines[4] = lines[4][:-1] + ("1" if lines[4][-1] != "1" else "2")
    (root_c / "time_steps.txt").write_text("\n".join(lines) + "\n")
    expect_raises(pairing.PairingInputError, "leap-second",
                  lambda: pairing.pair_steps(root_a, root_c))


def test_equal_axes_record_all_pairs(tmp):
    root_a, _ = make_run(tmp / "a", salt="a")
    root_b, _ = make_run(tmp / "b", salt="b")
    diff = cmp.compare(root_a, root_b, "temperature", 2)
    assert diff.selection == "step 2" and diff.pairing.rule == "shared"
    assert pair_tuples(diff.pairing) == [(i, i) for i in range(4)]
    assert (diff.pair.step_a, diff.pair.step_b) == (2, 2)
    stat = cmp.compare(root_a, root_b, "temperature", stat="max")
    assert stat.pairing.rule == "shared" and stat.pair is None
    assert len(stat.pairing.pairs) == 4


def test_disjoint_consecutive_windows(tmp):
    root_a, wa = make_run(tmp / "a", salt="a", ets=steps_et(0, 5))
    root_b, wb = make_run(tmp / "b", salt="b", ets=steps_et(5, 5))
    expect_raises(pairing.NoCommonTimesError, "share no output time",
                  lambda: pairing.pair_steps(root_a, root_b))
    elapsed = pairing.pair_steps(root_a, root_b, "elapsed", tolerance_s=0.0)
    assert pair_tuples(elapsed) == [(i, i) for i in range(5)]
    assert all(p.offset == 0.0 and p.dt_seconds == 5 * CADENCE_S
               for p in elapsed.pairs)
    epoch = pairing.pair_steps(root_a, root_b, "epoch", max_offset_s=CADENCE_S)
    assert pair_tuples(epoch) == [(4, 0)] and epoch.pairs[0].offset == CADENCE_S
    assert epoch.unpaired_a == (0, 1, 2, 3) and epoch.unpaired_b == (1, 2, 3, 4)
    diff = cmp.compare(root_a, root_b, "temperature", 2, pairing=elapsed)
    assert (diff.step_a, diff.step_b) == (2, 2) and diff.pairing.rule == "elapsed"
    expected = (wb[("temperature", 2)].astype(np.float64)
                - wa[("temperature", 2)].astype(np.float64))
    assert same_bits(diff.values, expected)
    expect_raises(cmp.TimeAxisMismatchError, "Paired steps of A: 4",
                  lambda: cmp.compare(root_a, root_b, "temperature", 2,
                                      pairing=epoch))


def test_different_cadences_pair_each_step_once(tmp):
    root_a, _ = make_run(tmp / "a", salt="a", ets=steps_et(0, 9))           # 900 s
    root_b, _ = make_run(tmp / "b", salt="b", ets=steps_et(0, 5, 2 * CADENCE_S))
    shared = pairing.pair_steps(root_a, root_b)
    assert pair_tuples(shared) == [(2 * j, j) for j in range(5)]
    assert shared.unpaired_a == (1, 3, 5, 7)
    # B 300 s late: A 2j is 300 s from B j; A 2j+1 is nearer B j than B j+1,
    # but B j is nearer A 2j, so A 2j+1 stays unpaired (each step used once).
    root_c, _ = make_run(tmp / "c", salt="c",
                         ets=steps_et(0, 5, 2 * CADENCE_S) + 300.0)
    epoch = pairing.pair_steps(root_a, root_c, "epoch", max_offset_s=600.0)
    assert pair_tuples(epoch) == [(2 * j, j) for j in range(5)]
    assert {p.offset for p in epoch.pairs} == {300.0}
    elapsed = pairing.pair_steps(root_a, root_c, "elapsed", tolerance_s=0.0)
    assert pair_tuples(elapsed) == [(2 * j, j) for j in range(5)]


def test_tolerance_is_inclusive_to_the_microsecond(tmp):
    ets_a = START_ET + np.array([0.0, 900.0, 1800.0])
    gap = 899.999913                      # TDB - TT drift between two windows
    ets_b = ets_a[-1] + gap + np.array([0.0, 900.0])
    root_a, _ = make_run(tmp / "a", salt="a", ets=ets_a)
    root_b, _ = make_run(tmp / "b", salt="b", ets=ets_b)
    hit = pairing.pair_steps(root_a, root_b, "epoch", max_offset_s=gap)
    assert pair_tuples(hit) == [(2, 0)] and hit.pairs[0].offset == gap
    miss = pairing.pair_steps(root_a, root_b, "epoch", max_offset_s=gap - 1e-6)
    assert miss.pairs == () and miss.unpaired_a == (0, 1, 2)
    # Elapsed: B at 0, 600, 1200, 1800 s. A's 900 s is 300 s from both 600
    # and 1200: the tie goes to the lower step, and B 1200 stays unpaired.
    root_c, _ = make_run(tmp / "c", salt="c", ets=steps_et(0, 4, 600.0))
    tie = pairing.pair_steps(root_a, root_c, "elapsed", tolerance_s=300.0)
    assert pair_tuples(tie) == [(0, 0), (1, 1), (2, 3)], pair_tuples(tie)
    assert tie.unpaired_b == (2,)
    short = pairing.pair_steps(root_a, root_c, "elapsed", tolerance_s=299.999999)
    assert pair_tuples(short) == [(0, 0), (2, 3)]


def test_times_compare_exactly_in_every_epoch(tmp):
    # Six-decimal times parse to float64 values whose product with 1e6 is
    # up to ~0.1 us from the printed microsecond near 2017 (ET ~5.5e8 s) and
    # 2034 (ET ~1.1e9 s); the record must still compare exactly.
    rng = np.random.default_rng(7)
    for k, start in enumerate((5.38e8, 5.5e8, 5.63e8, 1.074e9, 1.1e9, 1.125e9,
                               -3.0e8)):
        fractions = rng.integers(0, 10 ** 6, size=12) / 1.0e6
        ets_a = np.floor(start) + 900.0 * np.arange(12) + fractions
        ets_b = np.concatenate([ets_a[6:], ets_a[-1] + 900.0 * np.arange(1, 5)])
        ets_c = ets_a[-1] + 899.999913 + 900.0 * np.arange(4)
        made = {}
        for name, ets in (("a", ets_a), ("b", ets_b), ("c", ets_c)):
            made[name], _ = make_run(tmp / f"{name}{k}", salt=name, ets=ets,
                                     stats=False, fields=("temperature",))
        shared = pairing.pair_steps(made["a"], made["b"])
        assert pair_tuples(shared) == [(6 + i, i) for i in range(6)], start
        rows = [(made[n] / "time_steps.txt").read_text().split()[-2] for n in "ac"]
        c_rows = (made["c"] / "time_steps.txt").read_text().split()
        gap_us = int(c_rows[c_rows.index(rows[1]) - 6].replace(".", "")) \
            - int(rows[0].replace(".", ""))            # C's step 0 minus A's step 11
        gap = gap_us / 1.0e6
        epoch = pairing.pair_steps(made["a"], made["c"], "epoch", max_offset_s=gap)
        assert pair_tuples(epoch) == [(11, 0)], (start, pair_tuples(epoch))
        assert epoch.pairs[0].dt_seconds == gap and epoch.pairs[0].offset == gap
        assert abs(gap - 899.999913) < 2e-6, gap
        tight = pairing.pair_steps(made["a"], made["c"], "epoch",
                                   max_offset_s=(gap_us - 1) / 1.0e6)
        assert tight.pairs == (), start


def test_parameter_errors(tmp):
    root_a, _ = make_run(tmp / "a", salt="a")
    root_b, _ = make_run(tmp / "b", salt="b", first_et=START_ET + 1.0)
    bad = [
        (dict(rule="nearest"), "rule must be one of"),
        (dict(rule="elapsed"), "needs tolerance_s"),
        (dict(rule="elapsed", tolerance_s=-1.0), ">= 0"),
        (dict(rule="elapsed", tolerance_s=float("nan")), "finite"),
        (dict(rule="elapsed", tolerance_s=True), "must be a number"),
        (dict(rule="elapsed", max_offset_s=10.0), "takes no max_offset_s"),
        (dict(rule="epoch", tolerance_s=10.0), "takes no tolerance_s"),
        (dict(rule="shared", tolerance_s=10.0), "takes no tolerance_s"),
        (dict(rule="step"), "needs pairs"),
        (dict(rule="step", pairs=[]), "at least one pair"),
        (dict(rule="step", pairs=[(0, 9)]), "outside B"),
        (dict(rule="step", pairs=[(0, 1.0)]), "integers"),
        (dict(rule="step", pairs=[(0, 1), (0, 2)]), "more than one pair"),
        (dict(rule="solar"), "exactly one of tolerance_deg"),
        (dict(rule="solar", tolerance_deg=1.0, tolerance_hours=1.0), "exactly one"),
        (dict(rule="solar", tolerance_deg=1e-4), "below what body_positions.csv"),
    ]
    for kwargs, fragment in bad:
        expect_raises(pairing.PairingInputError, fragment,
                      lambda: pairing.pair_steps(root_a, root_b, **kwargs))
    epoch = pairing.pair_steps(root_a, root_b, "epoch", max_offset_s=1.0)
    expect_raises(pairing.PairingInputError, "pair of steps or a statistic",
                  lambda: cmp.compare(root_a, root_b, "temperature", (0, 0),
                                      pairing=epoch))
    expect_raises(pairing.PairingInputError, "pair of steps or a statistic",
                  lambda: cmp.compare(root_a, root_b, "temperature", stat="max",
                                      pairing=epoch))
    root_c, _ = make_run(tmp / "c", salt="c", n_steps=5)
    expect_raises(pairing.PairingInputError, "made for runs of 4 and 4",
                  lambda: cmp.compare(root_a, root_c, "temperature", 0,
                                      pairing=epoch))
    root_d, _ = make_run(tmp / "d", salt="d", first_et=START_ET + 2.0)
    expect_raises(pairing.PairingInputError, "not the times of these runs",
                  lambda: cmp.compare(root_a, root_d, "temperature", 0,
                                      pairing=epoch))


def test_solar_pairs_equal_subsolar_longitude(tmp):
    # A: steps 0-5. B: steps 10-15, one solar day (8 steps) plus 2 later, so
    # B's steps 0-3 have the sub-solar longitude of A's steps 2-5.
    root_a, wa = make_solar_run(tmp / "a", "a", steps_et(0, 6))
    root_b, wb = make_solar_run(tmp / "b", "b", steps_et(10, 6), lat_deg=1.8)
    expect_raises(pairing.NoCommonTimesError, "share no output time",
                  lambda: pairing.pair_steps(root_a, root_b))
    result = pairing.pair_steps(root_a, root_b, "solar", tolerance_deg=0.01)
    assert pair_tuples(result) == [(2, 0), (3, 1), (4, 2), (5, 3)], pair_tuples(result)
    assert result.unpaired_b == (4, 5) and result.value_units == "deg"
    for p in result.pairs:
        assert abs(p.offset) < pairing.SOLAR_RESOLUTION_DEG, p.offset
        assert abs(p.subsolar_lat_offset_deg - 0.3) < 1e-3
        assert abs(p.sun_distance_ratio - 1.0) < 1e-5
        assert p.dt_seconds == SOLAR_DAY_S
    assert any("sub-solar latitude differs" in n for n in result.notes)
    hours = pairing.pair_steps(root_a, root_b, "solar", tolerance_hours=0.01 / 15)
    assert pair_tuples(hours) == pair_tuples(result)
    # Local solar time at 10 deg east: noon at A's step 0 (sub-solar 10 deg),
    # and 45 deg per step later = 3 local hours.
    lst = pairing.pair_steps(root_a, root_b, "solar", tolerance_deg=0.01,
                             reference_lon_deg=10.0)
    assert pair_tuples(lst) == pair_tuples(result) and lst.value_units == "local h"
    assert abs(lst.pairs[0].value_a - 18.0) < 1e-4, lst.pairs[0].value_a
    diff = cmp.compare(root_a, root_b, "temperature", 4, pairing=result)
    assert (diff.step_a, diff.step_b) == (4, 2) and diff.pairing.rule == "solar"
    expected = (wb[("temperature", 2)].astype(np.float64)
                - wa[("temperature", 4)].astype(np.float64))
    assert same_bits(diff.values, expected)


def test_solar_refuses_without_the_sun_record(tmp):
    root_a, _ = make_solar_run(tmp / "a", "a", steps_et(0, 6))
    root_b, _ = make_run(tmp / "b", salt="b", ets=steps_et(10, 6))
    expect_raises(pairing.PairingInputError, "body_positions.csv does not exist",
                  lambda: pairing.pair_steps(root_a, root_b, "solar",
                                             tolerance_deg=1.0))
    write_body_positions(root_b, steps_et(10, 5))
    expect_raises(pairing.PairingInputError, "has 5 rows",
                  lambda: pairing.pair_steps(root_a, root_b, "solar",
                                             tolerance_deg=1.0))
    labels = [utc_label(et) for et in steps_et(10, 6)]
    labels[3] = labels[2]
    write_body_positions(root_b, steps_et(10, 6), labels=labels)
    expect_raises(pairing.PairingInputError, "do not belong together",
                  lambda: pairing.pair_steps(root_a, root_b, "solar",
                                             tolerance_deg=1.0))
    write_body_positions(root_b, steps_et(10, 6))
    text = (root_b / "body_positions.csv").read_text().splitlines()
    parts = text[3].split(",")
    text[3] = ",".join([parts[0], "0", "0", "0"] + parts[4:])
    (root_b / "body_positions.csv").write_text("\n".join(text) + "\n")
    expect_raises(pairing.PairingInputError, "has no solar time",
                  lambda: pairing.pair_steps(root_a, root_b, "solar",
                                             tolerance_deg=1.0))
    write_body_positions(root_b, steps_et(10, 6))
    (root_a / "provenance.txt").write_text("ephemeris_target=MOON\n")
    (root_b / "provenance.txt").write_text("ephemeris_target=EUROPA\n")
    expect_raises(pairing.PairingInputError, "not comparable",
                  lambda: pairing.pair_steps(root_a, root_b, "solar",
                                             tolerance_deg=1.0))
    (root_b / "provenance.txt").write_text("ephemeris_target=MOON\n")
    ok = pairing.pair_steps(root_a, root_b, "solar", tolerance_deg=1.0)
    assert any("ephemeris_mode is not recorded" in n for n in ok.notes)


def test_solar_offset_wraps_at_180_deg(tmp):
    # A's only step has the Sun at 179.996 deg east, B's at -179.998 deg:
    # 0.006 deg apart across the 180 deg meridian, not 359.994.
    root_a, _ = make_solar_run(tmp / "a", "a", steps_et(0, 1), lon0_deg=179.996)
    root_b, _ = make_solar_run(tmp / "b", "b", steps_et(3, 1),
                               lon0_deg=-179.998 + 3 * 45.0)
    result = pairing.pair_steps(root_a, root_b, "solar", tolerance_deg=0.01)
    assert pair_tuples(result) == [(0, 0)], result.description
    assert abs(result.pairs[0].offset - 0.006) < pairing.SOLAR_RESOLUTION_DEG
    (root_a / "provenance.txt").write_text(
        "ephemeris_target=MOON\nephemeris_mode=spice\n"
        "ephemeris_keplerian_fallback_epochs=3\n")
    (root_b / "provenance.txt").write_text(
        "ephemeris_target=MOON\nephemeris_mode=spice\n"
        "ephemeris_keplerian_fallback_epochs=0\n")
    noted = pairing.pair_steps(root_a, root_b, "solar", tolerance_deg=0.01)
    assert any("3 Sun vectors of A came from the Keplerian fallback" in n
               for n in noted.notes), noted.notes
    assert not any("not recorded" in n for n in noted.notes), noted.notes


def test_solar_reports_other_days_and_the_primary(tmp):
    # B spans two solar days: A's step matches B's steps 2 and 10.
    root_a, _ = make_solar_run(tmp / "a", "a", steps_et(2, 1))
    root_b, _ = make_solar_run(tmp / "b", "b", steps_et(16, 16))
    result = pairing.pair_steps(root_a, root_b, "solar", tolerance_deg=0.01)
    assert len(result.pairs) == 1 and result.pairs[0].step_b in (2, 10)
    assert result.pairs[0].other_day_matches == 1, result.pairs[0]
    assert any("another solar day" in n for n in result.notes), result.notes
    assert result.pairs[0].primary_direction_offset_deg == 0.0
    single = pairing.pair_steps(root_a, root_b, "solar", tolerance_deg=0.01)
    assert single == result
    # One day only: no other-day match, no note.
    root_c, _ = make_solar_run(tmp / "c", "c", steps_et(16, 8))
    one_day = pairing.pair_steps(root_a, root_c, "solar", tolerance_deg=0.01)
    assert one_day.pairs[0].other_day_matches == 0
    assert not any("another solar day" in n for n in one_day.notes)
    # The primary 90 deg away in B; none recorded (zeros) in a heliocentric run.
    lines = (root_c / "body_positions.csv").read_text().splitlines()
    lines[1:] = [",".join(r.split(",")[:4] + ["0", "384400", "0"]) for r in lines[1:]]
    (root_c / "body_positions.csv").write_text("\n".join(lines) + "\n")
    moved = pairing.pair_steps(root_a, root_c, "solar", tolerance_deg=0.01)
    assert abs(moved.pairs[0].primary_direction_offset_deg - 90.0) < 1e-9
    assert any("primary's direction by up to 90" in n for n in moved.notes), moved.notes
    lines[1:] = [",".join(r.split(",")[:4] + ["0", "0", "0"]) for r in lines[1:]]
    (root_c / "body_positions.csv").write_text("\n".join(lines) + "\n")
    none = pairing.pair_steps(root_a, root_c, "solar", tolerance_deg=0.01)
    assert none.pairs[0].primary_direction_offset_deg is None
    assert any("no primary direction is recorded" in n for n in none.notes)


def test_generic_bodies_need_the_same_spin_state(tmp):
    root_a, _ = make_solar_run(tmp / "a", "a", steps_et(0, 6))
    root_b, _ = make_solar_run(tmp / "b", "b", steps_et(10, 6))
    prov = ("body=Bennu\ngeneric_body=true\nephemeris_mode=keplerian\n"
            "command_line=ptm_thermal_sim --config c.yaml{}\n")
    spin = ("generic_body:\n  name: Bennu\n  spin:\n    period_hours: {}\n"
            "    pole_ra_deg: 85.0\n")
    (root_a / "provenance.txt").write_text(prov.format(""))
    (root_b / "provenance.txt").write_text(prov.format(""))
    expect_raises(pairing.PairingInputError, "no config_used.yaml",
                  lambda: pairing.pair_steps(root_a, root_b, "solar",
                                             tolerance_deg=0.01))
    (root_a / "config_used.yaml").write_text(spin.format(4.296))
    (root_b / "config_used.yaml").write_text(spin.format(4.296))
    same = pairing.pair_steps(root_a, root_b, "solar", tolerance_deg=0.01)
    assert len(same.pairs) == 4
    (root_b / "config_used.yaml").write_text(spin.format(4.3))
    expect_raises(pairing.PairingInputError, "spin states differ",
                  lambda: pairing.pair_steps(root_a, root_b, "solar",
                                             tolerance_deg=0.01))
    (root_b / "config_used.yaml").write_text(spin.format(4.296))
    (root_b / "provenance.txt").write_text(prov.format(" --spin-period 4.4"))
    expect_raises(pairing.PairingInputError, "spin states differ",
                  lambda: pairing.pair_steps(root_a, root_b, "solar",
                                             tolerance_deg=0.01))
    (root_b / "provenance.txt").write_text(prov.format("").replace("Bennu", "Ryugu", 1))
    expect_raises(pairing.PairingInputError, "body=Bennu for A and body=Ryugu",
                  lambda: pairing.pair_steps(root_a, root_b, "solar",
                                             tolerance_deg=0.01))


def test_local_time_needs_a_westward_sun(tmp):
    root_a, _ = make_solar_run(tmp / "a", "a", steps_et(0, 6), west=False)
    root_b, _ = make_solar_run(tmp / "b", "b", steps_et(10, 6), west=False)
    result = pairing.pair_steps(root_a, root_b, "solar", tolerance_deg=0.01)
    assert pair_tuples(result) == [(2, 0), (3, 1), (4, 2), (5, 3)]
    expect_raises(pairing.PairingInputError, "the Sun moves east",
                  lambda: pairing.pair_steps(root_a, root_b, "solar",
                                             tolerance_deg=0.01,
                                             reference_lon_deg=0.0))


def test_solar_reads_every_chunk(tmp):
    root_a, _ = make_solar_run(tmp / "a", "a", steps_et(0, 6))
    parent = tmp / "b"
    make_solar_run(parent / "chunk_000", "b0", steps_et(10, 3))
    make_solar_run(parent / "chunk_001", "b1", steps_et(13, 3))
    os.remove(parent / "chunk_001" / "mesh.ply")
    run_b = runs.open(parent)
    assert run_b.layout == "chunked"
    result = pairing.pair_steps(root_a, run_b, "solar", tolerance_deg=0.01)
    assert pair_tuples(result) == [(2, 0), (3, 1), (4, 2), (5, 3)]
    os.remove(parent / "chunk_001" / "body_positions.csv")
    expect_raises(pairing.PairingInputError, "chunk_001",
                  lambda: pairing.pair_steps(root_a, run_b, "solar",
                                             tolerance_deg=0.01))


def test_pairing_record_reproduces(tmp):
    import json
    root_a, _ = make_solar_run(tmp / "a", "a", steps_et(0, 6))
    root_b, _ = make_solar_run(tmp / "b", "b", steps_et(10, 6))
    for made in (pairing.pair_steps(root_a, root_b, "elapsed", tolerance_s=60.0),
                 pairing.pair_steps(root_a, root_b, "epoch", max_offset_s=7200.0),
                 pairing.pair_steps(root_a, root_b, "step", pairs=[(1, 2), (0, 5)]),
                 pairing.pair_steps(root_a, root_b, "solar", tolerance_deg=0.5,
                                    reference_lon_deg=-30.0)):
        record = json.loads(json.dumps(made.as_dict()))
        assert record["rule"] == made.rule and record["call"] == made.call
        assert len(record["pairs"]) == len(made.pairs)
        for key in ("step_a", "step_b", "time_a", "time_b", "offset"):
            assert key in record["pairs"][0]
        again = eval(made.call, {"ptm": sys.modules["ptm"],
                                 "run_a": runs.open(root_a),
                                 "run_b": runs.open(root_b)})
        assert again == made, made.call
        assert made.rule in made.description


def test_pairing_writes_nothing(tmp):
    root_a, _ = make_solar_run(tmp / "a", "a", steps_et(0, 6))
    root_b, _ = make_solar_run(tmp / "b", "b", steps_et(10, 6))
    before = (snapshot(root_a), snapshot(root_b))
    for rule, kw in (("elapsed", dict(tolerance_s=0.0)),
                     ("epoch", dict(max_offset_s=1.0)),
                     ("solar", dict(tolerance_deg=1.0))):
        pairing.pair_steps(root_a, root_b, rule, **kw)
    assert (snapshot(root_a), snapshot(root_b)) == before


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
