#!/usr/bin/env python3
"""ptm.runs against run folders written in a temporary directory.

No engine, no SPICE, no GPU, no network. Each test writes the files the engine
writes (``mesh.ply``, ``time_steps.txt``, ``metadata.txt`` and per-step frames
of a uint32 count followed by one float32 per facet) and reads them back
through :func:`ptm.runs.open`.

What is checked:

1. a single run and a two-chunk run open, with steps numbered on across
   chunks, times kept as written, and the mesh read as stored;
2. frame values are the float32 values written, bit for bit, through a
   read-only memory map, and opening a run reads no frame;
3. fields carry the labels and units of the ptm.results catalog, and a field
   written at some steps only says which;
4. the uint16 quantization is labeled as such and recovers each value to
   within half a code step;
5. a wrong count header, a short file, a missing frame, a frame beyond the
   time axis, a gap in the chunks, chunks with different meshes, and folders
   that are not runs all raise an error naming the problem;
6. Run.record() reads the engine identity from provenance.txt, the
   configuration against the engine defaults, and the route from log lines
   in the formats the engine prints, uses a log only when its [provenance]
   line ties it to a folder of the run, and reports what is not recorded as
   unknown.

Run directly (no pytest needed)::

    python3 src/python/tests/test_runs.py
"""

from __future__ import annotations

import hashlib
import shutil
import struct
import sys
import tempfile
import warnings
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

import numpy as np                                              # noqa: E402

from ptm import run_record                                      # noqa: E402
from ptm import runs                                            # noqa: E402

try:
    import pytest

    @pytest.fixture
    def tmp(tmp_path):
        """A fresh folder per test, so the tests also run under pytest."""
        return tmp_path
except ImportError:
    pass

try:
    import yaml                                                 # noqa: F401
    HAVE_YAML = True
except ImportError:
    HAVE_YAML = False

MOON_RADIUS_KM = 1737.4
# Synthetic first output time [s past J2000], with a fraction so that the
# six printed decimals are exercised.
START_ET = 1.0e9 + 0.123456
CADENCE_S = 900.0


# --- writing run folders as the engine does ----------------------------------

def _icosphere(radius):
    """Icosahedron subdivided once and scaled to ``radius``: 42 vertices, 80 faces."""
    phi = (1.0 + 5.0 ** 0.5) / 2.0
    verts = [(-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
             (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
             (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
             (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
             (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(v, dtype=float) / np.linalg.norm(v) for v in verts]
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
    a uchar 3, three int32 indices and float32 latitude and longitude [deg]."""
    centers = vertices[faces].mean(axis=1)
    radius = np.linalg.norm(centers, axis=1)
    lat = np.degrees(np.arcsin(centers[:, 2] / radius))
    lon = np.degrees(np.arctan2(centers[:, 1], centers[:, 0]))
    with open(path, "wb") as handle:
        handle.write(
            b"ply\nformat binary_little_endian 1.0\n"
            b"element vertex %d\n"
            b"property double x\nproperty double y\nproperty double z\n"
            b"property double nx\nproperty double ny\nproperty double nz\n"
            b"element face %d\n"
            b"property list uchar int vertex_indices\n"
            b"property float latitude\nproperty float longitude\n"
            b"end_header\n" % (len(vertices), len(faces)))
        block = np.zeros((len(vertices), 6), dtype="<f8")
        block[:, :3] = vertices
        handle.write(block.tobytes())
        for i, (a, b, c) in enumerate(faces):
            handle.write(struct.pack("<B3iff", 3, a, b, c, lat[i], lon[i]))


def write_frame(path, values, count=None):
    """A frame file: uint32 count (default the number of values), then float32."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype="<f4")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<I", values.size if count is None else count))
        handle.write(values.tobytes())


def utc_label(et):
    """A UTC-like label with milliseconds, distinct per step.

    The reader keeps the label as text, so it need not match ``et``.
    """
    seconds = et - START_ET
    return "%04d-%02d-%02dT%02d:%02d:%06.3f" % (
        2031, 9, 9, int(seconds // 3600), int(seconds % 3600 // 60),
        seconds % 60 + 0.125)


def write_times(path, ets):
    """``time_steps.txt`` as the engine writes it."""
    with open(path, "w") as handle:
        handle.write("# Time steps metadata\n"
                     "# Column 1: Ephemeris time, seconds past J2000 (TDB)\n"
                     "# Column 2: UTC time\n")
        for et in ets:
            handle.write("%.6f\t%s\n" % (et, utc_label(et)))


def field_values(field, step, n_faces, salt=0.0):
    """Distinct float32 values for each (field, step, face), not round numbers.

    ``salt`` (the first time of the folder) makes chunks differ at equal
    local steps, so a frame read from the wrong chunk is detected."""
    rng = np.random.default_rng(zlib.crc32(f"{field}/{step}/{salt!r}".encode()))
    base = {"temperature": 250.0, "direct_solar": 600.0}.get(field, 10.0)
    return (base + 100.0 * rng.standard_normal(n_faces)).astype(np.float32)


def make_single(root, n_steps=6, fields=("temperature", "direct_solar"),
                first_et=START_ET, mesh=True, metadata=True, steps_of=None):
    """A run folder. ``steps_of`` maps a field to the steps it is written at."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    vertices, faces = _icosphere(MOON_RADIUS_KM)
    if mesh:
        write_ply(root / "mesh.ply", vertices, faces)
    ets = first_et + CADENCE_S * np.arange(n_steps)
    write_times(root / "time_steps.txt", ets)
    if metadata:
        (root / "metadata.txt").write_text(
            f"faces={len(faces)}\ntime_steps={n_steps}\nis_custom_mesh=false\n")
    expected = {}
    for field in fields:
        steps = (steps_of or {}).get(field, range(n_steps))
        for step in steps:
            values = field_values(field, step, len(faces), salt=first_et)
            write_frame(root / field / f"{field}_{step:06d}.bin", values)
            expected[(field, step)] = values
    return root, vertices, faces, ets, expected


def make_chunked(root, chunk_steps=(4, 3), fields=("temperature",)):
    """A chunked run as the chunked runner leaves it: the mesh in chunk_000 and
    in the parent, none in later chunks, and the joined time_steps.txt in the
    parent."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    expected, all_ets, first = {}, [], 0
    et0 = START_ET
    for k, n in enumerate(chunk_steps):
        chunk, vertices, faces, ets, values = make_single(
            root / f"chunk_{k:03d}", n_steps=n, fields=fields, first_et=et0,
            mesh=(k == 0), metadata=False)
        for (field, step), v in values.items():
            expected[(field, first + step)] = v
        all_ets.extend(ets)
        first += n
        et0 = ets[-1] + CADENCE_S
    shutil.copyfile(root / "chunk_000" / "mesh.ply", root / "mesh.ply")
    write_times(root / "time_steps.txt", all_ets)
    return root, vertices, faces, np.array(all_ets), expected


def same_bits(a, b):
    """True if two float32 arrays are equal bit for bit, NaN included."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def expect_raises(kind, fragment, call):
    """Call and require an exception of ``kind`` whose message has ``fragment``."""
    try:
        call()
    except kind as exc:
        assert fragment in str(exc), f"{kind.__name__} without {fragment!r}: {exc}"
        return exc
    raise AssertionError(f"expected {kind.__name__} containing {fragment!r}")


# --- single run ---------------------------------------------------------------

def test_single_run_opens_with_counts_and_times(tmp):
    root, _, faces, ets, _ = make_single(tmp / "single")
    run = runs.open(root)
    assert run.layout == "single" and len(run.segments) == 1
    assert run.n_faces == len(faces) == 80
    assert run.n_steps == 6
    times = run.times()
    assert np.array_equal(times.et, np.array([float("%.6f" % e) for e in ets]))
    assert times.utc == tuple(utc_label(e) for e in ets)
    assert times.utc[1].endswith(".125"), "UTC must keep its milliseconds"
    assert np.allclose(times.elapsed_hours, np.arange(6) * CADENCE_S / 3600.0,
                       rtol=0, atol=1e-12)


def test_frames_are_the_written_float32_bits(tmp):
    root, _, _, _, expected = make_single(tmp / "bits")
    run = runs.open(root)
    for (field, step), values in expected.items():
        frame = run.frame(field, step)
        assert isinstance(frame, np.memmap), "frame must be a memory map"
        assert frame.dtype == np.dtype("<f4") and frame.shape == (run.n_faces,)
        assert not frame.flags.writeable, "frame must be read-only"
        assert same_bits(frame, values), f"{field} step {step} differs"


def test_opening_reads_no_frame(tmp):
    root, _, _, _, _ = make_single(tmp / "lazy")
    bad = root / "temperature" / "temperature_000003.bin"
    write_frame(bad, np.zeros(5, dtype=np.float32))
    run = runs.open(root)
    assert run.frame("temperature", 2) is not None
    expect_raises(runs.FrameFormatError, "count header 5",
                  lambda: run.frame("temperature", 3))


def test_fields_carry_catalog_labels_and_units(tmp):
    root, _, _, _, _ = make_single(
        tmp / "catalog",
        fields=("temperature", "direct_solar", "indirect_ir",
                "temperature_z0p050m", "mystery"))
    run = runs.open(root)
    specs = {s.name: s for s in run.fields()}
    assert [s.name for s in run.fields()][:3] == ["direct_solar", "indirect_ir",
                                                  "temperature"]
    assert (specs["temperature"].label, specs["temperature"].units) == ("Temperature", "K")
    assert (specs["direct_solar"].label, specs["direct_solar"].units) == ("Direct Solar", "W/m^2")
    assert specs["indirect_ir"].units == "W/m^2"
    depth = specs["temperature_z0p050m"]
    assert (depth.units, depth.depth_m) == ("K", 0.05) and "0.05 m" in depth.label
    assert specs["temperature"].depth_m is None
    assert specs["mystery"].units is None, "an unknown field must not get units"
    assert specs["direct_solar"].flux == "incident"
    assert specs["indirect_ir"].flux == "absorbed"
    assert specs["temperature"].flux is None and specs["mystery"].flux is None
    assert all(s.complete and s.steps == tuple(range(6)) for s in specs.values())


def test_sparse_field_lists_its_steps_and_raises_on_the_others(tmp):
    root, _, _, _, expected = make_single(
        tmp / "sparse", n_steps=8, steps_of={"direct_solar": [1, 5]})
    run = runs.open(root)
    spec = run.field("direct_solar")
    assert spec.steps == (1, 5) and not spec.complete and spec.n_steps == 8
    assert run.field("temperature").complete
    expect_raises(runs.FrameNotWrittenError, "no frame at step 2",
                  lambda: run.frame("direct_solar", 2))
    expect_raises(runs.FrameNotWrittenError, "6 of the 8",
                  lambda: run.series("direct_solar", 3))
    got = run.series("direct_solar", 3, steps=spec.steps)
    assert same_bits(got, [expected[("direct_solar", s)][3] for s in (1, 5)])
    expect_raises(KeyError, "no per-step field", lambda: run.frame("albedo", 0))


def test_series_gathers_exact_values(tmp):
    root, _, _, _, expected = make_single(tmp / "series")
    run = runs.open(root)
    one = run.series("temperature", 17)
    assert one.shape == (6,) and one.dtype == np.float32
    assert same_bits(one, [expected[("temperature", s)][17] for s in range(6)])
    several = run.series("temperature", [0, 79, 17], steps=[5, 0])
    assert several.shape == (2, 3)
    for row, step in enumerate([5, 0]):
        assert same_bits(several[row], expected[("temperature", step)][[0, 79, 17]])
    many = np.arange(79, 9, -1)
    block = run.series("temperature", many, steps=[2, 4])
    assert block.shape == (2, 70), "more facets than the seek-and-read limit"
    for row, step in enumerate([2, 4]):
        assert same_bits(block[row], expected[("temperature", step)][many])
    expect_raises(IndexError, "face index", lambda: run.series("temperature", 80))
    expect_raises(IndexError, "step 6", lambda: run.series("temperature", 0, steps=[6]))
    expect_raises(TypeError, "integer", lambda: run.series("temperature", True))
    expect_raises(TypeError, "integer", lambda: run.frame("temperature", 1.0))


# --- Run.stat() and the series cache -------------------------------------------
#
# Run.stat() refuses statistics files without the count header or of the wrong
# size, and reads an ice product only with a matching record of its criterion,
# age or threshold. A series cache is written only on request, gives the frame
# values bit for bit, and is not used once a frame file changes.

import os                                                       # noqa: E402

from ptm import ice_products                                    # noqa: E402
from ptm import series_cache                                    # noqa: E402


def write_retention(stats, n_faces, age="1", names=ice_products.RETENTION_FILES):
    """Retention products and ice_retention.txt with their CRC-32, as
    writeIceRetentionProducts writes them."""
    lines = ["criterion: ice retention after an age (retention-v2)", "body: Moon",
             f"age_gyr: {age}",
             "files: ice_depth.bin (m; ice-table depth at the age, z_bot where none), "
             "ice_retention_class.bin (0 top layer, 1 at depth, 2 none within the column "
             "(censored), 255 not evaluated); all uint32 N + N float32"]
    for i, name in enumerate(names):
        write_frame(stats / name, field_values(name, i, n_faces))
        lines.append(f"file_crc32: {name} {zlib.crc32((stats / name).read_bytes()):08x}")
    (stats / "ice_retention.txt").write_text("\n".join(lines) + "\n")


def test_stat_reads_exact_values_and_labels(tmp):
    root, _, faces, _, _ = make_single(tmp / "run")
    stats = root / "statistics"
    values = field_values("temperature_max", 0, len(faces))
    write_frame(stats / "temperature_max.bin", values)
    write_frame(stats / "illumination_avg.bin", values)
    write_frame(stats / "ice_retention_class.bin", values)
    run = runs.open(root)
    got = run.stat("temperature", "max")
    assert same_bits(got.values, values) and isinstance(got.values, np.memmap)
    assert (got.spec.label, got.spec.units) == ("Maximum Temperature", "K")
    illum = run.stat("illumination", "avg").spec
    assert "Incident" in illum.label and "Total" not in illum.label and illum.flux == "incident"
    per_step, *_ = make_single(tmp / "per_step", fields=("illumination",))
    assert "Incident" in runs.open(per_step).field("illumination").label
    listed = {(s.field, s.moment) for s in run.stats()}
    assert {("temperature", "max"), ("illumination", "avg")} <= listed
    assert [s.categorical for s in run.stats() if s.field == "ice_retention_class"] == [True]


def test_stat_refuses_headerless_or_mismatched_files(tmp):
    root, _, faces, _, _ = make_single(tmp / "run")
    stats = root / "statistics"
    stats.mkdir()
    values = field_values("t", 0, len(faces))
    run = runs.open(root)
    (stats / "temperature_avg.bin").write_bytes(values.tobytes())
    expect_raises(runs.FrameFormatError, "statistics file", lambda: run.stat("temperature", "avg"))
    write_frame(stats / "temperature_avg.bin", values, count=len(faces) + 1)
    expect_raises(runs.FrameFormatError, "count header", lambda: run.stat("temperature", "avg"))
    write_frame(stats / "temperature_avg.bin", np.append(values, 1.0), count=len(faces))
    expect_raises(runs.FrameFormatError, "bytes", lambda: run.stat("temperature", "avg"))
    expect_raises(FileNotFoundError, "absent", lambda: run.stat("temperature", "min"))
    chunked, *_ = make_chunked(tmp / "chunked")
    expect_raises(runs.RunLayoutError, "ptm_merge_chunks",
                  lambda: runs.open(chunked).stat("temperature", "max"))


def test_stat_ice_needs_its_own_record_and_age(tmp):
    root, _, faces, _, _ = make_single(tmp / "run")
    stats = root / "statistics"
    stats.mkdir()
    write_retention(stats, len(faces), age="1")
    run = runs.open(root)
    depth = run.stat("ice_depth")
    assert depth.spec.label == ("Ice-Table Depth after 1 Gyr (Retention Criterion, Column "
                                "Bottom Where No Ice Remains: a Lower Bound)")
    assert (run.stat("ice_column_lifetime").spec.label
            == "Column Ice Lifetime (Retention Criterion, Age 1 Gyr)")
    listed = {s.field: s.label for s in run.stats()}
    assert listed["ice_depth"].endswith("(criterion checked when read)")
    assert depth.spec.units == "m" and depth.provenance["age_gyr"] == "1"
    assert depth.provenance["meaning"] == "m; ice-table depth at the age, z_bot where none"
    assert "(censored)" in run.stat("ice_retention_class").provenance["meaning"]
    expect_raises(ice_products.IceProvenanceError, "age_gyr=1",
                  lambda: run.stat("ice_depth", age_gyr=0.1))
    write_retention(stats, len(faces), age="3")
    expect_raises(ice_products.IceProvenanceError, "age of 3 Gyr",
                  lambda: run.stat("ice_depth"))
    assert "after 3 Gyr (Retention Criterion" in run.stat("ice_depth", age_gyr=3).spec.label
    write_frame(stats / "ice_depth.bin", field_values("other", 9, len(faces)))
    expect_raises(ice_products.IceProvenanceError, "checksum",
                  lambda: run.stat("ice_depth", age_gyr=3))
    (stats / "ice_retention.txt").unlink()
    expect_raises(ice_products.IceProvenanceError, "threshold it was made with is not recorded",
                  lambda: run.stat("ice_depth"))


def test_stat_flux_ice_depth_needs_the_recorded_threshold(tmp):
    root, _, faces, _, _ = make_single(tmp / "run")
    stats = root / "statistics"
    write_frame(stats / "ice_depth_flux.bin", field_values("flux", 0, len(faces)))
    run = runs.open(root)
    expect_raises(ice_products.IceProvenanceError, "not recorded",
                  lambda: run.stat("ice_depth_flux", flux_threshold_kgm2s=3e-14))
    # The line ptm_merge_chunks writes, from iceThresholdSummary
    (stats / "ice_depth_flux_threshold.txt").write_text(
        "J0 = 3e-14 kg m^-2 s^-1 = 947 kg m^-2 Gyr^-1 (1.03 m of ice per Gyr at 917 kg m^-3; "
        "bare ice at 114.4 K); grain_hop_length_um=75; surface rule mu<E(0)> <= J0\n")
    expect_raises(ice_products.IceProvenanceError, "flux_threshold_kgm2s=3e-14",
                  lambda: run.stat("ice_depth_flux"))
    expect_raises(ice_products.IceProvenanceError, "not 3.17e-17",
                  lambda: run.stat("ice_depth_flux", flux_threshold_kgm2s=3.17e-17))
    got = run.stat("ice_depth_flux", flux_threshold_kgm2s=3.0e-14)
    assert "J0 = 3e-14" in got.spec.label and "No checksum" in got.provenance["verified_by"]
    # provenance.txt naming another threshold than the statistics record
    (root / "provenance.txt").write_text(
        "ice_depth_flux_threshold=J0 = 3.17e-17 kg m^-2 s^-1 = 1 kg m^-2 Gyr^-1\n")
    expect_raises(ice_products.IceProvenanceError, "disagree",
                  lambda: run.stat("ice_depth_flux", flux_threshold_kgm2s=3e-14))


# --- series cache ----------------------------------------------------------------

def test_series_cache_is_exact_and_written_only_on_request(tmp):
    root, _, faces, _, expected = make_single(tmp / "run", n_steps=7)
    nan_frame = expected[("temperature", 3)].copy()
    nan_frame[5] = np.nan
    write_frame(root / "temperature" / "temperature_000003.bin", nan_frame)
    expected[("temperature", 3)] = nan_frame
    run = runs.open(root)
    cache_dir = tmp / "cache"
    assert run.series_cache("temperature", cache_dir) is None
    assert not cache_dir.exists(), "asking for the state must not write a cache"
    state = run.series_cache("temperature", cache_dir, build=True)
    assert state.valid and state.steps == tuple(range(7))
    for face in (0, 5, len(faces) - 1):
        want = np.array([expected[("temperature", s)][face] for s in range(7)])
        assert same_bits(run.series("temperature", face), want)
    gathered = runs.open(root).series("temperature", [5, 2], steps=[6, 3, 0])
    assert same_bits(run.series("temperature", [5, 2], steps=[6, 3, 0]), gathered)
    assert not (root / series_cache.CACHE_DIR_NAME).exists()


def test_series_cache_builds_with_more_steps_than_open_files(tmp):
    """A run of more steps than the open-file limit is cached, and the cache is exact."""
    import resource
    root, _, faces, _, expected = make_single(tmp / "run", n_steps=300,
                                              fields=("temperature",))
    run = runs.open(root)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    # macOS's default limit; the build needs a handful of files, not one per step
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(256, hard), hard))
    try:
        state = run.series_cache("temperature", tmp / "cache", build=True)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert state.valid and state.steps == tuple(range(300))
    for face in (0, len(faces) - 1):
        want = np.array([expected[("temperature", s)][face] for s in range(300)])
        assert same_bits(run.series("temperature", face), want)


def test_series_cache_is_not_used_once_a_frame_changes(tmp):
    root, _, faces, _, expected = make_single(tmp / "run", n_steps=5)
    run = runs.open(root)
    cache_dir = tmp / "cache"
    run.series_cache("temperature", cache_dir, build=True)
    new = expected[("temperature", 2)] + np.float32(1.0)
    path = root / "temperature" / "temperature_000002.bin"
    write_frame(path, new)
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10**9))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = run.series("temperature", 4)
    assert got[2] == new[4], "a stale cache must not be read"
    assert any("changed since the cache was built" in str(w.message) for w in caught)
    state = run.series_cache("temperature", cache_dir, build=True)
    assert state.valid and run.series("temperature", 4)[2] == new[4]
    data, _ = series_cache.cache_paths(cache_dir.resolve(), run.path, "temperature")
    os.utime(data, ns=(data.stat().st_atime_ns, data.stat().st_mtime_ns + 10**9))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run.series("temperature", 4)
    assert any("cache file changed" in str(w.message) for w in caught)
    with open(data, "r+b") as handle:
        handle.truncate(data.stat().st_size - 4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run.series("temperature", 4)
    assert any("not the recorded size" in str(w.message) for w in caught)


def test_series_cache_needs_a_writable_folder(tmp):
    root, *_ = make_single(tmp / "run")
    run = runs.open(root)
    os.chmod(root, 0o555)
    try:
        if os.access(root, os.W_OK):
            print("     (skipped: running with permission to write anywhere)")
            return
        expect_raises(series_cache.SeriesCacheError, "Pass cache_dir",
                      lambda: run.series_cache("temperature", build=True))
    finally:
        os.chmod(root, 0o755)
    state = run.series_cache("temperature", build=True)
    assert state.valid and (root / series_cache.CACHE_DIR_NAME).is_dir()


def test_u16_is_named_lossy_and_within_half_a_step(tmp):
    root, _, _, _, expected = make_single(tmp / "u16")
    path = root / "direct_solar" / "direct_solar_000004.bin"
    values = expected[("direct_solar", 4)].copy()
    values[[3, 9, 11]] = [np.nan, np.inf, -np.inf]
    write_frame(path, values)
    run = runs.open(root)
    q = run.frame("direct_solar", 4, dtype="u16")
    assert isinstance(q, runs.QuantizedFrame) and q.codes.dtype == np.uint16
    finite = np.isfinite(values)
    assert q.codes[[3, 9, 11]].tolist() == [runs.U16_NAN, runs.U16_POSINF,
                                            runs.U16_NEGINF]
    assert q.offset == float(values[finite].min())
    assert q.codes[finite].max() == runs.U16_MAX_FINITE and q.codes[finite].min() == 0
    recovered = q.values()
    assert np.isnan(recovered[3]) and recovered[9] == np.inf and recovered[11] == -np.inf
    error = np.abs(recovered[finite] - values[finite].astype(np.float64))
    assert error.max() <= q.scale / 2 * (1 + 1e-9), (error.max(), q.scale)
    flat = runs._quantize_u16(np.full(4, 7.5, dtype=np.float32))
    assert flat.scale == 0.0 and np.all(flat.values() == 7.5)
    expect_raises(ValueError, "'f32' or 'u16'",
                  lambda: run.frame("direct_solar", 4, dtype="f16"))


def test_geometry_is_the_stored_mesh_and_is_kept(tmp):
    root, vertices, faces, _, _ = make_single(tmp / "geom")
    run = runs.open(root)
    geometry = run.geometry()
    assert geometry is run.geometry(), "geometry is read once"
    assert geometry.vertices.dtype == np.float64 and np.array_equal(geometry.vertices, vertices)
    assert geometry.faces.dtype == np.int32 and np.array_equal(geometry.faces, faces)
    v = vertices[faces]
    assert np.array_equal(geometry.centers, (v[:, 0] + v[:, 1] + v[:, 2]) / 3.0)
    area = 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    assert np.array_equal(geometry.areas, area)
    sphere = 4 * np.pi * MOON_RADIUS_KM ** 2
    assert 0.9 * sphere < geometry.areas.sum() < sphere
    r = np.linalg.norm(geometry.centers, axis=1)
    assert np.allclose(np.sin(np.radians(geometry.lat)), geometry.centers[:, 2] / r)
    assert geometry.lon.min() >= -180 and geometry.lon.max() <= 180
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = run.length_unit(body_radius_km=MOON_RADIUS_KM)
    assert report.unit == "km" and report.corroborated, report


# --- chunked run --------------------------------------------------------------

def test_chunked_run_steps_continue_across_chunks(tmp):
    root, _, faces, ets, expected = make_chunked(tmp / "chunked", chunk_steps=(4, 3))
    run = runs.open(root)
    assert run.layout == "chunked" and run.n_steps == 7 and run.n_faces == len(faces)
    assert [(s.path.name, s.first_step, s.n_steps, s.mesh_checked)
            for s in run.segments] == [("chunk_000", 0, 4, True),
                                       ("chunk_001", 4, 3, False)]
    assert np.array_equal(run.times().et, np.array([float("%.6f" % e) for e in ets]))
    assert np.allclose(run.times().elapsed_hours, np.arange(7) * 0.25, rtol=0, atol=1e-12)
    for step in range(7):
        assert same_bits(run.frame("temperature", step), expected[("temperature", step)])
    assert same_bits(run.series("temperature", 42),
                     [expected[("temperature", s)][42] for s in range(7)])
    assert run.field("temperature").complete


def test_chunk_with_its_own_identical_mesh_is_checked(tmp):
    root, _, _, _, _ = make_chunked(tmp / "own_mesh")
    shutil.copyfile(root / "mesh.ply", root / "chunk_001" / "mesh.ply")
    run = runs.open(root)
    assert all(s.mesh_checked for s in run.segments)


def test_chunks_with_different_meshes_raise(tmp):
    root, vertices, faces, _, _ = make_chunked(tmp / "other_mesh")
    moved = vertices.copy()
    moved[5] *= 1.0 + 1e-12
    write_ply(root / "chunk_001" / "mesh.ply", moved, faces)
    expect_raises(runs.RunLayoutError, "not the same mesh", lambda: runs.open(root))


def test_chunk_layout_errors(tmp):
    root, _, _, _, _ = make_chunked(tmp / "gap", chunk_steps=(2, 2, 2))
    shutil.rmtree(root / "chunk_001")
    expect_raises(runs.RunLayoutError, "chunk_001 is missing", lambda: runs.open(root))

    root, _, _, _, _ = make_chunked(tmp / "no_times")
    (root / "chunk_001" / "time_steps.txt").unlink()
    expect_raises(runs.RunLayoutError, "no time_steps.txt", lambda: runs.open(root))

    root, _, _, _, _ = make_chunked(tmp / "order")
    write_times(root / "chunk_001" / "time_steps.txt",
                START_ET + CADENCE_S * np.arange(3))
    (root / "time_steps.txt").unlink()
    expect_raises(runs.RunLayoutError, "do not follow", lambda: runs.open(root))

    root, _, _, ets, _ = make_chunked(tmp / "parent_times")
    write_times(root / "time_steps.txt", ets[:-1])
    expect_raises(runs.RunLayoutError, "joined in order", lambda: runs.open(root))

    root, _, faces, _, _ = make_chunked(tmp / "both")
    write_frame(root / "temperature" / "temperature_000000.bin", np.zeros(len(faces)))
    expect_raises(runs.RunLayoutError, "next to chunk folders", lambda: runs.open(root))

    root, _, _, _, _ = make_chunked(tmp / "no_mesh")
    (root / "mesh.ply").unlink()
    (root / "chunk_000" / "mesh.ply").unlink()
    expect_raises(runs.RunLayoutError, "no mesh.ply", lambda: runs.open(root))


def test_chunk_frame_with_wrong_count_raises_on_read(tmp):
    root, _, faces, _, _ = make_chunked(tmp / "chunk_count")
    write_frame(root / "chunk_001" / "temperature" / "temperature_000001.bin",
                np.zeros(len(faces) + 1), count=len(faces) + 1)
    run = runs.open(root)
    expect_raises(runs.FrameFormatError, f"count header {len(faces) + 1}",
                  lambda: run.frame("temperature", 5))
    expect_raises(runs.FrameFormatError, "count header",
                  lambda: run.series("temperature", 0))


# --- frame files that do not match the run --------------------------------------

def test_wrong_count_or_size_is_never_padded_or_cut(tmp):
    root, _, faces, _, _ = make_single(tmp / "count")
    n = len(faces)
    write_frame(root / "temperature" / "temperature_000001.bin",
                np.zeros(n - 1), count=n - 1)
    write_frame(root / "temperature" / "temperature_000002.bin",
                np.zeros(n - 1), count=n)
    write_frame(root / "temperature" / "temperature_000003.bin",
                np.zeros(n + 1), count=n)
    (root / "temperature" / "temperature_000004.bin").write_bytes(b"\x50")
    write_frame(root / "temperature" / "temperature_000005.bin",
                np.zeros(n), count=n + 7)
    run = runs.open(root)
    expect_raises(runs.FrameFormatError, f"count header {n - 1}",
                  lambda: run.frame("temperature", 1))
    expect_raises(runs.FrameFormatError, f"{4 + 4 * (n - 1)} bytes",
                  lambda: run.frame("temperature", 2))
    expect_raises(runs.FrameFormatError, f"{4 + 4 * (n + 1)} bytes",
                  lambda: run.frame("temperature", 3, dtype="u16"))
    expect_raises(runs.FrameFormatError, "count header None",
                  lambda: run.frame("temperature", 4))
    expect_raises(runs.FrameFormatError, f"count header {n + 7}",
                  lambda: run.frame("temperature", 5))


def test_frame_beyond_the_time_axis_raises(tmp):
    root, _, faces, _, _ = make_single(tmp / "beyond", n_steps=4)
    write_frame(root / "temperature" / "temperature_000004.bin", np.zeros(len(faces)))
    expect_raises(runs.RunLayoutError, "beyond the 4 rows", lambda: runs.open(root))


def test_mixed_index_widths_raise(tmp):
    root, _, faces, _, _ = make_single(tmp / "widths", n_steps=4)
    write_frame(root / "temperature" / "temperature_0002.bin", np.zeros(len(faces)))
    expect_raises(runs.RunLayoutError, "more than one", lambda: runs.open(root))


def test_metadata_face_count_must_match_the_mesh(tmp):
    root, _, _, _, _ = make_single(tmp / "meta")
    (root / "metadata.txt").write_text("faces=81\ntime_steps=6\n")
    expect_raises(runs.RunLayoutError, "faces=81", lambda: runs.open(root))


def test_time_axis_errors(tmp):
    root, _, _, _, _ = make_single(tmp / "times_order", n_steps=3)
    (root / "time_steps.txt").write_text("# c\n10.0\ta\n10.0\tb\n20.0\tc\n")
    expect_raises(runs.RunLayoutError, "do not increase", lambda: runs.open(root))
    (root / "time_steps.txt").write_text("# c\n10.0\n")
    expect_raises(runs.RunLayoutError, "UTC string", lambda: runs.open(root))
    (root / "time_steps.txt").write_text("# only comments\n")
    expect_raises(runs.RunLayoutError, "no time rows", lambda: runs.open(root))


def test_mesh_file_errors(tmp):
    root, vertices, faces, _, _ = make_single(tmp / "ascii")
    text = ["ply", "format ascii 1.0", f"element vertex {len(vertices)}",
            "property double x", "property double y", "property double z",
            f"element face {len(faces)}", "property list uchar int vertex_indices",
            "end_header"]
    (root / "mesh.ply").write_text("\n".join(text) + "\n")
    expect_raises(runs.RunLayoutError, "binary little-endian", lambda: runs.open(root))

    root, vertices, faces, _, _ = make_single(tmp / "short_mesh")
    data = (root / "mesh.ply").read_bytes()
    (root / "mesh.ply").write_bytes(data[:-3])
    expect_raises(runs.RunLayoutError, "bytes", lambda: runs.open(root))


# --- folders that are not runs --------------------------------------------------

def test_folders_that_are_not_runs(tmp):
    expect_raises(FileNotFoundError, "not a folder",
                  lambda: runs.open(tmp / "does_not_exist"))
    empty = tmp / "empty"
    empty.mkdir()
    expect_raises(runs.RunLayoutError, "no time_steps.txt and no mesh.ply",
                  lambda: runs.open(empty))
    campaign = tmp / "campaign"
    make_single(campaign / "cell_a", n_steps=2)
    make_single(campaign / "cell_b", n_steps=2)
    expect_raises(runs.RunLayoutError, "holds 2 run folder(s)",
                  lambda: runs.open(campaign))
    root, _, _, _, _ = make_single(tmp / "no_mesh", mesh=False)
    expect_raises(runs.RunLayoutError, "no mesh.ply", lambda: runs.open(root))


def test_run_writes_nothing(tmp):
    root, _, _, _, _ = make_chunked(tmp / "readonly")
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*")}
    run = runs.open(root)
    run.geometry()
    run.series("temperature", 1)
    run.frame("temperature", 6, dtype="u16")
    after = {p: p.stat().st_mtime_ns for p in root.rglob("*")}
    assert before == after, "reading a run must not create or change files"


# --- Run.record() -------------------------------------------------------------

SHA = "0123abcd45"
EXE_MD5 = "f" * 32


def write_provenance(folder, shared="true", extra=(), config=None, sha=SHA):
    """provenance.txt with the keys writeRunProvenance and
    appendThermalSolverProvenance write, and config_used.yaml if given."""
    folder = Path(folder)
    lines = ["schema=ptm3d-provenance-1", "written_by=ptm_thermal_sim",
             "engine_version=1.2", f"engine_git_sha={sha}",
             "engine_build_type=Release", "engine_gpu_enabled=false",
             "engine_compiler=SyntheticCC 1.0", "engine_binary=/opt/engine/ptm_thermal_sim",
             f"engine_binary_md5={EXE_MD5}", f"engine_shared_libraries={shared}",
             "embree_library=/opt/embree/libembree4.dylib", "embree_max_isa=SSE2",
             "omp_max_threads=4", "command_line=ptm_thermal_sim --config run.yaml",
             "body=Moon"]
    if config is not None:
        (folder / "config_used.yaml").write_text(config)
        digest = hashlib.md5((folder / "config_used.yaml").read_bytes()).hexdigest()
        lines += ["config_copy=config_used.yaml", f"config_md5={digest}"]
    else:
        lines += ["config_copy=none", "config_md5=none"]
    lines += ["thermal_solver_path=cpu_simd_batch",
              "thermal_solver_entry_point=runThermalModelsForAllFacesBatchSoA",
              "thermal_solver_selected_by=default", "thermal_solver_caveats=none",
              "thermal_rethermal_path=not_run"]
    lines += list(extra)
    (folder / "provenance.txt").write_text("\n".join(lines) + "\n")


def stamp(folder, sha=SHA):
    """The line writeRunProvenance prints after writing provenance.txt."""
    return (f"[provenance] {Path(folder).resolve()}/provenance.txt  engine 1.2 @ {sha}, "
            f"md5 {EXE_MD5}")


# Lines in the formats the engine prints (main() for the view-factor file,
# RadiationExchangeManager for the matrix, RadiationExchange::initCommon and
# promoteVfReplaceToGpuOperator for PTM_HMATRIX_VF_REPLACE,
# discloseThermalSolverPath for the solver banner, applyEngineEnv for
# engine_env)
LOADED = ["Loading sparse view factors from: /vf/site.vf",
          "Loaded sparse view factors:", "  Size: 80 x 80", "  Non-zeros: 1234",
          "  Memory: 0.01 MB", "Loaded view factors from: /vf/site.vf"]
BUILT_SAVED_LOADED = ["Computing view factors for 80 faces...",
                      "Sparse view factors computed:", "  Non-zeros: 2222",
                      "  Memory usage: 0.02 MB", "Saved view factors to: /vf/new.vf",
                      "Loaded view factors from: /vf/new.vf"]
REPLACED = [
    "Loaded view factors from: /vf/empty_base.vf",
    "  [VF-STATS] N=80 nnz=4321 nnz/face=54.0 (p5/p50/p95/max 1/50/90/99) nnz/N^2=6.752e-01 "
    "sumF p5/p50/p95/max 0.0002/0.0019/0.0087/0.1466 Fsky p5/p50/p95 0.9913/0.9981/0.9998 "
    "mean sumF=0.0031 CSR 0.000 GB in memory; sidecar ABSENT (pre-C4 assembler)",
    "  [PTM_HMATRIX_VF_REPLACE] REPLACED H-matrix with symmetric per-partner referee VF from "
    "'/vf/fixed.csr': nnz=4321, max ΣF=0.1466, rows>1=0, min entry=0, mesh-hash OK. "
    "Occlusion-exact; fixes over-count + floor under-coupling; reciprocity by construction.",
    "  [PTM_HMATRIX_VF_REPLACE] ROUTE = GPU (radiation.use_gpu in the config): promoted the "
    "corrected VF from '/vf/fixed.csr' to the GPU radiosity operator (4321 stored entries)."]
HASH_FATAL = ["  [PTM_HMATRIX_VF_REPLACE] FATAL: geometry-hash mismatch (CSR 12.5 vs mesh 13.1). "
              "The corrected VF was built for a DIFFERENT mesh; NEVER apply a foreign VF. "
              "Aborting."]
BANNER = ["[thermal-solver] PATH:   CPU SIMD batch  (runThermalModelsForAllFacesBatchSoA)",
          "[thermal-solver] REASON: default"]
ENV = ["[engine_env] 3 variable(s) declared in /cfg/run.yaml",
       "[engine_env]   PTM_ALPHA=1 (applied)",
       "[engine_env]   PTM_BETA=on (already set in the environment, identical)",
       "[engine_env]   CONFLICT: PTM_GAMMA = '7' in the process environment overrides the "
       "config's '3'. The PROCESS value is used.",
       "[engine_env] applied 1, conflicts 1"]


def write_log(path, folder, lines, sha=SHA, progress=False):
    """An engine log: the [provenance] line, then ``lines``.

    With ``progress`` the lines are joined by carriage returns, as a
    progress bar leaves them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = [stamp(folder, sha)] + list(lines)
    path.write_text(("\r" if progress else "\n").join(body) + "\n")
    return path


def test_record_engine_identity_and_library_md5(tmp):
    root, *_ = make_single(tmp / "run")
    write_provenance(root, shared="true")
    rec = runs.open(root).record()
    assert rec.engine["git_sha"].value == SHA and rec.engine["executable_md5"].value == EXE_MD5
    assert "provenance.txt" in rec.engine["git_sha"].source
    lib = rec.engine["library_md5"]
    assert not lib.known and "shared libraries" in lib.source and "UNKNOWN" in str(lib)
    assert any("library md5" in u for u in rec.unknown)
    write_provenance(root, shared="false")
    lib = runs.open(root).record().engine["library_md5"]
    assert lib.known and lib.value == "not applicable"
    (root / "provenance.txt").unlink()
    rec = runs.open(root).record()
    assert not rec.engine["git_sha"].known and not rec.engine["library_md5"].known
    assert any("provenance.txt in no folder" in u for u in rec.unknown)


def test_record_config_against_engine_defaults(tmp):
    if not HAVE_YAML:
        print("     (skipped: no PyYAML)")
        return
    root, *_ = make_single(tmp / "run")
    write_provenance(root, config=("thermal:\n  use_gpu: true\n"
                                   "radiation:\n  enabled: false\n"
                                   "mystery:\n  knob: 3\n"))
    rec = runs.open(root).record()
    diff = rec.config["differs_from_defaults"].value
    assert diff["thermal.use_gpu"] == (True, False)
    assert "radiation.enabled" not in diff, "a key set to its default is not a difference"
    assert rec.config["unknown_keys"].value == ["mystery.knob"]
    assert rec.config["md5_check"].value == "matches"
    (root / "config_used.yaml").write_text("thermal:\n  use_gpu: false\n")
    rec = runs.open(root).record()
    assert rec.config["md5_check"].value == "changed after the run"
    # YAML 1.1 reads 1e-3 as text, the engine as the number 0.001
    write_provenance(root, config="radiation:\n  aca_tolerance: 1e-3\n")
    assert runs.open(root).record().config["differs_from_defaults"].value == {}
    write_provenance(root, config="radiation:\n  aca_tolerance: 2e-3\n")
    diff = runs.open(root).record().config["differs_from_defaults"].value
    assert diff == {"radiation.aca_tolerance": (0.002, 0.001)}


def test_record_view_factors_loaded_from_file(tmp):
    root, *_ = make_single(tmp / "run")
    write_provenance(root)
    write_log(root / "engine.log", root, LOADED + BANNER)
    rec = runs.open(root).record()
    vf = rec.view_factors
    assert (vf.source.value, vf.file.value, vf.nnz.value) == ("loaded", "/vf/site.vf", 1234)
    assert vf.mesh_hash.value == "not checked", "a .vf load checks the face count only"
    assert "engine.log:" in vf.source.source
    assert not vf.replace_route.known
    assert rec.thermal["banner"].value == "runThermalModelsForAllFacesBatchSoA"
    assert any("entry point in the log equals" in c for c in rec.checked)


def test_record_view_factors_built_then_read_back_is_built(tmp):
    root, *_ = make_single(tmp / "run")
    write_provenance(root)
    write_log(root / "engine.log", root, BUILT_SAVED_LOADED, progress=True)
    vf = runs.open(root).record().view_factors
    assert (vf.source.value, vf.file.value, vf.nnz.value) == ("built", "/vf/new.vf", 2222)
    assert vf.mesh_hash.value == "not applicable"


def test_record_view_factors_rebuilt_after_a_failed_load(tmp):
    root, *_ = make_single(tmp / "run")
    write_provenance(root)
    # loadViewFactors reads the file, finds the wrong size, and main() rebuilds
    lines = ["Loaded sparse view factors:", "  Non-zeros: 1111",
             "Warning: View factor matrix size (64) does not match mesh face count (80)",
             "  View factors will be recomputed.",
             "WARN: View factor file exists but failed to load: /vf/old.vf — recomputing.",
             "Computing view factors for 80 faces...", "Sparse view factors computed:",
             "  Non-zeros: 2222"]
    write_log(root / "engine.log", root, lines)
    vf = runs.open(root).record().view_factors
    assert (vf.source.value, vf.nnz.value) == ("built", 2222), "the last count is the one used"
    assert any("failed to load" in n for n in vf.notes)
    # The last load or build line decides
    write_log(root / "engine.log", root, ["Computing view factors for 80 faces...",
                                          "Saved view factors to: /vf/a.vf",
                                          "Loaded view factors from: /vf/b.vf"])
    vf = runs.open(root).record().view_factors
    assert (vf.source.value, vf.file.value) == ("loaded", "/vf/b.vf")
    # A failed save in the early pass makes the coupling pass build again
    write_log(root / "engine.log", root, [
        "Computing view factors for 80 faces...", "Sparse view factors computed:",
        "  Non-zeros: 2222",
        "WARNING: view factors not saved (a later stage or run recomputes them): /vf/a.vf"
        " (check path, permissions, disk space)",
        "Computing view factors for 80 faces...", "Sparse view factors computed:",
        "  Non-zeros: 3333"])
    vf = runs.open(root).record().view_factors
    assert (vf.source.value, vf.nnz.value) == ("built", 3333)
    # A file of the wrong size is discarded, and the log ends during the build
    write_log(root / "engine.log", root, LOADED[:5] + [
        "Warning: View factor matrix size (64) does not match mesh face count (80)",
        "  View factors will be recomputed.",
        "Computing view factors for 80 faces..."])
    vf = runs.open(root).record().view_factors
    assert not vf.source.known and "before it finished" in vf.source.source
    assert not vf.nnz.known
    # Beaming computes view factors for a subset of receivers after the load
    # (ViewFactorCalculator::computeSubset), with the same words
    write_log(root / "engine.log", root, LOADED + ["Computing view factors for 12 faces..."])
    vf = runs.open(root).record().view_factors
    assert (vf.source.value, vf.nnz.value) == ("loaded", 1234)
    # The H-matrix frame check rejects a finished build
    write_log(root / "engine.log", root, [
        "Using H-matrix compression for view factors...", "H-matrix view factors computed:",
        "  Memory usage: 1.0 MB", "",
        "FATAL: the H-matrix builder translated its ray origins by (1, 0, 0) but the Embree",
        "  scene was recentered by (0, 0, 0)."])
    vf = runs.open(root).record().view_factors
    assert vf.source.value == "failed" and "different frames" in vf.source.source


def test_record_view_factors_replaced(tmp):
    root, *_ = make_single(tmp / "run")
    write_provenance(root)
    write_log(root / "logs" / "engine.log", root, REPLACED)
    vf = runs.open(root).record().view_factors
    assert (vf.source.value, vf.file.value, vf.nnz.value) == ("replaced", "/vf/fixed.csr", 4321)
    assert vf.mesh_hash.value == "agrees" and "total area" in vf.mesh_hash.source
    assert vf.replace_route.value == "GPU"
    write_log(root / "logs" / "engine.log", root,
              [line.replace(" mesh-hash OK.", "") for line in REPLACED])
    vf = runs.open(root).record().view_factors
    assert vf.source.value == "replaced" and not vf.mesh_hash.known


def test_record_replace_route_follows_the_release_reason(tmp):
    root, *_ = make_single(tmp / "run")
    write_provenance(root)
    # releaseVfReplaceGpuOperator prints the same sentence after an upload and
    # when no GPU rung took the matrix, with the reason first
    dropped = ("  [PTM_HMATRIX_VF_REPLACE] {} Dropped the GPU nomination; the CPU "
               "SparseVFOperator that was installed all along is what this run uses.")
    cases = [("No GPU rung engaged.", "CPU"),
             ("GPU two-band declined this enclosure.", "CPU"),
             ("CSR replicated to every pool device.", "GPU"),
             ("CSR uploaded to the device.", "GPU")]
    for why, expected in cases:
        write_log(root / "engine.log", root, REPLACED + [dropped.format(why)])
        route = runs.open(root).record().view_factors.replace_route
        assert route.value == expected and why in route.source, (why, route)
    write_log(root / "engine.log", root, REPLACED + [dropped.format("A new reason.")])
    assert not runs.open(root).record().view_factors.replace_route.known
    held = ("  [PTM_HMATRIX_VF_REPLACE] WARNING: the solver also holds a SEPARATE loaded "
            "view-factor matrix (99 nnz) that this replacement does NOT correct.")
    write_log(root / "engine.log", root, REPLACED + [held])
    assert (runs.open(root).record().view_factors.source.value
            == "replaced, original also held")


def test_record_logs_read_in_attempt_order_and_counts_per_matrix(tmp):
    root, *_ = make_chunked(tmp / "run", chunk_steps=(3,))
    write_provenance(root / "chunk_000")
    chunk = root / "chunk_000"
    write_log(root / "logs" / "chunk_000_attempt_2.log", chunk, BUILT_SAVED_LOADED)
    write_log(root / "logs" / "chunk_000_attempt_10.log", chunk, LOADED)
    vf = runs.open(root).record().view_factors
    assert vf.source.value == "loaded" and "attempt_10" in vf.source.source
    # An H-matrix load prints no count, and an earlier sparse count is not its
    hmatrix = ["Sparse view factors computed:", "  Non-zeros: 5",
               "Loading H-matrix view factors from: /vf/h.vf (RAM)",
               "Loaded H-matrix view factors:", "  Size: 80 x 80",
               "Loaded view factors from: /vf/h.vf"]
    (root / "logs" / "chunk_000_attempt_2.log").unlink()
    write_log(root / "logs" / "chunk_000_attempt_10.log", chunk, hmatrix)
    vf = runs.open(root).record().view_factors
    assert vf.source.value == "loaded" and not vf.nnz.known
    # A sparse load of one matrix, then an H-matrix load of another
    write_log(root / "logs" / "chunk_000_attempt_10.log", chunk, LOADED + [
        "Radiation exchange prepared (loaded sparse):", "  Exchange faces: 80",
        "  View factor matrix size: 1234 non-zeros"] + hmatrix[2:])
    vf = runs.open(root).record().view_factors
    assert (vf.source.value, vf.file.value) == ("loaded", "/vf/h.vf") and not vf.nnz.known
    assert "H-matrix prints no nonzero count" in vf.nnz.source
    # A log cut off while a second load was starting
    write_log(root / "logs" / "chunk_000_attempt_10.log", chunk,
              LOADED + ["Loading H-matrix view factors from: /vf/h.vf (RAM)",
                        "Loaded H-matrix view factors:"])
    vf = runs.open(root).record().view_factors
    assert (vf.source.value, vf.file.value, vf.nnz.value) == ("loaded", "/vf/site.vf", 1234)


def test_record_view_factor_hash_mismatch_is_failed(tmp):
    root, *_ = make_single(tmp / "run")
    write_provenance(root)
    write_log(root / "engine.log", root, LOADED + HASH_FATAL)
    vf = runs.open(root).record().view_factors
    assert vf.source.value == "failed" and vf.mesh_hash.value == "mismatch"
    assert not vf.nnz.known and any("geometry-hash mismatch" in n for n in vf.notes)


def test_record_uses_only_logs_tied_to_the_run(tmp):
    root, *_ = make_single(tmp / "run")
    other, *_ = make_single(tmp / "other")
    write_provenance(root)
    write_log(root / "a.log", other, REPLACED)
    (root / "b.log").write_text("\n".join(LOADED) + "\n")
    rec = runs.open(root).record()
    assert not rec.view_factors.source.known
    ties = {Path(lf.path).name: lf for lf in rec.logs}
    assert ties["a.log"].folder is None and "not a folder of this run" in ties["a.log"].tie
    assert ties["b.log"].folder is None and "no [provenance] line" in ties["b.log"].tie
    assert any("a.log not used" in u for u in rec.unknown)
    # A moved run: same folder name, engine commit and md5
    write_log(root / "a.log", root, REPLACED)
    text = (root / "a.log").read_text().replace(str(root.resolve()), "/elsewhere/run")
    (root / "a.log").write_text(text)
    rec = runs.open(root).record(logs=[root / "a.log"])
    assert rec.logs[0].tie == "name" and rec.view_factors.source.value == "replaced"
    write_log(root / "a.log", root, REPLACED, sha="ffff000000")
    text = (root / "a.log").read_text().replace(str(root.resolve()), "/elsewhere/run")
    (root / "a.log").write_text(text)
    rec = runs.open(root).record(logs=[root / "a.log"])
    assert rec.logs[0].folder is None, "another engine commit must not tie by name"


def test_record_engine_env_and_its_absence(tmp):
    root, *_ = make_single(tmp / "run")
    config = "engine_env:\n  PTM_ALPHA: 1\n  PTM_BETA: 'on'\n  PTM_GAMMA: 3\n"
    write_provenance(root, config=config)
    write_log(root / "engine.log", root, ENV)
    env = runs.open(root).record().engine_env
    assert env.status.value == "applied 1, conflicts 1"
    assert set(env.entries) == {("PTM_ALPHA", "1", "applied"), ("PTM_BETA", "on", "identical"),
                                ("PTM_GAMMA", "3", "conflict")}
    assert "not recorded" in env.status.source
    write_log(root / "engine.log", root, ENV[:2])
    env = runs.open(root).record().engine_env
    assert not env.status.known and "no summary line" in env.status.source
    if HAVE_YAML:
        write_log(root / "engine.log", root, LOADED)
        env = runs.open(root).record().engine_env
        assert not env.status.known and "declares 3" in env.status.source
        write_provenance(root, config="thermal:\n  ndays: 1\n")
        env = runs.open(root).record().engine_env
        assert env.status.value == "none declared"
        write_provenance(root, config="engine_env: 3\n")
        env = runs.open(root).record().engine_env
        assert not env.status.known and "not a mapping" in env.status.source


def test_record_solver_banner_disagreeing_with_provenance(tmp):
    root, *_ = make_single(tmp / "run")
    write_provenance(root)
    write_log(root / "engine.log", root,
              ["[thermal-solver] PATH:   GPU persistent  "
               "(runThermalModelsForAllFaces_GPU_Persistent)"])
    rec = runs.open(root).record()
    assert any("the log prints runThermalModelsForAllFaces_GPU_Persistent" in u
               for u in rec.unknown)


def test_record_completeness_markers_and_other_files(tmp):
    root, *_ = make_single(tmp / "run", n_steps=8, steps_of={"direct_solar": [1, 2, 3, 6]})
    (root / "metadata.txt").write_text(
        "faces=80\ntime_steps=8\nsuccessful_timesteps=7\nfailed_timesteps=1\n"
        "components=illumination,direct_solar,temperature\n")
    (root / "FINISHED").write_text("")
    (root / "notes.txt").write_text("kept by someone\n")
    rec = runs.open(root).record()
    fields = rec.completeness["fields"]
    assert (fields["temperature"].found, fields["temperature"].missing) == (8, "")
    assert (fields["direct_solar"].found, fields["direct_solar"].missing) == (4, "0, 4-5, 7")
    assert fields["illumination"].found == 0 and fields["illumination"].declared
    assert rec.completeness["declared_absent"] == ("illumination",)
    assert any("failed_timesteps=1" in u for u in rec.unknown)
    assert rec.markers == ("FINISHED",) and rec.other_files == ("notes.txt",)
    assert "UNKNOWN" in rec.summary()
    (root / "metadata.txt").write_text("faces=80\ntime_steps=9\n")
    rec = runs.open(root).record()
    assert any("time_steps=9" in u for u in rec.unknown)


def test_record_chunked_logs_tie_per_chunk(tmp):
    root, *_ = make_chunked(tmp / "run", chunk_steps=(3, 2, 2))
    for k in range(3):
        write_provenance(root / f"chunk_{k:03d}")
    write_log(root / "logs" / "chunk_000_attempt_0.log", root / "chunk_000",
              BUILT_SAVED_LOADED)
    write_log(root / "logs" / "chunk_001_attempt_0.log", root / "chunk_001", LOADED)
    (root / "logs" / "runner.log").write_text("[chunked] DONE\n")
    rec = runs.open(root).record()
    assert rec.layout == "chunked" and rec.engine["git_sha"].value == SHA
    assert rec.view_factors.source.value == run_record.MIXED
    assert "chunk_000: built" in rec.view_factors.source.source
    assert any("no engine log tied to chunk_002" in u for u in rec.unknown)
    assert any("statistics/ absent in the parent" in u for u in rec.unknown)
    write_provenance(root / "chunk_002", sha="9999999999")
    rec = runs.open(root).record()
    assert rec.engine["git_sha"].value == run_record.MIXED


def test_record_writes_nothing(tmp):
    root, *_ = make_single(tmp / "run")
    write_provenance(root)
    write_log(root / "engine.log", root, LOADED)
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*")}
    runs.open(root).record()
    assert before == {p: p.stat().st_mtime_ns for p in root.rglob("*")}


TESTS = [
    test_single_run_opens_with_counts_and_times,
    test_frames_are_the_written_float32_bits,
    test_opening_reads_no_frame,
    test_fields_carry_catalog_labels_and_units,
    test_sparse_field_lists_its_steps_and_raises_on_the_others,
    test_series_gathers_exact_values,
    test_stat_reads_exact_values_and_labels,
    test_stat_refuses_headerless_or_mismatched_files,
    test_stat_ice_needs_its_own_record_and_age,
    test_stat_flux_ice_depth_needs_the_recorded_threshold,
    test_series_cache_is_exact_and_written_only_on_request,
    test_series_cache_builds_with_more_steps_than_open_files,
    test_series_cache_is_not_used_once_a_frame_changes,
    test_series_cache_needs_a_writable_folder,
    test_u16_is_named_lossy_and_within_half_a_step,
    test_geometry_is_the_stored_mesh_and_is_kept,
    test_chunked_run_steps_continue_across_chunks,
    test_chunk_with_its_own_identical_mesh_is_checked,
    test_chunks_with_different_meshes_raise,
    test_chunk_layout_errors,
    test_chunk_frame_with_wrong_count_raises_on_read,
    test_wrong_count_or_size_is_never_padded_or_cut,
    test_frame_beyond_the_time_axis_raises,
    test_mixed_index_widths_raise,
    test_metadata_face_count_must_match_the_mesh,
    test_time_axis_errors,
    test_mesh_file_errors,
    test_folders_that_are_not_runs,
    test_run_writes_nothing,
    test_record_engine_identity_and_library_md5,
    test_record_config_against_engine_defaults,
    test_record_view_factors_loaded_from_file,
    test_record_view_factors_built_then_read_back_is_built,
    test_record_view_factors_rebuilt_after_a_failed_load,
    test_record_view_factors_replaced,
    test_record_replace_route_follows_the_release_reason,
    test_record_logs_read_in_attempt_order_and_counts_per_matrix,
    test_record_view_factor_hash_mismatch_is_failed,
    test_record_uses_only_logs_tied_to_the_run,
    test_record_engine_env_and_its_absence,
    test_record_solver_banner_disagreeing_with_provenance,
    test_record_completeness_markers_and_other_files,
    test_record_chunked_logs_tie_per_chunk,
    test_record_writes_nothing,
]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ptm_runs_"))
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
    print(f"\n[test_runs] {total - failures}/{total} passed")
    if failures:
        print("[test_runs] FAIL")
        return 1
    print("[test_runs] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
