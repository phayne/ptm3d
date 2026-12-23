#!/usr/bin/env python3
"""Tests of ``ptm.results``, ``ptm.readers`` and ``ptm.plots`` on a synthetic run.

Each test builds a run directory in a temporary directory with the byte
layouts the engine writes and reads it back. The tests cover the file formats
(including the albedo map's 8-byte count and float64 values), the mesh length
unit inferred by the engine's rule, discovery of fields and statistics
from the directory, the two flux-unit spellings, run provenance, and the
canned plots on the Agg backend. No engine, SPICE or GPU is needed. Run
directly. The exit code is 1 if any test fails::

    python3 src/python/tests/test_results_api.py
"""

from __future__ import annotations

import shutil
import struct
import sys
import tempfile
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

import numpy as np                                              # noqa: E402

from ptm import readers                                         # noqa: E402
from ptm.readers import MeshUnitError                           # noqa: E402
from ptm.results import Results                                 # noqa: E402

MOON_RADIUS_KM = 1737.4


# --- a synthetic run directory ----------------------------------------------

def _icosphere(subdivisions=2):
    """Closed unit icosphere made of triangles.

    Parameters
    ----------
    subdivisions : int, optional
        Number of times each triangle is split in four. Default 2 (320 faces).

    Returns
    -------
    vertices : numpy.ndarray
        ``(n_vertices, 3)`` float64 unit vectors.
    faces : numpy.ndarray
        ``(n_faces, 3)`` int32 vertex indices.
    """
    phi = (1.0 + 5.0 ** 0.5) / 2.0
    verts = [(-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
             (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
             (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
             (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
             (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [tuple(np.array(v) / np.linalg.norm(v)) for v in verts]
    for _ in range(subdivisions):
        midpoint, new_faces = {}, []

        def _mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in midpoint:
                m = np.array(verts[a]) + np.array(verts[b])
                verts.append(tuple(m / np.linalg.norm(m)))
                midpoint[key] = len(verts) - 1
            return midpoint[key]

        for a, b, c in faces:
            ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32)


def _write_ply(path, vertices, faces):
    """Write ``mesh.ply`` in the binary layout the engine writes.

    Each vertex is six float64 values (x, y, z, then three zero normals). Each
    face is a uchar count of 3, three int32 indices, and the float32 latitude
    and longitude [deg] of its center.

    Parameters
    ----------
    path : pathlib.Path
        Output file.
    vertices : numpy.ndarray
        ``(n_vertices, 3)`` coordinates in the run's length unit.
    faces : numpy.ndarray
        ``(n_faces, 3)`` vertex indices.

    Returns
    -------
    lat, lon : numpy.ndarray
        Face-center latitude and longitude [deg], ``(n_faces,)`` float64.
    """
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
    return lat, lon


def _write_bin(path, values):
    """Write a per-face ``.bin``: a uint32 count, then that many little-endian float32."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype="<f4")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<I", values.size))
        handle.write(values.tobytes())


def make_run(root, unit="km", n_steps=8, extra_fields=()):
    """Build a run directory on a 320-face lunar icosphere and return its path.

    The directory holds ``mesh.ply``, four-digit per-step frames of
    ``temperature`` and ``direct_solar`` (and of each extra field), the
    temperature avg, max and min, ``effective_albedo.bin``,
    ``time_steps.txt`` at 3600 s spacing from ET 8.28e8 s, ``body_positions.csv``
    with the Sun turning once over the run, and ``metadata.txt``.

    Parameters
    ----------
    root : str or pathlib.Path
        Directory to create.
    unit : {"km", "m"}, optional
        Length unit of the mesh. Default "km".
    n_steps : int, optional
        Number of output steps. Default 8.
    extra_fields : sequence of str, optional
        Further per-step fields, each with value 1 + step and a statistic
        ``<name>_avg.bin`` of 2.0. Default none.

    Returns
    -------
    pathlib.Path
        ``root``.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    vertices, faces = _icosphere(2)
    scale = MOON_RADIUS_KM * (1000.0 if unit == "m" else 1.0)
    lat, lon = _write_ply(root / "mesh.ply", vertices * scale, faces)
    n_faces = len(faces)

    # A cosine pattern in latitude and in longitude from the Sun, so that maps
    # and globes of it are recognizable. It is not a thermal model.
    base = 100.0 + 250.0 * np.clip(np.cos(np.radians(lat)), 0.0, None)
    for step in range(n_steps):
        phase = 2 * np.pi * step / n_steps
        lit = np.clip(np.cos(np.radians(lon) - phase), 0.0, None)
        _write_bin(root / "temperature" / f"temperature_{step:04d}.bin",
                   base * (0.4 + 0.6 * lit))
        _write_bin(root / "direct_solar" / f"direct_solar_{step:04d}.bin",
                   1361.0 * lit * np.clip(np.cos(np.radians(lat)), 0.0, None))
        for name in extra_fields:
            _write_bin(root / name / f"{name}_{step:04d}.bin",
                       np.full(n_faces, 1.0 + step, dtype=np.float32))

    stats = root / "statistics"
    stack = np.stack([
        np.frombuffer((root / "temperature" /
                       f"temperature_{s:04d}.bin").read_bytes(),
                      dtype="<f4", offset=4)
        for s in range(n_steps)])
    for moment, func in (("avg", np.mean), ("max", np.max), ("min", np.min)):
        _write_bin(stats / f"temperature_{moment}.bin", func(stack, axis=0))
    # Thermal runs write effective_albedo.bin, except with streamed thermal
    # storage, so the fixture includes it.
    _write_bin(stats / "effective_albedo.bin", np.full(n_faces, 0.12))
    for name in extra_fields:
        _write_bin(stats / f"{name}_avg.bin", np.full(n_faces, 2.0))

    et0 = 8.28e8
    lines = ["# Time steps metadata",
             "# Column 1: Time elapsed from start (seconds)",
             "# Column 2: UTC time"]
    for step in range(n_steps):
        lines.append(f"{et0 + step * 3600.0:.6f}\t2026-04-{step + 1:02d}T00:00:00.000")
    (root / "time_steps.txt").write_text("\n".join(lines) + "\n")

    rows = ["time,sun_x,sun_y,sun_z,primary_x,primary_y,primary_z"]
    for step in range(n_steps):
        phase = 2 * np.pi * step / n_steps
        rows.append(f"2026-04-{step + 1:02d}T00:00:00.000,"
                    f"{1.5e8 * np.cos(phase)},{1.5e8 * np.sin(phase)},0.0,"
                    f"{4.0e5 * np.cos(phase)},{4.0e5 * np.sin(phase)},0.0")
    (root / "body_positions.csv").write_text("\n".join(rows) + "\n")

    components = ",".join(("temperature", "direct_solar") + tuple(extra_fields))
    (root / "metadata.txt").write_text(
        f"faces={n_faces}\ntime_steps={n_steps}\n"
        f"successful_timesteps={n_steps}\nfailed_timesteps=0\n"
        f"is_custom_mesh=false\ncomponents={components}\n")
    return root


# --- 1. byte layouts ---------------------------------------------------------

def test_time_steps_column_one_is_et_and_is_rebased(tmp):
    """The first time column reads as ET above 8e8 s, and elapsed time starts at 0.

    Elapsed time advances in 3600 s steps, and there is one UTC label per row.
    """
    run = Results(make_run(tmp / "km_run"))
    times = run.times()
    assert times.et[0] > 8.0e8, (
        "column 1 of time_steps.txt is SPICE ET (seconds past J2000); a reader "
        "that treats it as elapsed time gets an axis starting at 8.3e8")
    assert times.elapsed_s[0] == 0.0
    assert np.allclose(np.diff(times.elapsed_s), 3600.0)
    assert len(times.utc) == len(times.et)


def test_albedo_map_is_a_different_binary_format(tmp):
    """An 8-byte count plus float64 albedo map round-trips.

    A statistics-layout file given to ``read_albedo_map`` raises ValueError
    naming "statistics".
    """
    values = np.linspace(0.05, 0.4, 320)
    path = tmp / "albedo.bin"
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", values.size))
        handle.write(values.astype("<f8").tobytes())
    back = readers.read_albedo_map(path, expected_count=320)
    assert np.allclose(back, values)

    # A statistics file read as an albedo map would give wrong values without
    # an error, so the reader must reject it.
    stats_like = tmp / "stats_like.bin"
    _write_bin(stats_like, values.astype(np.float32))
    try:
        readers.read_albedo_map(stats_like)
    except ValueError as exc:
        assert "statistics" in str(exc)
    else:
        raise AssertionError("an int32+float32 file was accepted as an albedo map")


def test_body_positions_and_subsolar_point(tmp):
    """Body positions have 8 rows with ``sun_x``, and the subsolar point moves with the Sun.

    The subsolar point is (0, 0) deg at step 0 and (0, 90) deg at step 2, to
    1e-9 deg.
    """
    run = Results(make_run(tmp / "km_run"))
    positions = run.body_positions()
    assert positions.shape[0] == 8
    assert "sun_x" in positions.dtype.names
    lat, lon = run.subsolar_latlon(0)
    assert abs(lat) < 1e-9 and abs(lon) < 1e-9
    lat, lon = run.subsolar_latlon(2)          # a quarter turn
    assert abs(lat) < 1e-9 and abs(lon - 90.0) < 1e-9


def test_find_nearest_face_is_longitude_convention_safe(tmp):
    """Longitudes -170 and 190 deg select one face, with separations that agree to 1e-9 deg."""
    run = Results(make_run(tmp / "km_run"))
    index_a, sep_a = run.face_at_verbose(30.0, -170.0)
    index_b, sep_b = run.face_at_verbose(30.0, 190.0)   # the same meridian
    assert index_a == index_b, (
        "a target on [0, 360) and one on [-180, 180] naming the same point "
        "must select the same face")
    assert abs(sep_a - sep_b) < 1e-9


# --- 2. the mesh length unit -------------------------------------------------

def test_same_geometry_in_metres_and_kilometres(tmp):
    """One body written in meters and in kilometers reads back as the same geometry.

    Units are detected as "km" and "m", centers and areas agree to rtol 1e-9,
    latitude and longitude agree, and both units are corroborated by a body
    radius.
    """
    km = Results(make_run(tmp / "u_km", unit="km"))
    m = Results(make_run(tmp / "u_m", unit="m"))
    assert km.mesh_units == "km" and m.mesh_units == "m"
    assert np.allclose(km.face_centers_m, m.face_centers_m, rtol=1e-9)
    assert np.allclose(km.face_areas_m2, m.face_areas_m2, rtol=1e-9)
    assert np.allclose(km.lat, m.lat) and np.allclose(km.lon, m.lon)
    assert km.mesh_unit_report.corroborated
    assert m.mesh_unit_report.corroborated


def test_unit_inference_refuses_what_the_engine_refuses():
    """Unit inference raises MeshUnitError in the three cases the engine treats as fatal.

    The cases are facet centers on both sides of 10,000, centers at 9,000
    with no body radius matching, and centers 1000 times smaller than the
    vertices.
    """
    rng = np.random.default_rng(0)
    directions = rng.normal(size=(200, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    # Facet centers from 5e3 to 5e4, on both sides of 10,000.
    straddle = directions * np.linspace(5e3, 5e4, 200)[:, None]
    _expect_refusal(straddle, "straddle")

    # Inside the ambiguous band with no known radius to confirm it.
    ambiguous = directions * 9.0e3
    _expect_refusal(ambiguous, "ambiguous band")

    # Facet centers in kilometers with vertices in meters.
    centers = directions * MOON_RADIUS_KM
    _expect_refusal(centers, "internally inconsistent",
                    vertices=directions * MOON_RADIUS_KM * 1000.0)


def _expect_refusal(centers, fragment, vertices=None):
    """Assert that unit inference raises MeshUnitError whose message contains ``fragment``.

    Parameters
    ----------
    centers : numpy.ndarray
        ``(n, 3)`` facet centers.
    fragment : str
        Text expected in the error message.
    vertices : numpy.ndarray, optional
        ``(m, 3)`` vertices passed to the inference.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            readers.infer_mesh_length_unit(centers, vertices=vertices)
    except MeshUnitError as exc:
        assert fragment in str(exc), f"expected {fragment!r} in: {exc}"
    else:
        raise AssertionError(f"no refusal for the {fragment!r} case")


def test_magnitude_only_verdict_warns():
    """Centers at radius 3 give "km", not corroborated, with a "magnitude alone" warning."""
    directions = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = readers.infer_mesh_length_unit(directions * 3.0)
    assert report.unit == "km" and not report.corroborated
    assert any("magnitude alone" in str(w.message) for w in caught), (
        "a unit decided on magnitude alone must say so")


def test_forced_mesh_units_are_honoured(tmp):
    """``mesh_units="m"`` on a kilometer run is used as given and is not corroborated."""
    run = Results(make_run(tmp / "u_km"), mesh_units="m")
    assert run.mesh_units == "m"
    assert not run.mesh_unit_report.corroborated


# --- 3. discovery ------------------------------------------------------------

def test_fields_and_statistics_are_discovered_not_listed(tmp):
    """Per-step fields and statistics are found from the directory.

    The step fields are temperature, direct_solar, indirect_solar and
    indirect_ir, ``effective_albedo`` is among the statistics, and an
    ``indirect_solar`` statistic is listed.
    """
    run = Results(make_run(tmp / "two_band", extra_fields=("indirect_solar",
                                                           "indirect_ir")))
    assert set(run.step_fields) == {"temperature", "direct_solar",
                                    "indirect_solar", "indirect_ir"}, (
        "per-step fields must come from the directory: a two-band radiosity "
        "run writes indirect_solar and indirect_ir, and a hard-coded list "
        "drops them")
    stats = dict(run.stats)
    assert ("effective_albedo", None) in run.stats, (
        "effective_albedo.bin is written by every run, so it must be reported "
        "-- from STATISTICS_FIELDS, or by the directory scan for a product the "
        "catalog has not heard of")
    assert stats.get("indirect_solar") is not None


def test_metadata_face_count_mismatch_is_fatal(tmp):
    """``faces=321`` in metadata.txt with a 320-face mesh raises ValueError ("inconsistent")."""
    root = make_run(tmp / "bad_meta")
    text = (root / "metadata.txt").read_text().replace("faces=320", "faces=321")
    (root / "metadata.txt").write_text(text)
    try:
        Results(root).mesh
    except ValueError as exc:
        assert "inconsistent" in str(exc)
    else:
        raise AssertionError("a metadata/mesh face-count mismatch was accepted")


def test_truncated_field_file_raises(tmp):
    """A frame missing its last 40 bytes raises ValueError ("readable per-face binary")."""
    root = make_run(tmp / "truncated")
    target = root / "temperature" / "temperature_0000.bin"
    target.write_bytes(target.read_bytes()[:-40])
    try:
        Results(root).field("temperature", 0)
    except ValueError as exc:
        assert "readable per-face binary" in str(exc)
    else:
        raise AssertionError("a truncated per-face binary was accepted")


def test_series_and_local_solar_time(tmp):
    """A point series has 8 values over hours 0 to 7, and the local-solar-time curve varies.

    The curve has 8 bins, uses at least one facet, and its mean is not
    constant.
    """
    run = Results(make_run(tmp / "km_run"))
    hours, values = run.series("temperature", lat=0.0, lon=0.0)
    assert hours.shape == values.shape == (8,)
    assert hours[0] == 0.0 and np.isclose(hours[-1], 7.0)
    lst, mean, p25, p75, n = run.local_solar_time_curve(n_bins=8, lat_max=30.0)
    assert lst.shape == (8,) and n > 0
    assert np.nanmax(mean) > np.nanmin(mean)


def test_provenance_says_what_is_missing(tmp):
    """Without provenance.txt, provenance reports 320 faces, no config hash, no engine.

    ``not_recorded`` names "engine binary md5" and "config".
    """
    prov = Results(make_run(tmp / "km_run")).provenance()
    assert prov["n_faces"] == 320
    assert prov["config_sha256"] is None
    assert prov["engine"] == {}, "a run with no provenance.txt reports no engine"
    joined = " ".join(prov["not_recorded"])
    assert "engine binary md5" in joined and "config" in joined, (
        "provenance must name what the run does not record rather than "
        "inferring it")


def test_provenance_reads_the_engine_record(tmp):
    """With provenance.txt, the engine fields are read and are not reported missing.

    The keys in the fixture are those ``run_provenance.cpp`` writes. A key
    renamed on either side would move the field to ``not_recorded``. The test
    also checks that "kilometers" agrees with "km", and that
    ``engine_shared_libraries=true`` adds a "shared project libraries" entry.
    """
    root = make_run(tmp / "km_run_prov")
    (root / "config_used.yaml").write_text("simulation:\n  body: Moon\n")
    (root / "provenance.txt").write_text(
        "schema=ptm3d-provenance-1\n"
        "run_started_utc=2026-08-09T12:00:00Z\n"
        "engine_version=1.1\n"
        "engine_git_sha=abcdef0123\n"
        "engine_build_type=Release\n"
        "engine_gpu_enabled=false\n"
        "engine_binary=/somewhere/ptm_thermal_sim\n"
        "engine_binary_md5=0123456789abcdef0123456789abcdef\n"
        "engine_shared_libraries=false\n"
        "command_line=ptm_thermal_sim --config x.yaml --albedo 0.2\n"
        "body=Moon\n"
        "generic_body=false\n"
        "mesh_source=icosphere, resolution 2\n"
        "mesh_faces=320\n"
        "mesh_length_unit=kilometers\n"
        "config_copy=config_used.yaml\n"
        "config_md5=00112233445566778899aabbccddeeff\n")

    prov = Results(root).provenance()
    assert prov["engine_version"] == "1.1"
    assert prov["engine_git_sha"] == "abcdef0123"
    assert prov["engine_binary_md5"] == "0123456789abcdef0123456789abcdef"
    assert prov["body"] == "Moon"
    assert "--albedo 0.2" in prov["command_line"]
    # Compare files, not strings: Results resolves its path, and on macOS
    # the temporary directory is reached through the /var -> /private/var
    # symlink.
    assert Path(prov["config_file"]).samefile(root / "config_used.yaml")
    assert prov["config_sha256"] is not None
    assert prov["config_md5_recorded"] == "00112233445566778899aabbccddeeff"
    assert prov["started_utc"] == "2026-08-09T12:00:00Z"

    joined = " ".join(prov["not_recorded"])
    assert "engine binary md5" not in joined
    assert "predates provenance.txt" not in joined
    # "kilometers" and "km" name the same unit and are not a disagreement.
    assert "agreed mesh length unit" not in joined
    assert prov["mesh_units_recorded_by_engine"] == "kilometers"

    # With shared project libraries, the executable md5 does not cover the
    # whole engine, and ``not_recorded`` must state it.
    (root / "provenance.txt").write_text(
        (root / "provenance.txt").read_text().replace(
            "engine_shared_libraries=false", "engine_shared_libraries=true"))
    shared = " ".join(Results(root).provenance()["not_recorded"])
    assert "shared project libraries" in shared


# --- 4. the two unit spellings ------------------------------------------------

def test_units_style_survives_to_the_axis_label(tmp):
    """"ascii" gives W/m^2 and "unicode" gives W/m² in units and axis labels.

    Temperature units are the same in both, and ``units_style="latex"``
    raises ValueError.
    """
    root = make_run(tmp / "km_run")
    ascii_run = Results(root, units_style="ascii")
    unicode_run = Results(root, units_style="unicode")
    assert ascii_run.units_of("illumination") == "W/m^2"
    assert unicode_run.units_of("illumination") == "W/m²"
    assert ascii_run.axis_label("illumination", "avg").endswith("(W/m^2)")
    assert unicode_run.axis_label("illumination", "avg").endswith("(W/m²)")
    assert ascii_run.units_of("temperature") == unicode_run.units_of("temperature")
    try:
        Results(root, units_style="latex")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown units_style was accepted")


# --- 5. the plots draw --------------------------------------------------------

def test_every_canned_plot_draws(tmp):
    """The diurnal, globe and histogram plots each write a PNG over 5000 bytes.

    ``plot_map`` either draws or raises RuntimeError naming scipy (its file
    size is not checked). ``clip_extend`` of 50 and 400 under the flux norm
    of 100-390 is "both".
    """
    import matplotlib
    matplotlib.use("Agg")
    from ptm import plots

    run = Results(make_run(tmp / "km_run"))
    out = tmp / "figs"
    out.mkdir(exist_ok=True)
    run.plot_diurnal(lat=0, lon=0, save=out / "diurnal.png")
    run.plot_globes("temperature", "max", save=out / "globes.png")
    run.plot_histogram("temperature", "max", save=out / "hist.png")
    try:
        run.plot_map("temperature", "max", save=out / "map.png")
    except RuntimeError as exc:
        assert "scipy" in str(exc)          # optional dependency
    for name in ("diurnal", "globes", "hist"):
        assert (out / f"{name}.png").stat().st_size > 5000, f"{name} is blank"

    norm = plots.flux_norm(np.array([100.0, 200.0, 390.0]))
    assert plots.clip_extend(np.array([50.0, 400.0]), norm) == "both"


def test_globes_refuse_a_site_patch(tmp):
    """``plot_globes`` raises ValueError naming "site patch" for a polar patch.

    The full icosphere spans more than 170 deg of angular radius, and the
    faces above 80 deg latitude less than 30 deg.
    """
    import matplotlib
    matplotlib.use("Agg")
    from ptm import plots

    root = make_run(tmp / "patch_run")
    run = Results(root)
    full = plots.mesh_angular_radius(run.face_unit_vectors)
    assert full > 170.0, "a closed icosphere covers the whole sphere"

    # Keep only the faces above 80 deg latitude in the cached mesh, so the
    # same Results object describes a patch of the body.
    keep = np.where(run.lat > 80.0)[0]
    mesh = run.mesh
    mesh["face_centers"] = mesh["face_centers"][keep]
    mesh["face_latitudes"] = mesh["face_latitudes"][keep]
    mesh["face_longitudes"] = mesh["face_longitudes"][keep]
    assert plots.mesh_angular_radius(run.face_unit_vectors) < 30.0
    try:
        plots.plot_globes(run, "temperature", "max")
    except ValueError as exc:
        assert "site patch" in str(exc)
    else:
        raise AssertionError("a globe of a site patch was drawn")


def test_scatter_map_catches_transposed_lat_lon(tmp):
    """``scatter_map`` draws (lat, lon) and raises ValueError ("transposed") for (lon, lat)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ptm import plots

    run = Results(make_run(tmp / "sm_run"))
    values = run.stat("temperature", "max")
    fig, ax = plt.subplots()
    plots.scatter_map(ax, run.lat, run.lon, values)          # correct order
    try:
        plots.scatter_map(ax, run.lon, run.lat, values)      # transposed
    except ValueError as exc:
        assert "transposed" in str(exc), exc
    else:
        raise AssertionError("a transposed lat/lon was drawn without complaint")
    plt.close(fig)


def test_globe_grid_rows_views_and_per_view_fields(tmp):
    """``globe_grid`` lays out rows times views panels plus one colorbar per row.

    Two rows by two views give 6 axes and a PNG over 5000 bytes, one row with
    a field per view gives 3 axes, and a per-view list of the wrong length
    raises ValueError naming "one entry per view".
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ptm import plots

    run = Results(make_run(tmp / "gg_run"))
    out = tmp / "figs2"
    out.mkdir(exist_ok=True)
    tmax = run.stat("temperature", "max")
    delta = tmax - run.stat("temperature", "min")

    fig = run.globe_grid(
        rows=[{"what": "temperature", "moment": "max"},
              {"what": delta, "label": "range (K)", "cmap": plots.CMAP_DIFF,
               "norm": plots.sym_norm(delta)}],
        views=[(90, 0, "north"), (-90, 0, "south")],
        panel_labels=True, suptitle="grid", save=out / "grid.png")
    assert len(fig.axes) == 4 + 2, "expected 4 panels and 2 colorbars"
    assert (out / "grid.png").stat().st_size > 5000
    plt.close(fig)

    # One row with a different field per view (two output steps).
    fig = run.globe_grid(
        rows=[{"what": [run.field("temperature", 0), run.field("temperature", 4)],
               "label": "T (K)"}],
        views=[(0, 0, "step 0"), (0, 0, "step 4")], save=out / "steps.png")
    assert len(fig.axes) == 2 + 1
    plt.close(fig)

    # A per-view list of the wrong length is not broadcast.
    try:
        run.globe_grid(rows=[{"what": [tmax, tmax, tmax]}],
                       views=[(0, 0), (0, 180)])
    except ValueError as exc:
        assert "one entry per view" in str(exc), exc
    else:
        raise AssertionError("a mismatched per-view list was accepted")
    plt.close("all")


def test_flux_scale_default_is_peak_temperature_only(tmp):
    """The T^4 color scale is the default only for the maximum of a temperature field.

    It is not the default for a single step, the minimum, the mean, another
    field or an array. On a snapshot the T^4 scale puts the whole night side
    at the bottom of the color range.
    """
    from ptm import plots
    assert plots._flux_by_default("temperature", "max", None) is True
    assert plots._flux_by_default("temperature", "max", 5) is False
    assert plots._flux_by_default("temperature", "min", None) is False
    assert plots._flux_by_default("temperature", "avg", None) is False
    assert plots._flux_by_default("direct_solar", "max", None) is False
    assert plots._flux_by_default(np.zeros(3), "max", None) is False


def test_shape_draws_real_facets_and_culls(tmp):
    """``plot_shape`` culls back faces and draws the mesh at its own scale.

    Between 30 and 70 percent of the faces face the viewer, the figure is
    over 5000 bytes, several views have no z label and one view has a label
    in km, and the drawn z limit equals the largest vertex coordinate to
    1e-6.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ptm import plots

    run = Results(make_run(tmp / "shape_run"))
    out = tmp / "figs3"
    out.mkdir(exist_ok=True)

    # Culling keeps about half of a closed body.
    mesh = run.mesh
    normals = plots._face_normals(mesh["vertices"], mesh["faces"])
    visible = normals @ plots._view_direction(20.0, 35.0) > 0
    assert 0.3 < visible.mean() < 0.7, visible.mean()

    fig = run.plot_shape(what="temperature", moment="max",
                         save=out / "shape.png")
    assert (out / "shape.png").stat().st_size > 5000, "shape figure is blank"
    plt.close(fig)

    # Several views drop the 3-D axis labels, one view keeps them.
    fig = run.plot_shape(what="temperature", moment="max",
                         views=[(20, 35), (20, 215)])
    assert fig.axes[0].get_zlabel() == "", \
        "a multi-view shape kept its overprinting axis labels"
    plt.close(fig)
    fig = run.plot_shape(what="temperature", moment="max")
    assert "km" in fig.axes[0].get_zlabel(), \
        f"a single view lost its length scale: {fig.axes[0].get_zlabel()!r}"
    plt.close(fig)

    # The drawn extent must be the mesh's own, not a unit sphere.
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    plots.shape(ax, mesh["vertices"], mesh["faces"],
                run.stat("temperature", "max"))
    span = float(np.abs(mesh["vertices"]).max())
    assert abs(ax.get_zlim()[1] - span) < 1e-6, (ax.get_zlim(), span)
    plt.close(fig)


TESTS = [
    test_time_steps_column_one_is_et_and_is_rebased,
    test_albedo_map_is_a_different_binary_format,
    test_body_positions_and_subsolar_point,
    test_find_nearest_face_is_longitude_convention_safe,
    test_same_geometry_in_metres_and_kilometres,
    test_unit_inference_refuses_what_the_engine_refuses,
    test_magnitude_only_verdict_warns,
    test_forced_mesh_units_are_honoured,
    test_fields_and_statistics_are_discovered_not_listed,
    test_metadata_face_count_mismatch_is_fatal,
    test_truncated_field_file_raises,
    test_series_and_local_solar_time,
    test_provenance_says_what_is_missing,
    test_provenance_reads_the_engine_record,
    test_units_style_survives_to_the_axis_label,
    test_every_canned_plot_draws,
    test_globes_refuse_a_site_patch,
    test_scatter_map_catches_transposed_lat_lon,
    test_globe_grid_rows_views_and_per_view_fields,
    test_flux_scale_default_is_peak_temperature_only,
    test_shape_draws_real_facets_and_culls,
]


def main():
    """Run every test in a temporary directory. Return 1 if any fails, else 0."""
    tmp = Path(tempfile.mkdtemp(prefix="ptm_results_api_"))
    failures = 0
    try:
        for test in TESTS:
            needs_tmp = test.__code__.co_argcount == 1
            try:
                test(tmp) if needs_tmp else test()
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
    print(f"\n[test_results_api] {total - failures}/{total} passed")
    if failures:
        print("[test_results_api] FAIL")
        return 1
    print("[test_results_api] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
