#!/usr/bin/env python3
"""Tests of the DTM converter dtm_to_ply_delaunay and the GUI runner that calls it.

Covers ``src/cpp/tools/dtm_to_ply_delaunay.cpp`` and
``gui/dem_core/dem_runner.py`` (see ``docs/dem-to-mesh-workflow.md``). The
source-text checks need no binary, GDAL or Qt: every flag the GUI emits is
parsed by the converter, the no-op ``--south-pole-coords`` still warns, the
removed adaptive refiner stays out of the source, CMake and GUI, the DEM panel's
page list matches its stack, and the runner looks in build/bin first. The
smoke checks need ``build/bin/dtm_to_ply_delaunay`` and the GDAL Python
bindings: they write a synthetic south-polar GeoTIFF, convert it with and
without ROI options, and check the PLY (triangles, index range, radii, ROI
extent, point count, density grading, repeatability) and the error exit for an
ROI that selects no points. The file builds nothing. A missing prerequisite is a
SKIP with the reason, never a pass. Run directly, the script exits 1 if any
check failed or raised, 0 otherwise::

    python3 src/python/tests/test_dem_tools.py

or under pytest (``-rs`` shows skip reasons)::

    python3 -m pytest src/python/tests/test_dem_tools.py -rs
"""

from __future__ import annotations

import atexit
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

CONVERT_BIN = REPO_ROOT / "build" / "bin" / "dtm_to_ply_delaunay"
CONVERT_SRC = REPO_ROOT / "src" / "cpp" / "tools" / "dtm_to_ply_delaunay.cpp"
RUNNER_PY = REPO_ROOT / "gui" / "dem_core" / "dem_runner.py"

# Source of the removed, never-implemented adaptive refiner. See
# test_the_unimplemented_refiner_stays_removed.
REMOVED_REFINER_SRC = REPO_ROOT / "src" / "cpp" / "tools" / "dtm_advanced_processor.cpp"

MOON_RADIUS_M = 1737400.0

# Synthetic DTM geometry, shared by every smoke arm.
_DTM_N = 400            # pixels per side
_DTM_PX_M = 20.0        # meters per pixel
_ROI_LAT = -89.95
_ROI_LON = 0.0
_ROI_RADIUS_KM = 2.0
_ROI_MAX_POINTS = 8000
_ROI_CORE_FRAC = 0.3

# South-polar stereographic CRS on a 1737400 m sphere, as a literal so the
# fixture does not need a working proj.db. See _write_synthetic_dtm().
_POLAR_STEREO_WKT = (
    'PROJCS["unknown",GEOGCS["unknown",DATUM["unknown",'
    'SPHEROID["unknown",1737400,0]],PRIMEM["Reference meridian",0],'
    'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]]],'
    'PROJECTION["Polar_Stereographic"],'
    'PARAMETER["latitude_of_origin",-90],PARAMETER["central_meridian",0],'
    'PARAMETER["scale_factor",1],PARAMETER["false_easting",0],'
    # The OGC WKT linear-unit name uses the British spelling. GDAL does not
    # parse the American one here.
    'PARAMETER["false_northing",0],UNIT["metre",1],'  # american-english: allow
    'AXIS["Easting",NORTH],AXIS["Northing",NORTH]]'
)


class Skip(Exception):
    """A check that cannot run here, as distinct from one that failed."""


_SCRATCH: Path | None = None


def _cleanup_scratch():
    """Remove the scratch directory if one was created."""
    if _SCRATCH is not None:
        shutil.rmtree(_SCRATCH, ignore_errors=True)


def _scratch() -> Path:
    """Return the temporary working directory, created on first use.

    Removal is registered with atexit, so pytest runs also clean up.
    """
    global _SCRATCH
    if _SCRATCH is None:
        _SCRATCH = Path(tempfile.mkdtemp(prefix="ptm_dem_tools_"))
        atexit.register(_cleanup_scratch)
    return _SCRATCH


# ---------------------------------------------------------------------------
# Flag inventories, read from source
# ---------------------------------------------------------------------------

def _implemented_flags(cpp_path: Path) -> set[str]:
    """Return the ``--flags`` a C++ source compares with ``arg == "..."``.

    Raises :class:`Skip` if the source is missing.
    """
    if not cpp_path.is_file():
        raise Skip(f"source not found: {cpp_path}")
    text = cpp_path.read_text(encoding="utf-8", errors="replace")
    return set(re.findall(r'arg\s*==\s*"(--[a-z0-9-]+)"', text))


def _emitted_flags(runner_path: Path) -> set[str]:
    """Return every quoted ``"--flag"`` in the runner source.

    The search runs from ``class DEMConvertThread`` to the end of the file.

    Raises :class:`Skip` if the runner is missing.
    """
    if not runner_path.is_file():
        raise Skip(f"runner not found: {runner_path}")
    text = runner_path.read_text(encoding="utf-8", errors="replace")
    body = text[text.index("class DEMConvertThread"):]
    return set(re.findall(r'"(--[a-z0-9-]+)"', body))


def test_every_flag_the_gui_emits_is_implemented_by_the_converter():
    """At least one flag is found in DEMConvertThread and every one is parsed by the converter.

    The converter ignores unknown arguments, so an unparsed flag would change
    the mesh without any message.
    """
    emitted = _emitted_flags(RUNNER_PY)
    implemented = _implemented_flags(CONVERT_SRC)
    assert emitted, "parsed no flags out of DEMConvertThread -- parser is broken"
    unknown = sorted(emitted - implemented)
    assert not unknown, (
        f"DEMConvertThread emits flags dtm_to_ply_delaunay does not parse: "
        f"{unknown}. The tool IGNORES unknown arguments, so this would change "
        f"the mesh silently. Implemented: {sorted(implemented)}"
    )


def test_the_dead_flag_still_announces_itself():
    """The converter source still warns that ``--south-pole-coords`` is not implemented.

    The flag is parsed and never used but has a GUI checkbox. Implementing it
    means updating this test and docs/dem-to-mesh-workflow.md.
    """
    convert = CONVERT_SRC.read_text(encoding="utf-8", errors="replace")
    assert "--south-pole-coords is accepted but NOT IMPLEMENTED" in convert, (
        "dtm_to_ply_delaunay must warn that --south-pole-coords is a no-op "
        "(use_south_pole_coords_ is stored and never read), or implement it "
        "and update this test and docs/dem-to-mesh-workflow.md"
    )


def test_the_unimplemented_refiner_stays_removed():
    """The unimplemented refiner dtm_advanced_processor is absent everywhere.

    Its source file does not exist, src/cpp/tools/CMakeLists.txt and the runner
    do not name it, the runner defines no DEMRefineThread, and the DEM config
    panel holds no Refine page code. The refiner wrote an empty PLY and exited
    0, so it may return only with a real implementation and tests.
    """
    assert not REMOVED_REFINER_SRC.exists(), (
        f"{REMOVED_REFINER_SRC} is back. If the adaptive refiner has actually "
        f"been implemented (initial mesh from the DTM, a real getElevation), "
        f"delete this arm deliberately and add real coverage. Do not restore "
        f"the unimplemented version."
    )

    cmake = (REPO_ROOT / "src" / "cpp" / "tools" / "CMakeLists.txt").read_text(
        encoding="utf-8", errors="replace")
    assert "dtm_advanced_processor" not in cmake, (
        "src/cpp/tools/CMakeLists.txt still names dtm_advanced_processor"
    )

    runner = RUNNER_PY.read_text(encoding="utf-8", errors="replace")
    assert "dtm_advanced_processor" not in runner, (
        "gui/dem_core/dem_runner.py still names dtm_advanced_processor"
    )
    assert "DEMRefineThread" not in runner, (
        "gui/dem_core/dem_runner.py still defines DEMRefineThread"
    )

    panel = (REPO_ROOT / "gui" / "dem_panels" / "dem_config_panel.py").read_text(
        encoding="utf-8", errors="replace")
    for needle in ("DEMRefineThread", "_create_refine_page", "_run_refine",
                   '"Refine"'):
        assert needle not in panel, (
            f"gui/dem_panels/dem_config_panel.py still carries {needle!r} -- "
            f"the Refine page must stay gone"
        )


def test_the_nav_rail_still_offers_the_three_surviving_pages():
    """The nav rail lists Preview, Convert, Inspect and _init_ui adds three widgets to the stack.

    The rail row index goes directly to QStackedWidget.setCurrentIndex, so a
    length mismatch routes clicks to the wrong page without an error.
    """
    panel = (REPO_ROOT / "gui" / "dem_panels" / "dem_config_panel.py").read_text(
        encoding="utf-8", errors="replace")

    match = re.search(r"pages = \[([^\]]*)\]", panel)
    assert match, "could not find the nav rail's page list in dem_config_panel.py"
    names = re.findall(r'"([^"]+)"', match.group(1))
    assert names == ["Preview", "Convert", "Inspect"], (
        f"nav rail pages are {names}; expected Preview/Convert/Inspect"
    )

    init = panel[panel.index("def _init_ui"):panel.index("def _create_convert_page")]
    added = init.count("self._stack.addWidget(")
    assert added == len(names), (
        f"the rail lists {len(names)} pages but _init_ui adds {added} widgets "
        f"to the stack; clicks would be routed to the wrong page"
    )


def test_the_runner_prefers_the_in_repo_build_directory():
    """``_find_executable`` names "build" before "dtm".

    So build/bin is searched before the standalone dtm/ directory. Binaries
    in dtm/ are not built from this checkout.
    """
    text = RUNNER_PY.read_text(encoding="utf-8", errors="replace")
    block = text[text.index("def _find_executable"):text.index("def _missing_executable_message")]
    build_at = block.index('"build"')
    legacy_at = block.index('"dtm"')
    assert build_at < legacy_at, (
        "_find_executable searches the legacy dtm/ directory before "
        "build/bin/; the in-repo build must win"
    )


def test_the_missing_binary_message_names_the_build_target_and_gdal():
    """The runner's missing-executable message names the build command, GDAL and INSTALL.md.

    The checked strings are "cmake --build", "GDAL" and "INSTALL.md".
    """
    text = RUNNER_PY.read_text(encoding="utf-8", errors="replace")
    block = text[text.index("def _missing_executable_message"):text.index("def _require_posix_pipes")]
    for needle in ("cmake --build", "GDAL", "INSTALL.md"):
        assert needle in block, (
            f"the missing-executable message must mention {needle!r}; "
            f"'cd dtm && make' is not a build path in this repository"
        )


# ---------------------------------------------------------------------------
# Synthetic DTM + PLY reader
# ---------------------------------------------------------------------------

def _write_synthetic_dtm(path: Path) -> None:
    """Write a 400 x 400 Float32 south-polar stereographic GeoTIFF at 20 m per pixel.

    Heights [m] are a slope of 0.02 along x, a 50 m sinusoidal relief and a
    300 m deep paraboloidal bowl of radius 1500 m at the center. Nodata is
    -9999. Raises :class:`Skip` without GDAL or numpy, or if the CRS cannot be
    parsed or does not survive the write.
    """
    try:
        from osgeo import gdal, osr
    except ImportError as exc:
        raise Skip(
            "GDAL Python bindings (osgeo) not importable, so the synthetic DTM "
            f"cannot be written: {exc}. Install with "
            "'conda install -c conda-forge gdal'."
        )
    try:
        import numpy as np
    except ImportError as exc:                      # pragma: no cover
        raise Skip(f"numpy not importable: {exc}")

    n, px = _DTM_N, _DTM_PX_M
    gt = (-n / 2 * px, px, 0.0, n / 2 * px, 0.0, -px)

    xx, yy = np.meshgrid(np.arange(n), np.arange(n))
    r = np.hypot(xx - n / 2.0, yy - n / 2.0) * px
    z = 0.02 * (xx * px) + 50.0 * np.sin(2 * np.pi * xx / 97.0) * np.cos(
        2 * np.pi * yy / 89.0
    )
    z = z + np.where(r < 1500.0, -300.0 * (1.0 - (r / 1500.0) ** 2), 0.0)
    z = z.astype(np.float32)

    # Without a CRS the converter treats projected meters as degrees and the
    # polar stereographic path is never tested, and GDAL accepts an empty
    # projection without error. The WKT is a literal because ImportFromProj4
    # needs a working proj.db and returns an empty WKT when the PROJ database
    # and library do not match.
    srs = osr.SpatialReference()
    rc = srs.ImportFromWkt(_POLAR_STEREO_WKT)
    wkt = srs.ExportToWkt() if rc == 0 else ""
    if rc != 0 or "Polar_Stereographic" not in wkt:
        raise Skip(
            f"GDAL could not parse the south-polar-stereographic WKT "
            f"(ImportFromWkt returned {rc}, round-tripped WKT is {len(wkt)} "
            f"chars). Without a CRS the converter takes the unprojected "
            f"fallback path, so these checks would measure the wrong code."
        )

    ds = gdal.GetDriverByName("GTiff").Create(str(path), n, n, 1, gdal.GDT_Float32)
    ds.SetGeoTransform(gt)
    ds.SetProjection(wkt)
    band = ds.GetRasterBand(1)
    band.SetNoDataValue(-9999.0)
    band.WriteArray(z)
    ds.FlushCache()
    del ds

    # Read the CRS back, since SetProjection() does not report failure.
    check = gdal.Open(str(path))
    written = check.GetProjection() or ""
    del check
    if "Polar_Stereographic" not in written:
        raise Skip(
            f"the synthetic GeoTIFF at {path} came back without a polar "
            f"stereographic CRS ({len(written)} chars of WKT); GDAL accepted "
            f"the projection but did not store it."
        )


class Mesh:
    """The subset of a dtm_to_ply_delaunay PLY these checks need."""

    __slots__ = ("n_vertices", "n_faces", "lat", "lon", "elev", "radius",
                 "face_indices", "face_counts")


def _read_ply(path: Path) -> Mesh:
    """Read a binary little-endian PLY written by dtm_to_ply_delaunay.

    Vertex records are float64 x, y, z [m], float32 normal, float64 latitude,
    longitude [deg] and elevation [m]. Face records are a uchar count and three
    int32 indices.

    Raises
    ------
    AssertionError
        If the header has no terminator or element count, or the file length
        differs from the length the counts imply.
    """
    raw = path.read_bytes()
    marker = b"end_header\n"
    at = raw.find(marker)
    if at < 0:
        raise AssertionError(f"{path} has no PLY header terminator")
    header = raw[:at].decode("ascii", "replace")
    body_at = at + len(marker)

    def count(kind: str) -> int:
        for line in header.splitlines():
            if line.startswith(f"element {kind} "):
                return int(line.split()[-1])
        raise AssertionError(f"{path} header has no 'element {kind}'")

    m = Mesh()
    m.n_vertices = count("vertex")
    m.n_faces = count("face")

    # Vertex record: 3 float64 xyz, 3 float32 normal, 3 float64 lat/lon/elev
    vsize = 3 * 8 + 3 * 4 + 3 * 8
    m.lat, m.lon, m.elev, m.radius = [], [], [], []
    for i in range(m.n_vertices):
        off = body_at + i * vsize
        x, y, z = struct.unpack_from("<3d", raw, off)
        lat, lon, elev = struct.unpack_from("<3d", raw, off + 3 * 8 + 3 * 4)
        m.lat.append(lat)
        m.lon.append(lon)
        m.elev.append(elev)
        m.radius.append(math.sqrt(x * x + y * y + z * z))

    # Face record: uchar count and 3 int32
    foff = body_at + m.n_vertices * vsize
    m.face_indices, m.face_counts = [], []
    for i in range(m.n_faces):
        off = foff + i * (1 + 12)
        (cnt,) = struct.unpack_from("<B", raw, off)
        a, b, c = struct.unpack_from("<3i", raw, off + 1)
        m.face_counts.append(cnt)
        m.face_indices.append((a, b, c))

    expected = foff + m.n_faces * 13
    assert len(raw) == expected, (
        f"{path}: file is {len(raw)} bytes, header implies {expected} "
        f"({m.n_vertices} vertices, {m.n_faces} faces). A length check is the "
        f"only thing that catches a record-size mistake -- a wrong stride still "
        f"decodes to plausible numbers."
    )
    return m


def _geodesic_km(lat1, lon1, lat2, lon2, radius_m=MOON_RADIUS_M):
    """Return the haversine great-circle distance [km] between two points [deg].

    The sphere has radius ``radius_m`` [m].
    """
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat = p2 - p1
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    return 2.0 * radius_m * math.asin(math.sqrt(a)) / 1000.0


def _run_convert(args, out_name):
    """Convert the synthetic DTM with ``args`` into ``out_name`` in the scratch directory.

    Writes the DTM on first use. Raises :class:`Skip` without the binary and
    AssertionError on a nonzero exit or a missing output.

    Returns
    -------
    tuple
        ``(output path, CompletedProcess)``.
    """
    if not CONVERT_BIN.is_file() or not os.access(CONVERT_BIN, os.X_OK):
        raise Skip(
            f"missing binary: {CONVERT_BIN}. Build it with "
            f"'cmake --build build --target dtm_to_ply_delaunay -j' "
            f"(needs GDAL at configure time; see INSTALL.md 'DEM / DTM tools')."
        )
    work = _scratch()
    dtm = work / "synthetic_dtm.tif"
    if not dtm.is_file():
        _write_synthetic_dtm(dtm)
    out = work / out_name
    if out.exists():
        out.unlink()
    proc = subprocess.run(
        [str(CONVERT_BIN), str(dtm), str(out)] + [str(a) for a in args],
        capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, (
        f"dtm_to_ply_delaunay exited {proc.returncode}\n"
        f"--- stdout ---\n{proc.stdout[-2000:]}\n--- stderr ---\n{proc.stderr[-2000:]}"
    )
    assert out.is_file(), f"exit 0 but no output at {out}"
    return out, proc


def test_a_whole_dtm_converts_to_a_sane_mesh():
    """At --downsample 2 the converter reports a polar stereographic CRS and writes a valid mesh.

    The mesh has more than 1000 vertices, more faces than vertices, triangles
    only, indices in range, a radius spread within 1 m of the elevation
    spread, a smallest vertex radius within 2000 m of the body radius and
    every latitude at or below -89 deg.
    """
    out, proc = _run_convert(
        ["--downsample", 2, "--body-radius", MOON_RADIUS_M], "full.ply"
    )
    # The projected path must be taken, not the unprojected fallback.
    assert "Detected POLAR STEREOGRAPHIC projection" in proc.stdout, (
        "the converter did not recognize the fixture's CRS, so this ran the "
        "unprojected fallback path:\n" + proc.stdout[:1500]
    )
    m = _read_ply(out)

    assert m.n_vertices > 1000, f"only {m.n_vertices} vertices from a 400x400 DTM"
    assert m.n_faces > m.n_vertices, (
        f"{m.n_faces} faces for {m.n_vertices} vertices; a Delaunay "
        f"triangulation of an interior-dominated point set has roughly 2N"
    )
    assert set(m.face_counts) == {3}, "PLY must contain triangles only"

    lo = min(min(f) for f in m.face_indices)
    hi = max(max(f) for f in m.face_indices)
    assert lo >= 0 and hi < m.n_vertices, (
        f"face indices span [{lo}, {hi}] against {m.n_vertices} vertices"
    )

    # Vertices lie at body_radius + elevation, so the radius spread equals the
    # elevation spread unless a unit or datum is wrong.
    r_span = max(m.radius) - min(m.radius)
    e_span = max(m.elev) - min(m.elev)
    assert abs(r_span - e_span) < 1.0, (
        f"radius spread {r_span:.2f} m does not match elevation spread "
        f"{e_span:.2f} m; body radius or units are wrong"
    )
    assert MOON_RADIUS_M - 2000 < min(m.radius) < MOON_RADIUS_M + 2000, (
        f"vertex radii near {min(m.radius):.0f} m, expected ~{MOON_RADIUS_M:.0f}"
    )
    assert all(lat <= -89.0 for lat in m.lat), (
        "a south-polar DTM must not produce vertices outside the polar cap"
    )


def test_roi_flags_actually_restrict_the_extent_and_grade_the_density():
    """The ROI options bound the mesh, cap the points and grade the density.

    Every ROI vertex lies within 2 km (+1e-6 km) of the ROI center while the
    full mesh reaches beyond 3 km, the vertex count is at most 8000, and the
    vertex density inside 0.6 km exceeds 10 times the density at 1.5-2 km.
    """
    full, _ = _run_convert(
        ["--downsample", 2, "--body-radius", MOON_RADIUS_M], "full.ply"
    )
    roi, _ = _run_convert(
        [
            "--downsample", 1,
            "--body-radius", MOON_RADIUS_M,
            "--roi-center", _ROI_LAT, _ROI_LON,
            "--roi-radius", _ROI_RADIUS_KM,
            "--roi-max-points", _ROI_MAX_POINTS,
            "--roi-core-frac", _ROI_CORE_FRAC,
        ],
        "roi.ply",
    )
    mf = _read_ply(full)
    mr = _read_ply(roi)

    dist = [_geodesic_km(_ROI_LAT, _ROI_LON, la, lo) for la, lo in zip(mr.lat, mr.lon)]
    assert max(dist) <= _ROI_RADIUS_KM + 1e-6, (
        f"--roi-radius {_ROI_RADIUS_KM} km did not bound the mesh: farthest "
        f"vertex is {max(dist):.4f} km out"
    )

    # The full mesh must reach past the cutoff for the bound to mean anything.
    dist_full = [_geodesic_km(_ROI_LAT, _ROI_LON, la, lo)
                 for la, lo in zip(mf.lat, mf.lon)]
    assert max(dist_full) > _ROI_RADIUS_KM * 1.5, (
        "the unrestricted mesh does not extend past the ROI radius, so this "
        "test could not tell a working ROI from a no-op"
    )

    assert mr.n_vertices <= _ROI_MAX_POINTS, (
        f"--roi-max-points {_ROI_MAX_POINTS} exceeded: {mr.n_vertices} vertices"
    )

    # --roi-core-frac 0.3 of 2 km keeps the inner 0.6 km at full resolution,
    # and --density-exp (default 2.0) thins the points outward from there.
    core_r = _ROI_RADIUS_KM * _ROI_CORE_FRAC
    rim_lo, rim_hi = _ROI_RADIUS_KM * 0.75, _ROI_RADIUS_KM
    core_n = sum(1 for d in dist if d < core_r)
    rim_n = sum(1 for d in dist if rim_lo <= d < rim_hi)
    core_density = core_n / (math.pi * core_r ** 2)
    rim_density = rim_n / (math.pi * (rim_hi ** 2 - rim_lo ** 2))
    assert core_n > 0, "the protected core is empty"
    assert core_density > 10.0 * max(rim_density, 1e-9), (
        f"density is not graded: core {core_density:.1f} verts/km^2 vs rim "
        f"{rim_density:.1f} verts/km^2. --roi-core-frac / --density-exp are "
        f"the substitute for the unimplemented refiner, so they must bite."
    )


def test_the_same_command_twice_gives_the_same_mesh():
    """Two runs with the same ROI arguments write identical files.

    The thinning RNG has a fixed seed.
    """
    args = [
        "--downsample", 1,
        "--body-radius", MOON_RADIUS_M,
        "--roi-center", _ROI_LAT, _ROI_LON,
        "--roi-radius", _ROI_RADIUS_KM,
        "--roi-max-points", _ROI_MAX_POINTS,
        "--roi-core-frac", _ROI_CORE_FRAC,
    ]
    a, _ = _run_convert(args, "repeat_a.ply")
    b, _ = _run_convert(args, "repeat_b.ply")
    assert a.read_bytes() == b.read_bytes(), (
        "two identical invocations produced different meshes; the fixed RNG "
        "seed is what makes DEM-derived meshes reproducible"
    )


def test_conversion_refuses_instead_of_writing_an_empty_mesh():
    """An ROI that selects no points fails the conversion and writes no file.

    The ROI is centered at 45 N on the south-polar raster. The converter exits
    nonzero, its output contains "empty" and no "nan", and no file is written.
    The GUI keys on the exit code, so an empty mesh written with exit 0
    would be loaded as a converted result.
    """
    if not CONVERT_BIN.is_file() or not os.access(CONVERT_BIN, os.X_OK):
        raise Skip(
            f"missing binary: {CONVERT_BIN}. Build it with "
            f"'cmake --build build --target dtm_to_ply_delaunay -j'."
        )
    work = _scratch()
    dtm = work / "synthetic_dtm.tif"
    if not dtm.is_file():
        _write_synthetic_dtm(dtm)
    out = work / "should_not_exist.ply"
    if out.exists():
        out.unlink()

    proc = subprocess.run(
        [
            str(CONVERT_BIN), str(dtm), str(out),
            "--body-radius", str(MOON_RADIUS_M),
            # A northern latitude on a south-polar raster selects no points.
            "--roi-center", "45.0", "30.0",
            "--roi-radius", "1.0",
        ],
        capture_output=True, text=True, timeout=600,
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode != 0, (
        "dtm_to_ply_delaunay exited 0 on an ROI that selects no points.\n"
        + combined[-1500:]
    )
    assert not out.exists(), (
        f"an empty mesh was written to {out}; callers cannot distinguish it "
        f"from a real one without opening it"
    )
    assert "empty" in combined.lower(), (
        "the refusal must say the mesh was empty:\n" + combined[-1500:]
    )
    assert "nan" not in combined.lower(), (
        "the sliver statistic divided by zero faces:\n" + combined[-1500:]
    )


TESTS = [
    # 1. flag coverage and wiring: no binaries, no GDAL, no Qt
    test_every_flag_the_gui_emits_is_implemented_by_the_converter,
    test_the_dead_flag_still_announces_itself,
    test_the_unimplemented_refiner_stays_removed,
    test_the_nav_rail_still_offers_the_three_surviving_pages,
    test_the_runner_prefers_the_in_repo_build_directory,
    test_the_missing_binary_message_names_the_build_target_and_gdal,
    # 2. synthetic-DTM smoke: needs build/bin and osgeo
    test_a_whole_dtm_converts_to_a_sane_mesh,
    test_roi_flags_actually_restrict_the_extent_and_grade_the_density,
    test_the_same_command_twice_gives_the_same_mesh,
    # 3. a request that cannot be honored must fail, never write an empty mesh
    test_conversion_refuses_instead_of_writing_an_empty_mesh,
]


def _pytest_wrap():
    """Under pytest, replace each test with a wrapper.

    The wrapper turns :class:`Skip` into ``pytest.skip``.
    """
    try:
        import pytest
    except ImportError:
        return
    def make(fn):
        def wrapper():
            try:
                fn()
            except Skip as exc:
                pytest.skip(str(exc))
        wrapper.__name__ = fn.__name__
        wrapper.__doc__ = fn.__doc__
        return wrapper

    for fn in TESTS:
        globals()[fn.__name__] = make(fn)


_pytest_wrap()


def main():
    """Run every test, print PASS, SKIP, FAIL or ERROR and a summary.

    Returns 1 on any failure, else 0.
    """
    failures = skipped = 0
    # TESTS holds the unwrapped originals (it is built before _pytest_wrap
    # rebinds the module globals), so Skip arrives here as an exception.
    for test in TESTS:
        try:
            test()
        except Skip as exc:
            skipped += 1
            print(f"SKIP {test.__name__}: {exc}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {test.__name__}\n     {exc}")
        except Exception as exc:                       # noqa: BLE001
            failures += 1
            print(f"ERROR {test.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {test.__name__}")
    total = len(TESTS)
    print(f"\n[test_dem_tools] {total - failures - skipped}/{total} passed, "
          f"{skipped} skipped")
    if _SCRATCH:
        shutil.rmtree(_SCRATCH, ignore_errors=True)
    if skipped == total:
        print("[test_dem_tools] SKIPPED ENTIRELY -- proved NOTHING here.")
    if skipped:
        print(f"[test_dem_tools] {skipped} check(s) could not run -- see the "
              f"SKIP lines above; they are not passes.")
    if failures:
        print("[test_dem_tools] FAIL")
        return 1
    print("[test_dem_tools] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
