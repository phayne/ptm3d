#!/usr/bin/env python3
"""Tests that the DEM tools turn a stored raster value into the same height in meters.

The rule is implemented in scripts/dem_elevation.py and in
src/cpp/tools/dem_elevation.h. The rule checks run every case of
scripts/dem_elevation_cases.tsv and scripts/dem_elevation_pds_cases.tsv through
the Python rule (no GDAL needed) and through the C++ test binary
test_dem_elevation. The end-to-end checks write synthetic GeoTIFFs with GDAL
and run dtm_to_ply_delaunay (south-polar 120 x 120 rasters with Int16, Float32
meter, unlabeled kilometer and PDS JPEG 2000 label inputs) and
dem_mesh_generator (global 36 x 72 rasters, Float32 meters, Int16 with and
without a scale). Binaries come from build/bin or from
``$PTM_DEM_TOOLS_BIN_DIR``. A missing binary, GDAL or numpy makes a check SKIP
with the reason. Run directly, the script prints ok, SKIP or FAIL per check and
exits 1 if any check failed. It also runs under pytest, where a skip becomes
``pytest.skip``.

    python3 src/python/tests/test_dem_elevation_rule.py
"""
from __future__ import annotations

import atexit
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dem_elevation  # noqa: E402
import test_dem_tools as tdt  # noqa: E402  (synthetic-DTM WKT and PLY reader)

_TMP = []
atexit.register(lambda: [shutil.rmtree(d, ignore_errors=True) for d in _TMP])
BIN_DIR = Path(os.environ.get("PTM_DEM_TOOLS_BIN_DIR", REPO_ROOT / "build" / "bin"))
CASES = REPO_ROOT / "scripts" / "dem_elevation_cases.tsv"
PDS_CASES = REPO_ROOT / "scripts" / "dem_elevation_pds_cases.tsv"
R = 1737400.0


class Skip(Exception):
    """A check that cannot run here, as distinct from one that failed."""
    pass


def _bin(name):
    """Return the path of executable ``name`` in BIN_DIR, or raise :class:`Skip`."""
    p = BIN_DIR / name
    if not p.is_file() or not os.access(p, os.X_OK):
        raise Skip(f"missing binary: {p}. Build it with 'cmake --build build --target {name}'.")
    return p


def _gdal():
    """Return ``(gdal, osr, numpy)`` with GDAL exceptions on, or raise :class:`Skip`."""
    try:
        from osgeo import gdal, osr
        import numpy as np
    except ImportError as exc:
        raise Skip(f"GDAL Python bindings or numpy not importable: {exc}")
    gdal.UseExceptions()
    return gdal, osr, np


def _cases():
    """Return the rows of dem_elevation_cases.tsv as lists of 11 strings.

    Blank lines and comment lines are skipped.
    """
    out = []
    for line in CASES.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        c = line.split("\t")
        assert len(c) == 11, f"malformed case line: {line!r}"
        out.append(c)
    return out


# ---------------------------------------------------------------- the rule
def test_python_rule_matches_the_case_table():
    """dem_elevation.resolve gives each table row's scale and offset, or raises for ERROR rows.

    Values match to 1e-9 times max(1, |expected|).
    """
    o = (lambda s: None if s == "-" else float(s))
    bad = []
    for c in _cases():
        try:
            t = dem_elevation.resolve(o(c[1]), o(c[2]), "" if c[3] == "-" else c[3], c[4] == "1",
                                      o(c[5]), o(c[6]), float(c[7]))
            ok = (c[8] == "OK" and abs(t.scale - float(c[9])) <= 1e-9 * max(1, abs(float(c[9])))
                  and abs(t.offset - float(c[10])) <= 1e-9 * max(1, abs(float(c[10]))))
            got = f"OK {t.scale:g} {t.offset:g}"
        except dem_elevation.DemElevationError:
            ok, got = c[8] == "ERROR", "ERROR"
        if not ok:
            bad.append(f"{c[0]}: got {got}, expected {c[8]} {c[9]} {c[10]}")
    assert not bad, "Python rule disagrees with the case table:\n  " + "\n  ".join(bad)


def test_python_pds_keywords_match_the_case_table():
    """pds_number_from_json gives each PDS table row's value, None for NONE, or raises for ERROR.

    Values match to 1e-9.
    """
    bad = []
    for line in PDS_CASES.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, key, text, expect = line.split("\t")
        try:
            v = dem_elevation.pds_number_from_json(text, key)
            got = "NONE" if v is None else v
            ok = (v is None and expect == "NONE") or (
                v is not None and expect not in ("NONE", "ERROR") and abs(v - float(expect)) < 1e-9)
        except dem_elevation.DemElevationError:
            got, ok = "ERROR", expect == "ERROR"
        if not ok:
            bad.append(f"{name}: got {got}, expected {expect}")
    assert not bad, "PDS keyword reading disagrees with the case table:\n  " + "\n  ".join(bad)


def test_cpp_rule_matches_the_case_table():
    """test_dem_elevation exits 0 on both tables and prints PASS with the total case count."""
    exe = _bin("test_dem_elevation")
    proc = subprocess.run([str(exe), str(CASES), str(PDS_CASES)], capture_output=True, text=True,
                          timeout=60)
    assert proc.returncode == 0, f"C++ rule disagrees with the case table:\n{proc.stdout}{proc.stderr}"
    n_pds = sum(1 for l in PDS_CASES.read_text().splitlines() if l.strip() and not l.startswith("#"))
    assert f"PASS ({len(_cases()) + n_pds} cases)" in proc.stdout, proc.stdout


# ------------------------------------------------------ dtm_to_ply_delaunay
N, PX = 120, 20.0      # pixels per side and pixel size [m]: a 2.4 km square at the south pole


def _dn_grid(np):
    """Return an N x N Int16 test pattern of stored values from 162 to 1052."""
    xx, yy = np.meshgrid(np.arange(N), np.arange(N))
    return (400 + 3 * xx - 2 * yy + 50 * ((xx * yy) % 7)).astype(np.int16)


def _write_polar(path, array, gdal_type, scale=None, offset=None, nodata=None):
    """Write ``array`` as a south-polar stereographic GeoTIFF centered on the pole.

    Band scale, offset and nodata are set only when given.
    """
    gdal, osr, np = _gdal()
    ds = gdal.GetDriverByName("GTiff").Create(str(path), N, N, 1, gdal_type)
    ds.SetGeoTransform((-N / 2 * PX, PX, 0.0, N / 2 * PX, 0.0, -PX))
    srs = osr.SpatialReference()
    srs.ImportFromWkt(tdt._POLAR_STEREO_WKT)
    ds.SetProjection(srs.ExportToWkt())
    b = ds.GetRasterBand(1)
    if scale is not None:
        b.SetScale(scale)
    if offset is not None:
        b.SetOffset(offset)
    if nodata is not None:
        b.SetNoDataValue(nodata)
    b.WriteArray(array)
    ds.FlushCache()
    del ds


def _convert(src, out, extra=()):
    """Run dtm_to_ply_delaunay on ``src`` and return the CompletedProcess.

    The arguments are ``--body-radius R --no-qc`` followed by ``extra``.
    """
    exe = _bin("dtm_to_ply_delaunay")
    return subprocess.run([str(exe), str(src), str(out), "--body-radius", str(R), "--no-qc"]
                          + list(extra), capture_output=True, text=True, timeout=600)


def _check_radii(mesh, label):
    """Assert |XYZ| = R + elevation to 1e-3 m at every vertex."""
    bad = [i for i in range(mesh.n_vertices)
           if abs(mesh.radius[i] - (R + mesh.elev[i])) > 1e-3]
    assert not bad, f"{label}: |XYZ| != R + elevation at {len(bad)} vertices"


def _dtm_case(tag, array, gdal_type, scale, offset, expected_shift, extra=()):
    """Convert a polar raster and compare vertex heights with stored * scale + shift.

    The converter must exit 0, the radii must pass :func:`_check_radii`, and
    the sorted vertex heights must match the sorted expected heights to 1e-2 m.

    Parameters
    ----------
    tag : str
        File stem and label.
    array : ndarray
        Stored values.
    gdal_type : int
        GDAL band data type.
    scale, offset : float or None
        Band metadata written to the file. A None scale counts as 1.
    expected_shift : float
        Height added to stored * scale in the expected result [m].
    extra : sequence of str, optional
        Further converter arguments.

    Returns
    -------
    subprocess.CompletedProcess
        The converter run.
    """
    gdal, _, np = _gdal()
    with tempfile.TemporaryDirectory() as td:
        src, out = Path(td) / f"{tag}.tif", Path(td) / f"{tag}.ply"
        _write_polar(src, array, gdal_type, scale, offset)
        proc = _convert(src, out, extra)
        assert proc.returncode == 0, f"{tag}: exit {proc.returncode}\n{proc.stdout[-1500:]}{proc.stderr[-1500:]}"
        mesh = tdt._read_ply(out)
    _check_radii(mesh, tag)
    stored = np.asarray(array, dtype=np.float64)
    expect = (stored * (scale if scale is not None else 1.0)) + expected_shift
    # The mesh keeps every grid point at --downsample 1 (no ROI): compare the sets.
    got = np.sort(np.asarray(mesh.elev))
    want = np.sort(expect.ravel())
    assert got.size == want.size, f"{tag}: {got.size} vertices, expected {want.size}"
    err = np.abs(got - want).max()
    assert err < 1e-2, (f"{tag}: vertex heights differ from stored*scale + {expected_shift:g} "
                        f"by up to {err:.3f} m (median shift {np.median(got - want):.3f} m)")
    return proc


def test_dtm_reference_radius_above_the_body_radius_is_kept():
    """Int16, scale 0.5 and offset R + 600 m give heights DN * 0.5 + 600 m.

    The log names the scale as coming from the file metadata.
    """
    gdal, _, np = _gdal()
    proc = _dtm_case("lola_r_plus_600", _dn_grid(np), gdal.GDT_Int16, 0.5, R + 600.0, 600.0)
    assert "Elevation: height (m) = stored value * 0.5 [file metadata]" in proc.stdout, \
        "the log must say which scale and offset were used and where they came from"


def test_dtm_lola_style_label_is_unchanged():
    """Int16, scale 0.5 and offset R give heights DN * 0.5."""
    gdal, _, np = _gdal()
    _dtm_case("lola_r", _dn_grid(np), gdal.GDT_Int16, 0.5, R, 0.0)


def test_dtm_float_meters_without_metadata_is_unchanged():
    """A Float32 raster with no scale or offset gives its stored values as heights."""
    gdal, _, np = _gdal()
    _dtm_case("float_m", _dn_grid(np).astype(np.float32) * 0.5, gdal.GDT_Float32, None, None, 0.0)


def test_dtm_kilometers_without_a_unit_stop_with_an_error():
    """Kilometer heights with offset 1737.4 and no unit stop with an error.

    The converter exits nonzero, writes no mesh and names kilometers.

    With ``--elev-scale 1000 --elev-offset 0`` the same file converts to the
    heights in meters (to 1e-2 m).
    """
    gdal, _, np = _gdal()
    with tempfile.TemporaryDirectory() as td:
        src, out = Path(td) / "km.tif", Path(td) / "km.ply"
        _write_polar(src, _dn_grid(np).astype(np.float32) / 1000.0, gdal.GDT_Float32, 1.0, 1737.4)
        proc = _convert(src, out)
        assert proc.returncode != 0 and not out.exists(), (
            f"a kilometer raster without a unit was converted (exit {proc.returncode}); "
            f"its heights would be 1000x too small\n{proc.stdout[-800:]}")
        assert "kilometers" in proc.stderr, proc.stderr
        # An explicit scale and offset convert it.
        proc = _convert(src, out, ["--elev-scale", "1000", "--elev-offset", "0"])
        assert proc.returncode == 0, proc.stderr[-800:]
        mesh = tdt._read_ply(out)
        want = np.sort((_dn_grid(np).astype(np.float32) / 1000.0).astype(np.float64).ravel() * 1000)
        assert np.abs(np.sort(mesh.elev) - want).max() < 1e-2


_JP2_LABEL = """PDS_VERSION_ID            = "PDS3"
DATA_SET_ID               = "SYNTHETIC"
TARGET_NAME               = MOON
OBJECT                    = COMPRESSED_FILE
FILE_NAME                 = "TEST.JP2"
RECORD_TYPE               = UNDEFINED
ENCODING_TYPE             = "JP2"
  UNIT                    = METER
  SCALING_FACTOR          = 0.5
  OFFSET                  = {offset}
  UNCOMPRESSED_FILE_NAME  = "TEST.IMG"
END_OBJECT                = COMPRESSED_FILE
OBJECT                    = UNCOMPRESSED_FILE
FILE_NAME                 = "TEST.IMG"
RECORD_TYPE               = FIXED_LENGTH
FILE_RECORDS              = {n}
RECORD_BYTES              = {nb}
^IMAGE                    = "TEST.IMG"
  OBJECT                  = IMAGE
    NAME                  = HEIGHT
    LINES                 = {n}
    LINE_SAMPLES          = {n}
    SAMPLE_TYPE           = LSB_INTEGER
    SAMPLE_BITS           = 16
    UNIT                  = METER
    SCALING_FACTOR        = 0.5
    OFFSET                = {offset}
  END_OBJECT              = IMAGE
END_OBJECT                = UNCOMPRESSED_FILE
OBJECT                    = IMAGE_MAP_PROJECTION
 MAP_PROJECTION_TYPE          = "POLAR STEREOGRAPHIC"
 A_AXIS_RADIUS                = 1737.4 <km>
 B_AXIS_RADIUS                = 1737.4 <km>
 C_AXIS_RADIUS                = 1737.4 <km>
 CENTER_LATITUDE              = -90 <deg>
 CENTER_LONGITUDE             = 0 <deg>
 LINE_FIRST_PIXEL             = 1
 LINE_LAST_PIXEL              = {n}
 SAMPLE_FIRST_PIXEL           = 1
 SAMPLE_LAST_PIXEL            = {n}
 MAP_PROJECTION_ROTATION      = 0.0
 MAP_SCALE                    = {km_per_px} <km/pix>
 LINE_PROJECTION_OFFSET       = {c} <pix>
 SAMPLE_PROJECTION_OFFSET     = {c} <pix>
 COORDINATE_SYSTEM_TYPE       = "BODY-FIXED ROTATING"
END_OBJECT                    = IMAGE_MAP_PROJECTION
END
"""


def test_dtm_jpeg2000_label_keywords_are_read():
    """A PDS label over a JPEG 2000 file gives heights DN * 0.5 + 600 m.

    The label carries scale 0.5 and offset R + 600 m.

    Skips when GDAL has no JP2OpenJPEG driver, or after the height check when
    GDAL reads the label scale itself, since then the label-keyword fallback
    was not exercised.
    """
    gdal, _, np = _gdal()
    if gdal.GetDriverByName("JP2OpenJPEG") is None:
        raise Skip("GDAL has no JP2OpenJPEG driver, so the JPEG 2000 file cannot be written")
    dn = _dn_grid(np)
    with tempfile.TemporaryDirectory() as td:
        mem = gdal.GetDriverByName("MEM").Create("", N, N, 1, gdal.GDT_Int16)
        mem.GetRasterBand(1).WriteArray(dn)
        jp2 = gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(
            str(Path(td) / "TEST.JP2"), mem, options=["REVERSIBLE=YES", "QUALITY=100"])
        jp2 = None  # flush and close
        lbl = Path(td) / "TEST_JP2.LBL"
        lbl.write_text(_JP2_LABEL.format(offset=f"{R + 600.0:.1f}", n=N, nb=2 * N,
                                         km_per_px=PX / 1000.0, c=N / 2 - 0.5))
        chk = gdal.Open(str(lbl))
        gdal_scale = chk.GetRasterBand(1).GetScale()
        chk = None
        out = Path(td) / "jp2.ply"
        proc = _convert(lbl, out)
        assert proc.returncode == 0, f"exit {proc.returncode}\n{proc.stdout[-800:]}{proc.stderr[-800:]}"
        mesh = tdt._read_ply(out)
    _check_radii(mesh, "jp2 label")
    want = np.sort(dn.astype(np.float64).ravel() * 0.5 + 600.0)
    err = np.abs(np.sort(np.asarray(mesh.elev)) - want).max()
    assert err < 1e-2, f"jp2 label: heights differ from DN*0.5 + 600 by up to {err:.3f} m"
    # Newer GDAL reads the scale and offset from this label itself, so the
    # fallback to the label keywords was not exercised: report a skip.
    if gdal_scale is not None:
        raise Skip(f"GDAL {gdal.__version__} reports the label scale ({gdal_scale}) itself; "
                   "heights checked, but the label-keyword fallback was not exercised")


# ------------------------------------------------------- dem_mesh_generator
def _write_global(path, array, gdal_type, scale=None, offset=None):
    """Write ``array`` as a global GeoTIFF covering longitude 0-360 and latitude 90 to -90 deg."""
    gdal, _, _ = _gdal()
    ny, nx = array.shape
    ds = gdal.GetDriverByName("GTiff").Create(str(path), nx, ny, 1, gdal_type)
    ds.SetGeoTransform((0.0, 360.0 / nx, 0.0, 90.0, 0.0, -180.0 / ny))
    b = ds.GetRasterBand(1)
    if scale is not None:
        b.SetScale(scale)
    if offset is not None:
        b.SetOffset(offset)
    b.WriteArray(array)
    ds.FlushCache()
    del ds


def _read_topo(path):
    """Read a PTMTOPO file and return ``(vertices (n, 3) [m], elevation (n,) [m])``.

    Layout read: "PTMTOPO", uint64 vertex and face counts at byte 11, float64
    vertices from byte 27, int32 face triples, then float64 elevations.
    """
    import numpy as np
    raw = Path(path).read_bytes()
    assert raw[:7] == b"PTMTOPO", f"{path}: not a PTMTOPO file"
    nv, nf = struct.unpack_from("<QQ", raw, 11)
    at = 27
    verts = np.frombuffer(raw, "<f8", nv * 3, at).reshape(nv, 3)
    at += nv * 24 + nf * 12
    elev = np.frombuffer(raw, "<f8", nv, at)
    return verts, elev


def _dem_mesh(tag, array, gdal_type, scale=None, offset=None, extra=()):
    """Run dem_mesh_generator on a global raster at minimum and maximum resolution 2.

    Arguments are ``<tif> <outdir> 2 2 R`` plus ``extra`` (elevation scale and
    offset). The temporary directory is removed at exit.

    Returns
    -------
    tuple
        ``(CompletedProcess, path of topo_moon_ico2.bin)``.
    """
    exe = _bin("dem_mesh_generator")
    td = tempfile.mkdtemp(prefix="ptm_dem_mesh_")
    _TMP.append(td)
    src, outdir = Path(td) / f"{tag}_moon.tif", Path(td) / "out"
    _write_global(src, array, gdal_type, scale, offset)
    proc = subprocess.run([str(exe), str(src), str(outdir), "2", "2", str(R)] + list(extra),
                          capture_output=True, text=True, timeout=600)
    return proc, outdir / "topo_moon_ico2.bin"


def _assert_heights(tag, proc, topo, want_m):
    """Assert exit 0 and heights of ``want_m`` in the topo file.

    Stored heights equal ``want_m`` and vertex radii equal R + ``want_m``,
    both to 1e-6 m.
    """
    import numpy as np
    assert proc.returncode == 0, f"{tag}: exit {proc.returncode}\n{proc.stdout[-1500:]}{proc.stderr[-800:]}"
    verts, elev = _read_topo(topo)
    r = np.linalg.norm(verts, axis=1)
    assert np.abs(elev - want_m).max() < 1e-6, (
        f"{tag}: stored heights {elev.min():.3f}..{elev.max():.3f} m, expected {want_m} m")
    assert np.abs(r - (R + want_m)).max() < 1e-6, (
        f"{tag}: vertex radii R + {r.min() - R:.3f}..{r.max() - R:.3f} m, expected R + {want_m} m")


def test_dem_mesh_float_meters_are_not_halved():
    """A Float32 raster of 1000 m with no scale metadata gives heights of 1000 m."""
    _, _, np = _gdal()
    gdal = _gdal()[0]
    proc, topo = _dem_mesh("float_m", np.full((36, 72), 1000.0, np.float32), gdal.GDT_Float32)
    _assert_heights("float_m", proc, topo, 1000.0)


def test_dem_mesh_scaled_integers_use_the_file_scale():
    """Int16 value 2000 with scale 0.5 and offset R gives heights of 1000 m."""
    gdal, _, np = _gdal()
    proc, topo = _dem_mesh("int_scaled", np.full((36, 72), 2000, np.int16), gdal.GDT_Int16, 0.5, R)
    _assert_heights("int_scaled", proc, topo, 1000.0)


def test_dem_mesh_integers_without_a_scale_stop_with_an_error():
    """Int16 with no scale exits nonzero and writes no topo file.

    With an elevation_scale argument of 0.5 the same file gives 1000 m.
    """
    gdal, _, np = _gdal()
    proc, topo = _dem_mesh("int_bare", np.full((36, 72), 2000, np.int16), gdal.GDT_Int16)
    assert proc.returncode != 0 and not topo.exists(), (
        f"an Int16 raster without scale metadata was meshed (exit {proc.returncode}) with an "
        f"assumed scale\n{proc.stdout[-800:]}")
    proc, topo = _dem_mesh("int_bare_explicit", np.full((36, 72), 2000, np.int16),
                           gdal.GDT_Int16, extra=["0.5"])
    _assert_heights("int_bare_explicit", proc, topo, 1000.0)


TESTS = [
    test_python_rule_matches_the_case_table,
    test_python_pds_keywords_match_the_case_table,
    test_cpp_rule_matches_the_case_table,
    test_dtm_reference_radius_above_the_body_radius_is_kept,
    test_dtm_lola_style_label_is_unchanged,
    test_dtm_float_meters_without_metadata_is_unchanged,
    test_dtm_kilometers_without_a_unit_stop_with_an_error,
    test_dtm_jpeg2000_label_keywords_are_read,
    test_dem_mesh_float_meters_are_not_halved,
    test_dem_mesh_scaled_integers_use_the_file_scale,
    test_dem_mesh_integers_without_a_scale_stop_with_an_error,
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
    """Run every test, print ok, SKIP or FAIL and a summary, and return 1 if any failed, else 0."""
    fails = skips = 0
    for t in TESTS:
        try:
            t()
            print(f"ok:   {t.__name__}")
        except Skip as e:
            skips += 1
            print(f"SKIP: {t.__name__}: {e}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL: {t.__name__}: {e}")
    print(f"{len(TESTS) - fails - skips} passed, {fails} failed, {skips} skipped")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
