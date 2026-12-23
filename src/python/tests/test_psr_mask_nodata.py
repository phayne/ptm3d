#!/usr/bin/env python3
"""Tests that ``psr_mask.tif`` writes no data, not a class, for a facet with no value.

``scripts/ptm3d_stats_to_cog.py`` classifies ``direct_solar_max`` against
``--psr-threshold``. A bare ``dmax < threshold`` turns NaN into 0 (not
permanently shadowed), so the classifier ``ptm_cog.psr_mask_values`` must
return NaN for every non-finite input and the raster must hold nodata there.
The checks build a synthetic 60 x 60 vertex patch at an invented polar
location with a shadowed central block, set 100 facets inside the block to
NaN, run the converter in-process, and read ``psr_mask.tif`` back with
rasterio (the writer uses osgeo.gdal). They cover unresolved facets (linear and
idw interpolation), a clean patch that still carries both classes, the raw
nodata value under both nodata conventions, the classifier on numpy alone,
``--resume`` over a stale mask, and rejection of a non-finite
``--psr-threshold`` and of a non-finite or negative
``--psr-clip-radius-km``. A check that lacks numpy, rasterio, scipy
or the converter is reported as SKIP. The script prints PASS, SKIP or FAIL per
check and exits 1 if any check failed, 0 otherwise.

Run directly::

    python3 src/python/tests/test_psr_mask_nodata.py
"""

from __future__ import annotations

import importlib.util
import math
import struct
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

CONVERTER = REPO_ROOT / "scripts" / "ptm3d_stats_to_cog.py"

#: Lunar radius [m], passed to the converter so body detection plays no part.
BODY_RADIUS_M = 1737400.0

#: Invented patch center [deg]. Poleward of 70 deg so the converter uses its
#: polar stereographic grid, and off the pole so longitudes are well defined.
FIXTURE_LAT_DEG = -80.0
FIXTURE_LON_DEG = 20.0

#: Vertices per side, half-width of the patch [m] and raster pixel size [m].
#: The vertex spacing is about 51 m, so a 5 m pixel over a facet centroid
#: takes its value from that facet and not from a blend with its neighbors.
PATCH_N = 60
PATCH_HALF_M = 1500.0
PIXEL_M = 5.0

#: direct_solar_max on lit and on shadowed facets [W m^-2], far on either
#: side of the default 1.0 threshold.
LIT_W_M2 = 500.0
SHADOWED_W_M2 = 0.0

#: Number of shadowed facets set to NaN.
N_POISONED = 100


class Skip(Exception):
    """A check that cannot run here, as distinct from one that failed."""


FAILURES: list = []
SKIPS: list = []
PASSES: list = []


def check(name, fn, *args):
    """Run one check, print PASS, SKIP or FAIL, and record it.

    Parameters
    ----------
    name : str
        Label printed and recorded.
    fn : callable
        Check function. Its return value is printed as the PASS detail.
        :class:`Skip` records a skip, any other exception a failure.
    *args
        Passed to ``fn``.
    """
    try:
        detail = fn(*args)
    except Skip as exc:
        SKIPS.append(f"{name}: {exc}")
        print(f"SKIP {name} :: {exc}", flush=True)
    except AssertionError as exc:
        FAILURES.append(f"{name}: {exc}")
        print(f"FAIL {name} :: {exc}", flush=True)
    except Exception as exc:                                    # noqa: BLE001
        FAILURES.append(f"{name}: {type(exc).__name__}: {exc}")
        print(f"FAIL {name} :: {type(exc).__name__}: {exc}", flush=True)
    else:
        PASSES.append(name)
        print(f"PASS {name} :: {detail or ''}", flush=True)


def _need(module):
    """Import and return ``module``, or raise :class:`Skip` if it cannot be imported."""
    try:
        return __import__(module)
    except Exception as exc:                                    # noqa: BLE001
        raise Skip(f"{module} is not importable here ({exc})")


def _rule():
    """Return ``ptm_cog.psr_mask_values``, imported with numpy alone.

    The converter script exits 2 at import without rasterio, so the classifier
    is taken from ``ptm_cog`` instead. Missing numpy is a skip. A failed
    ``ptm_cog`` import or a missing function is an AssertionError.
    """
    _need("numpy")
    # A failure, not a skip: this is the check that runs where the raster
    # stack is not installed, so skipping it would leave the rule unchecked.
    try:
        import ptm_cog
    except Exception as exc:                                    # noqa: BLE001
        raise AssertionError(
            f"ptm_cog could not be imported even though numpy is present, so "
            f"the PSR rule cannot be checked at all: {type(exc).__name__}: "
            f"{exc}")
    fn = getattr(ptm_cog, "psr_mask_values", None)
    assert fn is not None, (
        "ptm_cog has no psr_mask_values(); the PSR rule is still a bare "
        "comparison somewhere and an unresolved facet is still forced into "
        "one of the two classes")
    return fn


def _converter():
    """Import ``scripts/ptm3d_stats_to_cog.py`` as a module and return it.

    Raises :class:`Skip` without rasterio, without the script, or when the
    script exits at import.
    """
    _need("rasterio")
    if not CONVERTER.is_file():
        raise Skip(f"{CONVERTER} does not exist in this checkout")
    spec = importlib.util.spec_from_file_location(
        "ptm3d_stats_to_cog_under_test", CONVERTER)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except SystemExit as exc:      # the module exits 2 without rasterio
        raise Skip(f"the converter refused to import here (exit {exc.code})")
    return mod


# ---------------------------------------------------------------------------
# The synthetic run
# ---------------------------------------------------------------------------

def _patch(root, poison=True):
    """Write a synthetic results directory with ``mesh.ply`` and ``direct_solar_max.bin``.

    The mesh is ascii PLY and the statistic lies under ``statistics/``.

    ``direct_solar_max`` is LIT_W_M2 except on the central block (|east| and
    |north| < 700 m), which is SHADOWED_W_M2. With ``poison``, N_POISONED
    facets inside |east|, |north| < 450 m are set to NaN.

    Parameters
    ----------
    root : str or Path
        Directory to write into.
    poison : bool, optional
        Set the selected shadowed facets to NaN. Default True.

    Returns
    -------
    tuple
        ``(mesh_path, stats_dir, lat, lon, shadowed_idx, poisoned_idx,
        lit_interior)``. ``lat`` and ``lon`` are facet centroid coordinates
        [deg]. ``poisoned_idx`` is empty when ``poison`` is False.
        ``lit_interior`` are lit facets in the ring 950 m < max(|east|,
        |north|) < 1250 m, away from both the block edge and the patch rim.
    """
    np = _need("numpy")
    root = Path(root)
    (root / "statistics").mkdir(parents=True, exist_ok=True)

    u = np.linspace(-PATCH_HALF_M, PATCH_HALF_M, PATCH_N)
    X, Y = np.meshgrid(u, u)
    elev = 120.0 * np.sin(X / 700.0) * np.cos(Y / 900.0)

    # Place the local east/north/up grid tangent to the sphere at the patch
    # center, in body-centered coordinates [m].
    lat0 = math.radians(FIXTURE_LAT_DEG)
    lon0 = math.radians(FIXTURE_LON_DEG)
    east = np.array([-math.sin(lon0), math.cos(lon0), 0.0])
    north = np.array([-math.sin(lat0) * math.cos(lon0),
                      -math.sin(lat0) * math.sin(lon0), math.cos(lat0)])
    up = np.array([math.cos(lat0) * math.cos(lon0),
                   math.cos(lat0) * math.sin(lon0), math.sin(lat0)])
    verts = (up * BODY_RADIUS_M
             + X.ravel()[:, None] * east
             + Y.ravel()[:, None] * north
             + elev.ravel()[:, None] * up)

    tris = []
    for j in range(PATCH_N - 1):
        for i in range(PATCH_N - 1):
            a = j * PATCH_N + i
            tris.append((a, a + PATCH_N, a + 1))
            tris.append((a + 1, a + PATCH_N, a + PATCH_N + 1))
    tris = np.asarray(tris, dtype=np.int64)
    nf = len(tris)

    cen = verts[tris].mean(axis=1)
    rad = np.linalg.norm(cen, axis=1)
    lat = np.degrees(np.arcsin(cen[:, 2] / rad))
    lon = np.degrees(np.arctan2(cen[:, 1], cen[:, 0]))

    # Shadowed block: centroids within 700 m of the center in east and north,
    # well inside the 1500 m patch edge.
    local_e = (cen - up * BODY_RADIUS_M) @ east
    local_n = (cen - up * BODY_RADIUS_M) @ north
    block = (np.abs(local_e) < 700.0) & (np.abs(local_n) < 700.0)
    shadowed_idx = np.flatnonzero(block)
    assert len(shadowed_idx) > 4 * N_POISONED, (
        f"the fixture's shadowed block holds only {len(shadowed_idx)} facets")

    dmax = np.full(nf, LIT_W_M2, dtype="<f4")
    dmax[shadowed_idx] = SHADOWED_W_M2

    # Poison evenly spaced facets within 450 m of the center, away from the
    # block edge, so no unresolved pixel borders the lit region.
    interior = shadowed_idx[(np.abs(local_e[shadowed_idx]) < 450.0)
                            & (np.abs(local_n[shadowed_idx]) < 450.0)]
    poisoned_idx = interior[::max(1, len(interior) // N_POISONED)][:N_POISONED]
    if poison:
        dmax[poisoned_idx] = np.nan
    else:
        poisoned_idx = poisoned_idx[:0]

    with open(root / "statistics" / "direct_solar_max.bin", "wb") as fh:
        fh.write(struct.pack("<I", nf))
        fh.write(dmax.astype("<f4").tobytes())

    mesh_path = root / "mesh.ply"
    with open(mesh_path, "w") as fh:
        fh.write("ply\nformat ascii 1.0\n")
        fh.write(f"element vertex {len(verts)}\n")
        fh.write("property float x\nproperty float y\nproperty float z\n")
        fh.write(f"element face {nf}\n")
        fh.write("property list uchar int vertex_indices\n")
        fh.write("end_header\n")
        for v in verts:
            fh.write(f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for t in tris:
            fh.write(f"3 {t[0]} {t[1]} {t[2]}\n")

    lit_interior = np.flatnonzero(
        (np.maximum(np.abs(local_e), np.abs(local_n)) > 950.0)
        & (np.maximum(np.abs(local_e), np.abs(local_n)) < 1250.0))

    return (mesh_path, root / "statistics", lat, lon, shadowed_idx,
            poisoned_idx, lit_interior)


def _convert(mod, mesh_path, stats_dir, out_dir, extra=()):
    """Run the converter's ``main()`` with a constructed argv and return the ``psr_mask.tif`` path.

    Parameters
    ----------
    mod : module
        The converter module from :func:`_converter`.
    mesh_path, stats_dir, out_dir : Path
        ``--mesh``, ``--stats`` and ``--output``.
    extra : tuple of str, optional
        Further command-line arguments.

    Raises
    ------
    AssertionError
        If the converter exits with a nonzero or message code (the message is
        included) or writes no ``psr_mask.tif``.
    """
    argv = sys.argv
    sys.argv = ["ptm3d_stats_to_cog.py",
                "--mesh", str(mesh_path),
                "--stats", str(stats_dir),
                "--output", str(out_dir),
                "--body-radius", repr(BODY_RADIUS_M),
                "--resolution-m", repr(PIXEL_M),
                *extra]
    try:
        mod.main()
    except SystemExit as exc:
        if exc.code:
            # sys.exit("message") carries the message as the code, which
            # names the option that was rejected.
            raise AssertionError(f"the converter exited {exc.code}")
    finally:
        sys.argv = argv
    out = Path(out_dir) / "psr_mask.tif"
    assert out.is_file(), f"the converter wrote no {out}"
    return out


def _forward_south_polar_stereo(lat_deg, lon_deg, center_lon_deg, radius):
    """Project to south-polar stereographic (x, y) [m], independent of ``ptm.results``.

    rho = 2 R tan(pi/4 + lat/2), x = rho sin(dlon), y = rho cos(dlon). Written
    out here so the raster is not checked against the projection that built it.

    Parameters
    ----------
    lat_deg, lon_deg : float
        Point [deg].
    center_lon_deg : float
        Central meridian [deg].
    radius : float
        Sphere radius [m].
    """
    rho = 2.0 * radius * math.tan(math.pi / 4.0 + math.radians(lat_deg) / 2.0)
    dlon = math.radians(lon_deg - center_lon_deg)
    return rho * math.sin(dlon), rho * math.cos(dlon)


def _pixels_at(ds, lat, lon, idx):
    """Return the raster (row, col) of each facet in ``idx``.

    Asserts that each lies inside the raster.

    The central meridian is taken as 0 deg.
    """
    from rasterio.transform import rowcol
    out = []
    for f in idx:
        x, y = _forward_south_polar_stereo(float(lat[f]), float(lon[f]),
                                           0.0, BODY_RADIUS_M)
        r, c = rowcol(ds.transform, x, y)
        assert 0 <= r < ds.height and 0 <= c < ds.width, (
            f"facet {f} projects to ({r}, {c}), outside the "
            f"{ds.height}x{ds.width} raster")
        out.append((int(r), int(c)))
    return out


# ---------------------------------------------------------------------------
# Unresolved facets under the default (linear) interpolation
# ---------------------------------------------------------------------------

def check_an_unresolved_facet_is_not_stamped_lit(tmp):
    """All 100 NaN facets read as nodata in psr_mask.tif and none reads below 0.5."""
    np = _need("numpy")
    rasterio = _need("rasterio")
    _need("scipy")
    mod = _converter()

    mesh_path, stats_dir, lat, lon, shadowed, poisoned, _lit = _patch(
        Path(tmp) / "poisoned")
    assert len(poisoned) == N_POISONED, (
        f"the fixture poisoned {len(poisoned)} facets, not {N_POISONED}")
    out = _convert(mod, mesh_path, stats_dir, Path(tmp) / "poisoned_cog")

    with rasterio.open(out) as ds:
        pix = _pixels_at(ds, lat, lon, poisoned)
        band = ds.read(1, masked=True)
        nodata = ds.nodata

    lit = [(r, c) for (r, c) in pix
           if not np.ma.is_masked(band[r, c]) and float(band[r, c]) < 0.5]
    assert not lit, (
        f"{len(lit)} of {len(pix)} pixels over facets with NO "
        f"direct_solar_max value read as NOT permanently shadowed "
        f"(first: {lit[0]} = "
        f"{float(band[lit[0][0]][lit[0][1]]):.4f}); an absent value was "
        f"published as a measurement of sunlight")
    masked = sum(1 for (r, c) in pix if np.ma.is_masked(band[r, c]))
    assert masked == len(pix), (
        f"only {masked} of {len(pix)} unresolved facets came back as nodata")
    return (f"{len(pix)}/{len(pix)} unresolved facets are nodata "
            f"({nodata:.7e}); 0 read as lit")


# ---------------------------------------------------------------------------
# A patch with no non-finite facet
# ---------------------------------------------------------------------------

def check_a_resolved_patch_still_carries_both_classes(tmp):
    """With no NaN facet, both classes appear and no sampled facet is nodata.

    Sampled shadowed facets read >= 0.5 and sampled lit facets <= 0.5.

    Samples are every 13th shadowed facet and every 37th facet of the lit ring.
    """
    np = _need("numpy")
    rasterio = _need("rasterio")
    _need("scipy")
    mod = _converter()

    mesh_path, stats_dir, lat, lon, shadowed, poisoned, lit = _patch(
        Path(tmp) / "clean", poison=False)
    assert len(poisoned) == 0
    out = _convert(mod, mesh_path, stats_dir, Path(tmp) / "clean_cog")

    with rasterio.open(out) as ds:
        pix = _pixels_at(ds, lat, lon, shadowed[::13])
        band = ds.read(1, masked=True)

    bad = [(r, c) for (r, c) in pix
           if np.ma.is_masked(band[r, c]) or float(band[r, c]) < 0.5]
    assert not bad, (
        f"{len(bad)} of {len(pix)} genuinely shadowed facets did not read as "
        f"permanently shadowed on a source with no non-finite face")
    # The lit facets read 0, not nodata.
    lit_faces = lit[::37]
    with rasterio.open(out) as ds:
        lpix = _pixels_at(ds, lat, lon, lit_faces)
        band = ds.read(1, masked=True)
    blank = [(r, c) for (r, c) in lpix
             if np.ma.is_masked(band[r, c]) or float(band[r, c]) > 0.5]
    assert not blank, (
        f"{len(blank)} of {len(lpix)} lit facets did not read as not "
        f"permanently shadowed")
    return (f"{len(pix)} shadowed facets read 1, {len(lpix)} lit facets read "
            f"0, none blank")


# ---------------------------------------------------------------------------
# The raw nodata value
# ---------------------------------------------------------------------------

def check_nodata_cannot_be_mistaken_for_either_class(tmp):
    """The raw nodata value cannot be read as either class.

    Under the default and the ``nan`` nodata value the raster declares nodata,
    and no raw value at a NaN facet lies within 0.5 of 0 or 1.
    """
    np = _need("numpy")
    rasterio = _need("rasterio")
    _need("scipy")
    mod = _converter()

    mesh_path, stats_dir, lat, lon, shadowed, poisoned, _lit = _patch(
        Path(tmp) / "raw")
    seen = []
    for tag, extra in (("default", ()),
                       ("nan", ("--nodata-value", "nan"))):
        out = _convert(mod, mesh_path, stats_dir,
                       Path(tmp) / f"raw_cog_{tag}", extra=extra)
        with rasterio.open(out) as ds:
            pix = _pixels_at(ds, lat, lon, poisoned)
            raw = ds.read(1)          # unmasked, as read by a program that ignores nodata
            declared = ds.nodata
        vals = np.array([raw[r, c] for (r, c) in pix], dtype=np.float64)
        assert declared is not None, (
            f"[{tag}] the raster declares no nodata at all")
        confusable = np.isfinite(vals) & ((np.abs(vals) < 0.5)
                                          | (np.abs(vals - 1.0) < 0.5))
        assert not confusable.any(), (
            f"[{tag}] {int(confusable.sum())} unresolved pixels hold a raw "
            f"value a 0/1 consumer would read as one of the two classes "
            f"(e.g. {vals[confusable][0]!r})")
        seen.append(f"{tag}: raw={vals[0]!r} declared={declared!r}")
    return "; ".join(seen)


# ---------------------------------------------------------------------------
# Inverse-distance interpolation
# ---------------------------------------------------------------------------

def check_idw_cannot_refill_an_unresolved_pixel(tmp):
    """With ``--interpolation idw`` on an all-lit patch, every NaN facet still reads as nodata.

    ``MeshRegridder.regrid`` gives a non-finite facet zero weight, so the pixel
    would be filled from its lit neighbors unless the converter passes the
    unresolved facets to ``export_field``, which writes nodata there.
    """
    np = _need("numpy")
    rasterio = _need("rasterio")
    _need("scipy")
    mod = _converter()

    mesh_path, stats_dir, lat, lon, shadowed, poisoned, _lit = _patch(
        Path(tmp) / "idw")
    _relight(stats_dir, len(lat), poisoned)
    out = _convert(mod, mesh_path, stats_dir, Path(tmp) / "idw_cog",
                   extra=("--interpolation", "idw"))
    with rasterio.open(out) as ds:
        pix = _pixels_at(ds, lat, lon, poisoned)
        band = ds.read(1, masked=True)
    classed = [(r, c) for (r, c) in pix if not np.ma.is_masked(band[r, c])]
    assert not classed, (
        f"{len(classed)} of {len(pix)} unresolved facets were refilled with a "
        f"class by the inverse-distance path (first: {classed[0]} = "
        f"{float(band[classed[0][0]][classed[0][1]]):.4f})")
    return f"{len(pix)}/{len(pix)} unresolved facets stayed nodata under idw"


# ---------------------------------------------------------------------------
# The classifier on numpy alone
# ---------------------------------------------------------------------------

def check_the_classifier_refuses_every_non_finite_input():
    """psr_mask_values gives NaN for every non-finite input.

    At threshold 1.0 it gives 1, 1, 0, 0 for 0, 0.5, 1, 2 and NaN for NaN,
    +inf and -inf.
    """
    np = _need("numpy")
    fn = _rule()
    src = np.array([0.0, 0.5, 1.0, 2.0, np.nan, np.inf, -np.inf])
    got = fn(src, 1.0)
    assert list(got[:4]) == [1.0, 1.0, 0.0, 0.0], (
        f"the finite classification changed: {list(got[:4])}")
    assert bool(np.isnan(got[4])), "NaN was classified rather than refused"
    assert bool(np.isnan(got[5])), "+inf was classified rather than refused"
    assert bool(np.isnan(got[6])), "-inf was classified rather than refused"
    return f"{got.tolist()} for {src.tolist()} at threshold 1.0"


def _relight(stats_dir, n_faces, poisoned):
    """Rewrite direct_solar_max.bin as LIT_W_M2 everywhere and NaN on the poisoned facets.

    A pixel refilled from lit neighbors then reads 0 (not permanently
    shadowed), the wrong class, rather than 1.

    Parameters
    ----------
    stats_dir : str or Path
        Statistics directory.
    n_faces : int
        Facet count.
    poisoned : array_like of int
        Facets set to NaN.
    """
    np = _need("numpy")
    d = np.full(n_faces, LIT_W_M2, dtype="<f4")
    d[poisoned] = np.nan
    with open(Path(stats_dir) / "direct_solar_max.bin", "wb") as fh:
        fh.write(struct.pack("<I", n_faces))
        fh.write(d.tobytes())


# ---------------------------------------------------------------------------
# --resume and invalid options
# ---------------------------------------------------------------------------

def check_resume_does_not_keep_a_mask_written_by_the_old_rule(tmp):
    """``--resume`` redoes an all-zero psr_mask.tif when the source has NaN facets.

    It then skips the corrected one.

    After the redo every NaN facet reads as nodata. The second resume must
    print "skip  psr_mask".
    """
    np = _need("numpy")
    rasterio = _need("rasterio")
    _need("scipy")
    mod = _converter()

    mesh_path, stats_dir, lat, lon, shadowed, poisoned, _lit = _patch(
        Path(tmp) / "resume")
    _relight(stats_dir, len(lat), poisoned)
    out_dir = Path(tmp) / "resume_cog"
    out = _convert(mod, mesh_path, stats_dir, out_dir)

    # Overwrite the mask with zeros and no nodata pixels, as a bare comparison would write.
    with rasterio.open(out) as ds:
        profile = ds.profile
        stale = np.zeros((ds.height, ds.width), dtype=np.float32)
    with rasterio.open(out, "w", **profile) as ds:
        ds.write(stale, 1)

    import contextlib
    import io as _io
    log = _io.StringIO()
    with contextlib.redirect_stdout(log):
        out = _convert(mod, mesh_path, stats_dir, out_dir, extra=("--resume",))
    assert "redo  psr_mask" in log.getvalue(), (
        "--resume did not re-export a psr_mask.tif written by the old rule")
    with rasterio.open(out) as ds:
        pix = _pixels_at(ds, lat, lon, poisoned)
        band = ds.read(1, masked=True)
    classed = [(r, c) for (r, c) in pix if not np.ma.is_masked(band[r, c])]
    assert not classed, (
        f"--resume kept a psr_mask.tif that reports {len(classed)} of "
        f"{len(pix)} unresolved facets as a class")

    # A corrected mask declares the unresolved count in its PTM_FACES_NAN tag,
    # so the next resume must skip it rather than re-export on every pass.
    log = _io.StringIO()
    with contextlib.redirect_stdout(log):
        _convert(mod, mesh_path, stats_dir, out_dir, extra=("--resume",))
    assert "skip  psr_mask" in log.getvalue(), (
        "--resume re-exported a mask that already declares its unresolved "
        "population; the fix made --resume non-idempotent")
    return (f"--resume re-exported the stale mask ({len(pix)}/{len(pix)} now "
            f"nodata) and skipped the corrected one")


def check_a_non_finite_threshold_or_radius_is_refused(tmp):
    """A non-finite threshold or a non-finite or negative clip radius stops the converter.

    ``--psr-threshold nan``, ``--psr-clip-radius-km nan`` and
    ``--psr-clip-radius-km -1`` each fail with a message naming the option.
    """
    _need("numpy")
    _need("rasterio")
    _need("scipy")
    mod = _converter()
    mesh_path, stats_dir, lat, lon, shadowed, poisoned, _lit = _patch(
        Path(tmp) / "thresh", poison=False)
    seen = []
    for flag, value, want in (("--psr-threshold", "nan", "psr-threshold"),
                              ("--psr-clip-radius-km", "nan", "clip-radius"),
                              ("--psr-clip-radius-km", "-1", "clip-radius")):
        out_dir = Path(tmp) / f"thresh_cog_{want}_{value}"
        try:
            _convert(mod, mesh_path, stats_dir, out_dir,
                     extra=(flag, value))
        except AssertionError as exc:
            # Check the message: _convert also raises when no psr_mask.tif is
            # written, which would pass here for an unrelated failure.
            assert want in str(exc), (
                f"{flag} {value} was refused, but for the wrong reason: {exc}")
            seen.append(f"{flag} {value}")
            continue
        raise AssertionError(
            f"{flag} {value} was accepted; every comparison against it is "
            f"False, so the converter wrote a mask in which nothing is "
            f"permanently shadowed, from a fully resolved run")
    return "refused: " + ", ".join(seen)


def main():
    """Run every check in a temporary directory and print a summary.

    Returns 1 if any check failed, else 0.
    """
    tmp = tempfile.mkdtemp(prefix="ptm_psr_nodata_gate_")
    check("test_an_unresolved_facet_is_not_stamped_lit",
          check_an_unresolved_facet_is_not_stamped_lit, tmp)
    check("test_a_resolved_patch_still_carries_both_classes",
          check_a_resolved_patch_still_carries_both_classes, tmp)
    check("test_nodata_cannot_be_mistaken_for_either_class",
          check_nodata_cannot_be_mistaken_for_either_class, tmp)
    check("test_idw_cannot_refill_an_unresolved_pixel",
          check_idw_cannot_refill_an_unresolved_pixel, tmp)
    check("test_the_classifier_refuses_every_non_finite_input",
          check_the_classifier_refuses_every_non_finite_input)
    check("test_resume_does_not_keep_a_mask_written_by_the_old_rule",
          check_resume_does_not_keep_a_mask_written_by_the_old_rule, tmp)
    check("test_a_non_finite_threshold_or_radius_is_refused",
          check_a_non_finite_threshold_or_radius_is_refused, tmp)

    total = len(PASSES) + len(FAILURES) + len(SKIPS)
    print(f"\n[test_psr_mask_nodata] {len(PASSES)}/{total} passed"
          + (f", {len(SKIPS)} skipped" if SKIPS else "")
          + (f", {len(FAILURES)} failed" if FAILURES else ""), flush=True)
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
