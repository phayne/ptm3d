#!/usr/bin/env python3
"""Tests that categorical rasters hold only their label values.

``ice_retention_class``, ``ice_table_layer`` and the derived ``psr_mask`` are
labels. A field declared ``categorical`` in ``ptm.results.STATISTICS_FIELDS``
or ``DERIVED_FIELDS`` is mapped to pixels from the nearest face and given MODE
overviews, so that no pixel holds a value between two labels. The four checks
cover ``MeshRegridder.regrid_nearest``, the COG export of every categorical
field, the export of a continuous field, and the ``--resume`` staleness rule of
``scripts/ptm3d_stats_to_cog.py``. Every check needs scipy, and checks 2 to 4
also need rasterio and GDAL with ``gdaladdo``. A check without them is
skipped. The fixture is a synthetic patch at invented coordinates. The exit
code is 1 if any check fails::

    python3 src/python/tests/test_categorical_cog.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

import numpy as np                                              # noqa: E402

CLASSES = {0.0, 1.0, 2.0, 3.0}
LAYERS = set(float(x) for x in range(-1, 23))
PSR = {0.0, 1.0}

#: The valid values of every categorical field. The keys must equal the set of
#: fields declared ``categorical`` (asserted in the second check).
VALID = {"ice_retention_class": CLASSES, "ice_table_layer": LAYERS,
         "psr_mask": PSR}

FAILURES, SKIPS = [], []


class Skip(Exception):
    """Raised by a check whose optional dependencies are missing."""
    pass


def check(name, fn, *args):
    """Run one check and record it as passed, failed or skipped.

    Parameters
    ----------
    name : str
        Label printed with the result.
    fn : callable
        The check. Its return value is printed on success.
    *args
        Arguments passed to ``fn``.
    """
    try:
        detail = fn(*args)
    except Skip as exc:
        SKIPS.append(name)
        print(f"SKIP {name} :: {exc}")
    except AssertionError as exc:
        FAILURES.append(name)
        print(f"FAIL {name} :: {exc}")
    except Exception as exc:                                    # noqa: BLE001
        FAILURES.append(name)
        print(f"FAIL {name} :: {type(exc).__name__}: {exc}")
    else:
        print(f"PASS {name} :: {detail or ''}")


def _fixture():
    """Synthetic 40 x 40 patch of face centers near 80 S and its fields.

    Centers are jittered, and the class and layer fields are constant in
    blocks, so that many pixels lie between faces of different labels.

    Returns
    -------
    reg : ptm.results.MeshRegridder
        Regridder at 0.0006 deg.
    cls, layer, depth, psr : numpy.ndarray
        Retention class (0-3), layer (-1 to 22), a smooth continuous depth
        [m] and a 0/1 mask with 40 NaN faces, each ``(1600,)`` float32.

    Raises
    ------
    Skip
        If ``ptm.results`` cannot be imported or scipy is missing.
    """
    try:
        from ptm.results import SCIPY_AVAILABLE, MeshRegridder
    except Exception as exc:                                    # noqa: BLE001
        raise Skip(f"ptm.results not importable ({exc})")
    if not SCIPY_AVAILABLE:
        raise Skip("scipy is not installed")
    rng = np.random.default_rng(7)
    n = 40
    lat0, lon0 = -80.0, 20.0
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    lat = lat0 + 0.002 * ii.ravel() + 0.0006 * rng.standard_normal(n * n)
    lon = lon0 + 0.012 * jj.ravel() + 0.003 * rng.standard_normal(n * n)
    cls = (((ii // 5) + (jj // 7)) % 4).ravel().astype(np.float32)
    layer = (((ii // 3) * 3 + (jj // 4)) % 24 - 1).ravel().astype(np.float32)
    depth = (0.01 + 0.002 * ii + 0.001 * jj).ravel().astype(np.float32)
    # A 0/1 mask in irregular blobs, with some faces unresolved (NaN), as
    # ptm_cog.psr_mask_values gives them.
    psr = ((np.sin(ii / 3.0) + np.cos(jj / 4.0)) > 0.4).ravel().astype(np.float32)
    psr[rng.choice(n * n, 40, replace=False)] = np.nan
    reg = MeshRegridder(lat, lon, resolution=0.0006)
    return reg, cls, layer, depth, psr


def _labels_only(grid, allowed):
    """Count of finite pixels in ``grid`` and those not in ``allowed``."""
    v = grid[np.isfinite(grid)]
    bad = v[~np.isin(v, list(allowed))]
    return v.size, bad


def check_nearest_regrid_gives_labels_on_the_same_footprint():
    """Nearest-face regridding gives only labels on the footprint of the interpolators.

    For the class and layer fields, ``regrid_nearest`` holds only labels and
    has the finite footprint of ``regrid_linear`` ("linear") and of ``regrid``
    ("idw"). ``regrid_linear`` of the same field gives at least one non-label
    pixel, so the fixture can detect interpolation.
    """
    reg, cls, layer, _, _ = _fixture()
    for field, vals, allowed in (("class", cls, CLASSES), ("layer", layer, LAYERS)):
        lin = reg.regrid_linear(vals)
        near = reg.regrid_nearest(vals, footprint="linear")
        n, bad = _labels_only(near, allowed)
        assert n > 0 and bad.size == 0, f"{field}: {bad.size} non-label pixels of {n}"
        assert np.array_equal(np.isfinite(near), np.isfinite(lin)), f"{field}: footprint differs"
        _, bad_lin = _labels_only(lin, allowed)
        assert bad_lin.size > 0, f"{field}: interpolation gave only labels; the fixture cannot fail"
        idw = reg.regrid(vals)
        near_i = reg.regrid_nearest(vals, footprint="idw")
        assert np.array_equal(np.isfinite(near_i), np.isfinite(idw)), f"{field}: idw footprint differs"
        assert _labels_only(near_i, allowed)[1].size == 0
    return (f"{n} pixels, all labels; interpolation would give "
            f"{bad_lin.size} non-label pixels on the same grid")


def _raster():
    """Import ``ptm_cog`` and rasterio, or raise Skip without them, GDAL or ``gdaladdo``."""
    try:
        import ptm_cog
        import rasterio                                         # noqa: F401
    except Exception as exc:                                    # noqa: BLE001
        raise Skip(f"raster stack not importable ({exc})")
    if not ptm_cog.GDAL_AVAILABLE:
        raise Skip("osgeo.gdal is not importable")
    try:
        ptm_cog._find_gdal_tool("gdaladdo")
    except RuntimeError as exc:
        raise Skip(str(exc))
    return ptm_cog


def _all_levels(path):
    """Read a GeoTIFF at full resolution and at each overview level.

    Parameters
    ----------
    path : pathlib.Path
        GeoTIFF file.

    Returns
    -------
    levels : list of numpy.ndarray
        Finite pixels that are not nodata, one array per level, full
        resolution first.
    tags : dict
        Band 1 tags.
    n_overviews : int
        Number of overview levels.
    """
    import rasterio
    with rasterio.open(path) as ds:
        nd, out = ds.nodata, []
        for i, f in enumerate([1] + ds.overviews(1)):
            a = ds.read(1, out_shape=(-(-ds.height // f), -(-ds.width // f))) if i else ds.read(1)
            out.append(a[(a != nd) & np.isfinite(a)])
        return out, ds.tags(1), len(ds.overviews(1))


def _declared_categorical():
    """Names of the fields declared ``categorical`` in the two field catalogs."""
    from ptm.results import DERIVED_FIELDS, STATISTICS_FIELDS
    return {f for cat in (STATISTICS_FIELDS, DERIVED_FIELDS)
            for f, info in cat.items() if info.get("categorical")}


def check_every_categorical_cog_holds_only_labels_at_every_level(tmp):
    """Every categorical field exports to a COG holding only its labels at every level.

    The declared categorical fields must equal the keys of ``VALID``. Each is
    exported (the PSR mask with its NaN faces as unresolved), has at least one
    overview, holds only valid values at every level, and carries a
    ``PTM_RESAMPLING`` band tag containing "nearest face".
    """
    ptm_cog = _raster()
    reg, cls, layer, _, psr = _fixture()
    declared = _declared_categorical()
    assert declared == set(VALID), (
        f"declared categorical {sorted(declared)} but this test knows the valid "
        f"values of {sorted(VALID)}; add the missing ones to VALID")
    values = {"ice_retention_class": cls, "ice_table_layer": layer, "psr_mask": psr}
    msg = []
    for field in sorted(declared):
        vals, allowed = values[field], VALID[field]
        assert ptm_cog.is_categorical(field), f"{field}: is_categorical() is False"
        out = tmp / f"{field}.tif"
        unresolved = ~np.isfinite(vals) if field == "psr_mask" else None
        ptm_cog.export_field(out, vals, reg, field, blocksize=64,
                             unresolved_faces=unresolved)
        levels, tags, n_ovr = _all_levels(out)
        assert n_ovr >= 1, f"{field}: no overview levels; the check would not see them"
        for k, v in enumerate(levels):
            bad = v[~np.isin(v, list(allowed))]
            assert v.size > 0 and bad.size == 0, f"{field} level {k}: {bad.size} of {v.size} not labels"
        assert "nearest face" in tags.get("PTM_RESAMPLING", ""), tags
        msg.append(f"{field} {len(levels)} levels")
    return ", ".join(msg)


def check_a_continuous_field_is_exported_as_before(tmp):
    """A continuous field exports as barycentric pixels with no resampling tag.

    The ``ice_depth`` pixels equal ``regrid_linear`` flipped north-up, as
    float32, the file has no ``PTM_RESAMPLING`` band tag, and the field is not
    categorical.
    """
    ptm_cog = _raster()
    reg, _, _, depth, _ = _fixture()
    out = tmp / "ice_depth.tif"
    grid, _ = ptm_cog.export_field(out, depth, reg, "ice_depth", blocksize=64)
    expect = reg.regrid_linear(depth)[::-1, :]
    fin = np.isfinite(expect)
    assert np.array_equal(grid[fin], expect[fin].astype(np.float32)), "continuous pixels changed"
    # Read the band tags from the file, because export_field returns only the
    # statistics tags, which never carry PTM_RESAMPLING.
    _, band_tags, _ = _all_levels(out)
    assert "PTM_RESAMPLING" not in band_tags, band_tags
    assert not ptm_cog.is_categorical("ice_depth")
    return "barycentric pixels unchanged, no resampling tag"


def check_resume_redoes_a_mask_with_interpolated_labels(tmp):
    """The converter's ``--resume`` staleness rule on three written files.

    A PSR mask written through the continuous path without a
    ``PTM_RESAMPLING`` tag is stale, one written by ``export_field`` is not,
    and a continuous field is not. Skipped if the converter exits on import.
    """
    ptm_cog = _raster()
    import importlib.util
    path = REPO_ROOT / "scripts" / "ptm3d_stats_to_cog.py"
    spec = importlib.util.spec_from_file_location("ptm3d_stats_to_cog_cat", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except SystemExit as exc:
        raise Skip(f"the converter refused to import here (exit {exc.code})")
    reg, _, _, depth, psr = _fixture()
    old = tmp / "old_psr_mask.tif"
    # A mask exported through the continuous path, NaN faces set to 0.
    ptm_cog._write_raster(old, reg.regrid_linear(np.nan_to_num(psr))[::-1, :],
                          reg, "psr_mask_old", blocksize=64)
    new = tmp / "psr_mask.tif"
    ptm_cog.export_field(new, psr, reg, "psr_mask", blocksize=64,
                         unresolved_faces=~np.isfinite(psr))
    cont = tmp / "ice_depth.tif"
    ptm_cog.export_field(cont, depth, reg, "ice_depth", blocksize=64)
    assert mod._interpolated_labels(old, "psr_mask"), "an old mask is not redone"
    assert not mod._interpolated_labels(new, "psr_mask"), "a current mask is redone"
    assert not mod._interpolated_labels(cont, "ice_depth"), "a continuous field is redone"
    return "old mask redone, current mask and continuous field kept"


def main():
    """Run the four checks. Return 1 if any fails, else 0."""
    with tempfile.TemporaryDirectory(prefix="ptm_cat_cog_") as d:
        tmp = Path(d)
        check("nearest regrid: labels only, same footprint",
              check_nearest_regrid_gives_labels_on_the_same_footprint)
        check("every categorical COG: labels at every level",
              check_every_categorical_cog_holds_only_labels_at_every_level, tmp)
        check("continuous field unchanged", check_a_continuous_field_is_exported_as_before, tmp)
        check("--resume redoes interpolated labels",
              check_resume_redoes_a_mask_with_interpolated_labels, tmp)
    print(f"\n[test_categorical_cog] {4 - len(FAILURES) - len(SKIPS)} passed, "
          f"{len(FAILURES)} failed, {len(SKIPS)} skipped")
    if FAILURES:
        print("[test_categorical_cog] FAIL")
        return 1
    print("[test_categorical_cog] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
