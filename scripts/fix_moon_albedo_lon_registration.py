#!/usr/bin/env python3
"""Re-register a lunar Bond-albedo FITS map that is offset 180 deg in longitude.

The header of the lunar map declares column 0 at IAU_MOON longitude 0,
increasing east over 0-360 deg. A copy whose raster is centered on longitude 0
puts the dark nearside maria on the bright farside highlands. The engine reads
the header, so the fault is in the data file. The Europa maps use the same
header convention and are registered correctly, so the loader is not changed.

The script samples five maria and five highland points at their IAU
coordinates. If the highlands are already brighter (contrast > 0) it changes
nothing. Otherwise it fills longitude columns that are constant in latitude
(the wrap-seam fill) by cyclic linear interpolation, so that they do not end
up inside the map, rolls the raster by half its width, and checks that the
maria are now darker. It then copies the original to
``<fits>.orig-mislabeled-180`` (once), writes the rolled map with the original
header, data type and a HISTORY card, and prints notes on derived files.
Exit status 0 when the map passes, would be written (``--dry-run``) or was
written, and 1 when the file is missing or the roll does not make the maria
darker. Requires astropy.

Usage:
  python3 scripts/fix_moon_albedo_lon_registration.py
      [--fits data/albedo_maps/Moon-BondAlbedo.fits] [--dry-run]
"""
import argparse
import os
import sys

import numpy as np
from astropy.io import fits

# Reference points in IAU_MOON (mean Earth/polar axis), (lat, east lon) [deg].
# Maria are dark and highlands bright. The South Pole-Aitken basin is dark
# farside terrain and is not a highland point.
MARIA = [  # expected dark
    (28.0, 17.5),   # Mare Serenitatis
    (32.8, 344.4),  # Mare Imbrium
    (17.0, 58.4),   # Mare Crisium
    (20.0, 302.0),  # Oceanus Procellarum
    (8.5, 31.4),    # Mare Tranquillitatis
]
HIGHLANDS = [  # expected bright
    (0.0, 180.0),   # farside highlands (anti-sub-Earth)
    (-4.4, 202.6),  # Korolev region (farside highlands)
    (0.0, 160.0),
    (20.0, 150.0),
    (-43.3, 348.8),  # Tycho ejecta (bright)
]


def _sample(data, lat, lon):
    """Nearest-pixel value of a global map at one point.

    The header is not read. The map is assumed to span latitude -90 to 90 deg
    from row 0 and east longitude 0 to 360 deg from column 0.

    Parameters
    ----------
    data : ndarray, shape (ny, nx)
        Map.
    lat, lon : float
        Latitude and east longitude [deg].

    Returns
    -------
    float
        Map value.
    """
    ny, nx = data.shape
    r = int(np.clip(round((lat + 90.0) * (ny / 180.0)), 0, ny - 1))
    c = int(round((lon % 360.0) * (nx / 360.0))) % nx
    return data[r, c]


def _contrast(data):
    """Mean maria and highland values and their contrast.

    Parameters
    ----------
    data : ndarray, shape (ny, nx)
        Map, sampled as in ``_sample``.

    Returns
    -------
    tuple of float
        (maria mean, highland mean, highland mean - maria mean). A correctly
        registered map has a positive contrast.
    """
    m = np.mean([_sample(data, la, lo) for la, lo in MARIA])
    h = np.mean([_sample(data, la, lo) for la, lo in HIGHLANDS])
    return m, h, h - m


def _heal_constant_columns(data):
    """Fill the columns that are constant in latitude from their neighbors.

    The source map fills its edge columns, the longitude wrap seam, with a
    constant albedo. The engine fills edge columns when it loads a map, but a
    roll by half the width moves them to the middle of the map, where the
    engine leaves them. Each constant column (standard deviation below 1e-9)
    is replaced, row by row, by linear interpolation between the nearest
    other columns on either side, cyclic in longitude.

    Parameters
    ----------
    data : ndarray, shape (ny, nx)
        Map.

    Returns
    -------
    tuple
        (filled map, number of columns filled). The input is returned
        unchanged when no column, or every column, is constant.
    """
    ny, nx = data.shape
    fill = np.std(data, axis=0) < 1e-9  # constant columns
    n = int(fill.sum())
    if n == 0:
        return data, 0
    real = ~fill
    if not real.any():
        return data, 0
    real_idx = np.where(real)[0]
    out = data.copy()
    for c in np.where(fill)[0]:
        # Nearest non-constant columns on each side, cyclic in longitude
        left = real_idx[real_idx < c]
        left = left[-1] if left.size else real_idx[-1]
        right = real_idx[real_idx > c]
        right = right[0] if right.size else real_idx[0]
        dl = (c - left) % nx
        dr = (right - c) % nx
        w = dl / (dl + dr)
        out[:, c] = (1.0 - w) * data[:, left] + w * data[:, right]
    return out, n


def main(argv=None):
    """Command-line entry point. Returns 0, or exits with status 1 on failure."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fits",
                    default="data/albedo_maps/Moon-BondAlbedo.fits",
                    help="path to the lunar Bond-albedo FITS to re-register")
    ap.add_argument("--dry-run", action="store_true",
                    help="report the diagnosis but do not write any files")
    args = ap.parse_args(argv)

    path = args.fits
    if not os.path.isfile(path):
        sys.exit(f"ERROR: FITS not found: {path}")

    with fits.open(path) as hdul:
        orig_dtype = hdul[0].data.dtype  # written back in the same data type
        data = hdul[0].data.astype(np.float64)
        header = hdul[0].header.copy()

    ny, nx = data.shape
    print(f"[fix-moon-albedo] loaded {path}  ({nx}x{ny})")
    print(f"[fix-moon-albedo] WCS: CRVAL1={header.get('CRVAL1')} "
          f"CRPIX1={header.get('CRPIX1')} CDELT1={header.get('CDELT1')} "
          f"CRVAL2={header.get('CRVAL2')}")

    m0, h0, c0 = _contrast(data)
    print(f"[fix-moon-albedo] BEFORE: maria_mean={m0:.4f}  highland_mean={h0:.4f}  "
          f"contrast(h-m)={c0:+.4f}")

    if c0 > 0.0:
        print("[fix-moon-albedo] Map ALREADY passes the maria-dark physical test "
              "(contrast > 0). Refusing to roll -- it is either already correct or "
              "not the known-mislabeled file. No changes made.")
        return 0

    # Fill the seam columns before the roll moves them to the middle of the map
    healed, n_fill = _heal_constant_columns(data)
    if n_fill:
        print(f"[fix-moon-albedo] healed {n_fill} constant fill column(s) "
              "(wrap seam) before rolling")

    # A raster centered on longitude 0 is corrected by a roll of half the width
    if nx % 2 != 0:
        print(f"[fix-moon-albedo] WARNING: width {nx} is odd; rolling by {nx // 2} "
              "columns (half-width); verify the anchor test result below.")
    rolled = np.roll(healed, nx // 2, axis=1)

    m1, h1, c1 = _contrast(rolled)
    print(f"[fix-moon-albedo] AFTER +{nx // 2}col ({360.0 * (nx // 2) / nx:.1f} deg) "
          f"roll: maria_mean={m1:.4f}  highland_mean={h1:.4f}  contrast(h-m)={c1:+.4f}")

    if c1 <= 0.0:
        sys.exit("ERROR: roll did NOT make maria darker than highlands "
                 "(contrast still <= 0). Aborting without writing -- the offset is "
                 "not a clean 180 deg; investigate before forcing a fix.")

    if args.dry_run:
        print("[fix-moon-albedo] --dry-run: not writing. Diagnosis confirms a "
              "+180 deg longitude misregistration; roll fixes it.")
        return 0

    # Copy the original once. An existing backup is not overwritten.
    backup = path + ".orig-mislabeled-180"
    if not os.path.exists(backup):
        import shutil
        shutil.copy2(path, backup)
        print(f"[fix-moon-albedo] backed up original -> {backup}")
    else:
        print(f"[fix-moon-albedo] backup already exists -> {backup} (not overwritten)")

    # The header now describes the rolled data. A HISTORY card records the roll.
    header.add_history("Rolled longitude axis by nx/2 (+180 deg) to correct "
                       "a -180..180-centered raster mislabeled as 0..360 east. "
                       "Now data col 0 = IAU_MOON lon 0. "
                       "Verify with scripts/verify_moon_albedo_registration.py.")
    fits.writeto(path, rolled.astype(orig_dtype), header, overwrite=True)
    print(f"[fix-moon-albedo] WROTE corrected map -> {path} (dtype {orig_dtype}, "
          "longitude-only change)")
    print("[fix-moon-albedo] NOTE: per-face camera .bin maps (Moon_Albedo_res*.bin, "
          "Moon_Albedo_res9_camera.bin) were sampled from the OLD FITS and are also "
          "180 deg off; regenerate them from this corrected FITS before any camera "
          "render. The thermal loader collapses .bin "
          "to a uniform "
          "mean, so thermal runs are unaffected by the .bin.")
    print("[fix-moon-albedo] NOTE: the distributed copy (fetch_data.py --dataset "
          "albedo-maps / Zenodo) is STILL the mislabeled file; re-fetching will "
          "re-introduce the bug until the archive is corrected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
