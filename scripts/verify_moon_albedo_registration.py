#!/usr/bin/env python3
"""Check the longitude and latitude registration of per-face lunar albedo files.

For each resolution N the script reads ``<bins-dir>/Moon_Albedo_res<N>.bin``
and the facet latitudes and longitudes of ``<topo-dir>/topo_moon_ico<N>.bin``,
which share the icosphere face order, and runs these tests:

  maria-dark   the nearest facets to five maria must be darker on average
               than those nearest five highland points, by more than 0.02.
  FITS RMS     with --fits, the RMS difference from the FITS map sampled at
               the facet coordinates must be below 0.02 and below the RMS
               against the map rolled by 180 deg. On failure the RMS under
               all four candidate transformations (longitude roll, latitude
               flip, both, neither) names the most likely fault.
  geographic   with --geographic, area statistics that need no FITS: within
               35 deg of the equator the nearside (|lon| <= 90 deg) must be
               darker than the farside, the minimum of the zonal mean must
               lie at -60 to -15 deg E, two mare boxes and one farside
               highland box must fall in their albedo ranges, and the Apollo
               15 and 17 sites must read 0.12 or less where the mesh resolves
               them.

Without --fits the RMS test is skipped and the maria-dark test still counts.
A face-count mismatch between the two files fails that resolution. With
--camera-bin the res9 file is also compared element by element with that file
(RMS below 1e-6 PASS, below 5e-3 CLOSE, otherwise FAIL). At least one of
--fits and --geographic must be given. Results are printed. The exit status
is 0 when every test passes, 1 when one fails or a file cannot be read, and 2
for a usage error.

Usage:
  verify_moon_albedo_registration.py --bins-dir DIR --topo-dir DIR
      [--fits corrected.fits] [--fits-mislabeled old.fits] [--geographic]
      [--camera-bin Moon_Albedo_res9_camera.bin] [--res 3 4 5 6 7 8 9]
"""
import argparse
import struct

import numpy as np

# Reference points (lat, east lon) [deg] in IAU_MOON
MARIA = [  # expected dark
    (28.0, 17.5),   # Mare Serenitatis
    (32.8, 344.4),  # Mare Imbrium
    (17.0, 58.4),   # Mare Crisium
    (20.0, 302.0),  # Oceanus Procellarum
    (8.5, 31.4),    # Mare Tranquillitatis
]
# Aristarchus is not used: it is smaller than a 1 deg pixel and samples dark.
HIGHLANDS = [  # expected bright
    (0.0, 180.0),    # farside highlands (anti-sub-Earth)
    (-4.4, 202.6),   # Korolev region (farside highlands)
    (0.0, 160.0),
    (20.0, 150.0),
    (-43.3, 348.8),  # Tycho ejecta (bright, 349E)
]

# --- geographic (area-statistic) test ----------------------------------------
# Boxes are (name, lat_lo, lat_hi, lon_lo, lon_hi, expect_lo, expect_hi), with
# signed east longitudes in [-180, 180) [deg] and Bond albedo ranges. A box with
# lon_lo > lon_hi crosses the antimeridian.
GEO_BOXES = [
    # Mare basalt has a Bond albedo of about 0.07-0.09. Facet averaging mixes
    # in the brighter rim, hence 0.08-0.11.
    ("Oceanus Procellarum", 5.0, 35.0, -75.0, -40.0, 0.08, 0.11),
    ("Mare Serenitatis", 18.0, 38.0, 8.0, 28.0, 0.08, 0.11),
    # Anorthositic farside highlands
    ("Farside highlands", -20.0, 20.0, 150.0, -150.0, 0.15, 0.17),
]

# Apollo 15 and 17 (lat, east lon) [deg], both on mare basalt
APOLLO_SITES = [
    ("Apollo 15 (Hadley/Mare Imbrium)", 26.132, 3.634),
    ("Apollo 17 (Taurus-Littrow)", 20.191, 30.772),
]
APOLLO_MARE_MAX = 0.12  # Bond albedo above which a site reads as highland

# Half-width of the equatorial band of the nearside/farside and zonal tests [deg]
EQ_BAND_LAT = 35.0
# Longitude range of the zonal minimum (Procellarum/Imbrium) and bin width [deg]
ZONAL_MIN_LON_LO, ZONAL_MIN_LON_HI = -60.0, -15.0
ZONAL_BIN_DEG = 15.0
# Radius of the disk averaged around each Apollo site [deg]
SITE_RADIUS_DEG = 2.0


def signed_lon(lon):
    """Wrap longitudes to signed east degrees in [-180, 180)."""
    return (np.asarray(lon, dtype=float) + 180.0) % 360.0 - 180.0


def in_lon_range(lon_s, lo, hi):
    """Mask of signed longitudes in [lo, hi], wrapping across +-180 deg when lo > hi."""
    if lo <= hi:
        return (lon_s >= lo) & (lon_s <= hi)
    return (lon_s >= lo) | (lon_s <= hi)


def geographic_report(alb, flat, flon, area=None):
    """Geographic registration test of a per-face lunar albedo map.

    Runs the nearside/farside, zonal-minimum, box and Apollo-site tests
    described in the module docstring. An Apollo site with no facet center
    within ``SITE_RADIUS_DEG`` is reported from its nearest facet as advisory
    and does not count, because a coarse facet mixes mare with the brighter
    rim.

    Parameters
    ----------
    alb : ndarray, shape (n_faces,)
        Bond albedo of each facet.
    flat, flon : ndarray, shape (n_faces,)
        Facet latitude and east longitude [deg].
    area : ndarray, shape (n_faces,), optional
        Weights of the facet means. None (default) gives equal weights, which
        approximates area weights on an icosphere, whose facet areas differ
        by up to about 30%.

    Returns
    -------
    ok : bool
        True if every counted test passes.
    lines : list of str
        Report lines.
    """
    lon_s = signed_lon(flon)
    w = np.ones_like(alb) if area is None else np.asarray(area, dtype=float)
    lines = []
    ok = True

    def wmean(mask):
        """Weighted mean albedo and facet count of a mask, (NaN, 0) if empty."""
        m = np.asarray(mask)
        if not m.any():
            return float("nan"), 0
        return float(np.average(alb[m], weights=w[m])), int(m.sum())

    # (a) Nearside darker than farside. A 180 deg roll inverts this.
    eq = np.abs(flat) <= EQ_BAND_LAT
    near_m = eq & (np.abs(lon_s) <= 90.0)
    far_m = eq & (np.abs(lon_s) > 90.0)
    near, n_near = wmean(near_m)
    far, n_far = wmean(far_m)
    near_ok = near < far
    ok &= near_ok
    lines.append(f"  nearside mean A = {near:.4f} (n={n_near})   "
                 f"farside mean A = {far:.4f} (n={n_far})   "
                 f"delta = {near - far:+.4f}  -> "
                 f"{'PASS (nearside darker)' if near_ok else 'FAIL (nearside BRIGHTER -- inverted)'}")

    # (b) Longitude of the minimum of the equatorial zonal mean
    edges = np.arange(-180.0, 180.0 + ZONAL_BIN_DEG, ZONAL_BIN_DEG)
    centers, means = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = eq & (lon_s >= lo) & (lon_s < hi)
        if m.any():
            centers.append(0.5 * (lo + hi))
            means.append(float(np.average(alb[m], weights=w[m])))
    argmin_lon = centers[int(np.argmin(means))]
    zonal_ok = ZONAL_MIN_LON_LO <= argmin_lon <= ZONAL_MIN_LON_HI
    ok &= zonal_ok
    lines.append(f"  zonal-mean minimum at lon = {argmin_lon:+.1f} E "
                 f"(A = {min(means):.4f})  -> "
                 f"{'PASS' if zonal_ok else 'FAIL'} "
                 f"(want {ZONAL_MIN_LON_LO:+.0f}..{ZONAL_MIN_LON_HI:+.0f} E, Procellarum/Imbrium)")

    # (c) Named boxes
    for name, la_lo, la_hi, lo_lo, lo_hi, exp_lo, exp_hi in GEO_BOXES:
        m = (flat >= la_lo) & (flat <= la_hi) & in_lon_range(lon_s, lo_lo, lo_hi)
        val, n = wmean(m)
        box_ok = exp_lo <= val <= exp_hi
        ok &= box_ok
        lines.append(f"  {name:<22s} A = {val:.4f} (n={n:5d})  "
                     f"want {exp_lo:.2f}-{exp_hi:.2f}  -> {'PASS' if box_ok else 'FAIL'}")

    # (d) Apollo sites. Point sites are a fair test only where facet centers
    # fall inside the site disk. On a coarse mesh the nearest facet is reported
    # as advisory and does not count, since it mixes mare with the brighter rim,
    # and the result rests on tests (a)-(c).
    fv = unit_vecs(flat, lon_s)
    cos_r = np.cos(np.radians(SITE_RADIUS_DEG))
    for name, la, lo in APOLLO_SITES:
        av = unit_vecs(np.array([la]), np.array([lo]))[0]
        dot = fv @ av
        m = dot >= cos_r
        resolved = bool(m.any())
        if not resolved:  # coarse mesh: report the single nearest face, advisory
            m = np.zeros_like(dot, dtype=bool)
            m[int(np.argmax(dot))] = True
        val, n = wmean(m)
        site_ok = val <= APOLLO_MARE_MAX
        if resolved:
            ok &= site_ok
            verdict = "PASS" if site_ok else "FAIL"
        else:
            verdict = ("ADVISORY (mesh too coarse to resolve the site; "
                       "nearest face only, not gated)")
        lines.append(f"  {name:<34s} A = {val:.4f} (n={n:4d})  "
                     f"want <= {APOLLO_MARE_MAX:.2f} (mare)  -> {verdict}")

    return ok, lines


def read_albedo_bin(path):
    """Read a per-face albedo file: uint64 face count, then that many float64.

    Parameters
    ----------
    path : str
        File path.

    Returns
    -------
    ndarray, shape (n_faces,)
        Albedo of each facet.

    Raises
    ------
    ValueError
        If the file holds fewer values than its count.
    """
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        a = np.fromfile(f, dtype="<f8", count=n)
    if a.size != n:
        raise ValueError(f"{path}: expected {n} values, got {a.size}")
    return a


def read_topo_latlon(path):
    """Read the facet latitudes and longitudes of a PTMTOPO mesh file.

    The layout, as written by ``MeshUtils::exportMeshToFile``, is the 7-byte
    magic "PTMTOPO", int32 resolution, uint64 nv, uint64 nf, nv x 3 float64
    vertices, nf x 3 int32 faces, nv float64 elevations, nf x 3 float64
    normals, nf x 3 float64 centers, nf float64 latitudes and nf float64
    longitudes, little-endian.

    Parameters
    ----------
    path : str
        File path.

    Returns
    -------
    nf : int
        Number of facets.
    lat, lon : ndarray, shape (nf,)
        Facet latitudes and longitudes [deg].

    Raises
    ------
    ValueError
        If the magic is wrong or the file is short.
    """
    with open(path, "rb") as f:
        magic = f.read(7)
        if magic != b"PTMTOPO":
            raise ValueError(f"{path}: bad magic {magic!r}")
        struct.unpack("<i", f.read(4))  # resolution, not used
        nv = struct.unpack("<Q", f.read(8))[0]
        nf = struct.unpack("<Q", f.read(8))[0]
        off = 7 + 4 + 8 + 8
        off += nv * 3 * 8          # vertices
        off += nf * 3 * 4          # faces (int32)
        off += nv * 8              # elevations
        off += nf * 3 * 8          # normals
        off += nf * 3 * 8          # centers
        f.seek(off)
        lat = np.fromfile(f, dtype="<f8", count=nf)
        lon = np.fromfile(f, dtype="<f8", count=nf)
    if lat.size != nf or lon.size != nf:
        raise ValueError(f"{path}: lat/lon short read")
    return nf, lat, lon


def fits_sample(data, lat, lon):
    """Nearest-pixel values of a global map at many points.

    The header is not read. The map is assumed to span latitude -90 to 90 deg
    from row 0 and east longitude 0 to 360 deg from column 0.

    Parameters
    ----------
    data : ndarray, shape (ny, nx)
        Map.
    lat, lon : ndarray
        IAU_MOON latitudes and east longitudes [deg].

    Returns
    -------
    ndarray
        Map values.
    """
    ny, nx = data.shape
    r = np.clip(np.round((lat + 90.0) * (ny / 180.0)).astype(int), 0, ny - 1)
    c = (np.round((np.mod(lon, 360.0)) * (nx / 360.0)).astype(int)) % nx
    return data[r, c]


def unit_vecs(lat_deg, lon_deg):
    """Unit vectors, shape (..., 3), of latitudes and longitudes in degrees."""
    la = np.radians(lat_deg)
    lo = np.radians(lon_deg)
    return np.stack([np.cos(la) * np.cos(lo),
                     np.cos(la) * np.sin(lo),
                     np.sin(la)], axis=-1)


def nearest_face_albedo(anchor_lat, anchor_lon, face_lat, face_lon, alb):
    """Albedo, latitude and longitude of the facet nearest to a point [deg]."""
    av = unit_vecs(np.array([anchor_lat]), np.array([anchor_lon]))[0]
    fv = unit_vecs(face_lat, face_lon)
    dot = fv @ av
    idx = int(np.argmax(dot))
    return alb[idx], face_lat[idx], face_lon[idx]


def main(argv=None):
    """Command-line entry point. Returns 0 if every test passes, else 1."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins-dir", required=True)
    ap.add_argument("--topo-dir", required=True)
    ap.add_argument("--fits", default=None, help="CORRECTED FITS")
    ap.add_argument("--fits-mislabeled", default=None)
    ap.add_argument("--geographic", action="store_true",
                    help="also run the area-statistic geographic detector (no FITS needed)")
    ap.add_argument("--camera-bin", default=None)
    ap.add_argument("--res", type=int, nargs="+", default=[3, 4, 5, 6, 7, 8, 9])
    args = ap.parse_args(argv)

    if not args.fits and not args.geographic:
        ap.error("nothing to check: pass --fits, --geographic, or both")

    data = None
    if args.fits:
        from astropy.io import fits
        with fits.open(args.fits) as h:
            data = h[0].data.astype(np.float64)
        print(f"[verify] corrected FITS {args.fits} shape={data.shape} "
              f"range={data.min():.4f}..{data.max():.4f}")

    ok = True
    for res in args.res:
        binp = f"{args.bins_dir}/Moon_Albedo_res{res}.bin"
        topop = f"{args.topo_dir}/topo_moon_ico{res}.bin"
        alb = read_albedo_bin(binp)
        nf, flat, flon = read_topo_latlon(topop)
        if nf != alb.size:
            print(f"[verify] res{res}: FACE COUNT MISMATCH bin={alb.size} topo={nf}")
            ok = False
            continue

        # Maria-dark test
        m_alb = [nearest_face_albedo(la, lo, flat, flon, alb)[0] for la, lo in MARIA]
        h_alb = [nearest_face_albedo(la, lo, flat, flon, alb)[0] for la, lo in HIGHLANDS]
        m_mean, h_mean = float(np.mean(m_alb)), float(np.mean(h_alb))
        contrast = h_mean - m_mean

        if args.geographic:
            geo_ok, geo_lines = geographic_report(alb, flat, flon)
            print(f"[verify] res{res}: geographic detector -> "
                  f"{'PASS' if geo_ok else 'FAIL'}")
            for line in geo_lines:
                print(line)
            if not geo_ok:
                ok = False

        if data is None:
            # Without a FITS map the maria-dark contrast is the only point test
            contrast_ok = contrast > 0.02
            if not contrast_ok:
                ok = False
            print(f"[verify] res{res}: faces={nf}  maria={m_mean:.4f} "
                  f"highland={h_mean:.4f} contrast={contrast:+.4f} -> "
                  f"{'PASS' if contrast_ok else 'FAIL'} "
                  f"(FITS RMS checks skipped -- no --fits given)")
            continue

        # RMS against the FITS map under each candidate misregistration. The one
        # with the smallest RMS names the faulty axis, which the maria-dark
        # contrast alone cannot do.
        transforms = {
            "true (+lat, lon)": (flat, flon),
            "lon+180 (longitude roll)": (flat, flon + 180.0),
            "-lat (latitude flip)": (-flat, flon),
            "-lat & lon+180": (-flat, flon + 180.0),
        }
        rms = {k: float(np.sqrt(np.mean((alb - fits_sample(data, la, lo)) ** 2)))
               for k, (la, lo) in transforms.items()}
        rms_true = rms["true (+lat, lon)"]
        rms_flip = rms["lon+180 (longitude roll)"]
        best = min(rms, key=rms.get)

        verdict = "PASS" if (contrast > 0.02 and rms_true < 0.02 and rms_true < rms_flip) else "FAIL"
        if verdict == "FAIL":
            ok = False
        print(f"[verify] res{res}: faces={nf}  maria={m_mean:.4f} highland={h_mean:.4f} "
              f"contrast={contrast:+.4f}  RMS(true)={rms_true:.4f} RMS(lon+180)={rms_flip:.4f}  -> {verdict}")
        if verdict == "FAIL":
            detail = "  ".join(f"{k}={v:.4f}" for k, v in rms.items())
            print(f"           RMS by transform: {detail}")
            print(f"           best explanation: '{best}' -> "
                  + ("registration is CORRECT on both axes; the failure is elsewhere"
                     if best.startswith("true") else f"the map is mis-registered as '{best}'"))
        if res == 9:
            print("           maria per-anchor:    " +
                  ", ".join(f"{lo:.0f}E={a:.3f}" for (la, lo), a in zip(MARIA, m_alb)))
            print("           highland per-anchor: " +
                  ", ".join(f"{lo:.0f}E={a:.3f}" for (la, lo), a in zip(HIGHLANDS, h_alb)))

    # Element-by-element comparison with the camera file (no topo mesh needed)
    if args.camera_bin:
        regen9 = read_albedo_bin(f"{args.bins_dir}/Moon_Albedo_res9.bin")
        cam = read_albedo_bin(args.camera_bin)
        if regen9.size != cam.size:
            print(f"[verify] CAMERA size mismatch regen={regen9.size} camera={cam.size} -> FAIL")
            ok = False
        else:
            d = regen9 - cam
            rms = float(np.sqrt(np.mean(d ** 2)))
            mx = float(np.max(np.abs(d)))
            nexact = int(np.sum(d == 0.0))
            verdict = "PASS" if rms < 1e-6 else ("CLOSE" if rms < 5e-3 else "FAIL")
            print(f"[verify] CAMERA res9 regen-vs-existing: RMS={rms:.3e} maxabs={mx:.3e} "
                  f"exact-equal={nexact}/{cam.size} -> {verdict}")
            if verdict == "FAIL":
                ok = False

    if args.fits_mislabeled:
        from astropy.io import fits
        with fits.open(args.fits_mislabeled) as h:
            _ = h[0].data  # opened and named in the output only, not tested
        print(f"[verify] (mislabeled FITS referenced: {args.fits_mislabeled})")

    print(f"[verify] OVERALL: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
