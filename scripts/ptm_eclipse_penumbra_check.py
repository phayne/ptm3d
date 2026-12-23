#!/usr/bin/env python3
"""Check the engine's direct-solar flux against the visible solar-disk fraction in an eclipse.

The engine tests each sample direction on the finite solar disk against the
primary's geometric sphere. The reference here makes the same assumptions: the
primary's disk, of angular radius asin(R_p/d_p), covers part of the Sun's
disk, of angular radius asin(R_sun/d_sun), and the visible fraction is 1 minus
the overlap area of the two circles (planar lens formula) over the area of the
Sun's disk. The disks are those seen from the face, so the umbra and the
penumbra, including the convergence of the umbra, follow from the geometry.
Atmospheric refraction and limb darkening are modeled in neither (the
engine's eclipse frames sample a uniform disk even when
illumination.solar_limb_darkening is set), so the check is of the
normalization of the disk sampling, not the shadow shape.

Geometry is evaluated from the probe face, the face of mesh.ply nearest
``--lat``/``--lon``, with the Sun and primary positions of body_positions.csv.
The engine's fraction is direct_solar / (S cos i), with
S = 1361 W m^-2 (1 AU / d_sun)^2 and i the angle between the Sun direction and
the radial direction through the face centroid.

Usage
-----
    python scripts/ptm_eclipse_penumbra_check.py OUTPUT_DIR \\
        [--primary EARTH] [--lat 0 --lon 0] [--steps 80:95]

Prints a per-step table of

    visible_fraction_true | direct_solar/full_flux (engine) | difference

over ``--steps a:b`` or, by default, every step whose true visible fraction is
below 1, then the RMS, worst and mean of the difference over the steps with a
partial disk (0 < fraction < 1), and exits

    0  PASS      RMS <= --rms-tol and worst <= --worst-tol
    1  FAIL      one of those tolerances is exceeded
    3  REFUSED   fewer than --min-partial-samples partial-phase steps

(2 is argparse's usage-error code and is not reused.)

The difference is a quantization error of the disk sampling. A coarse output
cadence gives few partial-phase steps and is unlikely to sample the tail of
its distribution, so no verdict is given below ``--min-partial-samples``
(default 30). The default tolerances are a pair: RMS <= 1/64 = 0.015625, the
weight of one sample at the minimum penumbral sample count of 64, and
worst <= 3/64 = 0.046875, about a 3-sigma excursion of that quantum. The mean
difference is printed for inspection: near zero, it means the direct energy
over the eclipse is conserved.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ptm_eclipse_diag import (PRIMARY_RADIUS_KM, read_body_positions,  # noqa: E402
                              read_ply_face_latlon, read_series)


def read_ply_face_centroids(path):
    """Face centroids in the mesh's own units, shape (n_faces, 3).

    The mesh.ply must be binary little-endian, with six float64 per vertex and,
    per face, a uchar count, that many int32 indices, and float32 latitude and
    longitude.
    """
    import struct
    with open(path, "rb") as fh:
        header = b""
        while b"end_header" not in header:
            chunk = fh.readline()
            if not chunk:
                raise SystemExit("mesh.ply: no end_header")
            header += chunk
        text = header.decode("ascii", "replace")
        if "binary_little_endian" not in text:
            raise SystemExit("mesh.ply: only binary_little_endian is supported")
        n_vert = n_face = 0
        for line in text.splitlines():
            if line.startswith("element vertex"):
                n_vert = int(line.split()[2])
            elif line.startswith("element face"):
                n_face = int(line.split()[2])
        verts = np.frombuffer(fh.read(n_vert * 6 * 8), dtype="<f8").reshape(n_vert, 6)[:, :3]
        blob = fh.read()
    cent = np.empty((n_face, 3), dtype=np.float64)
    off = 0
    for i in range(n_face):
        cnt = blob[off]
        off += 1
        idx = struct.unpack_from("<%di" % cnt, blob, off)
        off += 4 * cnt
        off += 8  # lat, lon floats
        cent[i] = verts[list(idx)].mean(axis=0)
    return cent

SUN_RADIUS_KM = 695700.0          # constants.cpp SUN_RADIUS [km]
SOLAR_CONSTANT = 1361.0           # constants.cpp SOLAR_CONSTANT [W m^-2]
KM_PER_AU = 149597870.7           # constants.cpp KM_PER_AU


def circle_overlap_area(r1, r2, d):
    """Overlap area of two circles of radii r1 and r2 whose centers are d apart.

    Planar lens formula, vectorized over d. Returns 0 for separate circles and
    the smaller circle's area when one contains the other. Units are those of
    the inputs squared (rad^2 for angular radii).
    """
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    d = np.asarray(d, dtype=float)
    out = np.zeros(np.broadcast(r1, r2, d).shape, dtype=float)

    separate = d >= (r1 + r2)
    contained = d <= np.abs(r1 - r2)
    partial = ~separate & ~contained

    out[contained] = np.pi * np.minimum(r1, r2)[contained] ** 2
    if np.any(partial):
        a, b, c = r1[partial] if r1.ndim else r1, r2[partial] if r2.ndim else r2, d[partial]
        a = np.broadcast_to(a, c.shape)
        b = np.broadcast_to(b, c.shape)
        t1 = a ** 2 * np.arccos(np.clip((c ** 2 + a ** 2 - b ** 2) / (2 * c * a), -1.0, 1.0))
        t2 = b ** 2 * np.arccos(np.clip((c ** 2 + b ** 2 - a ** 2) / (2 * c * b), -1.0, 1.0))
        t3 = 0.5 * np.sqrt(np.maximum(0.0, (-c + a + b) * (c + a - b) * (c - a + b) * (c + a + b)))
        out[partial] = t1 + t2 - t3
    return out


def visible_fraction(sun_km, primary_km, face_km, primary_radius_km):
    """Fraction of the solar disk not covered by the primary, seen from a face.

    Parameters
    ----------
    sun_km, primary_km : numpy.ndarray
        Sun and primary positions relative to the target's center [km],
        shape (n_steps, 3).
    face_km : numpy.ndarray
        Face position [km], shape (n_steps, 3).
    primary_radius_km : float
        Primary radius R_p [km].

    Returns
    -------
    visible : numpy.ndarray
        Visible fraction in [0, 1], 1 when the primary is farther than the Sun.
    d_sun : numpy.ndarray
        Face-Sun distance [km].
    sep, ang_sun, ang_pri : numpy.ndarray
        Angle between the Sun and primary centers, and the angular radii of
        the Sun and the primary [rad].
    """
    sun_rel = sun_km - face_km
    pri_rel = primary_km - face_km
    d_sun = np.linalg.norm(sun_rel, axis=1)
    d_pri = np.linalg.norm(pri_rel, axis=1)

    ang_sun = np.arcsin(np.clip(SUN_RADIUS_KM / d_sun, -1.0, 1.0))
    ang_pri = np.arcsin(np.clip(primary_radius_km / d_pri, -1.0, 1.0))

    cos_sep = np.einsum("ij,ij->i", sun_rel, pri_rel) / (d_sun * d_pri)
    sep = np.arccos(np.clip(cos_sep, -1.0, 1.0))

    covered = circle_overlap_area(ang_pri, ang_sun, sep) / (np.pi * ang_sun ** 2)
    # The primary can only occult if it is nearer than the Sun.
    covered = np.where(d_pri < d_sun, covered, 0.0)
    return np.clip(1.0 - covered, 0.0, 1.0), d_sun, sep, ang_sun, ang_pri


def main(argv=None):
    """Run the check on one run directory and return 0 (pass), 1 (fail) or 3 (refused)."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output_dir")
    ap.add_argument("--primary", default="EARTH")
    ap.add_argument("--primary-radius-km", type=float, default=None)
    ap.add_argument("--body-radius-km", type=float, default=None,
                    help="target body radius [km]; default = mean |face| from mesh.ply")
    ap.add_argument("--lat", type=float, default=0.0)
    ap.add_argument("--lon", type=float, default=0.0)
    ap.add_argument("--steps", default=None,
                    help="step window 'a:b' to gate on (default: every partial step)")
    # There is no single --tol: a command line that gives one fails as an
    # unrecognized argument.
    ap.add_argument("--rms-tol", type=float, default=1.0 / 64.0,
                    help="max allowed RMS |engine - truth| over partial steps, "
                         "in units of full flux (default 1/64, the heavyN=64 quantum)")
    ap.add_argument("--worst-tol", type=float, default=3.0 / 64.0,
                    help="max allowed worst |engine - truth| over partial steps, "
                         "in units of full flux (default 3/64, a ~3-sigma tail)")
    ap.add_argument("--min-partial-samples", type=int, default=30,
                    help="refuse to render a verdict (exit 2) below this many "
                         "partial-phase steps; a coarse cadence cannot falsify "
                         "a sampling-quantization residual (default 30)")
    args = ap.parse_args(argv)

    out = args.output_dir
    rp = args.primary_radius_km
    if rp is None:
        rp = PRIMARY_RADIUS_KM.get(args.primary.upper())
        if rp is None:
            raise SystemExit("unknown primary %r" % args.primary)

    utc, sun, pri = read_body_positions(os.path.join(out, "body_positions.csv"))
    n = len(utc)

    lat, lon = read_ply_face_latlon(os.path.join(out, "mesh.ply"))
    dlon = np.abs(((lon - args.lon + 180.0) % 360.0) - 180.0)
    face = int(np.argmin((lat - args.lat) ** 2 + dlon ** 2))

    # Probe-face position from the mesh itself, converted to km. Centroids more
    # than 10,000 units from the center are in meters, as in the engine's
    # kmToNativeScale.
    cent = read_ply_face_centroids(os.path.join(out, "mesh.ply"))
    fc = cent[face]
    r_native = float(np.linalg.norm(fc))
    fc_km = fc / 1000.0 if r_native > 10000.0 else fc
    r_body = float(np.linalg.norm(fc_km))
    if args.body_radius_km is not None:      # Rescale the face position to this radius
        fc_km = fc_km / r_body * args.body_radius_km
        r_body = args.body_radius_km
    face_dir = fc_km / np.linalg.norm(fc_km)
    face_km = np.broadcast_to(fc_km, (n, 3))

    vis, d_sun, sep, ang_sun, ang_pri = visible_fraction(sun, pri, face_km, rp)

    full = SOLAR_CONSTANT / (d_sun / KM_PER_AU) ** 2   # W/m^2 at normal incidence

    ds = read_series(out, "direct_solar", face, n)
    # cos(incidence) at the probe face, with the radial direction as its normal.
    sun_rel = sun - face_km
    sun_dir = sun_rel / np.linalg.norm(sun_rel, axis=1)[:, None]
    cos_inc = np.clip(np.einsum("ij,ij->i", sun_dir, np.broadcast_to(face_dir, (n, 3))), 0.0, 1.0)
    denom = full * cos_inc
    eng = np.where(denom > 0.0, ds / np.where(denom > 0.0, denom, 1.0), np.nan)

    print("run          : %s" % out)
    print("probe face   : %d at lat %.3f lon %.3f" % (face, lat[face], lon[face]))
    print("primary      : %s R=%.1f km ; body radius used %.1f km" %
          (args.primary.upper(), rp, r_body))
    print("partial steps: %s" % np.array2string(np.flatnonzero((vis > 1e-9) & (vis < 1.0 - 1e-9))))
    print()
    print("step  utc                    sep/deg  ang_pri  ang_sun  vis_true  engine   diff")
    if args.steps:
        a, b = (int(x) for x in args.steps.split(":"))
        window = range(a, min(b, n))
    else:
        window = np.flatnonzero(vis < 1.0 - 1e-9)

    resid = []
    for i in window:
        d = eng[i] - vis[i]
        if np.isfinite(d) and 0.0 < vis[i] < 1.0:
            resid.append(d)
        print("%4d  %-22s %7.4f  %7.4f  %7.4f  %8.4f  %7.4f  %+7.4f" %
              (i, utc[i], np.degrees(sep[i]), np.degrees(ang_pri[i]),
               np.degrees(ang_sun[i]), vis[i], eng[i], d))

    resid = np.asarray(resid, dtype=float)
    n_partial = resid.size
    worst = float(np.abs(resid).max()) if n_partial else 0.0
    rms = float(np.sqrt((resid ** 2).mean())) if n_partial else 0.0
    mean = float(resid.mean()) if n_partial else 0.0

    print()
    print("partial-phase steps gated : %d (minimum %d)" % (n_partial, args.min_partial_samples))
    print("residual, units of full flux:  RMS %.4f (tol %.4f) | worst %.4f (tol %.4f) | mean %+.4f"
          % (rms, args.rms_tol, worst, args.worst_tol, mean))

    if args.min_partial_samples < 30:
        print("WARNING: --min-partial-samples lowered to %d below the default 30; "
              "this weakens the gate." % args.min_partial_samples)

    if n_partial < args.min_partial_samples:
        print("VERDICT: REFUSED -- only %d partial-phase steps. This gate measures a "
              "SAMPLING-QUANTIZATION residual, and a coarse output cadence cannot "
              "falsify it: the same engine build scores worst 0.0147 at 15 min cadence "
              "(10 steps) and 0.0406 at 75 s cadence (109 steps). Re-run the eclipse "
              "arm with a finer output cadence." % n_partial)
        return 3

    ok = (rms <= args.rms_tol) and (worst <= args.worst_tol)
    if not ok:
        print("        RMS  %s ; worst %s" % (
            "OK" if rms <= args.rms_tol else "EXCEEDED",
            "OK" if worst <= args.worst_tol else "EXCEEDED"))
    print("VERDICT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
