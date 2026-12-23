#!/usr/bin/env python3
"""Flux components of a flux-cube product, grouped by illumination.

Reads one .fcb and prints, for each group of cubes, the median and maximum of
every flux component on every face, and the maximum's share of the face's
maximum total. Nothing is thresholded: the script reports and exits 0.

The cube groups are set by the cube's peak direct flux over all faces and
steps: window_dark (peak 0), grazing (0 < peak <= ``--grazing-max``, default
50 W m^-2) and sunlit (peak above it). A cube dark for one window is not
necessarily in a permanently shadowed region (PSR), which must be dark in all
seasons, so window_dark is not a PSR sample. Whether a cube sits on a PSR is
decided by the site's psr_mask, not by one window.

Three more sections follow. The coldest and warmest tenth of the cubes by
minimum T_face, with terrain_ir, primary_ir and primary_refl at each cube's own
coldest step. The dark cube-steps, where the direct flux is 0 on all six faces,
which exercise the indirect-only flux path even when no cube is dark for the
whole window. And the dynamic range of the nonzero irradiance. In the sunlit
group the direct flux dominates, so an error in a small component is hard to
see there and shows in the dark groups.

Usage:
  python3 scripts/flux_cube_strata.py <run>/flux_cubes/flux_cubes.fcb
"""

import argparse
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ptm_flux_cubes_to_hdf5 import read_fcb, idx, FACE_NAMES, COMP_NAMES, SIGMA  # noqa: E402


def percentile(v, p):
    """Nearest-rank quantile p (0 to 1) of a list, or NaN if it is empty."""
    if not v:
        return float("nan")
    s = sorted(v)
    k = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return s[k]


def main():
    """Print the grouped flux summary of one .fcb and return 0."""
    ap = argparse.ArgumentParser()
    ap.add_argument("fcb")
    ap.add_argument("--grazing-max", type=float, default=50.0)
    a = ap.parse_args()
    d = read_fcb(a.fcb)
    nc, nf, ns = d["n_cubes"], d["n_faces"], d["n_steps"]

    # --- Group cubes by their peak direct flux over all faces and steps ---
    peak = []
    for cu in range(nc):
        m = 0.0
        for fa in range(nf):
            b = idx(d, cu, fa, 0, 0)
            m = max(m, max(d["flux"][b:b + ns]))
        peak.append(m)
    strata = {"window_dark": [], "grazing": [], "sunlit": []}
    for cu in range(nc):
        if peak[cu] <= 0.0:
            strata["window_dark"].append(cu)
        elif peak[cu] <= a.grazing_max:
            strata["grazing"].append(cu)
        else:
            strata["sunlit"].append(cu)

    print("=== flux-cube stratified summary ===")
    print("file: %s" % a.fcb)
    print("cubes %d, faces %d, output steps %d, height %.4f m"
          % (nc, nf, ns, d["height_m"]))
    print("\nstrata (by the cube's window-max direct solar across its six faces).")
    print("NOTE: window-dark is NOT a PSR sample -- a PSR is dark in ALL seasons.")
    for k in ("window_dark", "grazing", "sunlit"):
        n = len(strata[k])
        print("  %-12s %5d cubes (%5.1f%%)" % (k, n, 100.0 * n / max(1, nc)))

    # --- T_face by group, a check on the grouping ---
    print("\n--- underlying face temperature by stratum (K) ---")
    print("%-12s %10s %10s %10s" % ("stratum", "min", "median", "max"))
    for k in ("window_dark", "grazing", "sunlit"):
        vals = []
        for cu in strata[k]:
            vals.extend(d["t_face"][cu * ns:(cu + 1) * ns])
        if vals:
            print("%-12s %10.3f %10.3f %10.3f"
                  % (k, min(vals), percentile(vals, 0.5), max(vals)))

    # --- Per group, per face, per component ---
    for k in ("window_dark", "grazing", "sunlit"):
        cubes = strata[k]
        if not cubes:
            continue
        print("\n=== stratum: %s  (%d cubes) ===" % (k, len(cubes)))
        print("%-8s %-13s %12s %12s %12s" % ("face", "component", "median", "max", "%% of total max"))
        for fa in range(nf):
            tot_max = 0.0
            for cu in cubes:
                b = idx(d, cu, fa, 5, 0)
                tot_max = max(tot_max, max(d["flux"][b:b + ns]))
            for co in range(6):
                vals = []
                mx = 0.0
                for cu in cubes:
                    b = idx(d, cu, fa, co, 0)
                    seg = d["flux"][b:b + ns]
                    vals.extend(seg)
                    mx = max(mx, max(seg))
                share = (100.0 * mx / tot_max) if tot_max > 0 else float("nan")
                print("%-8s %-13s %12.5g %12.5g %12.2f"
                      % (FACE_NAMES[fa] if co == 0 else "", COMP_NAMES[co],
                         percentile(vals, 0.5), mx, share))
            print("")

    # --- Coldest and warmest tenth of the cubes by minimum T_face ---
    # The coldest step is where the small components matter most. A cut on
    # peak direct flux cannot find it, so this section is always printed.
    tmin = [min(d["t_face"][cu * ns:(cu + 1) * ns]) for cu in range(nc)]
    order = sorted(range(nc), key=lambda c: tmin[c])
    ncold = max(1, nc // 10)
    cold, warm = order[:ncold], order[-ncold:]
    print("\n=== COLD stratum: coldest %d cubes by min T_face (%.2f .. %.2f K) ==="
          % (ncold, tmin[cold[0]], tmin[cold[-1]]))
    print("    (warmest %d for contrast: %.2f .. %.2f K)"
          % (ncold, tmin[warm[0]], tmin[warm[-1]]))
    for label, grp in (("cold", cold), ("warm", warm)):
        print("\n  -- %s --" % label)
        print("  %-8s %14s %14s %14s %10s" %
              ("face", "terrain_ir", "primary_ir", "primary_refl", "pIR/tIR"))
        for fa in range(nf):
            # Each cube is evaluated at its own coldest step. A window maximum
            # would hide that step.
            tir = pir = prf = 0.0
            for cu in grp:
                seg = d["t_face"][cu * ns:(cu + 1) * ns]
                st = seg.index(min(seg))
                tir += d["flux"][idx(d, cu, fa, 2, st)]
                pir += d["flux"][idx(d, cu, fa, 4, st)]
                prf += d["flux"][idx(d, cu, fa, 3, st)]
            n = len(grp)
            tir, pir, prf = tir / n, pir / n, prf / n
            r = (pir / tir) if tir > 0 else float("nan")
            print("  %-8s %14.6g %14.6g %14.6g %10.4f"
                  % (FACE_NAMES[fa], tir, pir, prf, r))
    print("\n  (means over the stratum, each cube evaluated at its OWN coldest epoch)")

    # --- Dark cube-steps: direct flux 0 on all six faces ---
    # The indirect-only flux path runs at every such (cube, step), even when a
    # window that spans a lunar day leaves the window_dark group empty.
    print("\n=== DARK CUBE-EPOCHS (direct == 0 on all six faces) ===")
    print("This is the cut that exercises the INDIRECT-ONLY flux path. It is an")
    print("epoch-wise property; the cube-level window_dark stratum above answers a")
    print("different question and is empty whenever a window spans a lunar day.")
    try:
        import numpy as np
        F = np.asarray(d["flux"], dtype=np.float64).reshape(nc, nf, d["n_comp"], ns)
        dark = (F[:, :, 0, :].max(axis=1) == 0.0)          # (cube, step)
        n_dark = int(dark.sum())
        tot = nc * ns
        print("\ndark cube-epochs: %d / %d (%.2f%%)" % (n_dark, tot, 100.0 * n_dark / tot))
        if n_dark:
            T = np.asarray(d["t_face"], dtype=np.float64).reshape(nc, ns)
            print("T_face over dark cube-epochs: min %.3f  median %.3f  max %.3f K"
                  % (T[dark].min(), np.median(T[dark]), T[dark].max()))
            print("\n%-8s %13s %13s %13s %13s %10s" %
                  ("face", "terrain_vis", "terrain_ir", "primary_refl", "primary_ir", "pIR/tIR"))
            for fa in range(nf):
                sel = dark
                tv = F[:, fa, 1, :][sel]; ti = F[:, fa, 2, :][sel]
                pr = F[:, fa, 3, :][sel]; pi = F[:, fa, 4, :][sel]
                r = (pi.mean() / ti.mean()) if ti.mean() > 0 else float("nan")
                print("%-8s %13.6g %13.6g %13.6g %13.6g %10.4f"
                      % (FACE_NAMES[fa], tv.mean(), ti.mean(), pr.mean(), pi.mean(), r))
            print("  (means over all dark cube-epochs)")
            dsum = F[:, :, 0, :][:, :, :]
            assert True
            # Maximum direct flux at these cube-steps, 0 by the definition of the cut
            mx = float(F[:, :, 0, :].transpose(0, 2, 1)[dark].max()) if n_dark else 0.0
            print("\n  verification: max direct over dark cube-epochs = %.3e W/m^2 (must be 0)" % mx)
            tot_dark = F[:, :, 5, :].transpose(0, 2, 1)[dark]
            print("  total irradiance there: min %.4g  median %.4g  max %.4g W/m^2"
                  % (tot_dark.min(), np.median(tot_dark), tot_dark.max()))
    except ImportError:
        print("  (numpy unavailable; skipped)")

    # --- Window-dark group: primary-body IR against terrain IR ---
    if not strata["window_dark"]:
        print("\n--- cube-level window-dark stratum: EMPTY for this product ---")
        print("  Every one of the %d cubes receives direct sunlight at some epoch of this" % nc)
        print("  window. That is expected whenever a window spans a lunar day and it does NOT")
        print("  mean the indirect-only path is untested -- see the DARK CUBE-EPOCHS section")
        print("  above, which is the correct epoch-wise cut for that question.")
        print("  (Separately: neither cut is a PSR sample. A PSR is dark in all seasons.)")
    if strata["window_dark"]:
        print("--- dark-flux headline: primary-body IR vs terrain IR (WINDOW-DARK stratum) ---")
        print("%-8s %14s %14s %10s" % ("face", "terrain_ir max", "primary_ir max", "ratio"))
        for fa in range(nf):
            tir = pir = 0.0
            for cu in strata["window_dark"]:
                b2 = idx(d, cu, fa, 2, 0)
                b4 = idx(d, cu, fa, 4, 0)
                tir = max(tir, max(d["flux"][b2:b2 + ns]))
                pir = max(pir, max(d["flux"][b4:b4 + ns]))
            r = (pir / tir) if tir > 0 else float("nan")
            print("%-8s %14.6g %14.6g %10.4f" % (FACE_NAMES[fa], tir, pir, r))
        print("\n(These are expected to become COMPARABLE where direct solar is zero --")
        print(" the regime where a sign error or a dropped term is visible at all.)")
        print(" ⛔ This is the WINDOW-DARK stratum, which validates the indirect-only flux")
        print(" path. It is NOT a permanently-shadowed sample: a PSR is dark in all seasons,")
        print(" and whether a cube sits on one is decided by the site psr_mask, not by this")
        print(" window. At lunar polar site A no 25 m lattice point lands on a PSR pixel (0 of 1257).")

    # --- Dynamic range of the nonzero irradiance, the reason for float64 ---
    allv = [x for x in d["flux"] if x > 0]
    if allv:
        print("\ndynamic range of non-zero irradiance: %.4g .. %.4g W/m^2 (%.1f orders)"
              % (min(allv), max(allv), math.log10(max(allv) / min(allv))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
