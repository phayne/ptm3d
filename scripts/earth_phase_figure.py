#!/usr/bin/env python3
"""Earth's reflected light against phase angle: the two PTM3D laws and observations.

Draws docs/figures/earth_phase_function.png (or ``--out``) and prints, as JSON,
the residuals of the earth_empirical and lambert laws against the
disk-integrated measurements the earth_empirical law was fit to:

  * earthshine apparent albedo 1998-2014, visible (Palle et al. 2016, Fig. 1,
    12 points read off the published curve, with the 1-sigma band of the
    nightly values),
  * DSCOVR/EPIC disk-mean reflectance near full phase, 2-12 deg (Jiang et al.
    2018, Fig. 4, with the reflectance definition of Geogdzhayev and Marshak
    2018), taken as a broadband geometric albedo 0.225 +- 0.03 at 8 deg,
  * EPOXI apparent albedo, 300-1000 nm, at 57 and 77 deg (Cowan et al. 2009).

The quantity compared is the Lambert-equivalent apparent albedo
A*(a) = E / (F (R/d)^2 (2/3) Phi_L(a)), with E the normal irradiance at
distance d from Earth's center. The lambert law has A* = 0.306 at every phase. The JSON
also holds the Bond albedo of the law, (4/3) integral of A* Phi_L sin a over
a from 0 to pi. With ``--run``, the A* the engine delivered is recovered from a
finished Moon run made with earth_empirical (primary_reflected,
body_positions.csv and mesh.ply), at face-steps where Earth is more than
30 deg above the face plane, drawn as 5-deg means over the curve and
integrated over 1-deg phase bins for the engine's Bond albedo.

Usage:
  python3 scripts/earth_phase_figure.py [--run RUN_DIR] [--out PNG] [--json OUT.json]

Needs NumPy and matplotlib. It uses the pretty_plots style when that package
is installed and prints a note when it is not.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import ptm_primary_flux_check as pfc  # noqa: E402

S0, KM_PER_AU, R_EARTH, A_LAMBERT = 1361.0, 149597870.7, 6371.0, 0.306
D_MEAN = 384400.0
G = S0 * (R_EARTH / D_MEAN) ** 2           # W m^-2 per unit geometric albedo, at full phase

# Palle et al. (2016) Fig. 1: cubic-fit line read off the figure, sigma the 1-sigma band.
ES_PHASE = np.array([30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140.])
ES_A = np.array([.26, .25, .245, .245, .255, .275, .31, .37, .45, .55, .66, .80])
ES_SIG = np.array([.03, .03, .03, .03, .03, .03, .03, .035, .04, .05, .06, .08])
EPIC_PHASE, EPIC_P, EPIC_P_SIG = 8.0, 0.225, 0.03
EPOXI = [(57.0, 0.21, 0.025), (77.0, 0.21, 0.025)]


def phi_l(a):
    """Lambert-sphere phase function [sin a + (pi - a) cos a] / pi, a [rad]."""
    return (np.sin(a) + (np.pi - a) * np.cos(a)) / np.pi


def a_star(a):
    """Apparent albedo A*(a) of the earth_empirical law, a [rad]."""
    return pfc.apparent_albedo("earth_empirical", None, np.asarray(a, dtype=float))


def engine_astar(run_dir):
    """Apparent albedo the engine delivered, recovered from a run's outputs.

    Uses the radial direction of each face centroid as the face normal, as
    the engine does on an icosphere, and keeps face-steps with
    cos theta > 0.5 and Phi_L(a) > 1e-3.

    Parameters
    ----------
    run_dir : str or pathlib.Path
        A finished Moon run.

    Returns
    -------
    phase : numpy.ndarray
        Phase angle of each kept face-step [deg].
    a_star : numpy.ndarray
        A* = E / (F (R/d)^2 (2/3) Phi_L(a) cos theta) at the same face-steps.
    """
    import csv
    run_dir = Path(run_dir)
    rows = list(csv.DictReader(open(run_dir / "body_positions.csv")))
    sun = np.array([[float(r["sun_x"]), float(r["sun_y"]), float(r["sun_z"])] for r in rows])
    pri = np.array([[float(r["primary_x"]), float(r["primary_y"]), float(r["primary_z"])]
                    for r in rows])
    cent, _ = pfc.read_mesh(str(run_dir / "mesh.ply"))
    if np.linalg.norm(cent[0]) > 10000.0:
        cent = cent / 1000.0
    norm = cent / np.linalg.norm(cent, axis=1)[:, None]   # icosphere: analytic radial normals
    files = sorted((run_dir / "primary_reflected").glob("primary_reflected_*.bin"))
    ph, ast = [], []
    for k, f in enumerate(files[:len(rows)]):
        e = pfc.read_bin(str(f))
        rel = pri[k] - cent
        d = np.linalg.norm(rel, axis=1)
        u = rel / d[:, None]
        cth = np.einsum("ij,ij->i", norm, u)
        es = sun[k] - pri[k]
        F = S0 / (np.linalg.norm(es) / KM_PER_AU) ** 2
        a = np.arccos(np.clip(-(u @ (es / np.linalg.norm(es))), -1, 1))
        m = (cth > 0.5) & (phi_l(a) > 1e-3)
        ph.append(np.degrees(a[m]))
        ast.append(e[m] / (F * (R_EARTH / d[m]) ** 2 * (2.0 / 3.0) * phi_l(a[m]) * cth[m]))
    return np.concatenate(ph), np.concatenate(ast)


def score(engine=None):
    """Residuals of both laws against the observations, and Bond albedos.

    Parameters
    ----------
    engine : tuple of numpy.ndarray, optional
        (phase [deg], A*) from :func:`engine_astar`. Adds the engine's
        deviation from the law and its Bond albedo.

    Returns
    -------
    dict
        JSON-ready results.
    """
    out = {}
    r = a_star(np.radians(ES_PHASE)) - ES_A
    out["earthshine_residual_new"] = r.tolist()
    out["earthshine_mean_abs_residual_new"] = float(np.mean(np.abs(r)))
    out["earthshine_within_1sigma_new"] = int(np.sum(np.abs(r) <= ES_SIG))
    rl = A_LAMBERT - ES_A
    out["earthshine_mean_abs_residual_lambert"] = float(np.mean(np.abs(rl)))
    out["earthshine_within_1sigma_lambert"] = int(np.sum(np.abs(rl) <= ES_SIG))
    out["earthshine_n"] = int(ES_A.size)
    out["epoxi"] = [dict(phase=ph, data=v, law=float(a_star(np.radians(ph))),
                         law_over_data=float(a_star(np.radians(ph)) / v),
                         lambert_over_data=A_LAMBERT / v) for ph, v, _ in EPOXI]
    p8 = float((2.0 / 3.0) * a_star(np.radians(EPIC_PHASE)) * phi_l(np.radians(EPIC_PHASE)))
    out["epic_p_at_8deg"] = dict(data=EPIC_P, sigma=EPIC_P_SIG, law=p8,
                                 lambert=float((2 / 3) * A_LAMBERT * phi_l(np.radians(8.0))))
    a = np.linspace(0, np.pi, 200001)
    out["bond_law_numeric"] = float((4 / 3) * np.trapz(a_star(a) * phi_l(a) * np.sin(a), a))
    a129 = np.radians(129.0)
    out["lcross_129deg_law_over_lambert"] = float(a_star(a129) / A_LAMBERT)
    if engine is not None:
        ph, ast = engine
        out["engine_samples"] = int(ph.size)
        out["engine_phase_range_deg"] = [float(ph.min()), float(ph.max())]
        dev = ast / a_star(np.radians(ph)) - 1.0
        out["engine_vs_law_max_rel"] = float(np.abs(dev).max())
        # Bond albedo from the engine's own A*: 1-deg phase bins, integrated
        # with the weight (4/3) Phi_L sin a. The law fills the bins the run did
        # not visit.
        edges = np.linspace(0, 180, 181)
        idx = np.digitize(ph, edges) - 1
        mid = 0.5 * (edges[1:] + edges[:-1])
        bins = np.array([ast[idx == i].mean() if np.any(idx == i) else np.nan
                         for i in range(180)])
        filled = np.where(np.isnan(bins), a_star(np.radians(mid)), bins)
        am = np.radians(mid)
        out["bond_engine"] = float((4 / 3) * np.sum(filled * phi_l(am) * np.sin(am)) * np.radians(1.0))
        out["bond_engine_phase_bins_from_run"] = int(np.sum(~np.isnan(bins)))
    return out


def figure(out_png, engine=None):
    """Draw A* (top) and the normal irradiance at 384,400 km (bottom) against phase angle."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import pretty_plots
        pretty_plots.use()
    except ImportError:
        print("NOTE: pretty_plots is not installed; matplotlib defaults are used.")
    ag = np.linspace(0.0, 180.0, 1801)
    ar = np.radians(ag)
    c_new, c_old, ink = "#2a78d6", "#eb6834", "#3d3c39"
    fig, (ax, axe) = plt.subplots(2, 1, figsize=(7.5, 8.5), sharex=True,
                                  gridspec_kw=dict(height_ratios=[1.0, 1.0]))
    ax.plot(ag, a_star(ar), color=c_new, lw=2, label="earth_empirical (Bond albedo 0.294)")
    ax.axhline(A_LAMBERT, color=c_old, lw=2, ls="--", label="lambert (Bond albedo 0.306)")
    if engine is not None:
        ph, ast = engine
        edges = np.arange(0.0, 181.0, 5.0)
        idx = np.digitize(ph, edges) - 1
        bm = [(0.5 * (edges[i] + edges[i + 1]), ast[idx == i].mean())
              for i in range(len(edges) - 1) if np.any(idx == i)]
        bx, by = np.array(bm).T
        ax.plot(bx, by, "x", ms=6, mew=1.5, color="#0b6b3a",
                label="Engine output, one lunation (5-deg means)")
    ax.errorbar(ES_PHASE, ES_A, ES_SIG, fmt="o", ms=5, color=ink, mfc="white", capsize=2,
                label="Earthshine 1998-2014 (Palle et al. 2016)")
    for i, (p_, v, s) in enumerate(EPOXI):
        ax.errorbar(p_, v, s, fmt="s", ms=5, color=ink, capsize=2,
                    label="EPOXI 2008 (Cowan et al. 2009)" if i == 0 else None)
    epic_a = 1.5 * EPIC_P / phi_l(np.radians(EPIC_PHASE))
    epic_s = 1.5 * EPIC_P_SIG / phi_l(np.radians(EPIC_PHASE))
    ax.errorbar(EPIC_PHASE, epic_a, epic_s, fmt="D", ms=5, color=ink, capsize=2,
                label="DSCOVR/EPIC (Jiang et al. 2018)")
    ax.set_ylabel("Apparent albedo $A^*$", fontsize=13)
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.set_title("Earth's reflected sunlight vs phase angle", fontsize=11)
    for a_ in (ax, axe):
        a_.tick_params(labelsize=11)

    E_new = G * (2 / 3) * a_star(ar) * phi_l(ar)
    E_old = G * (2 / 3) * A_LAMBERT * phi_l(ar)
    axe.plot(ag, E_new, color=c_new, lw=2, label="earth_empirical")
    axe.plot(ag, E_old, color=c_old, lw=2, ls="--", label="lambert")
    axe.errorbar(ES_PHASE, G * (2 / 3) * ES_A * phi_l(np.radians(ES_PHASE)),
                 G * (2 / 3) * ES_SIG * phi_l(np.radians(ES_PHASE)),
                 fmt="o", ms=5, color=ink, mfc="white", capsize=2)
    for p_, v, s in EPOXI:
        axe.errorbar(p_, G * (2 / 3) * v * phi_l(np.radians(p_)),
                     G * (2 / 3) * s * phi_l(np.radians(p_)), fmt="s", ms=5, color=ink, capsize=2)
    axe.errorbar(EPIC_PHASE, G * EPIC_P, G * EPIC_P_SIG, fmt="D", ms=5, color=ink, capsize=2)
    axe.set_yscale("log")
    axe.set_ylim(1e-4, 0.15)
    axe.set_ylabel("Irradiance (W m$^{-2}$)", fontsize=13)
    axe.set_xlabel("Earth phase angle (deg; 0 = full Earth)", fontsize=13)
    axe.set_title("Normal irradiance at 384,400 km", fontsize=10)
    axe.set_xlim(0, 180)
    axe.legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    print(f"wrote {out_png}")


def main():
    """Score the laws, print and optionally write the JSON, and draw the figure."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="a Moon run made with earth_empirical")
    ap.add_argument("--out", default=str(REPO / "docs/figures/earth_phase_function.png"))
    ap.add_argument("--json", default=None, help="write the residuals here")
    a = ap.parse_args()
    eng = engine_astar(a.run) if a.run else None
    s = score(eng)
    print(json.dumps(s, indent=1))
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        json.dump(s, open(a.json, "w"), indent=1)
    figure(a.out, eng)


if __name__ == "__main__":
    main()
