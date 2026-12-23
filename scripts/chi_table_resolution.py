#!/usr/bin/env python3
"""Accuracy of the tabulated thermal-beaming factor chi on the geometry of a run.

The script reproduces the Smith (1967) beaming factor of
src/cpp/radiation/smith_beaming.h (33-node Gaussian slope quadrature with
micro-facet area weight 1/m_z, Smith masking, normalization Z over 24 x 48
emission cells, values limited to [0, 4]) at w = 32.5 deg. It draws
flux-weighted (cos_sun, cos_e, cos_psi) triples from the pair distribution
of a run, evaluates chi at each triple directly, and compares the mean
with the trilinear lookup of tables indexed by (cos_sun, cos_e, cos_psi) at six
resolutions and by (cos_sun, cos_e, cos_phi), the axes smith_beaming.h uses, at
four. On a regular cos_psi grid many cells are geometrically unreachable and
hold chi = 1, which biases the lookup near cos_phi = 1. Unlike the engine, the
direct evaluation and the cos_phi lookup return 1 for any |cos_phi| > 1, with
no tolerance for rounding. The tables are printed. Requires scipy.

The pair distribution (--pairs, or the PTM_CHI_PAIRS environment variable,
default calc10_pairs.npy in the current directory) is an .npy array of shape
(N, >= 6) with column 2 the IR flux the pair delivers (the weight), column 3
cos(incidence) on the emitting facet, column 4 cos(emission) toward the
receiver and column 5 cos_psi = d . s_hat. It is computed from a run's view
factors and temperatures by a separate script and is not in the repository.
The exit status is 1 when the file does not exist, otherwise 0.
"""
import os
import argparse
from pathlib import Path
import numpy as np
from scipy.special import erfc

DEFAULT_PAIRS = Path(os.environ.get("PTM_CHI_PAIRS", "calc10_pairs.npy"))
PAIRS = DEFAULT_PAIRS
W_DEG = 32.5    # RMS slope w [deg]
NQ = 33         # slope quadrature nodes per axis
NT, NP = 24, 48  # polar and azimuth cells of the normalization Z

# Gaussian slope quadrature: nodes u in [-4, 4], weights exp(-u^2/2) summing to 1
U = np.linspace(-4.0, 4.0, NQ)
GW = np.exp(-0.5 * U * U)
GW /= GW.sum()


def lam(a):
    """Smith (1967) Lambda(a) = (exp(-a^2)/(a sqrt(pi)) - erfc(a))/2, 0 for a > 8,
    with a held at 1e-6 or above."""
    a = np.maximum(a, 1e-6)
    out = 0.5 * (np.exp(-a * a) / (a * np.sqrt(np.pi)) - erfc(a))
    return np.where(a > 8.0, 0.0, out)


def G1(ct, w):
    """Smith masking G_1 = 1/(1 + Lambda(cot(theta)/(sqrt(2) w))), 0 at cos <= 0, 1 at cos >= 1."""
    ct = np.clip(ct, 0.0, 1.0)
    st = np.sqrt(np.maximum(0.0, 1.0 - ct * ct))
    return np.where(ct <= 0.0, 0.0,
                    np.where(ct >= 1.0, 1.0,
                             1.0 / (1.0 + lam(ct / np.maximum(st, 1e-9) / (np.sqrt(2.0) * w)))))


def micro(w):
    """Micro-facet normals m = (-p, -q, 1)/sqrt(1 + p^2 + q^2) and their weights.

    Parameters
    ----------
    w : float
        Slope standard deviation [rad].

    Returns
    -------
    M : ndarray, shape (NQ * NQ, 3)
        Unit normals for slopes p, q = w u on the quadrature grid.
    Wt : ndarray, shape (NQ * NQ,)
        Products of the one-dimensional weights.
    """
    P, Q = np.meshgrid(w * U, w * U, indexing="ij")
    Wt = np.outer(GW, GW)
    inv = 1.0 / np.sqrt(1.0 + P * P + Q * Q)
    M = np.stack([-P * inv, -Q * inv, inv], -1).reshape(-1, 3)
    return M, Wt.ravel()


def I_of(s, d, M, Wt):
    """Slope integral I = Σ Wt max(0, m . s) max(0, m . d) / m_z (smith::integral).

    Parameters
    ----------
    s, d : ndarray, shape (3,)
        Sun and emission directions in the frame of the mean normal.
    M, Wt : ndarray
        Normals and weights from ``micro``.

    Returns
    -------
    float
        I(s, d).
    """
    ms = M @ s
    md = M @ d
    return float((Wt * np.maximum(ms, 0.0) * np.maximum(md, 0.0) / M[:, 2]).sum())


def Z_of(cs, w, M, Wt):
    """Normalization Z = ∫ G_1 I dOmega over the emission hemisphere for cos_sun =
    ``cs``, midpoint rule on NT x NP cells, held at 1e-12 or above
    (smith::chiNormalization)."""
    ss = np.sqrt(max(0.0, 1.0 - cs * cs))
    s = np.array([ss, 0.0, cs])
    Z = 0.0
    dt = (np.pi / 2) / NT
    dp = 2 * np.pi / NP
    for it in range(NT):
        te = (it + 0.5) * dt
        ce, se = np.cos(te), np.sin(te)
        g = G1(ce, w)
        for ip in range(NP):
            ph = (ip + 0.5) * dp
            d = np.array([se * np.cos(ph), se * np.sin(ph), ce])
            Z += g * I_of(s, d, M, Wt) * se * dt * dp
    return max(Z, 1e-12)


def chi_point(cs, ce, cp, w, M, Wt, Zc):
    """chi = pi G_1(cos_e) I / (cos_e Z) at one (cos_sun, cos_e, cos_psi), limited to [0, 4].

    The azimuth cosine is cos_phi = (cos_psi - cos_sun cos_e)/(sin_sun sin_e).
    Returns 1 when sin_sun sin_e <= 1e-9 or |cos_phi| > 1.

    Parameters
    ----------
    cs, ce, cp : float
        cos_sun, cos_e and cos_psi.
    w : float
        Slope standard deviation [rad].
    M, Wt : ndarray
        Normals and weights from ``micro``.
    Zc : float
        Normalization Z for this cos_sun.

    Returns
    -------
    float
        chi.
    """
    ss = np.sqrt(max(0.0, 1.0 - cs * cs))
    se = np.sqrt(max(0.0, 1.0 - ce * ce))
    den = ss * se
    if den <= 1e-9:
        return 1.0
    cphi = (cp - cs * ce) / den
    if cphi < -1.0 or cphi > 1.0:
        return 1.0
    sphi = np.sqrt(max(0.0, 1.0 - cphi * cphi))
    d = np.array([se * cphi, se * sphi, ce])
    s = np.array([ss, 0.0, cs])
    x = np.pi * G1(ce, w) * I_of(s, d, M, Wt) / (ce * Zc)
    return float(min(4.0, max(0.0, x)))


def build_table(ns, ne, npsi, w, M, Wt):
    """Table of chi at cell centers of a regular (cos_sun, cos_e, cos_psi) grid.

    Unreachable cells hold 1. This is the cos_psi indexing, not the cos_phi
    indexing of smith::buildChiTable (see ``build_table_cphi``).

    Parameters
    ----------
    ns, ne, npsi : int
        Number of cells along cos_sun and cos_e on [0, 1] and along cos_psi on
        [-1, 1].
    w : float
        Slope standard deviation [rad].
    M, Wt : ndarray
        Normals and weights from ``micro``.

    Returns
    -------
    ndarray, shape (ns, ne, npsi)
        chi.
    """
    tab = np.ones((ns, ne, npsi))
    for i_s in range(ns):
        cs = (i_s + 0.5) / ns
        Zc = Z_of(cs, w, M, Wt)
        for ie in range(ne):
            ce = (ie + 0.5) / ne
            for ip in range(npsi):
                cp = -1.0 + 2.0 * (ip + 0.5) / npsi
                tab[i_s, ie, ip] = chi_point(cs, ce, cp, w, M, Wt, Zc)
    return tab


def eval_table(tab, cs, ce, cp):
    """Trilinear lookup in a table, with indices held within the cell centers.

    The third coordinate is whatever the table is indexed by, on [-1, 1].
    Returns 1 where cos_sun <= 0 or cos_e <= 0.

    Parameters
    ----------
    tab : ndarray, shape (ns, ne, n3)
        Table from ``build_table`` or ``build_table_cphi``.
    cs, ce : ndarray
        cos_sun and cos_e of each point.
    cp : ndarray
        Third coordinate of each point on [-1, 1], cos_psi or cos_phi to match
        the table.

    Returns
    -------
    ndarray
        chi at each point, shape of ``cs``.
    """
    ns, ne, npsi = tab.shape
    out = np.ones_like(cs)
    act = (cs > 0.0) & (ce > 0.0)
    fs = np.clip(cs * ns - 0.5, 0.0, ns - 1.0)
    fe = np.clip(ce * ne - 0.5, 0.0, ne - 1.0)
    fp = np.clip((cp + 1.0) * 0.5 * npsi - 0.5, 0.0, npsi - 1.0)
    is0 = fs.astype(int); ie0 = fe.astype(int); ip0 = fp.astype(int)
    is1 = np.minimum(is0 + 1, ns - 1)
    ie1 = np.minimum(ie0 + 1, ne - 1)
    ip1 = np.minimum(ip0 + 1, npsi - 1)
    ds = fs - is0; de = fe - ie0; dp = fp - ip0
    c00 = tab[is0, ie0, ip0] * (1 - dp) + tab[is0, ie0, ip1] * dp
    c01 = tab[is0, ie1, ip0] * (1 - dp) + tab[is0, ie1, ip1] * dp
    c10 = tab[is1, ie0, ip0] * (1 - dp) + tab[is1, ie0, ip1] * dp
    c11 = tab[is1, ie1, ip0] * (1 - dp) + tab[is1, ie1, ip1] * dp
    c0 = c00 * (1 - de) + c01 * de
    c1 = c10 * (1 - de) + c11 * de
    return np.where(act, c0 * (1 - ds) + c1 * ds, out)


def main(nsamp=4000):
    """Compare the direct chi with cos_psi-indexed tables at six resolutions.

    Draws ``nsamp`` pairs with probability proportional to column 2 (seed 7),
    keeps those with cos_sun > 0 and cos_e > 0, and prints the percentiles of
    the three cosines, the direct flux-weighted mean chi, and for each table
    its mean, bias and percentiles of the relative error.
    """
    w = np.radians(W_DEG)
    M, Wt = micro(w)
    R = np.load(PAIRS, mmap_mode="r")
    wflux = np.asarray(R[:, 2], float)
    P = wflux / wflux.sum()
    rng = np.random.default_rng(7)
    idx = rng.choice(len(R), size=nsamp, replace=True, p=P)
    cs = np.asarray(R[idx, 3], float)
    ce = np.asarray(R[idx, 4], float)
    cp = np.asarray(R[idx, 5], float)
    keep = (cs > 0) & (ce > 0)
    cs, ce, cp = cs[keep], ce[keep], cp[keep]
    n = len(cs)
    print(f"# flux-weighted draws with cos_sun>0 and cos_e>0: {n} of {nsamp}")
    print(f"# cos_sun  p05={np.percentile(cs,5):.4f} p50={np.percentile(cs,50):.4f} "
          f"p95={np.percentile(cs,95):.4f}")
    print(f"# cos_e    p05={np.percentile(ce,5):.4f} p50={np.percentile(ce,50):.4f} "
          f"p95={np.percentile(ce,95):.4f}")
    print(f"# cos_psi  p05={np.percentile(cp,5):.4f} p50={np.percentile(cp,50):.4f} "
          f"p95={np.percentile(cp,95):.4f}")

    # Direct evaluation, with Z interpolated from 200 cos_sun nodes
    csg = np.linspace(0.0025, 0.9975, 200)
    Zt = np.array([Z_of(c, w, M, Wt) for c in csg])
    exact = np.empty(n)
    for k in range(n):
        exact[k] = chi_point(cs[k], ce[k], cp[k], w, M, Wt,
                             float(np.interp(cs[k], csg, Zt)))
    print(f"\nEXACT flux-weighted mean chi (w={W_DEG} deg) = {exact.mean():.4f}")

    print(f"\n{'grid ns x ne x npsi':>22}  {'mean chi':>9}  {'bias vs exact':>13}  "
          f"{'|err| p50':>9}  {'|err| p95':>9}  {'|err| max':>9}")
    for (ns, ne, npsi) in [(24, 24, 33), (24, 48, 33), (48, 48, 65),
                           (48, 96, 65), (48, 96, 129), (64, 128, 129)]:
        tab = build_table(ns, ne, npsi, w, M, Wt)
        got = eval_table(tab, cs, ce, cp)
        err = got - exact
        rel = np.abs(err) / np.maximum(exact, 1e-9)
        print(f"{ns:6d} x{ne:4d} x{npsi:4d}  {got.mean():9.4f}  "
              f"{got.mean()-exact.mean():+13.4f}  "
              f"{np.percentile(rel,50)*100:8.3f}%  {np.percentile(rel,95)*100:8.3f}%  "
              f"{rel.max()*100:8.3f}%")




# ---------------------------------------------------------------------------
# Tables indexed by cos_phi. chi is defined only where
# |cos_phi| = |(cos_psi - cos_sun cos_e)/(sin_sun sin_e)| <= 1, so on a regular
# cos_psi grid many cells are unreachable and hold 1, and every stencil across
# that boundary is pulled toward 1. The wall-to-floor flux lies near
# cos_phi = 1. On (cos_sun, cos_e, cos_phi) every cell is reachable.
# ---------------------------------------------------------------------------
def build_table_cphi(ns, ne, nph, w, M, Wt):
    """Table of chi at cell centers of a regular (cos_sun, cos_e, cos_phi) grid.

    This is the indexing of smith::buildChiTable.

    Parameters
    ----------
    ns, ne, nph : int
        Number of cells along cos_sun and cos_e on [0, 1] and along cos_phi on
        [-1, 1].
    w : float
        Slope standard deviation [rad].
    M, Wt : ndarray
        Normals and weights from ``micro``.

    Returns
    -------
    ndarray, shape (ns, ne, nph)
        chi.
    """
    tab = np.ones((ns, ne, nph))
    for i_s in range(ns):
        cs = (i_s + 0.5) / ns
        ss = np.sqrt(max(0.0, 1.0 - cs * cs))
        Zc = Z_of(cs, w, M, Wt)
        s = np.array([ss, 0.0, cs])
        for ie in range(ne):
            ce = (ie + 0.5) / ne
            se = np.sqrt(max(0.0, 1.0 - ce * ce))
            g1 = G1(ce, w)
            for ip in range(nph):
                cphi = -1.0 + 2.0 * (ip + 0.5) / nph
                sphi = np.sqrt(max(0.0, 1.0 - cphi * cphi))
                d = np.array([se * cphi, se * sphi, ce])
                x = np.pi * g1 * I_of(s, d, M, Wt) / (ce * Zc)
                tab[i_s, ie, ip] = min(4.0, max(0.0, x))
    return tab


def eval_table_cphi(tab, cs, ce, cp):
    """Trilinear lookup in a cos_phi table at (cos_sun, cos_e, cos_psi).

    cos_phi is computed from cos_psi. The result is 1 where
    sin_sun sin_e <= 1e-9, |cos_phi| > 1, cos_sun <= 0 or cos_e <= 0.

    Parameters
    ----------
    tab : ndarray, shape (ns, ne, nph)
        Table from ``build_table_cphi``.
    cs, ce, cp : ndarray
        cos_sun, cos_e and cos_psi of each point.

    Returns
    -------
    ndarray
        chi at each point, shape of ``cs``.
    """
    ss = np.sqrt(np.maximum(0.0, 1.0 - cs * cs))
    se = np.sqrt(np.maximum(0.0, 1.0 - ce * ce))
    den = ss * se
    cphi = np.where(den > 1e-9, (cp - cs * ce) / np.maximum(den, 1e-30), 0.0)
    ok = (den > 1e-9) & (cphi >= -1.0) & (cphi <= 1.0) & (cs > 0) & (ce > 0)
    cphi = np.clip(cphi, -1.0, 1.0)
    # Same trilinear lookup, with cos_phi on the third axis
    v = eval_table(tab, cs, ce, cphi)
    return np.where(ok, v, 1.0)


def arm2(nsamp=4000):
    """Compare the direct chi with cos_phi-indexed tables at four resolutions.

    Uses the same draws as ``main`` (seed 7) and prints the same table.
    """
    w = np.radians(W_DEG)
    M, Wt = micro(w)
    R = np.load(PAIRS, mmap_mode="r")
    wflux = np.asarray(R[:, 2], float); P = wflux / wflux.sum()
    rng = np.random.default_rng(7)
    idx = rng.choice(len(R), size=nsamp, replace=True, p=P)
    cs = np.asarray(R[idx, 3], float); ce = np.asarray(R[idx, 4], float)
    cp = np.asarray(R[idx, 5], float)
    keep = (cs > 0) & (ce > 0); cs, ce, cp = cs[keep], ce[keep], cp[keep]
    csg = np.linspace(0.0025, 0.9975, 200)
    Zt = np.array([Z_of(c, w, M, Wt) for c in csg])
    exact = np.array([chi_point(cs[k], ce[k], cp[k], w, M, Wt,
                                float(np.interp(cs[k], csg, Zt)))
                      for k in range(len(cs))])
    print(f"\n--- re-indexed on cphi (azimuth cosine) --- exact = {exact.mean():.4f}")
    print(f"{'grid ns x ne x nph':>22}  {'mean chi':>9}  {'bias vs exact':>13}  "
          f"{'|err| p50':>9}  {'|err| p95':>9}  {'|err| max':>9}")
    for (ns, ne, nph) in [(24, 24, 33), (24, 48, 33), (48, 48, 65), (48, 96, 65)]:
        tab = build_table_cphi(ns, ne, nph, w, M, Wt)
        got = eval_table_cphi(tab, cs, ce, cp)
        err = got - exact
        rel = np.abs(err) / np.maximum(exact, 1e-9)
        print(f"{ns:6d} x{ne:4d} x{nph:4d}  {got.mean():9.4f}  "
              f"{got.mean()-exact.mean():+13.4f}  "
              f"{np.percentile(rel,50)*100:8.3f}%  {np.percentile(rel,95)*100:8.3f}%  "
              f"{rel.max()*100:8.3f}%")


def _cli():
    """Command-line entry point. Exits with status 1 if the pair file is missing."""
    global PAIRS
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS,
                    help="measured flux-weighted pair distribution (.npy); see module docstring")
    ap.add_argument("--samples", type=int, default=4000,
                    help="flux-weighted draws (the exact method is O(samples) integrals)")
    a = ap.parse_args()
    if not a.pairs.exists():
        raise SystemExit(f"FATAL: pair distribution not found: {a.pairs}\n"
                         "It is a measurement, not a repo artifact -- regenerate it with "
                         "a pair-geometry script (calc10_geom.py) against the run you want to characterize, "
                         "or point --pairs at an existing copy. Refusing to invent one.")
    PAIRS = a.pairs
    main(a.samples)
    arm2(a.samples)


if __name__ == "__main__":
    _cli()
