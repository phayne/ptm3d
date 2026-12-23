#!/usr/bin/env python3
"""Compare the engine's sparse view-factor matrix with the offline Monte Carlo referee.

The engine side is built by vf_dump_sparse, the in-engine sparse calculator. The
referee side is mc_ref_pp (cosine-weighted Halton rays from each face centroid)
assembled by assemble_vf.py. Both are computed on one spherical cap (depth
d = 0.2 D, D = 100 m, normals into the bowl), whose terrain view factor
f = d^2/(d^2 + r^2) is the same for every face (Ingersoll et al., 1992).
Every face sees every other face, so the whole matrix is compared.

The referee is swept at NRAYS (--nrays) and 2 NRAYS with keps = --keps, at
2 NRAYS with keps = --keps-production, and at --nrays-fc08 rays. The engine
side is compared with the 2 NRAYS sweep. Per-entry statistics use only entries
with lambda = n F >= --lambda-floor, with n the ray budget of the comparison
(2 NRAYS for engine against referee, NRAYS for the referee against itself) and
F the larger of the two values, since an entry with few expected hits is
dominated by sampling noise.
  [X0]  At least --min-significant entries pass the lambda cut.
  [X1]  Mean |row-sum difference| <= --disc-factor x the larger of the two sides'
        |mean row sum - f|.
  [X2]  Worst |row-sum difference| <= 2 x --disc-factor x the same scale.
  [X3]  p99 per-entry relative difference <= --noise-factor x the p99 of the
        referee against itself at NRAYS and 2 NRAYS.
  [X4a] [X4b]  Each side's mean row sum within --closed-form-tol-pct percent of f.
  [X5]  The referee at keps-production differs from keps by at most
        --keps-deficit-max-pct percent in mean row sum.
  [X6]  At --nrays-fc08 rays (lambda of order 1) the referee's mean row sum is
        within --fc08-tol-pct percent of the engine's.
Row sums are scored against the discretization scale, not the ray noise: the
referee estimates the point view factor at each centroid, the engine integrates
over the face area, and on a curved faceted surface the two differ by an amount
that shrinks as the facets are refined. [X4] bounds both sides against f, so this tolerance
cannot grow without limit. [X6] checks for the 'hits' divisor bias, which is
absent when lambda >> 1 and inflates entries by up to 2x when lambda is of
order 1. --referee-divisor hits runs that estimator as a negative control
that must fail. The keps of 0.2 that other callers pass removes real near-field
partners on a smooth surface, so the comparison sweeps use 0.01 and [X5]
bounds the effect. mc_ref_pp uses one fixed Halton sequence, so the referee's
noise is estimated by doubling the ray budget, not by repeating with another
seed.
Not covered: the near-field estimator (a centroid launch cannot score an
area-integrated near-field entry, so test_vf_production covers it), the
H-matrix and Monte Carlo in-engine builders, neighbor truncation, and
occlusion (all pairs on the cap are mutually visible).

vf_dump_sparse is --vf-dump-sparse, $PTM_VF_DUMP_SPARSE, or build/bin or
build-gpu/bin in the repository. Exits 1 if it is missing. Prints the verdicts
and a PASS or FAILED line, and exits 0 when every verdict passes, 1 otherwise.
The work directory (default $TMPDIR/vf_xagree) is deleted at the end unless
--keep is given.

Usage:
  test_vf_cross_agreement.py [--work DIR] [--jobs N] [--nrays N]
                             [--cap-rings R] [--cap-az A] [--quad-order M]
                             [--noise-factor F] [--mc-ref-pp PATH]
                             [--vf-dump-sparse PATH] [--keep]
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# The referee driver is shared with test_vf_assembler_gate.py. sweep() runs mc_ref_pp
# with PTM_PP_ORIENT=raw, since the cap is in a local frame and wound into the bowl.
from test_vf_assembler_gate import (           # noqa: E402
    assemble, read_csr, sweep, write_binary_ply, write_tmax,
)
from ensure_mc_ref_pp import find_or_build_mc_ref_pp  # noqa: E402

REPO = HERE.parent.parent

# Cap geometry. d/D matches arm [I] of test_vf_production (which uses D = 1 m), so both
# tests score the same closed form on the same shape. View factors do not depend on scale.
CAP_DD = 0.2
CAP_DIAMETER = 100.0                           # [m]


def make_cap_mesh(path, n_rings, n_az):
    """Write a spherical cap of depth d = CAP_DD D and rim radius D/2, opening upward.

    Rings are uniform in polar angle and the apex is at z = -d, as in
    buildSphericalCap() of test_vf_production.cpp. Normals point into the bowl.
    There is no flat apron around the rim, since an apron would break the
    uniform view factor that every face is scored against.

    Parameters
    ----------
    path : Path
        Output PLY.
    n_rings, n_az : int
        Rings from apex to rim and azimuthal divisions.

    Returns
    -------
    n_faces : int
        n_az (2 n_rings - 1).
    f_closed : float
        Terrain view factor d^2/(d^2 + r^2).

    Raises
    ------
    SystemExit
        When a face is degenerate or a normal points out of the bowl.
    """
    d = CAP_DD * CAP_DIAMETER
    r_rim = 0.5 * CAP_DIAMETER
    R = (r_rim * r_rim + d * d) / (2.0 * d)
    z_c = R - d                                    # sphere center on +z
    theta_max = np.arcsin(r_rim / R)

    # Apex at z = z_c - R = -d, on the sphere. Rings uniform in polar angle.
    V = [[0.0, 0.0, z_c - R]]
    ring_start = [0]
    for k in range(1, n_rings + 1):
        th = theta_max * k / n_rings
        rho = R * np.sin(th)
        z = z_c - R * np.cos(th)
        ring_start.append(len(V))
        for t in range(n_az):
            phi = 2.0 * np.pi * t / n_az
            V.append([rho * np.cos(phi), rho * np.sin(phi), z])

    F = []
    for t in range(n_az):                          # innermost fan
        F.append([0, ring_start[1] + t, ring_start[1] + (t + 1) % n_az])
    for k in range(1, n_rings):
        A, B = ring_start[k], ring_start[k + 1]
        for t in range(n_az):
            t2 = (t + 1) % n_az
            F.append([A + t, B + t, B + t2])
            F.append([A + t, B + t2, A + t2])

    V = np.asarray(V, float)
    F = np.asarray(F, np.int32)
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    ln = np.linalg.norm(n, axis=1)
    if not (ln > 0).all():
        raise SystemExit("FATAL: cap mesh has a degenerate face")
    n = n / ln[:, None]
    c = (p0 + p1 + p2) / 3.0
    # Every normal must point toward the sphere center. Both vf_dump_sparse and
    # mc_ref_pp use the winding normal, so the winding is fixed here, not flipped.
    to_center = np.array([0.0, 0.0, z_c])[None, :] - c
    bad = int((np.einsum("ij,ij->i", n, to_center) <= 0).sum())
    if bad:
        raise SystemExit(f"FATAL: {bad} cap normals point out of the bowl; fix the winding, "
                         "do not flip them here -- vf_dump_sparse and mc_ref_pp both take "
                         "the winding normal and a silent flip would desynchronize them")
    write_binary_ply(path, V, F)
    f_closed = d * d / (d * d + r_rim * r_rim)
    print(f"  cap mesh: {len(F)} faces, {len(V)} vertices, d/D = {CAP_DD}, "
          f"area {0.5 * ln.sum():.3f} m^2")
    print(f"  CLOSED FORM  terrain VF f = d^2/(d^2+r^2) = {f_closed:.10f}  "
          f"(F_sky = {1.0 - f_closed:.10f})")
    return len(F), f_closed


def dense_from_csr(path, n_expect):
    """Dense float64 (n, n) matrix from a CSR file. Exits 1 if n differs from n_expect."""
    n, indptr, cols, data = read_csr(path)
    if n != n_expect:
        raise SystemExit(f"FATAL: {path} has N={n}, expected {n_expect}")
    d = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        d[i, cols[s:e]] = data[s:e]
    return d


def compare(a, b, lam_floor, nrays):
    """Row-sum and per-entry differences between two dense view-factor matrices.

    Parameters
    ----------
    a, b : ndarray, shape (n, n)
        Matrices. Relative row-sum figures are taken against b.
    lam_floor : float
        Entries enter the per-entry statistics when nrays max(a, b) >= lam_floor.
        Taking the larger side means neither side can drop an entry by
        reporting it as zero.
    nrays : int
        Ray budget for lambda.

    Returns
    -------
    dict
        row_mean_abs, row_worst_abs, row_mean_rel, entry_p99_rel and
        entry_max_rel (|a - b| / max(a, b) over the selected entries, 0 when
        none), n_significant and n_nonzero.
    """
    rs_a, rs_b = a.sum(1), b.sum(1)
    row_abs = np.abs(rs_a - rs_b)
    m = np.maximum(a, b)
    sig = m * nrays >= lam_floor
    rel = np.zeros_like(m)
    rel[sig] = np.abs(a[sig] - b[sig]) / m[sig]
    return {
        "row_mean_abs": float(row_abs.mean()),
        "row_worst_abs": float(row_abs.max()),
        "row_mean_rel": float(row_abs.mean() / max(rs_b.mean(), 1e-300)),
        "entry_p99_rel": float(np.percentile(rel[sig], 99)) if sig.any() else 0.0,
        "entry_max_rel": float(rel[sig].max()) if sig.any() else 0.0,
        "n_significant": int(sig.sum()),
        "n_nonzero": int((m > 0).sum()),
    }


def verdict(tag, what, measured, limit, results, unit=""):
    """Print one verdict line and record in results[tag] whether the value is within the limit."""
    ok = measured <= limit
    print(f"  [{tag}] {what:<52} measured {measured:.6g}{unit}  limit {limit:.6g}{unit}   "
          f"{'PASS' if ok else 'FAILED'}")
    results[tag] = ok


def main():
    """Build both matrices, score X0 to X6, and return 0 when all pass, 1 otherwise."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", default="")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--nrays", type=int, default=200000,
                   help="referee ray budget for the LOW-budget comparison; the noise check doubles it. "
                        "Sized from the measured lambda distribution, not chosen: on the "
                        "default cap the largest F_ij is 8.7e-4, so at 40k rays NOT ONE "
                        "entry reaches lambda = 50 and the per-entry check would be vacuous")
    p.add_argument("--cap-rings", type=int, default=14)
    p.add_argument("--cap-az", type=int, default=24)
    p.add_argument("--keps", type=float, default=0.01,
                   help="mc_ref_pp rise-march self-relief threshold for the COMPARISON "
                        "sweeps. Not the 0.2 every other caller passes; see check [X5]")
    p.add_argument("--keps-production", type=float, default=0.2,
                   help="the value production sweeps use; scored by check [X5]")
    p.add_argument("--keps-deficit-max-pct", type=float, default=8.0)
    p.add_argument("--min-significant", type=int, default=1000,
                   help="fewest lambda-resolved entries the per-entry check will accept "
                        "before declaring itself vacuous and FAILING")
    p.add_argument("--quad-order", type=int, default=0,
                   help="override radiation.nearfield_quadrature_order in the ENGINE "
                        "side only. DIAGNOSTIC, NOT A NEGATIVE CONTROL -- see the NOT "
                        "COVERED banner: this test cannot referee the near field and "
                        "--quad-order 1 is expected to stay GREEN")
    p.add_argument("--noise-factor", type=float, default=3.0,
                   help="PER-ENTRY engine-vs-referee difference may be this many times "
                        "the measured referee self-disagreement")
    p.add_argument("--disc-factor", type=float, default=1.5,
                   help="ROW-SUM engine-vs-referee difference may be this many times "
                        "each side's own distance from the closed form")
    p.add_argument("--lambda-floor", type=float, default=50.0,
                   help="minimum NRAYS*F for an entry to enter the per-entry statistic")
    p.add_argument("--closed-form-tol-pct", type=float, default=2.0)
    p.add_argument("--nrays-fc08", type=int, default=2000,
                   help="ray budget for check [X6]. Small ON PURPOSE: lambda = NRAYS*F "
                        "must be of order 1 for the divisor defect to exist at all")
    p.add_argument("--fc08-tol-pct", type=float, default=15.0,
                   help="check [X6] row-sum agreement. Loose by design: it separates a "
                        "1x from a 2x, and 2,000 rays is genuinely noisy")
    p.add_argument("--referee-divisor", choices=("tried", "hits"), default="tried",
                   help="NEGATIVE CONTROL ONLY. 'hits' restores the pre-2026-08-19 "
                        "assembler divisor defect (divide the symmetrized pair by the "
                        "number of ray directions that HIT, not by 2), which inflates "
                        "the far field by up to 2x. The test must go RED.")
    p.add_argument("--mc-ref-pp", default="")
    p.add_argument("--vf-dump-sparse", default="")
    p.add_argument("--keep", action="store_true")
    a = p.parse_args()

    t_start = time.time()
    work = Path(a.work) if a.work else Path(os.environ.get("TMPDIR", "/tmp")) / "vf_xagree"
    work.mkdir(parents=True, exist_ok=True)

    # An explicitly named vf_dump_sparse that cannot be run stops the test, so that a
    # result never describes a different build than the one named
    dump = a.vf_dump_sparse or os.environ.get("PTM_VF_DUMP_SPARSE") or ""
    if dump and not (Path(dump).is_file() and os.access(dump, os.X_OK)):
        raise SystemExit(f"FATAL: --vf-dump-sparse {dump} is missing or not executable.")
    if not dump:
        for cand in (REPO / "build" / "bin" / "vf_dump_sparse",
                     REPO / "build-gpu" / "bin" / "vf_dump_sparse"):
            if cand.is_file() and os.access(str(cand), os.X_OK):
                dump = str(cand)
                break
    if not dump:
        raise SystemExit("FATAL: vf_dump_sparse not found. Build it:\n"
                         "  cmake --build build --target vf_dump_sparse\n"
                         "or pass --vf-dump-sparse PATH.")
    print(f"  vf_dump_sparse: {dump}")

    print("\n=== GEOMETRY ===")
    mesh = work / "cap.ply"
    nfaces, f_closed = make_cap_mesh(mesh, a.cap_rings, a.cap_az)
    tmax = work / "tmax.bin"
    write_tmax(tmax, nfaces)

    binary = find_or_build_mc_ref_pp(a.mc_ref_pp, work)

    print("\n=== ENGINE: the in-engine sparse builder ===")
    engine_csr = work / "engine.csr"
    cmd = [dump, str(mesh), str(engine_csr)]
    if a.quad_order:
        cmd += ["--quad-order", str(a.quad_order)]
        print(f"  DIAGNOSTIC: engine quadrature order forced to {a.quad_order}. This is "
              f"NOT a negative control for this gate -- it cannot referee the near "
              f"field. See the NOT COVERED banner before reading anything into the "
              f"verdicts below.")
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write("  " + r.stdout.replace("\n", "\n  ").rstrip() + "\n")
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        raise SystemExit("FATAL: vf_dump_sparse failed")
    print(f"  engine build: {time.time() - t0:.1f}s")

    print("\n=== REFEREE: mc_ref_pp sweep + assemble_vf.py, two ray budgets ===")
    if a.referee_divisor != "tried":
        print(f"  *** NEGATIVE CONTROL: assembler symmetrization divisor = "
              f"'{a.referee_divisor}'. This is the divisor defect, reinstated on purpose. "
              f"A PASS below would mean the gate cannot see a 2x far-field inflation. ***")
    nr_lo, nr_hi = a.nrays, 2 * a.nrays
    ref = {}
    for nr, tag, keps in ((nr_lo, "lo", a.keps), (nr_hi, "hi", a.keps),
                          (nr_hi, "prod_keps", a.keps_production),
                          (a.nrays_fc08, "fc08", a.keps)):
        glob_pat = sweep(binary, mesh, tmax, nfaces, nr, work / f"sweep_{tag}", a.jobs,
                         keps=keps)
        ref[tag] = assemble(mesh, glob_pat, nr, str(work / f"ref_{tag}.csr"),
                            a.referee_divisor)

    print("\n=== MATRICES ===")
    E = dense_from_csr(engine_csr, nfaces)
    Rlo = dense_from_csr(ref["lo"], nfaces)
    Rhi = dense_from_csr(ref["hi"], nfaces)
    Rpk = dense_from_csr(ref["prod_keps"], nfaces)
    for name, M in (("engine", E),
                    (f"referee {nr_lo} keps={a.keps}", Rlo),
                    (f"referee {nr_hi} keps={a.keps}", Rhi),
                    (f"referee {nr_hi} keps={a.keps_production}", Rpk)):
        rs = M.sum(1)
        print(f"  {name:<24} nnz {int((M > 0).sum()):>9}  mean row sum {rs.mean():.6f}  "
              f"(closed form {f_closed:.6f}, {100 * (rs.mean() / f_closed - 1):+.3f}%)")

    print("\n=== NOISE: the referee against ITSELF at two ray budgets ===")
    print("  This is the floor. Nothing below it is a statement about either estimator.")
    noise = compare(Rlo, Rhi, a.lambda_floor, nr_lo)
    print(f"  entries with lambda = NRAYS*F >= {a.lambda_floor:g}: "
          f"{noise['n_significant']} of {noise['n_nonzero']} nonzero "
          f"({100.0 * noise['n_significant'] / max(noise['n_nonzero'], 1):.1f}%)")
    print(f"  row-sum mean |d| {noise['row_mean_abs']:.3e}  worst {noise['row_worst_abs']:.3e}  "
          f"per-entry p99 rel {noise['entry_p99_rel']:.3e}  max {noise['entry_max_rel']:.3e}")

    print("\n=== CROSS: the in-engine builder against the referee (NRAYS = "
          f"{nr_hi}) ===")
    cross = compare(E, Rhi, a.lambda_floor, nr_hi)
    print(f"  entries with lambda >= {a.lambda_floor:g}: {cross['n_significant']} of "
          f"{cross['n_nonzero']} nonzero")
    print(f"  row-sum mean |d| {cross['row_mean_abs']:.3e}  worst {cross['row_worst_abs']:.3e}  "
          f"per-entry p99 rel {cross['entry_p99_rel']:.3e}  max {cross['entry_max_rel']:.3e}")

    print("\n=== VERDICTS ===")
    results = {}
    k = a.noise_factor
    e_err = abs(100.0 * (E.sum(1).mean() / f_closed - 1.0))
    r_err = abs(100.0 * (Rhi.sum(1).mean() / f_closed - 1.0))
    print(f"  tolerances are {k:g} x the MEASURED referee self-disagreement above")

    # A per-entry check over an empty population would pass trivially, so too few
    # entries is a failure of its own
    if cross["n_significant"] < a.min_significant:
        print(f"  [X0] per-entry population                              measured "
              f"{cross['n_significant']} entries  minimum {a.min_significant}   FAILED")
        print(f"       lambda = NRAYS * F_ij never reaches {a.lambda_floor:g} on enough "
              f"entries at NRAYS = {nr_hi}. The per-entry arm below would be VACUOUS.\n"
              f"       Raise --nrays or coarsen the cap; do NOT lower --lambda-floor to "
              f"make it pass, that only compares noise to noise.")
        results["X0"] = False
    else:
        print(f"  [X0] per-entry population                              measured "
              f"{cross['n_significant']} entries  minimum {a.min_significant}   PASS")
        results["X0"] = True

    # Row sums against the discretization scale (module docstring), also printed as
    # the ratio gap / scale
    e_abs = abs(E.sum(1).mean() - f_closed)
    r_abs = abs(Rhi.sum(1).mean() - f_closed)
    disc = max(e_abs, r_abs)
    print(f"  row-sum tolerances are {a.disc_factor:g} x the discretization scale "
          f"max(|engine - f|, |referee - f|) = {disc:.3e}")
    print(f"    measured gap / discretization scale = "
          f"{cross['row_mean_abs'] / max(disc, 1e-300):.3f} "
          f"(0.50 to 0.69 across 342 to 1404 faces, 2026-08-23)")
    verdict("X1", "row-sum mean |difference|", cross["row_mean_abs"],
            a.disc_factor * disc, results)
    verdict("X2", "row-sum worst |difference|", cross["row_worst_abs"],
            2.0 * a.disc_factor * disc, results)
    verdict("X3", "per-entry p99 relative difference", cross["entry_p99_rel"],
            k * noise["entry_p99_rel"], results)

    # X4: agreement between the two sides means little if both miss the closed form
    verdict("X4a", "engine mean terrain VF vs Ingersoll closed form", e_err,
            a.closed_form_tol_pct, results, "%")
    verdict("X4b", "referee mean terrain VF vs Ingersoll closed form", r_err,
            a.closed_form_tol_pct, results, "%")

    # X5: mc_ref_pp skips a hit whose rise from the launch face is below keps times the
    # median edge, as the face's own relief. On a smooth curved surface neighbors are
    # nearly coplanar, so the filter removes real near-field partners. The bias does not
    # shrink with the ray budget. Its size depends on how coplanar the neighbors are, so
    # the value on this cap does not carry over to a terrain mesh.
    pk_err = 100.0 * (Rpk.sum(1).mean() / Rhi.sum(1).mean() - 1.0)
    print(f"  referee at production keps = {a.keps_production:g} reads "
          f"{pk_err:+.3f}% against the same sweep at keps = {a.keps:g}")
    verdict("X5", "referee self-relief filter deficit at production keps",
            abs(pk_err), a.keps_deficit_max_pct, results, "%")

    Rfc = dense_from_csr(ref["fc08"], nfaces)
    lam_typ = a.nrays_fc08 * float(np.median(Rhi[Rhi > 0]))
    fc_err = 100.0 * (Rfc.sum(1).mean() / E.sum(1).mean() - 1.0)
    print(f"  low-budget arm: NRAYS = {a.nrays_fc08}, median lambda = NRAYS * F_ij = "
          f"{lam_typ:.2f}  (the divisor-sensitive regime)")
    print(f"  referee mean row sum {Rfc.sum(1).mean():.6f} against engine "
          f"{E.sum(1).mean():.6f}: {fc_err:+.3f}%")
    verdict("X6", "engine vs referee row sums at low ray budget", abs(fc_err),
            a.fc08_tol_pct, results, "%")

    print("\n=== NOT COVERED BY THIS GATE ===")
    print("  * THE NEAR-FIELD ESTIMATOR. Not an oversight and not fixable here: the\n"
          "    referee launches its rays from the face CENTROID, so on a near pair it\n"
          "    estimates the POINT view factor there, not the area average -- the same\n"
          "    one-sided approximation the 2026-08-23 M2 fix removed from the engine.\n"
          "    It therefore AGREES BETTER with the estimator that shares its bias.\n"
          "    Measured on this cap (near pairs, Ns <= 5, lambda >= 50, 2026-08-23):\n"
          "        engine quadrature order 1 (= M1 centroid)  mean rel |d| 0.0349\n"
          "        engine quadrature order 3 (production M2)  mean rel |d| 0.0474\n"
          "    -- order 1 is the WRONG estimator (it reads +51.7% on the touching-pair\n"
          "    closed form) and this comparison prefers it. Running this gate with\n"
          "    --quad-order 1 is GREEN, and that green means nothing. The near-field\n"
          "    estimator is gated by test_vf_production arms [T], [W] and [H4], where\n"
          "    order 1 is correctly red.")
    print("  * the H-matrix and Monte-Carlo in-engine builders. This dumps the SPARSE\n"
          "    one; test_vf_production arm [H] scores sparse against H-matrix.")
    print("  * neighbor truncation. vf_dump_sparse runs with adaptive_neighbors OFF, so\n"
          "    the production selector's deliberate 95%-of-energy capture is NOT in\n"
          "    scope here; test_vf_production arm [D2] scores that.")
    print("  * occlusion on a concave-but-unshadowed cap. Every pair on this geometry is\n"
          "    mutually visible, so the two pipelines' DIFFERENT shadow-ray offsets are\n"
          "    not exercised. That is a real remaining gap, not an oversight.")

    ok = all(results.values())
    print(f"\n  wall time {time.time() - t_start:.0f}s "
          f"({nfaces} faces, {a.jobs} jobs, NRAYS {nr_lo} and {nr_hi})")
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    if ok:
        print("[test_vf_cross_agreement] PASS: the in-engine builder and the offline\n"
              "                          referee agree within the referee's own noise.")
        return 0
    print("[test_vf_cross_agreement] at least one verdict FAILED. The two independent\n"
          "                          view-factor implementations DISAGREE beyond the\n"
          "                          referee's measured noise. Do not tune a tolerance\n"
          "                          here; one of them is wrong.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
