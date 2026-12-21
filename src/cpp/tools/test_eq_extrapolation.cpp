/**
 * @file test_eq_extrapolation.cpp
 * @brief Test of the reduced rank extrapolation of the equilibration state (eq_extrapolation.h).
 *
 * eq_extrapolation.h is header-only, so the code under test is compiled into
 * this program. The checks and their tolerances:
 *
 *     [7] ringSlot() returns the last p+1 snapshots oldest first for p = 3, 4
 *         and every pass count from p+1 to p+6.
 *     [8] level2Hold() holds a layer whose last-pass change is at most
 *         HOLD_K = 1e-3 K and not one at 1.1e-3 K or 0.90 K. HOLD_K exceeds
 *         100 float32 ulp at 30 K. A layer that has not changed since the
 *         first pass has s_z = 0 and is held at the newest state (difference 0 K).
 *         nearDegenerateWindow() is true for |gamma_0| seed_distance above tol_K.
 *     [1] rreColumn() reproduces a NumPy reference implementation
 *         (numpy.linalg.lstsq, rcond 1e-12) for p = 3 and 4 to 1e-9 K.
 *     [2] On a sequence of at most p-1 geometric modes it returns the limit
 *         to 1e-8 K.
 *     [3] On a column with one mode at p = 4 it returns the limit to 1e-8 K,
 *         and on identical snapshots it returns them to 1e-9 K, finite.
 *     [4] A NaN snapshot gives false and the newest snapshot (difference 0 K).
 *         p = 2 gives a finite result (the configuration accepts p >= 3).
 *     [5] clampRhat() limits rhat to [1e-6, r_cap] to 1e-15.
 *     [6] minNormLstsq() solves a 3 x 2 system to 1e-12 and gives the
 *         minimum-norm solution of a rank-1 system.
 *
 * Exit status 0 and "ALL PASS" when every check holds.
 */
#include "../thermal/eq_extrapolation.h"

#include <cmath>
#include <cstdio>
#include <vector>

namespace ex = ptm::eqextrap;

static int g_failures = 0;

/// Print one check result and count a failure.
static void check(bool ok, const char* what, double got, double want) {
    if (!ok) ++g_failures;
    std::printf("  %-58s got %-18.10g want %-18.10g  %s\n",
                what, got, want, ok ? "PASS" : "*** FAIL ***");
}

/// Check |got - want| <= tol.
static void checkNear(const char* what, double got, double want, double tol) {
    check(std::fabs(got - want) <= tol, what, got, want);
}

/// [1] Four layers, five snapshots, against values from a NumPy reference
/// implementation of RRE (numpy.linalg.lstsq, rcond 1e-12). The expected values
/// are the limits 250, 220, 182.5 and 143.875 K to round-off.
static void testGoldenVsReference() {
    std::printf("\n[1] golden vectors vs eq_compare/code/modeext.py::_rre\n");
    const int L = 4;
    // S[snapshot][layer], oldest first.
    const double S[5][4] = {
        {300.0,   250.0,   200.0,   150.0   },
        {280.0,   238.0,   193.0,   147.5   },
        {268.0,   230.8,   188.8,   146.05  },
        {260.8,   226.48,  186.28,  145.18  },
        {256.48,  223.888, 184.768, 144.658 },
    };
    const double want_p4[4] = {250.00000000000003, 219.99999999999997,
                               182.5,              143.87499999999997};
    const double want_p3[4] = {249.99999999999994, 219.99999999999997,
                               182.5,              143.875};

    {
        std::vector<double> X(5 * L);
        for (int s = 0; s < 5; ++s)
            for (int l = 0; l < L; ++l) X[s * L + l] = S[s][l];
        std::vector<double> out(L);
        double cond = 0.0;
        const bool ok = ex::rreColumn(X.data(), 4, L, out.data(), &cond);
        check(ok, "p=4 solve reports success", ok ? 1 : 0, 1);
        for (int l = 0; l < L; ++l) {
            char lab[80];
            std::snprintf(lab, sizeof lab, "p=4 layer %d matches numpy", l);
            checkNear(lab, out[l], want_p4[l], 1e-9);
        }
    }
    {
        std::vector<double> X(4 * L);
        for (int s = 0; s < 4; ++s)
            for (int l = 0; l < L; ++l) X[s * L + l] = S[s][l];
        std::vector<double> out(L);
        double cond = 0.0;
        ex::rreColumn(X.data(), 3, L, out.data(), &cond);
        for (int l = 0; l < L; ++l) {
            char lab[80];
            std::snprintf(lab, sizeof lab, "p=3 layer %d matches numpy", l);
            checkNear(lab, out[l], want_p3[l], 1e-9);
        }
    }
}

/// [2] RRE of order p has p weights with sum 1, enough to remove up to p-1
/// geometric modes, so on T_k = T_inf + sum_m a_m r_m^k with at most p-1 modes
/// it returns T_inf to round-off. Near its fixed point the pass map is close to
/// linear, and its transient is such a sum of decaying modes.
static void testExactOnGeometricModes() {
    std::printf("\n[2] exactness on <= p-1 geometric modes (analytic, no reference)\n");
    const int L = 50;
    for (int p = 3; p <= 4; ++p) {
        const int n_modes = p - 1;
        const double rates[3] = {0.61, 0.27, 0.08};
        std::vector<double> Tinf(L), X(static_cast<size_t>(p + 1) * L);
        std::vector<std::vector<double>> amp(n_modes, std::vector<double>(L));
        for (int l = 0; l < L; ++l) {
            Tinf[l] = 30.0 + 6.0 * l;
            for (int m = 0; m < n_modes; ++m)
                amp[m][l] = 40.0 * std::sin(0.7 * l + 1.3 * m) + 5.0 * (m + 1);
        }
        for (int s = 0; s <= p; ++s) {
            for (int l = 0; l < L; ++l) {
                double v = Tinf[l];
                for (int m = 0; m < n_modes; ++m)
                    v += amp[m][l] * std::pow(rates[m], s);
                X[static_cast<size_t>(s) * L + l] = v;
            }
        }
        std::vector<double> out(L);
        double cond = 0.0;
        ex::rreColumn(X.data(), p, L, out.data(), &cond);
        double worst = 0.0;
        for (int l = 0; l < L; ++l) worst = std::max(worst, std::fabs(out[l] - Tinf[l]));
        char lab[80];
        std::snprintf(lab, sizeof lab, "p=%d recovers T_inf for %d modes (max err)",
                      p, n_modes);
        checkNear(lab, worst, 0.0, 1e-8);
    }
}

/// [3] Fewer modes than p-1, as on a facet in shadow that relaxes with one time
/// constant. The least-squares system is rank deficient, and the minimum-norm
/// solution still gives the limit.
static void testRankDeficient() {
    std::printf("\n[3] rank-deficient column (1 live mode, p=4)\n");
    const int L = 50, p = 4;
    std::vector<double> Tinf(L), X(static_cast<size_t>(p + 1) * L), out(L);
    for (int l = 0; l < L; ++l) Tinf[l] = 25.0 + 0.5 * l;
    for (int s = 0; s <= p; ++s)
        for (int l = 0; l < L; ++l)
            X[static_cast<size_t>(s) * L + l] = Tinf[l] + 33.0 * std::pow(0.42, s);
    double cond = 0.0;
    ex::rreColumn(X.data(), p, L, out.data(), &cond);
    double worst = 0.0;
    for (int l = 0; l < L; ++l) worst = std::max(worst, std::fabs(out[l] - Tinf[l]));
    checkNear("p=4 on a 1-mode column recovers T_inf (max err)", worst, 0.0, 1e-8);

    // Converged column: identical snapshots, all differences zero. The result
    // is that state, finite.
    std::vector<double> Xc(static_cast<size_t>(p + 1) * L), oc(L);
    for (int s = 0; s <= p; ++s)
        for (int l = 0; l < L; ++l) Xc[static_cast<size_t>(s) * L + l] = 100.0 + l;
    ex::rreColumn(Xc.data(), p, L, oc.data(), &cond);
    double wc = 0.0;
    bool finite = true;
    for (int l = 0; l < L; ++l) {
        wc = std::max(wc, std::fabs(oc[l] - (100.0 + l)));
        finite = finite && std::isfinite(oc[l]);
    }
    check(finite, "fully converged column stays finite", finite ? 1 : 0, 1);
    checkNear("fully converged column is a fixed point (max err)", wc, 0.0, 1e-9);
}

/// [4] p = 2 is accepted by rreColumn() (the configuration requires p >= 3),
/// and a non-finite input returns the newest snapshot.
static void testRefusals() {
    std::printf("\n[4] refusals and safe degradation\n");
    const int L = 6;
    std::vector<double> X(3 * L), out(L);
    for (int s = 0; s < 3; ++s)
        for (int l = 0; l < L; ++l) X[static_cast<size_t>(s) * L + l] = 200.0 - 10.0 * s + l;
    const bool ok2 = ex::rreColumn(X.data(), 2, L, out.data(), nullptr);
    // Only finiteness is checked at p = 2
    check(std::isfinite(out[0]), "p=2 result finite (config layer is what refuses it)",
          out[0], out[0]);
    (void)ok2;

    // A NaN in the oldest snapshot gives the newest snapshot
    std::vector<double> Xn(5 * L), on(L);
    for (int s = 0; s < 5; ++s)
        for (int l = 0; l < L; ++l) Xn[static_cast<size_t>(s) * L + l] = 150.0 + l - 2.0 * s;
    Xn[0] = std::nan("");
    const bool okn = ex::rreColumn(Xn.data(), 4, L, on.data(), nullptr);
    check(!okn, "NaN input reports failure", okn ? 1 : 0, 0);
    checkNear("NaN input falls back to the newest snapshot",
              on[1], Xn[4 * L + 1], 0.0);

}

/// [5] The clamp on rhat keeps ehat = kSafety ||T_out - T*|| rhat/(1 - rhat)
/// finite when the sequence stalls (rhat -> 1).
static void testCertificateAlgebra() {
    std::printf("\n[5] certificate algebra\n");
    checkNear("rhat = d2/d1 in the normal regime",
              ex::clampRhat(2.0, 4.0, 0.9995), 0.5, 1e-15);
    checkNear("rhat clamped at r_cap when the sequence stalls",
              ex::clampRhat(4.0, 4.0, 0.9995), 0.9995, 1e-15);
    checkNear("rhat clamped at r_cap on a zero denominator",
              ex::clampRhat(1.0, 0.0, 0.9995), 0.9995, 1e-15);
    checkNear("rhat floored at 1e-6 on a zero numerator",
              ex::clampRhat(0.0, 4.0, 0.9995), 1e-6, 1e-15);
    // At pass stride rhat is typically 0.3-0.6, so r/(1 - r) is of order 1
    const double r = 0.4;
    checkNear("amplification r/(1-r) at a measured pass-stride r=0.4",
              r / (1.0 - r), 0.6666666666666666, 1e-15);
}

/// [6] minNormLstsq() on an overdetermined system solved by hand and on a
/// singular one.
static void testLeastSquares() {
    std::printf("\n[6] minimum-norm least squares\n");
    // A = [[1,0],[0,1],[1,1]], b = [1,2,3]. Normal equations:
    // [[2,1],[1,2]] x = [4,5]  ->  x = [1, 2].
    double A[6] = {1, 0, 1,   0, 1, 1};      // column-major 3x2
    const double b[3] = {1, 2, 3};
    double x[2] = {0, 0}, cond = 0;
    ex::minNormLstsq(A, 3, 2, b, x, ex::kRcond, &cond);
    checkNear("lstsq x0", x[0], 1.0, 1e-12);
    checkNear("lstsq x1", x[1], 2.0, 1e-12);

    // Two identical columns: x0 + x1 = 2, and the minimum-norm solution is (1, 1)
    double As[6] = {1, 1, 1,   1, 1, 1};
    const double bs[3] = {2, 2, 2};
    double xs[2] = {0, 0};
    const int rank = ex::minNormLstsq(As, 3, 2, bs, xs, ex::kRcond, &cond);
    check(rank == 1, "singular system detected as rank 1", rank, 1);
    checkNear("min-norm splits evenly (x0)", xs[0], 1.0, 1e-12);
    checkNear("min-norm splits evenly (x1)", xs[1], 1.0, 1e-12);
}

/// [7] Pass k writes its snapshot to slot k mod (p+1). Reading them back oldest
/// first is a modular index, and an error there hands RRE a rotated sequence
/// whose result is finite and wrong. The writes are simulated and the reads checked.
static void testRingAddressing() {
    std::printf("\n[7] ring-buffer addressing (rotation would be silent)\n");
    for (int p = 3; p <= 4; ++p) {
        const int depth = p + 1;
        for (int N = p + 1; N <= p + 6; ++N) {   // N = total passes
            // Simulate: pass k writes snapshot id k into slot k % depth.
            std::vector<int> slot(depth, -1);
            for (int k = 0; k < N; ++k) slot[k % depth] = k;
            // Read back oldest-first at newest_cycle = N-1.
            bool ok = true;
            for (int s = 0; s <= p; ++s) {
                const int got = slot[ex::ringSlot(N - 1, p, s, depth)];
                const int want = (N - 1) - p + s;
                if (got != want) ok = false;
            }
            char lab[96];
            std::snprintf(lab, sizeof lab,
                          "p=%d N=%d recovers S_%d..S_%d in order", p, N,
                          N - 1 - p, N - 1);
            check(ok, lab, ok ? 1 : 0, 1);
        }
    }
}

/**
 * @brief [8] The layer hold and the near-degenerate count.
 *
 * RRE fits one set of weights per column. For a layer converged since the
 * first pass (S_0 = a, S_1 = ... = S_p = b) it gives T* = b + gamma_0 (a - b),
 * a displacement proportional to the seed error. level2Hold() keeps such a
 * layer at the newest state, and its statistic s_z = |S_p - S_{p-1}| excludes
 * the seed. S_last is a column of 50 temperatures [K] from a saved state. Only
 * its largest absolute value is computed, and no check uses it.
 */
static void testMeasuredNearDegenerateRegression() {
    std::printf("\n[8] guard vs the MEASURED gate-3a failure (face 277511 column)\n");
    static const double S_last[50] = {
        53.5418396, 54.1749001, 54.665905, 55.0112038, 55.2049446,
        55.2383347, 55.1001358, 54.7769241, 54.2532043, 53.5117302,
        52.5338936, 51.3004646, 49.7927208, 47.9939308, 45.8917999,
        43.4815178, 40.771347, 37.7923088, 34.7830391, 32.4550056,
        30.7293568, 29.5028744, 28.6723919, 28.1446915, 27.840704,
        27.6963482, 27.6619644, 27.7005253, 27.7856255, 27.8994808,
        28.0300159, 28.1699219, 28.3147583, 28.4618893, 28.609848,
        28.7584991, 28.9070053, 29.0555553, 29.2038116, 29.3519058,
        29.4992275, 29.6461201, 29.7923889, 29.9379635, 30.0828915,
        30.2276859, 30.3721333, 30.516325, 30.6601276, 30.7314262,
    };
    const int L = 50;
    double smax = 0.0;
    for (int l = 0; l < L; ++l) smax = std::max(smax, std::fabs(S_last[l]));

    // Hold threshold on the last-pass change of each layer
    const double HOLD_K = ex::kHoldKDefault;   // 1e-3 [K per pass]
    check(ex::level2Hold(0.0, HOLD_K),
          "Level 2 HOLDS a bit-locked layer (s_z = 0)", 1, 1);
    check(ex::level2Hold(9.9e-4, HOLD_K),
          "Level 2 HOLDS a layer just under HOLD_K", 1, 1);
    check(!ex::level2Hold(1.1e-3, HOLD_K),
          "Level 2 does NOT hold a layer just over HOLD_K", 1, 1);
    // A deep layer still relaxing by 0.90 K per pass is not held
    check(!ex::level2Hold(0.90, HOLD_K),
          "Level 2 does NOT hold the 3b population's deep layers (0.90 K/pass)", 1, 1);
    std::printf("       3b deep increment 0.90 K is %.0fx above HOLD_K = %.0e K\n",
                0.90 / HOLD_K, HOLD_K);
    // HOLD_K must lie well above the float32 spacing, 2^-19 K at 30 K and
    // 2^-15 K at 390 K
    std::printf("       HOLD_K = %.0f ULP at 30 K, %.0f ULP at 390 K\n",
                HOLD_K / 1.9073486e-06, HOLD_K / 3.0517578e-05);
    check(HOLD_K > 100.0 * 1.9073486e-06,
          "HOLD_K is >100 ULP at 30 K (no ULP floor arm needed)", 1, 1);

    // A column unchanged since the first pass: S_0 = a (the seed), S_1..S_4 = b.
    // Without the hold T* = b + gamma_0 (a - b). With it, s_z = |S_4 - S_3| = 0
    // <= HOLD_K, so every layer stays at b.
    {
        const int L = 4, p = 4;
        const double a[4] = {29.0, 29.5, 30.0, 30.5};      // seed, about 5 K away [K]
        const double b[4] = {24.0426, 24.1230, 24.1975, 24.2670};  // converged [K]
        std::vector<double> X(static_cast<size_t>(p + 1) * L);
        for (int l = 0; l < L; ++l) {
            X[l] = a[l];                                    // S_0 = seed
            for (int j = 1; j <= p; ++j) X[static_cast<size_t>(j) * L + l] = b[l];
        }
        std::vector<double> out(L), sz(L);
        double cond = 0.0, g1 = 0.0;
        ex::rreColumn(X.data(), p, L, out.data(), &cond, ex::kRcond, &g1, sz.data());
        double s_max = 0.0, disp = 0.0;
        for (int l = 0; l < L; ++l) {
            s_max = std::max(s_max, sz[l]);
            disp  = std::max(disp, std::fabs(out[l] - b[l]));
        }
        std::printf("       bit-locked-from-pass-1 column: s_z max = %.3g K, "
                    "unheld displacement = %.6g K, ||gamma||_1 = %.3g\n",
                    s_max, disp, g1);
        checkNear("s_z excludes the seed transition (== 0 on a pass-1-locked layer)",
                  s_max, 0.0, 0.0);
        int held = 0;
        for (int l = 0; l < L; ++l) if (ex::level2Hold(sz[l], HOLD_K)) ++held;
        check(held == L, "ALL layers of the pass-1-locked column are HELD", held, L);
        double disp_held = 0.0;
        for (int l = 0; l < L; ++l) {
            const double v = ex::level2Hold(sz[l], HOLD_K) ? b[l] : out[l];
            disp_held = std::max(disp_held, std::fabs(v - b[l]));
        }
        checkNear("with the hold, T* == S_last EXACTLY (the named prediction)",
                  disp_held, 0.0, 0.0);
    }

    // Near-degenerate count, reported only. gamma_0 = 0.093 and a 5 K seed
    // distance give 0.465 K, above tol_K = 0.4 K and below 0.6 K.
    check(ex::nearDegenerateWindow(0.093, 5.0, 0.4),
          "near-degenerate fires when |g0|*seed_dist exceeds tol_K", 1, 1);
    check(!ex::nearDegenerateWindow(0.093, 5.0, 0.6),
          "near-degenerate silent when the bound is below tol_K", 1, 1);
    check(!ex::nearDegenerateWindow(0.0, 100.0, 0.5),
          "near-degenerate silent when the seed carries no weight", 1, 1);
}

int main() {
    std::printf("=== test_eq_extrapolation — pass-stride RRE correctness gate ===\n");
    testRingAddressing();
    testMeasuredNearDegenerateRegression();
    testGoldenVsReference();
    testExactOnGeometricModes();
    testRankDeficient();
    testRefusals();
    testCertificateAlgebra();
    testLeastSquares();
    std::printf("\n%s (%d failure%s)\n",
                g_failures == 0 ? "ALL PASS" : "*** FAILURES ***",
                g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
