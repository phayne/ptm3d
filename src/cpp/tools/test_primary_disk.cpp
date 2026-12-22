/**
 * @file test_primary_disk.cpp
 * @brief Test of the primary-body disk geometry and photometry in illumination/primary_disk.h.
 *
 * Closed forms are checked against numerical integration on the CPU, with no SPICE, mesh or Embree.
 * Sections: (1) the Lambert-sphere phase function against the lune integral, (2) the phase integral
 * and energy closure, (3) the horizon-clipped mean cosine over the disk, (4) the sampled terrain
 * visibility of a half-plane occluder, (4c) the per-face sample ladder and its temperature budget,
 * (4b) the error of reusing the terrain factor within a lattice cell, (5) a printed table of
 * Jupiter-shine at Europa, and (6) the earth_empirical phase law and its Lambert limit. Each check
 * states its tolerance where it is made. Exit 0 when every check passes, 1 otherwise. Derivation and
 * symbols: docs/primary-reflected-flux-derivation.md.
 *
 * Build: cmake --build build --target test_primary_disk
 * Run:   ./build/bin/test_primary_disk
 */

#include "../illumination/primary_disk.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace ptm::disk;

static int g_failures = 0;

/// Print one result with its value, reference and tolerance, and count a failure.
static void check(bool ok, const std::string& what, double got, double want,
                  double tol) {
    if (!ok) ++g_failures;
    std::printf("  [%s] %-52s got %-14.8g want %-14.8g tol %.3g\n",
                ok ? "PASS" : "FAIL", what.c_str(), got, want, tol);
}

/// Check |got - want| <= tol.
static void checkClose(const std::string& what, double got, double want,
                       double tol) {
    check(std::fabs(got - want) <= tol, what, got, want, tol);
}

// ---------------------------------------------------------------------------
// 1. Lambert-sphere phase function against the lune integral
//
//    E d^2/(A F) = Int_{lit and visible} (cos i / pi) cos e dA over the unit
//    sphere, which equals (2/3) Phi_L(a) for a Lambert sphere.
// ---------------------------------------------------------------------------

/// Lune integral at phase a [rad] by the midpoint rule on an n x 2n grid in (theta, phi).
static double luneIntegral(double a, int n) {
    const double ox = 0.0, oy = 0.0, oz = 1.0;             // observer direction
    const double sx = std::sin(a), sy = 0.0, sz = std::cos(a);  // sun direction
    double acc = 0.0;
    for (int it = 0; it < n; ++it) {
        const double th = (it + 0.5) * M_PI / n;
        const double st = std::sin(th), ct = std::cos(th);
        const double wth = (M_PI / n) * st;
        for (int ip = 0; ip < 2 * n; ++ip) {
            const double ph = (ip + 0.5) * 2.0 * M_PI / (2 * n);
            const double nx = st * std::cos(ph), ny = st * std::sin(ph), nz = ct;
            const double ci = nx * sx + ny * sy + nz * sz;
            const double ce = nx * ox + ny * oy + nz * oz;
            if (ci > 0.0 && ce > 0.0) acc += (ci / M_PI) * ce * wth * (2.0 * M_PI / (2 * n));
        }
    }
    return acc;
}

/// 1. Phi_L against the lune integral at ten phases, its values at 0, pi/2 and pi, and monotonicity.
static void testPhaseFunction() {
    std::printf("\n1. Lambert-sphere phase function vs direct lune integral\n");
    const double degs[] = {0, 15, 30, 45, 60, 90, 120, 135, 150, 170};
    for (double d : degs) {
        const double a = d * M_PI / 180.0;
        const double num = luneIntegral(a, 700);
        const double closed = (2.0 / 3.0) * lambertSpherePhase(a);
        const double rel = std::fabs(num - closed) / std::max(1e-12, closed);
        char buf[64];
        std::snprintf(buf, sizeof buf, "phase %5.1f deg, relative error", d);
        // Relative tolerance 2e-3, for the 700 x 1400 midpoint grid across the
        // terminator, where the integrand has a kink
        check(rel <= 2e-3, buf, rel, 0.0, 2e-3);
    }
    checkClose("Phi_L(0)   = 1 (full)",       lambertSpherePhase(0.0),        1.0,        1e-12);
    checkClose("Phi_L(pi/2)= 1/pi",           lambertSpherePhase(M_PI / 2),   1.0 / M_PI, 1e-12);
    checkClose("Phi_L(pi)  = 0 (new)",        lambertSpherePhase(M_PI),       0.0,        1e-12);

    // Non-increasing on [0, pi] at 2001 points, with 1e-15 slack
    bool mono = true;
    double prev = lambertSpherePhase(0.0);
    for (int k = 1; k <= 2000; ++k) {
        const double v = lambertSpherePhase(k * M_PI / 2000.0);
        if (v > prev + 1e-15) mono = false;
        prev = v;
    }
    check(mono, "Phi_L monotone decreasing on [0, pi]", mono ? 1 : 0, 1, 0);
}

// ---------------------------------------------------------------------------
// 2. Phase integral and energy closure
// ---------------------------------------------------------------------------

/// 2. q = 3/2 and conservation of the reflected power, against the control law (1 + cos a)/2.
static void testEnergyClosure() {
    std::printf("\n2. Phase integral and energy closure\n");
    const int N = 200000;
    double q = 0.0, q_old = 0.0;
    for (int k = 0; k < N; ++k) {
        const double a = (k + 0.5) * M_PI / N;
        q     += 2.0 * lambertSpherePhase(a) * std::sin(a) * (M_PI / N);
        q_old += 2.0 * ((1.0 + std::cos(a)) / 2.0) * std::sin(a) * (M_PI / N);
    }
    checkClose("phase integral q (Lambert) = 3/2", q, 1.5, 1e-6);
    checkClose("phase integral q of the pre-fix (1+cos a)/2", q_old, 2.0, 1e-6);

    // Irradiance integrated over a sphere of radius d around Jupiter seen from
    // Europa (A = 0.343, F = 50.26 W m^-2) equals the reflected power
    // A_bond F pi R^2, relative tolerance 1e-4
    const double A = 0.343, F = 50.26, R = 69911.0, d = 671100.0;
    double total = 0.0;
    for (int k = 0; k < N; ++k) {
        const double a = (k + 0.5) * M_PI / N;
        const double E = lambertSphereIrradiance(F, A, R / d, a, 1.0);
        total += E * d * d * 2.0 * M_PI * std::sin(a) * (M_PI / N);
    }
    const double want = A * F * M_PI * R * R;
    checkClose("emitted power / A*F*pi*R^2 (fixed)", total / want, 1.0, 1e-4);

    // Control: the law F A (1 + cos a)/2 Omega/(4 pi), Omega = 2 pi (1 - cos alpha),
    // radiates 1/(1 + cos alpha) of that power
    double total_old = 0.0;
    for (int k = 0; k < N; ++k) {
        const double a = (k + 0.5) * M_PI / N;
        const double alpha = std::asin(R / d);
        const double E = F * A * ((1.0 + std::cos(a)) / 2.0)
                       * (2.0 * M_PI * (1.0 - std::cos(alpha))) / (4.0 * M_PI);
        total_old += E * d * d * 2.0 * M_PI * std::sin(a) * (M_PI / N);
    }
    // That is 1/2 in the small-angle limit. The factor 2/(1 + cos alpha) is the
    // ratio of Omega/(4 pi) to sin^2(alpha)/4, 1.0027 for Jupiter seen from Europa.
    const double alpha_J = std::asin(R / d);
    checkClose("emitted power / A*F*pi*R^2 (PRE-FIX) = 1/2 * 2/(1+cos a)",
               total_old / want, 0.5 * 2.0 / (1.0 + std::cos(alpha_J)), 1e-4);
}

// ---------------------------------------------------------------------------
// 3. Horizon-clipped mean cosine: closed form against a 2-D numerical mean
//    of max(sin(h + alpha x), 0) over the disk, continuity and monotonicity
// ---------------------------------------------------------------------------

/// Numerical mean of max(cos theta, 0) over a disk of angular radius alpha [rad] centered at altitude h [rad].
static double meanCosNumeric(double h, double alpha, int n) {
    // theta is the angle from the face normal, so cos theta = sin(altitude),
    // and a disk point at offset (x, y), in units of alpha, has altitude
    // h + alpha x to first order in alpha. Each of the n columns in x carries
    // about n sqrt(1 - x^2) equal samples, so the mean is weighted by area.
    double acc = 0.0;
    long cnt = 0;
    for (int i = 0; i < n; ++i) {
        const double x = (-1.0 + 2.0 * (i + 0.5) / n);
        const double ymax = std::sqrt(std::max(0.0, 1.0 - x * x));
        const int m = std::max(1, int(n * ymax));
        for (int j = 0; j < m; ++j) {
            const double c = std::sin(h + alpha * x);
            acc += (c > 0.0 ? c : 0.0);
            ++cnt;
        }
    }
    return cnt ? acc / cnt : 0.0;
}

/// 3. g(t) values and monotonicity, closed form against meanCosNumeric, and the ramp across h = +-alpha.
static void testHorizonMeanCos() {
    std::printf("\n3. Horizon-clipped <cos theta>\n");

    checkClose("g(-1) = 0",              horizonMeanG(-1.0), 0.0,               1e-12);
    checkClose("g( 0) = 2/(3 pi)",       horizonMeanG( 0.0), 2.0 / (3 * M_PI),  1e-12);
    checkClose("g(+1) = 1",              horizonMeanG( 1.0), 1.0,               1e-12);

    // g non-decreasing on [-1, 1] at 4001 points, with 1e-15 slack
    bool mono = true;
    double prev = -1.0;
    for (int k = 0; k <= 4000; ++k) {
        const double v = horizonMeanG(-1.0 + 2.0 * k / 4000.0);
        if (v < prev - 1e-15) mono = false;
        prev = v;
    }
    check(mono, "g monotone non-decreasing on [-1, 1]", mono ? 1 : 0, 1, 0);

    const double alphas[] = {5.978 * M_PI / 180.0,   // Jupiter from Europa
                             0.950 * M_PI / 180.0};  // Earth from the Moon
    for (double alpha : alphas) {
        double worst = 0.0;
        for (int k = -40; k <= 40; ++k) {
            const double h = alpha * (k / 40.0) * 1.2;      // past both ends of the band
            const double got = diskMeanCosAboveHorizon(std::sin(h), alpha);
            const double num = meanCosNumeric(h, alpha, 400);
            worst = std::max(worst, std::fabs(got - num));
        }
        char buf[96];
        std::snprintf(buf, sizeof buf,
                      "alpha=%.3f deg: max |closed - numeric| / alpha",
                      alpha * 180.0 / M_PI);
        // Tolerance 2e-2 alpha, for the O(alpha^2) error of the linearization.
        // alpha is the scale of <cos> inside the band. 81 altitudes over
        // |h| <= 1.2 alpha, grid n = 400.
        check(worst / alpha <= 2.0e-2, buf, worst / alpha, 0.0, 2.0e-2);
    }

    // Continuity at both ends of the band (h = -alpha and h = +alpha) and
    // monotonicity of the ramp over |h| <= 1.5 alpha in M = 200,000 steps
    for (double alpha : alphas) {
        double maxstep = 0.0;
        bool ramp_mono = true;
        double prev_v = -1.0;
        const int M = 200000;
        for (int k = 0; k <= M; ++k) {
            const double h = -1.5 * alpha + 3.0 * alpha * k / M;
            const double v = diskMeanCosAboveHorizon(std::sin(h), alpha);
            if (k) maxstep = std::max(maxstep, std::fabs(v - prev_v));
            if (v < prev_v - 1e-15 && k) ramp_mono = false;
            prev_v = v;
        }
        char buf[96];
        std::snprintf(buf, sizeof buf, "alpha=%.3f deg: largest step in <cos> ramp",
                      alpha * 180.0 / M_PI);
        // A continuous ramp moves by at most about 3 alpha/M per step, so a step
        // larger than 1e-4 alpha is a discontinuity
        check(maxstep <= 1e-4 * alpha, buf, maxstep / alpha, 0.0, 1e-4);
        std::snprintf(buf, sizeof buf, "alpha=%.3f deg: ramp monotone",
                      alpha * 180.0 / M_PI);
        check(ramp_mono, buf, ramp_mono ? 1 : 0, 1, 0);
    }

    // For scale, printed only: sin(alpha), the mean cosine of the fully visible
    // disk at h = alpha
    std::printf("     (pre-fix step at the horizon was %.4g in <cos theta>, "
                "i.e. the FULL flux)\n", std::sin(alphas[0]));
}

// ---------------------------------------------------------------------------
// 4. Terrain sampling with a half-plane occluder, against the analytic
//    circular-segment area
// ---------------------------------------------------------------------------

/**
 * @brief Cosine-weighted visible fraction of the disk from N samples, occluder edge along y.
 *
 * Same Hammersley points (no rotation), concentric mapping, ray direction normalize(z + sin(alpha)
 * (dx, dy, 0)) and cosine weighting as IlluminationModel::updatePrimaryDiskVisibility, for a face
 * whose normal points at the disk center (+z). A sample is clear when dx >= edge.
 *
 * @param N      Sample count
 * @param edge   Occluder edge position in disk radii
 * @param alpha  Angular radius of the disk [rad]
 * @return Visible fraction in [0, 1].
 */
static double sampledVisibleFraction(uint32_t N, double edge, double alpha) {
    double w_total = 0.0, w_clear = 0.0;
    const double s = std::sin(alpha);
    for (uint32_t k = 0; k < N; ++k) {
        double u, v;
        hammersley(k, N, 0.0, 0.0, u, v);
        double dx, dy;
        squareToConcentricDisk(u, v, dx, dy);
        // Cosine with z of the direction normalize(z + s (dx, dy, 0))
        const double len = std::sqrt(1.0 + s * s * (dx * dx + dy * dy));
        const double w = 1.0 / len;
        if (w <= 0.0) continue;
        w_total += w;
        if (dx >= edge) w_clear += w;          // half-plane occluder at x = edge
    }
    return w_total > 0.0 ? w_clear / w_total : 0.0;
}

/// Unweighted visible fraction from another point set, for comparison: which = 0
/// is a Fibonacci (sunflower) spiral, otherwise an equal-area polar grid.
static double sampledVisibleFractionAlt(uint32_t N, double edge, int which) {
    double n_total = 0.0, n_clear = 0.0;
    const double GA = M_PI * (3.0 - std::sqrt(5.0));
    if (which == 0) {                                   // Fibonacci spiral
        for (uint32_t k = 0; k < N; ++k) {
            const double r = std::sqrt((k + 0.5) / double(N));
            const double th = k * GA;
            const double dx = r * std::cos(th);
            n_total += 1.0;
            if (dx >= edge) n_clear += 1.0;
        }
    } else {                                            // equal-area polar grid
        const int nr = std::max(1, int(std::lround(std::sqrt(N / M_PI))));
        for (int i = 0; i < nr; ++i) {
            const double r0 = std::sqrt(double(i) / nr);
            const double r1 = std::sqrt(double(i + 1) / nr);
            const int ni = std::max(1, int(std::lround(N * (r1*r1 - r0*r0))));
            const double r = 0.5 * (r0 + r1);
            for (int j = 0; j < ni; ++j) {
                const double th = 2.0 * M_PI * (j + 0.5) / ni + r * 2.399963;
                const double dx = r * std::cos(th);
                n_total += 1.0;
                if (dx >= edge) n_clear += 1.0;
            }
        }
    }
    return n_total > 0.0 ? n_clear / n_total : 0.0;
}

/// Exact visible fraction (acos e - e sqrt(1 - e^2))/pi of the unit disk with x >= e.
static double segmentFraction(double e) {
    if (e <= -1.0) return 1.0;
    if (e >=  1.0) return 0.0;
    return (std::acos(e) - e * std::sqrt(1.0 - e * e)) / M_PI;
}

/// 4. Sampled visibility of a half-plane occluder: half disk, worst error over the sweep, steps.
static void testHalfPlaneOccluder() {
    std::printf("\n4. Terrain sampling: half-plane occluder (finite-disk core claim)\n");
    const double alpha = 5.978 * M_PI / 180.0;

    // (a) An occluder that hides half the disk gives 0.5 within 1/N
    for (uint32_t N : {16u, 32u, 64u, 128u, 256u, 512u}) {
        const double got = sampledVisibleFraction(N, 0.0, alpha);
        char buf[96];
        std::snprintf(buf, sizeof buf, "N=%-4u half-occulted disk -> visible fraction", N);
        check(std::fabs(got - 0.5) <= 1.0 / double(N), buf, got, 0.5, 1.0 / double(N));
    }

    // (b) Worst error over the edge sweep e = k/500, |e| <= 1.2, printed for
    //     each N. At N = PRIMARY_DISK_SAMPLES it must not exceed
    //     PRIMARY_DISK_WORST_VISIBILITY_ERROR, so the two constants change together.
    std::printf("     worst |sampled - analytic| over edge in [-1.2, 1.2]:\n");
    for (uint32_t N : {16u, 32u, 64u, 128u, 256u, 512u}) {
        double worst = 0.0;
        for (int k = -600; k <= 600; ++k) {
            const double e = k / 500.0;
            worst = std::max(worst, std::fabs(sampledVisibleFraction(N, e, alpha)
                                              - segmentFraction(e)));
        }
        std::printf("       N=%-4u worst = %.4f  (1/N = %.4f)%s\n",
                    N, worst, 1.0 / double(N),
                    N == PRIMARY_DISK_SAMPLES ? "   <-- PRIMARY_DISK_SAMPLES" : "");
        if (N == PRIMARY_DISK_SAMPLES) {
            check(worst <= PRIMARY_DISK_WORST_VISIBILITY_ERROR,
                  "PRIMARY_DISK_SAMPLES worst error within the stated budget",
                  worst, 0.0, PRIMARY_DISK_WORST_VISIBILITY_ERROR);
        }
    }

    // (b2) The same sweep for two other point sets at PRIMARY_DISK_SAMPLES,
    //      printed for comparison and not checked
    for (int which = 0; which < 2; ++which) {
        double worst = 0.0;
        for (int k = -600; k <= 600; ++k) {
            const double e = k / 500.0;
            worst = std::max(worst, std::fabs(
                sampledVisibleFractionAlt(PRIMARY_DISK_SAMPLES, e, which)
                - segmentFraction(e)));
        }
        std::printf("       N=%-4u worst = %.4f  (%s)\n", PRIMARY_DISK_SAMPLES, worst,
                    which == 0 ? "Fibonacci spiral" : "equal-area polar grid");
    }

    // (c) As the edge moves from +1.3 to -1.3 in steps of 1/500, the visible
    //     fraction never decreases (1e-12 slack)
    double prev = -1.0, maxstep = 0.0;
    bool mono = true;
    for (int k = 650; k >= -650; --k) {                 // edge from +1.3 to -1.3
        const double v = sampledVisibleFraction(PRIMARY_DISK_SAMPLES, k / 500.0, alpha);
        if (prev >= 0.0) {
            maxstep = std::max(maxstep, std::fabs(v - prev));
            if (v < prev - 1e-12) mono = false;
        }
        prev = v;
    }
    check(mono, "visible fraction monotone as the occluder retreats", mono ? 1 : 0, 1, 0);
    // No single step of the sweep may exceed PRIMARY_DISK_WORST_VISIBILITY_ERROR
    check(maxstep <= PRIMARY_DISK_WORST_VISIBILITY_ERROR,
          "largest single step in the sweep within the stated budget",
          maxstep, 0.0, PRIMARY_DISK_WORST_VISIBILITY_ERROR);
    std::printf("     (the pre-fix center ray stepped 1.0000 at edge = 0)\n");
}

// ---------------------------------------------------------------------------
// 4c. Per-face sample ladder (PRIMARY_DISK_TIERS) and its temperature budget
//
// (b) Each rung's tabulated error is at least the worst error of a half-plane
//     sweep over edge position and over 180 edge orientations. Orientation
//     matters because the 5-ray probe and the low-discrepancy sets have no
//     rotational symmetry.
// (d) Closure: the tabulated error of the rung the selector picks, converted
//     to kelvin at the flux that chose it, stays within
//     PRIMARY_DISK_TEMPERATURE_BUDGET_K.
// (e) On the Moon at the peak primary flux, the per-face rule keeps
//     PRIMARY_DISK_SAMPLES.
// ---------------------------------------------------------------------------

/// As sampledVisibleFraction, with the occluder edge at angle th [rad]: the disk
/// point (dx, dy) is clear when its projection on (cos th, sin th) is >= edge.
static double sampledVisibleFractionRot(uint32_t N, double edge, double alpha,
                                        double th) {
    const double s = std::sin(alpha), ct = std::cos(th), st = std::sin(th);
    double w_total = 0.0, w_clear = 0.0;
    for (uint32_t k = 0; k < N; ++k) {
        double u, v;
        hammersley(k, N, 0.0, 0.0, u, v);
        double dx, dy;
        squareToConcentricDisk(u, v, dx, dy);
        const double w = 1.0 / std::sqrt(1.0 + s * s * (dx * dx + dy * dy));
        w_total += w;
        if (dx * ct + dy * st >= edge) w_clear += w;
    }
    return w_total > 0.0 ? w_clear / w_total : 0.0;
}

/// Visible fraction estimated from the 5-ray probe: the center and the four rim
/// points of probeOffset(), cosine weighted as updatePrimaryDiskVisibility
/// weights them, for a face whose normal points at the disk center.
static double probeVisibleFraction(double edge, double alpha, double th) {
    const double s = std::sin(alpha), ct = std::cos(th), st = std::sin(th);
    double w_total = 0.0, w_clear = 0.0;
    for (uint32_t k = 0; k < PRIMARY_DISK_PROBES; ++k) {
        double dx, dy;
        probeOffset(k, dx, dy);
        const double w = 1.0 / std::sqrt(1.0 + s * s * (dx * dx + dy * dy));
        w_total += w;
        if (dx * ct + dy * st >= edge) w_clear += w;
    }
    return w_total > 0.0 ? w_clear / w_total : 0.0;
}

/// Worst |estimate - analytic| for one rung over the edge sweep |e| <= 1.2 in
/// steps of 1/500 and over n_orient orientations. samples == PRIMARY_DISK_PROBES
/// selects the probe estimator. The no-ray rung (samples == 0) has no estimator
/// and is not passed here. Orientations cover a half turn, since the edge sweep
/// covers both signs, in steps of 180/n_orient deg. The step must divide 45 deg,
/// because the worst case lies on a diagonal of the Shirley-Chiu mapping.
static double worstRungError(uint32_t samples, double alpha, int n_orient) {
    double worst = 0.0;
    for (int o = 0; o < n_orient; ++o) {
        const double th = M_PI * double(o) / double(n_orient);
        for (int k = -600; k <= 600; ++k) {
            const double e = k / 500.0;
            const double got = (samples == PRIMARY_DISK_PROBES)
                ? probeVisibleFraction(e, alpha, th)
                : sampledVisibleFractionRot(samples, e, alpha, th);
            worst = std::max(worst, std::fabs(got - segmentFraction(e)));
        }
    }
    return worst;
}

/// Temperature error [K] of a visibility error dv on the coldest face (V = 0):
/// ((q_floor + dv F_full)/(eps sigma))^(1/4) - (q_floor/(eps sigma))^(1/4), the
/// expression primaryDiskAllowedVisibilityError inverts. Fluxes in [W m^-2],
/// eps_sigma in [W m^-2 K^-4].
static double dTforDV(double dv, double f_full, double q_floor, double eps_sigma) {
    return std::pow((q_floor + dv * f_full) / eps_sigma, 0.25)
         - std::pow(q_floor / eps_sigma, 0.25);
}

/// 4c. Ladder order, tabulated errors, the Moon calibration face, closure and selector limits.
static void testPerFaceBudget() {
    std::printf("\n4c. Per-face ray budget (PRIMARY_DISK_TIERS)\n");

    // The temperature budget is the one free parameter of the ladder. It is
    // pinned at 0.163 K, so a change to it fails here.
    check(std::fabs(PRIMARY_DISK_TEMPERATURE_BUDGET_K - 0.163) < 1e-12,
          "kelvin budget is the accepted 0.163 K worst face",
          PRIMARY_DISK_TEMPERATURE_BUDGET_K, 0.163, 1e-12);

    // (a) The selector takes the first rung that fits, so the table must be
    //     sorted by increasing sample count and decreasing error
    bool sorted = true;
    for (int t = 1; t < PRIMARY_DISK_NUM_TIERS; ++t) {
        if (!(PRIMARY_DISK_TIERS[t].samples > PRIMARY_DISK_TIERS[t-1].samples)) sorted = false;
        if (!(PRIMARY_DISK_TIERS[t].worst_visibility_error
              < PRIMARY_DISK_TIERS[t-1].worst_visibility_error)) sorted = false;
    }
    check(sorted, "ladder sorted: samples up, error down", sorted ? 1 : 0, 1, 0);
    check(PRIMARY_DISK_TIERS[PRIMARY_DISK_NUM_TIERS-1].samples == PRIMARY_DISK_SAMPLES,
          "top rung is PRIMARY_DISK_SAMPLES",
          PRIMARY_DISK_TIERS[PRIMARY_DISK_NUM_TIERS-1].samples, PRIMARY_DISK_SAMPLES, 0);

    // (b) Each tabulated error against the sweep, at 1 deg steps over a half turn
    const double alpha = 5.978 * M_PI / 180.0;
    std::printf("     tabulated vs MEASURED worst |dV| (x-aligned; over orientation):\n");
    std::printf("       %-6s %-11s %-13s %-13s\n", "N", "tabulated", "x-aligned", "any orientation");
    for (int t = 0; t < PRIMARY_DISK_NUM_TIERS; ++t) {
        const uint32_t N = PRIMARY_DISK_TIERS[t].samples;
        if (N == 0) {
            std::printf("       %-6s %-11.4f %-13s %-13s\n", "0 (A)",
                        PRIMARY_DISK_TIERS[t].worst_visibility_error,
                        "n/a", "n/a  (V := 1, the full range by construction)");
            check(PRIMARY_DISK_TIERS[t].worst_visibility_error >= 1.0,
                  "no-ray rung is budgeted for the whole range",
                  PRIMARY_DISK_TIERS[t].worst_visibility_error, 1.0, 0.0);
            continue;
        }
        const int n_orient = 180;
        const double w_axis = worstRungError(N, alpha, 1);
        const double w_any  = worstRungError(N, alpha, n_orient);
        char buf[96];
        std::snprintf(buf, sizeof buf, "N=%-4u tabulated error >= measured worst", N);
        std::printf("       %-6u %-11.4f %-13.4f %-13.4f\n",
                    N, PRIMARY_DISK_TIERS[t].worst_visibility_error, w_axis, w_any);
        check(PRIMARY_DISK_TIERS[t].worst_visibility_error >= w_any, buf,
              PRIMARY_DISK_TIERS[t].worst_visibility_error, w_any, 0.0);
    }

    // (f) Printed, not checked: PRIMARY_DISK_WORST_VISIBILITY_ERROR (edge along
    //     x only) against the worst error over orientation at N = 128, the
    //     corresponding temperature error on the coldest lunar face, the worst
    //     error at N = 512, and the fit 0.49 N^-0.65 at N = 64.
    std::printf("     INHERITED vs CORRECTED at the cap: "
                "PRIMARY_DISK_WORST_VISIBILITY_ERROR = %.4f (x-aligned sweep only), "
                "measured over orientation = %.4f, ratio %.2fx.\n",
                PRIMARY_DISK_WORST_VISIBILITY_ERROR, worstRungError(128, alpha, 180),
                worstRungError(128, alpha, 180) / PRIMARY_DISK_WORST_VISIBILITY_ERROR);
    std::printf("     The 0.163 K the cap was accepted against is therefore "
                "~%.2f K at the coldest lunar face. Unchanged by this ladder; "
                "N = 512 measures %.4f, so raising N is a poor lever.\n",
                0.163 * worstRungError(128, alpha, 180) / PRIMARY_DISK_WORST_VISIBILITY_ERROR,
                worstRungError(512, alpha, 180));
    std::printf("     fitted 0.49*N^-0.65 at N=64 gives %.4f against a measured "
                "%.4f -- optimistic\n", 0.49 * std::pow(64.0, -0.65),
                worstRungError(64, alpha, 180));

    // (e) On the Moon (eps = 0.95, Qb = 0.018 W m^-2, T_floor = 24.04 K) at the
    //     peak primary flux 0.087 W m^-2 on a cold polar face, the allowed
    //     error is below PRIMARY_DISK_WORST_VISIBILITY_ERROR, so that face keeps
    //     PRIMARY_DISK_SAMPLES.
    const double sigma = 5.670374419e-8;
    const double es_moon = 0.95 * sigma, qb_moon = 0.018;
    const double dv_moon = primaryDiskAllowedVisibilityError(0.087, qb_moon, es_moon);
    std::printf("     Moon T_floor = %.4f K; at the peak flux 0.087 W/m^2 the rule "
                "allows dV = %.4f\n", std::pow(qb_moon / es_moon, 0.25), dv_moon);
    check(dv_moon < PRIMARY_DISK_WORST_VISIBILITY_ERROR,
          "rule at the peak lunar flux is stricter than the inherited constant",
          dv_moon, PRIMARY_DISK_WORST_VISIBILITY_ERROR,
          PRIMARY_DISK_WORST_VISIBILITY_ERROR);
    check(primaryDiskSamplesForAllowedError(dv_moon) == PRIMARY_DISK_SAMPLES,
          "so the calibration face keeps PRIMARY_DISK_SAMPLES",
          primaryDiskSamplesForAllowedError(dv_moon), PRIMARY_DISK_SAMPLES, 0);

    // (d) Closure. The full-disk flux runs over 401 log-spaced values from
    //     1e-4 fmax to fmax, for the Moon (eps 0.95, Qb 0.018, fmax 0.087) and
    //     Europa (eps 0.90, Qb 0.030, fmax 0.280), fluxes in [W m^-2]. The
    //     temperature error of each selected rung's tabulated error must stay
    //     within PRIMARY_DISK_TEMPERATURE_BUDGET_K + 1e-9 K, with at least one
    //     point scored.
    std::printf("     closure: selected rung vs budget over the flux range\n");
    std::printf("       %-12s %-10s %-9s %-10s %-10s\n",
                "F_full W/m2", "dV allow", "rung", "worst dT", "budget");
    struct Body { const char* name; double eps; double qb; double fmax; };
    const Body bodies[2] = { {"Moon",   0.95, 0.018, 0.087},
                             {"Europa", 0.90, 0.030, 0.280} };
    for (const Body& b : bodies) {
        const double es = b.eps * sigma;
        double worst_over = 0.0;
        int n_pts = 0;
        for (int k = 0; k <= 400; ++k) {
            const double f = b.fmax * std::pow(10.0, -4.0 + 4.0 * k / 400.0);
            const double dv = primaryDiskAllowedVisibilityError(f, b.qb, es);
            const uint32_t N = primaryDiskSamplesForAllowedError(dv);
            // Tabulated error of the selected rung
            double e_rung = PRIMARY_DISK_WORST_VISIBILITY_ERROR;
            for (int t = 0; t < PRIMARY_DISK_NUM_TIERS; ++t)
                if (PRIMARY_DISK_TIERS[t].samples == N)
                    e_rung = PRIMARY_DISK_TIERS[t].worst_visibility_error;
            // A rung is selected only when its error fits dv, except at the
            // cap, where no rung meets the budget and PRIMARY_DISK_SAMPLES is
            // used. Only points where the selected rung fits are scored.
            if (e_rung > dv) continue;
            ++n_pts;
            worst_over = std::max(worst_over, dTforDV(e_rung, f, b.qb, es));
            if (k % 80 == 0)
                std::printf("       %-12.3e %-10.4f %-9u %-10.4f %-10.3f  (%s)\n",
                            f, dv, N, dTforDV(e_rung, f, b.qb, es),
                            PRIMARY_DISK_TEMPERATURE_BUDGET_K, b.name);
        }
        char buf[96];
        std::snprintf(buf, sizeof buf, "%s: every selected rung inside the budget", b.name);
        check(worst_over <= PRIMARY_DISK_TEMPERATURE_BUDGET_K + 1e-9 && n_pts > 0,
              buf, worst_over, PRIMARY_DISK_TEMPERATURE_BUDGET_K,
              PRIMARY_DISK_TEMPERATURE_BUDGET_K);
    }

    // (c) The selector never returns more samples for a larger allowed error
    //     (2001 values in [0, 1])
    bool mono = true;
    uint32_t prev = PRIMARY_DISK_SAMPLES;
    for (int k = 0; k <= 2000; ++k) {
        const uint32_t N = primaryDiskSamplesForAllowedError(k / 2000.0);
        if (N > prev) mono = false;
        prev = N;
    }
    check(mono, "selector monotone: more allowed error, never more rays",
          mono ? 1 : 0, 1, 0);

    // The two ends of the rule: a face with no primary flux gets 0 samples, and
    // with no interior heat flow (T_floor = 0) no rung fits, so the face gets
    // PRIMARY_DISK_SAMPLES.
    check(primaryDiskSamplesForAllowedError(
              primaryDiskAllowedVisibilityError(0.0, qb_moon, es_moon)) == 0,
          "a face with no primary flux casts no primary rays",
          primaryDiskSamplesForAllowedError(
              primaryDiskAllowedVisibilityError(0.0, qb_moon, es_moon)), 0, 0);
    check(primaryDiskSamplesForAllowedError(
              primaryDiskAllowedVisibilityError(0.087, 0.0, es_moon)) == PRIMARY_DISK_SAMPLES,
          "no deep-heat floor -> inherited count, not a cheaper one",
          primaryDiskSamplesForAllowedError(
              primaryDiskAllowedVisibilityError(0.087, 0.0, es_moon)),
          PRIMARY_DISK_SAMPLES, 0);
}

// ---------------------------------------------------------------------------
// 4b. Reuse of the terrain-visible fraction within a lattice cell
//
// PRIMARY_DISK_REUSE_CELL_FRACTION f snaps the primary's body-fixed position to
// the nearest point of a cubic lattice of spacing f R_primary, about f alpha in
// apparent angle, and reuses the terrain-visible fraction within the cell. The
// disk is then up to sqrt(3)/2 f = 0.866 f disk radii from its true position,
// however long the value is reused. For the half-plane occluder the error is
// |V(e) - V(e +- 0.866 f)|, at most about (2/pi) 0.866 f. It is held to
// PRIMARY_DISK_WORST_VISIBILITY_ERROR, the budget of PRIMARY_DISK_SAMPLES.
// ---------------------------------------------------------------------------

/// 4b. Worst visibility error of the lattice snap for several f (printed) and at the compiled default (checked).
static void testTerrainReuseBudget() {
    std::printf("\n4b. Temporal reuse of the terrain factor "
                "(PRIMARY_DISK_REUSE_CELL_FRACTION)\n");

    auto worstForFraction = [](double f) {
        const double shift = std::sqrt(3.0) / 2.0 * f;   // disk radii
        double worst = 0.0;
        for (int k = -650; k <= 650; ++k) {
            const double e = k / 500.0;
            worst = std::max(worst, std::fabs(segmentFraction(e) - segmentFraction(e + shift)));
            worst = std::max(worst, std::fabs(segmentFraction(e) - segmentFraction(e - shift)));
        }
        return worst;
    };

    std::printf("     worst |dV| from the lattice snap, half-plane occluder:\n");
    std::printf("       %-8s %-12s %-12s\n", "f", "max shift", "worst |dV|");
    for (double f : {0.0, 0.02, 0.04, 0.05, 0.1, 0.25, 0.5, 1.0}) {
        std::printf("       %-8.2f %-12.4f %-12.4f%s\n",
                    f, std::sqrt(3.0) / 2.0 * f, worstForFraction(f),
                    f == PRIMARY_DISK_REUSE_CELL_FRACTION ? "   <-- compiled-in default" : "");
    }

    // Printed for reference: worst face-frame temperature changes and ray
    // savings from whole runs, which are smaller than the half-plane worst
    // case. The check below uses the half-plane worst case, against which the
    // sample count was set.
    std::printf("     measured worst face-frame |dT| and PRIMARY RAYS REMOVED\n"
                "     (2026-08-15; Moon polar 100.6 M face-frames at the 1.0 h\n"
                "     production cadence, Europa Pwyll DEM 1.36 M at 1.78 h):\n");
    std::printf("       %-7s %-11s %-9s %-11s %-9s\n",
                "f", "Moon |dT|", "rays", "Europa |dT|", "rays");
    std::printf("       %-7s %-11s %-9s %-11s %-9s\n", "0.038", "0.0333 K", "-0 %",  "0.0078 K", "-43 %");
    std::printf("       %-7s %-11s %-9s %-11s %-9s\n", "0.10",  "0.0411 K", "-15 %", "0.0114 K", "-78 %");
    std::printf("       %-7s %-11s %-9s %-11s %-9s\n", "0.25",  "0.0599 K", "-45 %", "0.0158 K", "-87 %");
    std::printf("       %-7s %-11s %-9s %-11s %-9s\n", "0.50",  "0.1512 K", "-64 %", "0.0222 K", "-95 %");
    std::printf("     Read the Moon row at f = 0.038 before enabling this: at the largest\n"
                "     f this gate allows, the Moon removes NO rays and still pays 0.033 K,\n"
                "     because Earth moves 0.052 disk radii per production timestep and the\n"
                "     cell is smaller than that. Reuse is a Europa/Jupiter-class win and a\n"
                "     lunar-cadence loss; the deciding number is (apparent motion per step)\n"
                "     / alpha, not the body.\n");

    const double worst = worstForFraction(PRIMARY_DISK_REUSE_CELL_FRACTION);
    check(worst <= PRIMARY_DISK_WORST_VISIBILITY_ERROR,
          "PRIMARY_DISK_REUSE_CELL_FRACTION worst error within the stated budget",
          worst, 0.0, PRIMARY_DISK_WORST_VISIBILITY_ERROR);
    if (PRIMARY_DISK_REUSE_CELL_FRACTION == 0.0) {
        std::printf("     (reuse is OFF by default: the engine recomputes the terrain\n"
                    "      factor every timestep and this path is exactly free)\n");
    }
}

// ---------------------------------------------------------------------------
// 5. Jupiter-shine at Europa (printed only)
// ---------------------------------------------------------------------------

/// 5. Reflected flux at Europa's sub-Jovian point by phase, for the Lambert sphere and the control law of section 2.
static void reportJupiterTable() {
    std::printf("\n5. Jupiter-shine at Europa's sub-Jovian point (cos theta = 1)\n");
    const double S0 = 1361.0, aJ = 5.2038, R = 69911.0, d = 671100.0, A = 0.343;
    const double F = S0 / (aJ * aJ);
    const double alpha = std::asin(R / d);
    const double omega_over_pi = 2.0 * (1.0 - std::cos(alpha));
    std::printf("     F at Jupiter %.3f W/m^2, alpha %.3f deg, sin^2 %.5e\n",
                F, alpha * 180.0 / M_PI, (R / d) * (R / d));
    std::printf("     %-10s %-14s %-14s %-8s\n", "phase", "pre-fix", "fixed", "ratio");
    for (double dg : {0.0, 45.0, 90.0, 135.0, 180.0}) {
        const double a = dg * M_PI / 180.0;
        const double old_v = F * A * ((1.0 + std::cos(a)) / 2.0) * (omega_over_pi / 4.0);
        const double new_v = lambertSphereIrradiance(F, A, R / d, a, 1.0);
        std::printf("     %6.1f deg %-14.6f %-14.6f %s\n", dg, old_v, new_v,
                    old_v > 0 ? std::to_string(new_v / old_v).substr(0, 6).c_str() : "n/a");
    }
    std::printf("     primary IR (unchanged): %.6f W/m^2\n", 13.8 * omega_over_pi);
    std::printf("     hard upper bound, p = 1:        %.6f W/m^2\n", F * (R / d) * (R / d));
}

// ---------------------------------------------------------------------------
// 6. Primary phase laws: earth_empirical, and the Lambert limit of the
//    quadratic apparent-albedo form (illumination.primary_phase_function)
// ---------------------------------------------------------------------------

/// Reference values from the fit that produced EARTH_EMPIRICAL_PHASE_COEFFS,
/// computed outside this code: phase [deg], A*(a), and E/G with G = F (R/d)^2
/// and E/G = (2/3) A*(a) Phi_L(a).
struct EarthPhaseRow { double deg, astar, e_over_g; };
static const EarthPhaseRow kEarthTable[] = {
    {   0.0, 0.3307364810549066, 0.22049098736993772 },
    {   8.0, 0.32701915526067465, 0.21595392918983233 },
    {  30.0, 0.2856379387145083, 0.16773474392698856 },
    {  45.0, 0.24913336046369633, 0.12546508252258867 },
    {  60.0, 0.22923104594154897, 0.09306746554990077 },
    {  90.0, 0.31023921659870246, 0.0658348064835209 },
    { 110.0, 0.47077547075704024, 0.05213230023114691 },
    { 120.0, 0.573760993026367, 0.04169245005973841 },
    { 135.0, 0.7363722842747308, 0.02371235776832146 },
    { 150.0, 0.88238131179443, 0.008716383660594774 },
    { 165.0, 0.9836046153220062, 0.0012398939003523705 },
    { 180.0, 1.019796375224543, 2.6502276698704486e-17 },
};

/// earth_empirical irradiance at phase a [rad] for solar flux F [W m^-2] and sin(alpha), <cos
/// theta> = 1. With the defaults it returns E/G.
static double earthE(double a, double F = 1.0, double sin_alpha = 1.0) {
    PrimaryPhotometry ph;
    ph.law = PrimaryPhaseLaw::EarthEmpirical;
    for (int k = 0; k < 3; ++k) ph.c[k] = EARTH_EMPIRICAL_PHASE_COEFFS[k];
    return primaryReflectedIrradiance(ph, F, sin_alpha, a, 1.0);
}

/// 6. Tabulated values, albedos, energy, Lambert limit, limits and clamping, scaling and synodic mean.
static void testPrimaryPhaseLaws() {
    std::printf("\n6. Primary phase laws (earth_empirical; Lambert limit)\n");
    const double* c = EARTH_EMPIRICAL_PHASE_COEFFS;

    // 6a. A*(a) and E/G at the 12 tabulated phases within 1e-12
    double worst_a = 0.0, worst_e = 0.0;
    for (const auto& r : kEarthTable) {
        const double a = r.deg * M_PI / 180.0;
        worst_a = std::max(worst_a, std::fabs(quadraticApparentAlbedo(c, a) - r.astar));
        worst_e = std::max(worst_e, std::fabs(earthE(a) - r.e_over_g));
    }
    check(worst_a <= 1e-12, "A*(a) at 12 tabulated phases, max |diff|", worst_a, 0.0, 1e-12);
    check(worst_e <= 1e-12, "E/G at 12 tabulated phases, max |diff|", worst_e, 0.0, 1e-12);

    // 6b. Bond albedo (4/3) Int_0^pi A* Phi_L sin a da by composite Simpson,
    //     N = 20000: 0.2940 within 1e-4, and the closed form within 1e-9.
    //     p = 0.2205 within 1e-4, q = A_B/p = 1.3334 within 1e-3.
    const int N = 20000;
    const double h = M_PI / N;
    double s = 0.0;
    for (int k = 0; k <= N; ++k) {
        const double a = k * h;
        const double f = quadraticApparentAlbedo(c, a) * lambertSpherePhase(a) * std::sin(a);
        s += f * ((k == 0 || k == N) ? 1.0 : (k % 2 ? 4.0 : 2.0));
    }
    const double bond_num = (4.0 / 3.0) * s * h / 3.0;
    checkClose("Bond albedo, Simpson integral = 0.2940", bond_num, 0.2940, 1e-4);
    checkClose("Bond albedo, Simpson = closed form c0+4c1/9+3c2/8", bond_num,
               quadraticBondAlbedo(c), 1e-9);
    checkClose("geometric albedo p = (2/3)(c0+c1+c2) = 0.2205",
               quadraticGeometricAlbedo(c), 0.2205, 1e-4);
    checkClose("phase integral q = A_B / p = 1.333",
               quadraticBondAlbedo(c) / quadraticGeometricAlbedo(c), 1.3334, 1e-3);

    // Energy: irradiance integrated over a sphere of radius d returns
    // A_B F pi R^2, the power the primary reflects, relative tolerance 1e-6
    {
        const double F = 1361.0, R = 6371.0, d = 384400.0;
        const int M = 200000;
        double total = 0.0;
        for (int k = 0; k < M; ++k) {
            const double a = (k + 0.5) * M_PI / M;
            total += earthE(a, F, R / d) * d * d * 2.0 * M_PI * std::sin(a) * (M_PI / M);
        }
        checkClose("emitted power / (A_B F pi R^2), earth_empirical",
                   total / (quadraticBondAlbedo(c) * F * M_PI * R * R), 1.0, 1e-6);
    }

    // 6c. Lambert limit: c = (A, 0, 0) gives lambertSphereIrradiance with
    //     bitwise equality at 2001 phases, and so does the Lambert branch of
    //     primaryReflectedIrradiance
    {
        const double A = 0.306, F = 1361.0, sa = 6371.0 / 384400.0;
        const double cl[3] = {A, 0.0, 0.0};
        PrimaryPhotometry lam;
        lam.law = PrimaryPhaseLaw::Lambert;
        lam.bond_albedo = A;
        int n_diff_q = 0, n_diff_d = 0;
        for (int k = 0; k <= 2000; ++k) {
            const double a = k * M_PI / 2000.0;
            const double ref = lambertSphereIrradiance(F, A, sa, a, 0.73);
            if (quadraticPhaseIrradiance(cl, F, sa, a, 0.73) != ref) ++n_diff_q;
            if (primaryReflectedIrradiance(lam, F, sa, a, 0.73) != ref) ++n_diff_d;
        }
        check(n_diff_q == 0, "c=(A_B,0,0) == Lambert bitwise, 2001 phases (n differ)",
              n_diff_q, 0, 0);
        check(n_diff_d == 0, "lambert dispatch == lambertSphereIrradiance bitwise (n differ)",
              n_diff_d, 0, 0);
        checkClose("Bond albedo of c=(A_B,0,0) is A_B", quadraticBondAlbedo(cl), A, 1e-15);
    }

    // 6d. Sign, monotonicity, continuity, end values and clamping
    {
        const int K = 2000;
        bool nonneg = true, mono = true;
        double max_jump = 0.0, prev = earthE(0.0);
        for (int k = 1; k <= K; ++k) {
            const double v = earthE(k * M_PI / K);
            if (v < 0.0) nonneg = false;
            if (v > prev + 1e-15) mono = false;
            max_jump = std::max(max_jump, std::fabs(v - prev));
            prev = v;
        }
        check(nonneg, "E >= 0 on [0, pi] (2000 points)", nonneg, 1, 0);
        check(mono, "E non-increasing on [0, pi] (2000 points)", mono, 1, 0);
        // The largest slope of E/G is about 0.17 per radian, so a step of pi/2000
        // moves it by less than 3e-4. A jump above 5e-4 is a discontinuity.
        check(max_jump <= 5e-4, "E continuous: max step at pi/2000", max_jump, 0.0, 5e-4);
        checkClose("E(pi) = 0 (new Earth)", earthE(M_PI), 0.0, 1e-15);
        checkClose("E(0)/G = p = 0.2205 (full Earth)", earthE(0.0), 0.2205, 1e-4);
        check(earthE(-0.3) == earthE(0.0), "phase < 0 clamps to 0", earthE(-0.3), earthE(0.0), 0);
        check(earthE(M_PI + 0.3) == earthE(M_PI), "phase > pi clamps to pi",
              earthE(M_PI + 0.3), earthE(M_PI), 0);
        PrimaryPhotometry ph;
        ph.law = PrimaryPhaseLaw::EarthEmpirical;
        for (int k = 0; k < 3; ++k) ph.c[k] = c[k];
        check(primaryReflectedIrradiance(ph, 1361.0, 0.0166, 1.0, 0.0) == 0.0 &&
              primaryReflectedIrradiance(ph, 1361.0, 0.0166, 1.0, -0.2) == 0.0,
              "E = 0 for <cos theta> <= 0", 0, 0, 0);
    }

    // 6e. Scaling with heliocentric distance (F = S0/r^2) and with the
    //     face-primary distance (sin^2 alpha = (R/d)^2), within 1e-13
    {
        const double a = 1.1, S0 = 1361.0, R = 6371.0;
        const double e1 = earthE(a, S0 / (0.983 * 0.983), R / 363300.0);
        const double e2 = earthE(a, S0 / (1.017 * 1.017), R / 405500.0);
        const double want = (0.983 * 0.983) / (1.017 * 1.017)
                          * (363300.0 * 363300.0) / (405500.0 * 405500.0);
        checkClose("E(r2,d2)/E(r1,d1) = (r1/r2)^2 (d1/d2)^2", e2 / e1, want, 1e-13);
    }

    // 6f. Mean over phase (uniform in 0-180 deg, 18001 points) of
    //     earth_empirical over Lambert with A = 0.306, against the ratio from
    //     the fit, within 1e-6
    {
        const int M = 18000;
        double sn = 0.0, so = 0.0;
        for (int k = 0; k <= M; ++k) {
            const double a = k * M_PI / M;
            sn += earthE(a);
            so += lambertSphereIrradiance(1.0, 0.306, 1.0, a, 1.0);
        }
        checkClose("synodic-mean ratio earth_empirical / lambert(0.306)", sn / so,
                   0.030355771427105886 / 0.030910257926713182, 1e-6);
    }

    std::printf("     phase  A*(a)    E/G new   E/G lambert  new/lambert\n");
    for (const auto& r : kEarthTable) {
        const double a = r.deg * M_PI / 180.0;
        const double eo = lambertSphereIrradiance(1.0, 0.306, 1.0, a, 1.0);
        std::printf("     %5.0f  %.4f   %.5f   %.5f      %s\n", r.deg,
                    quadraticApparentAlbedo(c, a), earthE(a), eo,
                    eo > 1e-12 ? std::to_string(earthE(a) / eo).substr(0, 5).c_str() : "n/a");
    }
}

int main() {
    std::printf("test_primary_disk -- primary-body geometry gate\n");
    testPhaseFunction();
    testEnergyClosure();
    testHorizonMeanCos();
    testHalfPlaneOccluder();
    testPerFaceBudget();
    testTerrainReuseBudget();
    reportJupiterTable();
    testPrimaryPhaseLaws();
    std::printf("\n%s (%d failure%s)\n",
                g_failures == 0 ? "ALL CHECKS PASS" : "FAILURES PRESENT",
                g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
