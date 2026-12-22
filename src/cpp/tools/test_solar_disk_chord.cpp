/**
 * @file test_solar_disk_chord.cpp
 * @brief Tests of the chord solar-disk integrals (illumination/solar_disk_chord.h).
 *
 * These are the integrals of illumination.solar_disk_scheme: chord. Each check is an absolute
 * difference against its tolerance unless marked relative. (1) The uniform disk above a horizontal
 * edge y = p against the segment area (acos p - p sqrt(1 - p^2))/pi, within 1e-12. (2) A fully
 * visible disk above the face plane returns A = cos(i) within 1e-12, uniform and with a linear
 * limb-darkening law (u = 0.6), since the flux is normalized by the disk mean. (3) A disk cut only
 * by the face plane against ptm::disk::diskMeanCosAboveHorizon at alpha = 0.00465 rad, within 2e-3
 * relative. (4) 20 random three-knot edges with a tilted, clipped cosine field against a 3000 x
 * 3000 midpoint grid, within 2e-5, uniform and linear law. (5) The bolometric Neckel and Labs law:
 * coefficients sum to 1 within 1e-5, disk mean F/I = 0.82932 within 1e-4, full disk within 1e-12,
 * and the sliver y > 0.97 against the grid within 2e-6. Prints PASSED and exits 0 when every check
 * holds, otherwise FAILED and exit 1.
 */
#include "illumination/solar_disk_chord.h"
#include "illumination/primary_disk.h"
#include <cstdio>
#include <random>

using namespace ptm::sdisk;

static int fails = 0;
/// Print one result with its value, reference and tolerance, and count a failure.
static void check(bool ok, const char* what, double got, double want, double tol) {
    std::printf("%s %-58s got %.12f want %.12f (tol %.1e)\n", ok ? "PASS" : "FAIL", what, got, want, tol);
    if (!ok) ++fails;
}

/**
 * @brief Reference value of chordFraction on an N x N midpoint grid over the unit disk.
 *
 * Sums max(0, A + Bx x + By y) L(mu) over grid cells inside the disk and on the kept side of the
 * piecewise-linear edge (end segments extended), divided by pi <L>.
 *
 * @param A, Bx, By  Linear incidence-cosine field
 * @param xs, ys     Edge knots, nc of them (0 for no edge)
 * @param side       +1 keeps y >= e(x), -1 keeps y <= e(x)
 * @param L          Limb-darkening law
 * @param N          Grid cells per side
 * @return Flux fraction of the full disk.
 */
static double brute(double A, double Bx, double By, const double* xs, const double* ys, int nc, int side,
                    const LimbLaw& L, int N) {
    double acc = 0.0; const double dA = 4.0 / N / N;
    for (int i = 0; i < N; ++i) {
        const double x = -1 + (i + 0.5) * 2.0 / N;
        for (int j = 0; j < N; ++j) {
            const double y = -1 + (j + 0.5) * 2.0 / N, r2 = x * x + y * y;
            if (r2 >= 1) continue;
            if (nc > 0) {
                double e = ys[0];
                if (nc > 1) {
                    int k = 0; while (k < nc - 2 && x > xs[k + 1]) ++k;
                    const double t = (x - xs[k]) / (xs[k + 1] - xs[k]); e = ys[k] + t * (ys[k + 1] - ys[k]);
                }
                if ((side > 0 && y < e) || (side < 0 && y > e)) continue;
            }
            const double w = A + Bx * x + By * y;
            if (w > 0) acc += w * L(std::sqrt(1 - r2)) * dA;
        }
    }
    return acc / (M_PI * (L.uniform ? 1.0 : L.mean()));
}

int main() {
    LimbLaw lin; lin.uniform = false; lin.a = {{0.4, 0.6, 0, 0, 0, 0}};   // linear u = 0.6
    // 1. Horizontal edge y = p, uniform disk, against the circular-segment area
    for (double p : {-0.9, -0.3, 0.0, 0.5, 0.97, 0.995}) {
        const double xs[1] = {0}, ys[1] = {p};
        const double want = (std::acos(p) - p * std::sqrt(1 - p * p)) / M_PI;
        char what[96]; std::snprintf(what, sizeof what, "1. horizontal edge p=%.3f", p);
        const double got = chordFraction(1, 0, 0, xs, ys, 1, +1);
        check(std::fabs(got - want) < 1e-12, what, got, want, 1e-12);
    }
    // 2. Whole disk above the face plane returns A
    check(std::fabs(fullDiskFraction(0.7, 0.001, 0.002) - 0.7) < 1e-12, "2. full disk above plane, uniform",
          fullDiskFraction(0.7, 0.001, 0.002), 0.7, 1e-12);
    check(std::fabs(fullDiskFraction(0.7, 0.001, 0.002, lin) - 0.7) < 1e-12, "2. full disk above plane, linear LD",
          fullDiskFraction(0.7, 0.001, 0.002, lin), 0.7, 1e-12);
    // 3. Disk center at altitude h above the face plane: A = sin(h), By = tan(alpha) cos(h),
    //    alpha the solar angular radius [rad]
    const double alpha = 0.00465;
    for (double h_over_a : {-0.8, -0.3, 0.0, 0.4, 0.9}) {
        const double c0 = std::sin(h_over_a * alpha), B = std::tan(alpha) * std::cos(h_over_a * alpha);
        const double got = fullDiskFraction(c0, 0.0, B), want = ptm::disk::diskMeanCosAboveHorizon(c0, alpha);
        char what[96]; std::snprintf(what, sizeof what, "3. plane-only clip h/alpha=%+.1f (rel)", h_over_a);
        check(std::fabs(got - want) <= 2e-3 * want + 1e-12, what, got, want, 2e-3);
    }
    // 4. Random edges and fields from a fixed seed, worst absolute difference over 20 cases
    std::mt19937 g(1); std::uniform_real_distribution<double> U(-1, 1);
    double mx = 0, mxl = 0;
    for (int it = 0; it < 20; ++it) {
        const double xs[3] = {-0.5, 0, 0.5}, ys[3] = {U(g) * 0.8, U(g) * 0.8, U(g) * 0.8};
        const double A = U(g) * 0.5 + 0.2, Bx = U(g) * 0.01, By = U(g) * 0.6; const int side = U(g) > 0 ? 1 : -1;
        mx = std::max(mx, std::fabs(chordFraction(A, Bx, By, xs, ys, 3, side) - brute(A, Bx, By, xs, ys, 3, side, uniformLaw(), 3000)));
        mxl = std::max(mxl, std::fabs(chordFraction(A, Bx, By, xs, ys, 3, side, lin) - brute(A, Bx, By, xs, ys, 3, side, lin, 3000)));
    }
    check(mx < 2e-5, "4. random PL edges vs 3000^2 grid, uniform (max abs)", mx, 0.0, 2e-5);
    check(mxl < 2e-5, "4. random PL edges vs 3000^2 grid, linear LD (max abs)", mxl, 0.0, 2e-5);
    // 5. The bolometric Neckel and Labs law: coefficients sum to 1, disk mean F/I, disk total kept.
    const LimbLaw& nl = neckelLabs1994Bolometric();
    double sa = 0; for (double v : nl.a) sa += v;
    check(std::fabs(sa - 1.0) < 1e-5, "5. Neckel-Labs bolometric: sum a_k", sa, 1.0, 1e-5);
    check(std::fabs(nl.mean() - 0.82932) < 1e-4, "5. Neckel-Labs bolometric: F/I", nl.mean(), 0.82932, 1e-4);
    check(std::fabs(fullDiskFraction(0.31, 0.002, -0.001, nl) - 0.31) < 1e-12,
          "5. Neckel-Labs: full disk above plane returns cos(i)", fullDiskFraction(0.31, 0.002, -0.001, nl), 0.31, 1e-12);
    {   // Thin sliver at the top limb (edge at y = 0.97). The ratio to the uniform value is the
        // mean of I/<I> over the sliver (mu < 0.25), about 0.60. It is printed and not checked.
        const double xs[1] = {0}, ys[1] = {0.97};
        const double u = chordFraction(1, 0, 0, xs, ys, 1, +1), l = chordFraction(1, 0, 0, xs, ys, 1, +1, nl);
        const double want = brute(1, 0, 0, xs, ys, 1, +1, nl, 3000);
        check(std::fabs(l - want) < 2e-6, "5. Neckel-Labs sliver y>0.97 vs 3000^2 grid", l, want, 2e-6);
        std::printf("     sliver ratio LD/uniform = %.4f\n", l / u);
    }
    std::printf("%s: %d failure(s)\n", fails ? "FAILED" : "PASSED", fails);
    return fails ? 1 : 0;
}
