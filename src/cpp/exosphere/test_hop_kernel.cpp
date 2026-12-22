/**
 * @file test_hop_kernel.cpp
 * @brief Tests of the ballistic hop kernel: closed form, Monte Carlo and every transport path.
 *
 * A molecule leaving flat ground with the flux of a Maxwellian (cosine law) lands at range
 * x = d / L, L = 2 k T / (m g), with density x K0(x) on the line and K0(x) / (2 pi L^2) per
 * unit area. The checks, each printed with its value and limit:
 *  (1) besselK1 against reference values and continuous at x = 2. hopAreaDensity integrates
 *      to 1 over the plane, with mean hop (pi/2) L and rms hop 2 L, and 2 pi d times it is
 *      transportProbabilityDensity. hopSelfFraction equals the quadrature of x K0 over a disk.
 *  (2) Monte Carlo of the launch law (fixed seed): the range histogram follows x K0(x), the
 *      landing density per unit area follows K0 / (2 pi L^2), the mean is (pi/2) L.
 *  (3) On an icosphere of Europa's radius, single sources through computeTransportProduct,
 *      FixedKernelTransportOperator and the four matrix builders: mean and rms hop of the
 *      deposited mass against the same kernel integrated on the sphere (the flat kernel at
 *      the great-circle distance), within 3%. A kernel weighted by the hop-length density
 *      instead of the area density moves the mean hop by about +50%. The shell builders
 *      are checked with their ring-density correction off (EXO_DISABLE_RING_CORR=1).
 *  (4) Mass conservation: every column of each matrix sums to 1 - f_esc, and each single
 *      source of the product and of the operator deposits its emission less the escape.
 * The program exits with 0 when every check passes and with 1 otherwise.
 *
 * Usage: test_hop_kernel [ico_levels=4] [T_K=120]
 */

#include "exosphere_physics.h"
#include "../mesh/mesh_utils.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace exo = ptm::exosphere;

static int g_fail = 0, g_total = 0;

static void check(bool ok, const std::string& name, double value, double limit) {
    ++g_total;
    if (!ok) ++g_fail;
    std::printf("[%s] %-78s value % .4e  limit %.1e\n", ok ? "PASS" : "FAIL", name.c_str(), value, limit);
    std::fflush(stdout);
}

/// Icosphere of `levels` subdivisions with vertices on a sphere of the given radius [m].
static ptm::Mesh make_icosphere(int levels, double radius) {
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    std::vector<std::array<double, 3>> v = {
        {-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
        {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    std::vector<std::array<int, 3>> f = {
        {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
        {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8},
        {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
    auto unit = [](std::array<double, 3> a) {
        const double r = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        return std::array<double, 3>{a[0] / r, a[1] / r, a[2] / r};
    };
    for (auto& p : v) p = unit(p);
    for (int l = 0; l < levels; ++l) {
        std::map<std::pair<int, int>, int> cache;
        auto mid = [&](int a, int b) {
            const auto key = std::make_pair(std::min(a, b), std::max(a, b));
            auto it = cache.find(key);
            if (it != cache.end()) return it->second;
            v.push_back(unit({v[a][0] + v[b][0], v[a][1] + v[b][1], v[a][2] + v[b][2]}));
            return cache[key] = static_cast<int>(v.size()) - 1;
        };
        std::vector<std::array<int, 3>> nf;
        for (const auto& tri : f) {
            const int ab = mid(tri[0], tri[1]), bc = mid(tri[1], tri[2]), ca = mid(tri[2], tri[0]);
            nf.push_back({tri[0], ab, ca});
            nf.push_back({tri[1], bc, ab});
            nf.push_back({tri[2], ca, bc});
            nf.push_back({ab, bc, ca});
        }
        f = std::move(nf);
    }
    ptm::Mesh m;
    for (auto& p : v) m.vertices.push_back({p[0] * radius, p[1] * radius, p[2] * radius});
    m.faces = f;
    return m;
}

/// Facet centers projected to the sphere of radius R, flat facet areas, unit vectors.
struct Geo {
    std::vector<std::array<double, 3>> centers;
    std::vector<double> areas;
    std::vector<std::array<double, 3>> unit;
};

static Geo geometry(const ptm::Mesh& m, double R) {
    Geo g;
    for (const auto& tri : m.faces) {
        const auto& a = m.vertices[tri[0]];
        const auto& b = m.vertices[tri[1]];
        const auto& c = m.vertices[tri[2]];
        std::array<double, 3> ctr{(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3, (a[2] + b[2] + c[2]) / 3};
        const double r = std::sqrt(ctr[0] * ctr[0] + ctr[1] * ctr[1] + ctr[2] * ctr[2]);
        g.unit.push_back({ctr[0] / r, ctr[1] / r, ctr[2] / r});
        for (int d = 0; d < 3; ++d) ctr[d] *= R / r;
        g.centers.push_back(ctr);
        const double e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        const double e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const double cx = e1[1] * e2[2] - e1[2] * e2[1];
        const double cy = e1[2] * e2[0] - e1[0] * e2[2];
        const double cz = e1[0] * e2[1] - e1[1] * e2[0];
        g.areas.push_back(0.5 * std::sqrt(cx * cx + cy * cy + cz * cz));
    }
    return g;
}

/// Mean and rms great-circle distance of a deposited field from source i [m].
struct HopMoments { double mean = 0.0, rms = 0.0, mass = 0.0; };

static HopMoments hop_moments(const Geo& g, double R, size_t i, const std::function<double(size_t)>& dep, size_t n) {
    HopMoments h;
    double w1 = 0.0, w2 = 0.0;
    const auto& u = g.unit[i];
    for (size_t j = 0; j < n; ++j) {
        const double w = dep(j);
        if (w == 0.0) continue;
        const auto& v = g.unit[j];
        const double cx = u[1] * v[2] - u[2] * v[1], cy = u[2] * v[0] - u[0] * v[2], cz = u[0] * v[1] - u[1] * v[0];
        const double d = R * std::atan2(std::sqrt(cx * cx + cy * cy + cz * cz), u[0] * v[0] + u[1] * v[1] + u[2] * v[2]);
        h.mass += w;
        w1 += w * d;
        w2 += w * d * d;
    }
    h.mean = w1 / h.mass;
    h.rms = std::sqrt(w2 / h.mass);
    return h;
}

/// Same moments for the area density K0(R theta / L) on the sphere, area element 2 pi R^2 sin(theta).
static HopMoments sphere_moments(double L, double R, double xi_max) {
    const int N = 2000000;
    const double thmax = std::min(M_PI, xi_max * L / R);
    double w0 = 0.0, w1 = 0.0, w2 = 0.0;
    for (int k = 0; k < N; ++k) {
        const double th = (k + 0.5) * thmax / N;
        const double w = exo::besselK0(R * th / L) * std::sin(th);
        w0 += w;
        w1 += w * R * th;
        w2 += w * R * th * R * th;
    }
    return {w1 / w0, std::sqrt(w2 / w0), 1.0};
}

/// Uniform deviate in (0, 1) from 53 bits of a 64-bit generator (same on every platform).
static double uniform01(uint64_t& state) {
    // splitmix64
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (static_cast<double>(z >> 11) + 0.5) * 0x1.0p-53;
}

int main(int argc, char** argv) {
    const int levels = (argc > 1) ? std::atoi(argv[1]) : 4;
    const double T = (argc > 2) ? std::atof(argv[2]) : 120.0;
    const double R = exo::constants::EUROPA_RADIUS;
    const double g = exo::constants::EUROPA_GRAVITY;
    const double s2 = exo::constants::BOLTZMANN_K * T / exo::constants::WATER_MOLECULAR_MASS;
    const double L = 2.0 * s2 / g;
    std::printf("T = %.1f K: hop scale L = 2 k T / (m g) = %.3f km\n", T, L / 1e3);

    // ---- (1) Closed forms ----
    std::printf("\n(1) closed forms\n");
    {
        // K1 from scipy.special.k1
        const double xs[] = {0.1, 0.5, 1.0, 2.0, 5.0, 10.0};
        const double ref[] = {9.853844780870606, 1.656441120003301, 0.6019072301972346,
                              0.1398658818165224, 0.004044613445452164, 1.864877345382558e-05};
        double worst = 0.0;
        for (int k = 0; k < 6; ++k) worst = std::max(worst, std::abs(exo::besselK1(xs[k]) / ref[k] - 1.0));
        check(worst < 3e-7, "besselK1 at 0.1-10 vs reference, max relative error", worst, 3e-7);
        const double jump = std::abs(exo::besselK1(std::nextafter(2.0, 3.0)) / exo::besselK1(2.0) - 1.0);
        check(jump < 3e-7, "besselK1 relative jump at the branch switch x = 2", jump, 3e-7);
    }
    {
        // Moments of the ring density 2 pi d n(d) over the plane, midpoint rule in x = d / L on [0, 50]
        const int N = 2000000;
        const double h = 50.0 / N;
        double m0 = 0.0, m1 = 0.0, m2 = 0.0;
        for (int k = 0; k < N; ++k) {
            const double d = (k + 0.5) * h * L;
            const double ring = 2.0 * M_PI * d * exo::hopAreaDensity(d, s2, g) * h * L;
            m0 += ring;
            m1 += ring * d;
            m2 += ring * d * d;
        }
        check(std::abs(m0 - 1.0) < 1e-6, "hopAreaDensity: integral over the plane - 1", m0 - 1.0, 1e-6);
        check(std::abs(m1 / m0 / (0.5 * M_PI * L) - 1.0) < 1e-6, "hopAreaDensity: mean hop / ((pi/2) L) - 1",
              m1 / m0 / (0.5 * M_PI * L) - 1.0, 1e-6);
        check(std::abs(std::sqrt(m2 / m0) / (2.0 * L) - 1.0) < 1e-6, "hopAreaDensity: rms hop / (2 L) - 1",
              std::sqrt(m2 / m0) / (2.0 * L) - 1.0, 1e-6);
        // Closed form at a few distances, and 2 pi d n(d) = hop-length density
        exo::BallisticTransport tr;
        double worst_cf = 0.0, worst_ring = 0.0;
        for (double x : {0.01, 0.3, 1.0, 2.5, 7.0}) {
            const double d = x * L;
            const double n = exo::hopAreaDensity(d, s2, g);
            worst_cf = std::max(worst_cf, std::abs(n / (exo::besselK0(x) / (2.0 * M_PI * L * L)) - 1.0));
            worst_ring = std::max(worst_ring, std::abs(2.0 * M_PI * d * n / tr.transportProbabilityDensity(d, T) - 1.0));
        }
        check(worst_cf < 1e-12, "hopAreaDensity vs K0(d/L)/(2 pi L^2), max relative difference", worst_cf, 1e-12);
        check(worst_ring < 1e-12, "2 pi d hopAreaDensity vs transportProbabilityDensity, max relative", worst_ring, 1e-12);
    }
    {
        // Self share of a disk of radius r = x L against the midpoint quadrature of x K0(x) on [0, x]
        double worst = 0.0;
        for (double X : {0.05, 0.2, 0.5, 1.0, 3.0}) {
            const double area = M_PI * (X * L) * (X * L);  // small-angle disk, theta_cap = X L / R
            const int N = 400000;
            double q = 0.0;
            for (int k = 0; k < N; ++k) {
                const double x = (k + 0.5) * X / N;
                q += x * exo::besselK0(x) * X / N;
            }
            worst = std::max(worst, std::abs(exo::hopSelfFraction(area, s2, g, R) / q - 1.0));
        }
        check(worst < 1e-6, "hopSelfFraction vs quadrature of x K0(x) over the disk, max relative", worst, 1e-6);
    }

    // ---- (2) Monte Carlo of the launch law ----
    std::printf("\n(2) Monte Carlo of the launch law\n");
    {
        // Speed: w = v^2 / (2 sigma^2) has density w e^-w (flux-weighted Maxwellian).
        // Direction: sin^2(theta) is uniform on (0, 1) (cosine law). Flat range x = w sin(2 theta).
        const int N = 2000000;
        uint64_t state = 12345;
        const double dx = 0.05;
        const int nb = 160;  // ring histogram on [0, 8]
        std::vector<double> hist(nb, 0.0);
        const double ann[6][2] = {{0.02, 0.05}, {0.1, 0.15}, {0.5, 0.6}, {1.0, 1.2}, {2.0, 2.3}, {4.0, 4.5}};
        double ann_count[6] = {0, 0, 0, 0, 0, 0};
        double s1 = 0.0, s2x = 0.0;
        for (int k = 0; k < N; ++k) {
            const double w = -std::log(uniform01(state) * uniform01(state));
            const double q = uniform01(state);
            const double x = w * 2.0 * std::sqrt(q * (1.0 - q));
            s1 += x;
            s2x += x * x;
            const int b = static_cast<int>(x / dx);
            if (b < nb) hist[b] += 1.0;
            for (int a = 0; a < 6; ++a)
                if (x >= ann[a][0] && x < ann[a][1]) ann_count[a] += 1.0;
        }
        const double mean = s1 / N;
        const double se = std::sqrt((s2x / N - mean * mean) / N);
        check(std::abs(mean - 0.5 * M_PI) < 5.0 * se, "MC mean range / L - pi/2 (limit 5 standard errors)",
              mean - 0.5 * M_PI, 5.0 * se);
        double worst_h = 0.0;
        for (int b = 0; b < nb; ++b) {
            const double xc = (b + 0.5) * dx;
            worst_h = std::max(worst_h, std::abs(hist[b] / (N * dx) - xc * exo::besselK0(xc)));
        }
        check(worst_h < 0.01, "MC range histogram vs x K0(x), max absolute difference", worst_h, 0.01);
        double worst_a = 0.0;
        for (int a = 0; a < 6; ++a) {
            const double lo = ann[a][0], hi = ann[a][1];
            const int M = 20000;
            double ring = 0.0;  // integral of K0(x)/(2 pi) 2 pi x dx over the annulus
            for (int k = 0; k < M; ++k) {
                const double x = lo + (k + 0.5) * (hi - lo) / M;
                ring += x * exo::besselK0(x) * (hi - lo) / M;
            }
            const double mc = ann_count[a] / N;
            worst_a = std::max(worst_a, std::abs(mc / ring - 1.0));
            std::printf("      annulus %.2f-%.2f L: MC share / (K0 / 2 pi L^2 integrated) = %.4f\n", lo, hi, mc / ring);
        }
        check(worst_a < 0.04, "MC landing density per unit area vs K0/(2 pi L^2), 6 annuli, max relative", worst_a, 0.04);
    }

    // ---- (3) and (4) Transport paths on an icosphere ----
    const Geo geo = geometry(make_icosphere(levels, R), R);
    const size_t n = geo.centers.size();
    double atot = 0.0;
    for (double a : geo.areas) atot += a;
    const double h = std::sqrt(atot / n);
    std::printf("\n(3) transport paths: ico%d, %zu faces, sqrt(mean area) %.1f km, L / h = %.2f, %d threads\n",
                levels, n, h / 1e3, L / h, omp_get_max_threads());
    const HopMoments ref = sphere_moments(L, R, 15.0);
    std::printf("      area density on the sphere: mean hop %.2f km, rms %.2f km (flat: %.2f, %.2f)\n",
                ref.mean / 1e3, ref.rms / 1e3, 0.5 * M_PI * L / 1e3, 2.0 * L / 1e3);

    const double tol = 0.03;
    const std::vector<double> temps(n, T);
    const int NS = 12;
    auto source = [&](int s) { return (static_cast<size_t>(s) * 7919u * 13u + 17u) % n; };
    auto report = [&](const std::string& path, double mean, double rms) {
        std::printf("      %-34s mean hop %8.2f km, rms %8.2f km\n", path.c_str(), mean / 1e3, rms / 1e3);
        check(std::abs(mean / ref.mean - 1.0) < tol, path + ": mean hop / sphere integral - 1", mean / ref.mean - 1.0, tol);
        check(std::abs(rms / ref.rms - 1.0) < tol, path + ": rms hop / sphere integral - 1", rms / ref.rms - 1.0, tol);
    };

    exo::BallisticTransport tr;
    {
        // Matrix-free product, raw sums of single unit sources
        std::vector<double> e(n, 0.0), dep;
        double mean = 0.0, rms2 = 0.0, cons = 0.0;
        for (int s = 0; s < NS; ++s) {
            const size_t i = source(s);
            std::fill(e.begin(), e.end(), 0.0);
            e[i] = 1.0;
            exo::TransportCallOptions opt;
            opt.raw = true;
            exo::TransportTotals tt;
            tr.computeTransportProduct(geo.centers, geo.areas, temps, e, dep, 1e-10, opt, &tt);
            const HopMoments m = hop_moments(geo, R, i, [&](size_t j) { return dep[j]; }, n);
            mean += m.mean / NS;
            rms2 += m.rms * m.rms / NS;
            cons = std::max(cons, std::abs((tt.deposited + tt.jeans_escaped) / tt.source - 1.0));
        }
        report("computeTransportProduct", mean, std::sqrt(rms2));
        check(cons < 1e-12, "computeTransportProduct: (deposited + escaped) / emitted - 1, single sources", cons, 1e-12);
    }
    {
        // Fixed-temperature operator (sputter channel)
        exo::FixedKernelTransportOperator op;
        op.build(geo.centers, geo.areas, T, true, R, 1e-10);
        std::vector<double> e(n, 0.0), raw;
        double mean = 0.0, rms2 = 0.0, cons = 0.0;
        for (int s = 0; s < NS; ++s) {
            const size_t i = source(s);
            std::fill(e.begin(), e.end(), 0.0);
            e[i] = 1.0;
            exo::TransportTotals tt;
            op.applyRaw(e, nullptr, raw, &tt);
            const HopMoments m = hop_moments(geo, R, i, [&](size_t j) { return raw[j]; }, n);
            mean += m.mean / NS;
            rms2 += m.rms * m.rms / NS;
            cons = std::max(cons, std::abs((tt.deposited + tt.jeans_escaped) / tt.source - 1.0));
        }
        report("FixedKernelTransportOperator", mean, std::sqrt(rms2));
        check(cons < 1e-12, "FixedKernelTransportOperator: (deposited + escaped) / emitted - 1", cons, 1e-12);
    }

    // Matrix builders: column moments of single sources and column sums of every source
    const double vth = std::sqrt(2.0 * s2);
    const double ratio = exo::constants::EUROPA_ESCAPE_VELOCITY / vth;
    const double f_esc = (ratio < 5.0) ? std::exp(-ratio * ratio) * (1.0 + ratio * ratio) / (2.0 * ratio * ratio) : 0.0;
    auto check_matrix = [&](const std::string& path, const Eigen::SparseMatrix<double>& M, double cons_tol) {
        double mean = 0.0, rms2 = 0.0;
        for (int s = 0; s < NS; ++s) {
            const size_t i = source(s);
            std::vector<double> col(n, 0.0);
            for (Eigen::SparseMatrix<double>::InnerIterator it(M, static_cast<int>(i)); it; ++it) col[it.row()] = it.value();
            const HopMoments m = hop_moments(geo, R, i, [&](size_t j) { return col[j]; }, n);
            mean += m.mean / NS;
            rms2 += m.rms * m.rms / NS;
        }
        report(path, mean, std::sqrt(rms2));
        double worst = 0.0;
        for (int k = 0; k < M.outerSize(); ++k) {
            double sum = 0.0;
            for (Eigen::SparseMatrix<double>::InnerIterator it(M, k); it; ++it) sum += it.value();
            worst = std::max(worst, std::abs(sum - (1.0 - f_esc)));
        }
        check(worst < cons_tol, path + ": max |column sum - (1 - f_esc)|", worst, cons_tol);
    };
    // The shell builders' ring-density correction rescales whole angular shells and
    // shortens the hops on coarse meshes. The kernel is checked with it off, the
    // column sums with it on.
    for (const bool ring_corr : {false, true}) {
        if (ring_corr) unsetenv("EXO_DISABLE_RING_CORR");
        else setenv("EXO_DISABLE_RING_CORR", "1", 1);
        const std::string tag = ring_corr ? " (ring correction)" : "";
        auto run = [&](const std::string& path, const Eigen::SparseMatrix<double>& M) {
            if (ring_corr) {
                double worst = 0.0;
                for (int k = 0; k < M.outerSize(); ++k) {
                    double sum = 0.0;
                    for (Eigen::SparseMatrix<double>::InnerIterator it(M, k); it; ++it) sum += it.value();
                    worst = std::max(worst, std::abs(sum - (1.0 - f_esc)));
                }
                const size_t i = source(0);
                std::vector<double> col(n, 0.0);
                for (Eigen::SparseMatrix<double>::InnerIterator it(M, static_cast<int>(i)); it; ++it) col[it.row()] = it.value();
                const HopMoments m = hop_moments(geo, R, i, [&](size_t j) { return col[j]; }, n);
                std::printf("      %-34s mean hop %8.2f km (reported, not checked)\n", (path + tag).c_str(), m.mean / 1e3);
                check(worst < 1e-12, path + tag + ": max |column sum - (1 - f_esc)|", worst, 1e-12);
            } else {
                check_matrix(path, M, 1e-12);
            }
        };
        run("buildTransportMatrix", tr.buildTransportMatrix(geo.centers, geo.areas, temps));
        run("buildTransportMatrixCached", tr.buildTransportMatrixCached(geo.centers, geo.areas, temps));
        run("buildTransportMatrixIndexed", tr.buildTransportMatrixIndexed(geo.centers, geo.areas, temps));
    }
    {
        // Columns exact without the Sinkhorn area-bias step, which rescales in float32
        exo::BallisticTransport trs;
        trs.setSkipSinkhorn(true);
        check_matrix("buildTransportMatrixSmooth", trs.buildTransportMatrixSmooth(geo.centers, geo.areas, temps), 1e-12);
    }

    std::printf("\n%d/%d checks passed\n", g_total - g_fail, g_total);
    return g_fail == 0 ? 0 : 1;
}
