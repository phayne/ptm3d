/**
 * @file test_lateral_conduction.cpp
 * @brief Unit tests of the face adjacency and the single-layer lateral conduction step.
 *
 * Small planar triangle meshes, one thread. The program exits 0 only if every check passes.
 * Adjacency edge counts are checked on a closed tetrahedron, an open strip, a non-manifold fan
 * and a pair with one face excluded. The two slots of every edge must hold equal conductance
 * (compared with ==). Every step must close energy, |sum_i C_i dT_i| <= 1e-12 sum_i |C_i dT_i|,
 * and over 20 steps sum_i C_i T_i must change by at most 1e-12 of itself, since the open
 * boundary is adiabatic. Backward Euler must create no new extremum (1e-6 K slack), and a capped
 * solve must be reported and leave T unchanged. A backward-Euler step must satisfy
 * (C + dt L) T_new = C T_old to a relative residual of 1e-10. The free-decay rate of
 * cos(pi y/H) on the finest mesh must be within 1% of kappa q^2, and an erf step along a strip
 * within 1% of the 20 K jump. Edge activation must be symmetric and select the edges of the cold
 * facet only, and D*(110 K) must be within 0.2 mm of 6.5 mm. The time error at large steps and
 * the spatial convergence on skewed meshes are printed, not checked.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "mesh/lateral_adjacency.h"
#include "thermal/lateral_conduction.h"

using namespace ptm::lateral;

static int g_fail = 0;                            // number of failed checks
static double g_last_be_residual = 0.0;           // residual of the first step of the last backward-Euler decay run
static Scheme g_scheme = Scheme::BackwardEuler;   // scheme used by decayRate()
#define CHECK(cond, ...) do { if (!(cond)) { std::printf("  FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

/// Triangle mesh: v holds x, y, z per vertex [m], f holds three vertex indices per face.
struct Mesh { std::vector<double> v; std::vector<int64_t> f; };

/**
 * @brief Equilateral triangular lattice in the plane z = 0.
 *
 * nrows rows of height a sqrt(3)/2 and ncols + 1 lattice points per row, 2 ncols faces per row.
 * The bottom and top boundaries (y = 0 and y = nrows a sqrt(3)/2) are straight, the left and
 * right ones zig-zag. With jitter > 0 the interior points move by up to jitter a in x and
 * jitter a sqrt(3)/2 in y (x only on the top and bottom rows). The first and last columns do
 * not move, so makePeriodicX() can link them.
 *
 * @param nrows   Number of rows
 * @param ncols   Cells per row (ncols + 1 points)
 * @param a       Edge length [m]
 * @param jitter  Largest point displacement as a fraction of a
 * @param seed    Seed of the displacement generator
 * @return The mesh.
 */
static Mesh lattice(int nrows, int ncols, double a, double jitter = 0.0, unsigned seed = 1) {
    Mesh m;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    const double hy = a * std::sqrt(3.0) / 2.0;
    for (int r = 0; r <= nrows; ++r)
        for (int c = 0; c <= ncols; ++c) {
            double x = c * a + ((r % 2) ? 0.5 * a : 0.0), y = r * hy;
            const bool edge_row = (r == 0 || r == nrows);
            if (jitter > 0.0 && c != 0 && c != ncols) {  // keep top and bottom straight and the seam columns fixed
                x += jitter * a * U(rng);
                if (!edge_row) y += jitter * hy * U(rng);
            }
            m.v.insert(m.v.end(), {x, y, 0.0});
        }
    auto id = [&](int r, int c) { return static_cast<int64_t>(r) * (ncols + 1) + c; };
    for (int r = 0; r < nrows; ++r)
        for (int c = 0; c < ncols; ++c) {
            if (r % 2 == 0) {
                m.f.insert(m.f.end(), {id(r, c), id(r, c + 1), id(r + 1, c)});
                m.f.insert(m.f.end(), {id(r, c + 1), id(r + 1, c + 1), id(r + 1, c)});
            } else {
                m.f.insert(m.f.end(), {id(r, c), id(r + 1, c + 1), id(r + 1, c)});
                m.f.insert(m.f.end(), {id(r, c), id(r, c + 1), id(r + 1, c + 1)});
            }
        }
    return m;
}

/**
 * @brief Make the lattice periodic in x by coupling its left and right boundary edges.
 *
 * The edge at c = 0 of each row is linked to the edge at c = ncols, so the period is ncols a and
 * only the straight top and bottom boundaries stay adiabatic. d_half keeps each face's own
 * centroid-to-midpoint distance, which is the right value on both sides of the seam. An
 * unmatched row counts as a failure.
 *
 * @param m             Lattice from lattice()
 * @param nrows, ncols  Its size
 * @param A             Adjacency of m, linked in place
 */
static void makePeriodicX(const Mesh& m, int nrows, int ncols, Adjacency& A) {
    auto rc = [&](int64_t v, int& r, int& c) { r = static_cast<int>(v / (ncols + 1)); c = static_cast<int>(v % (ncols + 1)); };
    std::vector<std::pair<int64_t, int>> left(nrows, {-1, -1}), right(nrows, {-1, -1});
    const int64_t nf = static_cast<int64_t>(m.f.size() / 3);
    for (int64_t f = 0; f < nf; ++f)
        for (int e = 0; e < 3; ++e) {
            if (A.nbr[3 * f + e] >= 0) continue;
            int r0, c0, r1, c1;
            rc(m.f[3 * f + e], r0, c0); rc(m.f[3 * f + (e + 1) % 3], r1, c1);
            if (r0 == r1) continue;                       // top or bottom boundary edge
            const int r = std::min(r0, r1);
            if (c0 == 0 && c1 == 0) left[r] = {f, e};
            if (c0 == ncols && c1 == ncols) right[r] = {f, e};
        }
    for (int r = 0; r < nrows; ++r) {
        const auto L = left[r], R = right[r];
        if (L.first < 0 || R.first < 0) { std::printf("  makePeriodicX: row %d unmatched\n", r); ++g_fail; continue; }
        A.nbr[3 * L.first + L.second] = static_cast<int32_t>(R.first);
        A.nbr[3 * R.first + R.second] = static_cast<int32_t>(L.first);
        A.nbr_slot[3 * L.first + L.second] = static_cast<int8_t>(R.second);
        A.nbr_slot[3 * R.first + R.second] = static_cast<int8_t>(L.second);
        A.n_boundary_edges -= 2; A.n_interior_edges += 1;
    }
}

/// Relative residual of the backward-Euler equations for one step,
/// ||(C + dt L) T_new - C T_old||_2 / ||C T_old||_2, evaluated directly from G.
static double beResidual(const Adjacency& A, const std::vector<double>& G, const std::vector<double>& C,
                         const std::vector<double>& Told, const std::vector<double>& Tnew, double dt) {
    double rn = 0.0, bn = 0.0;
    for (size_t i = 0; i < Told.size(); ++i) {
        double ax = C[i] * Tnew[i];
        for (int e = 0; e < 3; ++e) {
            const int32_t j = A.nbr[3 * i + e];
            if (j >= 0 && G[3 * i + e] != 0.0) ax += dt * G[3 * i + e] * (Tnew[i] - Tnew[j]);
        }
        const double r = ax - C[i] * Told[i];
        rn += r * r; bn += C[i] * Told[i] * C[i] * Told[i];
    }
    return std::sqrt(rn / bn);
}

/// y coordinate of each face centroid [m].
static std::vector<double> centroidY(const Mesh& m) {
    const size_t nf = m.f.size() / 3;
    std::vector<double> y(nf);
    for (size_t i = 0; i < nf; ++i)
        y[i] = (m.v[3 * m.f[3 * i] + 1] + m.v[3 * m.f[3 * i + 1] + 1] + m.v[3 * m.f[3 * i + 2] + 1]) / 3.0;
    return y;
}

/// Edge counts of the adjacency on four small meshes, including the excluded-neighbor case.
static void testAdjacency() {
    std::printf("A1 adjacency counts\n");
    {   // closed tetrahedron: 4 faces, 6 interior edges, no boundary
        Mesh t{{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}, {0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2}};
        Adjacency A = build(t.v, t.f, {});
        std::printf("  tetra: %s\n", A.summary().c_str());
        CHECK(A.n_interior_edges == 6 && A.n_boundary_edges == 0, "tetrahedron counts");
    }
    {   // 2 x 3 lattice strip: boundary edges = 2 ncols + 2 nrows for this lattice
        Mesh s = lattice(2, 3, 1.0);
        Adjacency A = build(s.v, s.f, {});
        std::printf("  strip: %s\n", A.summary().c_str());
        const int64_t nf = static_cast<int64_t>(s.f.size() / 3);
        CHECK(2 * A.n_interior_edges + A.n_boundary_edges == 3 * nf, "edge-slot bookkeeping");
        CHECK(A.n_boundary_edges == 2 * 3 + 2 * 2, "strip boundary edges = %lld", (long long)A.n_boundary_edges);
    }
    {   // non-manifold fan: three triangles on edge (0,1)
        Mesh n{{0, 0, 0, 1, 0, 0, 0.5, 1, 0, 0.5, -1, 0, 0.5, 0, 1}, {0, 1, 2, 1, 0, 3, 0, 1, 4}};
        Adjacency A = build(n.v, n.f, {});
        std::printf("  fan:   %s\n", A.summary().c_str());
        CHECK(A.n_nonmanifold_edges == 1 && A.n_interior_edges == 0, "non-manifold edge couples nobody");
    }
    {   // two faces sharing one edge, the second excluded: the edge is adiabatic
        Mesh s = lattice(1, 1, 1.0);
        Adjacency A = build(s.v, s.f, {1, 0});
        CHECK(A.n_interior_edges == 0 && A.n_excluded_edges == 1, "excluded neighbor is adiabatic and counted");
        CHECK(A.nbr[0] == -1 && A.nbr[1] == -1 && A.nbr[2] == -1, "excluded neighbor not referenced");
    }
}

/// Random face fields: T in [40, 300] K, k in [5e-4, 3e-3] W m^-1 K^-1, rho cp in [2e5, 1.5e6] J m^-3 K^-1.
static void randomFields(size_t nf, unsigned seed, std::vector<double>& T, std::vector<double>& k,
                         std::vector<double>& rc) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> UT(40.0, 300.0), Uk(5e-4, 3e-3), Urc(2e5, 1.5e6);
    T.resize(nf); k.resize(nf); rc.resize(nf);
    for (size_t i = 0; i < nf; ++i) { T[i] = UT(rng); k[i] = Uk(rng); rc[i] = Urc(rng); }
}

/**
 * @brief Conductance symmetry, energy closure and the maximum principle on a skewed mesh.
 *
 * A 24 x 24 lattice with 2.5 mm edges, jitter 0.3, random fields, node thickness 1 mm, and 20
 * steps of 7087 s, run three ways: backward Euler converged, backward Euler capped at 2
 * iterations, and TR-BDF2 converged. Each run must close energy to 1e-12 per step and over the
 * run. The capped run must report the cap and leave T unchanged. The converged backward-Euler
 * run must stay within the initial temperature range (1e-6 K slack), which holds because
 * C + dt L is an M-matrix.
 */
static void testClosureAndMP() {
    std::printf("A2/G13/MP conservation, symmetry, maximum principle (skewed 24x24 lattice, jitter 0.3)\n");
    Mesh m = lattice(24, 24, 2.5e-3, 0.3, 7);
    Adjacency A = build(m.v, m.f, {});
    const size_t nf = m.f.size() / 3;
    std::vector<double> T, k, rc;
    randomFields(nf, 11, T, k, rc);
    std::vector<double> G;
    assembleConductance(A, nullptr, k.data(), 1.0e-3, G);
    int64_t asym = 0;
    for (size_t s = 0; s < 3 * nf; ++s) {
        const int32_t j = A.nbr[s];
        if (j >= 0 && G[s] != G[3 * static_cast<size_t>(j) + A.nbr_slot[s]]) ++asym;
    }
    CHECK(asym == 0, "%lld asymmetric conductance slots", (long long)asym);
    for (int run = 0; run < 3; ++run) {
        const int capped = (run == 1);
        std::vector<double> Tw = T;
        SolverOptions opt;
        opt.scheme = (run == 2) ? Scheme::TRBDF2 : Scheme::BackwardEuler;
        if (capped) opt.max_iter = 2;
        Workspace ws;
        double E0 = 0.0, E1 = 0.0, worst = 0.0;
        for (size_t i = 0; i < nf; ++i) E0 += rc[i] * A.area[i] * 1.0e-3 * Tw[i];
        const double Tmin0 = *std::min_element(Tw.begin(), Tw.end()), Tmax0 = *std::max_element(Tw.begin(), Tw.end());
        double Tmin1 = 1e300, Tmax1 = -1e300;
        bool saw_cap = false;
        for (int step = 0; step < 20; ++step) {
            StepStats st = backwardEulerStep(A, nullptr, Tw.data(), k.data(), rc.data(), 1.0e-3, 7087.0, opt, ws);
            saw_cap = saw_cap || st.capped;
            if (st.capped && step == 0)
                std::printf("    (capped step reports: its=%d residual=%.2e worst_face=%lld Fo_max=%.2f -> cap would be %d)\n",
                            st.iterations, st.rel_residual, (long long)st.worst_face, st.Fo_max, iterationCap(st.Fo_max));
            if (st.sum_abs_Q > 0) worst = std::max(worst, std::fabs(st.sum_Q) / st.sum_abs_Q);
        }
        for (size_t i = 0; i < nf; ++i) {
            E1 += rc[i] * A.area[i] * 1.0e-3 * Tw[i];
            Tmin1 = std::min(Tmin1, Tw[i]); Tmax1 = std::max(Tmax1, Tw[i]);
        }
        std::printf("  %s: max |sum Q|/sum|Q| = %.2e, total energy rel change = %.2e, T range [%.3f, %.3f] -> [%.3f, %.3f]%s\n",
                    capped ? "BE capped (2 its)" : (run == 2 ? "TRBDF2 converged " : "BE converged     "), worst, std::fabs(E1 - E0) / E0, Tmin0, Tmax0, Tmin1, Tmax1,
                    saw_cap ? ", cap reported" : "");
        CHECK(worst <= 1e-12, "energy closure %.2e > 1e-12", worst);
        CHECK(std::fabs(E1 - E0) / E0 <= 1e-12, "total energy drift");
        if (capped) {
            CHECK(saw_cap, "capped solve not reported");
            CHECK(Tw == T, "a capped (unconverged) solve was applied to T");
        }
        else if (run == 0) CHECK(Tmin1 >= Tmin0 - 1e-6 && Tmax1 <= Tmax0 + 1e-6, "maximum principle violated (BE)");
    }
}

/// Amplitude of the cos(q y) component of T: area-weighted projection with the mean removed [K].
static double modeAmp(const std::vector<double>& T, const std::vector<double>& y, const std::vector<double>& area, double q) {
    double num = 0.0, den = 0.0, mean = 0.0, at = 0.0;
    for (size_t i = 0; i < T.size(); ++i) { mean += area[i] * T[i]; at += area[i]; }
    mean /= at;
    for (size_t i = 0; i < T.size(); ++i) {
        const double c = std::cos(q * y[i]);
        num += area[i] * (T[i] - mean) * c;
        den += area[i] * c * c;
    }
    return num / den;
}

/**
 * @brief Decay rate of the mode cos(pi y/H) on a periodic lattice of height H.
 *
 * The lattice has nrows rows and 4 columns. The rate is -ln(A_n/A_0)/(nsteps dt), with A the
 * mode amplitude from modeAmp(). lam_h_out receives the Rayleigh quotient of the mode,
 * lambda_h = (x^T L x)/(x^T C x) [s^-1], an estimate of the semi-discrete decay rate of the mode,
 * exact if x is an eigenvector of the mesh operator. amp_ratio_step receives A_1/A_0 after the
 * first step. In a backward-Euler run the residual of the first step is stored in
 * g_last_be_residual. The scheme is g_scheme.
 *
 * @param nrows           Rows of the lattice
 * @param H               Height of the lattice, half the wavelength of the mode [m]
 * @param kval            Conductivity [W m^-1 K^-1]
 * @param rcval           Volumetric heat capacity [J m^-3 K^-1]
 * @param dt              Step [s]
 * @param nsteps          Number of steps
 * @param lam_h_out       Receives lambda_h [s^-1]
 * @param amp_ratio_step  Receives A_1/A_0
 * @return Decay rate [s^-1].
 */
static double decayRate(int nrows, double H, double kval, double rcval, double dt, int nsteps, double* lam_h_out,
                        double* amp_ratio_step) {
    const double a = H / (nrows * std::sqrt(3.0) / 2.0);
    const int ncols = 4;
    Mesh m = lattice(nrows, ncols, a);
    Adjacency A = build(m.v, m.f, {});
    makePeriodicX(m, nrows, ncols, A);
    const size_t nf = m.f.size() / 3;
    std::vector<double> y = centroidY(m), T(nf), k(nf, kval), rc(nf, rcval);
    const double q = M_PI / H;
    for (size_t i = 0; i < nf; ++i) T[i] = 100.0 + 1.0 * std::cos(q * y[i]);
    // Rayleigh quotient of the mode, lambda_h = (x^T L x)/(x^T C x), from the assembled G
    std::vector<double> G;
    const double hk = 1.0;
    assembleConductance(A, nullptr, k.data(), hk, G);
    double xLx = 0.0, xCx = 0.0;
    for (size_t i = 0; i < nf; ++i) {
        const double xi = std::cos(q * y[i]);
        xCx += rcval * A.area[i] * hk * xi * xi;
        for (int e = 0; e < 3; ++e) {
            const int32_t j = A.nbr[3 * i + e];
            if (j >= 0) xLx += 0.5 * G[3 * i + e] * (xi - std::cos(q * y[j])) * (xi - std::cos(q * y[j]));
        }
    }
    *lam_h_out = xLx / xCx;
    SolverOptions opt;
    opt.scheme = g_scheme;
    opt.rel_tol = 1e-13;
    opt.max_iter = 5000;
    Workspace ws;
    const double A0 = modeAmp(T, y, A.area, q);
    double A1 = A0;
    for (int s = 0; s < nsteps; ++s) {
        const std::vector<double> Told = T;
        backwardEulerStep(A, nullptr, T.data(), k.data(), rc.data(), hk, dt, opt, ws);
        if (s == 0 && g_scheme != Scheme::BackwardEuler) A1 = modeAmp(T, y, A.area, q);
        if (s == 0 && g_scheme == Scheme::BackwardEuler) {
            A1 = modeAmp(T, y, A.area, q);
            std::vector<double> C(nf);
            for (size_t i = 0; i < nf; ++i) C[i] = rcval * A.area[i] * hk;
            g_last_be_residual = beResidual(A, G, C, Told, T, dt);
        }
    }
    const double An = modeAmp(T, y, A.area, q);
    *amp_ratio_step = A1 / A0;
    return -std::log(An / A0) / (nsteps * dt);
}

/**
 * @brief Backward-Euler residual, spatial accuracy and time accuracy of free decay.
 *
 * Properties of cold regolith (k = 1e-3 W m^-1 K^-1, rho cp = 6.6e5 J m^-3 K^-1) and a mode of
 * half-wavelength H = 1 cm. Three meshes with lambda dt = 1e-3: the first-step residual must be
 * <= 1e-10, and on the finest mesh (16 rows) |rate/(kappa q^2) - 1| <= 0.01. The time error at
 * dt = 7087 s and dt/4, relative to lambda_h of the finest mesh, and the largest lambda dt
 * at which each scheme stays within 1% are printed for backward Euler and TR-BDF2, not checked.
 */
static void testG10() {
    const double kval = 1.0e-3, rcval = 1100.0 * 600.0, H = 0.01;
    const double kappa = kval / rcval, q = M_PI / H, lam = kappa * q * q;
    std::printf("EIG/G10 free decay of cos(pi y/H), H = 1 cm, kappa = %.3e m^2/s, analytic rate kappa q^2 = %.4e /s\n",
                kappa, lam);
    // Spatial error: lambda dt = 1e-3, edge a = 2.89, 1.44 and 0.72 mm
    for (int nrows : {4, 8, 16}) {
        double lam_h, r1;
        const double dt = 1e-3 / lam;
        const double rate = decayRate(nrows, H, kval, rcval, dt, 400, &lam_h, &r1);
        const double be_pred = 1.0 / (1.0 + lam_h * dt);
        const double rel = rate / lam - 1.0;
        std::printf("  G10s rows=%2d edge=%.3f mm: rate/analytic - 1 = %+.4f%%, discrete eigen/analytic - 1 = %+.4f%%, "
                    "step amp %.10f vs 1/(1+lambda_h dt) %.10f; BE residual of step 1 = %.1e\n",
                    nrows, 1e3 * H / (nrows * std::sqrt(3.0) / 2.0), 100 * rel, 100 * (lam_h / lam - 1.0), r1, be_pred,
                    g_last_be_residual);
        CHECK(g_last_be_residual <= 1e-10, "EIG: step does not satisfy the BE equations (%.1e)", g_last_be_residual);
        if (nrows == 16) CHECK(std::fabs(rel) <= 0.01, "G10s finest refinement %.3f%% > 1%%", 100 * rel);
    }
    // Time error: dt = 7087 s and dt/4 on the finest mesh, both schemes. The reference is the
    // semi-discrete rate lambda_h of the same mesh, so the spatial error largely drops out.
    for (Scheme sc : {Scheme::BackwardEuler, Scheme::TRBDF2}) {
        g_scheme = sc;
        for (double dt : {7087.0, 7087.0 / 4.0}) {
            double lam_h, r1;
            const int nsteps = std::max(1, static_cast<int>(std::lround(4.0 * 7087.0 / dt)));
            const double rate = decayRate(16, H, kval, rcval, dt, nsteps, &lam_h, &r1);
            const double rel = rate / lam_h - 1.0;
            std::printf("  G10t %-6s dt=%7.1f s (lambda dt = %.3f): rate/semi-discrete - 1 = %+.2f%%  [bar 1%%: %s]\n",
                        sc == Scheme::BackwardEuler ? "BE" : "TRBDF2", dt, lam_h * dt, 100 * rel,
                        std::fabs(rel) <= 0.01 ? "pass" : "FAIL");
        }
        // Largest lambda dt, on a ladder of factors 1.25 from 1e-3, with the rate within 1% after 4 steps
        double ld_ok = 0.0;
        for (double ld = 1e-3; ld <= 4.0; ld *= 1.25) {
            double lam_h, r1;
            const double dt = ld / lam;
            const double rate = decayRate(16, H, kval, rcval, dt, 4, &lam_h, &r1);
            if (std::fabs(rate / lam_h - 1.0) <= 0.01) ld_ok = lam_h * dt; else break;
        }
        std::printf("  G10t %-6s: free-decay rate within 1%% up to lambda dt = %.3f\n",
                    sc == Scheme::BackwardEuler ? "BE" : "TRBDF2", ld_ok);
    }
    g_scheme = Scheme::BackwardEuler;
}

/**
 * @brief Relative error of the decay rate of cos(pi y/H) against kappa q^2 on a periodic lattice.
 *
 * TR-BDF2 at lambda dt = 1e-3 for 300 steps, so the time error is negligible and the result is
 * the spatial error. On a jittered lattice it includes the error of the two-point flux where the
 * line between centroids is not normal to the shared edge.
 *
 * @param nrows, ncols     Lattice size
 * @param jitter           Point displacement as a fraction of the edge
 * @param H, kval, rcval   As in decayRate()
 * @param seed             Seed of the displacement generator
 * @return rate/(kappa q^2) - 1.
 */
static double spatialRate(int nrows, int ncols, double jitter, double H, double kval, double rcval, unsigned seed) {
    const double a = H / (nrows * std::sqrt(3.0) / 2.0);
    Mesh m = lattice(nrows, ncols, a, jitter, seed);
    Adjacency A = build(m.v, m.f, {});
    makePeriodicX(m, nrows, ncols, A);
    const size_t nf = m.f.size() / 3;
    std::vector<double> y = centroidY(m), T(nf), k(nf, kval), rc(nf, rcval);
    const double q = M_PI / H, lam = kval / rcval * q * q, dt = 1e-3 / lam;
    for (size_t i = 0; i < nf; ++i) T[i] = 100.0 + std::cos(q * y[i]);
    SolverOptions opt; opt.scheme = Scheme::TRBDF2; opt.rel_tol = 1e-13; opt.max_iter = 5000;
    Workspace ws;
    const double A0 = modeAmp(T, y, A.area, q);
    const int n = 300;
    for (int s2 = 0; s2 < n; ++s2) backwardEulerStep(A, nullptr, T.data(), k.data(), rc.data(), 1.0, dt, opt, ws);
    return -std::log(modeAmp(T, y, A.area, q) / A0) / (n * dt) / lam - 1.0;
}

/// Spatial convergence of the decay rate on regular and jittered (0.2) lattices of 4 to 32 rows,
/// with the observed order. Printed only.
static void testG2() {
    const double kval = 1.0e-3, rcval = 1100.0 * 600.0, H = 0.01;
    std::printf("G2 spatial convergence, cos(pi y/H), H = 1 cm (report only; v1 does not block)\n");
    for (double jit : {0.0, 0.2}) {
        double prev = 0.0;
        for (int nrows : {4, 8, 16, 32}) {
            const int ncols = std::max(4, nrows / 2);
            const double e = spatialRate(nrows, ncols, jit, H, kval, rcval, 5);
            const double edge = 1e3 * H / (nrows * std::sqrt(3.0) / 2.0);
            if (prev != 0.0)
                std::printf("  jitter %.1f edge %.3f mm: rate error %+.4f%%  (observed order %.2f)\n", jit, edge, 100 * e,
                            std::log(std::fabs(prev / e)) / std::log(2.0));
            else
                std::printf("  jitter %.1f edge %.3f mm: rate error %+.4f%%\n", jit, edge, 100 * e);
            prev = e;
        }
    }
}

/**
 * @brief Diffusion of a temperature step along a 4 cm strip against the erf solution.
 *
 * T = 90 K below y0 = 2 cm and 110 K above. After t = w^2/kappa with w = 2.5 mm (40 TR-BDF2
 * steps) the profile is compared with T_an = 100 + 10 erf((y - y0)/(2 sqrt(kappa t))) on the faces
 * with |y - y0| <= 2 sqrt(kappa t) = 5 mm. Passes if max |T - T_an| / 20 K <= 0.01.
 */
static void testG3() {
    const double kval = 1.0e-3, rcval = 1100.0 * 600.0, kappa = kval / rcval;
    const double w = 2.5e-3, t_end = w * w / kappa, L = 0.04, y0 = 0.02;
    const int nrows = 320, ncols = 4;
    const double a = L / (nrows * std::sqrt(3.0) / 2.0);
    Mesh m = lattice(nrows, ncols, a);
    Adjacency A = build(m.v, m.f, {});
    makePeriodicX(m, nrows, ncols, A);
    const size_t nf = m.f.size() / 3;
    std::vector<double> y = centroidY(m), T(nf), k(nf, kval), rc(nf, rcval);
    for (size_t i = 0; i < nf; ++i) T[i] = (y[i] < y0) ? 90.0 : 110.0;
    SolverOptions opt; opt.scheme = Scheme::TRBDF2; opt.rel_tol = 1e-12;
    Workspace ws;
    const int n = 40;
    for (int s2 = 0; s2 < n; ++s2) backwardEulerStep(A, nullptr, T.data(), k.data(), rc.data(), 1.0, t_end / n, opt, ws);
    const double Ld = 2.0 * std::sqrt(kappa * t_end);
    double worst = 0.0;
    int nb = 0;
    for (size_t i = 0; i < nf; ++i) {
        if (std::fabs(y[i] - y0) > Ld) continue;
        const double Tan = 100.0 + 10.0 * std::erf((y[i] - y0) / Ld);
        worst = std::max(worst, std::fabs(T[i] - Tan) / 20.0);
        ++nb;
    }
    std::printf("G3 erf strip: edge %.3f mm, t = %.0f s (one diffusion time of w = 2.5 mm), %d faces in the transition: "
                "max |T - T_an|/dT = %.3f%%\n", 1e3 * a, t_end, nb, 100 * worst);
    CHECK(worst <= 0.01, "G3 erf strip error %.3f%% > 1%%", 100 * worst);
}

/**
 * @brief Edge activation rule min(l_i, l_j) < c max(D*_i, D*_j) with c = 2, and D* at 110 K.
 *
 * On a jittered lattice with 2.5 mm edges every face has D* = 0.5 mm except one cold face with
 * 6.5 mm. Passes if activation is symmetric and the active edges are those of the cold face
 * only. D* from conductionLength() for lunar surface regolith at 110 K must be within 0.2 mm of
 * 6.5 mm.
 */
static void testActivation() {
    std::printf("F3 activation: min(l_i,l_j) < c*max(D*_i,D*_j), c = 2\n");
    Mesh m = lattice(6, 6, 2.5e-3, 0.2, 3);
    Adjacency A = build(m.v, m.f, {});
    const size_t nf = m.f.size() / 3;
    std::vector<double> D(nf, 0.5e-3);   // warm: c D* = 1 mm < l, inactive
    D[nf / 2] = 6.5e-3;                  // one cold facet (D* at 110 K): its edges become active
    int64_t n_act = 0;
    std::vector<uint8_t> act = edgeActivation(A, D, 2.0, &n_act);
    int64_t asym = 0, on_cold = 0;
    for (size_t s = 0; s < 3 * nf; ++s) {
        const int32_t j = A.nbr[s];
        if (j < 0) continue;
        if (act[s] != act[3 * static_cast<size_t>(j) + A.nbr_slot[s]]) ++asym;
        if ((s / 3 == nf / 2) && act[s]) ++on_cold;
    }
    int64_t cold_coupled = 0;
    for (int e = 0; e < 3; ++e) cold_coupled += (A.nbr[3 * (nf / 2) + e] >= 0);
    std::printf("  %lld active pairs of %lld; cold facet active edges %lld of %lld coupled\n", (long long)n_act,
                (long long)A.n_interior_edges, (long long)on_cold, (long long)cold_coupled);
    CHECK(asym == 0, "activation not symmetric");
    CHECK(on_cold == cold_coupled && n_act == cold_coupled, "cold facet's edges (and only those) should be active");
    // Lunar surface regolith at 110 K: k = ks (1 + chi (T/350)^3) with ks = 7.4e-4 W m^-1 K^-1 and
    // chi = 2.7, rho = 1100 kg m^-3, cp from the Hayne et al. (2017) polynomial, eps = 0.95, and a
    // synodic day of 29.530588 d
    const double T = 110.0, ks = 7.4e-4 * (1 + 2.7 * std::pow(T / 350.0, 3));
    const double cp = -3.6125 + 2.7431 * T + 2.3616e-3 * T * T - 1.2340e-5 * T * T * T + 8.9093e-9 * T * T * T * T;
    const double Ds = conductionLength(ks, 1100.0, cp, 0.95, T, 2 * M_PI / (29.530588 * 86400.0));
    std::printf("  D*(110 K) = %.2f mm (expected ~6.5 mm)\n", 1e3 * Ds);
    CHECK(std::fabs(1e3 * Ds - 6.5) < 0.2, "D*(110 K) off");
}

int main() {
    testAdjacency();
    testClosureAndMP();
    testG10();
    testG2();
    testG3();
    testActivation();
    std::printf(g_fail ? "\nRESULT: FAIL (%d)\n" : "\nRESULT: PASS (all stated bars)\n", g_fail);
    return g_fail ? 1 : 0;
}
