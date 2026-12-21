/**
 * @file test_lateral_g15.cpp
 * @brief Decay of a checkerboard contrast on a lattice of lunar columns.
 *
 * This is a transient stress test of the coupling between vertical and lateral conduction. The time
 * stepping is the engine's balanced split by default (Network::explicitIncrement as a source to
 * ThermalBatchSoA::advanceTimestepWithSource, then the backward-Euler correction
 * Network::implicitBE), or with G15_SCHEME=monolithic the coupled solve Network::implicitCoupled,
 * which is the engine default. The lattice has 12 x 12 cells, 288 triangles. Every column starts at
 * T0 with Qb = 0 under the constant flux F = eps sigma T0^4, a steady state, and every capacitive
 * node then gets +dT/2 or -dT/2 by triangle orientation. The lattice is bipartite, so this is the
 * alternating mode, the stiffest lateral mode it has. The facet edge is a = 2.48 mm / sqrt(m), so
 * the lateral Fourier number tau kappa / a^2 scales with the multiplier m. The output step is
 * dt = P/360 = 7087 s with n_sub = ceil(dt/(day/768)) substeps, and the run lasts one lunation (360
 * steps). The reference is the same scheme with substeps 64 times shorter.
 *
 * Cases: T0 = 40, 60 and 110 K, dT = 10, 30 and 100 K with T0 - dT/2 > 10 K, and m = 1, 3 and 10.
 * A case passes if all of these hold. After every substep no capacitive node lies more than 0.1 K
 * outside the range of all temperatures of the previous substep and the new surface values. The
 * anomaly norm sqrt(sum_l sum_i A_i (T_i - mean of the neighbors of i)^2), over all capacitive
 * layers, grows by at most 1% in any substep while it is above 1e-6 of its initial value. After
 * 12 steps (about one day) and after one lunation, the median of |T - T_ref| over all nodes is
 * <= 0.1 K and the maximum <= 1 K. The energy created over the lunation, the enthalpy change with
 * the temperature-dependent cp minus the change sum A h C_used dT that the scheme accounts for, is
 * at most 1e-3 of the enthalpy of the initial contrast. The bound against each node's own stencil,
 * the drift of the mean temperature against the reference, and the Crank-Nicolson weight are
 * printed only. The program exits 1 if any case with m = 1, 3 or 10 fails.
 *
 * Environment: G15_ONLY_MULT replaces the multipliers by one value and G15_EXTRA_MULT (a comma
 * list) adds multipliers that are printed but not counted. G15_ONLY_T and G15_ONLY_DT select
 * cases. G15_REF_DIV sets the reference refinement (64). G15_LATOFF=1 removes lateral conduction
 * as a control. G15_IMPSURF=1 adds the implicit linearized surface coupling to the monolithic
 * rows. G15_PICARD=N adds N midpoint-property passes per monolithic substep. G15_LINEAR=1 makes
 * cp = 600 J kg^-1 K^-1 and k independent of temperature.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "mesh/lateral_adjacency.h"
#include "thermal/lateral_conduction.h"
#include "thermal/thermal_model.h"

namespace lat = ptm::lateral;
constexpr int BS = thermal::THERMAL_BATCH_SIZE;

/// Triangular lattice: adjacency, a 2-coloring by triangle orientation, and the face count.
struct Lattice { lat::Adjacency adj; std::vector<int> color; int nf; };

/// Equilateral lattice of nr x nc cells with edge a [m] (2 nr nc faces). Exits 2 if two coupled
/// faces share a color.
static Lattice makeLattice(int nr, int nc, double a) {
    std::vector<double> v;
    std::vector<int64_t> f;
    const double hy = a * std::sqrt(3.0) / 2.0;
    for (int r = 0; r <= nr; ++r)
        for (int c = 0; c <= nc; ++c) v.insert(v.end(), {c * a + ((r % 2) ? 0.5 * a : 0.0), r * hy, 0.0});
    auto id = [&](int r, int c) { return static_cast<int64_t>(r) * (nc + 1) + c; };
    Lattice L;
    for (int r = 0; r < nr; ++r)
        for (int c = 0; c < nc; ++c) {
            if (r % 2 == 0) {
                f.insert(f.end(), {id(r, c), id(r, c + 1), id(r + 1, c)}); L.color.push_back(0);
                f.insert(f.end(), {id(r, c + 1), id(r + 1, c + 1), id(r + 1, c)}); L.color.push_back(1);
            } else {
                f.insert(f.end(), {id(r, c), id(r + 1, c + 1), id(r + 1, c)}); L.color.push_back(1);
                f.insert(f.end(), {id(r, c), id(r, c + 1), id(r + 1, c + 1)}); L.color.push_back(0);
            }
        }
    L.adj = lat::build(v, f, {});
    L.nf = static_cast<int>(f.size() / 3);
    // Every coupled pair must have different colors
    for (int i = 0; i < L.nf; ++i)
        for (int e = 0; e < 3; ++e) {
            const int j = L.adj.nbr[3 * i + e];
            if (j >= 0 && L.color[i] == L.color[j]) { std::fprintf(stderr, "coloring not bipartite\n"); std::exit(2); }
        }
    return L;
}

/// Lattice of lunar columns with its lateral network and the layer arrays of the engine driver.
struct Sim {
    Lattice L;
    std::vector<thermal::ThermalBatchSoA> batches;
    lat::Network net;
    std::vector<double> LT, LK, LRC, LSRC, hl;
    int nl = 0, n_int = 0, nb = 0;
    double Fbar = 0.0, T0 = 0.0;
    /// Update the material properties and copy T, k and rho cp of node layers 1..nl-2 into the layer arrays.
    void gather() {
        const int nf = L.nf;
        for (auto& b : batches) thermal::updateMaterialPropertiesBatchSIMD(b);
        for (int l = 1; l <= nl - 2; ++l)
            for (int j = 0; j < nf; ++j) {
                const auto& b = batches[j / BS];
                const int f = j % BS;
                LT[(l - 1) * nf + j] = b.T[l * BS + f];
                LK[(l - 1) * nf + j] = b.k[l * BS + f];
                LRC[(l - 1) * nf + j] = b.rho[l * BS + f] * b.cp[l * BS + f];
            }
    }
    bool lat_off = false;   // G15_LATOFF=1: the same columns with no lateral stage
    bool mono = false;      // G15_SCHEME=monolithic: vertical CN and BE lateral in one coupled solve
    bool imp_surf = false;  // G15_IMPSURF=1: implicit linearized surface coupling in the coupled solve
    std::vector<double> LA, LB, LC, LD;
    std::vector<uint8_t> zero_act;   // all edges inactive, for the monolithic control without lateral conduction
    int picard = 0;         // G15_PICARD: number of midpoint-property passes per monolithic substep
    /// One monolithic substep, followed by the Picard passes if picard > 0.
    void substepMono(double tau, double tol) {
        if (picard <= 0) { substepMonoOnce(tau, tol, nullptr); return; }
        const int nf = L.nf;
        // Keep T^n of all layers, then solve once with the properties at T^n
        std::vector<double> Tn(static_cast<size_t>(nl) * nb * BS);
        for (int bi = 0; bi < nb; ++bi) std::copy(batches[bi].T, batches[bi].T + nl * BS, Tn.begin() + static_cast<size_t>(bi) * nl * BS);
        substepMonoOnce(tau, tol, nullptr);
        for (int it = 0; it < picard; ++it) {
            // Properties at the midpoint (T^n + T*)/2, then a new solve from T^n with them
            std::vector<double> Tmid(Tn.size());
            for (int bi = 0; bi < nb; ++bi)
                for (int k = 0; k < nl * BS; ++k) {
                    const size_t q = static_cast<size_t>(bi) * nl * BS + k;
                    Tmid[q] = 0.5 * (Tn[q] + batches[bi].T[k]);
                }
            (void)nf;
            substepMonoOnce(tau, tol, &Tn, &Tmid);
        }
    }
    /// One coupled solve of tau [s]. If Tprop is given, the properties are taken at Tprop and Tstate
    /// is restored before the rows are built, so the Crank-Nicolson rows use T^n with midpoint
    /// coefficients.
    void substepMonoOnce(double tau, double tol, const std::vector<double>* Tstate, const std::vector<double>* Tprop = nullptr) {
        const int nf = L.nf;
        if (Tprop) {
            for (int bi = 0; bi < nb; ++bi) std::copy(Tprop->begin() + static_cast<size_t>(bi) * nl * BS,
                                                     Tprop->begin() + static_cast<size_t>(bi + 1) * nl * BS, batches[bi].T);
        }
        gather();   // properties at the current batch T, T^n or the midpoint
        if (Tstate) {
            for (int bi = 0; bi < nb; ++bi) std::copy(Tstate->begin() + static_cast<size_t>(bi) * nl * BS,
                                                     Tstate->begin() + static_cast<size_t>(bi + 1) * nl * BS, batches[bi].T);
            for (int l = 1; l <= nl - 2; ++l)
                for (int j = 0; j < nf; ++j) LT[(l - 1) * nf + j] = batches[j / BS].T[l * BS + j % BS];
        }
        net.assemble(LK.data(), LRC.data());
        LA.resize(LT.size()); LB.resize(LT.size()); LC.resize(LT.size()); LD.resize(LT.size());
        for (int bi = 0; bi < nb; ++bi) {
            auto& b = batches[bi];
            alignas(64) double fl[BS];
            for (int f = 0; f < BS; ++f) fl[f] = Fbar;
            b.setFluxContiguous(fl, BS);
            if (!Tprop) thermal::updateMaterialPropertiesBatchSIMD(b);   // a midpoint pass keeps the gathered properties
            thermal::applySurfaceBCBatch(b, tau);
            thermal::buildTridiagonalSystemBatch(b, tau);
            if (imp_surf) thermal::applyImplicitSurfaceCouplingBatch(b, tau);
            for (int li = 0; li < n_int; ++li)
                for (int f = 0; f < BS; ++f) {
                    const int j = bi * BS + f;
                    if (j >= nf) continue;
                    LA[li * nf + j] = b.a_coef[li * BS + f];
                    LB[li * nf + j] = b.b_coef[li * BS + f];
                    LC[li * nf + j] = b.c_coef[li * BS + f];
                    LD[li * nf + j] = b.d_coef[li * BS + f];
                }
        }
        for (size_t q = 0; q < LB.size(); ++q) cn_w_max = std::max(cn_w_max, LB[q] - 1.0);   // Crank-Nicolson weight
        const lat::Network::Stats st = net.implicitCoupled(LA.data(), LB.data(), LC.data(), LD.data(), tau, tol, LT.data());
        if (st.capped) { std::fprintf(stderr, "FATAL: coupled PCG capped (%d its, residual %.2e)\n", st.capped_iterations, st.capped_rel_residual); std::exit(1); }
        coupled_its += st.iterations; ++coupled_calls;
        closure_worst = std::max(closure_worst, st.closure_worst);
        for (int l = 1; l <= nl - 2; ++l)
            for (int j = 0; j < nf; ++j) batches[j / BS].T[l * BS + j % BS] = LT[(l - 1) * nf + j];
        for (auto& b : batches) thermal::applyBottomBCBatch(b);
    }
    long coupled_its = 0, coupled_calls = 0;
    // Largest b - 1 = (tau / (2 rho cp)) (alpha + beta) over monolithic substeps and nodes (0 for the
    // balanced split). The explicit half of the step has a non-negative diagonal if and only if it is <= 1.
    double cn_w_max = 0.0;
    double closure_worst = 0.0;
    /// One substep of tau [s] with conjugate-gradient tolerance tol, by the selected scheme. The
    /// default is the balanced split.
    void substep(double tau, double tol) {
        const int nf = L.nf;
        if (mono) { substepMono(tau, tol); return; }   // with lat_off, the coupled solver has no active edge
        if (lat_off) {
            gather();   // rho cp at T^n, as advanceTimestep uses it, for the enthalpy check
            for (int bi = 0; bi < nb; ++bi) {
                auto& b = batches[bi];
                alignas(64) double fl[BS];
                for (int f = 0; f < BS; ++f) fl[f] = Fbar;
                b.setFluxContiguous(fl, BS);
                b.advanceTimestep(tau);
            }
            return;
        }
        gather();
        net.assemble(LK.data(), LRC.data());
        net.explicitIncrement(LT.data(), tau, LSRC.data());
        for (int bi = 0; bi < nb; ++bi) {
            auto& b = batches[bi];
            alignas(64) double fl[BS];
            for (int f = 0; f < BS; ++f) fl[f] = Fbar;
            b.setFluxContiguous(fl, BS);
            alignas(64) double src[thermal::MAX_THERMAL_LAYERS * BS];
            for (int li = 0; li < n_int; ++li)
                for (int f = 0; f < BS; ++f) {
                    const int j = bi * BS + f;
                    src[li * BS + f] = (j < nf) ? LSRC[li * nf + j] : 0.0;
                }
            b.advanceTimestepWithSource(tau, src);
        }
        for (int l = 1; l <= nl - 2; ++l)
            for (int j = 0; j < nf; ++j)
                LT[(l - 1) * nf + j] = batches[j / BS].T[l * BS + j % BS] - LSRC[(l - 1) * nf + j];
        const lat::Network::Stats st = net.implicitBE(LT.data(), tau, tol);
        if (st.capped) { std::fprintf(stderr, "FATAL: lateral PCG capped (layer %d)\n", st.capped_layer + 1); std::exit(1); }
        for (int l = 1; l <= nl - 2; ++l)
            for (int j = 0; j < nf; ++j) batches[j / BS].T[l * BS + j % BS] = LT[(l - 1) * nf + j];
        for (auto& b : batches) thermal::applyBottomBCBatch(b);
    }
    /// Temperature of face j at node l [K].
    double T(int j, int l) const { return batches[j / BS].T[l * BS + j % BS]; }
};

/// Set up the lattice and lunar columns at T0 [K] with the checkerboard contrast dT [K] on the
/// capacitive nodes, Qb = 0, and the steady-state flux F = eps sigma T0^4.
static void init(Sim& S, int nr, int nc, double a, double T0, double dT) {
    S.L = makeLattice(nr, nc, a);
    thermal::Planet planet("Moon");
    planet.Qb = 0.0;
    thermal::Config config;
    thermal::Profile ref(planet, 0.0, config, false);
    S.nl = static_cast<int>(ref.nlayers);
    S.n_int = S.nl - 2;
    S.nb = (S.L.nf + BS - 1) / BS;
    S.batches.assign(S.nb, thermal::ThermalBatchSoA());
    for (int bi = 0; bi < S.nb; ++bi) {
        auto& b = S.batches[bi];
        b.initialize(S.nl, BS, planet, config);
        b.copyGridFromProfile(ref);
        for (int f = 0; f < BS; ++f) {
            b.Qb[f] = 0.0;
            const int j = bi * BS + f;
            const double sgn = (j < S.L.nf) ? (S.L.color[j] ? 0.5 : -0.5) : 0.0;
            for (int l = 0; l < S.nl; ++l) b.T[l * BS + f] = T0 + ((l >= 1 && l <= S.nl - 2) ? sgn * dT : 0.0);
        }
        b.n_faces = BS;
        if (std::getenv("G15_LINEAR") && std::getenv("G15_LINEAR")[0] == '1') {   // cp and k independent of T
            b.n_cp_coeffs = 0; b.cp0 = 600.0; b.R350_val = 0.0;
        }
        thermal::updateMaterialPropertiesBatchSIMD(b);
        thermal::applyBottomBCBatch(b);
    }
    S.T0 = T0;
    S.Fbar = S.batches[0].emissivity[0] * S.batches[0].sigma_sb * std::pow(T0, 4);
    S.hl.resize(S.n_int);
    for (int l = 1; l <= S.nl - 2; ++l) S.hl[l - 1] = 0.5 * (ref.z()[l + 1] - ref.z()[l - 1]);
    const size_t N = static_cast<size_t>(S.n_int) * S.L.nf;
    S.LT.assign(N, 0.0); S.LK = S.LT; S.LRC = S.LT; S.LSRC = S.LT;
    S.net.init(&S.L.adj, nullptr, S.hl, 1);
}

/// cp(T) [J kg^-1 K^-1] at each temperature in Tin, from the batch's own material law. T, k
/// and cp of batch 0 are restored afterward. Its kappa keeps the last evaluated value.
static void cpOf(Sim& S, const std::vector<double>& Tin, std::vector<double>& cp) {
    thermal::ThermalBatchSoA& b = S.batches[0];
    std::vector<double> saveT(b.T, b.T + S.nl * BS), saveK(b.k, b.k + S.nl * BS), saveC(b.cp, b.cp + S.nl * BS);
    cp.resize(Tin.size());
    const size_t per = static_cast<size_t>(S.nl) * BS;
    for (size_t o = 0; o < Tin.size(); o += per) {
        const size_t n = std::min(per, Tin.size() - o);
        for (size_t q = 0; q < per; ++q) b.T[q] = (q < n) ? Tin[o + q] : 100.0;
        thermal::updateMaterialPropertiesBatchSIMD(b);
        for (size_t q = 0; q < n; ++q) cp[o + q] = b.cp[q];
    }
    std::copy(saveT.begin(), saveT.end(), b.T); std::copy(saveK.begin(), saveK.end(), b.k); std::copy(saveC.begin(), saveC.end(), b.cp);
}
/// Enthalpy change sum_nodes A h rho int_{Ta}^{Tb} cp dT [J] over the capacitive nodes. Three-point
/// Gauss-Legendre quadrature, which is exact for the degree-4 cp polynomial.
static double enthalpyChange(Sim& S, const std::vector<double>& Ta, const std::vector<double>& Tb) {
    const size_t N = Ta.size();
    std::vector<double> pts(3 * N), cp;
    const double g = std::sqrt(0.6);
    for (size_t q = 0; q < N; ++q) {
        const double m = 0.5 * (Ta[q] + Tb[q]), r = 0.5 * (Tb[q] - Ta[q]);
        pts[3 * q] = m - g * r; pts[3 * q + 1] = m; pts[3 * q + 2] = m + g * r;
    }
    cpOf(S, pts, cp);
    double H = 0.0;
    const int nf = S.L.nf;
    for (int l = 1; l <= S.nl - 2; ++l)
        for (int i = 0; i < nf; ++i) {
            const size_t q = static_cast<size_t>(l - 1) * nf + i;
            const double r = 0.5 * (Tb[q] - Ta[q]);
            const double integ = r * (5.0 / 9.0 * cp[3 * q] + 8.0 / 9.0 * cp[3 * q + 1] + 5.0 / 9.0 * cp[3 * q + 2]);
            H += S.L.adj.area[i] * S.hl[l - 1] * S.batches[i / BS].rho[l * BS + i % BS] * integ;
        }
    return H;
}
/// Temperatures of the capacitive nodes, layer-major [K].
static std::vector<double> interiorT(const Sim& S) {
    std::vector<double> v(static_cast<size_t>(S.n_int) * S.L.nf);
    for (int l = 1; l <= S.nl - 2; ++l)
        for (int i = 0; i < S.L.nf; ++i) v[static_cast<size_t>(l - 1) * S.L.nf + i] = S.T(i, l);
    return v;
}

/// Lateral anomaly norm sqrt(sum_l sum_i A_i (T_i - mean of the neighbors of i)^2) over all
/// capacitive layers [K m].
static double anomaly(const Sim& S) {
    double s = 0.0;
    for (int l = 1; l <= S.nl - 2; ++l)
        for (int i = 0; i < S.L.nf; ++i) {
            double m = 0.0; int n = 0;
            for (int e = 0; e < 3; ++e) { const int j = S.L.adj.nbr[3 * i + e]; if (j >= 0) { m += S.T(j, l); ++n; } }
            if (!n) continue;
            const double d = S.T(i, l) - m / n;
            s += S.L.adj.area[i] * d * d;
        }
    return std::sqrt(s);
}

static double meanT(const Sim& S) {   // mean over capacitive nodes weighted by A h [K]
    double s = 0.0, w = 0.0;
    for (int l = 1; l <= S.nl - 2; ++l)
        for (int i = 0; i < S.L.nf; ++i) { const double ww = S.L.adj.area[i] * S.hl[l - 1]; s += ww * S.T(i, l); w += ww; }
    return s / w;
}

/// Diagnostics of one case. Temperatures and bounds in [K], energies as fractions of the contrast enthalpy.
struct Result { double its_per_call = 0.0, anomaly_1d = 0.0, global_viol = 0.0, e_1d = 0.0, e_L = 0.0, cn_w = 0.0; double bound_worst, anomaly_worst_growth, d1_med, d1_max, dL_med, dL_max, mean_drift_1d, mean_drift_L,
                fo_max; long n_bound_viol; bool ok; };

/// Run one case for a lunation, together with its reference at substeps n_div_ref times shorter.
static Result runCase(double T0, double dT, double mult, int n_div_ref) {
    const double a = 2.48e-3 / std::sqrt(mult);
    const int nr = 12, nc = 12;
    Sim S, R;
    init(S, nr, nc, a, T0, dT);
    init(R, nr, nc, a, T0, dT);
    S.lat_off = R.lat_off = std::getenv("G15_LATOFF") && std::getenv("G15_LATOFF")[0] == '1';
    S.mono = R.mono = std::getenv("G15_SCHEME") && std::string(std::getenv("G15_SCHEME")) == "monolithic";
    S.imp_surf = R.imp_surf = std::getenv("G15_IMPSURF") && std::getenv("G15_IMPSURF")[0] == '1';
    S.picard = R.picard = std::getenv("G15_PICARD") ? std::atoi(std::getenv("G15_PICARD")) : 0;
    if (S.lat_off && S.mono) {   // with every edge inactive the coupled solver solves each column alone
        S.zero_act.assign(3 * S.L.nf, 0); R.zero_act.assign(3 * R.L.nf, 0);
        S.net.init(&S.L.adj, S.zero_act.data(), S.hl, 1); R.net.init(&R.L.adj, R.zero_act.data(), R.hl, 1);
    }
    const double P = 29.530588 * 86400.0, dt = P / 360.0;
    thermal::Planet planet("Moon");
    const int n_sub = std::max(1, static_cast<int>(std::ceil(dt / (planet.day / 768.0))));
    const double tau = dt / n_sub;
    const int steps_day = static_cast<int>(std::lround(86400.0 / dt * 1.0));   // 12 output steps, about 1 day
    Result res{};
    res.ok = true;
    double an_prev = anomaly(S);
    const double an0 = an_prev;   // growth counts only while the norm is above 1e-6 of this
    std::vector<double> prevT;
    auto snapshot = [&](const Sim& X) {
        std::vector<double> v(static_cast<size_t>(X.nl) * X.L.nf);
        for (int l = 0; l < X.nl; ++l) for (int i = 0; i < X.L.nf; ++i) v[static_cast<size_t>(l) * X.L.nf + i] = X.T(i, l);
        return v;
    };
    auto compare = [&](double* med, double* mx) {
        std::vector<double> d;
        for (int l = 0; l < S.nl; ++l) for (int i = 0; i < S.L.nf; ++i) d.push_back(std::fabs(S.T(i, l) - R.T(i, l)));
        std::sort(d.begin(), d.end());
        *med = d[d.size() / 2]; *mx = d.back();
    };
    // Largest lateral Fourier number tau sum_j G_ij / C_i at the start, for the report
    S.gather();
    S.net.assemble(S.LK.data(), S.LRC.data());
    {
        lat::Network probe;
        probe.init(&S.L.adj, nullptr, S.hl, 1);
        probe.assemble(S.LK.data(), S.LRC.data());
        std::vector<double> tmp = S.LT;
        res.fo_max = probe.implicitBE(tmp.data(), tau, 1e-13).fo_max;
    }
    const double m0 = meanT(S);
    // Energy created per substep: the enthalpy change sum A h rho int cp dT minus sum A h C_used dT, the
    // energy the scheme takes to have entered through the boundaries (the lateral exchange sums to zero
    // and the Crank-Nicolson rows telescope). Normalized by the enthalpy of the initial contrast.
    double e_created = 0.0, H_contrast = 0.0;
    {
        std::vector<double> Tc = interiorT(S), Tu(Tc.size(), T0);
        // Contrast enthalpy: sum over nodes of |A h rho int_{T0}^{T_init} cp dT|
        std::vector<double> Ta = Tu, Tb = Tc;
        const double g = std::sqrt(0.6);
        std::vector<double> pts(3 * Tc.size()), cp;
        for (size_t q = 0; q < Tc.size(); ++q) { const double m = 0.5 * (Ta[q] + Tb[q]), r = 0.5 * (Tb[q] - Ta[q]);
            pts[3 * q] = m - g * r; pts[3 * q + 1] = m; pts[3 * q + 2] = m + g * r; }
        cpOf(S, pts, cp);
        for (int l = 1; l <= S.nl - 2; ++l)
            for (int i = 0; i < S.L.nf; ++i) {
                const size_t q = static_cast<size_t>(l - 1) * S.L.nf + i;
                const double r = 0.5 * (Tb[q] - Ta[q]);
                H_contrast += std::fabs(S.L.adj.area[i] * S.hl[l - 1] * S.batches[i / BS].rho[l * BS + i % BS] *
                                        r * (5.0 / 9.0 * cp[3 * q] + 8.0 / 9.0 * cp[3 * q + 1] + 5.0 / 9.0 * cp[3 * q + 2]));
            }
    }
    for (int step = 1; step <= 360; ++step) {
        for (int k = 0; k < n_sub; ++k) {
            prevT = snapshot(S);
            const double gmin = *std::min_element(prevT.begin(), prevT.end()), gmax = *std::max_element(prevT.begin(), prevT.end());
            double gmin_new = 1e300, gmax_new = -1e300;
            const std::vector<double> Tn_int = interiorT(S);
            S.substep(tau, 1e-12);
            {
                const std::vector<double> Tn1 = interiorT(S);
                double Bsch = 0.0;   // sum A h C_used dT, with C_used the rho cp of the solve
                for (int l = 1; l <= S.nl - 2; ++l)
                    for (int i = 0; i < S.L.nf; ++i) {
                        const size_t q = static_cast<size_t>(l - 1) * S.L.nf + i;
                        Bsch += S.L.adj.area[i] * S.hl[l - 1] * S.LRC[q] * (Tn1[q] - Tn_int[q]);
                    }
                e_created += enthalpyChange(S, Tn_int, Tn1) - Bsch;
            }
            // Local bound, printed only: each capacitive node against the range of its previous-substep
            // stencil (column neighbors, surface, bottom, lateral neighbors) and its new surface value
            for (int l = 1; l <= S.nl - 2; ++l)
                for (int i = 0; i < S.L.nf; ++i) {
                    double lo = 1e300, hi = -1e300;
                    auto take = [&](int ll, int ii) { const double v = prevT[static_cast<size_t>(ll) * S.L.nf + ii]; lo = std::min(lo, v); hi = std::max(hi, v); };
                    take(l, i); take(l - 1, i); take(l + 1, i); take(0, i); take(S.nl - 1, i);
                    for (int e = 0; e < 3; ++e) { const int j = S.L.adj.nbr[3 * i + e]; if (j >= 0) take(l, j); }
                    lo = std::min(lo, S.T(i, 0)); hi = std::max(hi, S.T(i, 0));   // the new surface value is a boundary value
                    const double v = S.T(i, l);
                    gmin_new = std::min(gmin_new, v); gmax_new = std::max(gmax_new, v);
                    const double viol = std::max(lo - v, v - hi);
                    if (viol > 0.1) { ++res.n_bound_viol; }
                    res.bound_worst = std::max(res.bound_worst, viol);
                }
            {
                double smin = 1e300, smax = -1e300;   // global bound: the new surface values widen the range
                for (int i = 0; i < S.L.nf; ++i) { smin = std::min(smin, S.T(i, 0)); smax = std::max(smax, S.T(i, 0)); }
                const double gv = std::max(std::min(gmin, smin) - gmin_new, gmax_new - std::max(gmax, smax));
                res.global_viol = std::max(res.global_viol, gv);
            }
            const double an = anomaly(S);
            if (an_prev > 1e-6 * an0) res.anomaly_worst_growth = std::max(res.anomaly_worst_growth, an / an_prev - 1.0);
            an_prev = an;
        }
        for (int k = 0; k < n_sub * n_div_ref; ++k) R.substep(tau / n_div_ref, 1e-12);
        if (step == steps_day) { res.e_1d = std::fabs(e_created) / H_contrast; res.anomaly_1d = anomaly(S) / an0; compare(&res.d1_med, &res.d1_max); res.mean_drift_1d = (meanT(S) - m0) - (meanT(R) - m0); }
    }
    compare(&res.dL_med, &res.dL_max);
    res.mean_drift_L = meanT(S) - meanT(R);
    res.its_per_call = S.coupled_calls ? static_cast<double>(S.coupled_its) / S.coupled_calls : 0.0;
    res.e_L = std::fabs(e_created) / H_contrast;
    res.cn_w = S.cn_w_max;
    // Pass criteria: global bound 0.1 K, anomaly growth 1%, reference comparison at 1 day and 1 lunation,
    // energy created <= 1e-3 of the contrast enthalpy
    res.ok = res.global_viol <= 0.1 && res.anomaly_worst_growth <= 0.01 && res.d1_med <= 0.1 && res.d1_max <= 1.0 &&
             res.dL_med <= 0.1 && res.dL_max <= 1.0 && res.e_L <= 1e-3;
    return res;
}

/// Run every case and report. Exit 0 if every counted case passes, 1 otherwise.
int main() {
    setenv("PTM_SURFACE_BC_TOLK", "1e-10", 1);   // surface Newton tolerance [K]
    setvbuf(stdout, nullptr, _IOLBF, 0);   // line-buffered: progress is visible through a pipe
    std::vector<double> mults = {1.0, 3.0, 10.0};
    if (const char* e = std::getenv("G15_ONLY_MULT")) mults = {std::atof(e)};
    if (const char* e = std::getenv("G15_EXTRA_MULT")) {
        std::string s(e);
        size_t p = 0;
        while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); mults.push_back(std::atof(s.substr(p, q - p).c_str())); p = q + 1; }
    }
    const int ndiv = std::getenv("G15_REF_DIV") ? std::atoi(std::getenv("G15_REF_DIV")) : 64;
    int fails = 0;
    std::printf("G15 synthetic checkerboard (scheme %s; 288 faces; reference = same scheme at dt/%d)\n", std::getenv("G15_LATOFF") ? "LATERAL OFF (control)" : (std::getenv("G15_SCHEME") ? std::getenv("G15_SCHEME") : "balanced split"), ndiv);
    for (double T0 : {40.0, 60.0, 110.0})
        for (double dT : {10.0, 30.0, 100.0})
            for (double m : mults) {
                if (dT >= 2.0 * T0 - 20.0) continue;   // keep the cold side above 10 K
                if (std::getenv("G15_ONLY_T") && std::atof(std::getenv("G15_ONLY_T")) != T0) continue;
                if (std::getenv("G15_ONLY_DT") && std::atof(std::getenv("G15_ONLY_DT")) != dT) continue;
                const Result r = runCase(T0, dT, m, ndiv);
                const bool gated = (m == 1.0 || m == 3.0 || m == 10.0);
                if (gated && !r.ok) ++fails;
                std::printf("  T0=%3.0f dT=%5.1f Fo x%-6g (Fo_max %.2e): GLOBAL bound worst %+.3f K | local-stencil viol %ld (worst %+.3f K) | anomaly growth max %+.2e (norm/start at 1 day %.1e)"
                            " | 1 day |dT| med %.2e max %.2e | 1 lunation med %.2e max %.2e | mean drift vs ref 1d %+.3e"
                            " lun %+.3e K | coupled CG its/substep %.1f | ENTHALPY created/contrast 1d %.2e lun %.2e | CN weight max %.2f  [%s%s]\n", T0, dT, m, r.fo_max, r.global_viol, r.n_bound_viol, r.bound_worst, r.anomaly_worst_growth, r.anomaly_1d,
                            r.d1_med, r.d1_max, r.dL_med, r.dL_max, r.mean_drift_1d, r.mean_drift_L, r.its_per_call, r.e_1d, r.e_L, r.cn_w, r.ok ? "pass" : "FAIL",
                            gated ? "" : ", diagnostic");
            }
    std::printf(fails ? "\nRESULT: FAIL (%d gated cases)\n" : "\nRESULT: PASS (all gated cases)\n", fails);
    return fails ? 1 : 0;
}
