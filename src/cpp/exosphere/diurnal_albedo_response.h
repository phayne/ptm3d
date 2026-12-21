/**
 * @file diurnal_albedo_response.h
 * @brief Temperature response of a conducting column to an albedo change (--albedo-response diurnal).
 *
 * The exosphere does not re-solve the thermal model when the surface albedo changes. The
 * rescale law (albedo_refresh.h) multiplies the whole diurnal curve by
 * ((1 - A_new)/(1 - A_ref))^(1/4), which holds only in radiative equilibrium (zero thermal
 * inertia). With thermal inertia the response is largest at the daytime peak and damped
 * at night.
 *
 * An albedo change multiplies the absorbed solar flux of the thermal run by
 * r = (1 - A_new)/(1 - A_ref), so the surface forcing is Q(t) = Q_ir(t) + r Fs(t). Fs(t) is
 * the solar flux the thermal run absorbed, (1 - A_thermal)(F_direct + F_reflected), and Q_ir
 * (Jupiter's infrared, absorbed with the emissivity) does not depend on albedo. The
 * periodic temperature is expanded in eps = r - 1,
 *
 *     T(t) = T0(t) + eps S1(t) + (eps^2/2) S2(t) + O(eps^3)
 *
 * S1 and S2 are the first- and second-order periodic responses of the one-dimensional
 * column the thermal engine integrates: a surface node without heat capacity and with
 * emissivity eps_ir, k(T) = kc(z) (1 + R350 T^3) (Hayne et al., 2017, Eq. A4), the cp(T)
 * polynomial and the bottom flux Qb. S1 solves the tangent-linear problem forced by Fs. S2
 * solves the same linear problem forced by the second derivatives of the radiation,
 * conduction and enthalpy terms evaluated on S1. Both are exact periodic solutions of the
 * discrete problem (from the monodromy matrix of the linear stepper and one dense solve),
 * so no spin-up is needed.
 *
 * The result is applied in the log variable xi = ln r,
 *
 *     ln T = ln T0 + xi g1 + (xi^2/2) g2,    g1 = S1/T0,    g2 = (S1 + S2)/T0 - g1^2
 *
 * the same second-order expansion with eps = e^xi - 1. In this form the radiative-equilibrium
 * limit (g1 = 1/4, g2 = 0) is reproduced for any r, and the rescale law is that special case.
 *
 * The expansion is about the thermal run's own state and is accurate to about |ln r| = 0.4.
 * The engine therefore treats it as an expansion about an anchor (r_a, T_a, g1, g2). Once
 * |ln(r/r_a)| exceeds the trust radius (--albedo-response-trust, default 0.35), the facet
 * is re-anchored at its current r by solveDiurnalAnchor(), an exact periodic solve of the
 * same column, and the law continues from there.
 *
 * The base state T0(z, t) needed for the linearization is reconstructed per facet by
 * driving the column with the thermal run's surface temperature as a Dirichlet condition
 * for base_cycles periods. Only the material properties are taken from it, so the slow
 * deep mode need not be converged (a 1 K error at depth changes cp by about 1%).
 * The code is header-only so that the unit test runs the same code as the engine.
 */

#ifndef PTM_EXOSPHERE_DIURNAL_ALBEDO_RESPONSE_H
#define PTM_EXOSPHERE_DIURNAL_ALBEDO_RESPONSE_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace ptm {
namespace exosphere {

/** The thermal engine's conduction column for one body (one column for all Europa facets). */
struct ThermalColumn {
    std::vector<double> z;        // node depths [m], z[0] = 0
    std::vector<double> kc;       // contact conductivity kc(z) at the nodes [W m^-1 K^-1]
    std::vector<double> rho;      // density at the nodes [kg m^-3]
    double emissivity = 0.9;      // infrared emissivity (surface balance)
    double sigma = 5.670374419e-8;  // Stefan-Boltzmann constant [W m^-2 K^-4]
    double Qb = 0.0;              // bottom heat flux [W m^-2]
    double R350 = 0.0;            // k = kc (1 + R350 T^3), R350 = chi/350^3 [K^-3]
    double cp0 = 0.0;             // cp = cp0 + sum_j cpCoeff[j] T^(j+1) [J kg^-1 K^-1]
    std::vector<double> cpCoeff;
    double period_s = 0.0;        // forcing period (the output window is one period)

    size_t layers() const { return z.size(); }

    /** Heat capacity cp(T) [J kg^-1 K^-1]. */
    double cp(double T) const {
        double r = 0.0, p = T;
        for (double c : cpCoeff) { r += c * p; p *= T; }
        return cp0 + r;
    }
    /** d cp/dT = d^2 h/dT^2 [J kg^-1 K^-2], with h the specific enthalpy. */
    double dcp(double T) const {
        double r = 0.0, p = 1.0;
        for (size_t j = 0; j < cpCoeff.size(); ++j) { r += cpCoeff[j] * static_cast<double>(j + 1) * p; p *= T; }
        return r;
    }

    /** Empty string if the column is usable (at least 4 nodes, z[0] = 0 and increasing, kc, rho,
     *  emissivity and period positive), else the reason it is not. */
    std::string validate() const {
        const size_t n = z.size();
        if (n < 4) return "the column needs at least 4 nodes";
        if (kc.size() != n || rho.size() != n) return "kc/rho sizes differ from z";
        if (z[0] != 0.0) return "z[0] must be 0";
        for (size_t i = 0; i + 1 < n; ++i)
            if (!(z[i + 1] > z[i])) return "z must increase strictly";
        for (size_t i = 0; i < n; ++i)
            if (!(kc[i] > 0.0) || !(rho[i] > 0.0)) return "kc and rho must be positive";
        if (!(emissivity > 0.0) || !(period_s > 0.0)) return "emissivity and period must be positive";
        return "";
    }
};

/** Discretization of computeDiurnalAlbedoResponse(). */
struct DiurnalResponseOptions {
    int substeps = 4;       // conduction substeps per output interval
    int base_cycles = 3;    // Dirichlet base-state reconstruction periods
};

/**
 * @brief Optional variations of one computeDiurnalAlbedoResponse() call.
 *
 * Used by the re-anchoring Newton solve (solveDiurnalAnchor). The default values give
 * the plain response.
 */
struct DiurnalSolveRequest {
    // Surface-row forcing of the first-order solve at every substep level
    // (nt * substeps + 1 values). Null: Fs interpolated to the level, which gives S1.
    const double* surf_levels = nullptr;
    bool want_s2 = true;               // false: skip S2 (S2 is set to 0)
    bool residual_only = false;        // stop after the base state (and the residual below)
    // Out: Fs + Qir + k dT/dz|0 - eps sigma T^4 of the base state at every level.
    std::vector<double>* residual_levels = nullptr;
    // Newton step: force the first-order solve with (residual - residual_target) at every
    // level, which gives the surface correction that removes the difference to first
    // order (needs residual_levels).
    const double* residual_target = nullptr;
};

/** Per-facet diagnostics of computeDiurnalAlbedoResponse(). */
struct DiurnalResponseFaceInfo {
    bool ok = true;
    double max_abs_s1 = 0.0;     // max_t |S1| [K per unit eps]
    double min_g1 = 0.0, max_g1 = 0.0;
    // Surface energy balance of the thermal run's T0 on this column,
    // res(t) = Fs + Qir + k dT/dz|0 - eps sigma T0^4 at the output epochs [W m^-2]. It is
    // small only if the column (grid, k, cp, emissivity) and the absorbed flux match what
    // the thermal run integrated.
    double balance_rms = 0.0;
    double balance_scale = 0.0;   // max_t max(Fs + Qir, eps sigma T0^4)
};

/** Scratch arrays for computeDiurnalAlbedoResponse(), one per thread and reused across facets. */
struct DiurnalResponseWorkspace {
    std::vector<double> Tb;                  // base T at every substep and node, (nsteps + 1) x N
    std::vector<double> A, B, H, C, dcp, Fuu, Fuv;   // per-substep coefficients
    std::vector<double> X, Xn;               // multi-column state, N x ncol
    std::vector<double> S1t;                 // S1 at every substep and node
    std::vector<double> fden, fcc, flo;      // tridiagonal factors per substep level
    std::vector<double> dz, wv, T, Told, a, b, c, d, cc, dd, Y, Z, IM, b1, b2;
    std::vector<int> piv;
};

namespace detail {

/** In-place dense LU with partial pivoting of the n x n row-major M. Returns false if singular. */
inline bool denseFactor(std::vector<double>& M, size_t n, std::vector<int>& piv) {
    piv.resize(n);
    for (size_t k = 0; k < n; ++k) {
        size_t p = k;
        double best = std::abs(M[k * n + k]);
        for (size_t i = k + 1; i < n; ++i) {
            const double v = std::abs(M[i * n + k]);
            if (v > best) { best = v; p = i; }
        }
        if (!(best > 1e-300)) return false;
        piv[k] = static_cast<int>(p);
        if (p != k) {
            for (size_t j = 0; j < n; ++j) std::swap(M[k * n + j], M[p * n + j]);
        }
        for (size_t i = k + 1; i < n; ++i) {
            const double f = M[i * n + k] / M[k * n + k];
            M[i * n + k] = f;
            for (size_t j = k + 1; j < n; ++j) M[i * n + j] -= f * M[k * n + j];
        }
    }
    return true;
}

/** Solve LU x = b in place with the factors and pivots from denseFactor(). */
inline void denseLuSolve(const std::vector<double>& LU, const std::vector<int>& piv,
                         std::vector<double>& b, size_t n) {
    for (size_t k = 0; k < n; ++k) {
        if (static_cast<size_t>(piv[k]) != k) std::swap(b[k], b[static_cast<size_t>(piv[k])]);
        for (size_t i = k + 1; i < n; ++i) b[i] -= LU[i * n + k] * b[k];
    }
    for (size_t k = n; k-- > 0;) {
        for (size_t j = k + 1; j < n; ++j) b[k] -= LU[k * n + j] * b[j];
        b[k] /= LU[k * n + k];
    }
}

}  // namespace detail

/**
 * @brief First- and second-order periodic surface temperature responses of one facet.
 *
 * The method is in the file header. Inputs are sampled at nt epochs spaced uniformly over
 * one period, sample t at time t P/nt.
 *
 * @param col   Conduction column
 * @param T0    Thermal-run surface temperature [K], nt values
 * @param Fs    Absorbed solar flux of the thermal run [W m^-2], nt values
 * @param Qir   Albedo-independent absorbed flux (Jupiter's infrared) [W m^-2], nt values,
 *              or null. It enters the energy-balance diagnostic and the residual, not the
 *              plain S1 or S2.
 * @param nt    Number of epochs
 * @param opt   Substeps per epoch and base-state cycles
 * @param w     Scratch arrays
 * @param S1    Output first-order response [K per unit eps], nt values
 * @param S2    Output second-order response [K per unit eps^2], nt values (0 if not requested)
 * @param info  Optional diagnostics
 * @param req   Optional variations for the re-anchoring solve
 * @return False (and info->ok = false) if the base state is not finite and positive, the
 *         periodic system is singular, or S1 or S2 is not finite. The caller reports it.
 */
inline bool computeDiurnalAlbedoResponse(const ThermalColumn& col, const double* T0, const double* Fs,
                                         const double* Qir, int nt, const DiurnalResponseOptions& opt,
                                         DiurnalResponseWorkspace& w, double* S1, double* S2,
                                         DiurnalResponseFaceInfo* info = nullptr,
                                         const DiurnalSolveRequest& req = DiurnalSolveRequest()) {
    const size_t N = col.layers();
    const size_t Ni = N - 2;                         // interior (state) nodes
    const size_t E = N - 1;                          // interfaces
    const size_t ns = static_cast<size_t>(std::max(1, opt.substeps));
    const size_t ntu = static_cast<size_t>(nt);
    const size_t nsteps = ntu * ns;
    const size_t L = nsteps + 1;                     // substep levels of one period
    const double dt = col.period_s / static_cast<double>(nsteps);
    const double es = col.emissivity * col.sigma;
    DiurnalResponseFaceInfo local;
    DiurnalResponseFaceInfo& inf = info ? *info : local;
    inf = DiurnalResponseFaceInfo();

    w.dz.resize(E); w.wv.assign(N, 0.0);
    for (size_t i = 0; i < E; ++i) w.dz[i] = col.z[i + 1] - col.z[i];
    for (size_t i = 1; i + 1 < N; ++i) w.wv[i] = 0.5 * (w.dz[i - 1] + w.dz[i]);
    const double* dz = w.dz.data();
    const double* wv = w.wv.data();

    // Periodic linear interpolation of a per-epoch series at substep level s.
    auto interp = [&](const double* v, size_t s) -> double {
        const size_t sm = s % nsteps, q = sm / ns, r = sm % ns;
        const double f = static_cast<double>(r) / static_cast<double>(ns);
        const double a = v[q], b = v[(q + 1) % ntu];
        return a + f * (b - a);
    };
    auto kOf = [&](size_t i, double T) { return col.kc[i] * (1.0 + col.R350 * T * T * T); };

    // Thomas solve of the tridiagonal system (a, b, c) with right side d over N rows into x
    // (scratch cc, dd)
    auto thomas = [&](const double* a, const double* b, const double* c, const double* d, double* x) {
        double* cc = w.cc.data();
        double* dd = w.dd.data();
        cc[0] = c[0] / b[0]; dd[0] = d[0] / b[0];
        for (size_t i = 1; i < N; ++i) {
            const double den = b[i] - a[i] * cc[i - 1];
            cc[i] = c[i] / den;
            dd[i] = (d[i] - a[i] * dd[i - 1]) / den;
        }
        x[N - 1] = dd[N - 1];
        for (size_t i = N - 1; i-- > 0;) x[i] = dd[i] - cc[i] * x[i + 1];
    };
    w.a.resize(N); w.b.resize(N); w.c.resize(N); w.d.resize(N); w.cc.resize(N); w.dd.resize(N);
    w.T.resize(N); w.Told.resize(N);

    // ---------------------------------------------------------------------------
    // 1. Base state: surface held at T0(t), Crank-Nicolson interior with properties
    //    at the old time level (the engine's scheme), bottom flux Qb. The last of the
    //    base_cycles periods is kept. The start is the mean of T0 plus the linear
    //    geothermal gradient Qb z/kc.
    // ---------------------------------------------------------------------------
    w.Tb.assign(L * N, 0.0);
    {
        double mean = 0.0;
        for (size_t t = 0; t < ntu; ++t) mean += T0[t];
        mean /= static_cast<double>(ntu);
        for (size_t i = 0; i < N; ++i) w.T[i] = mean + col.Qb * col.z[i] / col.kc[i];
        w.T[0] = interp(T0, 0);
    }
    const int cycles = std::max(1, opt.base_cycles);
    for (int cyc = 0; cyc < cycles; ++cyc) {
        const bool keep = (cyc == cycles - 1);
        if (keep) std::copy(w.T.begin(), w.T.end(), w.Tb.begin());
        for (size_t s = 0; s < nsteps; ++s) {
            w.Told = w.T;
            const double* To = w.Told.data();
            w.a[0] = 0.0; w.b[0] = 1.0; w.c[0] = 0.0; w.d[0] = interp(T0, s + 1);
            for (size_t i = 1; i + 1 < N; ++i) {
                const double klo = kOf(i - 1, To[i - 1]) / dz[i - 1];
                const double khi = kOf(i, To[i]) / dz[i];
                const double m = wv[i] * col.rho[i] * col.cp(To[i]) / dt;
                w.a[i] = -0.5 * klo;
                w.b[i] = m + 0.5 * (klo + khi);
                w.c[i] = -0.5 * khi;
                w.d[i] = m * To[i] + 0.5 * (klo * (To[i - 1] - To[i]) + khi * (To[i + 1] - To[i]));
            }
            const double kb = kOf(N - 2, To[N - 2]) / dz[N - 2];
            w.a[N - 1] = -kb; w.b[N - 1] = kb; w.c[N - 1] = 0.0; w.d[N - 1] = col.Qb;
            thomas(w.a.data(), w.b.data(), w.c.data(), w.d.data(), w.T.data());
            if (keep) std::copy(w.T.begin(), w.T.end(), w.Tb.begin() + (s + 1) * N);
        }
    }
    for (double v : w.Tb) {
        if (!std::isfinite(v) || !(v > 0.0)) { inf.ok = false; return false; }
    }

    // Energy-balance diagnostic at the output epochs, with a two-point surface gradient
    {
        double ss = 0.0, scale = 0.0;
        for (size_t t = 0; t < ntu; ++t) {
            const double* Tz = &w.Tb[t * ns * N];
            const double q = Fs[t] + (Qir ? Qir[t] : 0.0);
            const double res = q + kOf(0, Tz[0]) * (Tz[1] - Tz[0]) / dz[0] - es * Tz[0] * Tz[0] * Tz[0] * Tz[0];
            ss += res * res;
            scale = std::max(scale, std::max(q, es * Tz[0] * Tz[0] * Tz[0] * Tz[0]));
        }
        inf.balance_rms = std::sqrt(ss / static_cast<double>(ntu));
        inf.balance_scale = scale;
    }
    if (req.residual_levels) {
        req.residual_levels->resize(L);
        for (size_t s = 0; s < L; ++s) {
            const double* Tz = &w.Tb[s * N];
            const double q = interp(Fs, s) + (Qir ? interp(Qir, s) : 0.0);
            (*req.residual_levels)[s] = q + kOf(0, Tz[0]) * (Tz[1] - Tz[0]) / dz[0]
                                        - es * Tz[0] * Tz[0] * Tz[0] * Tz[0];
        }
    }
    if (req.residual_only) return true;

    // ---------------------------------------------------------------------------
    // 2. Per-level linearization coefficients on the base state.
    //    Interface flux F_i = kc_i (1 + R u^3)(v - u)/dz_i, u = T_i, v = T_{i+1}
    //    (i = 0..N-2). First variation dF_i = A_i th_i + B_i th_{i+1}, second variation
    //    F''_i[s,s] = Fuu_i s_i^2 + 2 Fuv_i s_i s_{i+1} (d^2F/dv^2 = 0). Also the
    //    tridiagonal factors of the step matrix at each level, shared by every column
    //    and every march.
    // ---------------------------------------------------------------------------
    w.A.resize(L * E); w.B.resize(L * E); w.Fuu.resize(L * E); w.Fuv.resize(L * E);
    w.C.resize(L * N); w.dcp.resize(L * N); w.H.resize(L);
    w.fden.resize(L * N); w.fcc.resize(L * N); w.flo.resize(L * N);
    for (size_t s = 0; s < L; ++s) {
        const double* Tz = &w.Tb[s * N];
        for (size_t i = 0; i < E; ++i) {
            const double u = Tz[i], v = Tz[i + 1], R = col.R350, kc = col.kc[i] / dz[i];
            const double g = 1.0 + R * u * u * u;
            w.A[s * E + i] = kc * (3.0 * R * u * u * (v - u) - g);
            w.B[s * E + i] = kc * g;
            w.Fuu[s * E + i] = kc * (6.0 * R * u * (v - u) - 6.0 * R * u * u);
            w.Fuv[s * E + i] = kc * 3.0 * R * u * u;
        }
        for (size_t i = 0; i < N; ++i) {
            w.C[s * N + i] = col.cp(Tz[i]);
            w.dcp[s * N + i] = col.dcp(Tz[i]);
        }
        w.H[s] = 4.0 * es * Tz[0] * Tz[0] * Tz[0];
        // Rows at level s: surface (H - A0) th0 - B0 th1 with H = 4 eps sigma T^3,
        // interior Crank-Nicolson, bottom A th_{N-2} + B th_{N-1} (fixed Qb, zero flux change)
        const double* A = &w.A[s * E];
        const double* B = &w.B[s * E];
        double* lo = &w.flo[s * N];
        double* den = &w.fden[s * N];
        double* cc = &w.fcc[s * N];
        double up;
        lo[0] = 0.0; den[0] = w.H[s] - A[0]; up = -B[0]; cc[0] = up / den[0];
        for (size_t i = 1; i < N; ++i) {
            double di;
            if (i + 1 < N) {
                const double m = wv[i] * col.rho[i] / dt;
                lo[i] = 0.5 * A[i - 1];
                di = m * w.C[s * N + i] - 0.5 * (A[i] - B[i - 1]);
                up = -0.5 * B[i];
            } else {
                lo[i] = A[N - 2]; di = B[N - 2]; up = 0.0;
            }
            den[i] = di - lo[i] * cc[i - 1];
            cc[i] = up / den[i];
        }
    }

    // ---------------------------------------------------------------------------
    // 3. The linear stepper for ncol columns stored node-major, X[i * ncol + k].
    //    Each step is Crank-Nicolson in the flux variation, with the enthalpy
    //    variation cp th. Column-specific forcing (level s, column k):
    //      surf(s, k)    surface-row source      bot(s, k)     bottom-row source
    //      flux(s, i, k) extra interface flux    ent(s, i, k)  extra enthalpy
    // ---------------------------------------------------------------------------
    auto completeBoundary = [&](double* X, size_t ncol, size_t s, auto&& surf, auto&& bot) {
        const double* A = &w.A[s * E];
        const double* B = &w.B[s * E];
        for (size_t k = 0; k < ncol; ++k) {
            X[k] = (surf(s, k) + B[0] * X[ncol + k]) / (w.H[s] - A[0]);
            X[(N - 1) * ncol + k] = (bot(s, k) - A[N - 2] * X[(N - 2) * ncol + k]) / B[N - 2];
        }
    };
    auto step = [&](std::vector<double>& Xv, size_t ncol, size_t s, auto&& surf, auto&& bot,
                    auto&& flux, auto&& ent) {
        const double* X = Xv.data();
        const size_t s1 = s + 1;
        const double* A0 = &w.A[s * E];
        const double* B0 = &w.B[s * E];
        const double* C0 = &w.C[s * N];
        const double* lo = &w.flo[s1 * N];
        const double* den = &w.fden[s1 * N];
        const double* cc = &w.fcc[s1 * N];
        w.Xn.resize(N * ncol);
        double* Xn = w.Xn.data();
        for (size_t k = 0; k < ncol; ++k) Xn[k] = surf(s1, k) / den[0];
        for (size_t i = 1; i + 1 < N; ++i) {
            const double m = wv[i] * col.rho[i] / dt;
            for (size_t k = 0; k < ncol; ++k) {
                const double th_m = X[(i - 1) * ncol + k], th = X[i * ncol + k], th_p = X[(i + 1) * ncol + k];
                const double dFhi = A0[i] * th + B0[i] * th_p;
                const double dFlo = A0[i - 1] * th_m + B0[i - 1] * th;
                const double r = m * (C0[i] * th + ent(s, i, k) - ent(s1, i, k))
                                 + 0.5 * (dFhi - dFlo)
                                 + 0.5 * (flux(s, i, k) - flux(s, i - 1, k) + flux(s1, i, k) - flux(s1, i - 1, k));
                Xn[i * ncol + k] = (r - lo[i] * Xn[(i - 1) * ncol + k]) / den[i];
            }
        }
        for (size_t k = 0; k < ncol; ++k)
            Xn[(N - 1) * ncol + k] = (bot(s1, k) - lo[N - 1] * Xn[(N - 2) * ncol + k]) / den[N - 1];
        for (size_t i = N - 1; i-- > 0;)
            for (size_t k = 0; k < ncol; ++k) Xn[i * ncol + k] -= cc[i] * Xn[(i + 1) * ncol + k];
        Xv.swap(w.Xn);
    };
    auto zero2 = [](size_t, size_t) { return 0.0; };
    auto zero3 = [](size_t, size_t, size_t) { return 0.0; };

    // ---------------------------------------------------------------------------
    // 4. S1: one period of Ni homogeneous columns (unit initial states) gives the
    //    monodromy matrix M, and one column from zero forced by Fs gives b1. The
    //    periodic initial state solves (I - M) x = b1.
    // ---------------------------------------------------------------------------
    const size_t nc = Ni + 1;
    w.X.assign(N * nc, 0.0);
    for (size_t k = 0; k < Ni; ++k) w.X[(k + 1) * nc + k] = 1.0;
    auto force1 = [&](size_t s) {
        if (req.residual_target) return (*req.residual_levels)[s] - req.residual_target[s];
        return req.surf_levels ? req.surf_levels[s] : interp(Fs, s);
    };
    auto surf1 = [&](size_t s, size_t k) { return (k == Ni) ? force1(s) : 0.0; };
    completeBoundary(w.X.data(), nc, 0, surf1, zero2);
    for (size_t s = 0; s < nsteps; ++s) step(w.X, nc, s, surf1, zero2, zero3, zero3);
    w.IM.resize(Ni * Ni); w.b1.resize(Ni); w.b2.resize(Ni);
    for (size_t i = 0; i < Ni; ++i) {
        for (size_t k = 0; k < Ni; ++k) w.IM[i * Ni + k] = ((i == k) ? 1.0 : 0.0) - w.X[(i + 1) * nc + k];
        w.b1[i] = w.X[(i + 1) * nc + Ni];
    }
    if (!detail::denseFactor(w.IM, Ni, w.piv)) { inf.ok = false; return false; }
    detail::denseLuSolve(w.IM, w.piv, w.b1, Ni);   // periodic S1 interior at t = 0

    // ---------------------------------------------------------------------------
    // 5. March S1 from its periodic state and store it. Then S2: the solution from
    //    zero forced by the second-order terms over one period, its periodic state
    //    from the same factors of I - M, and the output march.
    // ---------------------------------------------------------------------------
    w.S1t.resize(L * N);
    auto surfS = [&](size_t s, size_t) { return force1(s); };
    w.Y.assign(N, 0.0);
    for (size_t i = 0; i < Ni; ++i) w.Y[i + 1] = w.b1[i];
    completeBoundary(w.Y.data(), 1, 0, surfS, zero2);
    std::copy(w.Y.begin(), w.Y.end(), w.S1t.begin());
    for (size_t s = 0; s < nsteps; ++s) {
        step(w.Y, 1, s, surfS, zero2, zero3, zero3);
        std::copy(w.Y.begin(), w.Y.end(), w.S1t.begin() + (s + 1) * N);
    }
    const double* S1t = w.S1t.data();
    if (!req.want_s2) {
        for (size_t t = 0; t < ntu; ++t) { S1[t] = S1t[t * ns * N]; S2[t] = 0.0; }
        return true;
    }
    auto F2 = [&](size_t s, size_t i) {
        const double u = S1t[s * N + i], v = S1t[s * N + i + 1];
        return w.Fuu[s * E + i] * u * u + 2.0 * w.Fuv[s * E + i] * u * v;
    };
    auto surf2 = [&](size_t s, size_t) {
        const double u = S1t[s * N], Ts = w.Tb[s * N];
        return F2(s, 0) - 12.0 * es * Ts * Ts * u * u;
    };
    auto bot2 = [&](size_t s, size_t) { return -F2(s, N - 2); };
    auto flux2 = [&](size_t s, size_t i, size_t) { return F2(s, i); };
    auto ent2 = [&](size_t s, size_t i, size_t) { const double u = S1t[s * N + i]; return w.dcp[s * N + i] * u * u; };
    w.Z.assign(N, 0.0);
    completeBoundary(w.Z.data(), 1, 0, surf2, bot2);
    for (size_t s = 0; s < nsteps; ++s) step(w.Z, 1, s, surf2, bot2, flux2, ent2);
    for (size_t i = 0; i < Ni; ++i) w.b2[i] = w.Z[i + 1];
    detail::denseLuSolve(w.IM, w.piv, w.b2, Ni);   // periodic S2 interior at t = 0
    std::fill(w.Z.begin(), w.Z.end(), 0.0);
    for (size_t i = 0; i < Ni; ++i) w.Z[i + 1] = w.b2[i];
    completeBoundary(w.Z.data(), 1, 0, surf2, bot2);
    S2[0] = w.Z[0];
    for (size_t s = 0; s + 1 < nsteps; ++s) {
        step(w.Z, 1, s, surf2, bot2, flux2, ent2);
        if ((s + 1) % ns == 0) S2[(s + 1) / ns] = w.Z[0];
    }
    for (size_t t = 0; t < ntu; ++t) S1[t] = S1t[t * ns * N];

    inf.min_g1 = 1e300; inf.max_g1 = -1e300;
    for (size_t t = 0; t < ntu; ++t) {
        if (!std::isfinite(S1[t]) || !std::isfinite(S2[t])) { inf.ok = false; return false; }
        inf.max_abs_s1 = std::max(inf.max_abs_s1, std::abs(S1[t]));
        const double g = S1[t] / T0[t];
        inf.min_g1 = std::min(inf.min_g1, g);
        inf.max_g1 = std::max(inf.max_g1, g);
    }
    return true;
}

/** Log-variable coefficients g1 = S1/T0 and g2 = (S1 + S2)/T0 - g1^2 (see the file header). */
inline void diurnalLogCoefficients(const double* T0, const double* S1, const double* S2, int nt,
                                   float* g1, float* g2) {
    for (int t = 0; t < nt; ++t) {
        const double a = S1[t] / T0[t];
        g1[t] = static_cast<float>(a);
        g2[t] = static_cast<float>((S1[t] + S2[t]) / T0[t] - a * a);
    }
}

/** T = T0 exp(xi g1 + (xi^2/2) g2), xi = ln r, for the absorbed-solar ratio r = (1 - A_new)/(1 - A_ref). */
inline double diurnalResponseTemperature(double T0, float g1, float g2, double r) {
    const double xi = std::log(r);
    return T0 * std::exp(xi * (static_cast<double>(g1) + 0.5 * xi * static_cast<double>(g2)));
}

/** Minimum base-state reconstruction cycles of the re-anchoring solves (see solveDiurnalAnchor). */
constexpr int kDiurnalAnchorBaseCycles = 16;

/** Per-anchor diagnostics of solveDiurnalAnchor(). */
struct DiurnalAnchorInfo {
    bool ok = false;
    int iterations = 0;          // Newton iterations used
    double last_step_K = 0.0;    // max |correction| of the last iteration
};

/**
 * @brief Periodic surface temperature at absorbed-solar ratio r, and the log coefficients about it.
 *
 * Used to re-anchor the second-order law when |ln r| grows beyond its accurate range. The
 * caller then applies T = T_a exp(xi' g1 + (xi'^2/2) g2) with xi' = ln(r'/r).
 * The equation solved at every substep level is residual(T; r) = residual(T0; 1), with
 * residual = r Fs + Qir + k dT/dz|0 - eps sigma T^4 on the base state reconstructed from
 * the surface curve. The right side is the thermal run's own residual on this column, the
 * mismatch between the engine's and this column's discretization. The solution therefore
 * reproduces T0 at r = 1, and the mismatch cancels in T(r) - T0. Each Newton iteration
 * solves the periodic tangent problem forced by the residual difference.
 *
 * @param col       Conduction column
 * @param T0        Thermal-run surface temperature [K], nt values
 * @param Fs        Absorbed solar flux of the thermal run [W m^-2], nt values
 * @param Qir       Albedo-independent absorbed flux [W m^-2], nt values, or null
 * @param nt        Number of epochs over one period
 * @param r         Absorbed-solar ratio (1 - A_new)/(1 - A_ref), > 0
 * @param T_guess   Starting surface temperature [K], nt values (for example the law's prediction)
 * @param opt       Discretization (base_cycles is raised to kDiurnalAnchorBaseCycles)
 * @param w         Scratch arrays
 * @param T_out     Output anchored surface temperature [K], nt values
 * @param g1        Output first log coefficient, nt values
 * @param g2        Output second log coefficient, nt values
 * @param ai        Optional diagnostics
 * @param max_iter  Maximum Newton iterations
 * @param tol_K     Convergence test on the largest correction [K]
 * @return False if a solve fails, a temperature is not finite and positive, or the last
 *         correction is not below tol_K.
 */
inline bool solveDiurnalAnchor(const ThermalColumn& col, const double* T0, const double* Fs,
                               const double* Qir, int nt, double r, const double* T_guess,
                               const DiurnalResponseOptions& opt, DiurnalResponseWorkspace& w,
                               double* T_out, float* g1, float* g2, DiurnalAnchorInfo* ai = nullptr,
                               int max_iter = 12, double tol_K = 1e-5) {
    DiurnalAnchorInfo local;
    DiurnalAnchorInfo& info = ai ? *ai : local;
    info = DiurnalAnchorInfo();
    const size_t ntu = static_cast<size_t>(nt);
    // Far from the thermal run the deep mean of the base state shifts by several kelvin,
    // and the slow deep mode of a short reconstruction is not converged. Its error enters
    // the residual difference, so the anchor solves use at least 16 cycles.
    DiurnalResponseOptions aopt = opt;
    aopt.base_cycles = std::max(opt.base_cycles, kDiurnalAnchorBaseCycles);
    std::vector<double> res1, res, Fr(ntu), S1(ntu), S2(ntu);
    DiurnalSolveRequest q0;
    q0.residual_only = true;
    q0.residual_levels = &res1;
    if (!computeDiurnalAlbedoResponse(col, T0, Fs, Qir, nt, aopt, w, S1.data(), S2.data(), nullptr, q0))
        return false;
    for (size_t t = 0; t < ntu; ++t) { Fr[t] = r * Fs[t]; T_out[t] = T_guess[t]; }
    for (int it = 0; it < max_iter; ++it) {
        DiurnalSolveRequest q;
        q.residual_levels = &res;
        q.residual_target = res1.data();
        q.want_s2 = false;
        if (!computeDiurnalAlbedoResponse(col, T_out, Fr.data(), Qir, nt, aopt, w, S1.data(), S2.data(), nullptr, q))
            return false;
        double step = 0.0;
        for (size_t t = 0; t < ntu; ++t) {
            T_out[t] += S1[t];
            step = std::max(step, std::abs(S1[t]));
            if (!std::isfinite(T_out[t]) || !(T_out[t] > 0.0)) return false;
        }
        info.iterations = it + 1;
        info.last_step_K = step;
        if (step < tol_K) break;
    }
    if (!(info.last_step_K < tol_K)) return false;
    if (!computeDiurnalAlbedoResponse(col, T_out, Fr.data(), Qir, nt, aopt, w, S1.data(), S2.data()))
        return false;
    diurnalLogCoefficients(T_out, S1.data(), S2.data(), nt, g1, g2);
    info.ok = true;
    return true;
}

}  // namespace exosphere
}  // namespace ptm

#endif  // PTM_EXOSPHERE_DIURNAL_ALBEDO_RESPONSE_H
