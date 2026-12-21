/**
 * @file eq_seed.cpp
 * @brief Spin-up seed: lumped surface anchor, Kirchhoff depth profile and seasonal correction.
 */
#include "eq_seed.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>

#include "thermal_model.h"   // ABSOLUTE_ZERO_K

namespace thermal {

namespace {
// Lower case, with '_', '-' and spaces removed
std::string normalizeKey(const std::string& s) {
    std::string v;
    v.reserve(s.size());
    for (char c : s) {
        if (c == '_' || c == '-' || c == ' ') continue;
        v.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return v;
}
}  // namespace

bool parseEqSeedMode(const std::string& s, EqSeedMode& out) {
    const std::string v = normalizeKey(s);
    if (v.empty() || v == "physical" || v == "default" || v == "perface") {
        out = EqSeedMode::Physical;
        return true;
    }
    if (v == "legacy" || v == "historical") {
        out = EqSeedMode::Legacy;
        return true;
    }
    return false;
}

bool parseEqSeedAnchor(const std::string& s, EqSeedAnchor& out) {
    const std::string v = normalizeKey(s);
    if (v.empty() || v == "lumped" || v == "default" || v == "derived") {
        out = EqSeedAnchor::Lumped;
        return true;
    }
    if (v == "warm" || v == "warmbracket" || v == "t4" || v == "legacy") {
        out = EqSeedAnchor::Warm;
        return true;
    }
    return false;
}

const char* eqSeedAnchorStatusName(EqSeedAnchorStatus s) {
    switch (s) {
        case EqSeedAnchorStatus::WarmRequested:            return "warm-requested";
        case EqSeedAnchorStatus::NoForcingSeries:          return "no-forcing-series";
        case EqSeedAnchorStatus::Lumped:                   return "lumped";
        case EqSeedAnchorStatus::LumpedInputLimited:       return "lumped-input-limited";
        case EqSeedAnchorStatus::LumpedTwoTimescale:       return "lumped-two-timescale";
        case EqSeedAnchorStatus::ZeroSwing:                return "zero-swing";
        case EqSeedAnchorStatus::FallbackTwoTimescale:     return "fallback-two-timescale";
        case EqSeedAnchorStatus::FallbackRadiationCoupled: return "fallback-radiation-coupled";
        case EqSeedAnchorStatus::FallbackLatentHeat:       return "fallback-latent-heat";
        case EqSeedAnchorStatus::FallbackNonUniformSamples: return "fallback-nonuniform-samples";
        case EqSeedAnchorStatus::FallbackFewLitSamples:    return "fallback-few-lit-samples";
        case EqSeedAnchorStatus::FallbackShortSpan:        return "fallback-short-span";
        case EqSeedAnchorStatus::FallbackBadProperties:    return "fallback-bad-properties";
        case EqSeedAnchorStatus::FallbackNotConverged:     return "fallback-not-converged";
    }
    return "unknown";
}

// Power spectrum of a real series of any length. A forcing series has however
// many samples the run provides, so n is general. A power of two uses radix-2.
// Any other n uses Bluestein's chirp-z algorithm with a radix-2 transform of
// length >= 2n - 1, so the cost is O(n log n) for every n, including primes.
// The plan is cached per thread for the last n, since all facets of a mesh
// share it.
namespace {

using cplx = std::complex<double>;

// In-place radix-2 FFT of length m (a power of two). The inverse is scaled by 1/m.
void fftPow2(cplx* a, int m, bool inverse) {
    // Bit-reversal permutation
    for (int i = 1, j = 0; i < m; ++i) {
        int bit = m >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= m; len <<= 1) {
        const double ang = (inverse ? 2.0 : -2.0) * M_PI / static_cast<double>(len);
        const cplx wl(std::cos(ang), std::sin(ang));
        for (int i = 0; i < m; i += len) {
            cplx w(1.0, 0.0);
            for (int j = 0; j < len / 2; ++j) {
                const cplx u = a[i + j];
                const cplx v = a[i + j + len / 2] * w;
                a[i + j]             = u + v;
                a[i + j + len / 2]   = u - v;
                w *= wl;
            }
        }
    }
    if (inverse) {
        const double s = 1.0 / static_cast<double>(m);
        for (int i = 0; i < m; ++i) a[i] *= s;
    }
}

// Bluestein plan: the chirp and the FFT of the kernel. Both depend only on n.
struct BluesteinPlan {
    int n = 0, m = 0;
    std::vector<cplx> chirp;   // w[j] = exp(-i*pi*j^2/n), j < n
    std::vector<cplx> bfft;    // FFT of the kernel
};

// Plan for length n, rebuilt only when n changes on this thread
const BluesteinPlan& bluesteinPlan(int n) {
    static thread_local BluesteinPlan plan;
    if (plan.n == n) return plan;
    int m = 1;
    while (m < 2 * n - 1) m <<= 1;
    plan.n = n;
    plan.m = m;
    plan.chirp.assign(n, cplx(0.0, 0.0));
    for (int j = 0; j < n; ++j) {
        // exp(-i pi j^2/n) has period 2n in j^2, so j^2 is reduced mod 2n to
        // avoid overflow and loss of precision in the angle
        const long long jj = (static_cast<long long>(j) * j) % (2LL * n);
        const double ang = -M_PI * static_cast<double>(jj) / static_cast<double>(n);
        plan.chirp[j] = cplx(std::cos(ang), std::sin(ang));
    }
    plan.bfft.assign(m, cplx(0.0, 0.0));
    plan.bfft[0] = std::conj(plan.chirp[0]);
    for (int j = 1; j < n; ++j) {
        plan.bfft[j]     = std::conj(plan.chirp[j]);
        plan.bfft[m - j] = std::conj(plan.chirp[j]);
    }
    fftPow2(plan.bfft.data(), m, /*inverse=*/false);
    return plan;
}

// Discrete Fourier transform X[k] = sum_j x[j] exp(-2 pi i j k/n), k = 0..n-1
void dftAny(const double* x, std::size_t stride, int n, std::vector<cplx>& X) {
    X.assign(n, cplx(0.0, 0.0));
    if (n <= 0) return;
    if (n == 1) { X[0] = cplx(x[0], 0.0); return; }
    if ((n & (n - 1)) == 0) {                       // power of two
        for (int j = 0; j < n; ++j) X[j] = cplx(x[static_cast<std::size_t>(j) * stride], 0.0);
        fftPow2(X.data(), n, /*inverse=*/false);
        return;
    }
    const BluesteinPlan& p = bluesteinPlan(n);
    static thread_local std::vector<cplx> a;
    a.assign(p.m, cplx(0.0, 0.0));
    for (int j = 0; j < n; ++j)
        a[j] = cplx(x[static_cast<std::size_t>(j) * stride], 0.0) * p.chirp[j];
    fftPow2(a.data(), p.m, /*inverse=*/false);
    for (int j = 0; j < p.m; ++j) a[j] *= p.bfft[j];
    fftPow2(a.data(), p.m, /*inverse=*/true);
    for (int k = 0; k < n; ++k) X[k] = a[k] * p.chirp[k];
}

}  // namespace

void eqSeedOneSidedPower(const double* x, std::size_t stride, int n,
                         std::vector<double>& P_out) {
    const int nb = (n > 0) ? (n / 2 + 1) : 0;
    P_out.assign(std::max(0, nb), 0.0);
    if (n <= 1 || x == nullptr) return;
    static thread_local std::vector<cplx> X;
    dftAny(x, stride, n, X);
    const double inv = 1.0 / static_cast<double>(n);
    for (int k = 1; k < nb; ++k) {
        const cplx c = X[k] * inv;
        P_out[k] = 2.0 * std::norm(c);
    }
    // For even n the Nyquist bin has no mirror and is counted once, so that
    // sum_{k>=1} P_k equals the variance
    if (n % 2 == 0) P_out[nb - 1] *= 0.5;
    P_out[0] = 0.0;   // the mean is not used
}

// Layered surface admittance
namespace {

// Complex tanh. For |Re(v)| > 20 the layer is thermally thick and tanh is +-1
// to double precision. std::tanh there can overflow in its exponentials, and
// deep layers often reach this range.
cplx guardedTanh(const cplx& v) {
    const double re = v.real();
    if (re > 20.0)  return cplx(1.0, 0.0);
    if (re < -20.0) return cplx(-1.0, 0.0);
    return std::tanh(v);
}

// cp(T) = cp0 + sum_j cp_coeff[j] T^(j+1) [J kg^-1 K^-1] (Hayne et al., 2017, Eq. A6)
double heatCapacityAt(const EqSeedForcing& fc, double T) {
    double cp = fc.cp0;
    double Tp = T;
    for (int j = 0; j < fc.n_cp_coeff; ++j) {
        cp += fc.cp_coeff[j] * Tp;
        Tp *= T;
    }
    return cp;
}

// k(T) at a node for the column's conductivity law [W m^-1 K^-1]
double conductivityAt(const EqSeedInput& in, int node, double T) {
    if (in.cond == ConductivityModel::Martinez2021)
        return martinezK(T, in.rho ? in.rho[node] : 0.0);
    return hayneK(T, in.kc ? in.kc[node] : 0.0, in.R350);
}

}  // namespace

double eqSeedKirchhoffGInv(double G, double R4) {
    if (!(R4 > 0.0)) return G;                 // chi = 0: G(T) = T
    if (!(G > 0.0)) return G;
    // f(T) = T + R4 T^4 - G is increasing and convex and f(G) = R4 G^4 >= 0,
    // so Newton iteration from T = G decreases monotonically to the root
    // without overshoot
    double T = G;
    for (int it = 0; it < 60; ++it) {
        const double T2 = T * T;
        const double f  = T + R4 * T2 * T2 - G;
        const double df = 1.0 + 4.0 * R4 * T2 * T;
        const double dT = f / df;
        T -= dT;
        if (std::fabs(dT) <= 1e-15 * std::fabs(T)) break;
    }
    return T;
}

double eqSeedGammaEff(const EqSeedInput& in, const EqSeedForcing& fc,
                      double omega, double T_ref) {
    if (in.n < 2 || in.z == nullptr || !(omega > 0.0)) return -1.0;
    const double cp = heatCapacityAt(fc, T_ref);
    if (!(cp > 0.0)) return -1.0;               // the caller reports FallbackBadProperties

    // Layer j spans nodes j and j+1. Its properties are the means of the two
    // nodes, a second-order estimate at the layer center for a graded column.
    // The conductive profile uses the shallower node instead, to match the
    // solver's stencil, but here that would bias Gamma_eff toward the surface.
    const int ncell = in.n - 1;
    cplx Y(0.0, 0.0);
    bool have = false;
    for (int j = ncell - 1; j >= 0; --j) {
        const double d = in.z[j + 1] - in.z[j];
        if (!(d > 0.0)) continue;
        const double k_lo = conductivityAt(in, j, T_ref);
        const double k_hi = conductivityAt(in, j + 1, T_ref);
        const double k    = 0.5 * (k_lo + k_hi);
        const double rho  = in.rho ? 0.5 * (in.rho[j] + in.rho[j + 1]) : 0.0;
        if (!(k > 0.0) || !(rho > 0.0)) continue;
        const cplx g  = std::sqrt(cplx(0.0, omega * rho * cp / k));
        const cplx Yl = k * g;                    // = sqrt(i omega rho cp k)
        if (!have) { Y = Yl; have = true; }       // deepest valid layer taken as semi-infinite
        const cplx t   = guardedTanh(g * d);
        const cplx num = Y + Yl * t;
        const cplx den = Yl + Y * t;
        if (std::abs(den) <= 0.0) continue;
        Y = Yl * num / den;
    }
    if (!have) return -1.0;
    const double gam = std::abs(Y) / std::sqrt(omega);
    return std::isfinite(gam) ? gam : -1.0;
}

// Lumped-substrate anchor
namespace {

// Implementation of eqSeedLumpedAnchor(). u holds the sample deviations
// T_i - T_d. With warm_start, u and Td0 come from the previous (G, T_d) pass,
// so later passes of the closure need only a few Newton steps.
double lumpedAnchorImpl(const double* F, std::size_t stride, int n,
                        double Qb, double eps, double sigma, double G,
                        double* T_warm_out, double* T_cold_out, int* iters_out,
                        std::vector<double>& u, bool warm_start, double Td0) {
    if (iters_out) *iters_out = -1;
    if (F == nullptr || n <= 0) return -1.0;
    const double a = eps * sigma;
    if (!(a > 0.0)) return -1.0;
    if (!(Qb >= 0.0)) Qb = 0.0;
    if (!(G >= 0.0))  G  = 0.0;

    const double inv_n = 1.0 / static_cast<double>(n);
    double sumF = 0.0, sumTc = 0.0;
    for (int i = 0; i < n; ++i) {
        double Fi = F[static_cast<std::size_t>(i) * stride];
        if (!(Fi >= 0.0)) Fi = 0.0;            // negative or NaN
        sumF  += Fi;
        sumTc += std::sqrt(std::sqrt((Fi + Qb) / a));
    }
    const double T_warm = std::sqrt(std::sqrt((sumF * inv_n + Qb) / a));
    const double T_cold = sumTc * inv_n;
    if (T_warm_out) *T_warm_out = T_warm;
    if (T_cold_out) *T_cold_out = T_cold;
    if (!std::isfinite(T_warm)) return -1.0;

    // Newton iteration on T_d. Each sample quartic is solved for the deviation
    // u_i = T_i - T_d:
    //     f(u)  = a (T_d + u)^4 + G u - (F_i + Qb) = 0
    //     f'(u) = 4 a (T_d + u)^3 + G
    // The outer residual and its derivative are
    //     g(T_d)  = <u_i>
    //     g'(T_d) = -<h_i/(h_i + G)>,  h_i = 4 a T_i^3
    // Both scale as 1/(h + G) for large G, so the step g/g' stays finite and
    // the limit T_w is reached to machine precision. Computing u directly,
    // not as T_i - T_d, keeps <u> free of cancellation.
    if (!warm_start || u.size() != static_cast<std::size_t>(n))
        u.assign(static_cast<std::size_t>(n), 0.0);

    double Td = warm_start ? Td0 : T_warm;
    if (!(Td > 0.0)) Td = T_warm;
    const double tol = 1e-12 * std::max(1.0, T_warm);
    int it = 0;
    bool converged = false;
    for (it = 0; it < 60; ++it) {
        double sum_u = 0.0, sum_dg = 0.0;
        for (int i = 0; i < n; ++i) {
            double Fi = F[static_cast<std::size_t>(i) * stride];
            if (!(Fi >= 0.0)) Fi = 0.0;
            const double rhs = Fi + Qb;
            double ui = u[i];
            double Ti = Td + ui;
            if (!(Ti > 0.0)) { Ti = 0.0; ui = -Td; }
            for (int k = 0; k < 60; ++k) {
                const double T3 = Ti * Ti * Ti;
                const double f  = a * T3 * Ti + G * ui - rhs;
                const double df = 4.0 * a * T3 + G;
                if (!(df > 0.0)) break;
                const double du = f / df;
                ui -= du;
                Ti  = Td + ui;
                if (Ti < 0.0) { Ti = 0.0; ui = -Td; }
                if (std::fabs(du) <= 1e-14 * std::max(1.0, std::fabs(Ti))) break;
            }
            u[i] = ui;
            const double hi = 4.0 * a * Ti * Ti * Ti;
            sum_u  += ui;
            sum_dg += hi / (hi + G);
        }
        const double gres = sum_u * inv_n;
        const double dg   = -(sum_dg * inv_n);
        if (!(dg < 0.0)) break;                 // degenerate: Td unchanged, not converged
        const double step = -gres / dg;         // = <u>/<h/(h+G)>
        Td += step;
        if (!(Td > 0.0)) Td = 0.0;
        if (std::fabs(step) <= tol) { converged = true; break; }
    }
    if (iters_out) *iters_out = converged ? (it + 1) : -1;
    return std::isfinite(Td) ? Td : -1.0;
}

}  // namespace

double eqSeedLumpedAnchor(const double* F, std::size_t stride, int n,
                          double Qb, double eps, double sigma, double G,
                          double* T_warm_out, double* T_cold_out,
                          int* iters_out) {
    static thread_local std::vector<double> u;
    return lumpedAnchorImpl(F, stride, n, Qb, eps, sigma, G,
                            T_warm_out, T_cold_out, iters_out,
                            u, /*warm_start=*/false, /*Td0=*/0.0);
}

// Closure of the anchor: G from the variance match, then T_d for that G,
// iterated to a fixed point.
namespace {

// Gamma_eff and h = 4 eps sigma T_d^3 depend on T_d, so the (G, T_d) passes are
// iterated until T_d changes by less than kAnchorPropertyTolK. Usually 3-4
// passes. kAnchorPropertyMax is the limit before FallbackNotConverged.
constexpr int    kAnchorPropertyMax   = 12;
constexpr double kAnchorPropertyTolK  = 1e-7;   // [K]

// Normalized surface-temperature spectrum from the converged anchor, passed to
// the Kirchhoff depth profile so that both use the same samples
struct KirchhoffWave {
    std::vector<double> weight;    ///< Q_n/sum(Q), indexed by bin n >= 1
    double omega1 = 0.0;           ///< angular frequency of bin 1 [rad s^-1]
    bool   valid  = false;
};

// Lumped anchor T_d of one facet [K], with diagnostics in r and the spectrum
// in wave. Where the closure does not apply it returns T_warm_fallback and
// sets r.anchor_status to the reason.
double anchorSolve(const EqSeedInput& in, double T_warm_fallback,
                   EqSeedResult& r, KirchhoffWave* wave) {
    const EqSeedForcing& fc = *in.forcing;
    r.n_samples = fc.n_samples;
    r.span_s    = fc.span_s;
    r.cycle_s   = fc.cycle_s;

    const double a = in.emissivity * in.sigma;
    double Qb = in.Qb;
    if (!(Qb >= 0.0)) Qb = 0.0;

    if (fc.flux == nullptr || fc.n_samples <= 0 || !(a > 0.0)) {
        r.anchor_status = EqSeedAnchorStatus::NoForcingSeries;
        return T_warm_fallback;
    }
    if (fc.radiation_coupled) {
        r.anchor_status = EqSeedAnchorStatus::FallbackRadiationCoupled;
        return T_warm_fallback;
    }
    if (fc.latent_heat) {
        r.anchor_status = EqSeedAnchorStatus::FallbackLatentHeat;
        return T_warm_fallback;
    }
    if (fc.nonuniform_samples) {
        r.anchor_status = EqSeedAnchorStatus::FallbackNonUniformSamples;
        return T_warm_fallback;
    }

    // Scan the series: range, lit samples, finiteness, and the limits T_w and
    // T_c on the series' own samples. They are computed before any fallback
    // test so they are reported for every facet.
    const std::size_t st = (fc.stride > 0) ? fc.stride : 1;
    double fmin = fc.flux[0], fmax = fc.flux[0];
    int n_lit = 0;
    bool bad = false;
    double sumF = 0.0, sumTc = 0.0;
    for (int i = 0; i < fc.n_samples; ++i) {
        const double v = fc.flux[static_cast<std::size_t>(i) * st];
        if (!std::isfinite(v)) { bad = true; break; }
        if (v < fmin) fmin = v;
        if (v > fmax) fmax = v;
        if (v > 0.0) ++n_lit;
        const double vp = (v > 0.0) ? v : 0.0;
        sumF  += vp;
        sumTc += std::sqrt(std::sqrt((vp + Qb) / a));
    }
    r.n_lit_samples = n_lit;
    if (bad) {
        r.anchor_status = EqSeedAnchorStatus::FallbackBadProperties;
        return T_warm_fallback;
    }
    {
        const double inv_n = 1.0 / static_cast<double>(fc.n_samples);
        r.T_warm = std::sqrt(std::sqrt((sumF * inv_n + Qb) / a));
        r.T_cold = sumTc * inv_n;
    }

    // Constant F: T_c = T_w, so the seed keeps T_w itself rather than a Newton
    // result equal to it within round-off
    if (fmin == fmax) {
        r.anchor_status = EqSeedAnchorStatus::ZeroSwing;
        return T_warm_fallback;
    }

    // Few lit samples: the forcing shape is not resolved, so the result is
    // reported as LumpedInputLimited. T_w is used only below min_lit_samples,
    // because T_w is worse on such facets. An unlit facet (n_lit = 0) is not
    // in this case.
    const bool input_limited =
        (n_lit > 0 && n_lit < fc.input_limited_lit_samples);
    if (n_lit > 0 && n_lit < fc.min_lit_samples) {
        r.anchor_status = EqSeedAnchorStatus::FallbackFewLitSamples;
        return T_warm_fallback;
    }

    // The span must cover a cycle
    if (!(fc.span_s > 0.0)) {
        r.anchor_status = EqSeedAnchorStatus::FallbackShortSpan;
        return T_warm_fallback;
    }
    if (fc.cycle_s > 0.0 && fc.span_s < 0.9 * fc.cycle_s) {
        r.anchor_status = EqSeedAnchorStatus::FallbackShortSpan;
        return T_warm_fallback;
    }
    const double omega1 = 2.0 * M_PI / fc.span_s;   // angular frequency of bin 1

    // Forcing spectrum
    static thread_local std::vector<double> P;
    eqSeedOneSidedPower(fc.flux, st, fc.n_samples, P);
    const int nb = static_cast<int>(P.size());
    double S0 = 0.0;
    for (int k = 1; k < nb; ++k) S0 += P[k];
    if (!(S0 > 0.0)) {                              // no variance resolved
        r.anchor_status = EqSeedAnchorStatus::ZeroSwing;
        return T_warm_fallback;
    }

    // Two-timescale forcing. Bin n has angular frequency n omega1. If the span
    // covers N diurnal cycles, the diurnal frequency is bin N and lower bins
    // are longer periods. One G matches one variance, so it cannot represent
    // both. The case is always reported but T_w is used only on request
    // (refuse_two_timescale), because T_w is usually further from the cycle
    // mean.
    bool two_timescale = false;
    if (fc.cycle_s > 0.0) {
        const int n_diurnal =
            static_cast<int>(std::lround(fc.span_s / fc.cycle_s));
        if (n_diurnal >= 2) {
            double sub = 0.0;
            for (int k = 1; k < std::min(n_diurnal, nb); ++k) sub += P[k];
            r.subdiurnal_variance_fraction = sub / S0;
            two_timescale = r.subdiurnal_variance_fraction >
                            fc.max_subdiurnal_variance_fraction;
            if (two_timescale && fc.refuse_two_timescale) {
                r.anchor_status = EqSeedAnchorStatus::FallbackTwoTimescale;
                return T_warm_fallback;
            }
        }
    }

    // Closure. It starts from T_w of the series itself, not of the caller's
    // mean flux, so it is consistent with the samples it analyzes.
    static thread_local std::vector<double> u_ws;
    double Td = r.T_warm;
    double G = 0.0, gam = 0.0;
    int iters = -1, pass = 0;
    bool closed = false;
    // Fixed-point substitution Td <- Phi(Td) converges linearly. A secant step
    // on the residual Phi(Td) - Td converges faster and is replaced by plain
    // substitution whenever it would leave [T_c, T_w].
    double Td_prev = 0.0, res_prev = 0.0;
    bool have_prev = false;
    for (pass = 0; pass < kAnchorPropertyMax; ++pass) {
        gam = eqSeedGammaEff(in, fc, omega1, Td);
        if (!(gam >= 0.0)) {
            r.anchor_status = EqSeedAnchorStatus::FallbackBadProperties;
            return T_warm_fallback;
        }
        const double h = 4.0 * a * Td * Td * Td;
        double D = 0.0;
        for (int k = 1; k < nb; ++k) {
            if (P[k] <= 0.0) continue;
            const double A = gam * std::sqrt(static_cast<double>(k) * omega1);
            const double den = h * h + std::sqrt(2.0) * h * A + A * A;
            if (den > 0.0) D += P[k] / den;
        }
        G = (D > 0.0) ? (std::sqrt(S0 / D) - h) : 0.0;
        if (!(G > 0.0) || !std::isfinite(G)) G = 0.0;

        double Tw = 0.0, Tc = 0.0;
        const double Phi = lumpedAnchorImpl(fc.flux, st, fc.n_samples, Qb,
                                            in.emissivity, in.sigma, G,
                                            &Tw, &Tc, &iters,
                                            u_ws, /*warm_start=*/pass > 0, Td);
        r.T_warm = Tw;
        r.T_cold = Tc;
        if (!(Phi >= 0.0) || iters < 0) {
            r.anchor_status = EqSeedAnchorStatus::FallbackNotConverged;
            return T_warm_fallback;
        }
        const double res = Phi - Td;
        if (std::fabs(res) <= kAnchorPropertyTolK) {
            Td = Phi;
            closed = true;
            break;
        }
        double Td_next = Phi;                        // fixed-point substitution
        if (have_prev) {
            const double dres = res - res_prev;
            if (dres != 0.0) {
                const double s = Td - res * (Td - Td_prev) / dres;
                if (std::isfinite(s) && s >= Tc && s <= Tw) Td_next = s;
            }
        }
        Td_prev  = Td;
        res_prev = res;
        have_prev = true;
        Td = Td_next;
    }
    if (!closed) {
        r.anchor_status = EqSeedAnchorStatus::FallbackNotConverged;
        return T_warm_fallback;
    }
    r.G = G;
    r.gamma_eff = gam;
    r.anchor_iterations = pass + 1;

    // For finite G >= 0, T_d lies between T_c and T_w. A result outside that
    // range is an error and is not used.
    const double lo = std::min(r.T_cold, r.T_warm) - 1e-6;
    const double hi = std::max(r.T_cold, r.T_warm) + 1e-6;
    if (!(Td >= lo && Td <= hi) || !std::isfinite(Td)) {
        r.anchor_status = EqSeedAnchorStatus::FallbackNotConverged;
        return T_warm_fallback;
    }
    // Surface-temperature spectrum for the Kirchhoff depth profile.
    // Q_n = P_n/|h + Gamma_eff sqrt(n omega) e^(i pi/4)|^2 is the half-space
    // response to this facet's forcing, the denominator of the variance
    // match, here at the converged T_d.
    if (wave != nullptr) {
        const double h_f = 4.0 * a * Td * Td * Td;
        wave->weight.assign(static_cast<std::size_t>(nb), 0.0);
        double sum = 0.0;
        for (int k = 1; k < nb; ++k) {
            if (P[k] <= 0.0) continue;
            const double A   = gam * std::sqrt(static_cast<double>(k) * omega1);
            const double den = h_f * h_f + std::sqrt(2.0) * h_f * A + A * A;
            if (!(den > 0.0)) continue;
            const double q = P[k] / den;
            wave->weight[static_cast<std::size_t>(k)] = q;
            sum += q;
        }
        if (sum > 0.0 && std::isfinite(sum)) {
            const double inv = 1.0 / sum;
            for (double& w : wave->weight) w *= inv;
            wave->omega1 = omega1;
            wave->valid  = true;
        }
    }

    r.anchor_status = two_timescale ? EqSeedAnchorStatus::LumpedTwoTimescale
                    : input_limited ? EqSeedAnchorStatus::LumpedInputLimited
                                    : EqSeedAnchorStatus::Lumped;
    return Td;
}

}  // namespace

EqSeedResult eqSeedColumn(const EqSeedInput& in, double* T_out) {
    EqSeedResult r;

    // Surface anchor T_w: eps sigma T0^4 = <F> + Qb
    double F  = in.mean_absorbed_flux;
    double Qb = in.Qb;
    if (!(F  >= 0.0)) F  = 0.0;   // negative or NaN
    if (!(Qb >= 0.0)) Qb = 0.0;

    const double denom = in.emissivity * in.sigma;
    double T0 = (denom > 0.0) ? std::sqrt(std::sqrt((F + Qb) / denom)) : 0.0;
    r.T_warm   = T0;
    r.T_cold   = T0;
    r.T_anchor = T0;

    // With the facet's forcing series, replace T_w by the lumped anchor. T_w is
    // exact for <T^4> but too warm for <T> on a lit facet.
    static thread_local KirchhoffWave wave;
    wave.valid = false;
    if (in.forcing != nullptr) {
        if (in.anchor == EqSeedAnchor::Warm) {
            r.anchor_status = EqSeedAnchorStatus::WarmRequested;
            r.n_samples     = in.forcing->n_samples;
            r.span_s        = in.forcing->span_s;
            r.cycle_s       = in.forcing->cycle_s;
        } else {
            T0 = anchorSolve(in, T0, r, &wave);
            r.T_anchor = T0;
        }
    } else {
        r.anchor_status = EqSeedAnchorStatus::NoForcingSeries;
    }

    // Lower bound only. cp(T) is a polynomial fit that is <= 0 near 0 K (for
    // the Moon c0 = -3.6125), which would give an infinite or negative
    // diffusivity. A body with Qb = 0 and a facet with zero mean flux reaches
    // this. There is no upper bound, as on every solver path.
    if (!(T0 > ABSOLUTE_ZERO_K)) {
        T0 = ABSOLUTE_ZERO_K;
        r.clamped_low = true;
    }

    r.T_surface = T0;
    r.T_deep    = T0;

    if (in.n <= 0 || in.z == nullptr) {
        if (T_out && in.n > 0) {
            for (int i = 0; i < in.n; ++i) T_out[i] = T0;
        }
        return r;
    }
    if (T_out) T_out[0] = T0;

    // Kirchhoff depth profile (see eqSeedColumn() in the header). Used only
    // when the lumped anchor was used, since with T_w the correction is zero,
    // so the chi = 0 and constant-forcing cases take the plain profile below.
    // Hayne law only: the Martinez law does not factor as k_c(z) g(T). There
    // is no Qb > 0 condition, because with chi > 0 a column with Qb = 0 is
    // not isothermal.
    const double R4 = 0.25 * in.R350;
    if (R4 > 0.0 && in.cond == ConductivityModel::Hayne2017 &&
        eqSeedAnchorRan(r.anchor_status) && wave.valid && in.kc != nullptr &&
        in.rho != nullptr && in.forcing != nullptr) {
        // W(0) = <T_0^4> - <T_0>^4 = T_w^4 - T_d^4, on the anchor's samples.
        // anchorSolve() keeps T_d within 1e-6 K of [T_c, T_w], so W(0) is
        // at most slightly negative, and is set to 0 then.
        const double Tw4 = r.T_warm * r.T_warm * r.T_warm * r.T_warm;
        const double Ta4 = T0 * T0 * T0 * T0;
        const double W0  = (Tw4 > Ta4) ? (Tw4 - Ta4) : 0.0;
        const double dG0 = R4 * W0;              // surface correction in G [K]
        r.kirchhoff_surface_offset = dG0;

        const double Gsurf = eqSeedKirchhoffG(T0, R4);
        const int    nb    = static_cast<int>(wave.weight.size());
        const double omega = wave.omega1;

        double Rk   = 0.0;   // integral dz/k_c [m^2 K W^-1]
        double zeta = 0.0;   // integral dz/delta
        double T    = T0;
        bool   stalled = false;
        for (int i = 1; i < in.n; ++i) {
            const double dz   = in.z[i] - in.z[i - 1];
            const double kc_i = in.kc[i - 1];
            if (!stalled && kc_i > 0.0 && dz > 0.0) {
                Rk += dz / kc_i;
                // Local skin depth delta = sqrt(2 k/(rho cp omega)) at the
                // temperature of the node above
                const double k_i   = hayneK(T, kc_i, in.R350);
                const double cp_i  = heatCapacityAt(*in.forcing, T);
                const double rho_i = in.rho[i - 1];
                if (k_i > 0.0 && cp_i > 0.0 && rho_i > 0.0 && omega > 0.0) {
                    const double delta =
                        std::sqrt(2.0 * k_i / (rho_i * cp_i * omega));
                    if (delta > 0.0) zeta += dz / delta;
                }
            } else {
                // A non-positive k_c or dz would give an infinite gradient.
                // Rk and zeta stop growing from here down.
                stalled = true;
            }
            // d(z) = W(z)/W(0). Bin n has skin depth delta/sqrt(n), so it decays
            // as exp(-sqrt(n) zeta) in amplitude and exp(-2 sqrt(n) zeta) in variance.
            double d = 0.0;
            if (dG0 > 0.0) {
                for (int k = 1; k < nb; ++k) {
                    const double w = wave.weight[static_cast<std::size_t>(k)];
                    if (w <= 0.0) continue;
                    d += w * std::exp(-2.0 * std::sqrt(static_cast<double>(k)) * zeta);
                }
            }
            const double G = Gsurf + Qb * Rk + dG0 * (1.0 - d);
            T = eqSeedKirchhoffGInv(G, R4);
            if (!std::isfinite(T)) { T = T0; stalled = true; }
            if (T_out) T_out[i] = T;
        }
        r.kirchhoff_profile = true;
        r.T_deep = T;
        return r;
    }

    // Conductive profile dT/dz = Qb/k(T, z), integrated downward with k at the
    // shallower node of each layer, as in the solver's Crank-Nicolson stencil
    double T = T0;
    for (int i = 1; i < in.n; ++i) {
        const double dz = in.z[i] - in.z[i - 1];
        double k;
        if (in.cond == ConductivityModel::Martinez2021) {
            const double rho_i = in.rho ? in.rho[i - 1] : 0.0;
            k = martinezK(T, rho_i);
        } else {
            const double kc_i = in.kc ? in.kc[i - 1] : 0.0;
            k = hayneK(T, kc_i, in.R350);
        }
        if (k > 0.0 && dz > 0.0) {
            T += Qb * dz / k;
        }
        // k <= 0 (Martinez law with density below 1004 kg m^-3, or kc = 0)
        // would give an infinite gradient, so T is held. The caller checks the
        // density with martinezDensityIsValid().
        if (T_out) T_out[i] = T;
    }
    r.T_deep = T;
    return r;
}

double analyticSeedCyclesFromPeriods(double planet_day_s, double planet_year_s,
                                     int nyearseq) {
    if (!(planet_day_s > 0.0) || nyearseq <= 0) return 0.0;
    const double raw = static_cast<double>(nyearseq) *
                       std::round(planet_year_s / planet_day_s);
    if (raw >= 1.0) return raw;
    // year < day/2: round() gives 0. One cycle is the shortest meaningful
    // pre-conditioner, and the substitution is announced once.
    static std::atomic<bool> announced{false};
    if (!announced.exchange(true)) {
        std::cerr << "[eq-seed] NOTE: nyearseq=" << nyearseq << " x round(year/day) = "
                  << raw << " for a body whose solar day (" << (planet_day_s / 86400.0)
                  << " d) is longer than its year (" << (planet_year_s / 86400.0)
                  << " d). The legacy analytic pre-conditioner is run for ONE whole "
                     "diurnal cycle instead of zero; set thermal.analytic_seed_cycles "
                     "explicitly to choose a different length." << std::endl;
    }
    return 1.0;
}

double analyticSeedCycles(EqSeedMode mode, double explicit_cycles,
                          double planet_day_s, double planet_year_s,
                          int nyearseq) {
    if (explicit_cycles >= 0.0) return explicit_cycles;
    if (mode == EqSeedMode::Physical) return 0.0;
    if (!(planet_day_s > 0.0)) return 0.0;
    return analyticSeedCyclesFromPeriods(planet_day_s, planet_year_s, nyearseq);
}

// EqSeedRecorder
EqSeedRecorder& EqSeedRecorder::instance() {
    static EqSeedRecorder r;
    return r;
}

EqSeedRecorder::EqSeedRecorder() {
    const char* p = std::getenv("PTM_DUMP_SEED");
    if (p && *p != '\0') {
        enabled_ = true;
        path_    = p;
        std::cerr << "[eq-seed] PTM_DUMP_SEED=" << path_
                  << " -- the per-face seed will be written for cross-path"
                     " comparison." << std::endl;
    }
}

void EqSeedRecorder::reserve(std::size_t n_faces) {
    if (!enabled_) return;
    if (rows_.size() < n_faces) rows_.resize(n_faces);
}

void EqSeedRecorder::record(std::size_t face, const EqSeedInput& in,
                            const EqSeedResult& res) {
    if (!enabled_) return;
    if (face >= rows_.size()) return;   // outside the reserved rows: not recorded
    Row& r   = rows_[face];
    r.mean_flux = in.mean_absorbed_flux;
    r.Qb        = in.Qb;
    r.T_surf    = res.T_surface;
    r.T_deep    = res.T_deep;
    r.T_lowinertia = in.mean_inst_radeq_T;
    r.T_warm       = res.T_warm;
    r.T_cold       = res.T_cold;
    r.G            = res.G;
    r.gamma_eff    = res.gamma_eff;
    r.n_samples    = res.n_samples;
    r.anchor_status = res.anchor_status;
    r.kirchhoff    = res.kirchhoff_profile;
    r.kirch_offset = res.kirchhoff_surface_offset;
    r.set       = true;
}

void EqSeedRecorder::write(const std::string& tag) const {
    if (!enabled_ || rows_.empty()) return;
    // PTM_DUMP_SEED_ALL=1 keeps every seeding pass as <path>.<tag>.<pass>. A
    // radiation-coupled run seeds again in later passes, and the single file
    // at <path> keeps only the last.
    std::string out = path_;
    if (const char* all = std::getenv("PTM_DUMP_SEED_ALL"); all && all[0] == '1') {
        static int pass = 0;
        out = path_ + "." + tag + "." + std::to_string(pass++);
    }
    std::ofstream fh(out);
    if (!fh) {
        std::cerr << "[eq-seed] WARNING: cannot open '" << out
                  << "' for writing; NO seed dump produced." << std::endl;
        return;
    }
    fh << std::setprecision(17);
    fh << "# PTM3D shared equilibration seed, path=" << tag << "\n";
    fh << "face,mean_absorbed_flux_Wm2,Qb_Wm2,T_surface_K,T_deep_K,"
          "T_lowinertia_K,T_warm_K,T_cold_K,G_Wm2K,gamma_eff,"
          "n_samples,anchor_status,kirchhoff,kirchhoff_offset_K\n";
    std::size_t written = 0;
    for (std::size_t i = 0; i < rows_.size(); ++i) {
        if (!rows_[i].set) continue;
        fh << i << ',' << rows_[i].mean_flux << ',' << rows_[i].Qb << ','
           << rows_[i].T_surf << ',' << rows_[i].T_deep << ','
           << rows_[i].T_lowinertia << ',' << rows_[i].T_warm << ','
           << rows_[i].T_cold << ',' << rows_[i].G << ','
           << rows_[i].gamma_eff << ',' << rows_[i].n_samples << ','
           << eqSeedAnchorStatusName(rows_[i].anchor_status) << ','
           << (rows_[i].kirchhoff ? 1 : 0) << ','
           << rows_[i].kirch_offset << '\n';
        ++written;
    }
    std::cerr << "[eq-seed] wrote " << written << " seed rows to " << out
              << std::endl;
}

// Seasonal correction (see EqSeedSeasonal in the header)
namespace {

// Cycle-mean surface potential of one phase series,
// g = G(T_a) + R4 (T_w^4 - T_a^4) = T_a + R4 T_w^4 [K], from the same lumped
// anchor the seed uses
double phasePotential(const EqSeedInput& in, const double* F, int n, double cycle_s) {
    EqSeedForcing fc = *in.forcing;
    fc.flux = F; fc.stride = 1; fc.n_samples = n;
    fc.span_s = cycle_s; fc.cycle_s = cycle_s;
    fc.radiation_coupled = false; fc.latent_heat = false; fc.nonuniform_samples = false;
    fc.refuse_two_timescale = false;
    EqSeedInput pin = in;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += F[i];
    pin.mean_absorbed_flux = sum / n;
    pin.forcing = &fc;
    pin.anchor = EqSeedAnchor::Lumped;
    const EqSeedResult r = eqSeedColumn(pin, nullptr);
    const double R4 = 0.25 * in.R350;
    const double Ta = r.T_anchor, Tw = r.T_warm;
    return eqSeedKirchhoffG(Ta, R4) + R4 * (Tw * Tw * Tw * Tw - Ta * Ta * Ta * Ta);
}

// Admittance Y0 in Kirchhoff form of the layered column at angular frequency
// w, linearized about Tprof, with an insulated bottom (Y = 0 below the last
// node), and the depth transfer Phi[j] of the surface potential to node j.
// In Kirchhoff form the flux is k_c dG/dz, so the layer admittance is k_c g,
// with g = sqrt(i w rho cp/k) as for temperature.
void seasonalAdmittance(const EqSeedInput& in, double w, const std::vector<double>& Tprof,
                        cplx& Y0, std::vector<cplx>& Phi) {
    const int nz = in.n;
    std::vector<cplx> Y(static_cast<std::size_t>(nz), cplx(0.0, 0.0));
    std::vector<cplx> gam(static_cast<std::size_t>(nz), cplx(0.0, 0.0)), Yl(gam);
    for (int j = nz - 2; j >= 0; --j) {
        const double d   = in.z[j + 1] - in.z[j];
        const double Tm  = 0.5 * (Tprof[j] + Tprof[j + 1]);
        const double kcm = 0.5 * (in.kc[j] + in.kc[j + 1]);
        const double k   = hayneK(Tm, kcm, in.R350);
        const double rho = 0.5 * (in.rho[j] + in.rho[j + 1]);
        const double cp  = heatCapacityAt(*in.forcing, Tm);
        if (!(d > 0.0) || !(k > 0.0) || !(rho > 0.0) || !(cp > 0.0)) { Y[j] = Y[j + 1]; continue; }
        const cplx g = std::sqrt(cplx(0.0, w * rho * cp / k));
        gam[j] = g; Yl[j] = kcm * g;
        const cplx t = guardedTanh(g * d);
        Y[j] = Yl[j] * (Y[j + 1] + Yl[j] * t) / (Yl[j] + Y[j + 1] * t);
    }
    Y0 = Y[0];
    Phi.assign(static_cast<std::size_t>(nz), cplx(0.0, 0.0));
    Phi[0] = cplx(1.0, 0.0);
    for (int j = 0; j + 1 < nz; ++j) {
        if (std::abs(Yl[j]) == 0.0) { Phi[j + 1] = Phi[j]; continue; }
        const cplx x = gam[j] * (in.z[j + 1] - in.z[j]);
        Phi[j + 1] = (x.real() < 30.0) ? Phi[j] / (std::cosh(x) + Y[j + 1] / Yl[j] * std::sinh(x))
                                       : cplx(0.0, 0.0);
    }
}

// Solve A x = b by Gaussian elimination with partial pivoting. A is n x n,
// row-major, and is overwritten. b is replaced by x. Returns false if singular.
bool denseSolve(std::vector<double>& A, std::vector<double>& b, int n) {
    for (int c = 0; c < n; ++c) {
        int p = c;
        for (int r = c + 1; r < n; ++r)
            if (std::fabs(A[r * n + c]) > std::fabs(A[p * n + c])) p = r;
        if (!(std::fabs(A[p * n + c]) > 0.0)) return false;
        if (p != c) {
            for (int k = 0; k < n; ++k) std::swap(A[c * n + k], A[p * n + k]);
            std::swap(b[c], b[p]);
        }
        for (int r = c + 1; r < n; ++r) {
            const double f = A[r * n + c] / A[c * n + c];
            if (f == 0.0) continue;
            for (int k = c; k < n; ++k) A[r * n + k] -= f * A[c * n + k];
            b[r] -= f * b[c];
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        double v = b[r];
        for (int k = r + 1; k < n; ++k) v -= A[r * n + k] * b[k];
        b[r] = v / A[r * n + r];
    }
    return true;
}

}  // namespace

namespace {
// Implementation of eqSeedSeasonalApply() and, when H_state_out is not null,
// eqSeedSeasonalState()
EqSeedSeasonalResult seasonalImpl(const EqSeedInput& in, const EqSeedResult& base,
                                  const EqSeedSeasonal& s, double* T_inout, double* H_state_out) {
    EqSeedSeasonalResult res;
    if (H_state_out) T_inout = H_state_out;   // only for the null check below
    if (in.cond != ConductivityModel::Hayne2017) { res.why = "Martinez conductivity (no Kirchhoff potential)"; return res; }
    if (!in.forcing || !in.z || !in.kc || !in.rho || in.n < 2 || !T_inout) { res.why = "missing column inputs"; return res; }
    if (s.K < 4 || s.NS < 4 || !s.flux || !(s.period_s > 0.0) || !(s.cycle_s > 0.0)) { res.why = "no phase samples"; return res; }
    const int K = s.K, NS = s.NS, nz = in.n;
    const double R4 = 0.25 * in.R350;
    double Qb = in.Qb; if (!(Qb >= 0.0)) Qb = 0.0;

    // Phase series (absorbed plus per-phase indirect flux), potentials g_k and
    // conductances H_k = dm/dg by a flux shift of 2% of (mean + Qb), at least
    // 1e-3 W m^-2
    std::vector<double> S(static_cast<std::size_t>(K) * NS), buf(static_cast<std::size_t>(NS));
    for (int k = 0; k < K; ++k) {
        const double q = s.q_phase ? static_cast<double>(s.q_phase[k]) : 0.0;
        for (int i = 0; i < NS; ++i) {
            const double v = static_cast<double>(s.flux[static_cast<std::size_t>(k) * NS + i]) + q;
            S[static_cast<std::size_t>(k) * NS + i] = std::isfinite(v) ? std::max(0.0, v) : 0.0;
        }
    }
    auto potShift = [&](int k, double shift) {
        for (int i = 0; i < NS; ++i) buf[i] = std::max(0.0, S[static_cast<std::size_t>(k) * NS + i] + shift);
        return phasePotential(in, buf.data(), NS, s.cycle_s);
    };
    auto condAt = [&](int k, double shift, double g_at) {
        double mean = 0.0;
        for (int i = 0; i < NS; ++i) mean += std::max(0.0, S[static_cast<std::size_t>(k) * NS + i] + shift);
        mean /= NS;
        const double d = std::max(1e-3, 0.02 * (mean + Qb));
        const double dg = potShift(k, shift + d) - g_at;
        return d / std::max(dg, 1e-12);
    };
    std::vector<double> g(K), H(K);
    for (int k = 0; k < K; ++k) { g[k] = potShift(k, 0.0); H[k] = condAt(k, 0.0, g[k]); }

    // Diagnostic PTM_SEED_SEASONAL_DC_ONLY=1: the state is the mean of g_k over
    // the K phases, uniform with depth, with no storage flux and no seasonal
    // harmonics. Supported for the cached-state call only. Announced on first use.
    static const bool dc_only = [] {
        const char* e = std::getenv("PTM_SEED_SEASONAL_DC_ONLY");
        const bool on = e && e[0] == '1';
        if (on) std::cerr << "[eq-seed] DIAGNOSTIC PTM_SEED_SEASONAL_DC_ONLY=1: the seasonal state is the "
                             "whole-period mean surface potential only (no harmonics)." << std::endl;
        return on;
    }();
    if (dc_only) {
        double gdc = 0.0; for (double v : g) gdc += v; gdc /= K;
        if (!std::isfinite(gdc)) { res.why = "non-finite seasonal state"; return res; }
        res.g_mean = gdc;
        if (H_state_out) {
            for (int j = 0; j < nz; ++j) H_state_out[j] = gdc;
            res.applied = true; res.why = "";
            return res;
        }
        res.why = "DC-only diagnostic supports the cached-state path only";
        return res;
    }

    // Admittances about the profile of the annual-mean potential
    std::vector<double> Rk(static_cast<std::size_t>(nz), 0.0), Tprof(static_cast<std::size_t>(nz));
    for (int j = 1; j < nz; ++j) {
        const double kc = in.kc[j - 1];
        Rk[j] = Rk[j - 1] + ((kc > 0.0) ? (in.z[j] - in.z[j - 1]) / kc : 0.0);
    }
    const int nh = K / 2;
    std::vector<cplx> Yn(static_cast<std::size_t>(nh + 1));
    std::vector<std::vector<cplx>> Phin(static_cast<std::size_t>(nh + 1));
    auto admit = [&](double gmean) {
        for (int j = 0; j < nz; ++j) Tprof[j] = eqSeedKirchhoffGInv(gmean + Qb * Rk[j], R4);
        Yn[0] = cplx(0.0, 0.0);
        for (int n = 1; n <= nh; ++n)
            seasonalAdmittance(in, 2.0 * M_PI * n / s.period_s, Tprof, Yn[n], Phin[n]);
        if (K % 2 == 0) Yn[nh] = cplx(Yn[nh].real(), 0.0);
    };
    double gm = 0.0; for (double v : g) gm += v; gm /= K;
    admit(gm);
    // Circulant C: (C x)_a = sum_b c[(a-b) mod K] x_b, c[m] = (1/K) sum_n Y_n e^(2 pi i n m/K)
    std::vector<double> c(K, 0.0);
    for (int m = 0; m < K; ++m) {
        cplx acc(0.0, 0.0);
        for (int n = 0; n < K; ++n) {
            const cplx Y = (n <= nh) ? Yn[n] : std::conj(Yn[K - n]);
            acc += Y * std::exp(cplx(0.0, 2.0 * M_PI * n * m / K));
        }
        c[m] = acc.real() / K;
    }
    auto Cmul = [&](const std::vector<double>& x, std::vector<double>& y) {
        for (int a = 0; a < K; ++a) {
            double v = 0.0;
            for (int b = 0; b < K; ++b) v += c[((a - b) % K + K) % K] * x[b];
            y[a] = v;
        }
    };
    // Linearized system (D + C) g_s = D g, with D = diag(H_k), from
    // g_s,k = g_k - q_k/H_k. Then Newton passes on the exact
    // r_k = g_s,k - g_qs,k(m_k - q_k), Jacobian I + D^-1 C.
    std::vector<double> A(static_cast<std::size_t>(K) * K), gs(K), q(K);
    for (int a = 0; a < K; ++a) {
        for (int b = 0; b < K; ++b) A[a * K + b] = c[((a - b) % K + K) % K] + (a == b ? H[a] : 0.0);
        gs[a] = H[a] * g[a];
    }
    if (!denseSolve(A, gs, K)) { res.why = "singular harmonic-balance system"; return res; }
    for (int it = 0; it < s.newton; ++it) {
        Cmul(gs, q);
        std::vector<double> r(K), Hn(K);
        for (int k = 0; k < K; ++k) {
            const double gq = potShift(k, -q[k]);
            Hn[k] = condAt(k, -q[k], gq);
            r[k] = gs[k] - gq;
        }
        for (int a = 0; a < K; ++a)
            for (int b = 0; b < K; ++b) A[a * K + b] = (a == b ? 1.0 : 0.0) + c[((a - b) % K + K) % K] / Hn[a];
        if (!denseSolve(A, r, K)) { res.why = "singular Newton system"; return res; }
        for (int k = 0; k < K; ++k) gs[k] -= r[k];
    }
    gm = 0.0; for (double v : gs) gm += v; gm /= K;
    admit(gm);

    // Seasonal state H(z) at the seed epoch, then the correction of the seed
    std::vector<double> Hz(static_cast<std::size_t>(nz), gm);
    for (int n = 1; n <= nh; ++n) {
        cplx gh(0.0, 0.0);
        for (int k = 0; k < K; ++k) gh += gs[k] * std::exp(cplx(0.0, -2.0 * M_PI * n * k / K));
        gh /= static_cast<double>(K);
        const double fac = (K % 2 == 0 && n == nh) ? 1.0 : 2.0;
        const cplx ph = std::exp(cplx(0.0, 2.0 * M_PI * n * s.tau_seed_s / s.period_s));
        for (int j = 0; j < nz; ++j) Hz[j] += fac * (gh * Phin[n][j] * ph).real();
    }
    for (int j = 0; j < nz; ++j)
        if (!std::isfinite(Hz[j])) { res.why = "non-finite seasonal state"; return res; }
    res.g_mean = gm;
    if (H_state_out) {   // state-only call
        for (int j = 0; j < nz; ++j) H_state_out[j] = Hz[j];
        res.applied = true; res.why = "";
        return res;
    }
    const double g_base = eqSeedKirchhoffG(T_inout[0], R4) +
        (base.kirchhoff_profile ? base.kirchhoff_surface_offset : 0.0);
    std::vector<double> dG(static_cast<std::size_t>(nz));
    for (int j = 0; j < nz; ++j) dG[j] = Hz[j] - g_base;
    std::vector<double> Tn(static_cast<std::size_t>(nz));
    for (int j = 0; j < nz; ++j) {
        Tn[j] = eqSeedKirchhoffGInv(eqSeedKirchhoffG(T_inout[j], R4) + dG[j], R4);
        if (!std::isfinite(Tn[j]) || !(Tn[j] > ABSOLUTE_ZERO_K)) { res.why = "non-finite or sub-floor corrected profile"; return res; }
    }
    for (int j = 0; j < nz; ++j) T_inout[j] = Tn[j];
    res.applied = true; res.why = "";
    res.g_mean = gm; res.g_base = g_base; res.dG_surface = dG[0]; res.dG_deep = dG[nz - 1];
    return res;
}
}  // namespace

EqSeedSeasonalResult eqSeedSeasonalApply(const EqSeedInput& in, const EqSeedResult& base,
                                         const EqSeedSeasonal& s, double* T_inout) {
    return seasonalImpl(in, base, s, T_inout, nullptr);
}

EqSeedSeasonalResult eqSeedSeasonalState(const EqSeedInput& in, const EqSeedSeasonal& s, double* H_out) {
    EqSeedResult dummy;
    return seasonalImpl(in, dummy, s, nullptr, H_out);
}

EqSeedSeasonalResult eqSeedSeasonalApplyState(const EqSeedInput& in, const EqSeedResult& base,
                                              const double* H, double min_correction_K,
                                              double* T_inout) {
    EqSeedSeasonalResult res;
    if (!H || !T_inout || in.n < 1) { res.why = "missing state"; return res; }
    const double R4 = 0.25 * in.R350;
    const int nz = in.n;
    const double g_base = eqSeedKirchhoffG(T_inout[0], R4) +
        (base.kirchhoff_profile ? base.kirchhoff_surface_offset : 0.0);
    std::vector<double> Tn(static_cast<std::size_t>(nz));
    double dmax = 0.0;
    for (int j = 0; j < nz; ++j) {
        Tn[j] = eqSeedKirchhoffGInv(eqSeedKirchhoffG(T_inout[j], R4) + (H[j] - g_base), R4);
        if (!std::isfinite(Tn[j]) || !(Tn[j] > ABSOLUTE_ZERO_K)) { res.why = "non-finite or sub-floor corrected profile"; return res; }
        dmax = std::max(dmax, std::fabs(Tn[j] - T_inout[j]));
    }
    res.g_base = g_base; res.g_mean = H[nz - 1];
    res.dG_surface = H[0] - g_base; res.dG_deep = H[nz - 1] - g_base;
    if (dmax < min_correction_K) { res.why = "below min correction"; return res; }
    for (int j = 0; j < nz; ++j) T_inout[j] = Tn[j];
    res.applied = true; res.why = "";
    return res;
}

}  // namespace thermal
