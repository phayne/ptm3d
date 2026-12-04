// test_gpu_column_compensation.cpp -- PTM-1058: float32 stagnation of the GPU thermal column, and its fix.
//
// WHAT THIS RUNS. The GPU persistent thermal kernel's OWN SOURCE (src/cpp/gpu/thermal_kernels.cl, kept identical
// to the embedded string the solver compiles by scripts/sync_cl_from_embedded.py --check, a CI step), compiled
// here as C++ on the CPU under thin OpenCL shims. Six programs, from the one text:
//   f32        the legacy float32 column (what every GPU run executes today)
//   comp       -DPTM_COLUMN_COMPENSATED (thermal.gpu_column_precision: compensated)
//   f64        the legacy column with `float` defined as `double`: the SAME scheme, substep count and forcing in
//              double precision. The reference the CPU float64 solvers stand for.
//   mid, mid_comp, mid_f64   the same three for the implicit-midpoint step (-DPTM_COLUMN_MIDPOINT, PTM-846).
// The target is built with -fno-fast-math -ffp-contract=off: one IEEE rounding per operation, which is what the
// device was measured to do on this column (a bitwise replica of a GPU run, 2026-12-04: 0.99999 of deep
// node-facets identical; fused multiply-add emulation gave 0.87). No GPU is used; this is the CI form of the gate.
// The real-device form is the same comparison run through the engine (the PTM-1058 validation kit).
//
// THE CASE (public, synthetic). Lunar regolith (the engine's Moon body and its own depth grid, deepened to ~2.5 m),
// 32 columns under an idealized high-latitude forcing: absorbed flux Q = s(t) Qpk max(0, cos 2 pi t/P) + Qi with a
// seasonal factor s(t) = 1 + 0.3 cos(2 pi t / Y + phi), Qpk from 2 to 1000 W/m^2. Columns start from the engine's
// own GPU per-face seed (isothermal at ((<Q> + Qb)/(eps sigma))^1/4), are spun up for one year in double, and are
// then integrated for THREE years at a 6 h output cadence (the coarse step of a multi-year history run). The deep
// column is still relaxing from the seed, as it is after any finite spin-up: that slow secular change is what
// float32 loses.
//
// GATES (exit 0 only if all PASS):
//   G1 (the defect is real, and this test can see it): f32 freezes deep nodes (bit-identical over the final year
//      while f64 moved) and its deep end state is biased against f64.
//   G2 (the fix): comp vs f64, every node, end of every year: max |dT| <= 2e-3 K; f32's error is >= 20x larger.
//   G3 (ice): S&T table depth (the engine's computeIceStabilityDepths, final-year <E>) comp vs f64 <= 0.1 mm.
//   G4 (surface and shallow layers over a short window): first 30 days, comp vs f64 surface frames p99
//      |dT| <= 1e-3 K and nodes above 0.1 m <= 1e-4 K (tol_K). The reference is f64: f32's own error is the
//      quantity under study (it is printed for scale). The whole-window surface error against f64 is printed too.
//   G5 (dispatch splitting is inert): one call of N output steps == N calls of 1 step, bitwise, comp program.
//   G6 (restart): a PTMT v3 state file carries T_lo: write, read, continue == uninterrupted, bitwise. A v2 file
//      (no T_lo) restarts from T rounded once: differs by a few ulp, and still matches f64 (no new stagnation).
//   G7 (<E> sums): the float32 <E> accumulation of the comp run vs a double sum of the SAME samples; reported,
//      and gated so that its effect on table depth stays <= 0.1 mm (decides whether the sums need compensation).
//   G8 (midpoint step): mid_comp vs mid_f64 max |dT| <= 2e-3 K, mid's error >= 20x larger.
//   G9 (primitive): the kernel's compensationProbeKernel (the build-time device self-test) passes on the CPU.
//
// Usage: test_gpu_column_compensation [--years N] [--faces N] [--quick]
#include "../thermal/thermal_model.h"
#include "../thermal/thermal_state_io.h"
#include "../ice/ice_table.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <unistd.h>

// ---- OpenCL C -> C++ shims ------------------------------------------------------------------------------------
#define __kernel
#define __global
#define __constant const
namespace clemu { thread_local std::size_t gid = 0; }
static inline std::size_t get_global_id(int) { return clemu::gid; }
template <class R> static inline R native_sqrt(R x) { return std::sqrt(x); }
template <class R> static inline R native_exp(R x) { return std::exp(x); }
template <class R> static inline R native_rsqrt(R x) { return R(1) / std::sqrt(x); }
#define PTM_CL_MATH using std::fmax; using std::fmin; using std::fabs; using std::isfinite; using std::ceil;

namespace k_f32 { PTM_CL_MATH
#include "../gpu/thermal_kernels.cl"
}
namespace k_comp { PTM_CL_MATH
#define PTM_COLUMN_COMPENSATED 1
#include "../gpu/thermal_kernels.cl"
#undef PTM_COLUMN_COMPENSATED
}
namespace k_f64 { PTM_CL_MATH
#define float double
#include "../gpu/thermal_kernels.cl"
#undef float
}
namespace k_mid { PTM_CL_MATH
#define PTM_COLUMN_MIDPOINT 1
#include "../gpu/thermal_kernels.cl"
#undef PTM_COLUMN_MIDPOINT
}
namespace k_mid_comp { PTM_CL_MATH
#define PTM_COLUMN_MIDPOINT 1
#define PTM_COLUMN_COMPENSATED 1
#include "../gpu/thermal_kernels.cl"
#undef PTM_COLUMN_COMPENSATED
#undef PTM_COLUMN_MIDPOINT
}
namespace k_mid_f64 { PTM_CL_MATH
#define PTM_COLUMN_MIDPOINT 1
#define float double
#include "../gpu/thermal_kernels.cl"
#undef float
#undef PTM_COLUMN_MIDPOINT
}
#undef __kernel
#undef __global
#undef __constant

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("[test_gpu_column_compensation] %s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

// One program's device buffers, in the precision R that program computes in.
template <class R>
struct Col {
    int nf = 0, nl = 0, ns = 0;       // faces, layers, session frames
    std::vector<R> T, Tlo, k, cp, kappa, rho, kc, flux, out, emis, z, Tdeep, Qb, E, cpc, resid, fnext;
    std::vector<R> dsum, dmax, dmin, dw;
    std::vector<int> nsub, iters, cap, dj;
    R R350 = 0, cp0 = 0, sigma = 0, dt_out = 0;
};

struct Setup {
    int nf = 32, nl = 0;
    double dt_out = 21600.0;          // 6 h output cadence
    int steps_per_year = 0, spin_years = 1, years = 3;
    std::vector<double> z, rho, kc, cpc;
    double cp0 = 0, R350 = 0, sigma = 0, eps = 0, Qb = 0, P = 0, Y = 0;
    std::vector<float> flux;          // [frame * nf + face], the whole test window
    std::vector<float> flux_spin;     // the spin-up year
    std::vector<double> T0;           // [layer * nf + face], state at the start of the test window (double)
};

template <class R>
Col<R> makeCol(const Setup& s, const std::vector<float>& flux, int nsession) {
    Col<R> c;
    c.nf = s.nf; c.nl = s.nl; c.ns = nsession;
    const std::size_t N = static_cast<std::size_t>(s.nf) * s.nl;
    c.T.assign(N, 0); c.Tlo.assign(N, 0); c.k.assign(N, 0); c.cp.assign(N, 0); c.kappa.assign(N, 0);
    c.rho.resize(N); c.kc.resize(N); c.E.assign(N, 0);
    for (int l = 0; l < s.nl; ++l)
        for (int f = 0; f < s.nf; ++f) {
            c.rho[l * s.nf + f] = static_cast<R>(static_cast<float>(s.rho[l]));
            c.kc[l * s.nf + f]  = static_cast<R>(static_cast<float>(s.kc[l]));
        }
    c.flux.assign(flux.begin(), flux.end());
    c.out.assign(static_cast<std::size_t>(nsession) * s.nf, 0);
    c.emis.assign(s.nf, static_cast<R>(static_cast<float>(s.eps)));
    c.Qb.assign(s.nf, static_cast<R>(static_cast<float>(s.Qb)));
    c.Tdeep.assign(s.nf, 0);
    c.z.resize(s.nl);
    for (int l = 0; l < s.nl; ++l) c.z[l] = static_cast<R>(static_cast<float>(s.z[l]));
    for (double v : s.cpc) c.cpc.push_back(static_cast<R>(static_cast<float>(v)));
    c.resid.assign(s.nf, 0); c.fnext.assign(s.nf, 0);
    c.dsum.assign(1, 0); c.dmax.assign(1, 0); c.dmin.assign(1, 0); c.dw.assign(1, 0);
    c.nsub.assign(s.nf, 0); c.iters.assign(s.nf, 0); c.cap.assign(s.nf, 0); c.dj.assign(1, 0);
    c.R350 = static_cast<R>(static_cast<float>(s.R350));
    c.cp0 = static_cast<R>(static_cast<float>(s.cp0));
    c.sigma = static_cast<R>(static_cast<float>(s.sigma));
    c.dt_out = static_cast<R>(static_cast<float>(s.dt_out));
    for (std::size_t i = 0; i < N; ++i) c.T[i] = static_cast<R>(s.T0[i]);
    return c;
}

// One dispatch of the persistent kernel over every face (the host's per-session flux_mode 2: interpolate inside
// the session, hold on its last interval). midpoint args are ignored by the legacy programs.
#define PTM_RUN(NS, C, NT, TOFF, A0, A1, NSUBM, EXTRA)                                                           \
    do {                                                                                                         \
        _Pragma("omp parallel for schedule(static)")                                                             \
        for (int f_ = 0; f_ < (C).nf; ++f_) {                                                                    \
            clemu::gid = static_cast<std::size_t>(f_);                                                           \
            NS::persistentThermalKernel((C).T.data(), (C).k.data(), (C).cp.data(), (C).kappa.data(),            \
                (C).rho.data(), (C).kc.data(), (C).flux.data(), (C).out.data(), (C).emis.data(), (C).z.data(),  \
                (C).Tdeep.data(), (C).Qb.data(), (C).R350, (C).cpc.data(), static_cast<int>((C).cpc.size()),     \
                (C).cp0, (C).sigma, (C).dt_out, (C).nf, (C).nl, (NT), (C).E.data(), 1, (A0), (A1), (TOFF),       \
                (C).nsub.data(), 0, (C).resid.data(), (C).iters.data(), (C).dsum.data(), (C).dmax.data(),        \
                (C).dmin.data(), (C).dj.data(), (C).dw.data(), 0, 0, 0, 0, (C).ns, (C).fnext.data(), 2,          \
                (C).cap.data(), 2, (NSUBM) EXTRA);                                                               \
        }                                                                                                        \
    } while (0)
#define PTM_NOEXTRA
#define PTM_LO(C) , (C).Tlo.data()

int midpointNSub(double dt_out, double P) {            // the host rule (thermal_opencl.cpp midpointGpuSubsteps)
    const int n = std::max(8, static_cast<int>(std::ceil(dt_out / (P / 1024.0))));
    return std::min(n, 200);
}

// The kernel's <E> sample, evaluated exactly as the kernel does in float32 (for the double re-summation, G7).
inline float sampleE(float Ti) {
    if (!(Ti > 30.0f)) return 0.0f;
    const float arg = -6139.06f * (1.0f / Ti - 1.0f / 273.16f);
    const float pv = 611.657f * std::exp(arg);
    return 6.21e23f * pv * (1.0f / std::sqrt(Ti));
}

std::vector<float> iceDepths(const Setup& s, const std::vector<double>& sumE, int nsamp) {
    ice::IceStabilityAccumulator acc;
    acc.allocate(s.nf, s.nl);
    for (std::size_t i = 0; i < sumE.size(); ++i) acc.sum_E[i] = static_cast<float>(sumE[i]);
    acc.n_samples = nsamp;
    acc.z = s.z;
    return ice::computeIceStabilityDepths(acc, 3.0e-14, 75.0e-6, -1.0, false);
}

template <class V> double quant(V v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(std::min<double>(v.size() - 1, std::floor(q * (v.size() - 1) + 0.5)))];
}

}  // namespace

int main(int argc, char** argv) {
    Setup s;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--years" && i + 1 < argc) s.years = std::atoi(argv[++i]);
        else if (a == "--faces" && i + 1 < argc) s.nf = std::atoi(argv[++i]);
        else if (a == "--quick") { s.years = 2; s.nf = 16; }
    }

    // ---- the engine's Moon column, deepened to ~2.5 m ----------------------------------------------------------
    thermal::Planet planet("Moon");
    static thermal::Config config;
    config = thermal::Config();
    config.b = 80;                     // deep column (default 15): bottom near 2.5 m on the Moon
    thermal::Profile prof(planet, 0.0, config, /*verbose=*/false);
    s.nl = static_cast<int>(prof.nlayers);
    s.z.assign(prof.z().begin(), prof.z().begin() + s.nl);
    s.rho.assign(prof.rho().begin(), prof.rho().begin() + s.nl);
    s.kc.assign(prof.kc().begin(), prof.kc().begin() + s.nl);
    s.cpc = planet.cpCoeff;
    s.cp0 = planet.cp0;
    s.R350 = config.getR350();
    s.sigma = config.sigma;
    s.eps = planet.emissivity;
    s.Qb = planet.Qb;
    s.P = planet.day;
    s.Y = 365.25 * 86400.0;
    s.steps_per_year = static_cast<int>(std::lround(s.Y / s.dt_out));
    std::printf("[test_gpu_column_compensation] Moon column: %d nodes, z0 %.4g m .. z_max %.4g m; %d faces; "
                "dt_out %.0f s; spin-up %d yr (double) + %d test years (%d steps/yr)\n",
                s.nl, s.z[1], s.z.back(), s.nf, s.dt_out, s.spin_years, s.years, s.steps_per_year);
    if (s.nl > 64 || s.z.back() < 1.5) {
        check(false, "the deepened Moon column must fit MAX_LAYERS (64) and reach >= 1.5 m");
        return 1;
    }

    // ---- forcing (spin-up year + test window) ------------------------------------------------------------------
    const int nspin = s.spin_years * s.steps_per_year;
    const int nsteps = s.years * s.steps_per_year;
    // Half the faces span the regimes (Qpk 2 .. 1000 W/m^2, log-spaced); the other half sample densely the narrow
    // band (Qpk 70 .. 95 W/m^2) in which this column's ice table moves from ~0.1 m to below the column: the deep
    // tables a multi-year history run is asked for.
    const int nwide = (s.nf + 1) / 2;
    auto forcing = [&](int face, double t) {
        double Qpk;
        if (face < nwide) {
            const double u = static_cast<double>(face) / std::max(1, nwide - 1);
            Qpk = 2.0 * std::pow(500.0, u);
        } else {
            const double u = static_cast<double>(face - nwide) / std::max(1, s.nf - nwide - 1);
            Qpk = 70.0 + 25.0 * u;
        }
        const double Qi = 0.3 + 0.01 * Qpk;
        const double phi = 2.0 * M_PI * 0.37 * face;
        const double sea = 1.0 + 0.3 * std::cos(2.0 * M_PI * t / s.Y + phi);
        return sea * Qpk * std::max(0.0, std::cos(2.0 * M_PI * t / s.P)) + Qi;
    };
    s.flux_spin.resize(static_cast<std::size_t>(nspin) * s.nf);
    s.flux.resize(static_cast<std::size_t>(nsteps) * s.nf);
    std::vector<double> qmean(s.nf, 0.0);
    for (int f = 0; f < s.nf; ++f) {
        for (int t = 0; t < nspin; ++t) {
            const double q = forcing(f, t * s.dt_out);
            s.flux_spin[static_cast<std::size_t>(t) * s.nf + f] = static_cast<float>(q);
            qmean[f] += q / nspin;
        }
        for (int t = 0; t < nsteps; ++t)
            s.flux[static_cast<std::size_t>(t) * s.nf + f] =
                static_cast<float>(forcing(f, (nspin + t) * s.dt_out));
    }

    // ---- spin-up: the engine's GPU per-face seed, one year in double (f64 program) ---------------------------
    s.T0.assign(static_cast<std::size_t>(s.nf) * s.nl, 0.0);
    for (int f = 0; f < s.nf; ++f) {
        const double Teq = std::pow((qmean[f] + s.Qb) / (s.eps * s.sigma), 0.25);
        for (int l = 0; l < s.nl; ++l) s.T0[l * s.nf + f] = Teq;
    }
    {
        Col<double> sp = makeCol<double>(s, s.flux_spin, nspin);
        PTM_RUN(k_f64, sp, nspin, 0, 0, 0, 0, PTM_NOEXTRA);
        for (std::size_t i = 0; i < sp.T.size(); ++i) s.T0[i] = static_cast<double>(static_cast<float>(sp.T[i]));
    }
    // The test starts from a float32 state (what a GPU run starts from), identical for every program.

    const int a0 = nsteps - s.steps_per_year, a1 = nsteps;   // <E> window: the final year
    const int nsub_mid = midpointNSub(s.dt_out, s.P);

    // ---- run each program step by step (one output step per dispatch: G5 shows this is inert) ----------------
    const std::size_t N = static_cast<std::size_t>(s.nf) * s.nl;
    struct Yr { std::vector<double> T; };
    std::vector<std::vector<double>> y32(s.years + 1), ycomp(s.years + 1), y64(s.years + 1);
    std::vector<std::vector<double>> ym32(s.years + 1), ymcomp(s.years + 1), ym64(s.years + 1);
    auto snap = [&](auto& col, std::vector<double>& dst, bool lo) {
        dst.resize(N);
        for (std::size_t i = 0; i < N; ++i)
            dst[i] = static_cast<double>(col.T[i]) + (lo ? static_cast<double>(col.Tlo[i]) : 0.0);
    };
    Col<float> c32 = makeCol<float>(s, s.flux, nsteps);
    Col<float> ccomp = makeCol<float>(s, s.flux, nsteps);
    Col<double> c64 = makeCol<double>(s, s.flux, nsteps);
    Col<float> m32 = makeCol<float>(s, s.flux, nsteps);
    Col<float> mcomp = makeCol<float>(s, s.flux, nsteps);
    Col<double> m64 = makeCol<double>(s, s.flux, nsteps);
    snap(c32, y32[0], false); snap(ccomp, ycomp[0], true); snap(c64, y64[0], false);
    snap(m32, ym32[0], false); snap(mcomp, ymcomp[0], true); snap(m64, ym64[0], false);
    std::vector<double> sumE_dbl(N, 0.0);        // G7: the comp run's samples, summed in double
    std::vector<float> Tcomp_half_T, Tcomp_half_lo;   // G6: the state halfway through
    std::vector<int> nsub_half;
    const int half = nsteps / 2;
    const int nshort = std::min(nsteps, 120);           // G4: the first 30 days of the window
    std::vector<double> short32, shortc, short64;
    for (int t = 0; t < nsteps; ++t) {
        PTM_RUN(k_f32, c32, 1, t, a0, a1, 0, PTM_NOEXTRA);
        PTM_RUN(k_comp, ccomp, 1, t, a0, a1, 0, PTM_LO(ccomp));
        PTM_RUN(k_f64, c64, 1, t, a0, a1, 0, PTM_NOEXTRA);
        PTM_RUN(k_mid, m32, 1, t, a0, a1, nsub_mid, PTM_NOEXTRA);
        PTM_RUN(k_mid_comp, mcomp, 1, t, a0, a1, nsub_mid, PTM_LO(mcomp));
        PTM_RUN(k_mid_f64, m64, 1, t, a0, a1, nsub_mid, PTM_NOEXTRA);
        if (t >= a0 && t < a1)
            for (std::size_t i = 0; i < N; ++i) sumE_dbl[i] += static_cast<double>(sampleE(ccomp.T[i]));
        if (t + 1 == half) { Tcomp_half_T = ccomp.T; Tcomp_half_lo = ccomp.Tlo; nsub_half = ccomp.nsub; }
        if (t + 1 == nshort) { snap(c32, short32, false); snap(ccomp, shortc, true); snap(c64, short64, false); }
        if ((t + 1) % s.steps_per_year == 0) {
            const int y = (t + 1) / s.steps_per_year;
            snap(c32, y32[y], false); snap(ccomp, ycomp[y], true); snap(c64, y64[y], false);
            snap(m32, ym32[y], false); snap(mcomp, ymcomp[y], true); snap(m64, ym64[y], false);
        }
    }

    // ---- the table by depth ------------------------------------------------------------------------------------
    const int Y = s.years;
    std::printf("\n  z [m]   frozen f32  frozen comp | drift/yr f64  f32   comp (final yr, median |dT|, K) | "
                "end bias f32 p50 (p95|.|)   comp max|.|  [K]\n");
    double worst32 = 0, worstc = 0, worstm32 = 0, worstmc = 0, frozen_deep = 0, bias_mid_abs = 0;
    int nb_mid = 0;
    for (int l = 0; l < s.nl; ++l) {
        int fr32 = 0, frc = 0, moved = 0;
        std::vector<double> d64, d32, dc, b32, ab32;
        double bc = 0;
        for (int f = 0; f < s.nf; ++f) {
            const std::size_t i = static_cast<std::size_t>(l) * s.nf + f;
            const double m64v = y64[Y][i] - y64[Y - 1][i];
            if (std::fabs(m64v) > 0) {
                ++moved;
                if (y32[Y][i] == y32[Y - 1][i]) ++fr32;
                if (ycomp[Y][i] == ycomp[Y - 1][i]) ++frc;
            }
            d64.push_back(std::fabs(m64v));
            d32.push_back(std::fabs(y32[Y][i] - y32[Y - 1][i]));
            dc.push_back(std::fabs(ycomp[Y][i] - ycomp[Y - 1][i]));
            b32.push_back(y32[Y][i] - y64[Y][i]);
            ab32.push_back(std::fabs(y32[Y][i] - y64[Y][i]));
            bc = std::max(bc, std::fabs(ycomp[Y][i] - y64[Y][i]));
            for (int y = 1; y <= Y; ++y) {
                worst32 = std::max(worst32, std::fabs(y32[y][i] - y64[y][i]));
                worstc = std::max(worstc, std::fabs(ycomp[y][i] - y64[y][i]));
                worstm32 = std::max(worstm32, std::fabs(ym32[y][i] - ym64[y][i]));
                worstmc = std::max(worstmc, std::fabs(ymcomp[y][i] - ym64[y][i]));
            }
        }
        if (s.z[l] >= 1.0 && moved) frozen_deep = std::max(frozen_deep, double(fr32) / moved);
        if (s.z[l] >= 0.5 && s.z[l] <= 1.5) { bias_mid_abs = std::max(bias_mid_abs, quant(ab32, 0.5)); ++nb_mid; }
        if (l == 0 || l % 3 == 0 || l == s.nl - 1)
            std::printf("  %6.3f   %6.2f      %6.2f      | %10.4f  %8.4f %8.4f                   | "
                        "%+9.4f (%7.4f)        %9.2e\n",
                        s.z[l], moved ? double(fr32) / moved : 0.0, moved ? double(frc) / moved : 0.0,
                        quant(d64, 0.5), quant(d32, 0.5), quant(dc, 0.5), quant(b32, 0.5), quant(ab32, 0.95), bc);
    }
    std::printf("\n");
    check(frozen_deep >= 0.2 && bias_mid_abs >= 0.005,
          "G1 the defect is reproduced: f32 bit-frozen fraction at z >= 1 m (max over nodes) = " +
              std::to_string(frozen_deep) + " (>= 0.2) and median |bias| at 0.5-1.5 m (max over nodes) = " +
              std::to_string(bias_mid_abs) + " K (>= 0.005 K) vs float64");
    check(worstc <= 2e-3 && worst32 >= 20.0 * worstc,
          "G2 compensated vs float64, every node, end of each year: max |dT| = " + std::to_string(worstc) +
              " K (<= 2e-3 K); float32 max |dT| = " + std::to_string(worst32) + " K (>= 20x)");

    // ---- G3/G7 ice ---------------------------------------------------------------------------------------------
    std::vector<double> E32(c32.E.begin(), c32.E.end()), Ec(ccomp.E.begin(), ccomp.E.end());
    std::vector<double> E64(c64.E.begin(), c64.E.end());
    const int nsamp = a1 - a0;
    auto i32 = iceDepths(s, E32, nsamp), ic = iceDepths(s, Ec, nsamp), i64 = iceDepths(s, E64, nsamp);
    auto icd = iceDepths(s, sumE_dbl, nsamp);
    double dz32 = 0, dzc = 0, dze = 0;
    int nice = 0;
    std::printf("  ice table (S&T, final-year <E>): face  f64 [m]   f32-f64 [cm]   comp-f64 [cm]\n");
    for (int f = 0; f < s.nf; ++f) {
        if (i64[f] > 0 && i64[f] < s.z.back()) ++nice;
        dz32 = std::max(dz32, std::fabs(double(i32[f]) - i64[f]));
        dzc = std::max(dzc, std::fabs(double(ic[f]) - i64[f]));
        dze = std::max(dze, std::fabs(double(ic[f]) - icd[f]));
        if (std::getenv("PTM1058_ALL_ICE") || (i64[f] > 0.3 && i64[f] < s.z.back()))
            std::printf("                                   %3d  %7.4f   %+9.3f      %+9.5f\n", f, i64[f],
                        100.0 * (i32[f] - i64[f]), 100.0 * (ic[f] - i64[f]));
    }
    check(nice >= 3 && dzc <= 1e-4,
          "G3 ice table depth comp vs float64 (" + std::to_string(nice) + " faces with a table inside the "
          "column): max |dz| = " + std::to_string(dzc * 100) + " cm (<= 0.01 cm); float32 max |dz| = " +
          std::to_string(dz32 * 100) + " cm");
    double relE = 0;
    for (std::size_t i = 0; i < N; ++i)
        if (sumE_dbl[i] > 0) relE = std::max(relE, std::fabs(double(ccomp.E[i]) - sumE_dbl[i]) / sumE_dbl[i]);
    check(dze <= 1e-4,
          "G7 <E> accumulation in float32 (comp run) vs the same samples summed in double: max relative "
          "difference " + std::to_string(relE) + ", table depth max |dz| = " + std::to_string(dze * 100) +
          " cm (<= 0.01 cm)");

    // ---- G4 surface and shallow layers -------------------------------------------------------------------------
    // Over a SHORT window (a validation-arm-length run) the compensated column must agree with the float64 column
    // at the surface and in the shallow layers: the compensation changes only the rounding of the state. The
    // reference is FLOAT64, not float32: float32's own error is the quantity under study, and over 30 days it has
    // already drifted ~3 mK from float64 at z <= 0.1 m (reported below), so a comp-vs-float32 bound measures
    // float32, not the fix. (The pre-2026-12-04 version gated comp vs float32 and was widened from 2e-3 to 5e-3 K
    // after it failed at 3.3 mK; that failure was float32's drift.) Bounds: surface frames p99 <= 1e-3 K and
    // shallow nodes <= 1e-4 K = tol_K, the surface-BC solve's own accuracy contract (the surface Newton exits at
    // |f|/(4 eps sigma T^3) <= 1e-4 K), which drives these nodes; tighter than that is not a property of the scheme.
    {
        std::vector<double> ds, ds32;
        for (int t = 1; t < nshort; ++t)
            for (int f = 0; f < s.nf; ++f) {
                const std::size_t i = static_cast<std::size_t>(t) * s.nf + f;
                ds.push_back(std::fabs(double(ccomp.out[i]) - c64.out[i]));
                ds32.push_back(std::fabs(double(c32.out[i]) - c64.out[i]));
            }
        double shallow = 0, shallow32 = 0, shallow_c32 = 0;
        for (int l = 0; l < s.nl && s.z[l] <= 0.1; ++l)
            for (int f = 0; f < s.nf; ++f) {
                const std::size_t i = static_cast<std::size_t>(l) * s.nf + f;
                shallow = std::max(shallow, std::fabs(shortc[i] - short64[i]));
                shallow32 = std::max(shallow32, std::fabs(short32[i] - short64[i]));
                shallow_c32 = std::max(shallow_c32, std::fabs(shortc[i] - short32[i]));
            }
        const double p99 = quant(ds, 0.99), mx = quant(ds, 1.0);
        check(p99 <= 1e-3 && shallow <= 1e-4,
              "G4 first " + std::to_string(nshort) + " steps (30 d) vs float64: surface frames comp p99 |dT| = " +
                  std::to_string(p99) + " K (<= 1e-3), max " + std::to_string(mx) +
                  " K; nodes z <= 0.1 m: comp max |dT| = " + std::to_string(shallow) + " K (<= 1e-4 = tol_K)");
        std::printf("[test_gpu_column_compensation] info  G4 for scale: float32 vs float64 over the same 30 d: "
                    "surface p99 %.2e K, max %.2e K; nodes z <= 0.1 m max %.2e K; comp vs float32 there %.2e K\n",
                    quant(ds32, 0.99), quant(ds32, 1.0), shallow32, shallow_c32);
        // Reported, not gated: the surface over the whole window against the float64 reference.
        std::vector<double> e32, ec;
        for (int t = 1; t < nsteps; ++t)
            for (int f = 0; f < s.nf; ++f) {
                const std::size_t i = static_cast<std::size_t>(t) * s.nf + f;
                e32.push_back(std::fabs(double(c32.out[i]) - c64.out[i]));
                ec.push_back(std::fabs(double(ccomp.out[i]) - c64.out[i]));
            }
        std::printf("[test_gpu_column_compensation] info  surface frames over all %d years vs float64: float32 "
                    "p50/p99/max |dT| = %.4f / %.4f / %.4f K; compensated %.2e / %.2e / %.2e K\n",
                    s.years, quant(e32, 0.5), quant(e32, 0.99), quant(e32, 1.0), quant(ec, 0.5), quant(ec, 0.99),
                    quant(ec, 1.0));
    }

    // ---- G5 dispatch splitting ---------------------------------------------------------------------------------
    {
        Col<float> one = makeCol<float>(s, s.flux, nsteps);
        const int n5 = std::min(nsteps, 2 * s.steps_per_year / 3);
        PTM_RUN(k_comp, one, n5, 0, a0, a1, 0, PTM_LO(one));
        Col<float> many = makeCol<float>(s, s.flux, nsteps);
        for (int t = 0; t < n5; ++t) PTM_RUN(k_comp, many, 1, t, a0, a1, 0, PTM_LO(many));
        const bool same = one.T == many.T && one.Tlo == many.Tlo && one.out == many.out;
        check(same, "G5 one dispatch of " + std::to_string(n5) + " steps == " + std::to_string(n5) +
                        " one-step dispatches, bitwise (T, T_lo, frames), compensated program");
    }

    // ---- G6 restart through a PTMT state file ------------------------------------------------------------------
    {
        namespace sio = thermal::state_io;
        const std::string p3 = "/tmp/ptm1058_restart_v3_" + std::to_string(::getpid()) + ".ptmt";
        const std::string p2 = "/tmp/ptm1058_restart_v2_" + std::to_string(::getpid()) + ".ptmt";
        sio::Trailer tr;
        tr.z = s.z;
        tr.T_lo = Tcomp_half_lo;
        std::string err;
        bool ok = sio::write(p3, s.nf, s.nl, Tcomp_half_T, &tr, err);
        sio::Trailer tr2 = tr;
        tr2.T_lo.clear();
        ok = ok && sio::write(p2, s.nf, s.nl, Tcomp_half_T, &tr2, err);
        std::vector<float> back;
        sio::Trailer rb, rb2;
        std::string e1, e2;
        ok = ok && sio::read(p3, s.nf, s.nl, back, err);
        const auto st3 = sio::readTrailer(p3, rb, e1);
        const auto st2 = sio::readTrailer(p2, rb2, e2);
        check(ok && st3 == sio::TrailerStatus::Ok && rb.version_read == 3 && rb.T_lo == Tcomp_half_lo &&
                  back == Tcomp_half_T && st2 == sio::TrailerStatus::Ok && rb2.version_read == 2 &&
                  rb2.T_lo.empty(),
              "G6a PTMT v3 round trip: T and T_lo bit-identical; a state without T_lo is still written as v2 " +
                  (err.empty() ? std::string() : "(" + err + ")"));
        // continue the session from the restored state (same frozen substep count, as within one session)
        auto resume = [&](const std::vector<float>& lo) {
            Col<float> r = makeCol<float>(s, s.flux, nsteps);
            r.T = back;
            r.Tlo = lo;
            r.nsub = nsub_half;
            for (int t = half; t < nsteps; ++t) PTM_RUN(k_comp, r, 1, t, a0, a1, 0, PTM_LO(r));
            return r;
        };
        Col<float> r3 = resume(rb.T_lo);
        Col<float> r2 = resume(std::vector<float>(N, 0.0f));
        const bool bit = r3.T == ccomp.T && r3.Tlo == ccomp.Tlo;
        double d2 = 0, d2ref = 0;
        for (std::size_t i = 0; i < N; ++i) {
            d2 = std::max(d2, std::fabs((double(r2.T[i]) + r2.Tlo[i]) - (double(ccomp.T[i]) + ccomp.Tlo[i])));
            d2ref = std::max(d2ref, std::fabs((double(r2.T[i]) + r2.Tlo[i]) - y64[Y][i]));
        }
        check(bit, "G6b restart from the v3 file (T + T_lo) == uninterrupted run, bitwise, " +
                       std::to_string(nsteps - half) + " steps later");
        check(d2 <= 1e-4 && d2ref <= 2e-3,
              "G6c restart from a v2 file (T_lo dropped, once): max |dT| vs uninterrupted = " + std::to_string(d2) +
                  " K (<= 1e-4), vs float64 = " + std::to_string(d2ref) + " K (<= 2e-3: no stagnation returns)");
        std::remove(p3.c_str());
        std::remove(p2.c_str());
    }

    // ---- G8 midpoint step --------------------------------------------------------------------------------------
    check(worstmc <= 2e-3 && worstm32 >= 20.0 * worstmc,
          "G8 midpoint step (" + std::to_string(nsub_mid) + " substeps/step): compensated vs float64 max |dT| = " +
              std::to_string(worstmc) + " K (<= 2e-3); float32 midpoint max |dT| = " + std::to_string(worstm32) +
              " K (>= 20x)");

    // ---- G9 the device self-test kernel, on the CPU ------------------------------------------------------------
    {
        float out[3] = {0, 0, 0};
        clemu::gid = 0;
        k_comp::compensationProbeKernel(out, 100000, 3.0e-6f);
        const double exact = 150.0 + 100000.0 * static_cast<double>(3.0e-6f);
        const double got = double(out[0]) + out[1];
        check(std::fabs(got - exact) <= 1e-5 && out[2] == 150.0f,
              "G9 compensationProbeKernel (CPU): hi+lo = " + std::to_string(got) + " (exact " +
                  std::to_string(exact) + "); plain float32 stays at " + std::to_string(out[2]));
    }

    std::printf("[test_gpu_column_compensation] %s (%d failed)\n", g_fail ? "FAILED" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
