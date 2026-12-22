/**
 * @file radiation_exchange.cpp
 * @brief Radiative exchange between facets: radiosity solvers, view factors and beaming.
 *
 * The file holds the CPU and GPU radiosity solvers, the view-factor setup and
 * corrections, facet selection, and Smith beaming. The radiosity
 * B = E + rho F B is solved by Jacobi or Gauss-Seidel iteration on the
 * view-factor operator F. The two-band option solves a visible band
 * (reflectance A) and an infrared band (reflectance 1 - eps) on the same F.
 */
#include "radiation_exchange.h"
#include "smith_beaming.h"              // Smith (1967) anisotropic emission chi table
#include "mc_view_factor.h"             // Monte Carlo view factor builder
#include "../illumination/embree_isa_report.h"  // one-time Embree ISA banner
#include "../mesh/face_orientation.h"     // surface-side rule shared with tools/vf_referee/mc_ref_pp
#include "../thermal/thermal_model.h"  // ProgressBar
#include "../gpu/gpu_guardrails.h"     // VRAM-margin + placement policy (no OpenCL dep)
#include "../gpu/machine_profile.h"    // per-host VRAM record (no OpenCL dep)
#include "../gpu/gpu_dispatch_log.h"   // PTM_LOG_GPU_DISPATCH (header-only, no OpenCL dep)

#include <embree4/rtcore.h>
#include <embree4/rtcore_ray.h>

#ifdef PTM_GPU_OPENCL
#include "../gpu/radiosity_opencl.h"
#include "../gpu/radiosity_gpu_pool.h"
#endif

#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <limits>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <chrono>
#include <exception>
#include <future>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <omp.h>

namespace radiation {

namespace {
/// Bytes to GiB
double gib(size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0); }
/// Byte count formatted as "x.xx GiB"
std::string fmtGiB(size_t bytes) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(2) << gib(bytes) << " GiB";
    return o.str();
}
}  // namespace

PoolBatchPlan planPoolBatchSize(const PoolBatchInputs& in) {
    PoolBatchPlan p;
    const int N = in.n_steps;
    const int D = std::max(1, in.n_devices);
    p.bytes_per_step = kPoolHostBytesPerFaceStep * std::max<size_t>(1, in.n_faces);
    if (N <= 0) {
        p.batch = 1; p.n_dispatch = 0; p.floor_batch = 1;
        p.why = "empty sweep";
        return p;
    }
    p.floor_batch = std::min(N, 4 * D);

    if (in.configured > 0) {
        p.batch = std::min(in.configured, N);
        p.why = "radiation.gpu_batch_size";
        if (p.batch < p.floor_batch) {
            std::ostringstream w;
            w << "radiation.gpu_batch_size=" << in.configured << " is below the pool floor of "
              << p.floor_batch << " (min(sweep, 4 x " << D << " devices)); dispatching "
              << p.floor_batch << " timesteps/batch instead. Results are unaffected.";
            p.warnings.push_back(w.str());
            p.why = "radiation.gpu_batch_size=" + std::to_string(in.configured)
                  + " RAISED to the floor";
            p.batch = p.floor_batch;
        }
    } else {
        // Host memory budget: the environment value, else a fraction of the
        // available RAM above a reserve, else a fixed fallback
        if (in.env_budget_mb > 0) {
            p.budget_bytes = in.env_budget_mb * 1024ull * 1024ull;
            p.budget_source = "PTM_RAD_POOL_BATCH_BUDGET_MB";
        } else if (in.host_available_bytes > 0) {
            p.reserve_bytes = std::max(kPoolHostReserveMin,
                static_cast<size_t>(kPoolHostReserveFraction
                                    * static_cast<double>(in.host_total_bytes)));
            const size_t usable = in.host_available_bytes > p.reserve_bytes
                                ? in.host_available_bytes - p.reserve_bytes : 0;
            p.budget_bytes = static_cast<size_t>(kPoolHostRamFraction
                                                 * static_cast<double>(usable));
            p.budget_source = "host RAM";
        } else {
            p.budget_bytes = kPoolFallbackBudgetMB * 1024ull * 1024ull;
            p.budget_source = "fixed fallback";
            p.warnings.push_back("the host free-memory query returned nothing on this "
                "platform; sizing the batch from a fixed "
                + std::to_string(kPoolFallbackBudgetMB) + " MiB budget instead of host RAM.");
        }
        p.affordable = static_cast<long long>(
            std::min<size_t>(p.budget_bytes / p.bytes_per_step,
                             static_cast<size_t>(std::numeric_limits<int>::max())));
        const int max_b = static_cast<int>(std::min<long long>(N, p.affordable));

        if (max_b < p.floor_batch) {
            p.batch = p.floor_batch;
            std::ostringstream w;
            w << "the " << p.budget_source << " budget (" << fmtGiB(p.budget_bytes)
              << ") affords only " << p.affordable << " timesteps/batch, below the floor of "
              << p.floor_batch << "; dispatching the floor, which needs ~"
              << fmtGiB(p.bytes_per_step * static_cast<size_t>(p.floor_batch))
              << " of host memory.";
            p.warnings.push_back(w.str());
            p.why = "auto, host budget below the floor: floor used";
        } else {
            int nb = (N + max_b - 1) / max_b;
            bool split = false;
            if (nb == 1 && (N + 1) / 2 >= kPoolOverlapMinSteps) { nb = 2; split = true; }
            // Batch shape. `even` is the smallest batch that keeps nb batches, so
            // it is <= max_b. It is rounded up to whole steps per device when that
            // keeps the batch count and the budget, since steps are dealt
            // round-robin and a batch waits for the device holding the extra step.
            // Otherwise the batch stays uneven. An extra batch would cost every
            // device a full inter-batch pause, and solveBatch rotates which device
            // takes the remainder steps from batch to batch.
            const int even = (N + nb - 1) / nb;
            int b = ((even + D - 1) / D) * D;
            bool per_device = true;
            if (b >= N) b = N;                                   // a whole sweep stays whole
            else if (b > max_b || (N + b - 1) / b != nb) { b = even; per_device = (even % D == 0); }
            b = std::max(b, p.floor_batch);
            p.batch = std::min(b, N);
            if (split)
                p.why = "auto: the whole sweep fits host RAM; split in two so host "
                        "post-processing overlaps the GPUs";
            else if (nb == 1)
                p.why = "auto: whole sweep in one dispatch (fits host RAM; under "
                        + std::to_string(2 * kPoolOverlapMinSteps) + " steps, not split)";
            else
                p.why = "auto, capped by the " + p.budget_source + " budget"
                      + (per_device ? ", whole steps per device"
                                    : ", uneven (remainder device rotates per batch)");
        }
    }
    p.n_dispatch = (N + p.batch - 1) / p.batch;
    return p;
}

namespace {
/// Pool batch decisions of this run, for poolBatchProvenance()
struct PoolBatchRecord {
    int resolutions = 0, min_batch = 0, max_batch = 0, warnings = 0;
    std::string first, last;
};
PoolBatchRecord g_pool_batch_record;
}  // namespace

int resolvePoolBatchSize(int configured, int n_steps, int n_devices,
                         size_t n_faces, bool announce) {
    if (n_steps <= 0) return 1;
    PoolBatchInputs in;
    in.configured = configured;
    in.n_steps = n_steps;
    in.n_devices = std::max(1, n_devices);
    in.n_faces = n_faces;
    if (configured <= 0) {
        // The upper bound keeps the MiB to bytes product from overflowing size_t.
        // An invalid value is ignored with a warning, and the budget comes from
        // host RAM.
        constexpr size_t kMaxBudgetMB = size_t{1} << 30;   // 1 PiB
        if (const char* b = std::getenv("PTM_RAD_POOL_BATCH_BUDGET_MB")) {
            const long long v = std::atoll(b);
            if (v > 0 && static_cast<unsigned long long>(v) <= kMaxBudgetMB) {
                in.env_budget_mb = static_cast<size_t>(v);
            } else {
                std::cerr << "  [Multi-GPU radiosity] WARNING: ignoring "
                             "PTM_RAD_POOL_BATCH_BUDGET_MB='" << b
                          << "' (must be a positive integer <= " << kMaxBudgetMB
                          << "); sizing from host RAM.\n";
            }
        }
        if (in.env_budget_mb == 0) {
            in.host_available_bytes = hostAvailableMemoryBytes();
            in.host_total_bytes = hostTotalMemoryBytes();
        }
    }
    const PoolBatchPlan p = planPoolBatchSize(in);
    for (const auto& w : p.warnings)
        std::cerr << "  [Multi-GPU radiosity] WARNING: " << w << std::endl;

    std::ostringstream inputs;
    inputs << "batch " << p.batch << " (" << p.why << "); sweep " << n_steps
           << " steps, " << in.n_devices << " device(s), " << n_faces << " faces x "
           << kPoolHostBytesPerFaceStep << " B/face/step = "
           << std::fixed << std::setprecision(1)
           << static_cast<double>(p.bytes_per_step) / (1024.0 * 1024.0) << " MiB/step";
    if (configured <= 0) {
        inputs << "; budget " << fmtGiB(p.budget_bytes) << " from " << p.budget_source;
        if (p.budget_source == "host RAM")
            inputs << " (" << std::setprecision(2) << kPoolHostRamFraction << " x (available "
                   << fmtGiB(in.host_available_bytes) << " - reserve "
                   << fmtGiB(p.reserve_bytes) << "), total " << fmtGiB(in.host_total_bytes)
                   << ")";
        inputs << " affords " << p.affordable << " steps; batch set ~"
               << fmtGiB(p.bytes_per_step * static_cast<size_t>(p.batch));
    }
    inputs << "; floor " << p.floor_batch;

    auto& r = g_pool_batch_record;
    if (r.resolutions == 0) { r.first = inputs.str(); r.min_batch = r.max_batch = p.batch; }
    r.min_batch = std::min(r.min_batch, p.batch);
    r.max_batch = std::max(r.max_batch, p.batch);
    r.last = inputs.str();
    r.warnings += static_cast<int>(p.warnings.size());
    ++r.resolutions;

    if (announce) {
        std::cout << "  [Multi-GPU radiosity] dispatching " << p.batch
                  << " timesteps/batch across " << in.n_devices << " GPUs ("
                  << p.why << "; " << p.n_dispatch << " dispatch"
                  << (p.n_dispatch == 1 ? "" : "es") << " for " << n_steps
                  << " timesteps)" << std::endl;
        std::cout << "  [Multi-GPU radiosity] batch inputs: " << inputs.str() << std::endl;
    }
    return p.batch;
}

std::string poolBatchProvenance() {
    const auto& r = g_pool_batch_record;
    if (r.resolutions == 0)
        return "rad_pool_batch=not used (no multi-GPU radiosity pool sweep)\n";
    std::ostringstream o;
    o << "rad_pool_batch=" << r.min_batch;
    if (r.max_batch != r.min_batch) o << ".." << r.max_batch;
    o << " over " << r.resolutions << " sweep(s)"
      << (r.warnings ? "; " + std::to_string(r.warnings) + " warning(s), see log" : "") << "\n"
      << "rad_pool_batch_first=" << r.first << "\n";
    if (r.resolutions > 1) o << "rad_pool_batch_last=" << r.last << "\n";
    return o.str();
}

// ============================================================================
// Per-iteration radiosity trace (diagnostic, enabled by PTM_RAD_ITER_TRACE=1)
// ============================================================================
// Each Jacobi sweep writes one stderr line with max|dB| and max|B|. The CPU
// and GPU solvers both stop when max|dB| / max|B| < convergence_tolerance
// (the GPU with a float32 floor of 1e-6 on the tolerance, or an absolute
// test under PTM_RAD_GPU_ABS_CRITERION), so the trace shows how close each
// sweep is to the stop. PTM_RAD_ITER_TRACE_FULL=1 also disables the early
// exit, to show the decay past the normal stop. The GPU counterpart is in
// RadiosityOpenCLSolver::solve.
// Atomic, since solveJacobi() may be called from several threads at once.
static std::atomic<long> g_rad_trace_solve_id{0};

// Radiosity cost summed over every solve in the process and reported at exit:
// view-factor matrix traversals, solves and in-solver wall time. Unlike the
// whole-run wall clock, these separate the radiosity phase from illumination and
// thermal work. The unit is one traversal of the view-factor matrix. The fused
// two-band solves count one traversal per iteration for both bands.
static std::atomic<long>   g_rad_sweeps{0};
static std::atomic<long>   g_rad_solves{0};
static std::atomic<double> g_rad_seconds{0.0};

/// Add one solve's traversal count and wall time [s] to the process totals
static void radAddSolveCost(int traversals, double seconds) {
    g_rad_sweeps.fetch_add(traversals, std::memory_order_relaxed);
    g_rad_solves.fetch_add(1, std::memory_order_relaxed);
    double cur = g_rad_seconds.load(std::memory_order_relaxed);
    while (!g_rad_seconds.compare_exchange_weak(cur, cur + seconds,
                                                std::memory_order_relaxed)) {}
}

namespace {
/// Prints the radiosity cost totals at program exit
struct RadCostReporter {
    ~RadCostReporter() {
        const long solves = g_rad_solves.load();
        // PTM_RAD_COST_REPORT is separate from PTM_RAD_ITER_TRACE because the
        // trace checks convergence every iteration, which changes the traversal
        // count. PTM_RAD_COST_REPORT alone reports the normal count.
        if (solves == 0 || (std::getenv("PTM_RAD_ITER_TRACE") == nullptr
                            && std::getenv("PTM_RAD_COST_REPORT") == nullptr)) return;
        const long sweeps = g_rad_sweeps.load();
        const double secs = g_rad_seconds.load();
        std::fprintf(stderr,
                     "[rad-cost] radiosity solves=%ld traversals=%ld (%.3f traversals/solve) "
                     "in-solver wall=%.3f s (%.3f ms/solve, %.3f ms/traversal)\n",
                     solves, sweeps,
                     static_cast<double>(sweeps) / static_cast<double>(solves),
                     secs, 1e3 * secs / static_cast<double>(solves),
                     sweeps ? 1e3 * secs / static_cast<double>(sweeps) : 0.0);
    }
};
static RadCostReporter g_rad_cost_reporter;
}  // namespace

// ---------------------------------------------------------------------------
// SparseVFOperator CSR products
//
// Rows are summed independently, so the schedule(dynamic, 256) load balance
// over rows of very different length does not change any result.
//
// Two kernels compute y = F x. The legacy loop leaves the order of each row sum
// to the compiler, which -ffast-math allows to split. The canonical kernel fixes
// the order: two interleaved partial sums over the even- and odd-indexed
// nonzeros, each a chain of fused multiply-adds from 0, added together, then
// one fused multiply-add for an odd last element. Reassociation and contraction
// are pinned. This is the order the compiler produces for the legacy loop on
// arm64, so there the two kernels agree bit for bit and the canonical kernel is
// the default. On x86 the legacy loop is vectorized differently and the
// canonical order changes the last bits, so there it runs only with
// PTM_SPMV_CANONICAL=1. PTM_SPMV_CANONICAL=0 selects the legacy loop on any ISA.
// matvec2 reads its two inputs from one interleaved array, one cache line per
// column instead of two.
// ---------------------------------------------------------------------------
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
#define PTM_SPMV_FMA(a, b, c) std::fma((a), (b), (c))
#else
#define PTM_SPMV_FMA(a, b, c) ((a) * (b) + (c))
#endif
#if defined(__aarch64__)
static constexpr bool kSpmvCanonicalDefault = true;
#else
static constexpr bool kSpmvCanonicalDefault = false;
#endif

/// Whether the canonical CSR kernel is used (ISA default or PTM_SPMV_CANONICAL)
static bool spmvCanonical() {
    static const bool on = [] {
        bool v = kSpmvCanonicalDefault;
        const char* e = std::getenv("PTM_SPMV_CANONICAL");
        if (e && *e) {
            if (std::strcmp(e, "1") == 0) v = true;
            else if (std::strcmp(e, "0") == 0) v = false;
            else {
                std::cerr << "  [Radiosity] FATAL: PTM_SPMV_CANONICAL='" << e
                          << "' must be 0 (legacy CSR kernel) or 1 (canonical kernel)." << std::endl;
                std::exit(3);
            }
        }
        std::cout << "  [Radiosity] CSR matvec kernel: " << (v ? "canonical" : "legacy")
                  << (e && *e ? " (PTM_SPMV_CANONICAL)" : " (default for this ISA)")
                  << (v && !kSpmvCanonicalDefault
                          ? " -- NOT bitwise equal to the legacy kernel on this ISA" : "")
                  << std::endl;
        return v;
    }();
    return on;
}

namespace {
/**
 * @brief CSR product of W interleaved vectors in the canonical summation order.
 *
 * Y[i W + j] = sum_k vals[k] X[cols[k] W + j] over the nonzeros k of row i,
 * for j < W.
 *
 * @param n     Number of rows
 * @param ip    Row pointers, size n + 1
 * @param cols  Column index per nonzero
 * @param vals  View factor per nonzero
 * @param X     Input, n x W interleaved
 * @param Y     Output, n x W interleaved
 */
template <int W>
void spmvCanonicalKernel(long n, const int64_t* __restrict ip, const int32_t* __restrict cols,
                         const float* __restrict vals, const double* __restrict X,
                         double* __restrict Y) {
    #pragma omp parallel for schedule(dynamic, 256)
    for (long i = 0; i < n; ++i) {
#pragma clang fp contract(off) reassociate(off) reciprocal(off)
        const int64_t b = ip[i], e = ip[i + 1];
        double acc[W];
        int64_t k = b;
        if (e - b >= 2) {
            double ev[W], od[W];
            for (int j = 0; j < W; ++j) { ev[j] = 0.0; od[j] = 0.0; }
            const int64_t m = b + ((e - b) & ~int64_t(1));
            for (; k < m; k += 2) {
                const double v0 = static_cast<double>(vals[k]);
                const double v1 = static_cast<double>(vals[k + 1]);
                const double* __restrict x0 = X + static_cast<size_t>(cols[k]) * W;
                const double* __restrict x1 = X + static_cast<size_t>(cols[k + 1]) * W;
                for (int j = 0; j < W; ++j) {
                    ev[j] = PTM_SPMV_FMA(x0[j], v0, ev[j]);
                    od[j] = PTM_SPMV_FMA(x1[j], v1, od[j]);
                }
            }
            for (int j = 0; j < W; ++j) acc[j] = ev[j] + od[j];
        } else {
            for (int j = 0; j < W; ++j) acc[j] = 0.0;
        }
        for (; k < e; ++k) {
            const double v = static_cast<double>(vals[k]);
            const double* __restrict x = X + static_cast<size_t>(cols[k]) * W;
            for (int j = 0; j < W; ++j) acc[j] = PTM_SPMV_FMA(x[j], v, acc[j]);
        }
        for (int j = 0; j < W; ++j) Y[static_cast<size_t>(i) * W + j] = acc[j];
    }
}
}  // namespace

void SparseVFOperator::matvec(const std::vector<double>& x, std::vector<double>& y) const {
    y.resize(n_);
    if (spmvCanonical()) {
        spmvCanonicalKernel<1>(static_cast<long>(n_), indptr_.data(), cols_.data(), data_.data(),
                               x.data(), y.data());
        return;
    }
    #pragma omp parallel for schedule(dynamic, 256)
    for (long i = 0; i < static_cast<long>(n_); ++i) {
        double s = 0.0;
        const int64_t e = indptr_[i + 1];
        for (int64_t k = indptr_[i]; k < e; ++k) s += static_cast<double>(data_[k]) * x[cols_[k]];
        y[i] = s;
    }
}

void SparseVFOperator::matvec2(const std::vector<double>& x1, const std::vector<double>& x2,
                               std::vector<double>& y1, std::vector<double>& y2) const {
    y1.resize(n_); y2.resize(n_);
    if (spmvCanonical()) {
        // Interleave the two inputs so each partner's pair is one cache line.
        // thread_local: callers may run concurrent solves on one operator.
        thread_local std::vector<double> X, Y;
        X.resize(2 * n_); Y.resize(2 * n_);
        double* Xp = X.data();
        double* Yp = Y.data();
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < static_cast<long>(n_); ++i) { Xp[2 * i] = x1[i]; Xp[2 * i + 1] = x2[i]; }
        spmvCanonicalKernel<2>(static_cast<long>(n_), indptr_.data(), cols_.data(), data_.data(), Xp, Yp);
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < static_cast<long>(n_); ++i) { y1[i] = Yp[2 * i]; y2[i] = Yp[2 * i + 1]; }
        return;
    }
    #pragma omp parallel for schedule(dynamic, 256)
    for (long i = 0; i < static_cast<long>(n_); ++i) {
        double s1 = 0.0, s2 = 0.0;
        const int64_t e = indptr_[i + 1];
        for (int64_t k = indptr_[i]; k < e; ++k) {
            const double v = static_cast<double>(data_[k]);
            const int32_t c = cols_[k];
            s1 += v * x1[c];
            s2 += v * x2[c];
        }
        y1[i] = s1; y2[i] = s2;
    }
}

RadCostTotals radCostTotals() {
    RadCostTotals t;
    t.solves = g_rad_solves.load();
    t.traversals = g_rad_sweeps.load();
    t.seconds = g_rad_seconds.load();
    return t;
}

static bool radIterTraceEnabled() {
    static const bool on = (std::getenv("PTM_RAD_ITER_TRACE") != nullptr);
    return on;
}

/// PTM_RAD_ITER_TRACE_FULL is set: run every iteration, without the early exit
static bool radIterTraceFull() {
    static const bool on = (std::getenv("PTM_RAD_ITER_TRACE_FULL") != nullptr);
    return on;
}

/// One trace line: absolute change, maximum radiosity and their ratio
static void radIterTrace(const char* tag, long solve_id, int iter,
                         double max_change, double max_val) {
    if (!radIterTraceEnabled()) return;
    const double rel = (max_val > 1e-10) ? max_change / max_val : max_change;
    std::fprintf(stderr,
                 "[rad-trace] %s solve=%ld iter=%d dB_abs=%.6e B_max=%.6e rel=%.6e\n",
                 tag, solve_id, iter, max_change, max_val, rel);
}

#ifdef PTM_GPU_OPENCL
// Fuse the two radiosity bands into one CSR traversal on the GPU (default on).
// The band-separated route traverses the same matrix twice per step. The fused
// route reads each row once and accumulates both bands, as the CPU
// solveTwoBandJacobiFused() does. The arithmetic per band is the same, so the
// two routes are expected to agree bit for bit. PTM_RAD_GPU_FUSE_BANDS=0 selects
// the separate route for comparison, with a message in the log.
static bool gpuFuseBands() {
    static const bool on = []() {
        const char* e = std::getenv("PTM_RAD_GPU_FUSE_BANDS");
        if (!e) return true;
        const bool off = (std::string(e) == "0");
        if (off) {
            std::cout << "  [Radiosity GPU] PTM_RAD_GPU_FUSE_BANDS=0: running the LEGACY "
                         "unfused two-band route (two separate solves over the same CSR, "
                         "roughly twice the matrix traversals). Diagnostic only.\n";
        } else {
            std::cout << "  [Radiosity GPU] PTM_RAD_GPU_FUSE_BANDS='" << e
                      << "' is not 0; band fusion stays ON (the default).\n";
        }
        return !off;
    }();
    return on;
}
#endif

// ============================================================================
// RadiositySolver Implementation
// ============================================================================

void RadiositySolver::initCommon(const std::vector<double>& emissivity,
                                  const std::vector<double>& areas) {
    emissivity_ = emissivity;
    areas_ = areas;

    // PTM_RAD_EMISSIVITY sets one radiosity emissivity for every facet, and with
    // it the reflectivity 1 - eps below. The surface energy balance keeps the body
    // emissivity, so absorption, emission and scattering do not share one emissivity
    // (Kirchhoff's law), and a warning is printed.
    if (const char* re = std::getenv("PTM_RAD_EMISSIVITY")) {
        double e = std::atof(re);
        if (e > 0.0 && e <= 1.0 && !emissivity_.empty()) {
            std::fill(emissivity_.begin(), emissivity_.end(), e);
            std::cout << "  [PTM_RAD_EMISSIVITY] radiosity emissivity forced to " << e
                      << " (reflectivity 1-eps=" << (1.0 - e) << ")" << std::endl;
            std::cerr << "  [PTM_RAD_EMISSIVITY] WARNING: this moves the RADIOSITY emissivity "
                         "only. The surface boundary condition still emits with the body's "
                         "emissivity and the thermal path still absorbs infrared with it, so "
                         "absorption, emission and scattering no longer agree (Kirchhoff). "
                         "Use thermophysical.emissivity_override to move all three together; "
                         "the engine's [kirchhoff] check will fail this run." << std::endl;
        }
    }

    size_t n = emissivity.size();
    reflectivity_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        reflectivity_[i] = 1.0 - emissivity_[i];
    }

    // PTM_SOLAR_ALBEDO sets the reflectance of the scattered-sunlight source to a
    // Bond albedo A, held in solar_reflectivity_ (computeScatteredSolar and the
    // solar source term of solve). The thermal multiple scattering rho F B keeps
    // rho = 1 - eps. Without it solar_reflectivity_ stays empty, and sunlight is
    // scattered with 1 - eps.
    if (const char* sa = std::getenv("PTM_SOLAR_ALBEDO")) {
        double a = std::atof(sa);
        if (a > 0.0 && a < 1.0) {
            solar_reflectivity_.assign(n, a);
            std::cout << "  [PTM_SOLAR_ALBEDO] reflected-solar source uses Bond albedo "
                      << a << " (was 1-eps=" << (n ? reflectivity_[0] : 0.0) << ")\n";
        }
    }

    // PTM_RAD_TWO_BAND turns on band-separated radiosity from the environment
    // (radiation.band_separated does it through enableTwoBand()). The visible
    // band scatters with the Bond albedo A and absorbs 1 - A, the IR band scatters
    // with 1 - eps and absorbs eps, and the two absorbed fluxes are summed
    // (docs/radiation-exchange.md, section 3). It needs a Bond albedo. Without
    // PTM_SOLAR_ALBEDO the gray solve runs, with a warning.
    if (const char* tb = std::getenv("PTM_RAD_TWO_BAND")) {
        if (tb[0] && tb[0] != '0') {
            if (solar_reflectivity_.empty()) {
                std::cerr << "  [PTM_RAD_TWO_BAND] WARNING: two-band radiosity requested but no "
                             "Bond albedo supplied (PTM_SOLAR_ALBEDO unset); FALLING BACK to the "
                             "gray path. Set PTM_SOLAR_ALBEDO=A to enable band separation.\n";
            } else {
                two_band_ = true;
                std::cout << "  [PTM_RAD_TWO_BAND] band-separated radiosity ACTIVE: visible band "
                             "reflects Bond A=" << solar_reflectivity_[0] << " / absorbs 1-A="
                          << (1.0 - solar_reflectivity_[0]) << ";  IR band reflects 1-eps="
                          << reflectivity_[0] << " / absorbs eps=" << emissivity_[0]
                          << ".  Q_ind = Q_ind^vis + Q_ind^ir.\n";
            }
        }
    }

    radiosity_.resize(n, 0.0);
    radiosity_new_.resize(n, 0.0);
    temp_vec_.resize(n, 0.0);

    // PTM_HMATRIX_VF_REPLACE names a symmetric sparse view-factor matrix assembled
    // offline (tools/vf_referee/assemble_vf.py) from occlusion-tested pairs. It
    // replaces the operator built at construction. File layout: int32 n, float64
    // geometry hash, int64 indptr[n + 1], int64 nnz, int32 cols[nnz],
    // float32 data[nnz]. The run stops on a wrong face count, a geometry hash
    // that does not match this mesh, a truncated file, a row sum above 1 + 1e-6 or
    // an entry below -1e-9.
    if (const char* vfr = std::getenv("PTM_HMATRIX_VF_REPLACE")) {
        // Geometry hash sum_i (A_i + 1e-9 (i + 1) A_i), as in assemble_vf.py
        double meshHash = 0.0;
        for (size_t i = 0; i < n; ++i) meshHash += areas_[i] + static_cast<double>(i + 1) * areas_[i] * 1e-9;
        std::ifstream vf(vfr, std::ios::binary);
        int32_t nn = 0; double geomhash = 0.0;
        if (vf) { vf.read(reinterpret_cast<char*>(&nn), sizeof(nn));
                  vf.read(reinterpret_cast<char*>(&geomhash), sizeof(geomhash)); }
        if (!vf) {
            std::cerr << "  [PTM_HMATRIX_VF_REPLACE] FATAL: cannot read CSR header from '" << vfr
                      << "'. Refusing to run uncorrected when a correction was requested.\n";
            std::exit(3);
        }
        if (static_cast<size_t>(nn) != n) {
            std::cerr << "  [PTM_HMATRIX_VF_REPLACE] FATAL: CSR face count " << nn << " != mesh "
                      << n << " (wrong mesh). Aborting.\n";
            std::exit(3);
        }
        if (std::fabs(geomhash - meshHash) > 1e-3 * std::fabs(meshHash) + 1e-9) {
            std::cerr << "  [PTM_HMATRIX_VF_REPLACE] FATAL: geometry-hash mismatch (CSR " << geomhash
                      << " vs mesh " << meshHash << "). The corrected VF was built for a DIFFERENT mesh; "
                      << "NEVER apply a foreign VF. Aborting.\n";
            std::exit(3);
        }
        std::vector<int64_t> indptr(static_cast<size_t>(nn) + 1);
        vf.read(reinterpret_cast<char*>(indptr.data()),
                static_cast<std::streamsize>(indptr.size()) * sizeof(int64_t));
        int64_t nnz = 0;
        vf.read(reinterpret_cast<char*>(&nnz), sizeof(nnz));
        std::vector<int32_t> cols(static_cast<size_t>(nnz));
        vf.read(reinterpret_cast<char*>(cols.data()), static_cast<std::streamsize>(nnz) * sizeof(int32_t));
        std::vector<float> data(static_cast<size_t>(nnz));
        vf.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(nnz) * sizeof(float));
        if (!vf) {
            std::cerr << "  [PTM_HMATRIX_VF_REPLACE] FATAL: CSR read truncated. Aborting.\n";
            std::exit(3);
        }
        double maxrs = 0.0; size_t nover = 0; double neg = 0.0;
        for (int32_t i = 0; i < nn; ++i) {
            double s = 0.0;
            for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) { s += data[k]; if (data[k] < neg) neg = data[k]; }
            if (s > 1.0 + 1e-6) ++nover;
            maxrs = std::max(maxrs, s);
        }
        // One log line describing the loaded matrix: size, sparsity, partners per
        // face, and row sums sum_j F_ij with the sky fraction 1 - sum_j F_ij.
        // Statistics only, in the field order of tools/vf_referee/vf_stats.py.
        {
            std::vector<double> rsum(static_cast<size_t>(nn)), cnt(static_cast<size_t>(nn));
            for (int32_t i = 0; i < nn; ++i) {
                double s = 0.0;
                for (int64_t k = indptr[i]; k < indptr[i + 1]; ++k) s += data[k];
                rsum[static_cast<size_t>(i)] = s;
                cnt[static_cast<size_t>(i)] = static_cast<double>(indptr[i + 1] - indptr[i]);
            }
            auto pct = [](std::vector<double> v, double q) {   // by value: nth_element reorders
                if (v.empty()) return 0.0;
                const size_t k = static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5);
                std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
                return v[k];
            };
            const double N = static_cast<double>(nn);
            double sf_mean = 0.0;
            for (double v : rsum) sf_mean += v;
            sf_mean /= std::max(N, 1.0);
            std::ostringstream os;
            os << std::setprecision(4) << std::fixed
               << "  [VF-STATS] N=" << nn << " nnz=" << nnz
               << " nnz/face=" << std::setprecision(1) << static_cast<double>(nnz) / std::max(N, 1.0)
               << " (p5/p50/p95/max " << std::setprecision(0) << pct(cnt, 0.05) << "/"
               << pct(cnt, 0.50) << "/" << pct(cnt, 0.95) << "/" << pct(cnt, 1.0) << ")"
               << std::scientific << std::setprecision(3)
               << " nnz/N^2=" << static_cast<double>(nnz) / (N * N)
               << std::fixed << std::setprecision(4)
               << " sumF p5/p50/p95/max " << pct(rsum, 0.05) << "/" << pct(rsum, 0.50) << "/"
               << pct(rsum, 0.95) << "/" << maxrs
               << " Fsky p5/p50/p95 " << 1.0 - pct(rsum, 0.95) << "/" << 1.0 - pct(rsum, 0.50)
               << "/" << 1.0 - pct(rsum, 0.05) << " mean sumF=" << sf_mean
               << " CSR " << std::setprecision(3)
               << (static_cast<double>(nnz) * 8.0 + (N + 1.0) * 8.0) / 1e9 << " GB in memory";
            const std::string side = std::string(vfr) + ".vf_stats.json";
            std::ifstream sj(side);
            os << "; sidecar " << (sj.good() ? side : std::string("ABSENT (see tools/vf_referee/vf_stats.py)"));
            std::cout << os.str() << std::endl;
        }
        if (nover > 0 || neg < -1e-9) {
            std::cerr << "  [PTM_HMATRIX_VF_REPLACE] FATAL: corrected VF violates invariants (rows>1="
                      << nover << ", min entry=" << neg << "). A non-physical VF (ΣF>1 or negative F) "
                      << "must not run — re-assemble. Aborting.\n";
            std::exit(3);
        }
        // The matrix is always installed as the CPU SparseVFOperator. The CPU or
        // GPU route cannot be chosen here: initCommon() runs from the constructor,
        // before setConfig(), so config_.use_gpu still holds its default (false)
        // whatever the configuration holds. initGPU() runs after setConfig() and
        // chooses the route. promoteVfReplaceToGpuOperator() nominates this
        // operator's float32 CSR for the upload. The CPU operator is kept, so a
        // declined GPU route falls back to the CPU solver on the same matrix.
        {
            F_op_ = std::make_unique<SparseVFOperator>(static_cast<size_t>(nn),
                        std::move(indptr), std::move(cols), std::move(data));
            vf_replace_cpu_route_ = true;
            vf_replace_path_ = vfr;
            std::cout << "  [PTM_HMATRIX_VF_REPLACE] REPLACED H-matrix with symmetric per-partner referee "
                         "VF from '" << vfr << "': nnz=" << nnz << ", max ΣF=" << maxrs << ", rows>1=0, "
                         "min entry=" << neg << ", mesh-hash OK. Entries come from occlusion-tested pairs, "
                         "and the assembly makes them reciprocal. Installed as the CPU "
                         "SparseVFOperator. initGPU() promotes it to the GPU radiosity operator when "
                         "radiation.use_gpu is set, and names the route it took."
                      << std::endl;
            // F_ptr_, the ViewFactorMatrix of the sparse constructor, is not
            // repointed by this replacement. If the solver was built from a
            // sparse .vf file rather than an H-matrix or empty base, F_op_ holds
            // the replacement and F_ptr_ the original. Gauss-Seidel reads F_ptr_
            // only, so the CPU route would solve the original matrix. A warning
            // is printed. Nothing is changed.
            if (F_ptr_ != nullptr) {
                std::cerr << "  [PTM_HMATRIX_VF_REPLACE] WARNING: the solver also holds a "
                             "SEPARATE loaded view-factor matrix (" << F_ptr_->numNonZeros()
                          << " nnz) that this replacement does NOT correct. Gauss-Seidel and "
                             "the GPU-decline paths read THAT matrix, not the corrected CSR, so "
                             "results from this configuration may not be the corrected physics. "
                             "A configuration that pairs the corrected CSR with an H-matrix "
                             "or empty-stub base cannot reach this state. If you see "
                             "this line, check which matrix the run solved before "
                             "trusting it.\n";
            }
        }
        // A radiance-prune receipt next to the CSR (written by assemble_vf.py,
        // which pruned small entries at assembly) is summarized in one log line:
        // the threshold eps [W m^-2] and the largest discarded flux. A missing or
        // unreadable receipt prints nothing.
        {
            const std::string rcpt = std::string(vfr) + ".prune_receipt.json";
            std::ifstream rf2(rcpt);
            if (rf2) {
                auto num_after_colon = [](const std::string& s) -> double {
                    size_t c = s.find(':');
                    return (c == std::string::npos) ? 0.0 : std::atof(s.c_str() + c + 1);
                };
                double eps = 0.0, dmax = 0.0;
                bool have_eps = false, have_dmax = false, in_disc = false;
                std::string line;
                while (std::getline(rf2, line)) {
                    if (line.find("\"radiance_prune_eps_Wm2\"") != std::string::npos) {
                        eps = num_after_colon(line); have_eps = true;
                    } else if (line.find("\"discarded_contribution_Wm2\"") != std::string::npos) {
                        in_disc = true;  // its "max" is the very next occurrence
                    } else if (in_disc && line.find("\"max\"") != std::string::npos) {
                        dmax = num_after_colon(line); have_dmax = true; in_disc = false;
                    }
                }
                if (have_eps) {
                    std::cout << "  [PTM_HMATRIX_VF_REPLACE] radiance-prune receipt: eps=" << eps
                              << " W/m^2, max discarded contribution=";
                    if (have_dmax) std::cout << dmax << " W/m^2"; else std::cout << "n/a";
                    std::cout << " (from " << rcpt << ")." << std::endl;
                }
            }
        }
    }

    // The H-matrix approximation is not the standard view-factor method. A
    // warning is printed once when it is the operator this run solves, built in
    // the engine (radiation.use_hmatrix) or read from an H-matrix file. An
    // H-matrix base replaced by a PTM_HMATRIX_VF_REPLACE matrix (the empty stub)
    // is not solved.
    if (use_hmatrix_ && !vf_replace_cpu_route_) {
        std::cerr << "\n*** WARNING: NON-STANDARD RADIATIVE EXCHANGE. This run solves the H-matrix\n"
                     "*** approximation of the view factors (radiation.use_hmatrix: true, or an\n"
                     "*** H-matrix file in radiation.view_factor_file), not the sparse view-factor\n"
                     "*** matrix that is the validated default. Its errors are not those of the\n"
                     "*** sparse method; see docs/radiation-exchange.md section 5.\n" << std::endl;
    }

    // Row-sum correction of the operator (PTM_HMATRIX_ROWFIX). The file holds n
    // float64 reference row sums sum_j F_ij, for example from an offline Monte
    // Carlo calculation. The operator is wrapped as D F D with D diagonal, chosen
    // so that the row sums d_i (F d)_i reach a target. Since D is diagonal,
    // D F D keeps the reciprocity A_i F_ij = A_j F_ji of F. In damp mode
    // (PTM_HMATRIX_ROWFIX_MODE, default) the target is min(stored_i, ref_i),
    // so rows are only reduced. In full mode it is ref_i, capped at RCAP times
    // the stored row sum, so rows may also grow. The row normalization below is
    // then computed from the wrapped operator.
    if (const char* rf = std::getenv("PTM_HMATRIX_ROWFIX")) {
        std::ifstream tf(rf, std::ios::binary);
        std::vector<double> ref(n, 0.0);
        if (tf) tf.read(reinterpret_cast<char*>(ref.data()),
                        static_cast<std::streamsize>(n) * sizeof(double));
        if (!tf) {
            std::cerr << "  [PTM_HMATRIX_ROWFIX] WARNING: could not read " << n
                      << " float64 referee row sums from '" << rf
                      << "'; row-fix DISABLED, running UNCORRECTED (not silent).\n";
        } else if (!F_op_) {
            std::cerr << "  [PTM_HMATRIX_ROWFIX] WARNING: no view-factor operator; row-fix skipped.\n";
        } else {
            const char* modeEnv = std::getenv("PTM_HMATRIX_ROWFIX_MODE");
            const bool full = (modeEnv && std::string(modeEnv) == "full");
            const bool damp = !full;
            std::vector<double> ones(n, 1.0), stored(n, 0.0);
            F_op_->matvec(ones, stored);
            // Targets. Damp: min(stored, ref). Full: ref, capped at RCAP stored so
            // that d does not grow like sqrt(ref/stored) on rows with a small
            // stored sum. In both modes target <= ref.
            const double RCAP  = std::getenv("PTM_HMATRIX_ROWFIX_RCAP")  ? std::atof(std::getenv("PTM_HMATRIX_ROWFIX_RCAP"))  : 4.0;
            const double DMAX  = std::getenv("PTM_HMATRIX_ROWFIX_DMAX")  ? std::atof(std::getenv("PTM_HMATRIX_ROWFIX_DMAX"))  : 4.0;
            const double RELAX = std::getenv("PTM_HMATRIX_ROWFIX_RELAX") ? std::atof(std::getenv("PTM_HMATRIX_ROWFIX_RELAX")) : (full ? 0.25 : 0.5);
            std::vector<double> target(n, 0.0);
            size_t n_capped = 0;
            for (size_t i = 0; i < n; ++i) {
                double t = ref[i];
                if (t < 0.0) t = 0.0;
                if (damp) {
                    target[i] = std::min(stored[i], t);
                } else {
                    double cap = RCAP * stored[i];        // cap for rows with a small stored sum
                    if (t > cap) { t = cap; ++n_capped; }
                    target[i] = t;
                }
            }
            // Symmetric Sinkhorn iteration for d_i (F d)_i = target_i:
            // d_i <- d_i (target_i / (d_i (F d)_i))^RELAX, with RELAX < 1 for
            // under-relaxation. A row with (F d)_i <= 0, possible with negative
            // low-rank entries of an H-matrix, is skipped, and d is clamped to
            // [DMIN, DMAX]. Convergence is checked after the loop.
            std::vector<double> d(n, 1.0), Fd(n, 0.0);
            const int SINK_ITERS = full ? 300 : 50;
            const double DMIN = 1e-3;
            for (int it = 0; it < SINK_ITERS; ++it) {
                F_op_->matvec(d, Fd);
                for (size_t i = 0; i < n; ++i) {
                    if (stored[i] <= 1e-12 || target[i] <= 0.0) { d[i] = 1.0; continue; }
                    double g = Fd[i];
                    if (g <= 1e-30) continue;             // zero or negative (F d)_i
                    double rs = d[i] * g;
                    if (rs > 1e-30) d[i] *= std::pow(target[i] / rs, RELAX);
                    if (d[i] > DMAX) d[i] = DMAX; else if (d[i] < DMIN) d[i] = DMIN;
                }
            }
            F_op_->matvec(d, Fd);
            double maxres = 0.0; size_t nfix = 0; bool dfinite = true;
            for (size_t i = 0; i < n; ++i) {
                if (target[i] > 0.0) maxres = std::max(maxres, std::fabs(d[i] * Fd[i] - target[i]));
                if (std::fabs(d[i] - 1.0) > 1e-6) ++nfix;
                if (!std::isfinite(d[i])) dfinite = false;
            }
            // Full mode can diverge, through d_i > 1 compounding as d_i d_j on rows
            // with a small stored sum, or through negative far-field entries, and a
            // diverged D makes the coupled solve meaningless. The run stops unless
            // every d_i is finite and max_i |d_i (F d)_i - target_i| <= tol
            // (PTM_HMATRIX_ROWFIX_TOL, default 1e-2).
            const char* tolEnv = std::getenv("PTM_HMATRIX_ROWFIX_TOL");
            const double tol = tolEnv ? std::atof(tolEnv) : 1e-2;
            if (!dfinite || !std::isfinite(maxres) || maxres > tol) {
                std::cerr << "  [PTM_HMATRIX_ROWFIX] FATAL: Sinkhorn did NOT converge for "
                          << (damp ? "DAMP" : "FULL") << " mode (max|rowsum-target|=" << maxres
                          << ", finite-d=" << (dfinite ? "yes" : "NO") << ", tolerance=" << tol
                          << "). The corrected view-factor matrix is INVALID (near-zero-stored-row "
                          << "amplification and/or ACA negative entries diverge the FULL congruence). "
                          << "REFUSING to run on a diverged VF. Use PTM_HMATRIX_ROWFIX_MODE=damp, or "
                          << "override PTM_HMATRIX_ROWFIX_TOL (NOT recommended)." << std::endl;
                std::exit(2);
            }
            F_op_ = std::make_unique<CorrectedRowFixOperator>(std::move(F_op_), std::move(d));
            std::cout << "  [PTM_HMATRIX_ROWFIX] " << (damp ? "DAMP" : "FULL")
                      << " symmetric-congruence row-fix to referee '" << rf << "': "
                      << nfix << "/" << n << " faces rescaled, Sinkhorn max|rowsum-target|="
                      << maxres << " <= tol " << tol
                      << " (converged; reciprocity-preserving; F_sky restored)." << std::endl;
            if (full) {
                std::cout << "  [PTM_HMATRIX_ROWFIX] FULL restoration: " << n_capped << "/" << n
                          << " rows capped at " << RCAP << "*stored (partial restoration; referee "
                          << "exceeds " << RCAP << "*stored on these near-zero-stored rows). d clamp ["
                          << DMIN << "," << DMAX << "], under-relax " << RELAX
                          << ". Corrected rowsum = target <= referee <= 1 everywhere." << std::endl;
            }
        }
    }

    // Row normalization w_i = 1/max(1, sum_j F_ij), from one product F 1, applied
    // after every product F x in the solve (docs/radiation-exchange.md, section
    // 4.5). The point estimator of the view factor overestimates in the near
    // field, so on fine or concave meshes some rows sum to more than 1, the
    // radiosity gain exceeds 1 and the iteration diverges.
    {
        std::vector<double> ones(n, 1.0), rowsum(n, 0.0);
        if (F_op_) F_op_->matvec(ones, rowsum);
        vf_row_norm_.assign(n, 1.0);
        size_t n_over = 0;
        double max_rs = 0.0, sum_rs = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double rs = rowsum[i];
            if (rs > 1.0) { vf_row_norm_[i] = 1.0 / rs; ++n_over; }
            max_rs = std::max(max_rs, rs);
            sum_rs += rs;
        }
        vf_row_sum_max_ = max_rs;
        vf_row_norm_count_ = n_over;
        std::cout << "[Radiosity] View-factor row sums Σ_j F_ij: max=" << max_rs
                  << ", mean=" << (n ? sum_rs / static_cast<double>(n) : 0.0)
                  << " (" << n_over << "/" << n
                  << " rows > 1 renormalized for energy conservation)" << std::endl;
        // PTM_DUMP_VF_ROWSUMS=<path> writes the row sums: uint32 n, then n float64
        if (const char* dp = std::getenv("PTM_DUMP_VF_ROWSUMS")) {
            std::ofstream ro(dp, std::ios::binary);
            if (ro) {
                uint32_t nn = static_cast<uint32_t>(n);
                ro.write(reinterpret_cast<const char*>(&nn), sizeof(nn));
                ro.write(reinterpret_cast<const char*>(rowsum.data()),
                         static_cast<std::streamsize>(n) * sizeof(double));
                std::cout << "[Radiosity] Dumped per-face VF row sums -> " << dp << std::endl;
            }
        }
    }
}

void RadiositySolver::setSolarAlbedo(const std::vector<double>& solar_albedo) {
    // The caller passes the albedo the surface boundary condition absorbs with,
    // so the reflected A_i Q_solar and the absorbed (1 - A_i) Q_solar add up to
    // Q_solar on every facet
    if (solar_albedo.size() != emissivity_.size()) {
        std::cerr << "  [RadiositySolver::setSolarAlbedo] WARNING: albedo size "
                  << solar_albedo.size() << " != face count " << emissivity_.size()
                  << "; ignored (keeping previous solar albedo)." << std::endl;
        return;
    }
    solar_reflectivity_ = solar_albedo;
    // Nothing is cached. The visible band is solved again on every call.
}

// Direct-beam (source) albedo, separate from the diffuse albedo of the operator

void RadiositySolver::setSolarSourceAlbedo(const std::vector<double>& source_albedo) {
    if (source_albedo.size() != emissivity_.size()) {
        std::cerr << "  [RadiositySolver::setSolarSourceAlbedo] WARNING: source-albedo size "
                  << source_albedo.size() << " != face count " << emissivity_.size()
                  << "; IGNORED (the visible-band source keeps the STATIC base albedo "
                     "--  remains in force for this run)." << std::endl;
        return;
    }
    solar_albedo_source_ = source_albedo;
    solar_albedo_source_batch_.clear();
    checkSourceAlbedoGPURepresentable();
}

// Taken by value so that a caller finished with its batch can move it in. A
// rejected batch leaves the installed state unchanged.
void RadiositySolver::setSolarSourceAlbedoBatch(
    std::vector<std::vector<double>> source_albedo) {
    for (const auto& v : source_albedo) {
        if (v.size() != emissivity_.size()) {
            std::cerr << "  [RadiositySolver::setSolarSourceAlbedoBatch] WARNING: a per-timestep "
                         "source-albedo vector has size " << v.size() << " != face count "
                      << emissivity_.size() << "; the WHOLE batch override is IGNORED (the "
                         "visible-band source keeps the STATIC base albedo)."
                      << std::endl;
            return;
        }
    }
    solar_albedo_source_batch_ = std::move(source_albedo);
    solar_albedo_source_.clear();
    checkSourceAlbedoGPURepresentable();
}

void RadiositySolver::clearSolarSourceAlbedo() {
    solar_albedo_source_.clear();
    solar_albedo_source_batch_.clear();
    src_albedo_gpu_ok_ = true;
}

// The GPU kernel forms solar_source[i] = reflectivity[i] solar_flux[i] with the
// operator albedo A_op as reflectivity. A source albedo A_src different from A_op
// is applied by scaling the uploaded flux by A_src/A_op, which is undefined as
// A_op -> 0. If any facet has A_op < 1e-6, the GPU two-band path is disabled and
// the CPU two-band solve, which multiplies by A_src directly, runs instead.
void RadiositySolver::checkSourceAlbedoGPURepresentable() {
    src_albedo_gpu_ok_ = true;
    if (solar_albedo_source_.empty() && solar_albedo_source_batch_.empty()) return;
    constexpr double A_OP_MIN = 1e-6;
    size_t n_bad = 0;
    for (size_t i = 0; i < solar_reflectivity_.size(); ++i) {
        if (solar_reflectivity_[i] < A_OP_MIN) ++n_bad;
    }
    if (n_bad == 0) return;
    src_albedo_gpu_ok_ = false;
    static bool warned = false;
    if (!warned) {
        warned = true;
        std::cerr << "  [radiation.albedo] WARNING: " << n_bad
                  << " face(s) carry an operator Bond albedo < " << A_OP_MIN
                  << ", so the incidence-dependent visible SOURCE albedo cannot be "
                     "represented on the GPU (which hard-wires source = A_op * Q). "
                     "Falling back to the exact CPU two-band radiosity for this run "
                     "(correct results, slower)." << std::endl;
    }
}

void RadiositySolver::enableTwoBand() {
    // Band separation needs a Bond albedo from setSolarAlbedo(). Without one the
    // solve stays gray, with a warning.
    if (solar_reflectivity_.empty()) {
        std::cerr << "  [radiation.band_separated] WARNING: two-band requested via config but no "
                     "per-face Bond albedo was supplied (setSolarAlbedo); staying GRAY.\n";
        return;
    }
    if (!two_band_) {
        two_band_ = true;
        std::cout << "  [radiation.band_separated] band-separated radiosity ACTIVE (config): "
                     "visible band absorbs 1-A_i, IR band absorbs eps_i; Q_ind = vis + ir.\n";
#ifdef PTM_GPU_OPENCL
        // two_band_gpu_ok_ is set in initGPU(). If initGPU() ran before this call,
        // the GPU two-band path is not engaged and every solve runs the CPU
        // two-band path, with a warning. To use the GPU, enable two-band (and set
        // the albedo) before RadiationExchangeManager::prepare().
        if (use_gpu_ && !two_band_gpu_ok_) {
            std::cerr << "  [radiation.band_separated] WARNING: two-band was enabled AFTER GPU "
                         "initialization; the single-GPU two-band path is NOT engaged -> running "
                         "CPU two-band radiosity (correct results, slower). Enable two-band before "
                         "initGPU to use the GPU two-band mirror.\n";
        }
#endif
    }
}

RadiositySolver::RadiositySolver(const ViewFactorMatrix& F,
                                 const std::vector<double>& emissivity,
                                 const std::vector<double>& areas)
    : F_op_(std::make_unique<ViewFactorOperator>(F)),
      F_ptr_(&F),
      use_hmatrix_(false) {
    initCommon(emissivity, areas);
}

RadiositySolver::RadiositySolver(const HMatrixViewFactor& H,
                                 const std::vector<double>& emissivity,
                                 const std::vector<double>& areas)
    : F_op_(std::make_unique<HMatrixOperator>(H)),
      F_ptr_(nullptr),
      use_hmatrix_(true) {
    initCommon(emissivity, areas);
}

// Defined here, where the forward-declared GPU types are complete
RadiositySolver::~RadiositySolver() = default;

void RadiositySolver::initGPU() {
#ifdef PTM_GPU_OPENCL
    if (config_.verbose) {
        std::cout << "[RadiositySolver] initGPU called: use_gpu=" << config_.use_gpu
                  << ", use_hmatrix=" << use_hmatrix_
                  << ", F_ptr_=" << (F_ptr_ ? "valid" : "null") << std::endl;
    }

    if (!config_.use_gpu) {
        if (config_.verbose) {
            std::cout << "[RadiositySolver] GPU not requested, using CPU path" << std::endl;
        }
        // No GPU rung is tried on this path, so a replacement matrix is not
        // promoted and the CPU solve is left as it is. Even a route forced by
        // PTM_HMATRIX_VF_REPLACE_GPU is ignored here, with a message.
        promoteVfReplaceToGpuOperator(false);   // reports ROUTE = CPU
        return;
    }

    // The configuration is known here (initCommon ran before setConfig), so this
    // is where the route of a PTM_HMATRIX_VF_REPLACE matrix is chosen
    promoteVfReplaceToGpuOperator(true);

    // Two-band radiosity on the GPU solves the IR band (eps and 1 - eps, no solar
    // source) and the visible band (absorptance 1 - A, reflectance A, source A Q,
    // no emission) and sums the absorbed fluxes (solveGPUTwoBand). The GPU Jacobi
    // kernel applies the row normalization w inside the iteration, as the CPU
    // Jacobi does, so both iterate B = S + rho (w F) B. Jacobi converges if and
    // only if the spectral radius of rho (w F) is below 1, and its row-sum bound
    //     gain = rho_max max_i (w_i sum_j F_ij) = rho_max max_i min(sum_j F_ij, 1)
    // is below 1 unless rho_max >= 1, a perfect reflector (A >= 1 or eps <= 0).
    // Only that case declines the GPU here.
    if (two_band_) {
        // Largest row sum after normalization, <= 1
        const double sigma_eff = std::min(vf_row_sum_max_, 1.0);
        double rho_max = 0.0;
        for (double r : reflectivity_) rho_max = std::max(rho_max, r);          // IR: 1-ε
        for (double a : solar_reflectivity_) rho_max = std::max(rho_max, a);    // visible: A
        const double gain = rho_max * sigma_eff;
        if (!std::isfinite(gain) || gain >= 1.0) {
            std::cout << "[RadiositySolver] PTM_RAD_TWO_BAND: Jacobi gain ρ_max·max_i min(Σ_j F_ij,1)"
                      << " = " << rho_max << " × " << sigma_eff << " = " << gain
                      << " ≥ 1 — the radiosity series does not converge on this enclosure "
                         "(perfect reflector: A ≥ 1 or ε ≤ 0). Forcing the CPU two-band solve, "
                         "which carries the same divergence but in float64 with a residual "
                         "report. Fix the optical properties.\n";
            releaseVfReplaceGpuOperator("GPU two-band declined this enclosure.");
            return;
        }
        if (use_hmatrix_ || !gpuCsrAvailable()) {
            std::cout << "[RadiositySolver] PTM_RAD_TWO_BAND: GPU two-band needs a sparse VF "
                         "(H-matrix here); using the CPU two-band solve.\n";
            releaseVfReplaceGpuOperator("GPU two-band declined this enclosure.");
            return;
        }
        // Continue to the multi-GPU pool, then the single GPU. Both run the two
        // bands: solveBatch() for the pool, solveGPUTwoBand() for one GPU.
    }

    // The GPU solver needs a sparse view-factor matrix
    if (use_hmatrix_) {
        std::cerr << "Warning: GPU radiosity solver not supported with H-matrix; "
                  << "using CPU path\n";
        releaseVfReplaceGpuOperator("No GPU rung engaged.");
        return;
    }

    if (!gpuCsrAvailable()) {
        std::cerr << "Warning: GPU radiosity solver requires sparse view factor matrix\n";
        releaseVfReplaceGpuOperator("No GPU rung engaged.");
        return;
    }

    size_t n = emissivity_.size();
    size_t nnz = gpuCsrNumNonZeros();

    // The multi-GPU pool handles gray and two-band solves. The per-device solvers
    // return the two bands separately to solveBatch().
    const bool want_pool = (config_.gpu_devices > 1)
                            || !config_.gpu_device_ids.empty();

    // Device footprint. The single GPU and every pool device each hold a full
    // copy of the CSR. The solver splits it into sub-buffers for 32-bit
    // addressing, so nnz has no limit per buffer. The copy and the working
    // buffers must fit in the device memory.
    const size_t csr_bytes = nnz * sizeof(float)      // values (float on device)
                           + nnz * sizeof(int)        // column indices
                           + (n + 1) * sizeof(int);   // row pointers (int32 on device)
    // Working set in units of one n-float buffer. Gray: radiosity,
    // radiosity_new, F_B, temperatures, solar_flux, emission, solar_source,
    // indirect_flux, emissivity, reflectivity and row_norm (11), plus 4 for the
    // residual scratch, plus 1 for the partial-max buffers and driver slack, 16 in
    // all. Two-band adds radiosity_vis, radiosity_vis_new, F_B_vis,
    // emissivity_vis, reflectivity_vis, indirect_flux_vis and zeros (7) and
    // reserves 26.
    const size_t working_bytes = (two_band_ ? 26 : 16) * n * sizeof(float);
    const size_t needed_bytes = csr_bytes + working_bytes;

    // The copy must fit in device memory less a reserve for the driver and kernel
    // scratch, max(15% of the device memory, 2 GiB)
    auto deviceReserve = [](size_t global_mem) -> size_t {
        return std::max<size_t>((global_mem / 100) * 15,
                                static_cast<size_t>(2) * 1024 * 1024 * 1024);
    };
    // Smallest margin [GiB] the fit may leave: gpu.min_vram_margin_gib (default
    // 2.0) or PTM_GPU_MIN_VRAM_MARGIN_GIB, resolved in gpu_guardrails.h. 0 checks
    // the fit only. The reserve above is shared with every other user of the
    // device, in particular the GPU thermal pool, which allocates its own working
    // set on the devices that hold the CSR copy while the copy stays resident.
    // Neither path accounts for the other, so a thin margin is judged by the
    // policy in gpu_guardrails.h rather than accepted.
    const double min_margin_gib = gpu::guardrails::minVramMarginGib();
    const size_t min_margin_bytes =
        (min_margin_gib > 0.0)
            ? static_cast<size_t>(min_margin_gib * 1024.0 * 1024.0 * 1024.0)
            : 0;
    auto deviceMargin = [&](size_t global_mem) -> long long {
        // Signed: a negative margin is the interesting case and must not wrap.
        const long long avail =
            static_cast<long long>(global_mem) -
            static_cast<long long>(deviceReserve(global_mem));
        return avail - static_cast<long long>(needed_bytes);
    };
    // Whether this host has already held a copy at least this large. The record
    // is written only after a successful upload.
    bool host_carried_before = false;
    {
        gpu::VramProfile rec;
        if (gpu::loadVramProfile(rec)) {
            host_carried_before =
                rec.largest_committed_replica_bytes >= needed_bytes;
        }
    }
    auto fitsDevice = [&](size_t global_mem, const std::string& vendor) -> bool {
        const bool fits_raw =
            global_mem > deviceReserve(global_mem)
            && needed_bytes <= global_mem - deviceReserve(global_mem);
        if (!fits_raw) return false;
        if (min_margin_bytes == 0) return true;
        const long long margin = deviceMargin(global_mem);
        const double margin_gib = margin / (1024.0 * 1024.0 * 1024.0);
        // Whether the radiosity copy and the thermal pool are on separate
        // devices on this rung. The pool path decides placement before this
        // check. The single-GPU rung cannot choose its device.
        const bool separation_in_force =
            gpu::guardrails::placementDecision().disjoint;
        const auto verdict = gpu::guardrails::judgeVramMargin(
            margin_gib, separation_in_force, host_carried_before, vendor);
        if (verdict == gpu::guardrails::MarginVerdict::Pass) return true;
        // Every verdict other than Pass is logged, a refusal, a waiver or an
        // advisory. The message is formatted on a local stream (see gb below).
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(2)
            << "[Radiosity] VRAM-margin policy: replica would fit with "
            << margin_gib << " GiB of margin, below the " << min_margin_gib
            << " GiB floor (gpu.min_vram_margin_gib"
            << (gpu::guardrails::policy().min_vram_margin_explicit
                    ? ", set explicitly"
                    : ", built-in default")
            << "). ";
        switch (verdict) {
            case gpu::guardrails::MarginVerdict::Pass:
                break;                                  // handled above
            case gpu::guardrails::MarginVerdict::Advisory:
                msg << "ADVISORY ONLY on this host. The co-residency wedge "
                       "this floor guards against is known on macOS with AMD GPUs. "
                       "Proceeding with the GPU rung. Set "
                       "gpu.min_vram_margin_gib explicitly (or "
                       "PTM_GPU_MIN_VRAM_MARGIN_GIB) to enforce it here.\n";
                break;
            case gpu::guardrails::MarginVerdict::WaiveSeparation:
                msg << "WAIVED by gpu.thin_margin_policy: separate -- the "
                       "radiosity replica and the GPU thermal pool are on "
                       "DISJOINT dies, which is the co-residency mitigation "
                       "this floor stands in for, and the margin is above the "
                    << gpu::guardrails::policy().hard_min_vram_margin_gib
                    << " GiB hard floor. Keeping the GPU rung.\n";
                break;
            case gpu::guardrails::MarginVerdict::WaiveHostRecord:
                msg << "WAIVED below the "
                    << gpu::guardrails::policy().hard_min_vram_margin_gib
                    << " GiB hard floor on MEASURED host history: this host has "
                       "already committed a replica at least this large "
                       "successfully, and the pools are on disjoint dies. "
                       "Keeping the GPU rung.\n";
                break;
            case gpu::guardrails::MarginVerdict::Refuse:
                msg << "REFUSING this GPU rung on this host (macOS+AMD, or an "
                       "explicit policy): the GPU thermal pool allocates on the "
                       "same dies and is not counted by the fit check.";
                if (gpu::guardrails::toLower(
                        gpu::guardrails::policy().thin_margin_policy)
                        == "separate"
                    && !separation_in_force) {
                    msg << " gpu.thin_margin_policy: separate could NOT be "
                           "honored here -- the two pools are not on disjoint "
                           "dies (the single-GPU rung cannot choose its device, "
                           "and a one-GPU host cannot be split), so there is no "
                           "mitigation to waive the floor for.";
                }
                msg << "\n";
                break;
        }
        std::cout << msg.str();
        return verdict == gpu::guardrails::MarginVerdict::Advisory
            || verdict == gpu::guardrails::MarginVerdict::WaiveSeparation
            || verdict == gpu::guardrails::MarginVerdict::WaiveHostRecord;
    };
    // Size in GiB, formatted on a local stream. std::cout may carry
    // std::scientific and a precision of 1 from an earlier progress banner.
    auto gb = [](size_t b) -> std::string {
        std::ostringstream o;
        o << std::fixed << std::setprecision(2) << (b / (1024.0 * 1024.0 * 1024.0));
        return o.str();
    };
    // Same, for the signed margin (a negative value must read as negative, not
    // wrap through size_t).
    auto signedGb = [](long long b) -> std::string {
        std::ostringstream o;
        o << std::fixed << std::setprecision(2)
          << std::showpos << (b / (1024.0 * 1024.0 * 1024.0));
        return o.str();
    };
    // Advisory, always on. The margin left by the fit is shared with the GPU
    // thermal pool, which allocates on the same devices while the CSR copy stays
    // resident. Its largest buffers (buf_flux_all and buf_output_temps in
    // thermal_opencl.cpp) take n_faces n_steps 4 bytes each. Below
    // gpu.placement_margin_gib (default 4 GiB) a warning is printed.
    // Below gpu.min_vram_margin_gib, gpu::guardrails::judgeVramMargin() drops
    // the GPU rung (radiosity runs on the CPU), keeps it when the two pools are
    // on separate devices (gpu.placement_policy), or only prints an advisory,
    // depending on the thin-margin policy and the vendor.
    auto warnIfThinMargin = [&](size_t global_mem, size_t n_dev) {
        const double advisory_gib =
            gpu::guardrails::policy().placement_margin_gib;
        const double margin_gib =
            deviceMargin(global_mem) / (1024.0 * 1024.0 * 1024.0);
        if (margin_gib >= advisory_gib) return;
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(2)
            << "[Radiosity] WARNING: only " << margin_gib
            << " GiB of VRAM margin per device after this replica, on "
            << n_dev << " device(s). The GPU thermal pool allocates on these "
               "same dies while the replica stays resident (~0.77 GiB/device "
               "at gpu_batch_size=100000, n_layers=23, 961 steps) and is NOT "
               "counted by this check. Raise gpu.min_vram_margin_gib to refuse "
               "thin-margin GPU rungs, set gpu.placement_policy: disjoint to "
               "keep the two pools off the same dies, or lower "
               "radiation.gpu_devices / thermal.gpu_devices.\n";
        std::cout << msg.str();
    };
    // Per-host VRAM record (gpu/machine_profile.h): the device memory of this
    // host and the largest CSR copy it has held, logged once per run. The
    // record is written only after a successful upload. The default margin of
    // 2 GiB suits 32 GiB devices, so a note is printed when it exceeds 10% of
    // the device memory.
    bool host_vram_context_printed = false;
    auto noteHostVram = [&](size_t global_mem, int n_dev,
                            const std::string& name, const std::string& vendor) {
        gpu::noteVramDevice(global_mem, n_dev, name, vendor);
        if (host_vram_context_printed) return;
        host_vram_context_printed = true;
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        const double dev_gib = global_mem / kGiB;
        if (min_margin_gib > 0.0 && dev_gib > 0.0
            && min_margin_gib > 0.10 * dev_gib) {
            std::ostringstream m;
            m << std::fixed << std::setprecision(2)
              << "[Radiosity] NOTE: the " << min_margin_gib
              << " GiB VRAM-margin floor is "
              << (100.0 * min_margin_gib / dev_gib)
              << "% of this device's " << dev_gib
              << " GiB. The 2.0 GiB default was calibrated on 32 GiB dies; on a "
                 "smaller device set gpu.min_vram_margin_gib to something this "
                 "host can actually leave behind.\n";
            std::cout << m.str();
        }
        gpu::VramProfile rec;
        if (gpu::loadVramProfile(rec)
            && rec.largest_committed_replica_bytes > 0) {
            std::ostringstream m;
            m << std::fixed << std::setprecision(2)
              << "[Radiosity] host VRAM record: largest replica committed here "
              << (rec.largest_committed_replica_bytes / kGiB) << " GiB/device on "
              << rec.committed_devices << " device(s), leaving "
              << (rec.committed_margin_bytes / kGiB) << " GiB of margin ("
              << rec.updated_utc << ", " << gpu::vramProfilePath() << ").\n";
            std::cout << m.str();
        }
    };

    gpu::opencl::RadiosityOpenCLConfig gpu_config;
    gpu_config.max_iterations = config_.max_iterations;
    gpu_config.convergence_tolerance = config_.convergence_tolerance;
    gpu_config.convergence_check_interval = config_.convergence_check_interval;
    gpu_config.verbose = config_.verbose;
    // Two-band solves start cold, so the visible band does not start from the IR
    // radiosity and the result matches the CPU path, which always starts cold
    if (two_band_) gpu_config.warm_start = false;

    std::vector<float> emissivity_f(n);
    std::vector<float> reflectivity_f(n);
    for (size_t i = 0; i < n; ++i) {
        emissivity_f[i] = static_cast<float>(emissivity_[i]);
        reflectivity_f[i] = static_cast<float>(reflectivity_[i]);
    }
    // The row normalization belongs to the operator, so it is uploaded once per
    // device with the CSR. It is uploaded even when every w_i is 1, where it
    // changes nothing, so that there is one code path for every mesh.
    std::vector<float> row_norm_f(n, 1.0f);
    for (size_t i = 0; i < n && i < vf_row_norm_.size(); ++i) {
        row_norm_f[i] = static_cast<float>(vf_row_norm_[i]);
    }

    // Visible-band absorptance and reflectance (1 - A, A), uploaded once per
    // device when band separation is on. With its own device buffers the
    // visible band can share one width-2 traversal with the IR band.
    std::vector<float> vis_emiss_f, vis_refl_f;
    if (two_band_) {
        vis_emiss_f.resize(n);
        vis_refl_f.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const double A = (i < solar_reflectivity_.size()) ? solar_reflectivity_[i] : 0.0;
            vis_refl_f[i]  = static_cast<float>(A);
            vis_emiss_f[i] = static_cast<float>(1.0 - A);
        }
    }

    // Single-GPU rung of the fallback sequence. Returns true if it engaged the
    // GPU. Every failure is logged. uploadViewFactors can throw, so the upload
    // is in a try block.
    auto try_single_gpu = [&]() -> bool {
        gpu_solver_ = std::make_unique<gpu::opencl::RadiosityOpenCLSolver>(n, gpu_config);
        if (!gpu_solver_->initialize()) {
            std::cerr << "[Radiosity] single-GPU solver failed to initialize.\n";
            gpu_solver_.reset();
            return false;
        }
        // Test hook: PTM_RAD_FORCE_SINGLE_FAIL makes this rung fail, to exercise
        // the fallback to the CPU
        if (std::getenv("PTM_RAD_FORCE_SINGLE_FAIL")) {
            std::cerr << "[Radiosity] PTM_RAD_FORCE_SINGLE_FAIL set: forcing single-GPU "
                         "rung failure (test); degrading to CPU radiosity.\n";
            gpu_solver_.reset();
            return false;
        }
        const size_t dev_mem = gpu_solver_->getDeviceInfo().global_mem_size;
        const std::string dev_vendor = gpu_solver_->getDeviceInfo().vendor;
        noteHostVram(dev_mem, 1, gpu_solver_->getDeviceInfo().name, dev_vendor);
        if (!fitsDevice(dev_mem, dev_vendor)) {
            // The message names the test that failed: the fit, or the margin policy
            std::cout << "[Radiosity] single-GPU: CSR replica + working "
                      << gb(needed_bytes) << " GB (values fp32, indices int32) "
                      << (deviceMargin(dev_mem) >= 0
                              ? "refused by the VRAM-margin policy on device ("
                              : "does not fit device (")
                      << gb(dev_mem) << " GB VRAM, reserve "
                      << gb(deviceReserve(dev_mem)) << " GB).\n";
            gpu_solver_.reset();
            return false;
        }
        try {
            // withGpuCsr() supplies the CSR from either source. A
            // PTM_HMATRIX_VF_REPLACE matrix is float32, the device format, and is
            // passed by reference. A ViewFactorMatrix uses the float64 overload.
            withGpuCsr([&](const auto& vals, const auto& cols, const auto& rowptr) {
                gpu_solver_->uploadViewFactors(vals, cols, rowptr);
            });
            gpu_solver_->uploadFaceProperties(emissivity_f, reflectivity_f);
            gpu_solver_->uploadRowNorm(row_norm_f);
            if (two_band_) {
                gpu_solver_->uploadVisibleProperties(vis_emiss_f, vis_refl_f);
            }
        } catch (const std::exception& e) {
            std::cerr << "[Radiosity] single-GPU CSR upload failed: " << e.what() << "\n";
            gpu_solver_.reset();
            return false;
        }
        // Record the largest copy this host has held
        gpu::noteCommittedReplica(needed_bytes, deviceMargin(dev_mem), 1);
        use_gpu_ = true;
        if (two_band_) {
            two_band_gpu_ok_ = true;
            std::cout << "[RadiositySolver] PTM_RAD_TWO_BAND: single-GPU band-separated "
                         "radiosity ENABLED (IR solar=0 + visible ε←1-A/ρ←A; row norm applied "
                         "in-kernel on " << vf_row_norm_count_ << "/" << emissivity_.size()
                      << " faces).\n";
        }
        gpu::guardrails::advisePlacementUnavailable(
            "single-GPU radiosity rung",
            deviceMargin(dev_mem) / (1024.0 * 1024.0 * 1024.0), dev_vendor);
        std::cout << "[Radiosity] ACTIVE RUNG: single-GPU radiosity ("
                  << gb(needed_bytes) << " GB CSR+working on a " << gb(dev_mem)
                  << " GB device, margin " << signedGb(deviceMargin(dev_mem))
                  << " GiB over the " << gb(deviceReserve(dev_mem))
                  << " GB reserve); placement: "
                  << gpu::guardrails::placementDecision().summary << ".\n";
        warnIfThinMargin(dev_mem, 1);
        // The matrix is on the device, so the host nomination is dropped. This
        // also clears F_ptr_, so a CPU fallback later in the run uses the fused
        // two-band Jacobi rather than Gauss-Seidel (use_gs depends on F_ptr_).
        releaseVfReplaceGpuOperator("CSR uploaded to the device.");
        return true;
    };

    // Fallback sequence: multi-GPU pool, then single GPU, then CPU. Each step
    // down is logged, and the rung in use is named.

    // Rung 1: multi-GPU pool, when gpu_devices > 1 or device ids are given. It
    // serves the gray and the band-separated solve (solveBatch()). On any
    // failure the single-GPU rung is tried.
    if (want_pool) {
        // Devices to use, chosen as for the thermal pool
        std::vector<gpu::opencl::OpenCLDeviceInfo> all_gpus =
            gpu::opencl::OpenCLContext::enumerateGPUs(true);
        std::vector<int> chosen_ids;
        if (!config_.gpu_device_ids.empty()) {
            for (int id : config_.gpu_device_ids) {
                if (id >= 0 && static_cast<size_t>(id) < all_gpus.size()) {
                    chosen_ids.push_back(id);
                } else {
                    std::cerr << "Warning: rad-gpu-device-id " << id
                              << " out of range (have " << all_gpus.size()
                              << " GPUs); skipping\n";
                }
            }
        } else {
            const int n_req = (config_.gpu_devices == 0)
                ? static_cast<int>(all_gpus.size())
                : std::min<int>(config_.gpu_devices,
                                static_cast<int>(all_gpus.size()));
            for (int i = 0; i < n_req; ++i) chosen_ids.push_back(i);
        }

        // GPU placement policy (gpu.placement_policy). Evaluated before the fit
        // check, since it changes which devices are in the pool. When the
        // margin is thin, `auto` gives the radiosity and thermal pools separate
        // devices, so a GPU thermal dispatch never runs on a device that holds
        // the CSR copy. The main program applies the thermal half of the
        // decision after prepare() returns.
        if (!chosen_ids.empty()) {
            size_t probe_mem = all_gpus[chosen_ids.front()].global_mem_size;
            std::string probe_vendor = all_gpus[chosen_ids.front()].vendor;
            for (int id : chosen_ids) {
                if (all_gpus[id].global_mem_size < probe_mem) {
                    probe_mem = all_gpus[id].global_mem_size;
                    probe_vendor = all_gpus[id].vendor;
                }
            }
            const double probe_margin_gib =
                deviceMargin(probe_mem) / (1024.0 * 1024.0 * 1024.0);
            const std::vector<int> before = chosen_ids;
            chosen_ids = gpu::guardrails::decidePlacement(
                chosen_ids, static_cast<int>(all_gpus.size()), probe_margin_gib,
                probe_vendor, !config_.gpu_device_ids.empty());
            // The pool needs at least 2 devices. With fewer, the single-GPU
            // rung runs on a device it picks itself, so the separation could not
            // be kept. The placement then reverts to shared.
            if (gpu::guardrails::placementDecision().disjoint
                && chosen_ids.size() < 2) {
                gpu::guardrails::revertPlacementToShared(
                    "the radiosity pool would be left with fewer than 2 devices "
                    "and would degrade to the single-GPU rung, which does not "
                    "choose its own device");
                chosen_ids = before;
            }
        }

        std::vector<gpu::opencl::OpenCLDeviceInfo> chosen;
        for (int id : chosen_ids) chosen.push_back(all_gpus[id]);

        bool pool_ok = chosen.size() >= 2;
        if (!pool_ok) {
            std::cout << "[Radiosity] multi-GPU pool: only " << chosen.size()
                      << " device(s) selected; degrading to single-GPU.\n";
        }
        // Fit on the smallest device, since each device holds the full CSR
        size_t min_dev = pool_ok ? chosen.front().global_mem_size : 0;
        std::string min_dev_vendor = pool_ok ? chosen.front().vendor : std::string();
        if (pool_ok) {
            for (const auto& d : chosen) {
                if (d.global_mem_size < min_dev) {
                    min_dev = d.global_mem_size;
                    min_dev_vendor = d.vendor;
                }
            }
            noteHostVram(min_dev, static_cast<int>(chosen.size()),
                         chosen.front().name, min_dev_vendor);
            if (!fitsDevice(min_dev, min_dev_vendor)) {
                pool_ok = false;
                // Names the test that failed, as on the single-GPU rung
                std::cout << "[Radiosity] multi-GPU pool: CSR replica " << gb(needed_bytes)
                          << " GB (values fp32, indices int32) "
                          << (deviceMargin(min_dev) >= 0
                                  ? "refused by the VRAM-margin policy on the smallest device ("
                                  : "does not fit the smallest device (")
                          << gb(min_dev)
                          << " GB VRAM, reserve " << gb(deviceReserve(min_dev))
                          << " GB); degrading to single-GPU.\n";
            }
        }

        // Test hook: PTM_RAD_FORCE_POOL_FAIL makes the pool rung fail, to
        // exercise the fallback to a single GPU
        if (pool_ok && std::getenv("PTM_RAD_FORCE_POOL_FAIL")) {
            std::cout << "[Radiosity] PTM_RAD_FORCE_POOL_FAIL set: forcing multi-GPU "
                         "pool failure (test); degrading to single-GPU.\n";
            pool_ok = false;
        }

        if (pool_ok) {
            gpu::opencl::RadiosityGPUPoolConfig pool_cfg;
            pool_cfg.devices = chosen;
            pool_cfg.inter_batch_pause_ms = config_.gpu_inter_batch_pause_ms;
            pool_cfg.verbose = config_.verbose;

            gpu::opencl::RadiosityOpenCLConfig solver_cfg;
            solver_cfg.max_iterations = config_.max_iterations;
            solver_cfg.convergence_tolerance = config_.convergence_tolerance;
            solver_cfg.convergence_check_interval = config_.convergence_check_interval;
            solver_cfg.verbose = config_.verbose;
            // Steps go to different devices, so no warm start between batches
            solver_cfg.warm_start = false;

            gpu_pool_ = std::make_unique<gpu::opencl::RadiosityGPUDevicePool>(
                std::move(pool_cfg));
            bool ok = gpu_pool_->initialize(n, solver_cfg);
            if (ok) {
                try {
                    // Same one resolution as the single-GPU rung above.
                    withGpuCsr([&](const auto& vals, const auto& cols,
                                   const auto& rowptr) {
                        ok = gpu_pool_->uploadStaticData(vals, cols, rowptr,
                                                         emissivity_f, reflectivity_f,
                                                         row_norm_f,
                                                         vis_emiss_f, vis_refl_f);
                    });
                } catch (const std::exception& e) {
                    std::cerr << "[Radiosity] multi-GPU pool CSR upload failed: "
                              << e.what() << "\n";
                    ok = false;
                }
            }
            if (!ok) {
                std::cout << "[Radiosity] multi-GPU pool init/upload failed; "
                             "degrading to single-GPU.\n";
                gpu_pool_.reset();
            } else {
                // Record the largest copy this host has held
                gpu::noteCommittedReplica(needed_bytes, deviceMargin(min_dev),
                                          static_cast<int>(gpu_pool_->numDevices()));
                // The pool sets the same flags as the single-GPU rung, so that
                // isGPUTwoBand() and the per-step solve() see a GPU rung.
                // gpu_solver_ stays null, which tells the two rungs apart.
                use_gpu_ = true;
                if (two_band_) two_band_gpu_ok_ = true;
                // The configured value only. The batch size is resolved per sweep
                // by resolvePoolBatchSize(), which needs the step count.
                pool_batch_size_ = config_.gpu_batch_size;
                std::cout << "[Radiosity] ACTIVE RUNG: multi-GPU pool, "
                          << gpu_pool_->numDevices() << " device(s); CSR replica "
                          << gb(needed_bytes) << " GB/device (smallest device "
                          << gb(min_dev) << " GB VRAM, margin "
                          << signedGb(deviceMargin(min_dev))
                          << " GiB over the " << gb(deviceReserve(min_dev))
                          << " GB reserve); gpu_batch_size="
                          << (pool_batch_size_ > 0 ? std::to_string(pool_batch_size_)
                                                   : std::string("auto"))
                          << " (resolved per sweep); row norm applied in-kernel on "
                          << vf_row_norm_count_ << "/" << n << " faces; "
                             "placement: "
                          << gpu::guardrails::placementDecision().summary << ".\n";
                warnIfThinMargin(min_dev, gpu_pool_->numDevices());
                releaseVfReplaceGpuOperator("CSR replicated to every pool device.");
                return;  // pool active
            }
        }
        // Any pool failure continues to the single-GPU rung
    }

    // Rung 2: single GPU. Rung 3, the CPU, runs when this returns false.
    if (!try_single_gpu()) {
        releaseVfReplaceGpuOperator("No GPU rung engaged.");
        std::cout << "[Radiosity] ACTIVE RUNG: CPU radiosity (no GPU rung available; "
                     "normal for very large meshes or headless devices).\n";
    }
#endif
}

void RadiositySolver::promoteVfReplaceToGpuOperator(bool gpu_rung_reachable) {
    // Only for a PTM_HMATRIX_VF_REPLACE matrix held in a CPU SparseVFOperator
    if (!vf_replace_cpu_route_ || vf_replace_gpu_route_) return;
    auto* sparse = dynamic_cast<SparseVFOperator*>(F_op_.get());
    if (!sparse) return;

    // The route follows radiation.use_gpu. PTM_HMATRIX_VF_REPLACE_GPU or
    // PTM_HMATRIX_VF_REPLACE_CPU overrides it, and setting both stops the run.
    const char* force_gpu = std::getenv("PTM_HMATRIX_VF_REPLACE_GPU");
    const char* force_cpu = std::getenv("PTM_HMATRIX_VF_REPLACE_CPU");
    if (force_gpu && force_cpu) {
        std::cerr << "  [PTM_HMATRIX_VF_REPLACE] FATAL: both PTM_HMATRIX_VF_REPLACE_GPU and "
                     "PTM_HMATRIX_VF_REPLACE_CPU are set. They select opposite routes; "
                     "refusing to guess which one you meant. Unset one.\n";
        std::exit(3);
    }
    bool want_gpu = force_gpu ? true : (force_cpu ? false : config_.use_gpu);
    const char* why = force_gpu ? "PTM_HMATRIX_VF_REPLACE_GPU forces it"
                    : force_cpu ? "PTM_HMATRIX_VF_REPLACE_CPU forces it"
                                : "radiation.use_gpu in the config";
    if (want_gpu && !gpu_rung_reachable) {
        // initGPU() tries no GPU rung when radiation.use_gpu is false, so a
        // forced GPU route has no consumer and would change the CPU solve. It
        // is ignored, with a message.
        std::cout << "  [PTM_HMATRIX_VF_REPLACE] " << why << ", but radiation.use_gpu is false "
                     "so no GPU rung is attempted at all -- the forced GPU route CANNOT be "
                     "honored and is being IGNORED. Set radiation.use_gpu: true to reach a GPU "
                     "rung.\n";
        want_gpu = false;
        why = "forced GPU route unreachable with radiation.use_gpu false";
    }
    if (!want_gpu) {
        std::cout << "  [PTM_HMATRIX_VF_REPLACE] ROUTE = CPU (" << why
                  << "): running the CPU SparseVFOperator (fused width-2 two-band Jacobi).\n";
        return;
    }

    // Nominate the operator's own CSR for upload. The device stores values as
    // float32, as the SparseVFOperator does, so the arrays are passed to
    // uploadViewFactors() by reference without a copy. The operator stays
    // installed as F_op_. If no rung takes it, releaseVfReplaceGpuOperator()
    // drops the nomination and the run continues on the CPU operator.
    // The column indices bind to the uploader's std::vector<int>, so int32_t and
    // int must be the same type.
    static_assert(std::is_same<int32_t, int>::value,
                  "GPU CSR upload binds SparseVFOperator's std::vector<int32_t> column "
                  "indices to std::vector<int>; these must be the same type.");
    vf_replace_gpu_src_ = sparse;
    vf_replace_hmatrix_saved_ = use_hmatrix_;
    use_hmatrix_ = false;   // a sparse CSR is going to the device, not an H-matrix
    vf_replace_gpu_route_ = true;
    vf_replace_cpu_route_ = false;   // not the active route, but the operator stays installed

    std::cout << "  [PTM_HMATRIX_VF_REPLACE] ROUTE = GPU (" << why << "): promoted the corrected "
                 "VF from '" << vf_replace_path_ << "' to the GPU radiosity operator ("
              << sparse->values().size() << " stored entries, float32 -- uploaded straight from "
                 "the CPU operator's own CSR, no host replica). The CPU SparseVFOperator stays "
                 "installed, so if no GPU rung engages this run falls back to the production CPU "
                 "solver, not to Gauss-Seidel.\n";
}

void RadiositySolver::releaseVfReplaceGpuOperator(const char* why) {
    if (!vf_replace_gpu_route_) return;
    F_ptr_ = nullptr;                  // keeps solveTwoBand on the fused Jacobi
    vf_replace_gpu_src_ = nullptr;     // drop the nomination, the operator keeps its CSR
    use_hmatrix_ = vf_replace_hmatrix_saved_;
    vf_replace_gpu_route_ = false;
    vf_replace_cpu_route_ = true;
    std::cout << "  [PTM_HMATRIX_VF_REPLACE] " << why
              << " Dropped the GPU nomination; the CPU SparseVFOperator "
                 "that was installed all along is what this run uses.\n";
}

bool RadiositySolver::hasGPUPool() const {
#ifdef PTM_GPU_OPENCL
    return gpu_pool_ != nullptr;
#else
    return false;
#endif
}

int RadiositySolver::gpuPoolDeviceCount() const {
#ifdef PTM_GPU_OPENCL
    return gpu_pool_ ? static_cast<int>(gpu_pool_->numDevices()) : 0;
#else
    return 0;
#endif
}

SpectralRadiusEstimate RadiositySolver::estimateSpectralRadius(int max_iterations,
                                                               double rel_tol,
                                                               uint64_t seed) const {
    SpectralRadiusEstimate est;
    if (!F_op_) return est;                      // no operator loaded
    const size_t n = F_op_->numRows();
    est.n = n;
    if (n == 0 || F_op_->numCols() != n) return est;   // not square: rho undefined
    if (max_iterations < 1) return est;

    // Power iteration from a non-negative start with a fixed seed. F is
    // entrywise >= 0, so a strictly positive start has a component on the
    // Perron vector. If F v = 0 the estimate is reported as failed, not as
    // rho = 0.
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::vector<double> v(n), w(n, 0.0);
    double vnorm = 0.0;
    for (size_t i = 0; i < n; ++i) { v[i] = std::abs(gauss(rng)); vnorm += v[i] * v[i]; }
    vnorm = std::sqrt(vnorm);
    if (!(vnorm > 0.0)) return est;
    for (size_t i = 0; i < n; ++i) v[i] /= vnorm;

    const auto t0 = std::chrono::steady_clock::now();
    double lam = 0.0;
    int it = 0;
    for (it = 1; it <= max_iterations; ++it) {
        F_op_->matvec(v, w);
        // The solvers multiply row i of F x by w_i = 1/max(1, sum_j F_ij), so
        // the operator they iterate is diag(w) F. Raw F would overstate rho on
        // meshes with row sums above 1.
        for (size_t i = 0; i < n && i < vf_row_norm_.size(); ++i) w[i] *= vf_row_norm_[i];
        double wnorm = 0.0, rayleigh = 0.0;
        for (size_t i = 0; i < n; ++i) { rayleigh += v[i] * w[i]; wnorm += w[i] * w[i]; }
        wnorm = std::sqrt(wnorm);
        if (!(wnorm > 0.0)) {
            // F v == 0: the iterate fell into the null space. Report the
            // failure instead of returning a rho of 0 that looks converged.
            est.iterations = it;
            est.seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            return est;
        }
        const bool settled = (it > 4)
            && (std::abs(rayleigh - lam) < rel_tol * std::max(std::abs(rayleigh), 1e-12));
        lam = rayleigh;
        for (size_t i = 0; i < n; ++i) v[i] = w[i] / wnorm;
        if (settled) { est.converged = true; break; }
    }
    est.seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    est.iterations = std::min(it, max_iterations);
    est.rho = lam;
    est.ok = std::isfinite(lam) && lam > 0.0;
    return est;
}

#ifdef PTM_GPU_OPENCL
std::vector<double> RadiositySolver::solveGPUTwoBand(
    const std::vector<double>& temperatures,
    const std::vector<double>& solar_flux)
{
    // Band-separated radiosity on the GPU (docs/radiation-exchange.md, section 3)
    //   IR band:      eps and 1 - eps, no solar source,   Q_ind^ir  = eps (w F B_ir)
    //   Visible band: 1 - A and A, no emission, source A Q, Q_ind^vis = (1 - A) (w F B_vis)
    // The row normalization w is applied on the device. Both bands start cold,
    // as on the CPU.
    const size_t n = temperatures.size();
    // The fused route needs only T and the effective flux per step, since the
    // band properties are on the device from initGPU(). Only the unfused route
    // uploads the property pairs every step, so only it builds them.
    const bool fused = gpuFuseBands() && gpu_solver_->hasVisibleProperties();
    std::vector<float> emiss_f, refl_f, visE_f, visR_f, zeros_f;
    std::vector<float> temps_f(n), flux_f(n);
    if (!fused) {
        emiss_f.resize(n); refl_f.resize(n); visE_f.resize(n); visR_f.resize(n);
        zeros_f.assign(n, 0.0f);
    }
    // The kernel forms solar_source = visR flux, so a direct-beam source albedo
    // A_src different from the operator A is applied by uploading the effective
    // flux Q_i A_src_i / A_i. Without a source albedo A_src = A and the flux is
    // passed unchanged.
    const std::vector<double>& src_alb = visSourceAlbedoSingle();
    for (size_t i = 0; i < n; ++i) {
        const double A = (i < solar_reflectivity_.size()) ? solar_reflectivity_[i] : 0.0;
        if (!fused) {
            emiss_f[i] = static_cast<float>(emissivity_[i]);
            refl_f[i]  = static_cast<float>(reflectivity_[i]);
            visR_f[i]  = static_cast<float>(A);
            visE_f[i]  = static_cast<float>(1.0 - A);
        }
        temps_f[i] = static_cast<float>(temperatures[i]);
        const double As = (i < src_alb.size()) ? src_alb[i] : A;
        flux_f[i]  = static_cast<float>((As == A) ? solar_flux[i]
                                                  : solar_flux[i] * (As / A));
    }

    std::vector<float> ir_f, vis_f;
    long traversals = 0;
    if (fused) {
        // Fused: one width-2 traversal per iteration serves both bands, and one
        // final width-2 traversal gives both absorbed fluxes, so a step costs
        // max(iters_ir, iters_vis) + 1 traversals instead of
        // (iters_ir + 1) + (iters_vis + 1). Each band keeps its own cold start,
        // normalization and stopping test.
        gpu_solver_->solveTwoBandFused(temps_f, flux_f, ir_f, vis_f);
        last_iterations_ir_  = gpu_solver_->getLastIterationsIR();
        last_iterations_vis_ = gpu_solver_->getLastIterationsVis();
        traversals = gpu_solver_->getLastTraversals();
    } else {
        // Unfused route: two solves over the same matrix, with the band
        // properties swapped between them. IR band first, no solar source.
        gpu_solver_->solve(temps_f, zeros_f, ir_f);
        last_iterations_ir_ = gpu_solver_->getLastIterations();
        const long trav_ir = gpu_solver_->getLastTraversals();

        // Visible band: properties (1 - A, A), no emission (T = 0), source from Q
        gpu_solver_->uploadFaceProperties(visE_f, visR_f);
        gpu_solver_->solve(zeros_f, flux_f, vis_f);
        // IR properties back for the next call
        gpu_solver_->uploadFaceProperties(emiss_f, refl_f);
        last_iterations_vis_ = gpu_solver_->getLastIterations();
        traversals = trav_ir + gpu_solver_->getLastTraversals();
    }

    last_iterations_ = gpu_solver_->getLastIterations();
    last_residual_   = gpu_solver_->getLastResidual();
    converged_       = gpu_solver_->didConverge();
    // Traversals as dispatched, which include the final product that turns the
    // radiosity into flux and count shared fused traversals once
    last_csr_traversals_ = static_cast<int>(traversals);

    // vf_row_norm_ is not applied here. indirect_flux_kernel applied it on the
    // device, and a second factor would square it on rows with sum_j F_ij > 1.
    last_indirect_ir_.assign(n, 0.0);
    last_indirect_vis_.assign(n, 0.0);
    std::vector<double> indirect_flux(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        last_indirect_ir_[i]  = static_cast<double>(ir_f[i]);
        last_indirect_vis_[i] = static_cast<double>(vis_f[i]);
        indirect_flux[i] = last_indirect_ir_[i] + last_indirect_vis_[i];
    }
    return indirect_flux;
}

std::vector<double> RadiositySolver::solveGPU(
    const std::vector<double>& temperatures,
    const std::vector<double>& solar_flux)
{
    // Band-separated GPU solve when enabled, else the gray GPU solve below.
    // src_albedo_gpu_ok_ is false when A_src/A_op cannot be formed on the GPU.
    if (two_band_gpu_ok_ && src_albedo_gpu_ok_) {
        return solveGPUTwoBand(temperatures, solar_flux);
    }

    size_t n = temperatures.size();

    std::vector<float> temps_f(n);
    std::vector<float> flux_f(n);
    for (size_t i = 0; i < n; ++i) {
        temps_f[i] = static_cast<float>(temperatures[i]);
        flux_f[i] = static_cast<float>(solar_flux[i]);
    }

    std::vector<float> indirect_f;
    gpu_solver_->solve(temps_f, flux_f, indirect_f);

    last_iterations_ = gpu_solver_->getLastIterations();
    // Dispatched traversals: the iterations plus the final flux product
    last_csr_traversals_ = static_cast<int>(gpu_solver_->getLastTraversals());
    last_residual_ = gpu_solver_->getLastResidual();
    converged_ = gpu_solver_->didConverge();

    // The row normalization was applied on the device, inside the Jacobi
    // iteration and in indirect_flux_kernel, so it is not applied again here
    std::vector<double> indirect_flux(n);
    for (size_t i = 0; i < n; ++i) {
        indirect_flux[i] = static_cast<double>(indirect_f[i]);
    }

    return indirect_flux;
}
#endif

std::vector<std::vector<double>> RadiositySolver::solveBatch(
    const std::vector<std::vector<double>>& temperatures_per_timestep,
    const std::vector<std::vector<double>>& solar_flux_per_timestep)
{
    const size_t n_steps = temperatures_per_timestep.size();
    std::vector<std::vector<double>> indirect_per_timestep(n_steps);

    // A per-step source albedo must be paired with its step. If the batch of
    // source albedos has the wrong length, the pool is not used, and the serial
    // loop below installs each step's vector before its solve().
    const bool src_batch_ok =
        solar_albedo_source_batch_.empty()
        || solar_albedo_source_batch_.size() == n_steps;
    if (!src_batch_ok) {
        std::cerr << "  [radiation.albedo] WARNING: per-timestep source-albedo batch has "
                  << solar_albedo_source_batch_.size() << " step(s) but the radiosity batch has "
                  << n_steps << "; running the serial per-timestep path instead of the pool "
                     "(correct results, slower) rather than pairing the wrong albedo."
                  << std::endl;
    }

    // Single device or CPU: a serial loop over solve(), the same as a caller's
    // own loop over steps
#ifdef PTM_GPU_OPENCL
    // A pool run sent to the serial loop by the source-albedo checks still
    // expects per-band batch output, so it is filled here. Callers without a
    // pool get no per-band batch output.
    const bool ptm106_serial_veto =
        (gpu_pool_ != nullptr) && (!src_albedo_gpu_ok_ || !src_batch_ok);
    if (!gpu_pool_ || ptm106_serial_veto) {
#else
    const bool ptm106_serial_veto = false;
#endif
        // solve() reads the single-vector source albedo, so each step's vector
        // is placed there in turn. The caller's batch is restored afterward.
        std::vector<std::vector<double>> saved_batch;
        saved_batch.swap(solar_albedo_source_batch_);
        const std::vector<double> saved_single = solar_albedo_source_;
        // solve() may send a single step to the pool through solveBatch(), and
        // this loop calls solve(). The guard prevents that recursion.
        BatchSerialGuard serial_guard(in_batch_serial_);
        if (ptm106_serial_veto && two_band_) {
            last_indirect_ir_batch_.assign(n_steps, {});
            last_indirect_vis_batch_.assign(n_steps, {});
        }
        for (size_t k = 0; k < n_steps; ++k) {
            if (!saved_batch.empty() && k < saved_batch.size()) {
                solar_albedo_source_ = saved_batch[k];
            }
            indirect_per_timestep[k] =
                solve(temperatures_per_timestep[k], solar_flux_per_timestep[k]);
            if (ptm106_serial_veto && two_band_) {
                last_indirect_ir_batch_[k]  = last_indirect_ir_;
                last_indirect_vis_batch_[k] = last_indirect_vis_;
            }
        }
        solar_albedo_source_ = saved_single;
        solar_albedo_source_batch_.swap(saved_batch);
        return indirect_per_timestep;
#ifdef PTM_GPU_OPENCL
    }

    // Multi-GPU dispatch: steps are dealt round-robin to the pool devices. Each
    // step is solved whole by one device on its full CSR copy, so the result
    // of a step is the same as on a single GPU.
    const auto pool_setup_t0 = std::chrono::steady_clock::now();
    const size_t n_dev = gpu_pool_->numDevices();
    const size_t n = emissivity_.size();
    const bool tb = two_band_;

    // Per-band output of the pool, sized to n_steps so the device workers write
    // separate slots. Every slot holds n zeros before the devices start, so a
    // step a failed worker never wrote reads as zero. The fill is done here in
    // parallel rather than in the workers, where it would delay each device's
    // finish and with it the start of its inter-batch pause.
    if (tb) {
        last_indirect_ir_batch_.clear();
        last_indirect_vis_batch_.clear();
        last_indirect_ir_batch_.resize(n_steps);
        last_indirect_vis_batch_.resize(n_steps);
        #pragma omp parallel for schedule(static)
        for (long k = 0; k < static_cast<long>(n_steps); ++k) {
            last_indirect_ir_batch_[k].assign(n, 0.0);
            last_indirect_vis_batch_[k].assign(n, 0.0);
        }
    } else {
        last_indirect_ir_batch_.clear();
        last_indirect_vis_batch_.clear();
    }

    // Two property sets, built once and shared by the workers: IR (eps, 1 - eps)
    // and visible (1 - A, A), as in solveGPUTwoBand()
    std::vector<float> emiss_f, refl_f, visE_f, visR_f;
    if (tb) {
        emiss_f.resize(n); refl_f.resize(n); visE_f.resize(n); visR_f.resize(n);
        for (size_t i = 0; i < n; ++i) {
            emiss_f[i] = static_cast<float>(emissivity_[i]);
            refl_f[i]  = static_cast<float>(reflectivity_[i]);
            const double A = (i < solar_reflectivity_.size()) ? solar_reflectivity_[i] : 0.0;
            visR_f[i] = static_cast<float>(A);
            visE_f[i] = static_cast<float>(1.0 - A);
        }
    }

    // Traversal count for PTM_RAD_COST_REPORT, summed over the workers and stored
    // in last_csr_traversals_ at the end
    std::atomic<long> pool_traversals{0};

    std::vector<std::future<bool>> futures;
    futures.reserve(n_dev);

    // Round-robin: step k goes to submit (k + rot) % n_dev, where rot advances by
    // one per pooled batch. When n_steps is not a multiple of n_dev, the devices
    // that take the extra steps change from batch to batch. Each device's
    // inter-batch pause runs from its own finish, so this evens out the work
    // over a sweep without adding a batch. Which device solves a step does not
    // change its result.
    const size_t rot = pool_batch_rotation_++ % n_dev;
    for (size_t d = 0; d < n_dev; ++d) {
        // Steps for device d
        std::vector<size_t> device_steps;
        for (size_t k = (n_dev - rot + d) % n_dev; k < n_steps; k += n_dev)
            device_steps.push_back(k);
        if (device_steps.empty()) continue;

        if (tb) {
            const bool fuse = gpuFuseBands();
            futures.push_back(gpu_pool_->submit(
                [&temperatures_per_timestep, &solar_flux_per_timestep,
                 &indirect_per_timestep, device_steps, n, fuse,
                 &emiss_f, &refl_f, &visE_f, &visR_f,
                 &op_alb = solar_reflectivity_,
                 &src_single = solar_albedo_source_,
                 &src_batch = solar_albedo_source_batch_,
                 &ir_batch = last_indirect_ir_batch_,
                 &vis_batch = last_indirect_vis_batch_,
                 &pool_traversals](
                    gpu::opencl::RadiosityOpenCLSolver& solver, size_t /*idx*/) -> bool {
                    std::vector<float> temps_f(n), solar_f(n), zeros_f(n, 0.0f), ir_f, vis_f;
                    for (size_t k : device_steps) {
                        const auto& temps_d = temperatures_per_timestep[k];
                        const auto& solar_d = solar_flux_per_timestep[k];
                        // Per-step direct-beam source albedo, applied by scaling
                        // the uploaded flux, since the kernel forms
                        // source = A_op flux. Without one the flux is unchanged.
                        const std::vector<double>* src_alb =
                            !src_batch.empty() ? &src_batch[k]
                                               : (!src_single.empty() ? &src_single : nullptr);
                        for (size_t i = 0; i < n; ++i) {
                            temps_f[i] = static_cast<float>(temps_d[i]);
                            double q = solar_d[i];
                            if (src_alb) {
                                const double A  = (i < op_alb.size()) ? op_alb[i] : 0.0;
                                const double As = (i < src_alb->size()) ? (*src_alb)[i] : A;
                                if (As != A) q *= As / A;
                            }
                            solar_f[i] = static_cast<float>(q);
                        }
                        if (fuse && solver.hasVisibleProperties()) {
                            // Fused: one width-2 traversal per iteration and one
                            // final traversal for both fluxes, as in
                            // solveGPUTwoBand() on the single-GPU rung
                            solver.solveTwoBandFused(temps_f, solar_f, ir_f, vis_f);
                            pool_traversals.fetch_add(solver.getLastTraversals(),
                                                      std::memory_order_relaxed);
                        } else {
                            // IR band, then visible, then the IR properties back,
                            // as in solveGPUTwoBand()
                            solver.solve(temps_f, zeros_f, ir_f);
                            const long trav_ir = solver.getLastTraversals();
                            solver.uploadFaceProperties(visE_f, visR_f);
                            solver.solve(zeros_f, solar_f, vis_f);
                            solver.uploadFaceProperties(emiss_f, refl_f);
                            // Two full solves per step, so the counts add
                            pool_traversals.fetch_add(trav_ir + solver.getLastTraversals(),
                                                      std::memory_order_relaxed);
                        }
                        auto& out = indirect_per_timestep[k]; out.resize(n);
                        auto& obi = ir_batch[k];
                        auto& obv = vis_batch[k];
                        // The row normalization was applied on the device
                        // (uploadStaticData uploads it)
                        for (size_t i = 0; i < n; ++i) {
                            const double vir  = static_cast<double>(ir_f[i]);
                            const double vvis = static_cast<double>(vis_f[i]);
                            obi[i] = vir;
                            obv[i] = vvis;
                            out[i] = vir + vvis;
                        }
                    }
                    return true;
                }));
        } else {
            futures.push_back(gpu_pool_->submit(
                [&temperatures_per_timestep, &solar_flux_per_timestep,
                 &indirect_per_timestep, device_steps, n, &pool_traversals](
                    gpu::opencl::RadiosityOpenCLSolver& solver, size_t /*idx*/) -> bool {
                    std::vector<float> temps_f(n), solar_f(n), indirect_f;
                    for (size_t k : device_steps) {
                        const auto& temps_d = temperatures_per_timestep[k];
                        const auto& solar_d = solar_flux_per_timestep[k];
                        for (size_t i = 0; i < n; ++i) {
                            temps_f[i] = static_cast<float>(temps_d[i]);
                            solar_f[i] = static_cast<float>(solar_d[i]);
                        }
                        solver.solve(temps_f, solar_f, indirect_f);
                        pool_traversals.fetch_add(solver.getLastTraversals(),
                                                  std::memory_order_relaxed);
                        auto& out = indirect_per_timestep[k];
                        out.resize(n);
                        // The row normalization was applied on the device
                        for (size_t i = 0; i < n; ++i) {
                            out[i] = static_cast<double>(indirect_f[i]);
                        }
                    }
                    return true;
                }));
        }
    }

    const auto pool_wait_t0 = std::chrono::steady_clock::now();
    bool all_ok = true;
    for (auto& f : futures) {
        if (!f.get()) all_ok = false;
    }
    if (gpu::gpuDispatchLogOn()) {
        const auto t1 = std::chrono::steady_clock::now();
        gpu::gpuDispatchLog("path=radiosity-batch-host steps=" + std::to_string(n_steps) +
            " setup_ms=" + std::to_string(std::chrono::duration<double, std::milli>(
                pool_wait_t0 - pool_setup_t0).count()) +
            " wait_ms=" + std::to_string(std::chrono::duration<double, std::milli>(
                t1 - pool_wait_t0).count()));
    }
    if (!all_ok) {
        std::cerr << "Warning: one or more multi-GPU radiosity batches "
                     "returned failure; results may be incomplete\n";
    }

    // Iteration count and residual are not collected from the devices. Callers
    // use them for diagnostics only.
    last_iterations_ = 0;
    last_residual_ = 0.0;
    converged_ = all_ok;
    // Traversals are summed over devices and steps
    last_csr_traversals_ = static_cast<int>(pool_traversals.load());

    return indirect_per_timestep;
#endif
}

std::vector<double> RadiositySolver::solve(const std::vector<double>& temperatures,
                                            const std::vector<double>& solar_flux) {
    // Wall time and traversals of this solve, whichever path it takes, added to
    // the totals that RadCostReporter prints. Each path sets
    // last_csr_traversals_ itself.
    struct CostScope {
        std::chrono::steady_clock::time_point t0;
        const RadiositySolver* self;
        CostScope(const RadiositySolver* s)
            : t0(std::chrono::steady_clock::now()), self(s) {}
        ~CostScope() {
            const double dt = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            radAddSolveCost(self->last_csr_traversals_, dt);
        }
    } cost_scope(this);

#ifdef PTM_GPU_OPENCL
    // Single GPU when available. A two-band solve whose GPU two-band path is not
    // engaged (band separation enabled after initGPU(), a declined enclosure,
    // or a source albedo the GPU cannot form) goes to the CPU two-band solve, not
    // to the gray GPU solve.
    if (use_gpu_ && gpu_solver_
        && ((two_band_gpu_ok_ && src_albedo_gpu_ok_) || !two_band_)) {
        return solveGPU(temperatures, solar_flux);
    }
    // Multi-GPU pool: there is no single gpu_solver_, so this step is solved as
    // a one-step batch. The pool worker does the same arithmetic as
    // solveGPUTwoBand(). The conditions are those under which solveBatch()
    // takes its pool branch, and in_batch_serial_ prevents the cycle
    // solve -> solveBatch -> serial loop -> solve.
    if (use_gpu_ && !gpu_solver_ && gpu_pool_ && !in_batch_serial_
        && src_albedo_gpu_ok_ && solar_albedo_source_batch_.empty()
        && (two_band_gpu_ok_ || !two_band_)) {
        auto out = solveBatch({temperatures}, {solar_flux});
        if (two_band_) {
            // Per-band results into the single-solve slots (lastIndirectIR/Visible)
            if (!last_indirect_ir_batch_.empty())  last_indirect_ir_  = last_indirect_ir_batch_[0];
            if (!last_indirect_vis_batch_.empty()) last_indirect_vis_ = last_indirect_vis_batch_[0];
        }
        return out.empty() ? std::vector<double>(temperatures.size(), 0.0)
                           : std::move(out[0]);
    }
    // A pool is active but this solve cannot use it. Logged once.
    if (use_gpu_ && !gpu_solver_ && gpu_pool_ && !in_batch_serial_
        && !pool_single_fallback_warned_) {
        pool_single_fallback_warned_ = true;
        std::cerr << "  [Radiosity] NOTE: the multi-GPU pool is active but this per-timestep "
                     "solve is running on the CPU (src_albedo_gpu_ok="
                  << src_albedo_gpu_ok_ << ", per-step source-albedo batch installed="
                  << (!solar_albedo_source_batch_.empty())
                  << ", two_band_gpu_ok=" << two_band_gpu_ok_
                  << "). Results are correct but come from the float64 CPU solver, not the GPU."
                  << std::endl;
    }
#endif

    size_t n = temperatures.size();

    // Band-separated radiosity, the default (radiation.band_separated: true).
    // radiation.band_separated: false selects the gray solve below, which
    // equals the two-band result when A = 1 - eps.
    if (two_band_) {
        return solveTwoBand(temperatures, solar_flux);
    }

    // Thermal emission E_i = eps_i sigma T_i^4
    auto emission = computeThermalEmission(temperatures);

    // Scattered-sunlight source rho_s,i Q_solar,i, with rho_s the Bond albedo if
    // set, else 1 - eps
    std::vector<double> solar_source(n);
    const bool use_solar_alb = !solar_reflectivity_.empty();
    for (size_t i = 0; i < n; ++i) {
        double rs = use_solar_alb ? solar_reflectivity_[i] : reflectivity_[i];
        solar_source[i] = rs * solar_flux[i];
    }

    // Radiosity (I - rho w F) B = E + rho_s Q_solar. Gauss-Seidel needs row
    // access, so an H-matrix operator, or use_acceleration off, uses Jacobi.
    std::vector<double> radiosity;
    if (config_.use_acceleration && !use_hmatrix_) {
        radiosity = solveGaussSeidel(emission, solar_source, reflectivity_);
    } else {
        radiosity = solveJacobi(emission, solar_source, reflectivity_);
    }

    // Absorbed indirect flux Q_indirect,i = eps_i w_i sum_j F_ij B_j, with the
    // absorptivity equal to the emissivity (Kirchhoff's law)
    std::vector<double> indirect_flux(n, 0.0);
    std::vector<double> incoming(n, 0.0);

    F_op_->matvec(radiosity, incoming);

    for (size_t i = 0; i < n; ++i) {
        const double norm = (i < vf_row_norm_.size()) ? vf_row_norm_[i] : 1.0;
        indirect_flux[i] = emissivity_[i] * incoming[i] * norm;
    }

    return indirect_flux;
}

// ---------------------------------------------------------------------------
// Band-separated radiosity (docs/radiation-exchange.md, section 3)
//   Visible: (I - A F) B_vis = A Q_solar,   Q_ind^vis_i = (1 - A_i) sum_j F_ij B_vis_j
//   IR:      (I - R F) B_ir  = eps sigma T^4, R = 1 - eps,
//                                           Q_ind^ir_i  = eps_i sum_j F_ij B_ir_j
// The surface boundary condition receives Q_ind = Q_ind^vis + Q_ind^ir. The
// direct term (1 - A) Q_solar stays in the boundary condition, so it is not
// counted twice. Both bands use the operator, solver and row normalization of
// the gray solve, and the result equals the gray solve when A = 1 - eps.
// ---------------------------------------------------------------------------

std::vector<double> RadiositySolver::solveTwoBand(
    const std::vector<double>& temperatures,
    const std::vector<double>& solar_flux) {
    size_t n = temperatures.size();
    const std::vector<double> zero_source(n, 0.0);

    //   IR:      (I - R w F) B_ir  = E          (R = 1 - eps, no solar source)
    //   Visible: (I - A w F) B_vis = A_src Q_solar (no emission)
    auto emission = computeThermalEmission(temperatures);
    // The first bounce scatters the collimated direct beam, so the visible
    // source uses the direct-beam albedo A_src (the boundary condition's A(theta)
    // when the caller installs it). The operator and the absorptivity keep the
    // diffuse Bond albedo A. Without a source albedo A_src = A.
    const std::vector<double>& src_alb = visSourceAlbedoSingle();
    std::vector<double> vis_source(n);
    for (size_t i = 0; i < n; ++i) {
        vis_source[i] = src_alb[i] * solar_flux[i];
    }
    std::vector<double> B_ir, B_vis;
    // Gauss-Seidel needs row access through F_ptr_. Without it (an H-matrix, or a
    // PTM_HMATRIX_VF_REPLACE operator) the fused two-band Jacobi runs, which gives
    // the result of two separate solveJacobi() calls with one shared traversal
    // per iteration.
    const bool use_gs = config_.use_acceleration && !use_hmatrix_ && (F_ptr_ != nullptr);
    if (use_gs) {
        B_ir  = solveGaussSeidel(emission, zero_source, reflectivity_);
        last_iterations_ir_ = last_iterations_;
        const int trav_ir = last_csr_traversals_;
        B_vis = solveGaussSeidel(zero_source, vis_source, solar_reflectivity_);
        last_iterations_vis_ = last_iterations_;
        // Two separate solves, so the traversals add
        last_csr_traversals_ = trav_ir + last_csr_traversals_;
    } else {
        solveTwoBandJacobiFused(emission, vis_source, B_ir, B_vis);
    }
    // Per-band sweep counts of the first solve, logged once per process
    static bool s_logged_band_sweeps = false;
    if (!s_logged_band_sweeps) {
        s_logged_band_sweeps = true;
        std::cout << "[two-band] per-band Jacobi sweeps (first solve): IR="
                  << last_iterations_ir_ << " visible=" << last_iterations_vis_
                  << (use_gs ? " (Gauss-Seidel, separate)"
                             : " (fused width-2 matvec while both iterate; freeze after)")
                  << std::endl;
    }

    // Keep the converged outgoing radiosity of both bands when
    // setRetainRadiosityB() asked for it (default off). The results below do
    // not depend on it.
    if (retain_radiosity_b_) {
        retained_b_ir_ = B_ir;
        retained_b_vis_ = B_vis;
    }

    // Absorbed flux of each band without a second product. The last iterate
    // satisfies B = S + R (w F B'), so the normalized incoming flux of the
    // previous iterate B' is w F B' = (B - S)/R (docs/radiation-exchange.md,
    // section 6.4). Where R <= 1e-9 the stored last_jacobi_incoming_ is used.
    constexpr double REFL_GUARD = 1e-9;
    last_indirect_ir_.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const double refl = reflectivity_[i];
        const double inc_norm = (refl > REFL_GUARD)
            ? (B_ir[i] - emission[i]) / refl
            : ((i < last_jacobi_incoming_.size()) ? last_jacobi_incoming_[i] : 0.0);
        last_indirect_ir_[i] = emissivity_[i] * inc_norm;
    }
    last_indirect_vis_.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const double sr = solar_reflectivity_[i];
        const double inc_norm = (sr > REFL_GUARD)
            ? (B_vis[i] - vis_source[i]) / sr
            : ((i < last_jacobi_incoming_.size()) ? last_jacobi_incoming_[i] : 0.0);
        // Visible absorptivity 1 - A_i
        last_indirect_vis_[i] = (1.0 - solar_reflectivity_[i]) * inc_norm;
    }

    std::vector<double> indirect_flux(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        indirect_flux[i] = last_indirect_vis_[i] + last_indirect_ir_[i];
    }
    return indirect_flux;
}

std::vector<double> RadiositySolver::computeThermalEmission(
    const std::vector<double>& temperatures) const {

    size_t n = temperatures.size();
    std::vector<double> emission(n);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        double T = temperatures[i];
        double T2 = T * T;
        double T4 = T2 * T2;
        emission[i] = emissivity_[i] * SIGMA_SB * T4;
    }

    return emission;
}

std::vector<double> RadiositySolver::computeScatteredSolar(
    const std::vector<double>& solar_flux) const {

    size_t n = solar_flux.size();

    // First bounce: rho_s,i Q_solar,i leaves facet i, with rho_s the Bond albedo
    // if set, else 1 - eps
    std::vector<double> scattered_source(n);
    const bool use_solar_alb = !solar_reflectivity_.empty();
    for (size_t i = 0; i < n; ++i) {
        double rs = use_solar_alb ? solar_reflectivity_[i] : reflectivity_[i];
        scattered_source[i] = rs * solar_flux[i];
    }

    // Received at facet i: w_i sum_j F_ij rho_s,j Q_solar,j
    std::vector<double> received(n, 0.0);
    F_op_->matvec(scattered_source, received);

    // Absorbed with the emissivity, as in the gray model
    std::vector<double> absorbed(n);
    for (size_t i = 0; i < n; ++i) {
        const double norm = (i < vf_row_norm_.size()) ? vf_row_norm_[i] : 1.0;
        absorbed[i] = emissivity_[i] * received[i] * norm;
    }

    return absorbed;
}

std::vector<double> RadiositySolver::solveJacobi(const std::vector<double>& emission,
                                                  const std::vector<double>& solar_source,
                                                  const std::vector<double>& scatter_refl) {
    size_t n = emission.size();

    // Local arrays, so several threads may call solveJacobi at once
    std::vector<double> radiosity(n);
    std::vector<double> radiosity_new(n);
    std::vector<double> temp_vec(n);

    // B^(0) = E + S
    for (size_t i = 0; i < n; ++i) {
        radiosity[i] = emission[i] + solar_source[i];
    }

    double local_residual = std::numeric_limits<double>::max();
    bool local_converged = false;
    int local_iterations = 0;

    const long trace_id = radIterTraceEnabled()
                        ? g_rad_trace_solve_id.fetch_add(1) + 1 : 0;

    for (int iter = 0; iter < config_.max_iterations; ++iter) {
        // B^(k+1) = E + S + rho (w F B^(k)) (docs/radiation-exchange.md,
        // section 6.1). F_op_->matvec is parallel internally.
        F_op_->matvec(radiosity, temp_vec);
        // Row normalization w, so that rho w_i sum_j F_ij < 1
        for (size_t i = 0; i < n && i < vf_row_norm_.size(); ++i) {
            temp_vec[i] *= vf_row_norm_[i];
        }

        double max_change = 0.0;
        double max_val = 0.0;

        // Serial, since callers may already run solves in parallel
        for (size_t i = 0; i < n; ++i) {
            radiosity_new[i] = emission[i] + solar_source[i] + scatter_refl[i] * temp_vec[i];

            double change = std::abs(radiosity_new[i] - radiosity[i]);
            max_change = std::max(max_change, change);
            max_val = std::max(max_val, std::abs(radiosity_new[i]));
        }

        std::swap(radiosity, radiosity_new);

        // Stop when max_i |dB_i| / max_i |B_i| < convergence_tolerance
        double rel_residual = (max_val > 1e-10) ? max_change / max_val : max_change;
        local_residual = rel_residual;
        local_iterations = iter + 1;

        radIterTrace("cpu-jacobi", trace_id, iter + 1, max_change, max_val);

        if (rel_residual < config_.convergence_tolerance && !radIterTraceFull()) {
            local_converged = true;
            break;
        }
    }

    // Diagnostics only. These writes are not thread-safe.
    last_residual_ = local_residual;
    last_iterations_ = local_iterations;
    last_csr_traversals_ = local_iterations;   // one matvec per iteration
    converged_ = local_converged;
    // temp_vec holds w F B of the last iteration, the normalized incoming flux.
    // solveTwoBand() uses it where the reflectance is near 0.
    last_jacobi_incoming_ = temp_vec;

    return radiosity;
}

// Fused two-band Jacobi (docs/radiation-exchange.md, section 6.3). Gives the
// same result as the two separate solves
//   B_ir  = solveJacobi(emission, 0,          reflectivity_)
//   B_vis = solveJacobi(0,        vis_source, solar_reflectivity_)
// with the same per-band start, update, normalization, stopping test and sweep
// count. While both bands iterate, one width-2 product (matvec2) reads the CSR
// once for both. A band whose relative change falls below the tolerance is held
// fixed, and the other continues with single products. The arithmetic follows
// solveJacobi() line for line, so a change to one must be made in both.
void RadiositySolver::solveTwoBandJacobiFused(
    const std::vector<double>& emission,
    const std::vector<double>& vis_source,
    std::vector<double>& B_ir, std::vector<double>& B_vis) {
    const size_t n = emission.size();
    std::vector<double> r_ir(n), rn_ir(n), tv_ir(n);
    std::vector<double> r_vis(n), rn_vis(n), tv_vis(n);
    for (size_t i = 0; i < n; ++i) {
        r_ir[i]  = emission[i];    // IR init  = emission + 0 (solveJacobi: E + solar_source)
        r_vis[i] = vis_source[i];  // vis init = 0 + vis_source
    }
    bool conv_ir = false, conv_vis = false;
    int it_ir = 0, it_vis = 0;
    // Relative change of each band, published as converged_ and last_residual_
    // after the loop
    double rel_ir  = std::numeric_limits<double>::max();
    double rel_vis = std::numeric_limits<double>::max();
    const double tol = config_.convergence_tolerance;
    const long trace_id = radIterTraceEnabled()
                        ? g_rad_trace_solve_id.fetch_add(1) + 1 : 0;
    for (int iter = 0; iter < config_.max_iterations && !(conv_ir && conv_vis); ++iter) {
        if (!conv_ir && !conv_vis) {
            F_op_->matvec2(r_ir, r_vis, tv_ir, tv_vis);   // shared traversal
        } else if (!conv_ir) {
            F_op_->matvec(r_ir, tv_ir);
        } else {
            F_op_->matvec(r_vis, tv_vis);
        }
        if (!conv_ir) {
            for (size_t i = 0; i < n && i < vf_row_norm_.size(); ++i) tv_ir[i] *= vf_row_norm_[i];
            double max_change = 0.0, max_val = 0.0;
            for (size_t i = 0; i < n; ++i) {
                rn_ir[i] = emission[i] + reflectivity_[i] * tv_ir[i];
                max_change = std::max(max_change, std::abs(rn_ir[i] - r_ir[i]));
                max_val    = std::max(max_val,    std::abs(rn_ir[i]));
            }
            std::swap(r_ir, rn_ir);
            it_ir = iter + 1;
            const double rel = (max_val > 1e-10) ? max_change / max_val : max_change;
            rel_ir = rel;
            radIterTrace("cpu-2band-ir", trace_id, iter + 1, max_change, max_val);
            if (rel < tol && !radIterTraceFull()) conv_ir = true;
        }
        if (!conv_vis) {
            for (size_t i = 0; i < n && i < vf_row_norm_.size(); ++i) tv_vis[i] *= vf_row_norm_[i];
            double max_change = 0.0, max_val = 0.0;
            for (size_t i = 0; i < n; ++i) {
                rn_vis[i] = vis_source[i] + solar_reflectivity_[i] * tv_vis[i];
                max_change = std::max(max_change, std::abs(rn_vis[i] - r_vis[i]));
                max_val    = std::max(max_val,    std::abs(rn_vis[i]));
            }
            std::swap(r_vis, rn_vis);
            it_vis = iter + 1;
            const double rel = (max_val > 1e-10) ? max_change / max_val : max_change;
            rel_vis = rel;
            radIterTrace("cpu-2band-vis", trace_id, iter + 1, max_change, max_val);
            if (rel < tol && !radIterTraceFull()) conv_vis = true;
        }
    }
    // Incoming flux for the reflectance-near-0 fallback of solveTwoBand(). It is
    // the visible band's, as after two separate solveJacobi() calls with the
    // visible band last.
    last_jacobi_incoming_ = tv_vis;
    last_iterations_ir_  = it_ir;
    last_iterations_vis_ = it_vis;
    last_iterations_     = it_vis;  // the band solved last in the separate-call order
    // One traversal per outer iteration, until the slower band stops
    last_csr_traversals_ = std::max(it_ir, it_vis);
    // The two-band solve has converged when both bands have, and its residual
    // is the larger of the two. Two separate calls would report the visible band
    // only. Diagnostic only (test_two_band_rownorm, stats_.solver_residual).
    converged_     = conv_ir && conv_vis;
    last_residual_ = std::max(rel_ir, rel_vis);
    B_ir  = std::move(r_ir);
    B_vis = std::move(r_vis);
}

std::vector<double> RadiositySolver::solveGaussSeidel(const std::vector<double>& emission,
                                                       const std::vector<double>& solar_source,
                                                       const std::vector<double>& scatter_refl) {
    size_t n = emission.size();

    // Gauss-Seidel needs row access. Without F_ptr_ Jacobi runs.
    if (!F_ptr_) {
        return solveJacobi(emission, solar_source, scatter_refl);
    }

    // B^(0) = E + S
    radiosity_.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        radiosity_[i] = emission[i] + solar_source[i];
    }

    last_residual_ = std::numeric_limits<double>::max();
    converged_ = false;

    std::vector<int> cols;
    std::vector<double> vals;

    for (int iter = 0; iter < config_.max_iterations; ++iter) {
        double max_change = 0.0;
        double max_val = 0.0;

        // Each row uses the latest values, B_j of this sweep for j < i and of
        // the previous sweep for j > i (docs/radiation-exchange.md, section 6.2)
        for (size_t i = 0; i < n; ++i) {
            F_ptr_->getRow(static_cast<int>(i), cols, vals);

            double sum = 0.0;
            for (size_t k = 0; k < cols.size(); ++k) {
                sum += vals[k] * radiosity_[cols[k]];
            }

            // Row normalization w_i, as in solveJacobi(). Without it a row sum
            // above 1 can make the gain rho_i sum_j F_ij exceed 1, most easily in
            // the visible band of a bright surface, and the iteration diverges.
            if (i < vf_row_norm_.size()) sum *= vf_row_norm_[i];

            double B_new = emission[i] + solar_source[i] + scatter_refl[i] * sum;

            double change = std::abs(B_new - radiosity_[i]);
            max_change = std::max(max_change, change);
            max_val = std::max(max_val, std::abs(B_new));

            radiosity_[i] = B_new;
        }

        // Same stopping test as solveJacobi()
        double rel_residual = (max_val > 1e-10) ? max_change / max_val : max_change;
        last_residual_ = rel_residual;
        last_iterations_ = iter + 1;

        if (rel_residual < config_.convergence_tolerance) {
            converged_ = true;
            break;
        }
    }

    last_csr_traversals_ = last_iterations_;   // one row sweep per iteration
    return radiosity_;
}

std::array<double, 3> RadiositySolver::checkEnergyBalance(
    const std::vector<double>& temperatures,
    const std::vector<double>& solar_flux,
    const std::vector<double>& indirect_flux) const {

    size_t n = temperatures.size();

    double total_emission = 0.0;
    double total_solar_absorbed = 0.0;
    double total_indirect = 0.0;

    for (size_t i = 0; i < n; ++i) {
        double T = temperatures[i];
        double T4 = T * T * T * T;
        total_emission += emissivity_[i] * SIGMA_SB * T4 * areas_[i];
        total_solar_absorbed += emissivity_[i] * solar_flux[i] * areas_[i];
        total_indirect += indirect_flux[i] * areas_[i];
    }

    double imbalance = std::abs(total_emission - total_solar_absorbed - total_indirect);

    return {{total_emission, total_solar_absorbed + total_indirect, imbalance}};
}

// ============================================================================
// FaceSelector Implementation
// ============================================================================

FaceSelector::FaceSelector(const std::shared_ptr<ptm::Mesh>& mesh,
                           const RadiationConfig& config)
    : mesh_(mesh), config_(config) {

    // Facet centers and normals from the mesh when present. MeshUtils orients
    // those normals away from the body center.
    size_t n = mesh_->faces.size();
    face_normals_.resize(n);
    face_centers_.resize(n);

    bool use_mesh_data = (mesh_->face_centers.size() == n &&
                          mesh_->face_normals.size() == n);

    if (use_mesh_data) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            face_centers_[i] = mesh_->face_centers[i];
            face_normals_[i] = mesh_->face_normals[i];
        }
    } else {
        // Otherwise computed here, oriented away from the origin
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            const auto& face = mesh_->faces[i];
            const auto& v0 = mesh_->vertices[face[0]];
            const auto& v1 = mesh_->vertices[face[1]];
            const auto& v2 = mesh_->vertices[face[2]];

            face_centers_[i] = {{
                (v0[0] + v1[0] + v2[0]) / 3.0,
                (v0[1] + v1[1] + v2[1]) / 3.0,
                (v0[2] + v1[2] + v2[2]) / 3.0
            }};

            // Unit normal (v1 - v0) x (v2 - v0)
            std::array<double, 3> e1 = {{v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]}};
            std::array<double, 3> e2 = {{v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]}};

            face_normals_[i] = {{
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0]
            }};

            double len = std::sqrt(face_normals_[i][0] * face_normals_[i][0] +
                                   face_normals_[i][1] * face_normals_[i][1] +
                                   face_normals_[i][2] * face_normals_[i][2]);
            if (len > 1e-10) {
                face_normals_[i][0] /= len;
                face_normals_[i][1] /= len;
                face_normals_[i][2] /= len;
            }

            // Outward means n . c > 0, with the body center at the origin
            const auto& c = face_centers_[i];
            double radial_dot = face_normals_[i][0] * c[0] +
                                face_normals_[i][1] * c[1] +
                                face_normals_[i][2] * c[2];
            if (radial_dot < 0) {
                face_normals_[i][0] = -face_normals_[i][0];
                face_normals_[i][1] = -face_normals_[i][1];
                face_normals_[i][2] = -face_normals_[i][2];
            }
        }
    }
}

FaceClassification FaceSelector::classify(
    const std::vector<std::vector<double>>& illumination_series,
    const std::vector<std::vector<double>>& temperatures) {

    size_t n = mesh_->faces.size();
    FaceClassification result;
    result.resize(n);

    // Progress is always printed, on a new line, since the caller may have
    // left the line open
    std::cout << std::endl;
    std::cout << "  Computing shadow fractions..." << std::flush;

    result.shadow_fractions = computeShadowFractions(illumination_series);

    std::cout << " done" << std::endl;

    // Minimum temperature per facet, when temperatures are given
    if (!temperatures.empty() && temperatures.size() == n) {
        for (size_t i = 0; i < n; ++i) {
            if (!temperatures[i].empty()) {
                result.min_temperatures[i] = *std::min_element(
                    temperatures[i].begin(), temperatures[i].end());
            }
        }
    }

    // Facets that keep the indirect flux of the radiosity solve. View factors
    // and the solve cover every facet. This set is applied afterward as a copy
    // mask (computeIndirectFlux, computeIndirectFluxBatch). The choice of facets
    // for a thermal re-run is made later, from the computed indirect flux
    // (coupling_mode). The default is All. The Shadow selection depends on the
    // window: shadow_fractions comes from this run's illumination series, of
    // length n_equilibration_steps + n_output_steps, and a warm-started chunk
    // has no equilibration samples, so splitting a window would move facets out
    // of the exchange and zero their flux.
    const bool select_all =
        (config_.exchange_selection == RadiationConfig::ExchangeSelection::All);
    for (size_t i = 0; i < n; ++i) {
        result.needs_exchange[i] =
            select_all || (result.shadow_fractions[i] >= config_.min_shadow_fraction);
    }

    result.finalize();

    // The Shadow selection reports how many facets it excludes
    if (!select_all && result.exchange_faces < result.total_faces) {
        std::cout << "  WARNING radiation.exchange_selection='shadow': "
                  << (result.total_faces - result.exchange_faces) << " / "
                  << result.total_faces << " faces are EXCLUDED from radiation"
                     " exchange and will receive exactly 0 W/m^2 indirect flux."
                     " This gate is measured over THIS window ("
                  << (illumination_series.empty() ? 0 : illumination_series[0].size())
                  << " illumination samples), so the result depends on how the run"
                     " was chunked. Use exchange_selection: all (default) unless you"
                     " need to reproduce a run made with the shadow selection." << std::endl;
    }

    if (config_.verbose) {
        std::cout << "Face classification: " << result.exchange_faces << " / "
                  << result.total_faces << " faces need radiation exchange ("
                  << (100.0 * result.exchange_faces / result.total_faces) << "%)"
                  << std::endl;
        std::cout << "  Mean shadow fraction: " << result.mean_shadow_fraction << std::endl;
    }

    return result;
}

FaceClassification FaceSelector::classifyGeometric() {
    // Without illumination every shadow fraction is 0
    std::vector<std::vector<double>> empty_illum;
    return classify(empty_illum);
}

std::vector<double> FaceSelector::computeShadowFractions(
    const std::vector<std::vector<double>>& illumination_series) const {

    size_t n = mesh_->faces.size();
    std::vector<double> fractions(n, 0.0);

    if (illumination_series.empty()) return fractions;

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        if (i < illumination_series.size() && !illumination_series[i].empty()) {
            int shadow_count = 0;
            for (double flux : illumination_series[i]) {
                if (flux < 1e-6) {  // in shadow [W m^-2]
                    shadow_count++;
                }
            }
            fractions[i] = static_cast<double>(shadow_count) / illumination_series[i].size();
        }
    }

    return fractions;
}

// ============================================================================
// RadiationExchangeManager Implementation
// ============================================================================

namespace {
/// Value of a flat string key ("key": "value") in the assembler's provenance JSON, or "" if absent
std::string provString(const std::string& txt, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    size_t p = txt.find(pat);
    if (p == std::string::npos) return "";
    p = txt.find(':', p + pat.size());
    if (p == std::string::npos) return "";
    size_t q1 = txt.find('"', p + 1);
    if (q1 == std::string::npos) return "";
    size_t q2 = txt.find('"', q1 + 1);
    if (q2 == std::string::npos) return "";
    return txt.substr(q1 + 1, q2 - q1 - 1);
}
}  // namespace

void vfReplaceOrientationGate(const ptm::Mesh& mesh, bool illum_batch_path) {
    const char* vfr = std::getenv("PTM_HMATRIX_VF_REPLACE");
    if (!vfr || !vfr[0]) return;
    static bool done = false;
    if (done) return;
    done = true;
    // Surface side of every facet in this run, from the rule shared with the
    // offline assembler (mesh/face_orientation.h)
    ptm::orient::FaceOrientation eng;
    if (illum_batch_path) {
        const bool want = ptm::orient::trueNormalsRequestedFromEnv() && !mesh.analytic_radial_normals;
        eng = ptm::orient::computeFaceOrientation(mesh.vertices, mesh.faces, want);
    } else {
        eng.rule = eng.rule_requested = "raw_winding";
        eng.n_faces = mesh.faces.size();
        eng.sign.assign(eng.n_faces, 1);
        eng.digest = ptm::orient::signDigest(eng.sign);
    }
    // Surface side the CSR was traced with, from its provenance file
    const std::string provPath = std::string(vfr) + ".provenance.json";
    std::string txt;
    { std::ifstream pf(provPath); if (pf) { std::ostringstream ss; ss << pf.rdbuf(); txt = ss.str(); } }
    std::string csrRule = provString(txt, "orientation_rule");
    std::string csrDigest = provString(txt, "orientation_digest");
    std::string basis;
    if (csrDigest.empty()) {
        // A CSR without an orientation digest was traced with the raw winding of
        // every facet, so its digest is that of all signs +1
        std::vector<int8_t> ones(eng.n_faces, 1);
        csrDigest = ptm::orient::hex16(ptm::orient::signDigest(ones));
        basis = txt.empty() ? "no provenance sidecar -> legacy raw winding assumed"
                            : ("provenance orientation_rule='" + (csrRule.empty() ? std::string("<absent>") : csrRule)
                               + "' without a digest -> legacy raw winding assumed");
        if (csrRule.empty()) csrRule = "raw_winding_legacy";
    } else {
        basis = "provenance orientation_rule='" + csrRule + "'";
    }
    const std::string engDigest = ptm::orient::hex16(eng.digest);
    std::cout << "  [VF-ORIENT] engine surface side: rule=" << eng.rule << " (requested "
              << eng.rule_requested << (illum_batch_path ? "" : ", legacy --no-batch illumination")
              << ") reversed " << eng.n_reversed << "/" << eng.n_faces << " faces vs raw winding, digest "
              << engDigest << "; CSR: " << basis << ", digest " << csrDigest << "\n";
    if (csrDigest == engDigest) {
        std::cout << "  [VF-ORIENT] OK: the CSR was traced on the same side of every face that this run "
                     "illuminates.\n";
        return;
    }
    std::ostringstream msg;
    msg << "the CSR '" << vfr << "' was traced on a DIFFERENT surface side than this run illuminates "
        << "(CSR rule " << csrRule << ", digest " << csrDigest << "; engine rule " << eng.rule
        << ", digest " << engDigest << ", " << eng.n_reversed << "/" << eng.n_faces
        << " faces reversed vs raw winding). Where the sides differ, the matrix describes the other side of the surface "
           "(for a crater, its underside). Rebuild the CSR with the referee under the SAME "
           "PTM_ILLUM_TRUE_NORMALS setting as this run, or match this run to the CSR.";
    const char* ov = std::getenv("PTM_VF_ORIENT_OVERRIDE");
    if (ov && ov[0] == '1') {
        std::cerr << "  [VF-ORIENT] *** WARNING (PTM_VF_ORIENT_OVERRIDE=1): " << msg.str()
                  << " Proceeding ANYWAY on request: radiation exchange in this run is physically "
                     "inconsistent with its illumination. ***\n";
        return;
    }
    std::cerr << "  [VF-ORIENT] FATAL: " << msg.str()
              << " (PTM_VF_ORIENT_OVERRIDE=1 proceeds anyway, for reproducing legacy runs only.)\n";
    std::exit(3);
}

/**
 * @brief Stop the run if PTM_HMATRIX_VF_REPLACE is set and a sparse matrix would be built here.
 *
 * The replacement matrix replaces the solver's operator but not the
 * ViewFactorMatrix that a sparse or Monte Carlo build gives the solver, and
 * Gauss-Seidel reads that matrix, so the run would solve the built matrix
 * instead of the replacement (see RadiositySolver::initCommon). The base for a
 * replacement is the empty H-matrix file in radiation.view_factor_file.
 *
 * @param where  Caller label for the message
 */
static void refuseInEngineSparseBaseUnderVfReplace(const char* where) {
    const char* vfr = std::getenv("PTM_HMATRIX_VF_REPLACE");
    if (!vfr) return;
    std::cerr << "\nFATAL (" << where << "): PTM_HMATRIX_VF_REPLACE='" << vfr
              << "' is set, but no view-factor file was loaded, so the engine would\n"
                 "  build a sparse matrix that the replacement does not reach (Gauss-Seidel would\n"
                 "  solve it instead of the replacement). Point radiation.view_factor_file at the\n"
                 "  empty H-matrix stub written by make_empty_vf for this mesh, or unset\n"
                 "  PTM_HMATRIX_VF_REPLACE." << std::endl;
    std::exit(3);
}

RadiationExchangeManager::RadiationExchangeManager(
    const std::shared_ptr<ptm::Mesh>& mesh,
    const RadiationConfig& config)
    : mesh_(mesh), config_(config) {

    // The view-factor method follows the configuration at every mesh size. The
    // sparse view-factor matrix is the default and the standard method. The
    // H-matrix is used only when radiation.use_hmatrix is set or an H-matrix
    // file is loaded.

    if (config_.verbose) {
        std::cout << "[RadiationExchangeManager] Config received:" << std::endl;
        std::cout << "  use_hmatrix=" << (config_.use_hmatrix ? "true" : "false") << std::endl;
        std::cout << "  use_gpu=" << (config_.use_gpu ? "true" : "false") << std::endl;
        std::cout << std::scientific << "  visibility_threshold=" << config_.visibility_threshold
                  << std::defaultfloat << std::endl;
        if (config_.use_hmatrix) {
            std::cout << "  hmatrix_tolerance=" << config_.hmatrix_tolerance << std::endl;
            std::cout << "  hmatrix_max_rank=" << config_.hmatrix_max_rank << std::endl;
        }
    }

    size_t n = mesh_->faces.size();
    emissivity_.assign(n, 0.95);  // until setEmissivity()
    areas_.resize(n);

    // Facet areas, |(v1 - v0) x (v2 - v0)| / 2 [m^2]
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const auto& face = mesh_->faces[i];
        const auto& v0 = mesh_->vertices[face[0]];
        const auto& v1 = mesh_->vertices[face[1]];
        const auto& v2 = mesh_->vertices[face[2]];

        std::array<double, 3> e1 = {{v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]}};
        std::array<double, 3> e2 = {{v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]}};
        std::array<double, 3> cross = {{
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0]
        }};
        areas_[i] = 0.5 * std::sqrt(cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]);
    }

    indirect_flux_.resize(n, 0.0);
}

RadiationExchangeManager::~RadiationExchangeManager() {
    reportBeamCost();
    cleanup();
}

// ---------------------------------------------------------------------------
// Cost of beaming in this run: the one-time chi table and pair build [s], the
// summed per-step pass with its call count, the energy audit, and the size of
// the pair list, which grows with the mesh and decides whether beaming fits in
// host memory. Printed from the destructor, so every exit path reports it.
// ---------------------------------------------------------------------------
void RadiationExchangeManager::reportBeamCost() const {
    if (beam_pairs_.empty() && beam_flux_calls_ == 0 && beam_pair_build_s_ == 0.0) return;
    const double bytes = static_cast<double>(beam_pairs_.size()) * sizeof(BeamPair);
    const double per_call_ms = beam_flux_calls_
        ? 1000.0 * beam_flux_s_ / static_cast<double>(beam_flux_calls_) : 0.0;
    std::ostringstream os;
    os << std::defaultfloat << std::setprecision(6);
    os << "  [beam-cost] one-time: chi table " << beam_chi_build_s_ << " s, beam-pair build "
       << beam_pair_build_s_ << " s (" << beam_pairs_.size() << " pairs, "
       << sizeof(BeamPair) << " B/pair = " << (bytes / (1024.0 * 1024.0 * 1024.0))
       << " GiB host; + " << beam_row_face_.size() << " CSR rows and "
       << beam_emit_.size() << " emitter records = "
       << ((static_cast<double>(beam_row_face_.size()) * (sizeof(int) + sizeof(size_t))
            + static_cast<double>(beam_emit_.size()) * sizeof(BeamEmitStep))
           / (1024.0 * 1024.0)) << " MiB)\n"
       << "  [beam-cost] per-timestep: " << beam_flux_s_ << " s total over "
       << beam_flux_calls_ << " addBeamedFlux call(s) = " << per_call_ms
       << " ms/call; one-shot energy audit " << beam_audit_s_ << " s\n"
       << "  [beam-cost] beaming total (setup + passes + audit) = "
       << (beam_chi_build_s_ + beam_pair_build_s_ + beam_flux_s_ + beam_audit_s_) << " s";
    std::cout << os.str() << std::endl;
}

void RadiationExchangeManager::cleanup() {
    if (scene_) {
        rtcReleaseScene(static_cast<RTCScene>(scene_));
        scene_ = nullptr;
    }
    if (device_) {
        rtcReleaseDevice(static_cast<RTCDevice>(device_));
        device_ = nullptr;
    }
    scene_initialized_ = false;
}

bool RadiationExchangeManager::initializeScene() {
    if (scene_initialized_) return true;

    device_ = rtcNewDevice(nullptr);
    if (!device_) {
        std::cerr << "Error: Failed to create Embree device" << std::endl;
        return false;
    }
    ptm::reportEmbreeIsaOnce(static_cast<RTCDevice>(device_));

    scene_ = rtcNewScene(static_cast<RTCDevice>(device_));
    if (!scene_) {
        std::cerr << "Error: Failed to create Embree scene" << std::endl;
        cleanup();
        return false;
    }

    RTCScene rtc_scene = static_cast<RTCScene>(scene_);
    RTCDevice rtc_device = static_cast<RTCDevice>(device_);

    RTCGeometry geom = rtcNewGeometry(rtc_device, RTC_GEOMETRY_TYPE_TRIANGLE);

    size_t n_verts = mesh_->vertices.size();
    float* vertices = static_cast<float*>(
        rtcSetNewGeometryBuffer(geom, RTC_BUFFER_TYPE_VERTEX, 0,
                                RTC_FORMAT_FLOAT3, 3 * sizeof(float), n_verts));

    // Vertices are shifted to the center of the mesh bounding box before the
    // conversion to float32. At planetary coordinates (|z| about 1.7e6 m on the
    // Moon) the float32 spacing is about 0.1 m, coarser than the features of a
    // meter-scale patch, and the BVH degrades. View factors depend only on
    // relative positions, so the shift changes nothing else.
    std::array<double,3> bbmin = {{ mesh_->vertices[0][0], mesh_->vertices[0][1], mesh_->vertices[0][2] }};
    std::array<double,3> bbmax = bbmin;
    for (size_t i = 1; i < n_verts; ++i) {
        for (int k = 0; k < 3; ++k) {
            bbmin[k] = std::min(bbmin[k], mesh_->vertices[i][k]);
            bbmax[k] = std::max(bbmax[k], mesh_->vertices[i][k]);
        }
    }
    const std::array<double,3> origin_shift = {{
        0.5 * (bbmin[0] + bbmax[0]),
        0.5 * (bbmin[1] + bbmax[1]),
        0.5 * (bbmin[2] + bbmax[2])
    }};
    // Every builder that traces rays in this scene must shift its ray origins
    // by this same vector, so it is stored and passed on
    scene_origin_shift_ = origin_shift;
    std::cout << "  Radiation Embree scene recentered by ("
              << origin_shift[0] << ", " << origin_shift[1] << ", " << origin_shift[2]
              << ") for float32 precision" << std::endl;

    for (size_t i = 0; i < n_verts; ++i) {
        vertices[3 * i + 0] = static_cast<float>(mesh_->vertices[i][0] - origin_shift[0]);
        vertices[3 * i + 1] = static_cast<float>(mesh_->vertices[i][1] - origin_shift[1]);
        vertices[3 * i + 2] = static_cast<float>(mesh_->vertices[i][2] - origin_shift[2]);
    }

    size_t n_faces = mesh_->faces.size();
    unsigned int* indices = static_cast<unsigned int*>(
        rtcSetNewGeometryBuffer(geom, RTC_BUFFER_TYPE_INDEX, 0,
                                RTC_FORMAT_UINT3, 3 * sizeof(unsigned int), n_faces));

    for (size_t i = 0; i < n_faces; ++i) {
        indices[3 * i + 0] = static_cast<unsigned int>(mesh_->faces[i][0]);
        indices[3 * i + 1] = static_cast<unsigned int>(mesh_->faces[i][1]);
        indices[3 * i + 2] = static_cast<unsigned int>(mesh_->faces[i][2]);
    }

    rtcCommitGeometry(geom);
    rtcAttachGeometry(rtc_scene, geom);
    rtcReleaseGeometry(geom);
    rtcCommitScene(rtc_scene);

    // The BVH build of a large mesh can fail at commit
    RTCError err = rtcGetDeviceError(static_cast<RTCDevice>(device_));
    if (err != RTC_ERROR_NONE) {
        std::cerr << "Embree scene commit error (code " << err << ")" << std::endl;
        std::cerr << "Mesh may be too large (" << mesh_->faces.size() << " faces)" << std::endl;
        cleanup();
        return false;
    }

    scene_initialized_ = true;
    return true;
}

bool RadiationExchangeManager::computeViewFactorsOnly() {
    // View factors only, without facet classification or solver setup, for use
    // before illumination is available. The result can be saved and loaded
    // later in prepare().

    if (!config_.enabled) {
        return false;
    }

    size_t n_faces = mesh_->faces.size();
    std::cout << "Computing view factors for " << n_faces << " faces..." << std::endl;

    if (n_faces > 1000000) {
        size_t embree_estimate = n_faces * 80;  // about 80 bytes per facet
        std::cout << "  Estimated Embree BVH: ~" << embree_estimate / (1024*1024) << " MB" << std::endl;
    }

    if (!initializeScene()) {
        std::cerr << "Error: Failed to initialize scene for view factor computation" << std::endl;
        return false;
    }

    // View-factor method. The sparse view-factor matrix (ViewFactorCalculator)
    // is the default and the standard method. radiation.use_hmatrix selects the
    // H-matrix approximation, and use_monte_carlo_vf selects the Monte Carlo ray
    // gather, which takes precedence over both. Neither alternative is the
    // standard method.
    bool use_hmatrix = config_.use_hmatrix;
    const bool use_mc = config_.use_monte_carlo_vf;
    std::cout << "  [DEBUG] View factor method selection:" << std::endl;
    std::cout << "    use_monte_carlo_vf = " << (use_mc ? "true" : "false") << std::endl;
    std::cout << "    config_.use_hmatrix = " << (config_.use_hmatrix ? "true" : "false") << std::endl;
    std::cout << "    n_faces = " << n_faces << std::endl;

    if (use_hmatrix && !use_mc && n_faces > 1000000) {
        std::cout << "  Large mesh (>1M faces): H-matrix will use out-of-core storage." << std::endl;
    }
    if (use_mc || !use_hmatrix) refuseInEngineSparseBaseUnderVfReplace("view-factor build");

    if (use_mc) {
        std::cout << "Using Monte Carlo ray-gather for view factors..." << std::endl;
        view_factors_ = computeMonteCarlo(mesh_,
                                          static_cast<RTCDevice>(device_),
                                          static_cast<RTCScene>(scene_),
                                          config_,
                                          config_.mc_rays_per_face,
                                          scene_origin_shift_);
        using_hmatrix_ = false;
        std::cout << "Monte Carlo view factors computed:" << std::endl;
        std::cout << "  Non-zeros: " << view_factors_.numNonZeros() << std::endl;
        std::cout << "  Memory usage: " << view_factors_.memoryUsage() / (1024.0 * 1024.0)
                  << " MB" << std::endl;
    } else if (use_hmatrix) {
        std::cout << "Using H-matrix compression for view factors..." << std::endl;

        HMatrixConfig hconfig;
        hconfig.compression_tolerance = config_.hmatrix_tolerance;
        hconfig.max_tree_depth = config_.hmatrix_max_depth;
        hconfig.min_block_size = config_.hmatrix_min_block_size;
        hconfig.max_svd_rank = config_.hmatrix_max_rank;
        hconfig.verbose = config_.verbose;

        // Low-rank compression by adaptive cross approximation (ACA) or SVD
        hconfig.compression_method = config_.use_aca ? CompressionMethod::ACA : CompressionMethod::SVD;
        hconfig.aca_tolerance = config_.aca_tolerance;
        hconfig.aca_max_rank = config_.aca_max_rank;
        hconfig.subdivide_large_admissible = config_.hmatrix_subdivide_admissible;
        hconfig.hmatrix_threads = config_.hmatrix_threads;

        if (config_.use_aca) {
            // A caller may leave std::cout in fixed notation with a low
            // precision, which would print a tolerance of 0.001 as 0.0. The format
            // is reset for this line and restored afterward. Display only.
            const std::ios::fmtflags saved_fmt = std::cout.flags();
            const std::streamsize saved_prec = std::cout.precision();
            std::cout.unsetf(std::ios::floatfield);
            std::cout.precision(6);
            std::cout << "  Using ACA compression (tolerance=" << config_.aca_tolerance
                      << ", max_rank=" << config_.aca_max_rank << ")" << std::endl;
            std::cout.flags(saved_fmt);
            std::cout.precision(saved_prec);
        } else {
            std::cout << "  Using SVD compression" << std::endl;
        }

        hmatrix_view_factors_ = std::make_unique<HMatrixViewFactor>();
        hmatrix_view_factors_->build(mesh_,
                                     static_cast<RTCDevice>(device_),
                                     static_cast<RTCScene>(scene_),
                                     config_,
                                     hconfig);

        using_hmatrix_ = true;

        std::cout << "H-matrix view factors computed:" << std::endl;
        std::cout << "  Memory usage: " << hmatrix_view_factors_->memoryBytes() / (1024.0 * 1024.0)
                  << " MB" << std::endl;
        std::cout << "  Compression ratio: " << hmatrix_view_factors_->compressionRatio() << "x" << std::endl;
        hmatrix_view_factors_->printContentDigest();
        // The H-matrix builder computes the scene shift again from the same
        // vertices. If the two differ, its occlusion rays missed the geometry
        // and every pair was treated as visible, so view-factor setup fails here
        // (the function returns false).
        {
            const auto& hs = hmatrix_view_factors_->sceneOriginShift();
            for (int k = 0; k < 3; ++k) {
                if (hs[k] != scene_origin_shift_[k]) {
                    std::cerr << "\nFATAL: the H-matrix builder translated its ray origins by ("
                              << hs[0] << ", " << hs[1] << ", " << hs[2] << ") but the Embree\n"
                                 "  scene was recentered by (" << scene_origin_shift_[0] << ", "
                              << scene_origin_shift_[1] << ", " << scene_origin_shift_[2] << ").\n"
                                 "  Rays and geometry are in different frames; every visibility "
                                 "query would return VISIBLE." << std::endl;
                    return false;
                }
            }
        }
        if (config_.verbose) {
            hmatrix_view_factors_->printStatistics();
        }
    } else {
        std::cout << "Using sparse view factor matrix..." << std::endl;

        ViewFactorCalculator calculator(mesh_,
                                        static_cast<RTCDevice>(device_),
                                        static_cast<RTCScene>(scene_),
                                        config_);
        calculator.setSceneOriginShift(scene_origin_shift_);

        view_factors_ = calculator.computeAll();
        using_hmatrix_ = false;

        std::cout << "Sparse view factors computed:" << std::endl;
        std::cout << "  Non-zeros: " << view_factors_.numNonZeros() << std::endl;
        std::cout << "  Memory usage: " << view_factors_.memoryUsage() / (1024.0 * 1024.0)
                  << " MB" << std::endl;
    }

    // view_factors_loaded_ stays false, so prepare() treats these view factors
    // as new and saves them. The solver is created in prepare(), once the
    // illumination and the facet classification are known.

    return true;
}

bool RadiationExchangeManager::prepare(
    const std::vector<std::vector<double>>& illumination_series) {

    if (!config_.enabled) {
        is_active_ = false;
        return false;
    }

    size_t n_faces = mesh_->faces.size();
    if (n_faces > 1000000) {
        size_t embree_estimate = n_faces * 80;  // about 80 bytes per facet for the BVH
        std::cout << "  Estimated Embree BVH: ~" << embree_estimate / (1024*1024) << " MB" << std::endl;
    }

    if (!initializeScene()) {
        std::cerr << "Error: Failed to initialize scene for radiation exchange" << std::endl;
        is_active_ = false;
        return false;
    }

    FaceSelector selector(mesh_, config_);
    classification_ = selector.classify(illumination_series);

    // A slope without the beaming switch. ptm_thermal_sim sets the slope to 0
    // when beaming is off and reports it, so this fires only for another caller
    // that builds a RadiationConfig with a slope and no switch.
    if (config_.rms_slope_deg > 0.0 && !config_.beaming) {
        std::cerr << "  [beaming] TRIPWIRE: this RadiationConfig carries rms_slope_deg = "
                  << config_.rms_slope_deg << " deg with beaming = false. The slope is INERT "
                     "(Lambertian emission). If you expected beaming, the caller that built "
                     "this config set the knob and not the switch." << std::endl;
    }

    // The receiver and emitter sets of beamed emission are chosen from shadow
    // fractions, so unlike the exchange set they depend on the window. Beaming
    // is off by default, and a warning is printed when it is on.
    if (beamingRequested()) {
        std::cout << "  WARNING rms_slope_deg=" << config_.rms_slope_deg
                  << " > 0: the Smith beamed-emission receiver and emitter sets are"
                     " selected from shadow fractions measured over THIS window, so a"
                     " beaming run is still chunk-decomposition dependent. The"
                     " fix covers the radiation-exchange set only. REMEDY: run beaming"
                     " single-shot (one window, no chunking), or accept and state the"
                     " chunk dependence of the result." << std::endl;
    }

    if (classification_.exchange_faces == 0) {
        if (config_.verbose) {
            std::cout << "No faces require radiation exchange" << std::endl;
        }
        is_active_ = false;
        return false;
    }

    // View factors loaded from a file
    if (view_factors_loaded_) {
        if (config_.verbose) {
            std::cout << "Using pre-loaded view factors (skipping computation)" << std::endl;
        }

        if (using_hmatrix_) {
            solver_ = std::make_unique<RadiositySolver>(*hmatrix_view_factors_, emissivity_, areas_);
            if (config_.verbose) {
                std::cout << "Radiation exchange prepared (loaded H-matrix):" << std::endl;
                std::cout << "  Exchange faces: " << classification_.exchange_faces << std::endl;
                std::cout << "  Memory usage: " << hmatrix_view_factors_->memoryBytes() / (1024.0 * 1024.0)
                          << " MB" << std::endl;
            }
        } else {
            solver_ = std::make_unique<RadiositySolver>(view_factors_, emissivity_, areas_);
            if (config_.verbose) {
                std::cout << "Radiation exchange prepared (loaded sparse):" << std::endl;
                std::cout << "  Exchange faces: " << classification_.exchange_faces << std::endl;
                std::cout << "  View factor matrix size: " << view_factors_.numNonZeros()
                          << " non-zeros" << std::endl;
                std::cout << "  Memory usage: " << view_factors_.memoryUsage() / (1024.0 * 1024.0)
                          << " MB" << std::endl;
            }
        }

        // setConfig() comes before initGPU(), which checks the device memory.
        // The Bond albedo and band separation are also set before initGPU(),
        // which decides whether the GPU runs the two bands.
        solver_->setConfig(config_);
        if (!solar_albedo_.empty()) solver_->setSolarAlbedo(solar_albedo_);
        if (config_.band_separated) solver_->enableTwoBand();
        solver_->initGPU();

        is_active_ = true;
        activateBeaming();
        return true;
    }

    // View factors for every facet, not only the exchange facets. With a
    // shadow-based exchange set the sunlit walls are not exchange facets, but
    // the shadowed floors receive their radiation through F_floor,wall and the
    // wall radiosity, so the walls must be in the solve.
    if (config_.verbose) {
        std::cout << "Computing view factors for ALL " << mesh_->faces.size()
                  << " faces (not just " << classification_.exchange_faces
                  << " exchange faces)..." << std::endl;
        std::cout << "  This ensures illuminated walls can radiate to shadowed floors." << std::endl;
    }

    // Method selection as in computeViewFactorsOnly(). The sparse matrix is the
    // default and the standard method.
    bool use_hmatrix = config_.use_hmatrix;
    const bool use_mc = config_.use_monte_carlo_vf;
    std::cout << "  [DEBUG] View factor method selection (prepare):" << std::endl;
    std::cout << "    use_monte_carlo_vf = " << (use_mc ? "true" : "false") << std::endl;
    std::cout << "    config_.use_hmatrix = " << (config_.use_hmatrix ? "true" : "false") << std::endl;
    std::cout << "    n_faces = " << n_faces << std::endl;

    if (use_hmatrix && !use_mc && n_faces > 1000000) {
        std::cout << "  Large mesh (>1M faces): H-matrix will use out-of-core storage." << std::endl;
    }
    if (use_mc || !use_hmatrix) refuseInEngineSparseBaseUnderVfReplace("view-factor build");

    if (use_mc) {
        std::cout << "Using Monte Carlo ray-gather for view factors..." << std::endl;
        view_factors_ = computeMonteCarlo(mesh_,
                                          static_cast<RTCDevice>(device_),
                                          static_cast<RTCScene>(scene_),
                                          config_,
                                          config_.mc_rays_per_face,
                                          scene_origin_shift_);
        solver_ = std::make_unique<RadiositySolver>(view_factors_, emissivity_, areas_);
        using_hmatrix_ = false;
        std::cout << "Monte Carlo view factors computed:" << std::endl;
        std::cout << "  Non-zeros: " << view_factors_.numNonZeros() << std::endl;
        std::cout << "  Memory usage: " << view_factors_.memoryUsage() / (1024.0 * 1024.0)
                  << " MB" << std::endl;
    } else if (use_hmatrix) {
        std::cout << "Using H-matrix compression for view factors..." << std::endl;

        HMatrixConfig hconfig;
        hconfig.compression_tolerance = config_.hmatrix_tolerance;
        hconfig.max_tree_depth = config_.hmatrix_max_depth;
        hconfig.min_block_size = config_.hmatrix_min_block_size;
        hconfig.max_svd_rank = config_.hmatrix_max_rank;
        hconfig.verbose = config_.verbose;

        // Low-rank compression by adaptive cross approximation (ACA) or SVD
        hconfig.compression_method = config_.use_aca ? CompressionMethod::ACA : CompressionMethod::SVD;
        hconfig.aca_tolerance = config_.aca_tolerance;
        hconfig.aca_max_rank = config_.aca_max_rank;
        hconfig.subdivide_large_admissible = config_.hmatrix_subdivide_admissible;
        hconfig.hmatrix_threads = config_.hmatrix_threads;

        if (config_.use_aca) {
            // A caller may leave std::cout in fixed notation with a low
            // precision, which would print a tolerance of 0.001 as 0.0. The format
            // is reset for this line and restored afterward. Display only.
            const std::ios::fmtflags saved_fmt = std::cout.flags();
            const std::streamsize saved_prec = std::cout.precision();
            std::cout.unsetf(std::ios::floatfield);
            std::cout.precision(6);
            std::cout << "  Using ACA compression (tolerance=" << config_.aca_tolerance
                      << ", max_rank=" << config_.aca_max_rank << ")" << std::endl;
            std::cout.flags(saved_fmt);
            std::cout.precision(saved_prec);
        } else {
            std::cout << "  Using SVD compression" << std::endl;
        }

        hmatrix_view_factors_ = std::make_unique<HMatrixViewFactor>();
        hmatrix_view_factors_->build(mesh_,
                                     static_cast<RTCDevice>(device_),
                                     static_cast<RTCScene>(scene_),
                                     config_,
                                     hconfig);

        solver_ = std::make_unique<RadiositySolver>(*hmatrix_view_factors_, emissivity_, areas_);
        using_hmatrix_ = true;

        std::cout << "H-matrix view factors computed:" << std::endl;
        std::cout << "  Memory usage: " << hmatrix_view_factors_->memoryBytes() / (1024.0 * 1024.0)
                  << " MB" << std::endl;
        std::cout << "  Compression ratio: " << hmatrix_view_factors_->compressionRatio() << "x" << std::endl;
        hmatrix_view_factors_->printContentDigest();
        // The H-matrix builder computes the scene shift again from the same
        // vertices. If the two differ, its occlusion rays missed the geometry
        // and every pair was treated as visible, so view-factor setup fails here
        // (the function returns false).
        {
            const auto& hs = hmatrix_view_factors_->sceneOriginShift();
            for (int k = 0; k < 3; ++k) {
                if (hs[k] != scene_origin_shift_[k]) {
                    std::cerr << "\nFATAL: the H-matrix builder translated its ray origins by ("
                              << hs[0] << ", " << hs[1] << ", " << hs[2] << ") but the Embree\n"
                                 "  scene was recentered by (" << scene_origin_shift_[0] << ", "
                              << scene_origin_shift_[1] << ", " << scene_origin_shift_[2] << ").\n"
                                 "  Rays and geometry are in different frames; every visibility "
                                 "query would return VISIBLE." << std::endl;
                    return false;
                }
            }
        }
        if (config_.verbose) {
            hmatrix_view_factors_->printStatistics();
        }
    } else {
        // Sparse view-factor matrix, the standard method
        std::cout << "Using sparse view factor matrix..." << std::endl;

        ViewFactorCalculator calculator(mesh_,
                                        static_cast<RTCDevice>(device_),
                                        static_cast<RTCScene>(scene_),
                                        config_);
        calculator.setSceneOriginShift(scene_origin_shift_);

        // Every facet, so wall to floor exchange is included
        view_factors_ = calculator.computeAll();

        solver_ = std::make_unique<RadiositySolver>(view_factors_, emissivity_, areas_);
        using_hmatrix_ = false;

        std::cout << "Sparse view factors computed:" << std::endl;
        std::cout << "  Non-zeros: " << view_factors_.numNonZeros() << std::endl;
        std::cout << "  Memory usage: " << view_factors_.memoryUsage() / (1024.0 * 1024.0)
                  << " MB" << std::endl;
    }

    // Albedo and band separation before initGPU(), as above
    solver_->setConfig(config_);
    if (!solar_albedo_.empty()) solver_->setSolarAlbedo(solar_albedo_);
    if (config_.band_separated) solver_->enableTwoBand();

    // GPU setup if requested, after setConfig()
    solver_->initGPU();

    is_active_ = true;
    activateBeaming();

    return true;
}

// ---------------------------------------------------------------------------
// Smith (1967) beamed-emission setup, called from both exits of prepare()
// (view factors loaded or computed)
// ---------------------------------------------------------------------------
void RadiationExchangeManager::activateBeaming() {
    if (!beamingRequested()) return;
    using clk = std::chrono::steady_clock;
    chi_w_rad_ = config_.rms_slope_deg * M_PI / 180.0;
    auto t0 = clk::now();
    buildChiTable();
    auto t1 = clk::now();
    buildBeamPairs();
    auto t2 = clk::now();
    beam_chi_build_s_ = std::chrono::duration<double>(t1 - t0).count();
    beam_pair_build_s_ = std::chrono::duration<double>(t2 - t1).count();
    beam_active_ = !beam_pairs_.empty();
    configureSolarBeaming();

    // Beaming can change the temperatures of shadowed floors by several kelvin,
    // so the log states in one line that emission is not Lambertian
    std::ostringstream os;
    os << std::defaultfloat << std::setprecision(6);
    os << "  ============================================================\n"
       << "  [beaming] ACTIVE: Smith (1967) anisotropic thermal emission, "
       << "radiation.rms_slope_deg = " << config_.rms_slope_deg << " deg"
       << " (w = " << chi_w_rad_ << " rad); chi table " << chi_ns_ << " x " << chi_ne_
       << " x " << chi_npsi_ << " on (cos_sun, cos_e, cos_phi); "
       << beam_pairs_.size() << " wall->floor pairs. Literature w range 20-37 deg "
          "(Jhoti 2024 Table 1 / Rubanenko 2020 / Bandfield 2015); "
          "see docs/radiation-exchange.md section 8.\n"
       << "  ============================================================";
    std::cout << os.str() << std::endl;
    if (!beam_active_) {
        std::cerr << "  [beaming] WARNING: beaming: true but NO wall->floor beam pair "
                     "survived the shadow/geometry filters -- this run is Lambertian in "
                     "practice. Check min_shadow_fraction and the illumination window."
                  << std::endl;
    }
}

bool RadiationExchangeManager::hasGPUPool() const {
    return solver_ ? solver_->hasGPUPool() : false;
}

int RadiationExchangeManager::gpuPoolDeviceCount() const {
    return solver_ ? solver_->gpuPoolDeviceCount() : 0;
}

void RadiationExchangeManager::setSolarAlbedo(const std::vector<double>& solar_albedo) {
    // Stored, and passed to the solver if it exists. Before prepare() it is
    // applied when the solver is created. After prepare() it takes effect at once.
    solar_albedo_ = solar_albedo;
    if (solver_ && !solar_albedo_.empty()) {
        solver_->setSolarAlbedo(solar_albedo_);
    }
}

// Source-albedo forwarders. Unlike setSolarAlbedo() these are not stored for a
// later solver, since the source albedo belongs to one step. A call before the
// solver exists is dropped, with a warning.
void RadiationExchangeManager::setSolarSourceAlbedo(const std::vector<double>& source_albedo) {
    if (!solver_) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::cerr << "  [radiation.albedo] WARNING: setSolarSourceAlbedo() called before the "
                         "radiosity solver exists; the incidence-dependent visible SOURCE albedo "
                         "was DROPPED for this call (static base albedo in force)." << std::endl;
        }
        return;
    }
    solver_->setSolarSourceAlbedo(source_albedo);
}

void RadiationExchangeManager::setSolarSourceAlbedoBatch(
    std::vector<std::vector<double>> source_albedo) {
    if (!solver_) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::cerr << "  [radiation.albedo] WARNING: setSolarSourceAlbedoBatch() called before "
                         "the radiosity solver exists; DROPPED (static base albedo in force)."
                      << std::endl;
        }
        return;
    }
    solver_->setSolarSourceAlbedoBatch(std::move(source_albedo));
}

void RadiationExchangeManager::enableTwoBand() {
    if (solver_) solver_->enableTwoBand();
}

bool RadiationExchangeManager::isTwoBand() const {
    return solver_ ? solver_->isTwoBand() : false;
}

std::vector<std::vector<double>>
RadiationExchangeManager::computeIndirectFluxBatch(
    const std::vector<std::vector<double>>& temperatures_per_timestep,
    const std::vector<std::vector<double>>& solar_flux_per_timestep) {
    // Delegate to the Sun-aware overload with no Sun directions (beaming off).
    return computeIndirectFluxBatch(temperatures_per_timestep,
                                    solar_flux_per_timestep, {});
}

std::vector<std::vector<double>>
RadiationExchangeManager::computeIndirectFluxBatch(
    const std::vector<std::vector<double>>& temperatures_per_timestep,
    const std::vector<std::vector<double>>& solar_flux_per_timestep,
    const std::vector<std::array<double, 3>>& sun_dirs) {

    const size_t n_steps = temperatures_per_timestep.size();
    const size_t n = mesh_->faces.size();

    if (!is_active_ || !solver_ || n_steps == 0) {
        return std::vector<std::vector<double>>(n_steps, std::vector<double>(n, 0.0));
    }

    auto raw_per_step = solver_->solveBatch(temperatures_per_timestep,
                                             solar_flux_per_timestep);

    const bool do_beam = beam_active_ && (sun_dirs.size() == n_steps);

    // Per-band output of the two-band pool path, absorbed IR and visible per
    // step, written back like the total. The beamed correction is added to the
    // bands below as well. Empty on the gray path. Moved out of the solver,
    // since this is the only reader.
    std::vector<std::vector<double>> ir_raw, vis_raw;
    solver_->takeIndirectBandBatches(ir_raw, vis_raw);
    const bool have_band_batch = (ir_raw.size() == n_steps && vis_raw.size() == n_steps);

    // One solver result into a full-size destination. When every facet is an
    // exchange facet and the result covers the mesh, the buffer is moved.
    // Otherwise the destination is zero-filled and the exchange subset copied.
    // The result equals writeBackFlux() on a zero-filled destination, without
    // filling a destination that is then replaced.
    auto install = [&](std::vector<double>& src, std::vector<double>& dst) {
        if (writeBackAll() && src.size() == n) { dst = std::move(src); return; }
        dst.assign(n, 0.0);
        writeBackFlux(static_cast<const std::vector<double>&>(src), dst);
    };

    std::vector<std::vector<double>> indirect_per_timestep(n_steps);
    if (have_band_batch) {
        indirect_ir_batch_.clear();
        indirect_vis_batch_.clear();
        indirect_ir_batch_.resize(n_steps);
        indirect_vis_batch_.resize(n_steps);
    } else {
        indirect_ir_batch_.clear();
        indirect_vis_batch_.clear();
    }

    // Written back to all facets as in computeIndirectFlux(). The statistics
    // are those of the last step.
    double sum = 0.0;
    double max_flux = 0.0;
    // Taken before the loop moves the buffers out
    const bool last_step_solved = !raw_per_step.empty() && !raw_per_step.back().empty();
    for (size_t k = 0; k < n_steps; ++k) {
        auto& flux = raw_per_step[k];
        const bool bands_k = have_band_batch && !ir_raw[k].empty() && !vis_raw[k].empty();
        if (flux.empty()) {
            // No result for this step: zeros
            indirect_per_timestep[k].assign(n, 0.0);
            if (have_band_batch) {
                indirect_ir_batch_[k].assign(n, 0.0);
                indirect_vis_batch_[k].assign(n, 0.0);
            }
            continue;
        }
        // Full write-back, as in computeIndirectFlux()
        install(flux, indirect_per_timestep[k]);
        if (bands_k) {
            install(ir_raw[k],  indirect_ir_batch_[k]);
            install(vis_raw[k], indirect_vis_batch_[k]);
        } else if (have_band_batch) {
            indirect_ir_batch_[k].assign(n, 0.0);
            indirect_vis_batch_[k].assign(n, 0.0);
        }
        // Smith beamed-emission correction, per step, since it depends on the
        // Sun direction. The same change is added to the per-band arrays, so the
        // exported bands still sum to the coupled total.
        if (do_beam) {
            const auto& s = sun_dirs[k];
            if (s[0] != 0.0 || s[1] != 0.0 || s[2] != 0.0) {
                // Bands only when this step's band vectors were filled. Otherwise
                // a band would hold nothing but the correction. bands_k is tested,
                // not ir_raw[k], since the raw buffers were moved from.
                const bool bands = bands_k
                    && indirect_ir_batch_[k].size() == indirect_per_timestep[k].size()
                    && indirect_vis_batch_[k].size() == indirect_per_timestep[k].size();
                addBeamedFlux(temperatures_per_timestep[k], solar_flux_per_timestep[k],
                              s, indirect_per_timestep[k],
                              bands ? &indirect_ir_batch_[k] : nullptr,
                              bands ? &indirect_vis_batch_[k] : nullptr);
            }
        }
    }
    if (last_step_solved) {
        for (int idx : classification_.exchange_face_indices) {
            sum += indirect_per_timestep.back()[idx];
            max_flux = std::max(max_flux, indirect_per_timestep.back()[idx]);
        }
        stats_.mean_indirect_flux = sum / std::max(size_t(1),
                                                    classification_.exchange_faces);
        stats_.max_indirect_flux = max_flux;
        stats_.solver_iterations = solver_->getLastIterations();
        stats_.solver_residual = solver_->getLastResidual();
    }

    return indirect_per_timestep;
}

std::vector<double> RadiationExchangeManager::computeIndirectFlux(
    const std::vector<double>& temperatures,
    const std::vector<double>& solar_flux) {
    // Delegate to the Sun-aware overload with no Sun direction (beaming off).
    return computeIndirectFlux(temperatures, solar_flux, {0.0, 0.0, 0.0});
}

std::vector<double> RadiationExchangeManager::computeIndirectFlux(
    const std::vector<double>& temperatures,
    const std::vector<double>& solar_flux,
    const std::array<double, 3>& sun_dir) {

    size_t n = mesh_->faces.size();
    indirect_flux_.assign(n, 0.0);

    if (!is_active_ || !solver_) {
        return indirect_flux_;
    }

    // Radiosity with Lambertian emission
    auto flux = solver_->solve(temperatures, solar_flux);

    // `flux` is indexed by facet and covers every facet. writeBackFlux() keeps
    // all of it when every facet is an exchange facet (the default), and only
    // the exchange subset otherwise. The buffer is moved, not copied.
    writeBackFlux(std::move(flux), indirect_flux_);

    // Per-band absorbed indirect flux (scattered sunlight and thermal IR),
    // filled only when the solver ran two bands
    if (solver_->isTwoBand()) {
        const auto& qvis = solver_->lastIndirectVisible();
        const auto& qir  = solver_->lastIndirectIR();
        indirect_flux_vis_.assign(n, 0.0);
        indirect_flux_ir_.assign(n, 0.0);
        writeBackFlux(qvis, indirect_flux_vis_);
        writeBackFlux(qir,  indirect_flux_ir_);
    } else {
        indirect_flux_vis_.clear();
        indirect_flux_ir_.clear();
    }

    // Smith (1967) beamed-emission correction, which depends on the Sun
    // direction. It redistributes the fixed total emission of each sunlit wall
    // toward the floor. The change is added to the per-band arrays as well, so
    // their sum still equals the total the boundary condition receives.
    const bool sun_valid = (sun_dir[0] != 0.0 || sun_dir[1] != 0.0 || sun_dir[2] != 0.0);
    if (beam_active_ && sun_valid) {
        const bool bands = indirect_flux_ir_.size() == indirect_flux_.size()
                        && indirect_flux_vis_.size() == indirect_flux_.size();
        addBeamedFlux(temperatures, solar_flux, sun_dir, indirect_flux_,
                      bands ? &indirect_flux_ir_ : nullptr,
                      bands ? &indirect_flux_vis_ : nullptr);
    }

    // Statistics after beaming, so they include the correction
    double sum = 0.0;
    double max_flux = 0.0;
    for (int idx : classification_.exchange_face_indices) {
        sum += indirect_flux_[idx];
        max_flux = std::max(max_flux, indirect_flux_[idx]);
    }

    stats_.mean_indirect_flux = sum / std::max(size_t(1), classification_.exchange_faces);
    stats_.max_indirect_flux = max_flux;
    stats_.solver_iterations = solver_->getLastIterations();
    stats_.solver_residual = solver_->getLastResidual();

    return indirect_flux_;
}

// ============================================================================
// Smith (1967) anisotropic beamed thermal emission. The directional emission
// factor chi is computed in smith_beaming.h, shared with test_beam_chi.cpp.
// ============================================================================

void RadiationExchangeManager::buildChiTable() {
    // 48 x 48 x 65 on (cos_sun, cos_e, cos_phi), about 150,000 floats (0.6 MB),
    // built once per run. Over the wall-to-floor pairs of a crater at
    // w = 32.5 deg the flux-weighted mean chi from this table is within 0.12% of
    // the direct expression, and within 1.2% pointwise at the 95th percentile.
    chi_ns_ = 48; chi_ne_ = 48; chi_npsi_ = 65;
    chi_table_ = smith::buildChiTable(chi_w_rad_, chi_ns_, chi_ne_, chi_npsi_);
    std::cout << "  Smith chi table: " << chi_ns_ << " x " << chi_ne_ << " x "
              << chi_npsi_ << " on (cos_sun, cos_e, cos_phi), w = "
              << config_.rms_slope_deg << " deg" << std::endl;
}

float RadiationExchangeManager::lookupChi(double cos_sun, double cos_e,
                                          double cos_psi) const {
    return smith::evalChi(chi_table_, chi_ns_, chi_ne_, chi_npsi_,
                          cos_sun, cos_e, cos_psi);
}

// ---------------------------------------------------------------------------
// Per-emitter terms of one step: cos_sun = n_j . s, its chi-table axis, the
// emission eps_j sigma T_j^4 and the optional scattered-sunlight term. They
// depend only on the emitter and the step, so they are computed once per
// emitter rather than once per pair (a beam pass has of order 10^3 pairs per
// emitter). The expressions keep the operand order of the per-pair form, so
// the beamed flux is unchanged bit for bit.
// ---------------------------------------------------------------------------
void RadiationExchangeManager::fillEmitSteps(
        const std::vector<double>& temperatures,
        const std::vector<double>& solar_flux,
        const std::array<double, 3>& sun_dir) const {
    const size_t nf = beam_normals_.size();
    beam_emit_.resize(nf);
    const float sx = static_cast<float>(sun_dir[0]);
    const float sy = static_cast<float>(sun_dir[1]);
    const float sz = static_cast<float>(sun_dir[2]);
    const size_t n_solar = solar_flux.size();
    const size_t n_temp = temperatures.size();
    const size_t n_eps = emissivity_.size();
    // temperatures and emissivity_ must cover every beam facet. A shorter array
    // stops the run. Taking zero past its end would leave part of the mesh
    // without a beamed correction and nothing in the output would show it.
    if (n_temp < nf || n_eps < nf) {
        std::cerr << "  [beaming] FATAL: " << nf << " beam faces, but temperatures["
                  << n_temp << "] / emissivity[" << n_eps << "]. Emitters past the end of "
                     "either array have no source term, so the beamed correction would be "
                     "silently incomplete over part of the mesh. Refusing." << std::endl;
        std::exit(3);
    }
    #pragma omp parallel for schedule(static)
    for (size_t f = 0; f < nf; ++f) {
        const std::array<float, 3>& nj = beam_normals_[f];
        BeamEmitStep& e = beam_emit_[f];
        e.cos_sun = static_cast<double>(nj[0] * sx + nj[1] * sy + nj[2] * sz);
        e.ax = smith::resolveSunAxis(e.cos_sun, chi_ns_);
        if (!e.ax.active) { e.Ej = 0.0; e.Sj = 0.0; continue; }
        const double Tj = temperatures[f];
        e.Ej = emissivity_[f] * SIGMA_SB * Tj * Tj * Tj * Tj;
        // solar_flux may be shorter. Facets past its end get no solar term.
        e.Sj = (beam_solar_ && f < n_solar) ? solar_albedo_beam_ * solar_flux[f] : 0.0;
    }
}

void RadiationExchangeManager::buildBeamPairs() {
    beam_pairs_.clear();
    beam_row_face_.clear();
    beam_row_off_.clear();
    if (classification_.exchange_face_indices.empty()) return;

    // Receivers are the shadowed floor facets, shadow fraction >=
    // min_shadow_fraction, not classification_.exchange_face_indices, which
    // holds every facet by default. The Smith correction moves emission from
    // sunlit walls to shadowed floors, and a wider receiver set would change
    // the physics and compute view factors for the whole mesh. With
    // exchange_selection: shadow the two sets are the same. The receiver set
    // and the emitter test shadow[j] >= 0.99 below depend on this run's window,
    // so a beaming run depends on how it is split into chunks (prepare() warns).
    beam_receivers_.clear();
    for (size_t i = 0; i < classification_.shadow_fractions.size(); ++i) {
        if (classification_.shadow_fractions[i] >= config_.min_shadow_fraction) {
            beam_receivers_.push_back(static_cast<int>(i));
        }
    }
    if (beam_receivers_.empty()) return;
    const std::vector<int>& receivers = beam_receivers_;

    // The beamed correction must use the view factors the radiosity solves.
    // With PTM_HMATRIX_VF_REPLACE that is the replacement CSR, so its rows are
    // read here. Building a separate subset would mix two matrices in one flux,
    // and each half would still pass its own consistency checks. If the rows
    // cannot be read, the run stops.
    const SparseVFOperator* vfr = nullptr;
    if (solver_ && solver_->vfReplaceActive()) {
        vfr = solver_->vfReplaceRows();
        if (!vfr) {
            std::cerr << "  [Smith beaming] FATAL: PTM_HMATRIX_VF_REPLACE is active ('"
                      << solver_->vfReplacePath() << "') but its CSR is no longer row-"
                         "addressable (PTM_HMATRIX_ROWFIX wraps the operator in a "
                         "diagonal congruence, which exposes no sparse rows). The beamed-"
                         "emission pass would have to build its OWN view factors, and the "
                         "run would then mix two different matrices in one flux. Refusing. "
                         "Run beaming without PTM_HMATRIX_ROWFIX, or with rms_slope_deg=0.\n";
            std::exit(3);
        }
        beam_vf_source_ = solver_->vfReplacePath();
    }

    // Otherwise the receiver rows are computed here (view factor formula and
    // Embree visibility, with the row normalization of the radiosity). This
    // works with any operator, including an H-matrix without row access. It is
    // skipped when the replacement CSR supplies the rows.
    ViewFactorCalculator calc(mesh_, static_cast<RTCDevice>(device_),
                              static_cast<RTCScene>(scene_), config_);
    calc.setSceneOriginShift(scene_origin_shift_);
    ViewFactorMatrix rows;
    if (!vfr) {
        rows = calc.computeSubset(receivers);   // global row indexing
        beam_vf_source_ = "in-engine ViewFactorCalculator::computeSubset";
    }

    // Facet normals in float for the beamed pass of each step
    const auto& normals = calc.getFaceNormals();
    const auto& centers = calc.getFaceCenters();
    const auto& fareas  = calc.getFaceAreas();
    beam_normals_.resize(normals.size());
    for (size_t f = 0; f < normals.size(); ++f) {
        beam_normals_[f] = { static_cast<float>(normals[f][0]),
                             static_cast<float>(normals[f][1]),
                             static_cast<float>(normals[f][2]) };
    }
    beam_area_.assign(fareas.begin(), fareas.end());

    // Sky view factor of each emitter, F_sky,j = 1 - sum_i F_ji, for the energy
    // audit. Only the replacement CSR holds every row. The subset computed here
    // holds receiver rows only, and auditBeamEnergy() reports the check as not
    // made.
    beam_fsky_.clear();
    if (vfr) {
        const auto& rp = vfr->rowPointers();
        const auto& dv = vfr->values();
        const size_t nrows = vfr->numRows();
        beam_fsky_.assign(nrows, 1.0);
        #pragma omp parallel for schedule(guided)
        for (long j = 0; j < static_cast<long>(nrows); ++j) {
            double s = 0.0;
            for (int64_t k = rp[j]; k < rp[j + 1]; ++k) s += static_cast<double>(dv[k]);
            beam_fsky_[j] = 1.0 - s;
        }
    }

    // Optional diagnostic: row sums of the beam pass beside those of the
    // in-engine calculator, for a sample of receivers
    auditBeamViewFactorSource(calc, receivers, vfr);

    const auto& shadow = classification_.shadow_fractions;
    const double thresh = config_.beam_vf_threshold;

    // Pairs of one receiver i, in ascending column order. A pair (i, j) is kept
    // when emitter j is not permanently shadowed (shadow < 0.99), the normalized
    // view factor F_ij / max(1, sum_k F_ik) exceeds beam_vf_threshold, and the
    // wall faces the floor (cos_e > 0). The counting and filling passes share
    // this function, so they select the same pairs. Writes stop at out[cap - 1]
    // but counting continues, so a mismatch is detected by the caller before
    // any other receiver's slice is overwritten.
    auto emitRow = [&](int i, const std::vector<int>& cols,
                       const std::vector<double>& vals,
                       BeamPair* out, size_t cap) -> size_t {
        if (cols.empty()) return 0;
        double rowsum = 0.0;
        for (double v : vals) rowsum += v;
        double rownorm = 1.0 / std::max(1.0, rowsum);   // as vf_row_norm_ in the radiosity
        const auto& ci = centers[i];
        size_t n = 0;
        for (size_t m = 0; m < cols.size(); ++m) {
            int j = cols[m];
            if (j < 0 || j >= static_cast<int>(shadow.size())) continue;
            if (shadow[j] >= 0.99) continue;            // permanently shadowed -> not an emitter
            double Fhat = vals[m] * rownorm;
            if (Fhat <= thresh) continue;
            const auto& cj = centers[j];
            double dx = ci[0] - cj[0], dy = ci[1] - cj[1], dz = ci[2] - cj[2];
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < 1e-20) continue;
            double inv = 1.0 / std::sqrt(r2);
            double dirx = dx * inv, diry = dy * inv, dirz = dz * inv;
            const auto& nj = normals[j];
            double cos_e = nj[0] * dirx + nj[1] * diry + nj[2] * dirz;
            if (cos_e <= 0.0) continue;                 // wall faces away from the floor
            if (out && n < cap) {
                BeamPair& bp = out[n];
                bp.j = j;
                bp.Fhat_ij = static_cast<float>(Fhat);
                bp.cos_e = static_cast<float>(cos_e);
                bp.dir_ji = { static_cast<float>(dirx),
                              static_cast<float>(diry),
                              static_cast<float>(dirz) };
            }
            ++n;
        }
        return n;
    };

    // One receiver's row, from the replacement CSR or the computed subset
    auto loadRow = [&](int i, std::vector<int>& cols, std::vector<double>& vals) {
        if (vfr) {
            const auto& rp = vfr->rowPointers();
            const auto& ci_ = vfr->colIndices();
            const auto& dv = vfr->values();
            const int64_t a = rp[i], b = rp[i + 1];
            cols.assign(ci_.begin() + a, ci_.begin() + b);
            vals.assign(dv.begin() + a, dv.begin() + b);
        } else {
            rows.getRow(i, cols, vals);     // global receiver index
        }
    };

    // Count, then fill. Counting first sizes the pair list once (it can reach
    // several GB) and lets both passes run in parallel over receivers. Each
    // receiver writes only its own slice at a prefix-sum offset, so the order
    // is the receiver order of a serial loop.
    const size_t nrecv = receivers.size();
    std::vector<size_t> counts(nrecv, 0);
    #pragma omp parallel
    {
        std::vector<int> cols;
        std::vector<double> vals;
        #pragma omp for schedule(guided)
        for (long r = 0; r < static_cast<long>(nrecv); ++r) {
            loadRow(receivers[r], cols, vals);
            counts[r] = emitRow(receivers[r], cols, vals, nullptr, 0);
        }
    }
    std::vector<size_t> offsets(nrecv + 1, 0);
    for (size_t r = 0; r < nrecv; ++r) offsets[r + 1] = offsets[r] + counts[r];
    beam_pairs_.resize(offsets[nrecv]);
    long mismatch_row = -1;                // -1 = none, set once, read after the region
    #pragma omp parallel
    {
        std::vector<int> cols;
        std::vector<double> vals;
        #pragma omp for schedule(guided)
        for (long r = 0; r < static_cast<long>(nrecv); ++r) {
            if (counts[r] == 0) continue;
            loadRow(receivers[r], cols, vals);
            const size_t n = emitRow(receivers[r], cols, vals,
                                     beam_pairs_.data() + offsets[r], counts[r]);
            if (n != counts[r]) {
                // Same predicate and inputs, but the two passes are separate
                // inlinings of emitRow, and -ffast-math may sum rowsum in a
                // different order in each. One ulp in rowsum can move a pair
                // across the threshold. The run stops after the parallel region,
                // since exiting inside it can deadlock.
                #pragma omp critical
                { if (mismatch_row < 0) mismatch_row = r; }
            }
        }
    }
    if (mismatch_row >= 0) {
        std::cerr << "  [Smith beaming] FATAL: beam-pair count/fill mismatch on receiver "
                  << receivers[mismatch_row] << " (expected " << counts[mismatch_row]
                  << "). The view-factor row changed between the counting and filling "
                     "passes. Refusing to run on a corrupt pair list.\n";
        std::exit(3);
    }

    // Row index of the pair list: receivers with at least one pair, in order.
    // addBeamedFlux() walks these rows and sums each receiver in a register
    // rather than with an atomic add per pair.
    beam_row_face_.clear();
    beam_row_off_.clear();
    beam_row_face_.reserve(nrecv);
    beam_row_off_.reserve(nrecv + 1);
    beam_row_off_.push_back(0);
    for (size_t r = 0; r < nrecv; ++r) {
        if (counts[r] == 0) continue;
        beam_row_face_.push_back(receivers[r]);
        beam_row_off_.push_back(offsets[r + 1]);
    }

    std::cout << "  Smith beamed emission: " << beam_pairs_.size()
              << " wall->floor beam pairs (rms_slope = " << config_.rms_slope_deg
              << " deg), from " << beam_receivers_.size() << " receivers ("
              << beam_row_face_.size() << " with pairs)"
              << ", view factors from " << beam_vf_source_ << std::endl;
}

// ---------------------------------------------------------------------------
// View-factor source audit of the beam pass. With PTM_BEAM_VF_AUDIT=<n>, the
// row sums of the replacement CSR, which the beam pass reads, are compared with
// those of the in-engine calculator on n sampled receivers. Diagnostic only.
// It samples because computeSubset() over every receiver of a large mesh is
// expensive.
// ---------------------------------------------------------------------------
void RadiationExchangeManager::auditBeamViewFactorSource(
        ViewFactorCalculator& calc, const std::vector<int>& receivers,
        const SparseVFOperator* vfr) const {
    const char* env = std::getenv("PTM_BEAM_VF_AUDIT");
    if (!env) return;
    const int nsample = std::atoi(env);
    if (nsample <= 0) return;
    if (!vfr) {
        std::cout << "  [beam-vf-audit] no VF replacement installed; the beam pass and the "
                     "radiosity already share the in-engine matrix. Nothing to compare."
                  << std::endl;
        return;
    }
    // Fixed stride, so the sample is reproducible
    std::vector<int> sample;
    const size_t stride = std::max<size_t>(1, receivers.size() / static_cast<size_t>(nsample));
    for (size_t k = 0; k < receivers.size() && sample.size() < static_cast<size_t>(nsample);
         k += stride) {
        sample.push_back(receivers[k]);
    }
    if (sample.empty()) return;
    ViewFactorMatrix inengine = calc.computeSubset(sample);
    const auto& rp = vfr->rowPointers();
    const auto& dv = vfr->values();
    std::vector<int> c; std::vector<double> v;
    std::vector<double> rel;
    rel.reserve(sample.size());
    double sum_ref = 0.0, sum_eng = 0.0;
    for (int i : sample) {
        double sref = 0.0;
        for (int64_t k = rp[i]; k < rp[i + 1]; ++k) sref += static_cast<double>(dv[k]);
        inengine.getRow(i, c, v);
        double seng = 0.0;
        for (double x : v) seng += x;
        sum_ref += sref; sum_eng += seng;
        if (sref > 1e-12) rel.push_back((seng - sref) / sref);
    }
    std::sort(rel.begin(), rel.end());
    auto pct = [&](double f) {
        return rel.empty() ? 0.0
             : rel[std::min(rel.size() - 1,
                            static_cast<size_t>(f * static_cast<double>(rel.size())))];
    };
    // Formatted on a local stream. A progress bar may leave std::cout in fixed
    // notation with one decimal.
    std::ostringstream os;
    os << std::defaultfloat << std::setprecision(6);
    os << "  [beam-vf-audit] " << sample.size() << " sampled receivers. "
       << "Sum_j F_ij USED by the beam pass (referee CSR '" << beam_vf_source_
       << "') vs the in-engine ViewFactorCalculator rows the pass would build without the CSR:\n"
       << "  [beam-vf-audit]   referee total " << sum_ref
       << ", in-engine total " << sum_eng
       << "  => in-engine/referee = " << (sum_ref > 0 ? sum_eng / sum_ref : 0.0) << "\n"
       << "  [beam-vf-audit]   per-receiver relative difference (in-engine - referee)/referee: "
       << "p05 " << pct(0.05) << ", p50 " << pct(0.50) << ", p95 " << pct(0.95) << "\n"
       << "  [beam-vf-audit]   The beam pass reads the referee CSR, the same matrix the "
          "radiosity solves. The spread above is the error a pass with its own view "
          "factors would add.";
    std::cout << os.str() << std::endl;
}

// ---------------------------------------------------------------------------
// Energy audit of beaming, on one step: the flux-weighted distribution of chi,
// and energy conservation per emitter. Beaming redistributes the fixed emission
// eps sigma T^4 of a wall. The fraction the floor gains,
// D_j = sum_i F_ji (chi_ji - 1), comes out of the wall's share to the sky,
// which no facet receives, so it is physical only while
// D_j <= F_sky,j = 1 - sum_i F_ji. Emitters that break this are counted and
// reported.
// ---------------------------------------------------------------------------
bool RadiationExchangeManager::auditBeamEnergy(
        const std::array<double, 3>& sun_dir) const {
    if (beam_pairs_.empty()) return false;
    const size_t n = beam_normals_.size();
    if (beam_emit_.size() != n) {
        // addBeamedFlux() calls fillEmitSteps() first, so this does not occur
        // from there. The audit then reports that it could not run and returns
        // true, so it is not retried on every step.
        std::cerr << "  [beam-gate2] ERROR: emitter state is " << beam_emit_.size()
                  << " long against " << n << " beam faces, so the energy audit cannot run. This "
                     "run makes no statement about its chi closure or its energy "
                     "admissibility. Do not treat it as audited." << std::endl;
        return true;   // the audit is done, and the message above is its report
    }
    const float sx = static_cast<float>(sun_dir[0]);
    const float sy = static_cast<float>(sun_dir[1]);
    const float sz = static_cast<float>(sun_dir[2]);

    // Weighted percentiles of chi from a histogram filled in one parallel pass,
    // interpolated in the cumulative weight. This avoids storing and sorting
    // every active pair, which can be of order 10^8. smith::buildChiTable()
    // clamps chi to [0, 4], so the bins cover the whole range. A chi outside it
    // is counted and reported.
    constexpr int kNBins = 8192;                 // 4/8192 = 4.883e-4 in chi
    constexpr double kChiMax = 4.0;              // buildChiTable() clamps to [0,4]
    const double bin_w = kChiMax / kNBins;

    const int nthreads = omp_get_max_threads();
    // One histogram per thread (64 KiB each), so the percentiles are
    // reproducible. D_j is one shared array with atomic adds, since per-thread
    // copies would take nthreads n 8 bytes. Its summation order varies, which
    // changes only the last bits of a diagnostic printed to six figures.
    std::vector<double> Dj(n, 0.0);
    std::vector<std::vector<double>> hist_t(nthreads);
    std::vector<double> wsum_t(nthreads, 0.0), wchi_t(nthreads, 0.0);
    std::vector<size_t> nact_t(nthreads, 0), nout_t(nthreads, 0);
    const size_t nrow = beam_row_face_.size();
    // schedule(static) fixes the rows of each thread, so the histogram sum below
    // is reproducible
    #pragma omp parallel
    {
        const int t = omp_get_thread_num();
        std::vector<double>& h_l = hist_t[t];
        h_l.assign(kNBins, 0.0);
        double ws = 0.0, wc = 0.0;
        size_t na = 0, no = 0;
        #pragma omp for schedule(static)
        for (long r = 0; r < static_cast<long>(nrow); ++r) {
            const int i = beam_row_face_[r];
            const double Ai = (i < static_cast<int>(beam_area_.size())) ? beam_area_[i] : 0.0;
            for (size_t k = beam_row_off_[r]; k < beam_row_off_[r + 1]; ++k) {
                const BeamPair& bp = beam_pairs_[k];
                const BeamEmitStep& e = beam_emit_[bp.j];
                if (!e.ax.active) continue;
                const double cos_psi = static_cast<double>(bp.dir_ji[0] * sx + bp.dir_ji[1] * sy
                                                           + bp.dir_ji[2] * sz);
                const double chi = smith::evalChiAxis(chi_table_, chi_ns_, chi_ne_, chi_npsi_,
                                                      e.ax, e.cos_sun,
                                                      static_cast<double>(bp.cos_e), cos_psi);
                ++na;
                // F_ji from F_ij by reciprocity: A_i F_ij = A_j F_ji.
                const double Aj = (bp.j < static_cast<int>(beam_area_.size()))
                                ? beam_area_[bp.j] : 0.0;
                const double Fji = (Aj > 0.0) ? static_cast<double>(bp.Fhat_ij) * Ai / Aj : 0.0;
                const double dD = Fji * (chi - 1.0);
                #pragma omp atomic
                Dj[bp.j] += dD;
                const double w = e.Ej * static_cast<double>(bp.Fhat_ij);
                ws += w;
                wc += w * chi;
                // chi = kChiMax is in range, the clamped value of a grazing Sun.
                // Only chi > kChiMax is outside it.
                int b = static_cast<int>(chi / bin_w);
                if (b >= kNBins) { if (chi > kChiMax) ++no; b = kNBins - 1; }
                else if (b < 0)  { ++no; b = 0; }
                h_l[b] += w;
            }
        }
        wsum_t[t] = ws; wchi_t[t] = wc; nact_t[t] = na; nout_t[t] = no;
    }
    std::vector<double> hist(kNBins, 0.0);
    double wsum = 0.0, wchi = 0.0;
    size_t n_active = 0, n_outside = 0;
    for (int t = 0; t < nthreads; ++t) {
        if (hist_t[t].size() == kNBins) for (int b = 0; b < kNBins; ++b) hist[b] += hist_t[t][b];
        wsum += wsum_t[t]; wchi += wchi_t[t];
        n_active += nact_t[t]; n_outside += nout_t[t];
    }
    if (n_active == 0) {
        std::cout << "  [beam-gate2] no pair beamed on this timestep (no sunlit emitter). "
                     "Audit deferred." << std::endl;
        return false;
    }
    if (n_outside > 0) {
        std::cerr << "  [beam-gate2] WARNING: " << n_outside << " of " << n_active
                  << " active pairs read a chi outside the [0, " << kChiMax
                  << "] range buildChiTable() clamps to. The percentile bins below are "
                     "saturated for those pairs; the chi table is not what this audit "
                     "assumes it is." << std::endl;
    }
    // Weighted percentile from the cumulative histogram, interpolated within
    // the bin (width 4.883e-4 in chi). Each active pair has weight
    // w = eps_j sigma T_j^4 Fhat_ij, so wsum is 0 only if every sunlit emitter has
    // T = 0 or zero emissivity. That case is reported as such, since a fall
    // through to kChiMax would look like a saturated table.
    const bool have_weight = (wsum > 0.0);
    auto wpct = [&](double f) {
        const double target = f * wsum;
        double acc = 0.0;
        for (int b = 0; b < kNBins; ++b) {
            const double next = acc + hist[b];
            if (next >= target && hist[b] > 0.0) {
                const double frac = (target - acc) / hist[b];
                return (b + std::min(1.0, std::max(0.0, frac))) * bin_w;
            }
            acc = next;
        }
        return kChiMax;
    };
    std::string pct_text;
    if (have_weight) {
        std::ostringstream p;
        p << std::defaultfloat << std::setprecision(6)
          << "p05 " << wpct(0.05) << ", p50 " << wpct(0.50) << ", p95 " << wpct(0.95)
          << "; percentiles from a " << kNBins << "-bin weighted histogram, bin " << bin_w;
        pct_text = p.str();
    } else {
        pct_text = "p05/p50/p95 NOT AVAILABLE -- the total flux weight over the active "
                   "pairs is zero, so there is no distribution to take percentiles of";
    }

    // Energy conservation per emitter, D_j <= F_sky,j
    size_t n_emit = 0, n_violate = 0;
    double worst_ratio = 0.0, maxD = 0.0, sumD = 0.0;
    bool have_fsky = (beam_fsky_.size() == n);
    for (size_t j = 0; j < n; ++j) {
        if (Dj[j] == 0.0) continue;
        ++n_emit;
        maxD = std::max(maxD, Dj[j]);
        sumD += Dj[j];
        if (have_fsky) {
            double fsky = beam_fsky_[j];
            if (fsky <= 1e-12) { ++n_violate; worst_ratio = std::max(worst_ratio, 1e9); continue; }
            double r = Dj[j] / fsky;
            worst_ratio = std::max(worst_ratio, r);
            if (r > 1.0) ++n_violate;
        }
    }

    std::ostringstream os;
    os << std::defaultfloat << std::setprecision(6);
    os << "  [beam-gate2] chi over the pairs that actually beam ("
       << n_active << " of " << beam_pairs_.size() << " pairs, w = "
       << config_.rms_slope_deg << " deg):\n"
       << "  [beam-gate2]   flux-weighted mean chi = " << (have_weight ? wchi / wsum : 1.0)
       << "  (" << pct_text << ")\n"
       << "  [beam-gate2] per-emitter beamed excess D_j = Sum_i F_ji (chi-1), i.e. the "
          "fraction of the wall's OWN eps*sigma*T^4 A_j taken from its sky share:\n"
       << "  [beam-gate2]   " << n_emit << " emitters; mean D_j = "
       << (n_emit ? sumD / static_cast<double>(n_emit) : 0.0) * 100.0
       << " %, max D_j = " << maxD * 100.0 << " % of emitted power";
    std::cout << os.str() << std::endl;
    if (have_fsky) {
        std::ostringstream o2;
        o2 << std::defaultfloat << std::setprecision(6)
           << "  [beam-gate2]   admissibility D_j <= F_sky,j: worst D_j/F_sky,j = "
           << worst_ratio << ", violations = " << n_violate << "/" << n_emit;
        std::cout << o2.str() << std::endl;
        if (n_violate > 0) {
            std::cerr << "  [beam-gate2] WARNING: " << n_violate << " emitter(s) beam MORE toward "
                         "the floor than their entire sky share (D_j > F_sky,j). The Smith "
                         "redistribution is creating energy on those faces. Reduce rms_slope_deg "
                         "or investigate the chi table; do NOT interpret their floor temperatures."
                      << std::endl;
        }
    } else {
        std::cout << "  [beam-gate2]   admissibility D_j <= F_sky,j: NOT CHECKED -- the beam pass "
                     "sourced its view factors from " << beam_vf_source_ << ", which supplies "
                     "receiver rows only, so Sum_i F_ji is unavailable for the emitters."
                  << std::endl;
    }
    return true;
}

void RadiationExchangeManager::configureSolarBeaming() {
    beam_solar_ = false;
    solar_albedo_beam_ = 0.0;
    if (const char* bs = std::getenv("PTM_BEAM_SOLAR")) beam_solar_ = (std::atoi(bs) != 0);
    if (const char* sa = std::getenv("PTM_SOLAR_ALBEDO")) {
        double a = std::atof(sa);
        if (a > 0.0 && a < 1.0) solar_albedo_beam_ = a;
    }
    if (beam_solar_ && solar_albedo_beam_ <= 0.0) solar_albedo_beam_ = 0.12;  // Bond albedo if PTM_SOLAR_ALBEDO is unset
    if (beam_solar_) {
        std::cout << "  [PTM_BEAM_SOLAR] beaming reflected solar (Bond albedo "
                  << solar_albedo_beam_ << ") toward the floor, in addition to thermal IR"
                  << std::endl;
    }
}

void RadiationExchangeManager::addBeamedFlux(const std::vector<double>& temperatures,
                                             const std::vector<double>& solar_flux,
                                             const std::array<double, 3>& sun_dir,
                                             std::vector<double>& flux,
                                             std::vector<double>* band_ir,
                                             std::vector<double>* band_vis) const {
    // Isothermal Smith beaming: each emitting wall has one temperature. The
    // anisothermal sub-facet factor aniso::enhancementBol
    // (radiation/anisothermal_beaming.h) is not used here. Before it is, E_bol
    // must be divided by the closure C(cos_sun) = int chi E_bol cos dOmega / pi,
    // without which energy is not conserved (about 9% excess at grazing Sun),
    // and E must not be weighted again by the (m.s)(m.d) factor already in chi.
    if (beam_pairs_.empty()) return;
    using clk = std::chrono::steady_clock;
    const auto t_enter = clk::now();
    const float sx = static_cast<float>(sun_dir[0]);
    const float sy = static_cast<float>(sun_dir[1]);
    const float sz = static_cast<float>(sun_dir[2]);

    // Terms that depend on the emitter and the step but not on the pair, once
    // per facet. This must come before the energy audit, which reads the same
    // records.
    fillEmitSteps(temperatures, solar_flux, sun_dir);

    // Energy audit, once per run, on the first step with a sunlit emitter.
    // Timed separately from the per-step pass.
    double audit_s = 0.0;
    if (!beam_audit_done_) {
        // auditBeamEnergy() returns false on a step without a sunlit emitter,
        // so the audit is tried again on the next step
        const auto ta = clk::now();
        beam_audit_done_ = auditBeamEnergy(sun_dir);
        audit_s = std::chrono::duration<double>(clk::now() - ta).count();
        beam_audit_s_ += audit_s;
    }

    // The beamed change is part of the flux the thermal boundary condition
    // receives, so it is added to the band split too, and the two bands keep
    // summing to the total. The receivers' flux before beaming is saved here, and
    // the change is taken from the total after the non-negativity clamp below,
    // so the bands include the clamp.
    const bool track_bands = (band_ir != nullptr && band_ir->size() == flux.size());
    if (band_ir && !track_bands && !beam_band_gap_warned_) {
        beam_band_gap_warned_ = true;
        std::cerr << "  [beaming] WARNING (BEAM-05): asked to book the beamed delta into the "
                     "per-band absorbed flux, but the IR band array is " << band_ir->size()
                  << " long against a " << flux.size() << "-face total. The bands for this "
                     "step will NOT sum to the total; do not read them as a decomposition."
                  << std::endl;
    }
    std::vector<double> pre;                 // receivers' flux before this pass
    std::vector<double> dvis;                // reflected-solar part of the delta only
    if (track_bands) {
        pre.resize(beam_receivers_.size());
        for (size_t k = 0; k < beam_receivers_.size(); ++k) {
            pre[k] = flux[beam_receivers_[k]];
        }
        // Only PTM_BEAM_SOLAR adds to the visible band. The default IR-only
        // pass needs no second accumulator.
        if (beam_solar_ && band_vis && band_vis->size() == flux.size()) {
            dvis.assign(flux.size(), 0.0);
        }
    }
    const bool split_solar = !dvis.empty();

    // Beamed correction at receiver i:
    //     sum_j eps_i (E_j + S_j) Fhat_ij (chi_ij - 1),
    // with E_j = eps_j sigma T_j^4 and S_j the optional scattered-sunlight term.
    // Pairs are stored by receiver, so each receiver's row is summed in a
    // register seeded with flux[i] and stored once, with no atomic add per pair.
    // Under -ffast-math the compiler may split this sum into partial sums, so a
    // compiler or flag change can alter the last bits of the beamed flux.
    // With PTM_BEAM_SOLAR (off by default) the sunlight A Q scattered by a
    // sunlit wall gets the same chi as its IR emission, since it leaves the same
    // facets, and is absorbed at the floor with eps_i as in the gray radiosity.
    const size_t nrow = beam_row_face_.size();
    #pragma omp parallel for schedule(guided)
    for (long r = 0; r < static_cast<long>(nrow); ++r) {
        const int i = beam_row_face_[r];
        const double eps_i = emissivity_[i];
        double acc = flux[i];
        double acc_vis = split_solar ? dvis[i] : 0.0;
        for (size_t k = beam_row_off_[r]; k < beam_row_off_[r + 1]; ++k) {
            const BeamPair& bp = beam_pairs_[k];
            const BeamEmitStep& e = beam_emit_[bp.j];
            if (!e.ax.active) continue;   // emitter faces away from the Sun this step (cos_sun <= 0)
            double cos_psi = static_cast<double>(bp.dir_ji[0] * sx + bp.dir_ji[1] * sy
                                                 + bp.dir_ji[2] * sz);
            double chi = smith::evalChiAxis(chi_table_, chi_ns_, chi_ne_, chi_npsi_,
                                            e.ax, e.cos_sun,
                                            static_cast<double>(bp.cos_e), cos_psi);
            double delta = chi - 1.0;
            if (delta == 0.0) continue;
            acc += eps_i * (e.Ej + e.Sj) * static_cast<double>(bp.Fhat_ij) * delta;
            if (split_solar) {
                // The scattered-sunlight part of the same change, for the visible band
                acc_vis += eps_i * e.Sj * static_cast<double>(bp.Fhat_ij) * delta;
            }
        }
        flux[i] = acc;
        if (split_solar) dvis[i] = acc_vis;
    }

    // Absorbed indirect flux is kept non-negative on the receivers, the only
    // facets this pass changes
    size_t n_clamped = 0;
    for (size_t k = 0; k < beam_receivers_.size(); ++k) {
        const int i = beam_receivers_[k];
        const double raw = flux[i];
        if (raw < 0.0) {
            flux[i] = 0.0;
            ++n_clamped;
            // The total is 0, and both bands must stay >= 0, so both are set to 0
            if (track_bands) {
                (*band_ir)[i] = 0.0;
                if (band_vis && band_vis->size() == flux.size()) (*band_vis)[i] = 0.0;
            }
            continue;
        }
        if (!track_bands) continue;
        // On the other receivers the change to the total goes to the band it
        // came from, so band_ir + band_vis changes by the same amount
        const double d_app = raw - pre[k];
        if (d_app == 0.0) continue;
        const double d_vis = split_solar ? dvis[i] : 0.0;
        (*band_ir)[i] += d_app - d_vis;
        if (split_solar) (*band_vis)[i] += d_vis;
    }
    if (n_clamped && !beam_clamp_warned_) {
        beam_clamp_warned_ = true;
        std::cerr << "  [beaming] NOTE: the non-negativity clamp fired on " << n_clamped
                  << " of " << beam_receivers_.size() << " receiver(s) this timestep -- the "
                     "beamed correction drove their absorbed indirect flux below zero. Those "
                     "faces are set to 0 in the total AND in both bands (an absorbed flux "
                     "cannot be negative), so the split stays closed. Reported once per run."
                  << std::endl;
    }

    // Time of this call, less the audit
    beam_flux_s_ += std::chrono::duration<double>(clk::now() - t_enter).count() - audit_s;
    ++beam_flux_calls_;
}

void RadiationExchangeManager::setEmissivity(double emissivity) {
    std::fill(emissivity_.begin(), emissivity_.end(), emissivity);
}

void RadiationExchangeManager::setEmissivity(const std::vector<double>& emissivity) {
    emissivity_ = emissivity;
}

const std::vector<double>& RadiationExchangeManager::operativeEmissivity() const {
    // The solver's copy, which PTM_RAD_EMISSIVITY may have changed
    static const std::vector<double> kEmpty;
    if (solver_) return solver_->operativeEmissivity();
    return emissivity_.empty() ? kEmpty : emissivity_;
}

void RadiationExchangeManager::setConfig(const RadiationConfig& config) {
    config_ = config;
    if (solver_) {
        solver_->setConfig(config_);
    }
}

SpectralRadiusEstimate RadiationExchangeManager::estimateVFSpectralRadius(
        int max_iterations, double rel_tol) const {
    if (!solver_) return SpectralRadiusEstimate{};
    return solver_->estimateSpectralRadius(max_iterations, rel_tol);
}

bool RadiationExchangeManager::loadViewFactors(const std::string& filename) {
    // File format from the leading uint32
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        if (config_.verbose) {
            std::cout << "View factor file not found: " << filename << std::endl;
        }
        return false;
    }

    uint32_t magic = 0;
    file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    file.close();

    bool success = false;

    // H-matrix format: magic = 0x484D4154 ("HMAT")
    // Sparse format: magic = 0x5646464D ("VFFM")
    if (magic == 0x484D4154) {
        // H-matrix. Memory-mapped loading is off in practice: the threshold of
        // 10^9 facets is above any mesh, since the parallel product on a
        // memory-mapped H-matrix crashes in the first radiosity iteration on
        // meshes of more than a million facets. The whole matrix is loaded into
        // RAM, where an H-matrix of 1.6 million facets takes about 2 GB.
        size_t n_faces = mesh_->faces.size();
        const size_t MMAP_THRESHOLD_FACES = 1'000'000'000;  // effectively off

        bool use_mmap = (n_faces >= MMAP_THRESHOLD_FACES);

        if (use_mmap) {
            std::cout << "Large mesh detected (" << n_faces << " faces)" << std::endl;
            std::cout << "  Using memory-mapped H-matrix loading to minimize RAM usage" << std::endl;
        }

        if (config_.verbose) {
            std::cout << "Loading H-matrix view factors from: " << filename
                      << (use_mmap ? " (mmap)" : " (RAM)") << std::endl;
        }

        hmatrix_view_factors_ = std::make_unique<HMatrixViewFactor>();

        if (use_mmap) {
            success = hmatrix_view_factors_->readBinaryMmap(filename);
        } else {
            success = hmatrix_view_factors_->readBinary(filename);
        }

        if (success) {
            using_hmatrix_ = true;
            config_.use_hmatrix = true;  // Ensure config reflects loaded format

            if (config_.verbose) {
                std::cout << "Loaded H-matrix view factors:" << std::endl;
                std::cout << "  Size: " << hmatrix_view_factors_->numRows() << " x "
                          << hmatrix_view_factors_->numCols() << std::endl;
                std::cout << "  Memory: " << hmatrix_view_factors_->memoryBytes() / (1024.0 * 1024.0)
                          << " MB" << (use_mmap ? " (index only, data on disk)" : "") << std::endl;
                if (use_mmap) {
                    std::cout << "  Mode: Memory-mapped (on-demand block access)" << std::endl;
                }
                hmatrix_view_factors_->printStatistics();
            }
        } else {
            hmatrix_view_factors_.reset();
            std::cerr << "Error: Failed to load H-matrix view factors from: " << filename << std::endl;
        }
    } else if (magic == 0x5646464D) {
        // Sparse matrix
        if (config_.verbose) {
            std::cout << "Loading sparse view factors from: " << filename << std::endl;
        }

        success = view_factors_.readBinary(filename);

        if (success) {
            using_hmatrix_ = false;
            config_.use_hmatrix = false;

            if (config_.verbose) {
                std::cout << "Loaded sparse view factors:" << std::endl;
                std::cout << "  Size: " << view_factors_.numRows() << " x "
                          << view_factors_.numCols() << std::endl;
                std::cout << "  Non-zeros: " << view_factors_.numNonZeros() << std::endl;
                std::cout << "  Memory: " << view_factors_.memoryUsage() / (1024.0 * 1024.0)
                          << " MB" << std::endl;
            }
        } else {
            std::cerr << "Error: Failed to load sparse view factors from: " << filename << std::endl;
        }
    } else {
        std::cerr << "Error: Unknown view factor file format (magic: 0x"
                  << std::hex << magic << std::dec << ")" << std::endl;
        return false;
    }

    if (success) {
        view_factors_loaded_ = true;

        // A matrix whose size differs from the mesh is discarded
        size_t n_faces = mesh_->faces.size();
        size_t matrix_size = using_hmatrix_ ? hmatrix_view_factors_->numRows() : view_factors_.numRows();

        if (matrix_size != n_faces) {
            std::cerr << "Warning: View factor matrix size (" << matrix_size
                      << ") does not match mesh face count (" << n_faces << ")" << std::endl;
            std::cerr << "  View factors will be recomputed." << std::endl;
            view_factors_loaded_ = false;
            hmatrix_view_factors_.reset();
            return false;
        }
    }

    return success;
}

} // namespace radiation
