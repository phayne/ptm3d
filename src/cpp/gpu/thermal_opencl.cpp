/**
 * @file thermal_opencl.cpp
 * @brief OpenCL thermal solver: embedded kernel text, launch control and host
 *        checks.
 *
 * The persistent kernel integrates one facet column per work item over many
 * output steps. The host splits a session into launches short enough for the
 * GPU watchdog, carries the state between launches in device buffers, and
 * checks the build options, the column height and the kernel constants before
 * any run.
 */

#ifdef PTM_GPU_OPENCL

// The non-throwing CL_CHECK, which only logs. Must precede the includes. An
// exception that crosses a shared library boundary in an optimized macOS build
// can end the process with SIGILL.
#define PTM_OPENCL_NO_THROW

#include "thermal_opencl.h"
#include "machine_profile.h"   // per-host launch ceiling
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <atomic>
#include <stdexcept>
#include <string>
#include <vector>
#include <mutex>
#include <set>
#include <utility>
#include <limits>

namespace gpu {
namespace opencl {

// Launch splitting. The persistent kernel loops over its output steps inside
// one clEnqueueNDRangeKernel. On macOS with AMD GPUs a command buffer that runs
// too long is killed by the driver watchdog (gpusKillClientExt). A session of
// N output steps is therefore split into launches of at most
// max_timesteps_per_dispatch steps with a clFinish between them. The column
// state stays in buf_T_, and the t_offset argument makes each launch read flux
// and write frames at the session's step index. The same steps run in the same
// order, so the split changes no computed value.

// Argument indices of the persistent kernel, shared by both persistent entry
// points. New arguments are appended at the end so that these stay valid.
static constexpr int kArgNTimesteps = 20;  // int n_timesteps
static constexpr int kArgTOffset    = 25;  // int t_offset
static constexpr int kArgDoDepthAccum = 36;  // int do_depth_accum
static constexpr int kArgDepthFirst   = 30;  // first depth-map arg (depth_sum)
// Flux interpolation within an output step, after the depth-map args
static constexpr int kArgNSession = 39;  // int n_session
static constexpr int kArgFluxNext = 40;  // __global const float* flux_next
static constexpr int kArgFluxMode = 41;  // int flux_mode

static std::atomic<bool> g_flux_interpolate{true};
void setFluxInterpolation(bool interpolate) { g_flux_interpolate.store(interpolate); }
bool fluxInterpolation() { return g_flux_interpolate.load(); }

// Args after flux_mode: the substep-cap flag buffer and the midpoint step's
// (passes, n_sub). Both persistent entry points set all three.
static constexpr int kArgSubstepCapHit  = 42;  // __global int* substep_cap_hit
static constexpr int kArgMidpointPasses = 43;  // int midpoint_passes
static constexpr int kArgMidpointNSub   = 44;  // int midpoint_n_sub

// thermal.column_step: midpoint. -1 (the default) builds the legacy program,
// which ignores the two midpoint args. Set before any solver builds its program.
static std::atomic<int> g_midpoint_passes{-1};
static std::atomic<double> g_midpoint_planet_day_s{0.0};
void setColumnStepMidpoint(int passes, double planet_day_s) {
    g_midpoint_passes.store(passes);
    g_midpoint_planet_day_s.store(planet_day_s);
}
int columnStepMidpointPasses() { return g_midpoint_passes.load(); }

// thermal.gpu_column_precision: compensated. false builds the float32 column,
// with no T_lo argument or buffer.
static std::atomic<bool> g_column_compensated{false};
void setColumnCompensated(bool on) { g_column_compensated.store(on); }
bool columnCompensated() { return g_column_compensated.load(); }
// Arg 45 exists only in the compensated program, after the midpoint pair.
static constexpr int kArgTLo = 45;  // __global float* T_lo_global

namespace {
/// Run-wide count of solves in which the substep floor max(1 s, dt_out/200)
/// bound on some face. The first binding is reported at once, so a run that
/// fails later has still said it. Later ones feed one summary line at exit.
struct SubstepCapLedger {
    std::mutex mu;
    long long solves = 0, solves_bound = 0, face_sessions_bound = 0;
    long long worst_faces = 0, worst_of = 0;
    double worst_dt = 0.0;
    bool announced = false;
    ~SubstepCapLedger() {
        if (solves_bound == 0) return;
        std::cerr << "[GPU Thermal] watchdog-cap SUMMARY: the legacy substep floor max(1 s, dt_out/200) bound in "
                  << solves_bound << " of " << solves << " GPU thermal solves (" << face_sessions_bound
                  << " face-sessions in all; worst " << worst_faces << " / " << worst_of
                  << " faces at dt_out = " << worst_dt << " s). Those columns ran a longer substep than "
                     "Fo < 0.49 asks for.\n";
    }
};
SubstepCapLedger g_cap_ledger;
}  // namespace

// Substep cap per output step, equal to the kernel's N_SUBSTEPS_MAX: the legacy
// step's substep is at least dt_out/200. The midpoint count is held to it too.
static constexpr int kGpuSubstepsMax = 200;
// The CPU midpoint rule's constants, kMidpointStepsPerDay and
// kMidpointMinSubsteps in ptm_thermal_sim.cpp. Change both together. Both paths
// print the substep count.
static constexpr double kMidpointStepsPerDayGpu = 1024.0;
static constexpr int    kMidpointMinSubstepsGpu = 8;
// Longest midpoint substep accepted when the cap shortens the rule's count,
// as P/768. In a substep convergence test the largest error of the midpoint
// step falls as the square of the substep and, extrapolated, reaches 0.5 K near
// P/777. The error at a given substep depends on the body and the forcing.
// The cap binds above
// dt_out = 200 P/1024 = 0.195 P, and the step is refused above
// dt_out = 200 P/768 = 0.26 P.
static constexpr double kMidpointCapMaxDtDivGpu = 768.0;

namespace {
/**
 * @brief dt_out / (P/1024) with the floating-point evaluation order fixed.
 *
 * The default build uses -ffast-math, under which a reassociated or
 * reciprocal-multiplied quotient can change the last bit and move ceil() by one
 * at an integer ratio. The CPU evaluates the same quotient in another file, so
 * agreement at such a ratio is not guaranteed. setColumnStepArgs() warns when
 * the ratio lies within a relative 1e-6 of an integer.
 *
 * @param dt_out     Output step [s]
 * @param planet_day Solar day P [s]
 * @return The ratio dt_out / (P/1024), evaluated in float64 with contraction,
 *         reassociation and reciprocal multiplication off.
 */
double midpointSubstepRatio(double dt_out, double planet_day) {
#pragma clang fp contract(off) reassociate(off) reciprocal(off)
    volatile double target = planet_day / kMidpointStepsPerDayGpu;
    volatile double r = dt_out / target;
    return r;
}
}  // namespace

bool midpointGpuSubsteps(double dt_out, double planet_day, int* n_rule_out, int* n_sub_out,
                         std::string* why) {
    if (!(planet_day > 0.0) || !(dt_out > 0.0)) {
        if (why) {
            std::ostringstream o;
            o << "the midpoint substep rule needs P > 0 and dt_out > 0 (P = " << planet_day
              << " s, dt_out = " << dt_out << " s)";
            *why = o.str();
        }
        return false;
    }
    const double r = midpointSubstepRatio(dt_out, planet_day);
    const int n_rule = std::max(kMidpointMinSubstepsGpu, static_cast<int>(std::ceil(r)));
    const int n_sub = std::min(n_rule, kGpuSubstepsMax);
    if (n_rule_out) *n_rule_out = n_rule;
    if (n_sub_out) *n_sub_out = n_sub;
    const double dt_sub = dt_out / n_sub;
    if (n_sub < n_rule && !(dt_sub <= planet_day / kMidpointCapMaxDtDivGpu)) {
        if (why) {
            std::ostringstream o;
            o << "the GPU watchdog cap (" << kGpuSubstepsMax << " substeps per output step) would make the "
                 "midpoint substep " << dt_sub << " s = P/" << planet_day / dt_sub << ", longer than P/"
              << static_cast<int>(kMidpointCapMaxDtDivGpu) << " = " << planet_day / kMidpointCapMaxDtDivGpu
              << " s, above which the largest error of the midpoint step can exceed 0.5 K. "
                 "The cap binds above dt_out = 0.195 P and is refused above 0.26 P (dt_out = " << dt_out
              << " s = " << dt_out / planet_day << " P here). Use a shorter output cadence, or the CPU path";
            *why = o.str();
        }
        return false;
    }
    return true;
}

namespace {

/**
 * @brief Device buffers and arguments of the optional depth-map accumulator.
 *
 * Both persistent entry points use it. Kernel arguments persist on the kernel
 * object, so an entry point that left the nine depth args unset would run with
 * the previous call's released buffers. Both therefore set all nine on every
 * call, with 4-byte placeholder buffers when the accumulator is off.
 */
struct DepthKernelArgs {
    cl_mem buf_sum = nullptr, buf_max = nullptr, buf_min = nullptr;
    cl_mem buf_j   = nullptr, buf_w   = nullptr;
    int n_depths = 0;
    int do_accum = 0;
    int start = 0, end = 0;
    const ThermalOpenCLSolver::DepthAccumIO* io = nullptr;

    // Create the buffers for this call. Returns CL_SUCCESS or the first error.
    cl_int create(cl_context ctx,
                  const ThermalOpenCLSolver::DepthAccumIO* depth,
                  std::size_t n_faces_active, int n_timesteps) {
        cl_int err = CL_SUCCESS;
        const bool on = (depth != nullptr && depth->valid() && n_faces_active > 0);
        io = on ? depth : nullptr;
        n_depths = on ? static_cast<int>(depth->n_depths()) : 0;
        do_accum = on ? 1 : 0;
        start = 0;
        end   = 0;

        // A 4-byte placeholder in every slot when off, as for the ice-stability
        // accumulator, so the argument list is the same either way.
        float  fdummy = 0.0f;
        int    idummy = 0;
        if (!on) {
            buf_sum = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                     sizeof(float), &fdummy, &err);
            if (err != CL_SUCCESS) return err;
            buf_max = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                     sizeof(float), &fdummy, &err);
            if (err != CL_SUCCESS) return err;
            buf_min = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                     sizeof(float), &fdummy, &err);
            if (err != CL_SUCCESS) return err;
            buf_j = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                   sizeof(int), &idummy, &err);
            if (err != CL_SUCCESS) return err;
            buf_w = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                   sizeof(float), &fdummy, &err);
            return err;
        }

        const std::size_t need =
            static_cast<std::size_t>(n_depths) * n_faces_active;
        // A buffer of the wrong size would be written out of bounds on the
        // device, so it is resized and re-seeded here.
        if (depth->sum->size()  != need) depth->sum->assign(need, 0.0f);
        // Finite seeds, not infinities: -cl-fast-relaxed-math implies
        // -cl-finite-math-only, so the compiler may assume no operand of fmax or
        // fmin is infinite, and OpenCL has no option to undo that. The same
        // seeds as thermal::depthmap::Accumulator::allocate.
        if (depth->vmax->size() != need)
            depth->vmax->assign(need, -std::numeric_limits<float>::max());
        if (depth->vmin->size() != need)
            depth->vmin->assign(need,  std::numeric_limits<float>::max());

        buf_sum = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                 need * sizeof(float), depth->sum->data(), &err);
        if (err != CL_SUCCESS) return err;
        buf_max = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                 need * sizeof(float), depth->vmax->data(), &err);
        if (err != CL_SUCCESS) return err;
        buf_min = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                 need * sizeof(float), depth->vmin->data(), &err);
        if (err != CL_SUCCESS) return err;
        buf_j = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               depth->node_j->size() * sizeof(int),
                               const_cast<int*>(depth->node_j->data()), &err);
        if (err != CL_SUCCESS) return err;
        buf_w = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               depth->weight->size() * sizeof(float),
                               const_cast<float*>(depth->weight->data()), &err);
        if (err != CL_SUCCESS) return err;

        start = (depth->accum_start < 0) ? 0 : depth->accum_start;
        end   = (depth->accum_end   < 0) ? n_timesteps : depth->accum_end;
        return CL_SUCCESS;
    }

    // Set all nine args from index arg. Writes the next free index to next_arg.
    cl_int setArgs(cl_kernel k, int arg, int* next_arg) {
        cl_int e;
        if ((e = clSetKernelArg(k, arg++, sizeof(cl_mem), &buf_sum))  != CL_SUCCESS) return e;
        if ((e = clSetKernelArg(k, arg++, sizeof(cl_mem), &buf_max))  != CL_SUCCESS) return e;
        if ((e = clSetKernelArg(k, arg++, sizeof(cl_mem), &buf_min))  != CL_SUCCESS) return e;
        if ((e = clSetKernelArg(k, arg++, sizeof(cl_mem), &buf_j))    != CL_SUCCESS) return e;
        if ((e = clSetKernelArg(k, arg++, sizeof(cl_mem), &buf_w))    != CL_SUCCESS) return e;
        if ((e = clSetKernelArg(k, arg++, sizeof(int),    &n_depths)) != CL_SUCCESS) return e;
        if ((e = clSetKernelArg(k, arg++, sizeof(int),    &do_accum)) != CL_SUCCESS) return e;
        if ((e = clSetKernelArg(k, arg++, sizeof(int),    &start))    != CL_SUCCESS) return e;
        if ((e = clSetKernelArg(k, arg++, sizeof(int),    &end))      != CL_SUCCESS) return e;
        if (next_arg) *next_arg = arg;
        return CL_SUCCESS;
    }

    // Read the three accumulators back. A failure is printed and flagged in
    // readback_failed, since the host buffers would keep their seeds.
    bool readback(cl_command_queue q) {
        if (!io) return true;
        const std::size_t bytes = io->sum->size() * sizeof(float);
        struct { cl_mem b; void* h; const char* name; } xs[3] = {
            { buf_sum, io->sum->data(),  "depth_sum"  },
            { buf_max, io->vmax->data(), "depth_max"  },
            { buf_min, io->vmin->data(), "depth_min"  },
        };
        for (const auto& x : xs) {
            cl_int e = clEnqueueReadBuffer(q, x.b, CL_TRUE, 0, bytes, x.h,
                                           0, nullptr, nullptr);
            if (e != CL_SUCCESS) {
                std::cerr << "[GPU Thermal] FAILED to read " << x.name << ": "
                          << clErrorString(e) << "\n";
                if (io->readback_failed) *io->readback_failed = true;
                return false;
            }
        }
        return true;
    }

    void release() {
        for (cl_mem* b : { &buf_sum, &buf_max, &buf_min, &buf_j, &buf_w }) {
            if (*b) { clReleaseMemObject(*b); *b = nullptr; }
        }
    }
};

}  // namespace

// Launch ceiling set by the in-run calibration (ensureGpuCalibrated in
// ptm_thermal_sim.cpp), -1 when unset. Atomic: written by the calibration and
// read by the solver threads.
static std::atomic<int> g_dispatch_ceiling_override{-1};

void setDispatchCeilingOverride(int max_timesteps_per_dispatch) {
    // A ceiling set in the environment takes precedence.
    if (const char* e = std::getenv("PTM_MAX_TIMESTEPS_PER_DISPATCH")) {
        if (e[0] != '\0') return;
    }
    g_dispatch_ceiling_override.store(
        max_timesteps_per_dispatch > 0 ? max_timesteps_per_dispatch : -1,
        std::memory_order_relaxed);
}

/**
 * @brief Largest number of output steps per launch of the persistent kernel.
 *
 * The in-run calibration's value if one is set, otherwise the first of
 * PTM_MAX_TIMESTEPS_PER_DISPATCH (if a positive integer), the machine profile,
 * and the conservative default. That choice is made once and printed. The
 * calibration cannot set a value while the environment variable is set.
 *
 * @return Output steps per launch, >= 1.
 */
static int gpuMaxTimestepsPerDispatch() {
    // ensureGpuCalibrated reports the calibrated value itself.
    int ov = g_dispatch_ceiling_override.load(std::memory_order_relaxed);
    if (ov > 0) return ov;
    static int cached = []() -> int {
        if (const char* e = std::getenv("PTM_MAX_TIMESTEPS_PER_DISPATCH")) {
            try {
                int v = std::stoi(e);
                if (v > 0) {
                    std::cerr << "[GPU Thermal] dispatch self-chunk ceiling: " << v
                              << " timesteps/launch (from "
                                 "PTM_MAX_TIMESTEPS_PER_DISPATCH)\n";
                    return v;
                }
            } catch (...) {}
        }
        gpu::MachineProfile p = gpu::loadMachineProfileOrDefault();
        std::cerr << "[GPU Thermal] dispatch self-chunk ceiling: "
                  << p.max_timesteps_per_dispatch << " timesteps/launch ("
                  << (p.valid ? "from host profile" : "conservative default")
                  << ")\n";
        return p.max_timesteps_per_dispatch;
    }();
    return cached;
}

/**
 * @brief Launch the persistent kernel over output steps [0, n_timesteps) of a
 *        session, split into launches with a clFinish after each.
 *
 * The caller sets every kernel argument except n_timesteps and t_offset, which
 * are set here for each launch. The accumulator windows are in session step
 * indices and need no change. max_ts is an upper bound only. The ceiling comes
 * from a probe on a cold uniform column, and a production column can cost more
 * per step, since its substep count and its surface Newton steps depend on its
 * temperatures. So the first launch uses at most the conservative default, every launch is
 * timed, and the next one is sized to the time budget from the observed cost
 * per step, growing by at most a factor of two. The kernel carries the state in
 * buf_T_ and indexes flux and frames by t_offset, so the launch sizes change no
 * computed value. A non-empty PTM_MAX_TIMESTEPS_PER_DISPATCH fixes every launch
 * at max_ts.
 *
 * @param kernel      Persistent kernel with its other arguments set
 * @param queue       Command queue of the solver
 * @param n_timesteps Output steps in the session
 * @param max_ts      Largest number of output steps per launch
 * @param global_size Global work size, the active faces rounded up to a multiple
 *                    of local_size
 * @param local_size  Work-group size
 * @return CL_SUCCESS or the first failing enqueue or finish error.
 */
static cl_int enqueuePersistentSelfChunked(cl_kernel kernel,
                                           cl_command_queue queue,
                                           int n_timesteps, int max_ts,
                                           size_t global_size, size_t local_size) {
    if (max_ts < 1) max_ts = 1;
    // PTM_LOG_SUBDISPATCH prints the duration of every launch.
    static const bool log_sub = (std::getenv("PTM_LOG_SUBDISPATCH") != nullptr);
    // A ceiling set in the environment gives fixed-size launches.
    static const bool operator_pinned = []() -> bool {
        const char* e = std::getenv("PTM_MAX_TIMESTEPS_PER_DISPATCH");
        return e != nullptr && e[0] != '\0';
    }();

    const double budget_s = gpu::dispatchTargetSeconds();
    // The first launch of a session uses at most the conservative default, since this
    // grid's cost per step is not known yet. Later launches are sized from the
    // timed ones.
    int cur = max_ts;
    if (!operator_pinned) {
        const int seed =
            gpu::MachineProfile::conservativeDefault().max_timesteps_per_dispatch;
        if (seed > 0 && seed < cur) cur = seed;
    }

    cl_int err = CL_SUCCESS;
    int g0 = 0;
    int index = 0;
    for (; g0 < n_timesteps; ++index) {
        int sub_n = n_timesteps - g0;
        if (sub_n > cur) sub_n = cur;
        err = clSetKernelArg(kernel, kArgNTimesteps, sizeof(int), &sub_n);
        if (err != CL_SUCCESS) return err;
        err = clSetKernelArg(kernel, kArgTOffset, sizeof(int), &g0);
        if (err != CL_SUCCESS) return err;
        auto t0 = std::chrono::high_resolution_clock::now();
        err = clEnqueueNDRangeKernel(queue, kernel, 1, nullptr,
                                     &global_size, &local_size, 0, nullptr, nullptr);
        if (err != CL_SUCCESS) return err;
        // Finish each launch before the next, so that no command buffer
        // exceeds the watchdog limit. No computed value depends on it.
        err = clFinish(queue);
        if (err != CL_SUCCESS) return err;
        auto t1 = std::chrono::high_resolution_clock::now();
        const double elapsed_s =
            std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();
        if (log_sub) {
            std::cerr << "[GPU Thermal][subdispatch] " << (index + 1)
                      << " steps [" << g0 << "," << (g0 + sub_n) << ") in "
                      << (elapsed_s * 1000.0) << " ms\n";
        }
        g0 += sub_n;

        if (operator_pinned || g0 >= n_timesteps) continue;
        // Size the next launch from the cost per step of this one.
        const double per_step_s = elapsed_s / static_cast<double>(sub_n);
        int target = max_ts;
        if (per_step_s > 0.0) {
            long t = static_cast<long>(gpu::kDispatchSizingHeadroom * budget_s / per_step_s);
            if (t < 1) t = 1;
            if (t > max_ts) t = max_ts;
            target = static_cast<int>(t);
        }
        int next = target;
        if (next > cur * 2) next = cur * 2;   // grow at most 2x per launch
        if (next < 1) next = 1;
        if (next < cur) {
            // Report the first shrink in the process: the calibrated ceiling was
            // too large for this solve.
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::cerr << "[GPU Thermal] dispatch took " << elapsed_s
                          << " s (" << (per_step_s * 1000.0) << " ms/step over "
                          << sub_n << " steps), above the " << budget_s
                          << " s watchdog budget; shrinking the self-chunk size "
                          << cur << " -> " << next
                          << " timesteps/dispatch for the rest of this run. The "
                             "calibrated ceiling (" << max_ts
                          << ") came from a probe on a cold uniform column, "
                             "which costs less per step than this solve.\n";
            }
        }
        cur = next;
    }
    return err;
}

// The authoritative kernel text. thermal_kernels.cl is regenerated from this
// string by scripts/sync_cl_from_embedded.py, and its --check mode keeps the
// two equal.
std::string getEmbeddedKernelSource() {
    return R"CL_SOURCE(
// OpenCL C kernels of the GPU thermal solver. One work item integrates one facet
// column in float32. Node values are stored layer-major, value[layer * n_faces +
// face], with layer 0 the surface. thermal_kernels.cl is a generated copy of
// this text.
//
// MAX_LAYERS sizes the private column arrays. The host reads its value from this
// text, and a column kernel launched with n_layers > MAX_LAYERS returns without
// integrating.
#define MAX_LAYERS 64

// Stefan-Boltzmann constant [W m^-2 K^-4]. The host compares this literal with
// ptm::kStefanBoltzmann when it builds the program. No kernel uses SIGMA. The
// kernels take sigma as an argument.
#ifndef SIGMA
#define SIGMA 5.670374419e-8f
#endif

// Regolith conductivity laws [W m^-1 K^-1], selected by cond_model:
//   0  Hayne et al. (2017, Eq. A4): k = kc (1 + R350 T^3), the default
//   1  Martinez and Siegler (2021, JGR Planets 126, e2021JE006829, Eq. 10):
//      k = (A1 rho - A2) k_am(T) + (B1 rho - B2) T^3, with the amorphous
//      endmember k_am(T) = Ac + Bc/T^4 + Cc/T^3 + Dc/T^2 + Ec/T
//      + Fc T + Gc T^2 + Hc T^3 + Ic T^4 (Eq. 9)
// Eq. 9 diverges as T -> 0, so it is evaluated at T >= 2.7 K, the solver's lower
// bound on node temperature (ABSOLUTE_ZERO_K).
// @note Same laws and coefficients as thermal/conductivity_model.h, in float32.
//       Change both together.
#define PTM_MARTINEZ_TMIN 2.7f

/**
 * @brief Martinez and Siegler (2021) Eq. 9, k_am(t), without the lower clamp.
 * @param t  Temperature [K], >= PTM_MARTINEZ_TMIN
 * @return k_am [W m^-1 K^-1]
 */
inline float martinez_kam_at_or_above(float t) {
    float it = 1.0f / t;
    float it2 = it * it;
    float it3 = it2 * it;
    float it4 = it2 * it2;
    float t2 = t * t;
    float t3 = t2 * t;
    float t4 = t2 * t2;
    return -0.203297f
         + (-11.472f)     * it4
         + ( 22.5793f)    * it3
         + (-14.3084f)    * it2
         + (  3.41742f)   * it
         + (  0.01101f)   * t
         + ( -2.8049e-5f) * t2
         + (  3.35837e-8f)* t3
         + (-1.40021e-11f)* t4;
}

/**
 * @brief Martinez and Siegler (2021) Eq. 10 conductivity.
 * @param T    Temperature [K], clamped below at PTM_MARTINEZ_TMIN
 * @param rho  Bulk density [kg m^-3]
 * @return k [W m^-1 K^-1]
 */
inline float martinez_k(float T, float rho) {
    float t = fmax(T, PTM_MARTINEZ_TMIN);
    float a = 5.0821e-6f  * rho - 5.1e-3f;
    float b = 2.0022e-13f * rho - 1.953e-10f;
    return a * martinez_kam_at_or_above(t) + b * (t * t * t);
}

/**
 * @brief Conductivity of one node under the selected law.
 *
 * The Hayne branch evaluates kc (1 + R350 T^3) with T^3 formed as T * T * T, so
 * changing its operation order can change the last bit of default-law results.
 *
 * @param T           Temperature [K]
 * @param kc          Contact conductivity [W m^-1 K^-1] (Hayne law only)
 * @param rho         Bulk density [kg m^-3] (Martinez law only)
 * @param R350        chi / 350^3 [K^-3] (Hayne law only)
 * @param cond_model  0 = Hayne et al. (2017), 1 = Martinez and Siegler (2021)
 * @return k [W m^-1 K^-1]
 */
inline float compute_k_model(float T, float kc, float rho, float R350, int cond_model) {
    if (cond_model == 1) return martinez_k(T, rho);
    float T3 = T * T * T;
    return kc * (1.0f + R350 * T3);
}

/**
 * @brief Heat capacity polynomial cp(T) (Hayne et al., 2017, Eq. A6).
 *
 * cp = cp0 + c[0] T + c[1] T^2 + ..., evaluated by Horner's rule as
 * cp0 + T (c[0] + T (c[1] + ...)).
 *
 * @param T          Temperature [K]
 * @param cp0        Constant term [J kg^-1 K^-1]
 * @param cp_coeffs  c[j], the coefficient of T^(j+1) [J kg^-1 K^-(j+2)]
 * @param n_coeffs   Number of coefficients, 0 gives cp = cp0
 * @return cp [J kg^-1 K^-1]. Each caller replaces a value <= 0 by
 *         800 J kg^-1 K^-1, without a report.
 */
inline float compute_cp(float T, float cp0, __constant float* cp_coeffs, int n_coeffs) {
    if (n_coeffs == 0) return cp0;
    float result = cp_coeffs[n_coeffs - 1];
    for (int i = n_coeffs - 2; i >= 0; --i) {
        result = result * T + cp_coeffs[i];
    }
    return cp0 + T * result;
}

/**
 * @brief Conductivity, heat capacity and diffusivity of every node.
 *
 * One work item per node. kappa = k / (rho cp). The host creates this kernel
 * but does not launch it.
 *
 * @param T            Temperature [K], n_layers x n_faces, layer-major
 * @param k            Output conductivity [W m^-1 K^-1], same layout
 * @param cp           Output heat capacity [J kg^-1 K^-1], same layout
 * @param kappa        Output diffusivity [m^2 s^-1], same layout
 * @param rho          Bulk density [kg m^-3], same layout
 * @param kc           Contact conductivity [W m^-1 K^-1], same layout
 * @param R350         chi / 350^3 [K^-3]
 * @param cp_coeffs    Heat-capacity polynomial coefficients (compute_cp)
 * @param n_cp_coeffs  Number of cp_coeffs
 * @param cp0          Constant term of cp [J kg^-1 K^-1]
 * @param n_faces      Facet columns, the layer stride
 * @param n_layers     Nodes per column
 * @param cond_model   0 = Hayne et al. (2017), 1 = Martinez and Siegler (2021)
 */
__kernel void materialUpdateKernel(
    __global const float* T,
    __global float* k,
    __global float* cp,
    __global float* kappa,
    __global const float* rho,
    __global const float* kc,
    float R350,
    __constant float* cp_coeffs,
    int n_cp_coeffs,
    float cp0,
    int n_faces,
    int n_layers,
    int cond_model)          // 0 = Hayne 2017 (default), 1 = Martinez 2021
{
    int idx = get_global_id(0);
    int total = n_faces * n_layers;
    if (idx >= total) return;

    float T_val = T[idx];
    float kc_val = kc[idx];
    float rho_val = rho[idx];

    float k_val = compute_k_model(T_val, kc_val, rho_val, R350, cond_model);
    float cp_val = compute_cp(T_val, cp0, cp_coeffs, n_cp_coeffs);
    if (cp_val <= 0.0f) cp_val = 800.0f;

    k[idx] = k_val;
    cp[idx] = cp_val;
    kappa[idx] = k_val / (rho_val * cp_val);
}

/**
 * @brief One time step of dt for every column, as a single tridiagonal solve.
 *
 * Properties are evaluated at the start of the step. The surface node has heat
 * capacity here. Absorbed flux and emission eps sigma T0^4 enter its row
 * explicitly. Its diagonal gains 0.5 rad, with rad = 4 eps sigma T0^3 dz / k0.
 * Interior rows are Crank-Nicolson as in persistentThermalKernel. The
 * bottom row adds 0.5 Fo T_deep and the heat flow Qb to its right-hand side. This
 * discretization differs from persistentThermalKernel, whose surface node is
 * massless and solved by Newton iteration.
 *
 * @note A column in radiative equilibrium does not stay fixed under this
 *       surface row. The diagonal term 0.5 rad has no matching right-hand-side
 *       term and lacks the factor Fo, so with Q = eps sigma T0^4 and T1 = T0 the
 *       step returns T0 / (1 + 0.5 rad). No current executable launches this kernel.
 *
 * @param T_global      Temperature [K], n_layers x n_faces, layer-major, updated
 * @param k_global      Output conductivity at the start of the step [W m^-1 K^-1]
 * @param cp_global     Output heat capacity at the start of the step [J kg^-1 K^-1]
 * @param kappa_global  Output diffusivity at the start of the step [m^2 s^-1]
 * @param rho           Bulk density [kg m^-3], layer-major
 * @param kc            Contact conductivity [W m^-1 K^-1], layer-major
 * @param flux          Absorbed surface flux [W m^-2], per face
 * @param emissivity    Infrared emissivity, per face
 * @param z             Node depths [m], n_layers, shared by every column
 * @param T_deep        Temperature below the last node [K], per face
 * @param Qb            Interior heat flow [W m^-2], per face
 * @param R350          chi / 350^3 [K^-3]
 * @param cp_coeffs     Heat-capacity polynomial coefficients (compute_cp)
 * @param n_cp_coeffs   Number of cp_coeffs
 * @param cp0           Constant term of cp [J kg^-1 K^-1]
 * @param sigma         Stefan-Boltzmann constant [W m^-2 K^-4]
 * @param dt            Time step [s]
 * @param n_faces       Facet columns, the layer stride
 * @param n_layers      Nodes per column, <= MAX_LAYERS
 * @param cond_model    0 = Hayne et al. (2017), 1 = Martinez and Siegler (2021)
 */
__kernel void combinedThermalKernel(
    __global float* T_global,
    __global float* k_global,
    __global float* cp_global,
    __global float* kappa_global,
    __global const float* rho,
    __global const float* kc,
    __global const float* flux,
    __global const float* emissivity,
    __global const float* z,
    __global const float* T_deep,
    __global const float* Qb,
    float R350,
    __constant float* cp_coeffs,
    int n_cp_coeffs,
    float cp0,
    float sigma,
    float dt,
    int n_faces,
    int n_layers,
    int cond_model)          // 0 = Hayne 2017 (default), 1 = Martinez 2021
{
    int face = get_global_id(0);
    if (face >= n_faces) return;
    if (n_layers > MAX_LAYERS) return;

    float T_local[MAX_LAYERS];
    float k_local[MAX_LAYERS];
    float cp_local[MAX_LAYERS];
    float kappa_local[MAX_LAYERS];
    float a[MAX_LAYERS];
    float b[MAX_LAYERS];
    float c[MAX_LAYERS];
    float d[MAX_LAYERS];

    // Properties at the start of the step
    for (int i = 0; i < n_layers; ++i) {
        int idx = i * n_faces + face;
        float T_val = T_global[idx];
        float kc_val = kc[idx];
        float rho_val = rho[idx];

        T_local[i] = T_val;
        k_local[i] = compute_k_model(T_val, kc_val, rho_val, R350, cond_model);
        cp_local[i] = compute_cp(T_val, cp0, cp_coeffs, n_cp_coeffs);
        if (cp_local[i] <= 0.0f) cp_local[i] = 800.0f;
        kappa_local[i] = k_local[i] / (rho_val * cp_local[i]);
    }

    float eps = emissivity[face];
    float Q_surf = flux[face];
    float T_bottom = T_deep[face];
    float Q_bottom = Qb[face];

    // Surface row (see the @note above)
    {
        float dz = z[1] - z[0];
        float dz2 = dz * dz;
        float Fo = kappa_local[0] * dt / dz2;
        float T3 = T_local[0] * T_local[0] * T_local[0];
        float rad = 4.0f * eps * sigma * T3 * dz / k_local[0];

        a[0] = 0.0f;
        b[0] = 1.0f + Fo + 0.5f * rad;
        c[0] = -Fo;

        float Q_rad_old = eps * sigma * T_local[0] * T3;
        float rho_0 = rho[face];
        d[0] = (1.0f - Fo) * T_local[0] + Fo * T_local[1]
             + dt * (Q_surf - Q_rad_old) / (rho_0 * cp_local[0] * dz);
    }

    // Interior Crank-Nicolson rows: the flux divergence of Hayne et al. (2017,
    // Eqs. A16-A17), half at the old and half at the new time. g1 and g2 are the
    // nonuniform-grid weights p and q of Eq. A18. Each link takes k at its
    // shallower node, as in the CPU solvers.
    for (int i = 1; i < n_layers - 1; ++i) {
        float dz_minus = z[i] - z[i - 1];
        float dz_plus = z[i + 1] - z[i];
        float dz_avg = 0.5f * (dz_minus + dz_plus);

        float g1 = 1.0f / (dz_minus * dz_avg);  // coupling to i-1
        float g2 = 1.0f / (dz_plus * dz_avg);   // coupling to i+1

        float alpha = g1 * k_local[i - 1];
        float beta = g2 * k_local[i];
        float inv_rhocp = dt / (rho[i * n_faces + face] * cp_local[i]);

        a[i] = -0.5f * inv_rhocp * alpha;
        b[i] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
        c[i] = -0.5f * inv_rhocp * beta;

        d[i] = T_local[i] + 0.5f * inv_rhocp * (
            alpha * T_local[i - 1]
            - (alpha + beta) * T_local[i]
            + beta * T_local[i + 1]);
    }

    // Bottom row, with T_deep and Qb on the right-hand side
    {
        int i = n_layers - 1;
        int idx = i * n_faces + face;
        float dz = z[i] - z[i - 1];
        float dz2 = dz * dz;
        float Fo = kappa_local[i] * dt / dz2;

        a[i] = -0.5f * Fo;
        b[i] = 1.0f + 0.5f * Fo;
        c[i] = 0.0f;

        d[i] = 0.5f * Fo * T_local[i - 1]
             + (1.0f - 0.5f * Fo) * T_local[i]
             + 0.5f * Fo * T_bottom;

        if (Q_bottom != 0.0f) {
            float rho_n = rho[idx];
            d[i] += dt * Q_bottom / (rho_n * cp_local[i] * dz);
        }
    }

    // Thomas algorithm over the whole column
    for (int i = 1; i < n_layers; ++i) {
        float m = a[i] / b[i - 1];
        b[i] = b[i] - m * c[i - 1];
        d[i] = d[i] - m * d[i - 1];
    }

    T_local[n_layers - 1] = d[n_layers - 1] / b[n_layers - 1];
    for (int i = n_layers - 2; i >= 0; --i) {
        T_local[i] = (d[i] - c[i] * T_local[i + 1]) / b[i];
    }

    for (int i = 0; i < n_layers; ++i) {
        int idx = i * n_faces + face;
        T_global[idx] = T_local[i];
        k_global[idx] = k_local[i];
        cp_global[idx] = cp_local[i];
        kappa_global[idx] = kappa_local[i];
    }
}

/**
 * @brief Solve the surface energy balance for the massless surface node.
 *
 * Newton iteration on f(T) = Qs + k0 (T1 - T)/dz - eps sigma T^4 = 0 (Hayne et
 * al., 2017, Eq. A7, with a two-point difference for the conductive flux). f is
 * decreasing and concave for T > 0, and the seed max(T_eq, T1),
 * T_eq = (Qs/(eps sigma))^(1/4), lies at or above the root, so the iterates
 * fall monotonically to the root. At most 10 steps.
 *
 * @param Q_surf     Absorbed flux [W m^-2], >= 0
 * @param T1         Temperature of the first interior node [K]
 * @param k0         Conductivity at the surface node [W m^-1 K^-1]
 * @param dz         Spacing between the surface and node 1 [m], > 0
 * @param eps        Infrared emissivity
 * @param sigma      Stefan-Boltzmann constant [W m^-2 K^-4]
 * @param f_out      Residual f at the last tested iterate [W m^-2]
 * @param h_rad_out  4 eps sigma T^3 at that iterate [W m^-2 K^-1]
 * @param iter_out   Newton steps taken
 * @return Surface temperature [K].
 * @note Same algorithm and constants as the CPU solveSurfaceBC() in
 *       thermal/thermal_model.h, in float32, except that tol_K is fixed here at
 *       1e-4 K and the PTM_SURFACE_BC_TOLK override does not reach the kernel.
 *       Change both together.
 */
inline float surface_newton(float Q_surf, float T1, float k0, float dz,
                            float eps, float sigma,
                            float* f_out, float* h_rad_out, int* iter_out) {
    // Seed at the upper end of the bracket [min(T_eq, T1), max(T_eq, T1)]. The
    // root lies in it because f(T_eq) = k0 (T1 - T_eq)/dz and
    // f(T1) = eps sigma (T_eq^4 - T1^4) have opposite signs or vanish.
    float T_surf = T1;
    if (Q_surf > 0.0f) {
        float x = Q_surf / (eps * sigma);
        float T_eq = native_sqrt(native_sqrt(x));
        if (T_eq > T_surf) T_surf = T_eq;
    }

    // Exit when |f| <= max(tol_K 4 eps sigma T0^3, 2 |df| FLT_EPSILON T0), with
    // tol_K = 1e-4 K. In float32 the round-off in f near 24 K, divided by
    // 4 eps sigma T0^3, is comparable to tol_K, so the second term accepts a
    // residual at the round-off floor. The caller records the achieved residual
    // in kelvin for every face.
    float f = 0.0f;
    float h_rad = 0.0f;
    int   iter = 0;
    for (; iter < 10; ++iter) {
        float T0 = T_surf;
        float T3 = T0 * T0 * T0;

        f = Q_surf + k0 * (T1 - T0) / dz - eps * sigma * T3 * T0;

        float df = -k0 / dz - 4.0f * eps * sigma * T3;

        if (fabs(df) < 1e-10f) df = -1e-10f;

        h_rad = 4.0f * eps * sigma * T3;

        // Always take at least one Newton step. Testing before the first step
        // would accept any seed within tol_K of the root, and a slowly drifting
        // column with Qb = 0 would stop short by up to tol_K.
        if (iter > 0) {
            float tol_res = 1.0e-4f * h_rad;
            float tol_ulp = 2.0f * fabs(df) * FLT_EPSILON * T0;
            if (fabs(f) <= tol_res || fabs(f) <= tol_ulp) break;
        }

        float dT_nr = f / df;   // full Newton step (no relaxation)

        // Step limits, not bounds on the result. A cooling step of at most
        // 0.5 T0 keeps every iterate positive when round-off or the df floor
        // above corrupts the step on a cold, poorly conducting surface. The
        // warming limit of 4 T0 is never reached, because from the seed above
        // the iterates only fall.
        float cool_cap   = 0.5f * T0;
        float growth_cap = 4.0f * T0;
        if (dT_nr >  cool_cap)   dT_nr =  cool_cap;
        if (dT_nr < -growth_cap) dT_nr = -growth_cap;
        T_surf = T0 - dT_nr;
    }
    *f_out = f;
    *h_rad_out = h_rad;
    *iter_out = iter;
    return T_surf;
}

#ifdef PTM_COLUMN_MIDPOINT
/**
 * @brief Reported surface temperature on the midpoint step.
 *
 * The massless surface is solved with flux Q against node 1, and k0 = k(T0)
 * is iterated to self-consistency. Under the midpoint step the stored layer 0 is
 * the midpoint surface, half a substep away from the reported instant, so k0
 * taken from it would add a first-order error to a second-order step. The
 * iteration stops when T changes by at most 2 FLT_EPSILON T, or after 8 passes.
 * Every solve updates the surface-balance diagnostics of the face.
 *
 * @param Q             Absorbed flux at the reported instant [W m^-2]
 * @param T0_stored     Stored layer 0 [K], the seed for k0
 * @param T1            Node 1 [K]
 * @param kc0           Contact conductivity of the surface node [W m^-1 K^-1]
 * @param rho0          Density of the surface node [kg m^-3]
 * @param R350          chi / 350^3 [K^-3]
 * @param cond_model    0 = Hayne et al. (2017), 1 = Martinez and Siegler (2021)
 * @param dz0           Spacing between the surface and node 1 [m]
 * @param eps           Infrared emissivity
 * @param sigma         Stefan-Boltzmann constant [W m^-2 K^-4]
 * @param surf_resid_K  Per-face maximum residual [K], updated
 * @param surf_iters    Per-face maximum Newton steps, updated
 * @param face          Index of this face
 * @return Surface temperature [K], before the T_geo floor.
 * @note The CPU twin is the output_surface_self_consistent_k0 branch of
 *       thermal::outputSurfaceTempBatch, which stops at |dT| < 1e-9 K in
 *       float64 or after 8 passes. Change both together.
 */
inline float midpoint_frame_surface(float Q, float T0_stored, float T1,
                                    float kc0, float rho0, float R350, int cond_model,
                                    float dz0, float eps, float sigma,
                                    __global float* surf_resid_K,
                                    __global int* surf_iters, int face) {
    float f = 0.0f, h = 0.0f;
    int it = 0;
    float k0 = compute_k_model(T0_stored, kc0, rho0, R350, cond_model);
    float T = surface_newton(Q, T1, k0, dz0, eps, sigma, &f, &h, &it);
    float r = (h > 0.0f) ? fabs(f) / h : fabs(f);
    if (r > surf_resid_K[face]) surf_resid_K[face] = r;
    if (it > surf_iters[face]) surf_iters[face] = it;
    for (int pass = 0; pass < 8; ++pass) {
        k0 = compute_k_model(T, kc0, rho0, R350, cond_model);
        float Ti = surface_newton(Q, T1, k0, dz0, eps, sigma, &f, &h, &it);
        r = (h > 0.0f) ? fabs(f) / h : fabs(f);
        if (r > surf_resid_K[face]) surf_resid_K[face] = r;
        if (it > surf_iters[face]) surf_iters[face] = it;
        const int done = fabs(Ti - T) <= 2.0f * FLT_EPSILON * T;
        T = Ti;
        if (done) break;
    }
    return T;
}
#endif

#ifdef PTM_COLUMN_COMPENSATED
// Compensated column state (thermal.gpu_column_precision: compensated). Deep in
// the column a substep changes T by a few 1e-6 K, below half the float32 spacing
// of a 100-250 K temperature (3.8e-6 K at 64-128 K, 7.6e-6 K at 128-256 K), so a
// plain float32 add loses all or part of the change. This program holds each
// interior and bottom node as T_local + T_lo, a pair of float32 values, forms the
// Crank-Nicolson right-hand side from neighbor differences of both parts, solves
// for the increment and adds it with comp_add. The scheme is unchanged, only the
// rounding of the state. The surface node is solved every substep and carries
// no low part.

/**
 * @brief (*hi, *lo) <- (*hi, *lo) + inc by Fast2Sum (Dekker, 1971).
 *
 * The sum y = inc + *lo is rounded, with an error of at most half an ulp of y.
 * The step from (*hi, y) to the new pair is then exact when |*hi| >= |y|, which
 * holds for a temperature and its per-substep change. The program is built with
 * -cl-fast-relaxed-math, which permits reassociation, and a compiler that folded
 * y - (t - hi) to 0 would reduce this to a plain float32 sum.
 * compensationProbeKernel runs this function when the program is built, and the
 * host stops if the compensation is lost.
 *
 * @param hi   High part [K], updated
 * @param lo   Low part [K], updated
 * @param inc  Increment [K]
 */
inline void comp_add(float* hi, float* lo, float inc) {
    const float y = inc + *lo;
    const float t = *hi + y;
    *lo = y - (t - *hi);
    *hi = t;
}

/**
 * @brief Self-test of comp_add on this device with this program's build options.
 *
 * Adds inc to 150 K n times, compensated and plain. One work item. The host
 * compares out[0] + out[1] with the exact sum.
 *
 * @param out  Output, 3 floats: hi, lo, and the plain float32 sum [K]
 * @param n    Number of additions
 * @param inc  Increment [K]
 */
__kernel void compensationProbeKernel(__global float* out, int n, float inc) {
    if (get_global_id(0) != 0) return;
    float hi = 150.0f, lo = 0.0f, plain = 150.0f;
    for (int i = 0; i < n; ++i) {
        comp_add(&hi, &lo, inc);
        plain = plain + inc;
    }
    out[0] = hi;
    out[1] = lo;
    out[2] = plain;
}
#endif

/**
 * @brief Integrate every facet column over n_timesteps output steps in one launch.
 *
 * Each output step of dt_output is split into n_substeps equal substeps. A
 * substep solves the massless surface node by Newton iteration (Hayne et al.,
 * 2017, Eq. A7), sets the bottom node from the interior heat flow,
 * dT/dz = Qb/k (Eq. A12), and advances nodes 1..N-2 by Crank-Nicolson, the
 * implicit form of Eq. A17. Where Qb > 0, every node is then held at or above
 * T_geo = (Qb/(eps sigma))^(1/4). Frame tg of output_temps is the surface at
 * times[tg], the epoch of frame tg, held by the host. The program is built in
 * three forms: legacy (default), -DPTM_COLUMN_MIDPOINT (implicit-midpoint column
 * step) and -DPTM_COLUMN_COMPENSATED (state held as a float32 pair, with either
 * step).
 *
 * The host may split a session of output steps into several launches. Each
 * launch continues the column in T_global and indexes flux and frames from
 * t_offset, and the substep count is fixed at t_offset = 0, so a split session
 * gives the same result as one launch.
 *
 * Per-face arrays have n_faces entries. Column arrays are n_layers x n_faces,
 * layer-major (index layer * n_faces + face). Frame arrays are n_session x
 * n_faces, frame-major (index tg * n_faces + face).
 *
 * @param T_global           Column temperature [K], read at entry, written at exit
 * @param k_global           Output conductivity of the last substep [W m^-1 K^-1]
 * @param cp_global          Output heat capacity of the last substep [J kg^-1 K^-1]
 * @param kappa_global       Output diffusivity of the last substep [m^2 s^-1]
 * @param rho                Bulk density [kg m^-3], column array
 * @param kc                 Contact conductivity [W m^-1 K^-1], column array
 * @param flux_all           Absorbed surface flux at times[tg] [W m^-2], frame array
 * @param output_temps       Output surface temperature at times[tg] [K], frame array
 * @param emissivity         Infrared emissivity, per face
 * @param z                  Node depths [m], n_layers, shared by every column
 * @param T_deep             Not read by this kernel
 * @param Qb                 Interior heat flow [W m^-2], per face
 * @param R350               chi / 350^3 [K^-3]
 * @param cp_coeffs          Heat-capacity polynomial coefficients (compute_cp)
 * @param n_cp_coeffs        Number of cp_coeffs
 * @param cp0                Constant term of cp [J kg^-1 K^-1]
 * @param sigma              Stefan-Boltzmann constant [W m^-2 K^-4]
 * @param dt_output          Output step [s]
 * @param n_faces            Facet columns, the stride of every array
 * @param n_layers           Nodes per column, <= MAX_LAYERS
 * @param n_timesteps        Output steps integrated by this launch
 * @param avg_E_accum        Sum over output steps of the sublimation rate E per
 *                           node [molecules m^-2 s^-1] for the ice-stability
 *                           depth (Schorghofer and Taylor, 2007), column array
 * @param do_accumulate      Nonzero to add to avg_E_accum
 * @param accum_start        First global output step added to avg_E_accum
 * @param accum_end          One past the last
 * @param t_offset           Global index of this launch's first output step
 * @param n_substeps_frozen  Substep count per face, written at t_offset = 0 and
 *                           read by the later launches of the session
 * @param cond_model         0 = Hayne et al. (2017), 1 = Martinez and Siegler (2021)
 * @param surf_resid_K       Per-face maximum surface-balance residual
 *                           |f| / (4 eps sigma T^3) [K], updated
 * @param surf_iters         Per-face maximum Newton steps, updated
 * @param depth_sum          Sum of T at each map depth [K], n_depths x n_faces,
 *                           depth-major, added to
 * @param depth_max          Maximum of T at each map depth [K], same layout
 * @param depth_min          Minimum of T at each map depth [K], same layout
 * @param depth_j            Shallower bracketing node of each map depth, n_depths
 * @param depth_w            Weight on node depth_j + 1, n_depths, in [0, 1]
 * @param n_depths           Number of map depths
 * @param do_depth_accum     Nonzero to add frames to the depth maps
 * @param depth_accum_start  First global output step added to the depth maps
 * @param depth_accum_end    One past the last
 * @param n_session          Frames in flux_all
 * @param flux_next          Flux one output step after the last frame [W m^-2],
 *                           per face, read in flux_mode 1
 * @param flux_mode          0 holds flux_all[tg] over step tg
 *                           (thermal.gpu_flux_forcing: hold, which the CPU
 *                           solvers do not use), placing the forcing half a step
 *                           early relative to them. 1 and 2 interpolate linearly
 *                           toward the next frame (the default). After the last
 *                           frame, mode 1 interpolates toward flux_next and mode
 *                           2 holds.
 * @param substep_cap_hit    Per face, set to 1 when the floor on the legacy
 *                           substep lengthened it beyond the Fo limit. Output only
 * @param midpoint_passes    Midpoint re-linearizations per substep (2 = the
 *                           scheme). Read only by the midpoint program
 * @param midpoint_n_sub     Substeps per output step on the midpoint program,
 *                           min(max(8, ceil(dt_output / (P/1024))), 200) for a
 *                           solar day P, from the host
 * @param T_lo_global        Low part of the column state [K], column array, read
 *                           at entry and written at exit. Compensated program only
 * @note The host sets arguments by hard-coded index (the kArg* constants in
 *       thermal_opencl.cpp), so new arguments go at the end of the list.
 * @note The depth-map sampling is the same as
 *       thermal::depthmap::Accumulator::addColumn (thermal/depth_map_plan.h).
 *       Change both together.
 */
__kernel void persistentThermalKernel(
    __global float* T_global,
    __global float* k_global,
    __global float* cp_global,
    __global float* kappa_global,
    __global const float* rho,
    __global const float* kc,
    __global const float* flux_all,
    __global float* output_temps,
    __global const float* emissivity,
    __global const float* z,
    __global const float* T_deep,
    __global const float* Qb,
    float R350,
    __constant float* cp_coeffs,
    int n_cp_coeffs,
    float cp0,
    float sigma,
    float dt_output,  // output step [s]
    int n_faces,
    int n_layers,
    int n_timesteps,
    __global float* avg_E_accum,
    int do_accumulate,
    int accum_start,   // first global output step added
    int accum_end,     // one past the last
    int t_offset,
    __global int* n_substeps_frozen,
    int cond_model,
    __global float* surf_resid_K,
    __global int* surf_iters,
    __global float* depth_sum,        // sum of T at each map depth over the window
    __global float* depth_max,
    __global float* depth_min,
    __global const int*   depth_j,    // shallower bracketing node, per depth
    __global const float* depth_w,    // weight on node j+1, per depth
    int n_depths,
    int do_depth_accum,
    int depth_accum_start,            // first global output step added
    int depth_accum_end,              // one past the last
    int n_session,                    // frames in flux_all (the session length)
    __global const float* flux_next,  // n_faces: flux one interval past the last frame
    int flux_mode,
    __global int* substep_cap_hit,
    int midpoint_passes,
    int midpoint_n_sub
#ifdef PTM_COLUMN_COMPENSATED
    , __global float* T_lo_global
#endif
    )
{
    int face = get_global_id(0);
    if (face >= n_faces) return;
    if (n_layers > MAX_LAYERS) return;

    float T_local[MAX_LAYERS];
    float k_local[MAX_LAYERS];
    float cp_local[MAX_LAYERS];
    float kappa_local[MAX_LAYERS];
    float a[MAX_LAYERS];
    float b[MAX_LAYERS];
    float c_coef[MAX_LAYERS];
    float d[MAX_LAYERS];
    float kc_local[MAX_LAYERS];
    float rho_local[MAX_LAYERS];
#ifdef PTM_COLUMN_MIDPOINT
    float Tn[MAX_LAYERS];   // start-of-step column T^n
#endif
#ifdef PTM_COLUMN_COMPENSATED
    float T_lo[MAX_LAYERS];  // low part of the state, T = T_local + T_lo
    float dT[MAX_LAYERS];    // solved increment of the substep
#endif

    for (int i = 0; i < n_layers; ++i) {
        int idx = i * n_faces + face;
        T_local[i] = T_global[idx];
        kc_local[i] = kc[idx];
        rho_local[i] = rho[idx];
#ifdef PTM_COLUMN_COMPENSATED
        T_lo[i] = T_lo_global[idx];
#endif
    }

    float eps = emissivity[face];
    float Q_bottom = Qb[face];  // interior heat flow [W m^-2]

    // Geothermal floor T_geo = (Qb/(eps sigma))^(1/4), the temperature at which a
    // surface in steady darkness radiates the interior heat flow. Applied to
    // every node at the end of each substep. 0 (no floor) when Qb <= 0.
    float T_geo = (Q_bottom > 0.0f)
        ? native_sqrt(native_sqrt(Q_bottom / (eps * sigma))) : 0.0f;

    // Substeps per output step. The count is set at the start of a session
    // (t_offset = 0) and reused by its later launches, so a split session
    // integrates as one launch would. The stored value is the integer, and dt
    // is recomputed from it.
    int n_substeps;
#ifdef PTM_COLUMN_MIDPOINT
    // Midpoint step: the host's count, a function of dt_output and the solar
    // day only, the same for every face. The host stops with an error before a
    // launch whose capped substep is longer than P/768. The Fo limit below does
    // not apply, because the accuracy of this step is set by dt/P.
    n_substeps = midpoint_n_sub;
    if (t_offset == 0) n_substeps_frozen[face] = n_substeps;
#else
    if (t_offset == 0) {
        // Legacy step: Fo = kappa dt / dz^2 <= 0.49, with the largest kappa and
        // the smallest spacing of the column at the start of the session. The
        // interior Crank-Nicolson rows are stable at any Fo. The limit sets the
        // accuracy of the step, including the explicit coupling of the surface
        // to node 1.
        float max_kappa = 0.0f;
        float min_dz2 = 1e10f;
        for (int i = 0; i < n_layers; ++i) {
            float k_val = compute_k_model(T_local[i], kc_local[i], rho_local[i], R350, cond_model);
            float cp_val = compute_cp(T_local[i], cp0, cp_coeffs, n_cp_coeffs);
            if (cp_val <= 0.0f) cp_val = 800.0f;
            float kappa_val = k_val / (rho_local[i] * cp_val);
            if (kappa_val > max_kappa) max_kappa = kappa_val;

            if (i > 0) {
                float dz = z[i] - z[i-1];
                float dz2 = dz * dz;
                if (dz2 < min_dz2) min_dz2 = dz2;
            }
        }

        float dt_stable = 0.49f * min_dz2 / max_kappa;

        // The substep is at least max(1 s, dt_output / N_SUBSTEPS_MAX) and at
        // most dt_output. The second floor bounds the work of one launch, which
        // the macOS GPU watchdog terminates if it runs too long. A cold column
        // has a small cp(T), hence a large kappa and a short Fo-limited substep.
        const int N_SUBSTEPS_MAX = 200;  // 432 s / step at dt_output = 86400 s
        float min_dt_stable = dt_output / (float)N_SUBSTEPS_MAX;
        if (min_dt_stable < 1.0f) min_dt_stable = 1.0f;
        // Flag the face when either floor lengthened its substep beyond the Fo
        // limit. The host reports the count.
        if (dt_stable < min_dt_stable) substep_cap_hit[face] = 1;
        dt_stable = fmax(min_dt_stable, fmin(dt_stable, dt_output));

        // Nominally at most N_SUBSTEPS_MAX. Rounding of the float32 quotient
        // can raise the ceiling by one.
        n_substeps = (int)ceil(dt_output / dt_stable);
        n_substeps_frozen[face] = n_substeps;   // reused by the later launches
    } else {
        n_substeps = n_substeps_frozen[face];    // count set at t_offset = 0
    }
#endif
    float dt = dt_output / (float)n_substeps;  // substep [s]

    // Frame 0 is the initial condition, surface node included, stored before
    // any solve and not re-solved at times[0]. Output-alignment tests assert
    // this. On a warm start the CPU solvers re-solve it, so a chunked GPU series
    // differs from the unchunked run at each seam frame (the host prints a
    // warning). Under the midpoint step the stored node is the midpoint surface.
    // Later frames are stored in substep 0 of their step (below).
    if (t_offset == 0 && n_timesteps > 0) {
        output_temps[face] = T_local[0];
        // Depth maps sample the same column, with the stored surface node
        if (do_depth_accum != 0 && 0 >= depth_accum_start && 0 < depth_accum_end) {
            for (int d = 0; d < n_depths; ++d) {
                int   jd = depth_j[d];
                float wd = depth_w[d];
                float a  = T_local[jd];
                float b  = T_local[jd + 1];
                float v  = (wd == 0.0f) ? a
                         : ((wd == 1.0f) ? b : (1.0f - wd) * a + wd * b);
                int idx = d * n_faces + face;
                depth_sum[idx] += v;
                depth_max[idx] = fmax(depth_max[idx], v);
                depth_min[idx] = fmin(depth_min[idx], v);
            }
        }
    }

    for (int t = 0; t < n_timesteps; ++t) {
        int tg = t_offset + t;   // global output step

        // Frame tg is the surface at times[tg], the convention of the CPU
        // solvers and of the illumination frames. The interior T_local[1..] is
        // the state at times[tg] until the interior solve of substep 0, so the
        // frame is the surface balance with flux_all[tg] against it, stored in
        // substep 0. The column after the last step of a launch is the end
        // state written to T_global, not a frame. A chunked run therefore covers
        // each epoch once.
        //
        // Q_a and Q_b are the fluxes at the two ends of step tg. They are equal
        // in flux_mode 0 and on the session's last step in flux_mode 2.
        float Q_a = flux_all[tg * n_faces + face];
        float Q_b = Q_a;
        if (flux_mode != 0) {
            if (tg + 1 < n_session)  Q_b = flux_all[(tg + 1) * n_faces + face];
            else if (flux_mode == 1) Q_b = flux_next[face];
        }

        for (int substep = 0; substep < n_substeps; ++substep) {
            // Flux interpolated linearly to the substep midpoint, as in the CPU
            // SIMD driver (ptm_thermal_sim.cpp)
            float Q_surf = Q_a;
            if (flux_mode != 0) {
                float alpha = ((float)substep + 0.5f) / (float)n_substeps;
                Q_surf = (1.0f - alpha) * Q_a + alpha * Q_b;
            }
#ifdef PTM_COLUMN_MIDPOINT
            // Implicit-midpoint column step (thermal.column_step: midpoint).
            // Pass 0 linearizes at T^n. Each later pass re-evaluates properties,
            // the surface and its slope beta = dT0/dT1 at the midpoint of the
            // previous pass, and the rows are always built on T^n. The surface
            // enters both Crank-Nicolson halves as
            // T0_eff = T0L + beta ((T1^n + T1^{n+1})/2 - T1L) through a patch of
            // row 1. The bottom condition is applied after each solve, from the
            // new T[N-2]. Unlike the legacy step, k0 and cp0 are not refreshed
            // after the surface solve, because the passes replace that refresh.
            // The frame is always a separate solve with a self-consistent k0
            // (midpoint_frame_surface).
            // @note Same step as ThermalBatchSoA::advanceTimestepMidpoint
            //       (thermal/thermal_model.cpp). Change both together.
            {
                const float dz0 = z[1] - z[0];

                // Frame tg: flux_all[tg] against the interior at times[tg]
                if (substep == 0 && tg > 0) {
                    float T_fr = midpoint_frame_surface(Q_a, T_local[0], T_local[1],
                                                        kc_local[0], rho_local[0], R350,
                                                        cond_model, dz0, eps, sigma,
                                                        surf_resid_K, surf_iters, face);
                    float T0_out = (T_geo > 0.0f) ? fmax(T_fr, T_geo) : T_fr;
                    output_temps[tg * n_faces + face] = T0_out;
                    if (do_depth_accum != 0 && tg >= depth_accum_start &&
                        tg < depth_accum_end) {
                        for (int dd = 0; dd < n_depths; ++dd) {
                            int   jd = depth_j[dd];
                            float wd = depth_w[dd];
                            float va = (jd == 0) ? T0_out : T_local[jd];
                            float vb = T_local[jd + 1];
                            float v  = (wd == 0.0f) ? va
                                     : ((wd == 1.0f) ? vb : (1.0f - wd) * va + wd * vb);
                            int idx = dd * n_faces + face;
                            depth_sum[idx] += v;
                            depth_max[idx] = fmax(depth_max[idx], v);
                            depth_min[idx] = fmin(depth_min[idx], v);
                        }
                    }
                }

                // Start-of-step column T^n. The rows are always built on it, and
                // the passes move only the linearization point.
                for (int i = 0; i < n_layers; ++i) Tn[i] = T_local[i];

                const int nb = n_layers - 1;   // bottom node
                const float dz_bottom = z[nb] - z[nb - 1];
                for (int pass = 0; pass <= midpoint_passes; ++pass) {
                    // Linearization point: T^n on pass 0. On pass p, the midpoint
                    // (T^n + T*)/2 of the result T* of pass p-1, with layer 0 that
                    // pass's T0_eff.
                    if (pass > 0) {
                        for (int i = 1; i < n_layers; ++i)
                            T_local[i] = 0.5f * (Tn[i] + T_local[i]);
                    }
                    for (int i = 0; i < n_layers; ++i) {
                        float T_val = T_local[i];
                        k_local[i] = compute_k_model(T_val, kc_local[i], rho_local[i], R350, cond_model);
                        cp_local[i] = compute_cp(T_val, cp0, cp_coeffs, n_cp_coeffs);
                        if (cp_local[i] <= 0.0f || !isfinite(cp_local[i])) {
                            cp_local[i] = 800.0f;
                        }
                        kappa_local[i] = k_local[i] / (rho_local[i] * cp_local[i]);
                    }
                    const float T1L = T_local[1];
                    if (pass > 0) {
                        for (int i = 1; i < n_layers; ++i) T_local[i] = Tn[i];
                    }

                    // Surface solved at the linearization point T1L, and its
                    // slope dT0/dT1 there.
                    const float k0 = k_local[0];
                    float f_s = 0.0f, h_s = 0.0f;
                    int it_s = 0;
                    const float T0L = surface_newton(Q_surf, T1L, k0, dz0, eps, sigma,
                                                     &f_s, &h_s, &it_s);
                    {
                        float resid = (h_s > 0.0f) ? fabs(f_s) / h_s : fabs(f_s);
                        if (resid > surf_resid_K[face]) surf_resid_K[face] = resid;
                        if (it_s > surf_iters[face]) surf_iters[face] = it_s;
                    }
                    const float T03 = T0L * T0L * T0L;
                    const float beta_s = (k0 / dz0) / (k0 / dz0 + 4.0f * eps * sigma * T03);
                    T_local[0] = T0L;

#ifdef PTM_COLUMN_COMPENSATED
                    // The same rows in increment form. a, b, c are unchanged, and
                    // the right-hand side is d - b T^n_i - a T^n_{i-1} - c T^n_{i+1},
                    // formed from neighbor differences of the compensated T^n
                    // (Tn + T_lo). The solve returns the increment dT. Row 1 with
                    // the patch, ir = dt / (rho cp):
                    //   d1 = ir alpha (T0L - T1) + ir beta (T2 - T1) - 2 a0 beta (T1 - T1L)
                    // The bottom node has zero increment through the solve, as in
                    // the plain rows below.
                    {
                        float dz_minus = z[1] - z[0];
                        float dz_plus = z[2] - z[1];
                        float dz_avg = 0.5f * (dz_minus + dz_plus);
                        float g1 = 1.0f / (dz_minus * dz_avg);
                        float g2 = 1.0f / (dz_plus * dz_avg);
                        float alpha = g1 * k_local[0];
                        float beta = g2 * k_local[1];
                        float inv_rhocp = dt / (rho_local[1] * cp_local[1]);
                        a[1] = 0.0f;
                        b[1] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                        c_coef[1] = -0.5f * inv_rhocp * beta;
                        const float a0 = -0.5f * inv_rhocp * alpha;
                        b[1] += a0 * beta_s;
                        const float d01 = (T0L - Tn[1]) - T_lo[1];
                        const float d21 = (Tn[2] - Tn[1]) + (T_lo[2] - T_lo[1]);
                        const float d1L = (Tn[1] - T1L) + T_lo[1];
                        d[1] = inv_rhocp * (alpha * d01 + beta * d21) - 2.0f * a0 * beta_s * d1L;
                    }
                    for (int i = 2; i < n_layers - 1; ++i) {
                        float dz_minus = z[i] - z[i - 1];
                        float dz_plus = z[i + 1] - z[i];
                        float dz_avg = 0.5f * (dz_minus + dz_plus);
                        float g1 = 1.0f / (dz_minus * dz_avg);
                        float g2 = 1.0f / (dz_plus * dz_avg);
                        float alpha = g1 * k_local[i - 1];
                        float beta = g2 * k_local[i];
                        float inv_rhocp = dt / (rho_local[i] * cp_local[i]);
                        a[i] = -0.5f * inv_rhocp * alpha;
                        b[i] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                        c_coef[i] = -0.5f * inv_rhocp * beta;
                        const float dm = (Tn[i - 1] - Tn[i]) + (T_lo[i - 1] - T_lo[i]);
                        const float dp = (Tn[i + 1] - Tn[i]) + (T_lo[i + 1] - T_lo[i]);
                        d[i] = inv_rhocp * (alpha * dm + beta * dp);
                    }
                    c_coef[n_layers - 2] = 0.0f;   // bottom increment is zero
                    for (int i = 2; i < n_layers - 1; ++i) {
                        float m = a[i] / b[i - 1];
                        b[i] = b[i] - m * c_coef[i - 1];
                        d[i] = d[i] - m * d[i - 1];
                    }
                    {
                        int last_int = n_layers - 2;
                        dT[last_int] = d[last_int] / b[last_int];
                        for (int i = last_int - 1; i >= 1; --i) {
                            dT[i] = (d[i] - c_coef[i] * dT[i + 1]) / b[i];
                        }
                    }
                    const float q_bottom = Q_bottom * dz_bottom / k_local[nb - 1];
                    if (pass == midpoint_passes) {
                        // Result of the step: compensated T^n + dT, then the bottom
                        // condition from the new T[N-2], with its rounding kept in T_lo
                        for (int i = 1; i < n_layers - 1; ++i) {
                            T_local[i] = Tn[i];
                            comp_add(&T_local[i], &T_lo[i], dT[i]);
                        }
                        T_local[nb] = T_local[nb - 1];
                        T_lo[nb] = T_lo[nb - 1];
                        comp_add(&T_local[nb], &T_lo[nb], q_bottom);
                    } else {
                        // An intermediate pass sets only the next linearization
                        // point, so plain float32 sums suffice
                        for (int i = 1; i < n_layers - 1; ++i) T_local[i] = Tn[i] + dT[i];
                        T_local[nb] = T_local[nb - 1] + q_bottom;
                    }
                    T_local[0] = T0L + beta_s * (0.5f * (Tn[1] + T_local[1]) - T1L);
#else
                    // Rows on T^n with the surface held at T0L in both halves, as in
                    // the legacy step, then the row-1 patch that replaces T0L by
                    // T0_eff: b1 += a0 beta, d1 += -a0 beta (T1^n - 2 T1L).
                    {
                        float dz_minus = z[1] - z[0];
                        float dz_plus = z[2] - z[1];
                        float dz_avg = 0.5f * (dz_minus + dz_plus);
                        float g1 = 1.0f / (dz_minus * dz_avg);
                        float g2 = 1.0f / (dz_plus * dz_avg);
                        float alpha = g1 * k_local[0];
                        float beta = g2 * k_local[1];
                        float inv_rhocp = dt / (rho_local[1] * cp_local[1]);
                        a[1] = 0.0f;
                        b[1] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                        c_coef[1] = -0.5f * inv_rhocp * beta;
                        d[1] = T_local[1] + inv_rhocp * alpha * T_local[0]
                             - 0.5f * inv_rhocp * (alpha + beta) * T_local[1]
                             + 0.5f * inv_rhocp * beta * T_local[2];
                        const float a0 = -0.5f * inv_rhocp * alpha;
                        b[1] += a0 * beta_s;
                        d[1] += -a0 * beta_s * (Tn[1] - 2.0f * T1L);
                    }
                    for (int i = 2; i < n_layers - 1; ++i) {
                        float dz_minus = z[i] - z[i - 1];
                        float dz_plus = z[i + 1] - z[i];
                        float dz_avg = 0.5f * (dz_minus + dz_plus);
                        float g1 = 1.0f / (dz_minus * dz_avg);
                        float g2 = 1.0f / (dz_plus * dz_avg);
                        float alpha = g1 * k_local[i - 1];
                        float beta = g2 * k_local[i];
                        float inv_rhocp = dt / (rho_local[i] * cp_local[i]);
                        a[i] = -0.5f * inv_rhocp * alpha;
                        b[i] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                        c_coef[i] = -0.5f * inv_rhocp * beta;
                        d[i] = T_local[i] + 0.5f * inv_rhocp * (
                            alpha * T_local[i - 1]
                            - (alpha + beta) * T_local[i]
                            + beta * T_local[i + 1]);
                    }
                    // Fold the start-of-step bottom node into the last interior
                    // row, as the CPU does when it builds the rows
                    {
                        int last_int = n_layers - 2;
                        d[last_int] -= c_coef[last_int] * T_local[nb];
                        c_coef[last_int] = 0.0f;
                    }
                    for (int i = 2; i < n_layers - 1; ++i) {
                        float m = a[i] / b[i - 1];
                        b[i] = b[i] - m * c_coef[i - 1];
                        d[i] = d[i] - m * d[i - 1];
                    }
                    {
                        int last_int = n_layers - 2;
                        T_local[last_int] = d[last_int] / b[last_int];
                        for (int i = last_int - 1; i >= 1; --i) {
                            T_local[i] = (d[i] - c_coef[i] * T_local[i + 1]) / b[i];
                        }
                    }
                    // Bottom condition after the solve, as in applyBottomBCBatch:
                    // dT/dz = Qb/k with k of the bottom link, k[N-2], of this pass
                    T_local[nb] = T_local[nb - 1] + Q_bottom * dz_bottom / k_local[nb - 1];
                    // Layer 0 keeps the midpoint surface T0_eff
                    T_local[0] = T0L + beta_s * (0.5f * (Tn[1] + T_local[1]) - T1L);
#endif  // PTM_COLUMN_COMPENSATED (midpoint rows)
                }

                for (int i = 0; i < n_layers; ++i) {
                    if (!isfinite(T_local[i])) {
                        T_local[i] = 200.0f;  // replaces a non-finite node, without a report
#ifdef PTM_COLUMN_COMPENSATED
                        T_lo[i] = 0.0f;
#endif
                    }
                }
                // Geothermal floor, as in the legacy step and the CPU
                if (T_geo > 0.0f) {
                    for (int i = 0; i < n_layers; ++i) {
#ifdef PTM_COLUMN_COMPENSATED
                        // The floor applies to the compensated value hi + lo
                        if (T_local[i] < T_geo || (T_local[i] == T_geo && T_lo[i] < 0.0f)) {
                            T_local[i] = T_geo;
                            T_lo[i] = 0.0f;
                        }
#else
                        T_local[i] = fmax(T_local[i], T_geo);
#endif
                    }
                }
#ifdef PTM_COLUMN_COMPENSATED
                T_lo[0] = 0.0f;   // the surface is a float32 solve, not a sum
#endif
            }
#else
            // Legacy step. Properties at the start of the substep.
            for (int i = 0; i < n_layers; ++i) {
                float T_val = T_local[i];
                k_local[i] = compute_k_model(T_val, kc_local[i], rho_local[i], R350, cond_model);
                cp_local[i] = compute_cp(T_val, cp0, cp_coeffs, n_cp_coeffs);
                if (cp_local[i] <= 0.0f || !isfinite(cp_local[i])) {
                    cp_local[i] = 800.0f;  // [J kg^-1 K^-1], without a report
                }
                kappa_local[i] = k_local[i] / (rho_local[i] * cp_local[i]);
            }

            // Step 1: surface energy balance Qs + k0 (T1 - T0)/dz = eps sigma T0^4
            // (surface_newton, the float32 twin of the CPU solveSurfaceBC)
            {
                float dz = z[1] - z[0];
                float k0 = k_local[0];
                float T1 = T_local[1];

                // Frame solve, flux_mode 1 and 2 only: flux_all[tg] against the
                // interior at times[tg], with the same properties and Newton as
                // the substep solve. It does not change the column. In flux_mode 0
                // the substep-0 solve already uses flux_all[tg].
                float T_frame = 0.0f;
                if (flux_mode != 0 && substep == 0 && tg > 0) {
                    float f_fr = 0.0f, h_fr = 0.0f;
                    int it_fr = 0;
                    T_frame = surface_newton(Q_a, T1, k0, dz, eps, sigma, &f_fr, &h_fr, &it_fr);
                    float resid_fr = (h_fr > 0.0f) ? fabs(f_fr) / h_fr : fabs(f_fr);
                    if (resid_fr > surf_resid_K[face]) surf_resid_K[face] = resid_fr;
                    if (it_fr > surf_iters[face]) surf_iters[face] = it_fr;
                }

                float f = 0.0f;
                float h_rad = 0.0f;
                int   iter = 0;
                float T_surf = surface_newton(Q_surf, T1, k0, dz, eps, sigma, &f, &h_rad, &iter);

                // Largest residual |f| / (4 eps sigma T^3) [K] and Newton step
                // count of this face. Each work item writes only its own face.
                // The host reports the maximum over the run.
                {
                    float resid = (h_rad > 0.0f) ? fabs(f) / h_rad : fabs(f);
                    if (resid > surf_resid_K[face]) surf_resid_K[face] = resid;
                    if (iter > surf_iters[face]) surf_iters[face] = iter;
                }

                T_local[0] = T_surf;
#ifdef PTM_COLUMN_COMPENSATED
                T_lo[0] = 0.0f;   // the surface is a float32 solve, not a sum
#endif

                // Frame tg: the surface with flux_all[tg] against the interior
                // at times[tg]. That is T_surf in flux_mode 0 and T_frame when
                // the substep flux is interpolated. The frame is held at or above
                // T_geo, the floor the column receives at the end of each substep.
                if (substep == 0 && tg > 0) {
                    float T_fr   = (flux_mode != 0) ? T_frame : T_surf;
                    float T0_out = (T_geo > 0.0f) ? fmax(T_fr, T_geo) : T_fr;
                    output_temps[tg * n_faces + face] = T0_out;
                    // Depth maps at the same instant, with node 0 replaced by the
                    // reported frame T0_out, so a map at z = 0 equals the frames
                    if (do_depth_accum != 0 && tg >= depth_accum_start &&
                        tg < depth_accum_end) {
                        for (int d = 0; d < n_depths; ++d) {
                            int   jd = depth_j[d];
                            float wd = depth_w[d];
                            float a  = (jd == 0) ? T0_out : T_local[jd];
                            float b  = T_local[jd + 1];
                            float v  = (wd == 0.0f) ? a
                                     : ((wd == 1.0f) ? b : (1.0f - wd) * a + wd * b);
                            int idx = d * n_faces + face;
                            depth_sum[idx] += v;
                            depth_max[idx] = fmax(depth_max[idx], v);
                            depth_min[idx] = fmin(depth_min[idx], v);
                        }
                    }
                }

                // Surface properties at the new surface temperature, before the
                // rows are built. This is the order of the CPU Profile::update_T.
                // ThermalBatchSoA::advanceTimestep keeps k0 from the start of
                // the substep.
                k_local[0] = compute_k_model(T_surf, kc_local[0], rho_local[0], R350, cond_model);
                cp_local[0] = compute_cp(T_surf, cp0, cp_coeffs, n_cp_coeffs);
                if (cp_local[0] <= 0.0f || !isfinite(cp_local[0])) {
                    cp_local[0] = 800.0f;
                }
                kappa_local[0] = k_local[0] / (rho_local[0] * cp_local[0]);
            }

            // Step 2: bottom condition dT/dz = Qb/k (Hayne et al., 2017, Eq. A12),
            // T[N-1] = T[N-2] + Qb dz / k[N-2], from T[N-2] before the interior
            // solve, as in the CPU botTemp() of Profile::update_T. k is that of
            // the bottom link, k[N-2], the conductance the interior rows give
            // the link, so the link carries Qb at the start of the substep.
            // ThermalBatchSoA::advanceTimestep applies the condition after the
            // solve, from the new T[N-2].
            {
                int n = n_layers - 1;
                float dz_bottom = z[n] - z[n - 1];
                float k_bottom = k_local[n - 1];
#ifdef PTM_COLUMN_COMPENSATED
                // From the compensated T[N-2], keeping the rounding of the add
                T_local[n] = T_local[n - 1];
                T_lo[n] = T_lo[n - 1];
                comp_add(&T_local[n], &T_lo[n], Q_bottom * dz_bottom / k_bottom);
#else
                T_local[n] = T_local[n - 1] + Q_bottom * dz_bottom / k_bottom;
#endif
            }

            // Step 3: Crank-Nicolson for the interior nodes 1..N-2 (the implicit
            // form of Hayne et al., 2017, Eq. A17), with the surface and bottom
            // nodes as known values.
            // The new surface temperature enters both halves of row 1, as in the
            // CPU solvers.
            int n_int = n_layers - 2;  // interior nodes

#ifdef PTM_COLUMN_COMPENSATED
            // The same rows in increment form. a, b, c are unchanged, and the
            // right-hand side is d - b T_i - a T_{i-1} - c T_{i+1}, formed from
            // neighbor differences of the compensated state so that a change
            // below one ulp of T is kept. With ir = dt / (rho cp):
            //   row 1:       d1 = ir alpha (T0 - T1) + ir beta (T2 - T1)
            //   rows i >= 2: d_i = ir (alpha (T_{i-1} - T_i) + beta (T_{i+1} - T_i))
            // The bottom node already holds its new value and has zero increment
            // through the solve, as in the plain rows below.
            if (n_layers > 2) {
                float dz_minus = z[1] - z[0];
                float dz_plus = z[2] - z[1];
                float dz_avg = 0.5f * (dz_minus + dz_plus);
                float g1 = 1.0f / (dz_minus * dz_avg);
                float g2 = 1.0f / (dz_plus * dz_avg);
                float alpha = g1 * k_local[0];
                float beta = g2 * k_local[1];
                float inv_rhocp = dt / (rho_local[1] * cp_local[1]);
                a[1] = 0.0f;
                b[1] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                c_coef[1] = -0.5f * inv_rhocp * beta;
                const float d01 = (T_local[0] - T_local[1]) - T_lo[1];
                const float d21 = (T_local[2] - T_local[1]) + (T_lo[2] - T_lo[1]);
                d[1] = inv_rhocp * (alpha * d01 + beta * d21);
            }
            for (int i = 2; i < n_layers - 1; ++i) {
                float dz_minus = z[i] - z[i - 1];
                float dz_plus = z[i + 1] - z[i];
                float dz_avg = 0.5f * (dz_minus + dz_plus);
                float g1 = 1.0f / (dz_minus * dz_avg);
                float g2 = 1.0f / (dz_plus * dz_avg);
                float alpha = g1 * k_local[i - 1];
                float beta = g2 * k_local[i];
                float inv_rhocp = dt / (rho_local[i] * cp_local[i]);
                a[i] = -0.5f * inv_rhocp * alpha;
                b[i] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                c_coef[i] = -0.5f * inv_rhocp * beta;
                const float dm = (T_local[i - 1] - T_local[i]) + (T_lo[i - 1] - T_lo[i]);
                const float dp = (T_local[i + 1] - T_local[i]) + (T_lo[i + 1] - T_lo[i]);
                d[i] = inv_rhocp * (alpha * dm + beta * dp);
            }
            if (n_int > 0) c_coef[n_layers - 2] = 0.0f;   // bottom increment is zero
            for (int i = 2; i < n_layers - 1; ++i) {
                float m = a[i] / b[i - 1];
                b[i] = b[i] - m * c_coef[i - 1];
                d[i] = d[i] - m * d[i - 1];
            }
            if (n_int > 0) {
                int last_int = n_layers - 2;
                dT[last_int] = d[last_int] / b[last_int];
                for (int i = last_int - 1; i >= 1; --i) {
                    dT[i] = (d[i] - c_coef[i] * dT[i + 1]) / b[i];
                }
                for (int i = 1; i <= last_int; ++i) {
                    comp_add(&T_local[i], &T_lo[i], dT[i]);
                }
            }
#else
            if (n_layers > 2) {
                float dz_minus = z[1] - z[0];
                float dz_plus = z[2] - z[1];
                float dz_avg = 0.5f * (dz_minus + dz_plus);

                float g1 = 1.0f / (dz_minus * dz_avg);
                float g2 = 1.0f / (dz_plus * dz_avg);

                float alpha = g1 * k_local[0];
                float beta = g2 * k_local[1];
                float inv_rhocp = dt / (rho_local[1] * cp_local[1]);

                // T0 is known, so its coupling moves to the right-hand side
                a[1] = 0.0f;
                b[1] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                c_coef[1] = -0.5f * inv_rhocp * beta;

                // The new T0 appears in both halves, hence inv_rhocp alpha T0
                d[1] = T_local[1] + inv_rhocp * alpha * T_local[0]
                     - 0.5f * inv_rhocp * (alpha + beta) * T_local[1]
                     + 0.5f * inv_rhocp * beta * T_local[2];
            }

            // Rows 2..N-2 (Crank-Nicolson form of Hayne et al., 2017, Eqs. A17
            // and A18)
            for (int i = 2; i < n_layers - 1; ++i) {
                float dz_minus = z[i] - z[i - 1];
                float dz_plus = z[i + 1] - z[i];
                float dz_avg = 0.5f * (dz_minus + dz_plus);

                float g1 = 1.0f / (dz_minus * dz_avg);
                float g2 = 1.0f / (dz_plus * dz_avg);

                float alpha = g1 * k_local[i - 1];
                float beta = g2 * k_local[i];
                float inv_rhocp = dt / (rho_local[i] * cp_local[i]);

                a[i] = -0.5f * inv_rhocp * alpha;
                b[i] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                c_coef[i] = -0.5f * inv_rhocp * beta;

                d[i] = T_local[i] + 0.5f * inv_rhocp * (
                    alpha * T_local[i - 1]
                    - (alpha + beta) * T_local[i]
                    + beta * T_local[i + 1]);
            }

            // Fold the bottom node, already at its new value, into row N-2
            if (n_int > 0) {
                int last_int = n_layers - 2;  // last interior node
                d[last_int] -= c_coef[last_int] * T_local[n_layers - 1];
                c_coef[last_int] = 0.0f;  // coupling to the bottom node is on the right-hand side
            }

            // Thomas algorithm on rows 1..N-2
            for (int i = 2; i < n_layers - 1; ++i) {
                float m = a[i] / b[i - 1];
                b[i] = b[i] - m * c_coef[i - 1];
                d[i] = d[i] - m * d[i - 1];
            }

            if (n_int > 0) {
                int last_int = n_layers - 2;
                T_local[last_int] = d[last_int] / b[last_int];
                for (int i = last_int - 1; i >= 1; --i) {
                    T_local[i] = (d[i] - c_coef[i] * T_local[i + 1]) / b[i];
                }
            }
#endif  // PTM_COLUMN_COMPENSATED (legacy rows)

            // A non-finite node is replaced by 200 K. Finite values are not
            // bounded above.
            for (int i = 0; i < n_layers; ++i) {
                if (!isfinite(T_local[i])) {
                    T_local[i] = 200.0f;  // replaces a non-finite node, without a report
#ifdef PTM_COLUMN_COMPENSATED
                    T_lo[i] = 0.0f;
#endif
                }
            }

            // Geothermal floor T_geo = (Qb/(eps sigma))^(1/4). In steady darkness
            // the surface radiates the interior heat flow, so a steady column
            // lies at or above T_geo. The floor removes numerical undershoot
            // after a sharp sunlit-to-shadow transition, which the substep,
            // fixed at the start of the session, does not resolve. A dark column
            // approaches T_geo from above, so there the floor has no effect.
            if (T_geo > 0.0f) {
                for (int i = 0; i < n_layers; ++i) {
#ifdef PTM_COLUMN_COMPENSATED
                    // The floor applies to the compensated value hi + lo
                    if (T_local[i] < T_geo || (T_local[i] == T_geo && T_lo[i] < 0.0f)) {
                        T_local[i] = T_geo;
                        T_lo[i] = 0.0f;
                    }
#else
                    T_local[i] = fmax(T_local[i], T_geo);
#endif
                }
            }
#endif  // PTM_COLUMN_MIDPOINT
        }  // end of substep loop

        // Sublimation-rate sum for the ice-stability depth (Schorghofer and
        // Taylor, 2007). E = A p_v(T) / sqrt(T) [molecules m^-2 s^-1], with
        // p_v = PT exp(-(L mu / k_B)(1/T - 1/TT)), PT = 611.657 Pa, TT = 273.16 K,
        // L mu / k_B = 6139.06 K and A = (2 pi k_B mu)^(-1/2) = 6.21e23 in SI
        // units. Nodes at or below 30 K are skipped. The column is sampled at
        // the end of step tg, a right-rectangle rule over
        // [accum_start, accum_end). Each work item writes only its own face.
        // @note Same constants and sampling as the CPU iceAccumulateBatchColumn
        //       (ptm_thermal_sim.cpp), including the flush to zero of a subnormal
        //       exp() factor of p_v (below about 56 K). Change both together.
        if (do_accumulate != 0 && tg >= accum_start && tg < accum_end) {
#ifdef PTM_COLUMN_MIDPOINT
            // Under the midpoint step the stored layer 0 is the midpoint surface
            // of the last substep. Node 0 here is the surface at the end of the
            // step instead, Q_b against the final interior with a self-consistent
            // k0 and the T_geo floor, as the CPU passes through surf0.
            float ice_T0 = midpoint_frame_surface(Q_b, T_local[0], T_local[1],
                                                  kc_local[0], rho_local[0], R350,
                                                  cond_model, z[1] - z[0], eps, sigma,
                                                  surf_resid_K, surf_iters, face);
            if (T_geo > 0.0f) ice_T0 = fmax(ice_T0, T_geo);
#endif
            for (int i = 0; i < n_layers; ++i) {
                float Ti = T_local[i];
#ifdef PTM_COLUMN_MIDPOINT
                if (i == 0) Ti = ice_T0;
#endif
                if (Ti > 30.0f) {
                    float arg = -6139.06f * (1.0f / Ti - 1.0f / 273.16f);
                    float pv  = 611.657f * native_exp(arg);
                    float E   = 6.21e23f * pv * native_rsqrt(Ti);
                    avg_E_accum[i * n_faces + face] += E;
                }
            }
        }
    }  // end of output step loop

    // End state of the launch, read by the next launch or the checkpoint
    for (int i = 0; i < n_layers; ++i) {
        int idx = i * n_faces + face;
        T_global[idx] = T_local[i];
        k_global[idx] = k_local[i];
        cp_global[idx] = cp_local[i];
        kappa_global[idx] = kappa_local[i];
#ifdef PTM_COLUMN_COMPENSATED
        T_lo_global[idx] = T_lo[i];
#endif
    }
}
)CL_SOURCE";
}

// The kernel text defines SIGMA, but no kernel uses it. Every kernel takes sigma
// as an argument, set by setMaterialParams(), and the callers pass the value of
// ptm::kStefanBoltzmann. The macro is still kept equal to ptm::kStefanBoltzmann.
// A change of the C++ constant stops the build here, and a change of the kernel
// literal fails kernelSigmaMatchesHost() in buildKernels().
static_assert(ptm::kStefanBoltzmann == 5.670374419e-8,
              "ptm::kStefanBoltzmann changed. Update the `#define SIGMA` in "
              "getEmbeddedKernelSource() (and re-run "
              "scripts/sync_cl_from_embedded.py), then update this assert.");

namespace {
/// True if the kernel text defines SIGMA as the literal of ptm::kStefanBoltzmann.
bool kernelSigmaMatchesHost(const std::string& src) {
    return src.find("#define SIGMA 5.670374419e-8f") != std::string::npos;
}

/**
 * @brief MAX_LAYERS as defined in the kernel text, read rather than duplicated
 *        on the host.
 * @return The value, or -1 if the define is missing or cannot be parsed.
 */
int kernelMaxLayers(const std::string& src) {
    const std::string tag = "#define MAX_LAYERS ";
    const size_t p = src.find(tag);
    if (p == std::string::npos) return -1;
    const char* first = src.c_str() + p + tag.size();
    char* end = nullptr;
    const long v = std::strtol(first, &end, 10);
    if (end == first || v <= 0 || v > std::numeric_limits<int>::max()) return -1;
    return static_cast<int>(v);
}
}  // namespace

bool isOpenCLAvailable() {
    cl_uint num_platforms = 0;
    cl_int err = clGetPlatformIDs(0, nullptr, &num_platforms);
    return (err == CL_SUCCESS && num_platforms > 0);
}

void printOpenCLInfo(std::ostream& out) {
    cl_uint num_platforms = 0;
    cl_int err = clGetPlatformIDs(0, nullptr, &num_platforms);

    if (err != CL_SUCCESS || num_platforms == 0) {
        out << "No OpenCL platforms found.\n";
        return;
    }

    std::vector<cl_platform_id> platforms(num_platforms);
    clGetPlatformIDs(num_platforms, platforms.data(), nullptr);

    out << "OpenCL Platforms: " << num_platforms << "\n";

    for (cl_uint p = 0; p < num_platforms; ++p) {
        char buffer[256];
        clGetPlatformInfo(platforms[p], CL_PLATFORM_NAME, sizeof(buffer), buffer, nullptr);
        out << "\nPlatform " << p << ": " << buffer << "\n";

        clGetPlatformInfo(platforms[p], CL_PLATFORM_VENDOR, sizeof(buffer), buffer, nullptr);
        out << "  Vendor: " << buffer << "\n";

        clGetPlatformInfo(platforms[p], CL_PLATFORM_VERSION, sizeof(buffer), buffer, nullptr);
        out << "  Version: " << buffer << "\n";

        // Get devices
        cl_uint num_devices = 0;
        err = clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_ALL, 0, nullptr, &num_devices);
        if (err == CL_SUCCESS && num_devices > 0) {
            std::vector<cl_device_id> devices(num_devices);
            clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_ALL, num_devices, devices.data(), nullptr);

            for (cl_uint d = 0; d < num_devices; ++d) {
                clGetDeviceInfo(devices[d], CL_DEVICE_NAME, sizeof(buffer), buffer, nullptr);
                out << "  Device " << d << ": " << buffer << "\n";

                cl_device_type type;
                clGetDeviceInfo(devices[d], CL_DEVICE_TYPE, sizeof(type), &type, nullptr);
                out << "    Type: " << ((type & CL_DEVICE_TYPE_GPU) ? "GPU" : "CPU") << "\n";

                cl_ulong mem;
                clGetDeviceInfo(devices[d], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem), &mem, nullptr);
                out << "    Memory: " << (mem / (1024*1024)) << " MB\n";

                cl_uint units;
                clGetDeviceInfo(devices[d], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(units), &units, nullptr);
                out << "    Compute Units: " << units << "\n";
            }
        }
    }
}

ThermalOpenCLSolver::ThermalOpenCLSolver(size_t n_faces, size_t n_layers,
                                         const ThermalOpenCLConfig& config)
    : n_faces_(n_faces)
    , n_faces_active_(n_faces)
    , n_layers_(n_layers)
    , config_(config)
{
}

void ThermalOpenCLSolver::setActiveFaceCount(size_t n) {
    if (n == 0) {
        n_faces_active_ = n_faces_;
        return;
    }
    if (n > n_faces_) {
        std::cerr << "[GPU Thermal] setActiveFaceCount(" << n
                  << ") exceeds capacity " << n_faces_
                  << "; clamping to capacity\n";
        n_faces_active_ = n_faces_;
        return;
    }
    n_faces_active_ = n;
}

ThermalOpenCLSolver::~ThermalOpenCLSolver() {
    release();
}

bool ThermalOpenCLSolver::initialize() {
    if (initialized_) return true;

    context_ = std::make_unique<OpenCLContext>();
    if (!context_->initialize(true)) {  // Prefer GPU
        if (config_.verbose) {
            std::cerr << "Failed to initialize OpenCL context\n";
        }
        return false;
    }

    if (config_.verbose) {
        printDeviceInfo(context_->deviceInfo());
    }

    // Neither call throws. Failure shows as a null program, kernel or buffer.
    buildKernels();
    createBuffers();

    if (!program_ || !persistent_kernel_ || !buf_T_ || !buf_rho_) {
        std::cerr << "[GPU Thermal] Failed to initialize OpenCL resources\n";
        release();
        return false;
    }

    initialized_ = true;

    if (config_.verbose) {
        std::cout << "ThermalOpenCLSolver initialized: "
                  << n_faces_ << " faces, " << n_layers_ << " layers\n";
    }

    return true;
}

bool ThermalOpenCLSolver::initialize(const OpenCLDeviceInfo& device_handle) {
    if (initialized_) return true;

    context_ = std::make_unique<OpenCLContext>();
    if (!context_->initialize(device_handle)) {
        if (config_.verbose) {
            std::cerr << "Failed to initialize OpenCL context on device "
                      << device_handle.name << "\n";
        }
        return false;
    }

    if (config_.verbose) {
        printDeviceInfo(context_->deviceInfo());
    }

    buildKernels();
    createBuffers();

    if (!program_ || !persistent_kernel_ || !buf_T_ || !buf_rho_) {
        std::cerr << "[GPU Thermal] Failed to initialize OpenCL resources on device "
                  << device_handle.name << "\n";
        release();
        return false;
    }

    initialized_ = true;

    if (config_.verbose) {
        std::cout << "ThermalOpenCLSolver initialized on " << device_handle.name
                  << ": " << n_faces_ << " faces, " << n_layers_ << " layers\n";
    }

    return true;
}

void ThermalOpenCLSolver::buildKernels() {
    // PTM_SOLVER_EQFIX asks for the geothermal floor T_geo to be released. The
    // kernel applies that floor on every substep and cannot release it, so the
    // run ends here rather than run with the floor still applied.
    {
        const char* e = std::getenv("PTM_SOLVER_EQFIX");
        if (e && *e && std::strcmp(e, "0") != 0) {
            std::cerr << "\n[GPU Thermal] FATAL: PTM_SOLVER_EQFIX asks for the "
                         "T_geo floor to be released, but the GPU persistent "
                         "kernel applies it unconditionally, every substep.\n"
                         "  A GPU run would keep the floor while the log "
                         "reports it released, and nothing would flag the "
                         "difference.\n"
                         "  (The surface-Newton criterion is not the cause: this "
                         "kernel solves the surface balance to the same "
                         "specification as the CPU solveSurfaceBC.)\n"
                         "  Use a CPU scalar run, or unset PTM_SOLVER_EQFIX."
                      << std::endl;
            std::exit(1);
        }
    }

    std::string source;
    const std::string embedded = getEmbeddedKernelSource();

    // The kernels hold each column in private arrays of MAX_LAYERS floats. For a
    // taller column they return without integrating and without any error,
    // leaving the initial state as the result. So a taller grid ends the run
    // here, with both numbers.
    {
        const int kernel_max_layers = kernelMaxLayers(embedded);
        if (kernel_max_layers <= 0) {
            std::cerr << "\n[GPU Thermal] FATAL: could not read `#define MAX_LAYERS` "
                         "from the embedded kernel source, so the column-height "
                         "ceiling cannot be checked. Refusing to run rather than "
                         "risk a silently unintegrated column.\n";
            std::exit(1);
        }
        if (static_cast<long long>(n_layers_) > kernel_max_layers) {
            std::cerr << "\n[GPU Thermal] FATAL: this run's depth grid has "
                      << n_layers_ << " layers, but the OpenCL kernel can only "
                         "integrate " << kernel_max_layers << " (MAX_LAYERS).\n"
                         "  The kernel would return without integrating ANY "
                         "column and the run would still report success.\n"
                         "  Fix by lowering thermal_b (or thermal_m), or run this "
                         "case on the CPU solver (thermal.use_gpu: false).\n";
            std::exit(1);
        }
    }

    if (!kernelSigmaMatchesHost(embedded)) {
        std::cerr << "\n[GPU Thermal] FATAL: the embedded kernel's Stefan-Boltzmann "
                     "constant does not match ptm::kStefanBoltzmann. The GPU surface "
                     "energy balance and the CPU one would disagree by construction. "
                     "Fix the `#define SIGMA` in getEmbeddedKernelSource().\n";
        std::exit(1);
    }

    // The embedded string is the kernel of record. The source compiled is
    // printed. A kernel_path that cannot be opened falls back to the embedded
    // text with a warning, and a file that differs from it is compiled with a
    // warning.
    if (!config_.kernel_path.empty()) {
        std::ifstream file(config_.kernel_path);
        if (file.is_open()) {
            std::stringstream buffer;
            buffer << file.rdbuf();
            source = buffer.str();
            std::cout << "[GPU Thermal] compiling kernels from FILE: "
                      << config_.kernel_path << "\n";
            if (source != embedded) {
                std::cerr << "[GPU Thermal] WARNING: external kernel file '"
                          << config_.kernel_path << "' differs from the validated "
                             "embedded kernel source. The compiled physics may not "
                             "match the validated solver. Leave "
                             "kernel_path empty to use the embedded kernel, or run "
                             "scripts/sync_cl_from_embedded.py to resync the .cl.\n";
            }
        } else {
            std::cerr << "[GPU Thermal] WARNING: kernel_path '"
                      << config_.kernel_path << "' could not be opened; falling "
                         "back to the embedded kernel source.\n";
        }
    }

    if (source.empty()) {
        source = embedded;
        std::cout << "[GPU Thermal] compiling kernels from EMBEDDED source "
                     "(validated default)\n";
    }

    // Built here rather than with context_->buildProgram(), which throws (see
    // PTM_OPENCL_NO_THROW above).
    const char* src = source.c_str();
    size_t len = source.size();

    cl_int err;
    program_ = clCreateProgramWithSource(context_->context(), 1, &src, &len, &err);
    if (err != CL_SUCCESS) {
        std::cerr << "[GPU Thermal] Failed to create program from source: "
                  << clErrorString(err) << "\n";
        program_ = nullptr;
        return;
    }

    std::string options = "-cl-fast-relaxed-math -cl-mad-enable";
    // The midpoint step and the compensated column are compile-time variants
    // of the program, not run-time branches, so the default program contains
    // neither.
    const bool midpoint_program = columnStepMidpointPasses() >= 0;
    if (midpoint_program) options += " -DPTM_COLUMN_MIDPOINT=1";
    const bool compensated_program = columnCompensated();
    if (compensated_program) options += " -DPTM_COLUMN_COMPENSATED=1";
    cl_device_id device = context_->device();
    err = clBuildProgram(program_, 1, &device, options.c_str(), nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_size = 0;
        clGetProgramBuildInfo(program_, device, CL_PROGRAM_BUILD_LOG,
                             0, nullptr, &log_size);
        if (log_size > 0) {
            std::vector<char> log(log_size);
            clGetProgramBuildInfo(program_, device, CL_PROGRAM_BUILD_LOG,
                                 log_size, log.data(), nullptr);
            std::cerr << "[GPU Thermal] OpenCL program build failed:\n" << log.data() << "\n";
        } else {
            std::cerr << "[GPU Thermal] OpenCL program build failed: "
                      << clErrorString(err) << "\n";
        }
        clReleaseProgram(program_);
        program_ = nullptr;
        return;
    }

    material_kernel_ = clCreateKernel(program_, "materialUpdateKernel", &err);
    CL_CHECK(err);
    if (err != CL_SUCCESS) {
        std::cerr << "[GPU Thermal] Failed to create materialUpdateKernel\n";
        return;
    }

    combined_kernel_ = clCreateKernel(program_, "combinedThermalKernel", &err);
    CL_CHECK(err);
    if (err != CL_SUCCESS) {
        std::cerr << "[GPU Thermal] Failed to create combinedThermalKernel\n";
        return;
    }

    persistent_kernel_ = clCreateKernel(program_, "persistentThermalKernel", &err);
    CL_CHECK(err);
    if (err != CL_SUCCESS) {
        std::cerr << "[GPU Thermal] Failed to create persistentThermalKernel\n";
        return;
    }
    if (compensated_program && !compensationSelfTest(device)) {
        std::exit(1);   // compensationSelfTest printed the FATAL reason
    }
    // Private memory per work item. The column arrays are indexed at run time,
    // so they live in scratch memory, not registers. Printed for the midpoint
    // program, which adds a private copy of the start-of-step column, and for
    // the legacy program when PTM_LOG_GPU_KERNEL_MEM is set.
    if (midpoint_program || std::getenv("PTM_LOG_GPU_KERNEL_MEM")) {
        cl_ulong priv = 0, local_mem = 0;
        size_t wg_max = 0;
        clGetKernelWorkGroupInfo(persistent_kernel_, device, CL_KERNEL_PRIVATE_MEM_SIZE,
                                 sizeof(priv), &priv, nullptr);
        clGetKernelWorkGroupInfo(persistent_kernel_, device, CL_KERNEL_LOCAL_MEM_SIZE,
                                 sizeof(local_mem), &local_mem, nullptr);
        clGetKernelWorkGroupInfo(persistent_kernel_, device, CL_KERNEL_WORK_GROUP_SIZE,
                                 sizeof(wg_max), &wg_max, nullptr);
        std::cout << "[GPU Thermal] persistentThermalKernel ("
                  << (midpoint_program ? "midpoint column-step program" : "legacy program")
                  << "): private " << priv << " B/work-item, local " << local_mem
                  << " B, max work-group " << wg_max << "\n";
    }
}

// -cl-fast-relaxed-math permits reassociation, under which a compiler may fold
// Fast2Sum's lo = y - (t - hi) to zero and run the compensated program as a
// plain float32 column. This test runs on every build of the compensated
// program, on every device.
bool ThermalOpenCLSolver::compensationSelfTest(cl_device_id device) {
    constexpr int   kN   = 100000;
    constexpr float kInc = 3.0e-6f;   // below ulp(150 K)/2 = 7.6e-6 K: a float32 sum stays at 150 K
    cl_int err = CL_SUCCESS;
    cl_kernel k = clCreateKernel(program_, "compensationProbeKernel", &err);
    cl_mem buf = nullptr;
    float out[3] = {0.0f, 0.0f, 0.0f};
    if (err == CL_SUCCESS)
        buf = clCreateBuffer(context_->context(), CL_MEM_READ_WRITE, sizeof(out), nullptr, &err);
    const int n = kN;
    const float inc = kInc;
    if (err == CL_SUCCESS) err = clSetKernelArg(k, 0, sizeof(cl_mem), &buf);
    if (err == CL_SUCCESS) err = clSetKernelArg(k, 1, sizeof(int), &n);
    if (err == CL_SUCCESS) err = clSetKernelArg(k, 2, sizeof(float), &inc);
    const size_t gsz = 1;
    if (err == CL_SUCCESS)
        err = clEnqueueNDRangeKernel(context_->queue(), k, 1, nullptr, &gsz, nullptr, 0, nullptr, nullptr);
    if (err == CL_SUCCESS)
        err = clEnqueueReadBuffer(context_->queue(), buf, CL_TRUE, 0, sizeof(out), out, 0, nullptr, nullptr);
    if (buf) clReleaseMemObject(buf);
    if (k) clReleaseKernel(k);
    if (err != CL_SUCCESS) {
        std::cerr << "[GPU Thermal] FATAL: thermal.gpu_column_precision: compensated, but the "
                     "compensation self-test could not run (" << clErrorString(err) << "). Refusing to run "
                     "a column whose compensation is unverified.\n";
        return false;
    }
    const double exact = 150.0 + static_cast<double>(kN) * static_cast<double>(kInc);
    const double got = static_cast<double>(out[0]) + static_cast<double>(out[1]);
    const double tol = 1.0e-5;   // about 0.7 ulp(150 K). A folded compensation misses by 0.3 K.
    const bool ok = std::isfinite(got) && std::fabs(got - exact) <= tol;
    char name[256] = {0};
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name) - 1, name, nullptr);
    static std::mutex mu;
    static std::set<std::string> announced;
    std::lock_guard<std::mutex> lk(mu);
    const std::string key = std::string(name) + "#" + std::to_string(reinterpret_cast<std::uintptr_t>(device));
    if (!ok || announced.insert(key).second) {
        std::ostringstream o;
        o << std::setprecision(9) << "[GPU Thermal] compensated column self-test on '" << name << "': "
          << kN << " adds of " << kInc << " K to 150 K -> hi + lo = " << got << " (exact " << exact
          << ", plain float32 " << out[2] << "): " << (ok ? "PASS" : "FAIL");
        (ok ? std::cout : std::cerr) << o.str() << std::endl;
    }
    if (!ok) {
        std::cerr << "[GPU Thermal] FATAL: the device compiler did not keep the Fast2Sum compensation (it "
                     "reassociated it away under -cl-fast-relaxed-math). The compensated column would run as plain "
                     "float32. Refusing. Use thermal.gpu_column_precision: float32, in which a deep node stops "
                     "changing when its increment per substep is below float32 resolution, or the CPU path.\n";
    }
    return ok;
}

// The kernel keeps, per face, the largest |f| / (4 eps sigma T^3) [K] at the
// surface Newton exit over its substeps: the temperature error at which the
// surface balance stopped. It is the only view of the float32 round-off floor
// of the exit test from outside the kernel. The device buffer is never reset,
// so both maxima run over the whole run.
void ThermalOpenCLSolver::reduceSurfaceBCResidual(cl_command_queue queue) {
    if (!buf_surf_resid_ || n_faces_ == 0) return;
    std::vector<float> resid(n_faces_, 0.0f);
    cl_int rerr = clEnqueueReadBuffer(queue, buf_surf_resid_, CL_TRUE, 0,
                                      n_faces_ * sizeof(float), resid.data(),
                                      0, nullptr, nullptr);
    if (rerr != CL_SUCCESS) {
        std::cerr << "[GPU Thermal] WARNING: could not read the surface-BC "
                     "residual certificate (" << clErrorString(rerr)
                  << "); the surface Newton's achieved accuracy is UNKNOWN for "
                     "this dispatch.\n";
        return;
    }
    for (size_t i = 0; i < resid.size(); ++i) {
        const float r = resid[i];
        if (std::isfinite(r) && r > max_surf_resid_K_) max_surf_resid_K_ = r;
    }

    std::vector<int> iters(n_faces_, 0);
    rerr = clEnqueueReadBuffer(queue, buf_surf_iters_, CL_TRUE, 0,
                               n_faces_ * sizeof(int), iters.data(),
                               0, nullptr, nullptr);
    if (rerr != CL_SUCCESS) {
        std::cerr << "[GPU Thermal] WARNING: could not read the surface-BC "
                     "iteration counts (" << clErrorString(rerr) << ").\n";
        return;
    }
    long long capped = 0;
    for (size_t i = 0; i < iters.size(); ++i) {
        if (iters[i] > max_surf_iters_) max_surf_iters_ = iters[i];
        if (iters[i] >= 10) ++capped;
    }
    faces_at_iter_cap_ = capped;
}

void ThermalOpenCLSolver::reportSurfaceBCCertificate() {
    if (max_surf_resid_K_ <= 0.0f) return;
    if (max_surf_resid_K_ <= reported_surf_resid_K_) return;   // nothing new
    reported_surf_resid_K_ = max_surf_resid_K_;
    // A local stream, since std::cout may carry std::fixed with a low precision
    // set elsewhere, which would print this small number as 0.0.
    std::ostringstream o;
    o << "[GPU Thermal] surface-BC certificate: max achieved "
         "|f|/(4 eps sigma T^3) = " << std::scientific << std::setprecision(4)
      << max_surf_resid_K_ << " K (tol_K = 1.0e-04 K); worst face took "
      << std::defaultfloat << max_surf_iters_ << " Newton steps, "
      << faces_at_iter_cap_ << " / " << n_faces_
      << " faces reached the 10-step cap. Values above tol_K are the float32 "
         "round-off floor of the residual test, "
         "not a solver failure.";
    std::cout << o.str() << std::endl;
}

bool ThermalOpenCLSolver::setColumnStepArgs(float dt_output) {
    if (!buf_substep_cap_hit_) {
        std::cerr << "[GPU Thermal] FATAL: the watchdog-cap flag buffer was not allocated.\n";
        return false;
    }
    const int passes = columnStepMidpointPasses();
    int n_sub = 0;   // ignored by the legacy program
    if (passes >= 0) {
        if (n_layers_ < 3) {
            std::cerr << "[column-step][GPU] FATAL: thermal.column_step: midpoint needs at least one "
                         "capacitive node (n_layers >= 3); this grid has " << n_layers_ << ".\n";
            std::exit(1);
        }
        const double P = g_midpoint_planet_day_s.load();
        const double dt_out = static_cast<double>(dt_output);
        int n_rule = 0;
        std::string why;
        if (!midpointGpuSubsteps(dt_out, P, &n_rule, &n_sub, &why)) {
            std::cerr << "[column-step][GPU] FATAL: " << why << ".\n";
            std::exit(1);
        }
        const double r = midpointSubstepRatio(dt_out, P);
        static std::mutex mu;
        static std::set<std::pair<float, int>> announced;
        std::lock_guard<std::mutex> lk(mu);
        const bool first = announced.insert({dt_output, n_rule}).second;
        // A ratio this close to an integer can round up to n or n + 1 depending
        // on the last bit. dt_output is float here and double on the CPU.
        const double near = std::nearbyint(r);
        if (first && near >= kMidpointMinSubstepsGpu && std::fabs(r - near) <= 1e-6 * near) {
            std::cerr << "[column-step][GPU] WARNING: dt_out / (P/1024) = " << std::setprecision(17)
                      << r << " is within a relative 1e-6 of an integer; the substep count " << n_rule
                      << " may differ by one from the CPU's (fast-math rounding, float dt_out). "
                         "Compare the two logs' n_sub before a GPU-vs-CPU parity claim.\n"
                      << std::setprecision(6);
        }
        if (first && n_sub < n_rule) {
            const double dt_sub = dt_out / n_sub;
            std::cerr << "[column-step][GPU] WARNING: the GPU watchdog cap BINDS on the midpoint step: "
                         "rule n_sub = " << n_rule << " > " << kGpuSubstepsMax << " for dt_out = "
                      << dt_out << " s (" << dt_out / P << " P); running " << n_sub << " substeps of " << dt_sub
                      << " s = P/" << P / dt_sub << " (rule target P/1024). Accepted down to P/"
                      << static_cast<int>(kMidpointCapMaxDtDivGpu) << " (refused beyond); this run is LESS "
                         "converged in dt than the CPU at the same cadence.\n";
        }
        if (first) {
            std::cerr << "[column-step][GPU] midpoint substep rule: n_sub = max(" << kMidpointMinSubstepsGpu
                      << ", ceil(dt_out / (P/1024))) = " << n_rule
                      << (n_sub != n_rule ? " (held to the watchdog cap: running " + std::to_string(n_sub) + ")" : std::string())
                      << " for dt_out = " << dt_out
                      << " s (P/1024 = " << P / kMidpointStepsPerDayGpu << " s, " << passes
                      << " midpoint pass(es)).\n";
        }
    }
    cl_int e = clSetKernelArg(persistent_kernel_, kArgSubstepCapHit, sizeof(cl_mem), &buf_substep_cap_hit_);
    if (e == CL_SUCCESS) e = clSetKernelArg(persistent_kernel_, kArgMidpointPasses, sizeof(int), &passes);
    if (e == CL_SUCCESS) e = clSetKernelArg(persistent_kernel_, kArgMidpointNSub, sizeof(int), &n_sub);
    if (e != CL_SUCCESS) {
        std::cerr << "[GPU Thermal] FATAL: could not set the watchdog-cap / column-step kernel args "
                     "(indices " << kArgSubstepCapHit << ".." << kArgMidpointNSub << "): "
                  << clErrorString(e) << "\n";
        return false;
    }
    // T_lo of the compensated program (arg 45), set here because both persistent
    // entry points call this function.
    if (columnCompensated()) {
        if (!buf_T_lo_) {
            std::cerr << "[GPU Thermal] FATAL: compensated column requested but the T_lo "
                         "buffer was not allocated.\n";
            return false;
        }
        e = clSetKernelArg(persistent_kernel_, kArgTLo, sizeof(cl_mem), &buf_T_lo_);
        if (e != CL_SUCCESS) {
            std::cerr << "[GPU Thermal] FATAL: could not set the T_lo kernel arg (index "
                      << kArgTLo << "): " << clErrorString(e) << "\n";
            return false;
        }
    }
    return true;
}

void ThermalOpenCLSolver::reportSubstepCap(cl_command_queue queue, float dt_output) {
    // The midpoint program never writes the flag. Its count comes from the host,
    // and setColumnStepArgs() reports a binding cap.
    if (columnStepMidpointPasses() >= 0) return;
    if (!buf_substep_cap_hit_ || n_faces_ == 0) return;
    std::vector<int> hit(n_faces_, 0);
    cl_int rerr = clEnqueueReadBuffer(queue, buf_substep_cap_hit_, CL_TRUE, 0,
                                      n_faces_ * sizeof(int), hit.data(), 0, nullptr, nullptr);
    if (rerr != CL_SUCCESS) {
        std::cerr << "[GPU Thermal] WARNING: could not read the watchdog-cap flags ("
                  << clErrorString(rerr) << "); whether the substep cap bound is UNKNOWN.\n";
        return;
    }
    long long n = 0;
    for (int h : hit) n += (h != 0);
    if (n > 0) {
        // Clear the flags so that each solve counts its own faces.
        std::vector<int> zeros(n_faces_, 0);
        clEnqueueWriteBuffer(queue, buf_substep_cap_hit_, CL_TRUE, 0, n_faces_ * sizeof(int),
                             zeros.data(), 0, nullptr, nullptr);
    }
    std::lock_guard<std::mutex> lk(g_cap_ledger.mu);
    ++g_cap_ledger.solves;
    if (n == 0) return;
    ++g_cap_ledger.solves_bound;
    g_cap_ledger.face_sessions_bound += n;
    if (n > g_cap_ledger.worst_faces) {
        g_cap_ledger.worst_faces = n;
        g_cap_ledger.worst_of = static_cast<long long>(n_faces_active_);
        g_cap_ledger.worst_dt = dt_output;
    }
    if (!g_cap_ledger.announced) {
        g_cap_ledger.announced = true;
        std::cerr << "[GPU Thermal] WARNING: the GPU substep floor max(1 s, dt_out/" << kGpuSubstepsMax
                  << ") (the watchdog cap) BOUND on " << n << " / " << n_faces_active_
                  << " faces in this solve (dt_out = " << dt_output << " s): their Fo < 0.49 substep count "
                     "was reduced. One summary line follows at the end of the run.\n";
    }
}

void ThermalOpenCLSolver::createBuffers() {
    cl_context ctx = context_->context();
    cl_int err;

    size_t total = n_faces_ * n_layers_;

    buf_T_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                           total * sizeof(float), nullptr, &err);
    CL_CHECK(err);

    buf_k_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                           total * sizeof(float), nullptr, &err);
    CL_CHECK(err);

    buf_cp_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                            total * sizeof(float), nullptr, &err);
    CL_CHECK(err);

    buf_kappa_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                               total * sizeof(float), nullptr, &err);
    CL_CHECK(err);

    buf_rho_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                             total * sizeof(float), nullptr, &err);
    CL_CHECK(err);

    buf_kc_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                            total * sizeof(float), nullptr, &err);
    CL_CHECK(err);

    buf_flux_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                              n_faces_ * sizeof(float), nullptr, &err);
    CL_CHECK(err);

    buf_emissivity_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                    n_faces_ * sizeof(float), nullptr, &err);
    CL_CHECK(err);

    buf_z_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                           n_layers_ * sizeof(float), nullptr, &err);
    CL_CHECK(err);

    buf_T_deep_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                n_faces_ * sizeof(float), nullptr, &err);
    CL_CHECK(err);

    buf_Qb_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                            n_faces_ * sizeof(float), nullptr, &err);
    CL_CHECK(err);

    // Substep count per face for the current session. The legacy kernel derives
    // it from the column at the start of the session (t_offset = 0) and stores
    // it here, and later launches of the same session read it, so a split
    // session integrates with one count as an unsplit one would. The clFinish
    // between launches makes the write visible.
    buf_n_substeps_frozen_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                                            n_faces_ * sizeof(int), nullptr, &err);
    CL_CHECK(err);

    // Per-face largest surface balance residual [K] and Newton step count, and
    // the substep-cap flags. The kernel keeps running maxima in them, so they
    // are zeroed at creation through CL_MEM_COPY_HOST_PTR.
    {
        std::vector<float> zeros(n_faces_, 0.0f);
        buf_surf_resid_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                         n_faces_ * sizeof(float), zeros.data(), &err);
        CL_CHECK(err);
        std::vector<int> izeros(n_faces_, 0);
        buf_surf_iters_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                         n_faces_ * sizeof(int), izeros.data(), &err);
        CL_CHECK(err);
        // Substep-cap flag, 0 or 1 per face
        buf_substep_cap_hit_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                              n_faces_ * sizeof(int), izeros.data(), &err);
        CL_CHECK(err);
    }

    // One-float placeholder, replaced by setMaterialParams(). Not initialized,
    // and not read while the coefficient count is 0.
    buf_cp_coeffs_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                   sizeof(float), nullptr, &err);
    CL_CHECK(err);

    // T_lo, compensated column only (4 bytes per node), zeroed at creation.
    if (columnCompensated()) {
        std::vector<float> zeros(total, 0.0f);
        buf_T_lo_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                   total * sizeof(float), zeros.data(), &err);
        CL_CHECK(err);
    }
}

void ThermalOpenCLSolver::zeroTLo() {
    if (!buf_T_lo_) return;
    // A blocking write of host zeros, not clEnqueueFillBuffer. With AMD GPUs on
    // the macOS OpenCL 1.2 runtime, clEnqueueFillBuffer can return CL_SUCCESS
    // and leave other values in the buffer. scripts/check_no_fill_buffer.py
    // keeps that call out of the repository, and
    // OpenCLContext::verifyBufferZeroing checks this method on every device.
    const size_t n = n_faces_ * n_layers_;
    const std::vector<float> zeros(n, 0.0f);
    CL_CHECK(clEnqueueWriteBuffer(context_->queue(), buf_T_lo_, CL_TRUE, 0, n * sizeof(float),
                                  zeros.data(), 0, nullptr, nullptr));
}

void ThermalOpenCLSolver::downloadAllTempsLo(std::vector<float>& T_lo_all) {
    if (!initialized_) throw std::runtime_error("ThermalOpenCLSolver not initialized");
    if (!buf_T_lo_)
        throw std::runtime_error("ThermalOpenCLSolver::downloadAllTempsLo: the column is not compensated "
                                 "(thermal.gpu_column_precision: float32); there is no T_lo");
    T_lo_all.resize(n_faces_active_ * n_layers_);
    CL_CHECK(clEnqueueReadBuffer(context_->queue(), buf_T_lo_, CL_TRUE, 0,
                                 T_lo_all.size() * sizeof(float), T_lo_all.data(), 0, nullptr, nullptr));
}

void ThermalOpenCLSolver::uploadAllTempsLo(const std::vector<float>& T_lo_all) {
    if (!initialized_) throw std::runtime_error("ThermalOpenCLSolver not initialized");
    if (!buf_T_lo_)
        throw std::runtime_error("ThermalOpenCLSolver::uploadAllTempsLo: the column is not compensated "
                                 "(thermal.gpu_column_precision: float32); a T_lo cannot be restored");
    const size_t expected = n_faces_active_ * n_layers_;
    if (T_lo_all.size() != expected) {
        throw std::runtime_error(
            "ThermalOpenCLSolver::uploadAllTempsLo: size mismatch (got "
            + std::to_string(T_lo_all.size()) + ", expected " + std::to_string(expected) + ")");
    }
    CL_CHECK(clEnqueueWriteBuffer(context_->queue(), buf_T_lo_, CL_TRUE, 0,
                                  T_lo_all.size() * sizeof(float), T_lo_all.data(), 0, nullptr, nullptr));
}

void ThermalOpenCLSolver::uploadMeshData(
    const std::vector<float>& z_grid,
    const std::vector<float>& rho,
    const std::vector<float>& kc,
    const std::vector<float>& emissivity,
    const std::vector<float>& T_deep,
    const std::vector<float>& Qb)
{
    if (!initialized_) {
        throw std::runtime_error("ThermalOpenCLSolver not initialized");
    }

    cl_command_queue queue = context_->queue();

    CL_CHECK(clEnqueueWriteBuffer(queue, buf_z_, CL_FALSE, 0,
                                 z_grid.size() * sizeof(float),
                                 z_grid.data(), 0, nullptr, nullptr));

    CL_CHECK(clEnqueueWriteBuffer(queue, buf_rho_, CL_FALSE, 0,
                                 rho.size() * sizeof(float),
                                 rho.data(), 0, nullptr, nullptr));

    CL_CHECK(clEnqueueWriteBuffer(queue, buf_kc_, CL_FALSE, 0,
                                 kc.size() * sizeof(float),
                                 kc.data(), 0, nullptr, nullptr));

    CL_CHECK(clEnqueueWriteBuffer(queue, buf_emissivity_, CL_FALSE, 0,
                                 emissivity.size() * sizeof(float),
                                 emissivity.data(), 0, nullptr, nullptr));

    CL_CHECK(clEnqueueWriteBuffer(queue, buf_T_deep_, CL_FALSE, 0,
                                 T_deep.size() * sizeof(float),
                                 T_deep.data(), 0, nullptr, nullptr));

    CL_CHECK(clEnqueueWriteBuffer(queue, buf_Qb_, CL_TRUE, 0,
                                 Qb.size() * sizeof(float),
                                 Qb.data(), 0, nullptr, nullptr));
}

void ThermalOpenCLSolver::setMaterialParams(
    float cp0,
    const std::vector<float>& cp_coeffs,
    float R350,
    float sigma,
    int cond_model)
{
    cp0_ = cp0;
    R350_ = R350;
    sigma_ = sigma;
    cond_model_ = cond_model;
    n_cp_coeffs_ = static_cast<int>(cp_coeffs.size());

    if (!cp_coeffs.empty() && initialized_) {
        // Recreate cp_coeffs buffer with correct size
        if (buf_cp_coeffs_) {
            clReleaseMemObject(buf_cp_coeffs_);
        }

        cl_int err;
        buf_cp_coeffs_ = clCreateBuffer(context_->context(), CL_MEM_READ_ONLY,
                                       cp_coeffs.size() * sizeof(float),
                                       nullptr, &err);
        CL_CHECK(err);

        CL_CHECK(clEnqueueWriteBuffer(context_->queue(), buf_cp_coeffs_, CL_TRUE, 0,
                                     cp_coeffs.size() * sizeof(float),
                                     cp_coeffs.data(), 0, nullptr, nullptr));
    }
}

void ThermalOpenCLSolver::uploadInitialTemperature(const std::vector<float>& T_initial) {
    if (!initialized_) {
        throw std::runtime_error("ThermalOpenCLSolver not initialized");
    }

    CL_CHECK(clEnqueueWriteBuffer(context_->queue(), buf_T_, CL_TRUE, 0,
                                 T_initial.size() * sizeof(float),
                                 T_initial.data(), 0, nullptr, nullptr));
    zeroTLo();   // a host float32 column has no residual
}

void ThermalOpenCLSolver::uploadFlux(const std::vector<float>& flux) {
    if (!initialized_) {
        throw std::runtime_error("ThermalOpenCLSolver not initialized");
    }

    CL_CHECK(clEnqueueWriteBuffer(context_->queue(), buf_flux_, CL_TRUE, 0,
                                 flux.size() * sizeof(float),
                                 flux.data(), 0, nullptr, nullptr));
}

void ThermalOpenCLSolver::advanceTimestep(float dt) {
    if (!initialized_) {
        throw std::runtime_error("ThermalOpenCLSolver not initialized");
    }
    if (columnCompensated()) {
        // combinedThermalKernel has no compensated form.
        throw std::runtime_error("ThermalOpenCLSolver::advanceTimestep: the single-step kernel has no "
                                 "compensated form (thermal.gpu_column_precision: compensated); use the "
                                 "persistent solver");
    }

    auto start = std::chrono::high_resolution_clock::now();

    cl_command_queue queue = context_->queue();
    int n_faces = static_cast<int>(n_faces_active_);
    int n_layers = static_cast<int>(n_layers_);

    int arg = 0;
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(cl_mem), &buf_T_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(cl_mem), &buf_k_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(cl_mem), &buf_cp_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(cl_mem), &buf_kappa_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(cl_mem), &buf_rho_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(cl_mem), &buf_kc_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(cl_mem), &buf_flux_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(cl_mem), &buf_emissivity_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(cl_mem), &buf_z_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(cl_mem), &buf_T_deep_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(cl_mem), &buf_Qb_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(float), &R350_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(cl_mem), &buf_cp_coeffs_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(int), &n_cp_coeffs_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(float), &cp0_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(float), &sigma_));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(float), &dt));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(int), &n_faces));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(int), &n_layers));
    CL_CHECK(clSetKernelArg(combined_kernel_, arg++, sizeof(int), &cond_model_));

    // One work item per face, the global size rounded up to whole work groups
    size_t global_size = ((n_faces_active_ + config_.work_group_size - 1) /
                          config_.work_group_size) * config_.work_group_size;
    size_t local_size = config_.work_group_size;

    CL_CHECK(clEnqueueNDRangeKernel(queue, combined_kernel_, 1, nullptr,
                                   &global_size, &local_size, 0, nullptr, nullptr));

    CL_CHECK(clFinish(queue));

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    last_kernel_time_ms_ = duration.count() / 1000.0f;
}

void ThermalOpenCLSolver::downloadSurfaceTemps(std::vector<float>& T_surface) {
    if (!initialized_) {
        throw std::runtime_error("ThermalOpenCLSolver not initialized");
    }

    T_surface.resize(n_faces_active_);

    // Layer 0 occupies indices [0, n_faces_active_) of the layer-major buffer.
    CL_CHECK(clEnqueueReadBuffer(context_->queue(), buf_T_, CL_TRUE, 0,
                                n_faces_active_ * sizeof(float),
                                T_surface.data(), 0, nullptr, nullptr));
}

void ThermalOpenCLSolver::downloadAllTemps(std::vector<float>& T_all) {
    if (!initialized_) {
        throw std::runtime_error("ThermalOpenCLSolver not initialized");
    }

    T_all.resize(n_faces_active_ * n_layers_);

    // The buffer is laid out as [layer * n_faces_active_ + face], so the active
    // columns fill its first n_faces_active_ * n_layers_ floats.
    CL_CHECK(clEnqueueReadBuffer(context_->queue(), buf_T_, CL_TRUE, 0,
                                T_all.size() * sizeof(float),
                                T_all.data(), 0, nullptr, nullptr));
}

void ThermalOpenCLSolver::uploadAllTemps(const std::vector<float>& T_all) {
    if (!initialized_) {
        throw std::runtime_error("ThermalOpenCLSolver not initialized");
    }
    const size_t expected = n_faces_active_ * n_layers_;
    if (T_all.size() != expected) {
        throw std::runtime_error(
            "ThermalOpenCLSolver::uploadAllTemps: size mismatch (got "
            + std::to_string(T_all.size()) + ", expected " + std::to_string(expected) + ")");
    }
    CL_CHECK(clEnqueueWriteBuffer(context_->queue(), buf_T_, CL_TRUE, 0,
                                  T_all.size() * sizeof(float),
                                  T_all.data(), 0, nullptr, nullptr));
    zeroTLo();   // restore a residual with uploadAllTempsLo() after this
}

void ThermalOpenCLSolver::synchronize() {
    if (context_) {
        context_->finish();
    }
}

bool ThermalOpenCLSolver::solvePersistentAllTimesteps(
    const std::vector<float>& all_flux,
    std::vector<float>& output_temps,
    int n_timesteps,
    float dt,
    std::vector<float>* avg_E_inout,
    int accum_start,
    int accum_end,
    const DepthAccumIO* depth)
{
    last_solve_ok_ = false;     // set true only at the successful end
    const unsigned long cl_failures_at_entry = cl_check_failures;
    bool io_ok = true;
    if (!initialized_) {
        std::cerr << "[GPU Thermal] Solver not initialized\n";
        return false;
    }

    auto start = std::chrono::high_resolution_clock::now();

    cl_context ctx = context_->context();
    cl_command_queue queue = context_->queue();
    cl_int err;

    size_t expected_flux_size = static_cast<size_t>(n_timesteps) * n_faces_active_;
    if (all_flux.size() != expected_flux_size) {
        std::cerr << "[GPU Thermal] all_flux size mismatch: expected "
                  << expected_flux_size << ", got " << all_flux.size() << "\n";
        return false;
    }

    output_temps.resize(expected_flux_size);

    // Per-call buffers for the flux sequence and the surface frames
    cl_mem buf_flux_all = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                         all_flux.size() * sizeof(float),
                                         const_cast<float*>(all_flux.data()), &err);
    CL_CHECK(err);

    cl_mem buf_output_temps = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY,
                                             output_temps.size() * sizeof(float),
                                             nullptr, &err);
    CL_CHECK(err);

    int n_faces = static_cast<int>(n_faces_active_);
    int n_layers = static_cast<int>(n_layers_);

    if (!persistent_kernel_) {
        std::cerr << "[GPU Thermal] ERROR: persistent_kernel_ is null!\n";
        clReleaseMemObject(buf_flux_all);
        clReleaseMemObject(buf_output_temps);
        return false;
    }

    // Ice-stability accumulator, n_layers x n_active, or a 4-byte placeholder so
    // that the argument always holds a valid buffer
    const bool enable_accum = (avg_E_inout != nullptr);
    cl_mem buf_avg_E = nullptr;
    if (enable_accum) {
        if (avg_E_inout->size() != static_cast<size_t>(n_layers_) * n_faces_active_) {
            avg_E_inout->assign(static_cast<size_t>(n_layers_) * n_faces_active_, 0.0f);
        }
        buf_avg_E = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                   avg_E_inout->size() * sizeof(float),
                                   avg_E_inout->data(), &err);
    } else {
        float dummy = 0.0f;
        buf_avg_E = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                   sizeof(float), &dummy, &err);
    }
    CL_CHECK(err);
    if (err != CL_SUCCESS) io_ok = false;   // no accumulator buffer: sums would stay zero

    int do_accum_int    = enable_accum ? 1 : 0;
    int accum_start_eff = (accum_start < 0) ? 0 : accum_start;
    int accum_end_eff   = (accum_end   < 0) ? n_timesteps : accum_end;

    int arg = 0;
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_T_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_k_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_cp_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_kappa_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_rho_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_kc_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_flux_all));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_output_temps));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_emissivity_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_z_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_T_deep_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_Qb_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(float), &R350_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_cp_coeffs_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &n_cp_coeffs_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(float), &cp0_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(float), &sigma_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(float), &dt));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &n_faces));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &n_layers));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &n_timesteps));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_avg_E));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &do_accum_int));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &accum_start_eff));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &accum_end_eff));
    // t_offset (arg 25), set again for each launch by enqueuePersistentSelfChunked
    int t_offset_init = 0;
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &t_offset_init));
    // Per-face substep count of the session (arg 26)
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_n_substeps_frozen_));
    // Conductivity law (arg 27)
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &cond_model_));
    // Per-face surface balance residual (arg 28) and Newton step count (arg 29)
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_surf_resid_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_surf_iters_));

    // Depth-map accumulator (args 30 to 38), set on every call (see DepthKernelArgs)
    DepthKernelArgs depth_args;
    {
        cl_int derr = depth_args.create(ctx, depth, n_faces_active_, n_timesteps);
        if (derr != CL_SUCCESS) {
            std::cerr << "[GPU Thermal] FATAL: could not allocate the depth-map "
                         "accumulator buffers: " << clErrorString(derr) << "\n";
            depth_args.release();
            clReleaseMemObject(buf_flux_all);
            clReleaseMemObject(buf_output_temps);
            clReleaseMemObject(buf_avg_E);
            return false;
        }
        if (arg != kArgDepthFirst) {
            std::cerr << "[GPU Thermal] FATAL: the persistent kernel's depth args "
                         "start at index " << arg << ", not the "
                      << kArgDepthFirst << " the per-cycle gate assumes. The arg "
                         "list moved; fix kArgDepthFirst/kArgDoDepthAccum.\n";
            depth_args.release();
            clReleaseMemObject(buf_flux_all);
            clReleaseMemObject(buf_output_temps);
            clReleaseMemObject(buf_avg_E);
            return false;
        }
        CL_CHECK(depth_args.setArgs(persistent_kernel_, arg, &arg));
    }
    // Flux interpolation args. This call has no next frame, so with interpolation
    // on its last step holds its flux (mode 2). flux_next is then never read,
    // and the flux buffer fills its slot.
    {
        if (arg != kArgNSession) {
            std::cerr << "[GPU Thermal] FATAL: the persistent kernel's PTM-808 args start at index "
                      << arg << ", not " << kArgNSession << "; fix kArgNSession/kArgFluxNext/kArgFluxMode.\n";
            depth_args.release();
            clReleaseMemObject(buf_flux_all);
            clReleaseMemObject(buf_output_temps);
            clReleaseMemObject(buf_avg_E);
            return false;
        }
        int n_session = n_timesteps;
        int flux_mode = fluxInterpolation() ? 2 : 0;
        CL_CHECK(clSetKernelArg(persistent_kernel_, kArgNSession, sizeof(int), &n_session));
        CL_CHECK(clSetKernelArg(persistent_kernel_, kArgFluxNext, sizeof(cl_mem), &buf_flux_all));
        CL_CHECK(clSetKernelArg(persistent_kernel_, kArgFluxMode, sizeof(int), &flux_mode));
    }
    // Substep-cap flag and midpoint args (42 to 44), set on every call since
    // kernel args persist across entry points
    if (!setColumnStepArgs(dt)) {
        depth_args.release();
        clReleaseMemObject(buf_flux_all);
        clReleaseMemObject(buf_output_temps);
        clReleaseMemObject(buf_avg_E);
        return false;
    }

    // One work item per face, the global size rounded up to whole work groups
    size_t global_size = ((n_faces_active_ + config_.work_group_size - 1) /
                          config_.work_group_size) * config_.work_group_size;
    size_t local_size = config_.work_group_size;

    // Split the session into launches below the watchdog limit
    err = enqueuePersistentSelfChunked(persistent_kernel_, queue, n_timesteps,
                                       gpuMaxTimestepsPerDispatch(),
                                       global_size, local_size);
    if (err != CL_SUCCESS) {
        std::cerr << "[GPU Thermal] Kernel launch/exec failed: " << clErrorString(err) << "\n";
        io_ok = false;
    }

    err = clEnqueueReadBuffer(queue, buf_output_temps, CL_TRUE, 0,
                              output_temps.size() * sizeof(float),
                              output_temps.data(), 0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        std::cerr << "[GPU Thermal] Failed to read output buffer: " << clErrorString(err) << "\n";
        io_ok = false;
    }

    reduceSurfaceBCResidual(queue);
    reportSurfaceBCCertificate();
    reportSubstepCap(queue, dt);

    // Diagnostics for config_.verbose. The sample covers the first
    // n_timesteps * 100 values of the timestep-major output: every face over the
    // first 100 n_timesteps / n_active steps, not the 100 faces the label names.
    if (config_.verbose) {
        float min_val = output_temps[0], max_val = output_temps[0];
        int nan_count = 0, zero_count = 0, valid_count = 0;
        for (size_t i = 0; i < std::min(output_temps.size(), (size_t)(n_timesteps * 100)); ++i) {
            float val = output_temps[i];
            if (std::isnan(val)) nan_count++;
            else if (val == 0.0f) zero_count++;
            else {
                valid_count++;
                if (val < min_val) min_val = val;
                if (val > max_val) max_val = val;
            }
        }
        std::cerr << "[GPU Thermal DEBUG] output_temps sample (first 100 faces x " << n_timesteps << " timesteps):\n"
                  << "  NaN count: " << nan_count << ", Zero count: " << zero_count
                  << ", Valid count: " << valid_count << "\n"
                  << "  Valid range: " << min_val << " to " << max_val << " K\n";

        std::cerr << "[GPU Thermal DEBUG] Face 0 temps (first 10 timesteps): ";
        for (int t = 0; t < std::min(10, n_timesteps); ++t) {
            std::cerr << output_temps[t * n_faces_active_ + 0] << " ";
        }
        std::cerr << "\n";

        std::cerr << "[GPU Thermal DEBUG] Face 0 temps at later steps: ";
        for (int t : {1000, 2000, 3000, 4000, 5000, 5500, 5800, 5989}) {
            if (t < n_timesteps) {
                std::cerr << "t=" << t << ":" << output_temps[t * n_faces_active_ + 0] << " ";
            }
        }
        std::cerr << "\n";

        std::cerr << "[GPU Thermal DEBUG] Flux sample for face 0: ";
        for (int t : {0, 100, 200, 500, 1000, 2000, 3000}) {
            if (t < n_timesteps) {
                std::cerr << "t=" << t << ":" << all_flux[t * n_faces + 0] << " ";
            }
        }
        std::cerr << "\n";

        int zero_flux_count = 0;
        for (int t = 0; t < n_timesteps; ++t) {
            if (all_flux[t * n_faces + 0] == 0.0f) zero_flux_count++;
        }
        std::cerr << "[GPU Thermal DEBUG] Face 0: zero flux timesteps = " << zero_flux_count
                  << " / " << n_timesteps << "\n";

        std::vector<float> T_final(n_faces_active_ * n_layers_);
        cl_int read_err = clEnqueueReadBuffer(queue, buf_T_, CL_TRUE, 0,
                                               T_final.size() * sizeof(float),
                                               T_final.data(), 0, nullptr, nullptr);
        if (read_err == CL_SUCCESS) {
            std::cerr << "[GPU Thermal DEBUG] Final T profile for face 0 (all layers): ";
            for (size_t layer = 0; layer < n_layers_; ++layer) {
                std::cerr << T_final[layer * n_faces_active_ + 0] << " ";
            }
            std::cerr << "\n";
        }

        std::cerr << "[GPU Thermal DEBUG] Material params: R350=" << R350_
                  << ", cp0=" << cp0_ << ", sigma=" << sigma_
                  << ", n_cp_coeffs=" << n_cp_coeffs_ << "\n";
    }

    // Ice-stability accumulator
    if (enable_accum) {
        cl_int rerr = clEnqueueReadBuffer(queue, buf_avg_E, CL_TRUE, 0,
                                          avg_E_inout->size() * sizeof(float),
                                          avg_E_inout->data(), 0, nullptr, nullptr);
        if (rerr != CL_SUCCESS) {
            std::cerr << "[GPU Thermal] Failed to read avg_E_accum: " << clErrorString(rerr) << "\n";
            io_ok = false;
        }
    }

    // The depth-map readback reports a failure through readback_failed, not io_ok
    depth_args.readback(queue);

    clReleaseMemObject(buf_flux_all);
    clReleaseMemObject(buf_output_temps);
    clReleaseMemObject(buf_avg_E);
    depth_args.release();

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    last_kernel_time_ms_ = static_cast<float>(duration.count());

    std::cout << "[GPU Thermal] Persistent kernel processed " << n_timesteps << " timesteps for "
              << n_faces_active_ << " faces in " << last_kernel_time_ms_ << " ms\n";
    // A failed OpenCL call that was only logged also fails the solve
    if (cl_check_failures != cl_failures_at_entry) io_ok = false;
    last_solve_ok_ = io_ok;
    return io_ok;
}

namespace {

/**
 * @brief Extrapolate the equilibrium column of every face from the last p + 1
 *        pass snapshots by reduced rank extrapolation (RRE).
 *
 * Host arithmetic in float64 on the layer-major layout [layer * n_faces + face].
 * Per face, the RRE solve gives the candidate T*. A layer whose change over the
 * last pass is at most opt.hold_K keeps its newest value and is marked in
 * held_out. A face whose solve fails keeps its newest state, which is what plain
 * cycling would leave on the device.
 *
 * @param ring         p + 1 snapshots, slot cycle % (p + 1)
 * @param newest_cycle Pass index of the newest snapshot
 * @param n_faces      Active faces, the stride of the layer-major arrays
 * @param n_layers     Nodes per column
 * @param opt          Extrapolation options (order_p, hold_K, tol_K)
 * @param T_star      Receives T* [K], n_layers x n_faces, layer-major
 * @param rhat_out     Receives the contraction ratio per face and depth block,
 *                     [face * kNBlocks + block], NaN for a face whose solve
 *                     failed. The ratio is the norm of the last snapshot
 *                     difference over the one before, within the block.
 * @param held_out     Receives 1 for each held layer, layer-major
 * @param stats        Counters, updated if not null
 * @return false if the ring or the sizes are inconsistent.
 */
bool eqExtrapolateRing(const std::vector<std::vector<float>>& ring,
                       int newest_cycle, size_t n_faces, size_t n_layers,
                       const ptm::eqextrap::Options& opt,
                       std::vector<float>& T_star,
                       std::vector<float>& rhat_out,
                       std::vector<unsigned char>& held_out,
                       ptm::eqextrap::Stats* stats) {
    const int p = opt.order_p;
    const size_t depth = ring.size();
    if (depth != static_cast<size_t>(p) + 1 || n_faces == 0 || n_layers < 2) return false;
    for (const auto& s : ring) {
        if (s.size() != n_faces * n_layers) return false;
    }
    // ordered[s] = S_{newest_cycle - p + s}: oldest first, newest last.
    std::vector<const float*> ordered(depth);
    for (size_t s = 0; s < depth; ++s) {
        const int slot = ptm::eqextrap::ringSlot(newest_cycle, p,
                                                 static_cast<int>(s),
                                                 static_cast<int>(depth));
        ordered[s] = ring[static_cast<size_t>(slot)].data();
    }

    T_star.assign(n_faces * n_layers, 0.0f);
    // rhat per depth block, so that a fast surface block cannot hide a slowly
    // converging deep block, as a column-wide norm would.
    rhat_out.assign(n_faces * ptm::eqextrap::kNBlocks,
                    std::numeric_limits<float>::quiet_NaN());

    held_out.assign(n_faces * n_layers, 0);
    std::vector<double> X(depth * n_layers);
    std::vector<double> cand(n_layers);
    std::vector<double> s_layer(n_layers);
    std::vector<unsigned char> held(n_layers);
    long long solve_failed = 0, near_degenerate = 0;
    long long converged_window = 0, layers_held = 0, faces_partly_held = 0;
    double d_held_max = 0.0;

    for (size_t f = 0; f < n_faces; ++f) {
        for (size_t s = 0; s < depth; ++s) {
            const float* src = ordered[s];
            for (size_t l = 0; l < n_layers; ++l) {
                X[s * n_layers + l] = static_cast<double>(src[l * n_faces + f]);
            }
        }
        const double* newest = X.data() + static_cast<size_t>(p) * n_layers;

        double cond = 0.0, gamma0 = 0.0;
        const bool ok = ptm::eqextrap::rreColumn(X.data(), p,
                                                 static_cast<int>(n_layers),
                                                 cand.data(), &cond,
                                                 ptm::eqextrap::kRcond,
                                                 &gamma0, s_layer.data());
        bool use_extrap = ok;
        if (!ok) ++solve_failed;

        if (use_extrap) {
            // Counted for the report only: the fit's weight on the oldest
            // snapshot could move a converged layer by more than tol_K.
            {
                double seed_dist = 0.0;
                const double* seed = X.data();      // X[0] = oldest = the seed
                for (size_t l = 0; l < n_layers; ++l)
                    seed_dist = std::max(seed_dist, std::fabs(seed[l] - newest[l]));
                if (ptm::eqextrap::nearDegenerateWindow(gamma0, seed_dist, opt.tol_K))
                    ++near_degenerate;
            }
            // Hold a layer whose last-pass change is at most hold_K. A layer
            // that is still changing is extrapolated as usual.
            size_t n_held = 0;
            for (size_t l = 0; l < n_layers; ++l) {
                held[l] = ptm::eqextrap::level2Hold(s_layer[l], opt.hold_K) ? 1 : 0;
                if (held[l]) {
                    cand[l] = newest[l];
                    held_out[l * n_faces + f] = 1;
                    ++n_held;
                }
            }
            layers_held += static_cast<long long>(n_held);
            if (n_held == n_layers)      ++converged_window;
            else if (n_held > 0)         ++faces_partly_held;
            // Largest displacement of a held layer from its newest value. Zero
            // whenever the hold above ran. It confirms the hold, which the
            // residual certificate cannot see on a layer that has stopped moving.
            for (size_t l = 0; l < n_layers; ++l) {
                if (held[l]) d_held_max = std::max(d_held_max,
                                                   std::fabs(cand[l] - newest[l]));
            }
            // rhat per block: the norm of the last snapshot difference over the
            // norm of the one before, clamped by clampRhat
            const double* s1 = X.data() + static_cast<size_t>(p)     * n_layers;
            const double* s2 = X.data() + static_cast<size_t>(p - 1) * n_layers;
            const double* s3 = X.data() + static_cast<size_t>(p - 2) * n_layers;
            double d2[ptm::eqextrap::kNBlocks] = {0, 0, 0};
            double d1[ptm::eqextrap::kNBlocks] = {0, 0, 0};
            for (size_t l = 0; l < n_layers; ++l) {
                const int B = ptm::eqextrap::blockOf(static_cast<int>(l));
                const double a = s1[l] - s2[l], b = s2[l] - s3[l];
                d2[B] += a * a;
                d1[B] += b * b;
            }
            for (int B = 0; B < ptm::eqextrap::kNBlocks; ++B) {
                rhat_out[f * ptm::eqextrap::kNBlocks + B] = static_cast<float>(
                    ptm::eqextrap::clampRhat(std::sqrt(d2[B]), std::sqrt(d1[B]), ptm::eqextrap::kRCap));
            }
            for (size_t l = 0; l < n_layers; ++l) {
                T_star[l * n_faces + f] = static_cast<float>(cand[l]);
            }
        } else {
            // The newest snapshot unchanged: the state plain cycling would have
            // left on the device.
            for (size_t l = 0; l < n_layers; ++l) {
                T_star[l * n_faces + f] = static_cast<float>(newest[l]);
            }
        }
    }
    if (stats) {
        stats->layers_total      += static_cast<long long>(n_faces) * n_layers;
        stats->solve_failed      += solve_failed;
        stats->near_degenerate   += near_degenerate;
        stats->converged_window  += converged_window;
        stats->layers_held       += layers_held;
        stats->faces_partly_held += faces_partly_held;
        stats->d_held_max         = std::max(stats->d_held_max, d_held_max);
    }
    return true;
}

/**
 * @brief Error estimate of the extrapolated state, per face.
 *
 * ehat = kSafety * max_B ( ||Phi(T*) - T*||_inf,B * rhat_B / (1 - rhat_B) ),
 * over the depth blocks B, where Phi(T*) is the state after one pass from T*.
 * A face is certified when ehat <= opt.tol_K. Faces with rhat NaN are skipped.
 * For faces with held layers, the largest change of a held layer over that pass
 * is recorded in stats->d_held_post.
 *
 * @param T_out  State after the pass from T* [K], layer-major
 * @param T_star The extrapolated state [K], layer-major
 * @param rhat   Contraction ratios from eqExtrapolateRing()
 * @param held   Held-layer mask from eqExtrapolateRing()
 * @param n_faces  Active faces, the stride of the layer-major arrays
 * @param n_layers Nodes per column
 * @param opt      Extrapolation options (order_p, hold_K, tol_K)
 * @param stats Receives ehat and the counts. Nothing is done if null.
 */
void eqScoreCertificate(const std::vector<float>& T_out,
                        const std::vector<float>& T_star,
                        const std::vector<float>& rhat,
                        const std::vector<unsigned char>& held,
                        size_t n_faces, size_t n_layers,
                        const ptm::eqextrap::Options& opt,
                        ptm::eqextrap::Stats* stats) {
    // Depth blocks of layers [0,15), [15,30) and [30,n), as in
    // ptm::eqextrap::blockOf
    if (!stats) return;
    long long certified = 0, refused = 0;
    const int NB = ptm::eqextrap::kNBlocks;
    stats->ehat.reserve(stats->ehat.size() + n_faces);
    for (size_t f = 0; f < n_faces; ++f) {
        if (!std::isfinite(rhat[f * NB])) continue;  // not extrapolated
        double dmax[ptm::eqextrap::kNBlocks] = {0, 0, 0};
        for (size_t l = 0; l < n_layers; ++l) {
            const size_t i = l * n_faces + f;
            const int B = ptm::eqextrap::blockOf(static_cast<int>(l));
            dmax[B] = std::max(dmax[B], std::fabs(static_cast<double>(T_out[i])
                                                - static_cast<double>(T_star[i])));
        }
        // Change of the held layers over the pass from T*. A held layer changed
        // by at most hold_K over the last pass before extrapolation, so a large
        // change here means the hold froze a layer that was still moving. Only
        // held layers count, since deep layers that are still converging move
        // by much more per pass. The threshold is kHeldPostTol.
        {
            double dpost = 0.0;
            bool any_held = false;
            for (size_t l = 0; l < n_layers; ++l) {
                const size_t i = l * n_faces + f;
                if (!held[i]) continue;
                any_held = true;
                dpost = std::max(dpost, std::fabs(static_cast<double>(T_out[i])
                                                - static_cast<double>(T_star[i])));
            }
            if (any_held) stats->d_held_post.push_back(static_cast<float>(dpost));
        }
        double ehat = 0.0;
        for (int B = 0; B < NB; ++B) {
            const double r = static_cast<double>(rhat[f * NB + B]);
            if (!std::isfinite(r)) continue;
            ehat = std::max(ehat, ptm::eqextrap::kSafety * dmax[B] * r / (1.0 - r));
        }
        stats->ehat.push_back(static_cast<float>(ehat));
        if (ehat <= opt.tol_K) ++certified; else ++refused;
    }
    stats->certified    += certified;
    stats->cert_refused += refused;
}

}  // namespace

bool ThermalOpenCLSolver::solvePersistentMultipleCycles(
    const std::vector<float>& all_flux,
    std::vector<float>& output_temps,
    int n_timesteps,
    float dt,
    int n_equil_cycles,
    std::vector<float>* avg_E_inout,
    int accum_start,
    int accum_end,
    const ptm::eqextrap::Options* extrap,
    ptm::eqextrap::Stats* extrap_stats,
    const DepthAccumIO* depth,
    const std::vector<float>* flux_next,
    bool final_wraps)
{
    last_solve_ok_ = false;     // set true only at the successful end
    const unsigned long cl_failures_at_entry = cl_check_failures;
    bool io_ok = true;
    if (!initialized_) {
        std::cerr << "[GPU Thermal] Solver not initialized\n";
        return false;
    }
    if (!persistent_kernel_) {
        std::cerr << "[GPU Thermal] ERROR: persistent_kernel_ is null!\n";
        return false;
    }
    if (n_equil_cycles < 0) n_equil_cycles = 0;

    auto start = std::chrono::high_resolution_clock::now();

    cl_context ctx = context_->context();
    cl_command_queue queue = context_->queue();
    cl_int err;

    const size_t expected_flux_size = static_cast<size_t>(n_timesteps) * n_faces_active_;
    if (all_flux.size() != expected_flux_size) {
        std::cerr << "[GPU Thermal] all_flux size mismatch: expected "
                  << expected_flux_size << ", got " << all_flux.size() << "\n";
        return false;
    }

    output_temps.resize(expected_flux_size);

    // The flux sequence, uploaded once for every pass
    cl_mem buf_flux_all = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                         all_flux.size() * sizeof(float),
                                         const_cast<float*>(all_flux.data()), &err);
    CL_CHECK(err);

    // Every pass overwrites the frames. Only the output pass is read back.
    cl_mem buf_output_temps = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY,
                                             output_temps.size() * sizeof(float),
                                             nullptr, &err);
    CL_CHECK(err);

    // Ice-stability accumulator, n_layers x n_active, or a 4-byte placeholder so
    // that the argument always holds a valid buffer
    const bool enable_accum = (avg_E_inout != nullptr);
    cl_mem buf_avg_E = nullptr;
    if (enable_accum) {
        if (avg_E_inout->size() != static_cast<size_t>(n_layers_) * n_faces_active_) {
            avg_E_inout->assign(static_cast<size_t>(n_layers_) * n_faces_active_, 0.0f);
        }
        buf_avg_E = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                   avg_E_inout->size() * sizeof(float),
                                   avg_E_inout->data(), &err);
    } else {
        float dummy = 0.0f;
        buf_avg_E = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                   sizeof(float), &dummy, &err);
    }
    CL_CHECK(err);
    if (err != CL_SUCCESS) io_ok = false;   // no accumulator buffer: sums would stay zero

    int accum_start_eff = (accum_start < 0) ? 0 : accum_start;
    int accum_end_eff   = (accum_end   < 0) ? n_timesteps : accum_end;

    // Arguments common to every pass
    int n_faces = static_cast<int>(n_faces_active_);
    int n_layers = static_cast<int>(n_layers_);
    int arg = 0;
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_T_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_k_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_cp_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_kappa_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_rho_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_kc_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_flux_all));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_output_temps));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_emissivity_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_z_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_T_deep_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_Qb_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(float), &R350_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_cp_coeffs_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &n_cp_coeffs_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(float), &cp0_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(float), &sigma_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(float), &dt));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &n_faces));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &n_layers));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &n_timesteps));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_avg_E));
    // do_accumulate, set again for each pass below
    int do_accum_zero = 0;
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &do_accum_zero));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &accum_start_eff));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &accum_end_eff));
    // t_offset (arg 25), set again for each launch by enqueuePersistentSelfChunked
    int t_offset_init = 0;
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &t_offset_init));
    // Per-face substep count of the session (arg 26)
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_n_substeps_frozen_));
    // Conductivity law (arg 27)
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(int), &cond_model_));
    // Per-face surface balance residual (arg 28) and Newton step count (arg 29)
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_surf_resid_));
    CL_CHECK(clSetKernelArg(persistent_kernel_, arg++, sizeof(cl_mem), &buf_surf_iters_));
    // Depth-map accumulator (args 30 to 38). do_depth_accum starts at 0 and, like
    // do_accumulate, is raised only for the output pass.
    DepthKernelArgs depth_args;
    {
        cl_int derr = depth_args.create(ctx, depth, n_faces_active_, n_timesteps);
        if (derr != CL_SUCCESS) {
            std::cerr << "[GPU Thermal] FATAL: could not allocate the depth-map "
                         "accumulator buffers: " << clErrorString(derr) << "\n";
            depth_args.release();
            clReleaseMemObject(buf_flux_all);
            clReleaseMemObject(buf_output_temps);
            clReleaseMemObject(buf_avg_E);
            return false;
        }
        if (arg != kArgDepthFirst) {
            std::cerr << "[GPU Thermal] FATAL: the persistent kernel's depth args "
                         "start at index " << arg << ", not the "
                      << kArgDepthFirst << " the per-cycle gate assumes. The arg "
                         "list moved; fix kArgDepthFirst/kArgDoDepthAccum.\n";
            depth_args.release();
            clReleaseMemObject(buf_flux_all);
            clReleaseMemObject(buf_output_temps);
            clReleaseMemObject(buf_avg_E);
            return false;
        }
        const int want_do = depth_args.do_accum;
        depth_args.do_accum = 0;
        CL_CHECK(depth_args.setArgs(persistent_kernel_, arg, &arg));
        depth_args.do_accum = want_do;
    }

    // Flux interpolation args. Equilibration passes replay all_flux, so their
    // last step interpolates toward frame 0 (mode 1). The output pass
    // interpolates toward frame 0 if final_wraps, otherwise toward flux_next if
    // it is given, and otherwise holds the flux over its last step (mode 2). That step sets
    // only the end state and the ice-stability sample taken at its end.
    const bool interp = fluxInterpolation();
    cl_mem buf_next_wrap = nullptr, buf_next_final = nullptr;
    const size_t nf_act = n_faces_active_;
    if (flux_next && flux_next->size() != nf_act) {
        std::cerr << "[GPU Thermal] WARNING: next-frame flux has " << flux_next->size()
                  << " values, not the " << nf_act << " active faces; the session's last interval"
                     " holds its flux instead of interpolating.\n";
        flux_next = nullptr;
    }
    if (arg != kArgNSession) {
        std::cerr << "[GPU Thermal] FATAL: the persistent kernel's PTM-808 args start at index "
                  << arg << ", not " << kArgNSession << "; fix kArgNSession/kArgFluxNext/kArgFluxMode.\n";
        depth_args.release();
        clReleaseMemObject(buf_flux_all);
        clReleaseMemObject(buf_output_temps);
        clReleaseMemObject(buf_avg_E);
        return false;
    }
    {
        // Copy of frame 0, the wrap target. It always exists, and fills the
        // flux_next slot in modes 0 and 2.
        buf_next_wrap = clCreateBuffer(ctx, CL_MEM_READ_ONLY, nf_act * sizeof(float), nullptr, &err);
        CL_CHECK(err);
        CL_CHECK(clEnqueueCopyBuffer(queue, buf_flux_all, buf_next_wrap, 0, 0,
                                     nf_act * sizeof(float), 0, nullptr, nullptr));
        if (interp && flux_next) {
            buf_next_final = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                            nf_act * sizeof(float),
                                            const_cast<float*>(flux_next->data()), &err);
            CL_CHECK(err);
        }
        int n_session = n_timesteps;
        CL_CHECK(clSetKernelArg(persistent_kernel_, kArgNSession, sizeof(int), &n_session));
    }
    // Substep-cap flag and midpoint args (42 to 44), set on every call
    if (!setColumnStepArgs(dt)) {
        depth_args.release();
        clReleaseMemObject(buf_flux_all);
        clReleaseMemObject(buf_output_temps);
        clReleaseMemObject(buf_avg_E);
        if (buf_next_wrap) clReleaseMemObject(buf_next_wrap);
        if (buf_next_final) clReleaseMemObject(buf_next_final);
        return false;
    }
    auto set_cycle_forcing = [&](bool final_cycle) -> cl_int {
        int mode = 0;
        cl_mem next = buf_next_wrap;
        if (interp) {
            if (!final_cycle || final_wraps) { mode = 1; }
            else if (buf_next_final)         { mode = 1; next = buf_next_final; }
            else                              { mode = 2; }
        }
        cl_int e = clSetKernelArg(persistent_kernel_, kArgFluxNext, sizeof(cl_mem), &next);
        if (e != CL_SUCCESS) return e;
        return clSetKernelArg(persistent_kernel_, kArgFluxMode, sizeof(int), &mode);
    };
    const int kArgIdxDoAccumulate = 22; // index of do_accumulate in the arg list

    size_t global_size = ((n_faces_active_ + config_.work_group_size - 1) /
                          config_.work_group_size) * config_.work_group_size;
    size_t local_size = config_.work_group_size;

    // Launch ceiling of this call. Each pass is split into launches below the
    // watchdog limit (see enqueuePersistentSelfChunked).
    const int max_ts = gpuMaxTimestepsPerDispatch();

    const int total_cycles = n_equil_cycles + 1;

    // RRE extrapolation across passes (thermal.eq_extrapolation). A snapshot is
    // taken at the start of every pass, so at the start of the last pass the
    // ring holds S_0 to S_{N-1}. T* is extrapolated and uploaded there, and the
    // last pass runs from it: it refines T*, checks it, and gives the delivered
    // state, at no extra cost.
    //
    // On radiation-coupling iterations after the first, the forcing gains the
    // indirect flux and the fixed point moves, so snapshots must not carry over
    // between calls. The ring is local to this call.
    const bool extrap_on = (extrap != nullptr) && extrap->enabled;
    const int  ext_p     = extrap_on ? extrap->order_p : 0;
    const bool ext_ok    = extrap_on && ext_p >= ptm::eqextrap::kMinOrderP
                        && total_cycles >= ext_p + 1 && n_layers_ >= 2;
    const size_t ext_ncol = static_cast<size_t>(n_faces_active_) * n_layers_;
    std::vector<std::vector<float>> ring;        // depth ext_p+1, newest last
    std::vector<float> T_star_host;              // the uploaded extrapolant
    std::vector<float> rhat_host;                // contraction ratio per face and depth block
    std::vector<unsigned char> held_host;        // per face x layer: held-layer mask
    bool extrapolated = false;
    if (extrap_on && extrap_stats) {
        extrap_stats->passes_spent = total_cycles;
        extrap_stats->faces_seen  += static_cast<long long>(n_faces_active_);
        if (!ext_ok) {
            // Extrapolation cannot run (order below kMinOrderP, fewer than p + 1
            // passes, or fewer than 2 layers). These faces are counted as not
            // extrapolated, so the summary shows it.
            extrap_stats->budget_exhausted += static_cast<long long>(n_faces_active_);
        }
    }
    bool ext_live = ext_ok;   // cleared if a readback ever fails, with a warning
    if (ext_live) {
        ring.assign(static_cast<size_t>(ext_p) + 1, std::vector<float>());
    }

    for (int cycle = 0; cycle < total_cycles; ++cycle) {
        if (ext_live) {
            // Snapshot S_cycle from the device. On the last pass, extrapolate
            // and upload T*.
            std::vector<float>& slot = ring[static_cast<size_t>(cycle) % ring.size()];
            bool slot_ok = true;
            try {
                downloadAllTemps(slot);
            } catch (const std::exception& e) {
                std::cerr << "[eq-extrap] WARNING: snapshot readback failed at pass "
                          << cycle << " (" << e.what() << "); running plain cycling\n";
                slot_ok = false;
            }
            if (slot_ok && slot.size() != ext_ncol) {
                std::cerr << "[eq-extrap] WARNING: snapshot size " << slot.size()
                          << " != " << ext_ncol << " at pass " << cycle
                          << "; running plain cycling\n";
                slot_ok = false;
            }
            if (!slot_ok) {
                ext_live = false;
                ring.clear();
                if (extrap_stats) {
                    extrap_stats->budget_exhausted +=
                        static_cast<long long>(n_faces_active_);
                }
            } else if (cycle == total_cycles - 1) {
                // The ring holds S_0 to S_{N-1}. Upload T* so that the pass about
                // to run starts from it.
                extrapolated = eqExtrapolateRing(ring, cycle, n_faces_active_,
                                                 n_layers_, *extrap,
                                                 T_star_host, rhat_host, held_host,
                                                 extrap_stats);
                if (extrapolated) {
                    try {
                        uploadAllTemps(T_star_host);
                    } catch (const std::exception& e) {
                        std::cerr << "[eq-extrap] WARNING: T* upload failed ("
                                  << e.what() << "); the final pass runs from the"
                                     " plain state instead\n";
                        extrapolated = false;
                        if (extrap_stats) {
                            extrap_stats->budget_exhausted +=
                                static_cast<long long>(n_faces_active_);
                        }
                    }
                }
            }
        }
        // Accumulate only in the output pass. The kernel compares the session
        // step index with [accum_start, accum_end), so a split pass still adds
        // each output step once.
        int do_accum_this_cycle = (enable_accum && cycle == total_cycles - 1) ? 1 : 0;
        CL_CHECK(clSetKernelArg(persistent_kernel_, kArgIdxDoAccumulate,
                                 sizeof(int), &do_accum_this_cycle));
        // The same for the depth-map accumulator
        int do_depth_this_cycle =
            (depth_args.do_accum && cycle == total_cycles - 1) ? 1 : 0;
        CL_CHECK(clSetKernelArg(persistent_kernel_, kArgDoDepthAccum,
                                 sizeof(int), &do_depth_this_cycle));
        CL_CHECK(set_cycle_forcing(cycle == total_cycles - 1));
        err = enqueuePersistentSelfChunked(persistent_kernel_, queue, n_timesteps,
                                           max_ts, global_size, local_size);
        if (err != CL_SUCCESS) {
            std::cerr << "[GPU Thermal] Kernel launch/exec failed (cycle " << cycle
                      << "): " << clErrorString(err) << "\n";
            io_ok = false;
            break;
        }
    }

    // Certificate. The last pass ran from T*, so buf_T_ holds Phi(T*), the
    // delivered state. ehat compares it with T*, using the contraction ratios of
    // the last three snapshots. Nothing is integrated again.
    if (extrapolated && extrap_stats) {
        std::vector<float> T_out;
        try {
            downloadAllTemps(T_out);
        } catch (const std::exception& e) {
            std::cerr << "[eq-extrap] WARNING: post-polish readback failed ("
                      << e.what() << "); certificate NOT evaluated for this batch\n";
            T_out.clear();
        }
        if (T_out.size() == T_star_host.size()) {
            eqScoreCertificate(T_out, T_star_host, rhat_host, held_host,
                               n_faces_active_, n_layers_, *extrap, extrap_stats);
        } else if (!T_out.empty()) {
            std::cerr << "[eq-extrap] WARNING: post-polish size mismatch ("
                      << T_out.size() << " vs " << T_star_host.size()
                      << "); certificate NOT evaluated for this batch\n";
        }
    }

    err = clEnqueueReadBuffer(queue, buf_output_temps, CL_TRUE, 0,
                              output_temps.size() * sizeof(float),
                              output_temps.data(), 0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        std::cerr << "[GPU Thermal] Failed to read output buffer: " << clErrorString(err) << "\n";
        io_ok = false;
    }

    reduceSurfaceBCResidual(queue);
    reportSurfaceBCCertificate();
    reportSubstepCap(queue, dt);

    // Ice-stability accumulator
    if (enable_accum) {
        cl_int rerr = clEnqueueReadBuffer(queue, buf_avg_E, CL_TRUE, 0,
                                          avg_E_inout->size() * sizeof(float),
                                          avg_E_inout->data(), 0, nullptr, nullptr);
        if (rerr != CL_SUCCESS) {
            std::cerr << "[GPU Thermal] Failed to read avg_E_accum: " << clErrorString(rerr) << "\n";
            io_ok = false;
        }
    }

    // The depth-map readback reports a failure through readback_failed, not io_ok
    depth_args.readback(queue);

    clReleaseMemObject(buf_flux_all);
    clReleaseMemObject(buf_output_temps);
    clReleaseMemObject(buf_avg_E);
    if (buf_next_wrap)  clReleaseMemObject(buf_next_wrap);
    if (buf_next_final) clReleaseMemObject(buf_next_final);
    depth_args.release();

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    last_kernel_time_ms_ = static_cast<float>(duration.count());

    std::cout << "[GPU Thermal] Persistent kernel: " << total_cycles << " cycles x "
              << n_timesteps << " timesteps for " << n_faces_active_ << " faces in "
              << last_kernel_time_ms_ << " ms ("
              << (last_kernel_time_ms_ / total_cycles) << " ms/cycle avg)\n";
    // A failed OpenCL call that was only logged also fails the solve
    if (cl_check_failures != cl_failures_at_entry) io_ok = false;
    last_solve_ok_ = io_ok;
    return io_ok;
}

const OpenCLDeviceInfo& ThermalOpenCLSolver::getDeviceInfo() const {
    static OpenCLDeviceInfo empty;
    return context_ ? context_->deviceInfo() : empty;
}

void ThermalOpenCLSolver::release() {
    if (material_kernel_) {
        clReleaseKernel(material_kernel_);
        material_kernel_ = nullptr;
    }
    if (thermal_kernel_) {
        clReleaseKernel(thermal_kernel_);
        thermal_kernel_ = nullptr;
    }
    if (combined_kernel_) {
        clReleaseKernel(combined_kernel_);
        combined_kernel_ = nullptr;
    }
    if (persistent_kernel_) {
        clReleaseKernel(persistent_kernel_);
        persistent_kernel_ = nullptr;
    }

    if (program_) {
        clReleaseProgram(program_);
        program_ = nullptr;
    }

    if (buf_T_) { clReleaseMemObject(buf_T_); buf_T_ = nullptr; }
    if (buf_T_lo_) { clReleaseMemObject(buf_T_lo_); buf_T_lo_ = nullptr; }
    if (buf_k_) { clReleaseMemObject(buf_k_); buf_k_ = nullptr; }
    if (buf_cp_) { clReleaseMemObject(buf_cp_); buf_cp_ = nullptr; }
    if (buf_kappa_) { clReleaseMemObject(buf_kappa_); buf_kappa_ = nullptr; }
    if (buf_rho_) { clReleaseMemObject(buf_rho_); buf_rho_ = nullptr; }
    if (buf_kc_) { clReleaseMemObject(buf_kc_); buf_kc_ = nullptr; }
    if (buf_flux_) { clReleaseMemObject(buf_flux_); buf_flux_ = nullptr; }
    if (buf_emissivity_) { clReleaseMemObject(buf_emissivity_); buf_emissivity_ = nullptr; }
    if (buf_z_) { clReleaseMemObject(buf_z_); buf_z_ = nullptr; }
    if (buf_T_deep_) { clReleaseMemObject(buf_T_deep_); buf_T_deep_ = nullptr; }
    if (buf_Qb_) { clReleaseMemObject(buf_Qb_); buf_Qb_ = nullptr; }
    if (buf_n_substeps_frozen_) { clReleaseMemObject(buf_n_substeps_frozen_); buf_n_substeps_frozen_ = nullptr; }
    if (buf_surf_resid_) { clReleaseMemObject(buf_surf_resid_); buf_surf_resid_ = nullptr; }
    if (buf_surf_iters_) { clReleaseMemObject(buf_surf_iters_); buf_surf_iters_ = nullptr; }
    if (buf_substep_cap_hit_) { clReleaseMemObject(buf_substep_cap_hit_); buf_substep_cap_hit_ = nullptr; }
    if (buf_cp_coeffs_) { clReleaseMemObject(buf_cp_coeffs_); buf_cp_coeffs_ = nullptr; }

    context_.reset();

    initialized_ = false;
}

}  // namespace opencl
}  // namespace gpu

#endif  // PTM_GPU_OPENCL
