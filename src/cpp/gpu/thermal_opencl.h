#pragma once

/**
 * @file thermal_opencl.h
 * @brief OpenCL solver for the one-dimensional subsurface heat equation of every facet.
 *
 * One work item integrates one facet's column in float32. The persistent kernel
 * runs a whole sequence of output steps in one launch, with the surface energy
 * balance, Crank-Nicolson interior rows and the interior heat flow at the bottom
 * (Hayne et al., 2017, Appendix A). The legacy step follows the step order of
 * Profile::update_T, and the midpoint step is written to mirror
 * ThermalBatchSoA::advanceTimestepMidpoint (thermal/thermal_model.h).
 * ThermalBatchSoA::advanceTimestep orders the step differently. It keeps the
 * start-of-step surface conductivity and applies the bottom boundary after the
 * interior solve. The kernel text is embedded in thermal_opencl.cpp.
 */

#ifdef PTM_GPU_OPENCL

#include "opencl_config.h"
#include "thermal/eq_extrapolation.h"
#include <cstddef>
#include <iostream>
#include <vector>
#include <memory>
#include <string>
#include "../constants/stefan_boltzmann.h"

namespace gpu {
namespace opencl {

/// Settings of one ThermalOpenCLSolver.
struct ThermalOpenCLConfig {
    size_t work_group_size = 256;    // Work items per work group
    bool verbose = false;
    // Optional .cl file compiled instead of the embedded kernel text. Empty uses
    // the embedded text. A file that differs from it is compiled with a warning.
    std::string kernel_path = "";
};

/**
 * @brief OpenCL solver for the subsurface temperature columns of a batch of facets.
 *
 * Device buffers are created by initialize() for a capacity of n_faces columns,
 * the count given to the constructor. Per-layer arrays are stored layer-major,
 * value[layer * n_active + face], with the active face count as the stride.
 * Temperatures, properties and fluxes are float32 on the device. The production
 * entry points are the persistent solves, which run many output steps per
 * launch. This solver is separate from the HIP/CUDA solver in thermal_gpu.h.
 */
class ThermalOpenCLSolver {
public:
    /**
     * @brief Record the sizes. No OpenCL resource is created until initialize().
     * @param n_faces  Capacity in faces. Long-lived buffers are sized to it, and
     *                 setActiveFaceCount() selects a smaller batch.
     * @param n_layers Number of nodes per column, at most MAX_LAYERS of the kernel
     * @param config   Solver settings
     */
    ThermalOpenCLSolver(size_t n_faces, size_t n_layers,
                        const ThermalOpenCLConfig& config = ThermalOpenCLConfig());

    ~ThermalOpenCLSolver();

    ThermalOpenCLSolver(const ThermalOpenCLSolver&) = delete;
    ThermalOpenCLSolver& operator=(const ThermalOpenCLSolver&) = delete;

    /**
     * @brief Create a context on the first available GPU, build the program and
     *        allocate the buffers.
     * @return true on success. A column taller than MAX_LAYERS, a mismatch of the
     *         kernel's Stefan-Boltzmann constant, PTM_SOLVER_EQFIX, or a failed
     *         compensation self-test ends the process instead.
     */
    bool initialize();

    /**
     * @brief As initialize(), on one given device.
     *
     * Used by ThermalGPUDevicePool to place one solver on each of several GPUs.
     *
     * @param device_handle Device from OpenCLContext::enumerateGPUs()
     * @return true on success, as for initialize().
     */
    bool initialize(const OpenCLDeviceInfo& device_handle);

    /**
     * @brief Upload the depth grid and the per-facet material properties.
     *
     * @param z_grid     Node depths [m], n_layers values, shared by every facet
     * @param rho        Density [kg m^-3], layer-major, n_layers x n_active
     * @param kc         Contact conductivity kc(z) [W m^-1 K^-1], same layout
     * @param emissivity Infrared emissivity, one per facet
     * @param T_deep     Deep temperature [K], one per facet. Read only by the
     *                   single-step kernel (advanceTimestep), not by the
     *                   persistent kernel.
     * @param Qb         Interior heat flow [W m^-2], one per facet
     */
    void uploadMeshData(
        const std::vector<float>& z_grid,
        const std::vector<float>& rho,
        const std::vector<float>& kc,
        const std::vector<float>& emissivity,
        const std::vector<float>& T_deep,
        const std::vector<float>& Qb);

    /**
     * @brief Set the heat capacity polynomial and the conductivity law.
     *
     * cp(T) = cp0 + T (c[0] + T (c[1] + ...)) with c = cp_coeffs, and cp = cp0
     * when cp_coeffs is empty (Hayne et al., 2017, Eq. A6).
     *
     * @param cp0        Constant term of cp [J kg^-1 K^-1]
     * @param cp_coeffs  Higher coefficients of cp, lowest order first
     * @param R350       chi / 350^3 [K^-3] of the Hayne law
     * @param sigma      Stefan-Boltzmann constant [W m^-2 K^-4] used by every kernel.
     *                   Callers pass the value of ptm::kStefanBoltzmann.
     * @param cond_model 0 = Hayne et al. (2017), k = kc (1 + R350 T^3).
     *                   1 = Martinez and Siegler (2021), Eq. 10. It has no default,
     *                   so that every caller states the law the configuration asks for.
     * @note Call after initialize(). Before it, the coefficient count is recorded
     *       but the coefficients are not uploaded.
     */
    void setMaterialParams(
        float cp0,
        const std::vector<float>& cp_coeffs,
        float R350,
        float sigma,
        int cond_model);

    /**
     * @brief Upload the initial temperature of every node.
     *
     * Zeroes T_lo of a compensated column.
     *
     * @param T_initial Node temperatures [K], layer-major, n_layers x n_active
     */
    void uploadInitialTemperature(const std::vector<float>& T_initial);

    /// Upload the absorbed surface flux [W m^-2] for advanceTimestep(), one per facet.
    void uploadFlux(const std::vector<float>& flux);

    /**
     * @brief Advance every column by one step with the single-step kernel.
     *
     * The single-step kernel (combinedThermalKernel) linearizes the surface
     * radiation inside the tridiagonal system and ties the bottom row to T_deep.
     * It is a different discretization from the persistent kernel and the CPU
     * solvers. Throws for a compensated column.
     *
     * @param dt Step [s]
     */
    void advanceTimestep(float dt);

    /// Download the surface node temperatures [K] of the active faces.
    void downloadSurfaceTemps(std::vector<float>& T_surface);

    /// Download every node temperature [K], layer-major, n_layers x n_active.
    void downloadAllTemps(std::vector<float>& T_all);

    /**
     * @brief Upload every node temperature [K], the inverse of downloadAllTemps().
     *
     * T_all must hold n_layers x n_active values, layer-major
     * (T[layer * n_active + face]), or the call throws. The chunked runner uses it
     * to start a chunk from the final state of the previous one.
     *
     * @param T_all Node temperatures [K], n_layers x n_active, layer-major
     */
    void uploadAllTemps(const std::vector<float>& T_all);

    /**
     * @brief Download or upload the low part T_lo of a compensated column.
     *
     * The compensated state is T + T_lo (columnCompensated()).
     * uploadInitialTemperature() and uploadAllTemps() zero T_lo, since a host
     * float32 column has no residual. To restore a compensated state, call
     * uploadAllTempsLo() after uploadAllTemps(). Layout and size follow
     * downloadAllTemps(). Both throw if the column is not compensated.
     *
     * @param T_lo_all Receives T_lo [K], layout as downloadAllTemps()
     */
    void downloadAllTempsLo(std::vector<float>& T_lo_all);
    /// Upload T_lo [K] (see downloadAllTempsLo()).
    /// @param T_lo_all T_lo [K], layout as downloadAllTemps()
    void uploadAllTempsLo(const std::vector<float>& T_lo_all);

    /// Wait until every command on the queue has finished.
    void synchronize();

    /**
     * @brief Print the largest surface energy balance residual of the run.
     *
     * The residual is |f| / (4 eps sigma T^3) [K] at the surface Newton exit, the
     * largest over every substep and facet so far. It prints only when that
     * maximum has grown since the last print.
     */
    void reportSurfaceBCCertificate();

    /**
     * @brief Optional accumulator of subsurface temperature maps, filled by the
     *        persistent kernel.
     *
     * At each output frame in [accum_start, accum_end) the kernel interpolates
     * the column to each requested depth and adds the value to sum and folds it
     * into vmax and vmin. The window is in the output-step indices of the call
     * it is passed to, as for the ice-stability accumulator.
     *
     * sum, vmax and vmin are n_depths x n_active float buffers, depth-major. The
     * caller sizes and seeds them: sum to 0, vmax to -FLT_MAX, vmin to +FLT_MAX.
     * The seeds are finite because the program is built with
     * -cl-fast-relaxed-math, which lets the compiler assume no operand is
     * infinite. They are uploaded, accumulated into and read back.
     *
     * node_j and weight come from thermal::depthmap::Plan: the node above each
     * depth and the weight on the node below it. The value at a depth is
     * (1 - w) T[j] + w T[j+1], with node 0 taken as the reported surface
     * temperature of the frame.
     */
    struct DepthAccumIO {
        std::vector<float>* sum  = nullptr;
        std::vector<float>* vmax = nullptr;
        std::vector<float>* vmin = nullptr;
        const std::vector<int>*   node_j = nullptr;
        const std::vector<float>* weight = nullptr;
        int accum_start = 0;
        int accum_end   = -1;   // -1 = n_timesteps
        // Set to true by the solver if the accumulators could not be read back.
        // The caller must check it, since the host buffers then still hold their
        // seeds and would merge into a product with correct sample counts.
        bool* readback_failed = nullptr;
        bool valid() const {
            return sum && vmax && vmin && node_j && weight &&
                   !node_j->empty() && node_j->size() == weight->size();
        }
        std::size_t n_depths() const { return node_j ? node_j->size() : 0; }
    };

    /**
     * @brief Integrate every column over n_timesteps output steps in one session
     *        of the persistent kernel.
     *
     * The flux is uploaded once and the surface temperatures are read back once.
     * Each output step is divided into substeps inside the kernel. Frame t is the
     * surface temperature at the start of step t: frame 0 is the stored initial
     * surface, and every later frame is the surface energy balance solved with
     * all_flux frame t against the interior at that time. On return the device
     * column holds the state at the end of the last step. With flux interpolation
     * on, the flux varies linearly across each step and the last step holds its
     * flux, since no next frame is supplied.
     *
     * @param all_flux     Absorbed surface flux [W m^-2], n_timesteps x n_active,
     *                     timestep-major (flux[t * n_active + face])
     * @param output_temps Surface temperature frames [K], same size and layout
     * @param n_timesteps  Number of output steps
     * @param dt           Output step [s]
     * @param avg_E_inout  Optional ice-stability accumulator (Schorghofer and
     *                     Taylor, 2007): for each step in [accum_start, accum_end)
     *                     the kernel adds, for every node above 30 K, the
     *                     sublimation rate evaluated at the end of the step.
     *                     n_layers x n_active floats, layer-major. Resized and
     *                     zeroed here if the size differs. nullptr disables it.
     * @param accum_start  First output step of both accumulators
     * @param accum_end    One past the last output step, -1 for n_timesteps
     * @param depth        Optional depth-map accumulator, see DepthAccumIO
     * @return true only if every dispatch ran and every requested result was read
     *         back. On false, output_temps and the accumulators hold no valid
     *         values and must not be used.
     */
    [[nodiscard]] bool solvePersistentAllTimesteps(
        const std::vector<float>& all_flux,
        std::vector<float>& output_temps,
        int n_timesteps,
        float dt,
        std::vector<float>* avg_E_inout = nullptr,
        int accum_start = 0,
        int accum_end   = -1 /* -1 = n_timesteps */,
        const DepthAccumIO* depth = nullptr);

    /**
     * @brief Run n_equil_cycles equilibration passes over the same flux sequence,
     *        then one output pass, in one call.
     *
     * The flux is uploaded once and only the output pass is read back. With flux
     * interpolation on, the last step of each equilibration pass interpolates
     * toward all_flux frame 0, the start of the replayed sequence. The last step of
     * the output pass interpolates toward frame 0 if final_wraps, otherwise toward
     * flux_next if it is given, and otherwise holds its flux. Both accumulators run
     * only during the output pass. Parameters shared with solvePersistentAllTimesteps() have the
     * same meaning.
     *
     * @param n_equil_cycles Equilibration passes before the output pass, >= 0
     * @param extrap        Optional RRE extrapolation of the equilibrium state
     *                      across passes (thermal.eq_extrapolation). nullptr, or
     *                      enabled == false, gives plain cycling. Supplied only
     *                      for equilibration calls, since the output window is not
     *                      a fixed-point iteration.
     * @param extrap_stats  Counters and certificate values of the extrapolation
     * @param flux_next     Absorbed flux [W m^-2] one output step after the last
     *                      frame, activeFaceCount() values. A wrong size is
     *                      ignored with a warning.
     * @param final_wraps   The output pass is followed by a replay of the same
     *                      flux sequence, so its last step interpolates toward
     *                      frame 0.
     * @return true only if every dispatch ran and every requested result was read
     *         back, as for solvePersistentAllTimesteps().
     */
    [[nodiscard]] bool solvePersistentMultipleCycles(
        const std::vector<float>& all_flux,
        std::vector<float>& output_temps,
        int n_timesteps,
        float dt,
        int n_equil_cycles,
        std::vector<float>* avg_E_inout = nullptr,
        int accum_start = 0,
        int accum_end   = -1 /* -1 = n_timesteps */,
        const ptm::eqextrap::Options* extrap = nullptr,
        ptm::eqextrap::Stats* extrap_stats   = nullptr,
        const DepthAccumIO* depth = nullptr,
        const std::vector<float>* flux_next = nullptr,
        bool final_wraps = false);

    /**
     * @brief Set the number of faces the next calls operate on.
     *
     * One solver sized for its capacity is reused for smaller batches. Kernels
     * run on the first n faces, and uploads and downloads are sized to n. Keeping
     * one long-lived solver per device avoids creating and destroying OpenCL
     * contexts per batch, which has hung the macOS OpenCL driver for AMD GPUs.
     * n = 0 restores the capacity. n above the capacity is set to the capacity
     * with a warning.
     *
     * @param n Faces of the next calls, 0 for the capacity
     */
    void setActiveFaceCount(size_t n);

    /// Active face count (the capacity unless setActiveFaceCount() was called).
    size_t activeFaceCount() const noexcept { return n_faces_active_; }

    /**
     * @brief True only if the last persistent solve ran every dispatch and read
     *        back every requested result.
     *
     * The same value the last persistent solve returned.
     */
    bool lastSolveOk() const noexcept { return last_solve_ok_; }

    /// Capacity (the n_faces passed to the constructor).
    size_t capacity() const noexcept { return n_faces_; }

    /// Wall time [ms] of the last advanceTimestep() or persistent solve.
    float getLastKernelTimeMs() const { return last_kernel_time_ms_; }

    /// True after a successful initialize().
    bool isReady() const { return initialized_; }

    /// Device of this solver (an empty record before initialize()).
    const OpenCLDeviceInfo& getDeviceInfo() const;

private:
    void createBuffers();
    // Zero T_lo after a host upload of T. No effect on a float32 column.
    void zeroTLo();
    // Run compensationProbeKernel, built with the production options, and
    // return false with a fatal message if the compensated sum was not kept.
    bool compensationSelfTest(cl_device_id device);
    // Fold the per-face surface balance residuals into max_surf_resid_K_.
    void reduceSurfaceBCResidual(cl_command_queue queue);
    // Read the per-face substep-cap flags after a solve, report the faces whose
    // substep count the floor max(1 s, dt_out/200) reduced, and clear the flags.
    void reportSubstepCap(cl_command_queue queue, float dt_output);
    // Set the args after flux_mode (cap flag buffer, midpoint passes and n_sub,
    // and T_lo for the compensated program) for an output step dt_output.
    // Returns false after printing why. A midpoint step for which midpointGpuSubsteps()
    // returns false, or a midpoint grid with fewer than 3 nodes, ends the process.
    bool setColumnStepArgs(float dt_output);

    void buildKernels();

    void release();

    size_t n_faces_;          // capacity, the size of the long-lived per-face buffers
    size_t n_faces_active_;   // faces of the next launch, and the stride of every layer-major array
    size_t n_layers_;
    ThermalOpenCLConfig config_;

    std::unique_ptr<OpenCLContext> context_;

    // Program and kernels. material_kernel_ is created but never launched, and
    // thermal_kernel_ is never created.
    cl_program program_ = nullptr;
    cl_kernel material_kernel_ = nullptr;
    cl_kernel thermal_kernel_ = nullptr;
    cl_kernel combined_kernel_ = nullptr;
    cl_kernel persistent_kernel_ = nullptr;

    // Device buffers, float32 unless marked int. Per-layer buffers hold
    // n_faces x n_layers values, per-face buffers n_faces.
    cl_mem buf_T_ = nullptr;           // Temperature [K], per layer
    cl_mem buf_T_lo_ = nullptr;        // Low part of T [K], per layer (compensated column only)
    cl_mem buf_k_ = nullptr;           // Conductivity [W m^-1 K^-1], per layer
    cl_mem buf_cp_ = nullptr;          // Heat capacity [J kg^-1 K^-1], per layer
    cl_mem buf_kappa_ = nullptr;       // Diffusivity [m^2 s^-1], per layer
    cl_mem buf_rho_ = nullptr;         // Density [kg m^-3], per layer
    cl_mem buf_kc_ = nullptr;          // Contact conductivity kc(z) [W m^-1 K^-1], per layer
    cl_mem buf_flux_ = nullptr;        // Absorbed surface flux [W m^-2] for advanceTimestep()
    cl_mem buf_emissivity_ = nullptr;  // Infrared emissivity, per face
    cl_mem buf_z_ = nullptr;           // Node depths [m], n_layers values
    cl_mem buf_T_deep_ = nullptr;      // Deep temperature [K], per face (single-step kernel only)
    cl_mem buf_Qb_ = nullptr;          // Interior heat flow [W m^-2], per face
    cl_mem buf_n_substeps_frozen_ = nullptr;  // int per face: substeps per output step of the current pass
    cl_mem buf_surf_resid_ = nullptr;  // per-face largest surface balance residual [K]
    cl_mem buf_surf_iters_ = nullptr;  // int per face: largest surface Newton step count
    cl_mem buf_substep_cap_hit_ = nullptr;  // int per face: 1 if the floor max(1 s, dt_out/200) cut its count
    cl_mem buf_cp_coeffs_ = nullptr;   // cp polynomial coefficients (__constant)

    // Material parameters
    float cp0_ = 0.0f;
    float R350_ = 0.0f;
    // Conductivity law passed to every kernel (0 = Hayne 2017, 1 = Martinez 2021).
    int   cond_model_ = 0;
    float sigma_ = static_cast<float>(ptm::kStefanBoltzmann);
    int n_cp_coeffs_ = 0;

    bool initialized_ = false;
    bool last_solve_ok_ = false;   // see lastSolveOk()
    float last_kernel_time_ms_ = 0.0f;
    // Largest |f| / (4 eps sigma T^3) [K] at the surface Newton exit so far,
    // reduced from buf_surf_resid_.
    float max_surf_resid_K_ = 0.0f;
    float reported_surf_resid_K_ = -1.0f;
    int       max_surf_iters_    = 0;
    long long faces_at_iter_cap_ = 0;
};

/**
 * @brief OpenCL source of the thermal kernels, compiled by default.
 *
 * This string is the authoritative kernel text. thermal_kernels.cl is a copy
 * regenerated from it by scripts/sync_cl_from_embedded.py.
 */
std::string getEmbeddedKernelSource();

/**
 * @brief Set the largest number of output steps per kernel launch from within
 *        the process.
 *
 * A positive value takes precedence over the cached value from the environment
 * or the machine profile. The in-run calibration uses it, because its own probe
 * launches the persistent kernel, which caches the conservative default.
 *
 * @param max_timesteps_per_dispatch Output steps per launch. A value <= 0 clears
 *        the override.
 * @note No effect when PTM_MAX_TIMESTEPS_PER_DISPATCH is set and non-empty.
 *       Thread-safe.
 */
void setDispatchCeilingOverride(int max_timesteps_per_dispatch);

/**
 * @brief Select the surface forcing within an output step of the persistent kernel.
 *
 * true (the default): the flux is interpolated linearly across each output step
 * and evaluated at each substep midpoint, (s + 0.5)/n_sub of the way through, as
 * in the CPU SIMD driver. false: the flux at the start of the step is held for
 * the whole step, which reproduces older GPU products. main sets it from
 * thermal.gpu_flux_forcing or PTM_GPU_FLUX_FORCING (interpolate or hold).
 *
 * @param interpolate true to interpolate, false to hold
 */
void setFluxInterpolation(bool interpolate);
bool fluxInterpolation();

/**
 * @brief Select the implicit-midpoint column step of the persistent kernel
 *        (thermal.column_step: midpoint).
 *
 * Each substep runs passes + 1 tridiagonal solves, re-linearizing the properties
 * and the surface at the step midpoint on every pass after the first. There are
 * n_sub = min(max(8, ceil(dt_out / (P/1024))), 200) substeps per output step,
 * with P = planet_day_s (see midpointGpuSubsteps()).
 *
 * @param passes       Midpoint passes, 2 for the scheme. -1 (the default)
 *                     selects the legacy step.
 * @param planet_day_s Solar day of the body [s]
 * @note Call before any ThermalOpenCLSolver is initialized. It selects the
 *       program each solver compiles (-DPTM_COLUMN_MIDPOINT).
 */
void setColumnStepMidpoint(int passes, double planet_day_s);
int columnStepMidpointPasses();

/**
 * @brief Select the compensated column of the persistent kernel
 *        (thermal.gpu_column_precision: compensated).
 *
 * The state of each interior and bottom node is held as two float32, T + T_lo.
 * Each substep solves for the increment and adds it with Fast2Sum (Dekker,
 * 1971), so changes below half a float32 spacing of T are kept instead of
 * rounded away, as happens deep in the column. It applies to the legacy and the
 * midpoint step (-DPTM_COLUMN_COMPENSATED). false (the default) builds the
 * float32 program.
 *
 * @param on true for the compensated column
 * @note Call before any ThermalOpenCLSolver is initialized.
 */
void setColumnCompensated(bool on);
bool columnCompensated();

/**
 * @brief Substep count of the GPU midpoint step for one output step.
 *
 * n_rule = max(8, ceil(dt_out / (P/1024))), the CPU rule, and
 * n_sub = min(n_rule, 200), the cap that keeps one launch short. The step is
 * refused when the cap makes the substep longer than P/768 (dt_out > 0.26 P).
 * There a substep convergence test of the scheme, extrapolated at second order,
 * puts the largest error above 0.5 K. The solver calls it at each
 * launch, and main calls it before any GPU work.
 *
 * @param dt_out     Output step [s], > 0
 * @param planet_day Solar day P [s], > 0
 * @param n_rule_out Receives n_rule (may be nullptr)
 * @param n_sub_out  Receives n_sub (may be nullptr)
 * @param why        Receives the reason for a refusal (may be nullptr)
 * @return false if the inputs are not positive or the step is refused.
 */
bool midpointGpuSubsteps(double dt_out, double planet_day, int* n_rule_out, int* n_sub_out,
                         std::string* why);

/// True if at least one OpenCL platform is present.
bool isOpenCLAvailable();

/// Print every OpenCL platform and device, with memory and compute units.
void printOpenCLInfo(std::ostream& out = std::cout);

}  // namespace opencl
}  // namespace gpu

#endif  // PTM_GPU_OPENCL
