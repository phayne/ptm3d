#pragma once

/**
 * @file thermal_gpu.h
 * @brief Batched 1-D thermal solver for the HIP and CUDA backends.
 *
 * One device thread advances the depth column of one face. Per-node arrays are
 * layer-major (structure of arrays): node (face, layer) is at layer * n_faces + face,
 * so adjacent threads read adjacent addresses. All device data are float32. Only the
 * HIP and CUDA builds compile this backend, and no simulator code calls it. The
 * simulator uses the OpenCL solver (thermal_opencl.h).
 */

#include "gpu_config.h"
#include "gpu_memory.h"
#include "gpu_utils.h"
#include <cstddef>
#include <vector>
#include <memory>
#include "../constants/stefan_boltzmann.h"  // ptm::kStefanBoltzmann

namespace gpu {

/**
 * @brief Settings for ThermalGPUSolver.
 */
struct ThermalGPUConfig {
    int block_size = 256;            // Threads per block
    bool use_shared_memory = false;  // Not read
    bool async_transfers = true;     // Not read (all copies are synchronous)
    int streams = 2;                 // HIP or CUDA streams created. Kernels use only the first
    float convergence_tol = 0.1f;    // Not read
    // Print setup messages and the host fallback warning
    bool verbose = false;
};

/**
 * @brief Batched Crank-Nicolson solver for the face columns on one HIP or CUDA device.
 *
 * Each step evaluates k(T), cp(T) and kappa = k/(rho cp) at the start-of-step
 * temperatures, then solves one tridiagonal Crank-Nicolson system per column with the
 * Thomas algorithm (launchCombinedThermalKernel in thermal_kernels.h). Call order:
 * initialize(), uploadMeshData(), setMaterialParams(), uploadInitialTemperature(),
 * then uploadFlux() and advanceTimestep() for each step, and downloadSurfaceTemps()
 * or downloadAllTemps() to read the state.
 *
 * @note The boundary conditions and the upper-link conductance differ from the CPU
 *       solver (thermal_model.h) and from persistentThermalKernel, the OpenCL kernel the
 *       simulator runs. See launchCombinedThermalKernel.
 * @note With no usable device (none found, or the memory estimate exceeds 0.85 times the
 *       device's total memory), the buffers live on the host and advanceTimestep() leaves
 *       the temperatures unchanged without an error.
 */
class ThermalGPUSolver {
public:
    /**
     * @brief Construct a solver. No device memory is allocated until initialize().
     *
     * @param n_faces  Number of mesh faces
     * @param n_layers Number of depth nodes per face. The kernels return without
     *                 updating any column when n_layers > MAX_REGISTER_LAYERS (64).
     * @param config   Solver settings
     */
    ThermalGPUSolver(size_t n_faces, size_t n_layers,
                     const ThermalGPUConfig& config = ThermalGPUConfig());

    ~ThermalGPUSolver();

    // No copy
    ThermalGPUSolver(const ThermalGPUSolver&) = delete;
    ThermalGPUSolver& operator=(const ThermalGPUSolver&) = delete;

    /**
     * @brief Allocate the buffers and create the streams.
     *
     * The buffers go on the device when gpu_config reports one and the estimate of
     * estimateThermalMemory() fits in gpu_config.available_memory, which is 0.85 times
     * the device's total memory, not its free memory. Otherwise they go on the host
     * (see the class note). A second call does nothing.
     *
     * @param gpu_config Device description from initializeGPU()
     * @return true in every case, including the host fallback.
     */
    bool initialize(const GPUConfig& gpu_config);

    /**
     * @brief Copy the grid and the material and boundary properties to the buffers.
     *
     * Call after initialize() and before the first step. Per-node arrays are
     * layer-major, index layer * n_faces + face.
     *
     * @param z_grid     Node depths [m], length n_layers, shared by all faces.
     *                   The kernels take every spacing from these values.
     * @param dz         Spacing z[i+1] - z[i] [m], length n_layers - 1. Not read by the kernels.
     * @param g1         Stencil coefficient 1/(dz_minus dz_avg) [m^-2], length n_layers.
     *                   Not read by the kernels.
     * @param g2         Stencil coefficient 1/(dz_plus dz_avg) [m^-2], length n_layers.
     *                   Not read by the kernels.
     * @param rho        Density [kg m^-3], length n_faces * n_layers
     * @param kc         Contact (solid) conductivity kc in k = kc (1 + R350 T^3)
     *                   [W m^-1 K^-1], length n_faces * n_layers
     * @param emissivity Surface emissivity, length n_faces
     * @param albedo     Surface albedo, length n_faces. Not read by the kernels.
     * @param T_deep     Bottom temperature [K], length n_faces, used where |Qb| <= 1e-10
     * @param Qb         Heat flux into the column through the bottom [W m^-2], length n_faces
     * @throws std::runtime_error if initialize() has not run.
     */
    void uploadMeshData(
        const std::vector<float>& z_grid,
        const std::vector<float>& dz,
        const std::vector<float>& g1,
        const std::vector<float>& g2,
        const std::vector<float>& rho,
        const std::vector<float>& kc,
        const std::vector<float>& emissivity,
        const std::vector<float>& albedo,
        const std::vector<float>& T_deep,
        const std::vector<float>& Qb);

    /**
     * @brief Set the temperature laws for k and cp and the Stefan-Boltzmann constant.
     *
     * k = kc (1 + R350 T^3) (Hayne et al., 2017, Eq. A4) and
     * cp = cp0 + cp_coeffs[0] T + cp_coeffs[1] T^2 + ..., evaluated by Horner's rule.
     *
     * @param cp0       Constant term of cp(T) [J kg^-1 K^-1]
     * @param cp_coeffs Coefficients of T, T^2, ... Empty gives cp = cp0.
     * @param R350      chi/350^3 [K^-3], 0 for a temperature-independent k
     * @param sigma     Stefan-Boltzmann constant [W m^-2 K^-4]
     * @note Call after initialize(). The coefficient buffer is placed on the device
     *       only if the state buffers already are.
     */
    void setMaterialParams(
        float cp0,
        const std::vector<float>& cp_coeffs,
        float R350,
        float sigma = static_cast<float>(ptm::kStefanBoltzmann));

    /**
     * @brief Copy the starting temperatures to the state buffer.
     *
     * @param T_initial Temperatures [K], length n_faces * n_layers, layer-major
     * @throws std::runtime_error if initialize() has not run.
     */
    void uploadInitialTemperature(const std::vector<float>& T_initial);

    /**
     * @brief Copy the absorbed surface flux for the next step.
     *
     * @param flux Absorbed flux [W m^-2], length n_faces. Used as is (no albedo applied).
     * @throws std::runtime_error if initialize() has not run.
     */
    void uploadFlux(const std::vector<float>& flux);

    /**
     * @brief Advance every column by one step.
     *
     * Launches the material update kernel and then the combined kernel, which
     * evaluates the properties again and solves the Crank-Nicolson system. Both
     * launches go to the first stream.
     *
     * @param dt Step length [s]
     * @throws std::runtime_error if initialize() has not run.
     */
    void advanceTimestep(float dt);

    /**
     * @brief Copy the surface temperatures (layer 0) to the host.
     *
     * The whole state buffer is copied and the first n_faces values are kept.
     *
     * @param T_surface Output, resized to n_faces [K]
     */
    void downloadSurfaceTemps(std::vector<float>& T_surface);

    /**
     * @brief Copy all temperatures to the host.
     *
     * @param T_all Output [K], length n_faces * n_layers, layer-major
     */
    void downloadAllTemps(std::vector<float>& T_all);

    /**
     * @brief Block until all work queued on the solver's streams has finished.
     */
    void synchronize();

    /// Elapsed time of the last advanceTimestep() [ms], from events on the first stream.
    float getLastKernelTimeMs() const { return last_kernel_time_ms_; }

    /// True after initialize().
    bool isReady() const { return initialized_; }

    /// Number of faces.
    size_t numFaces() const { return n_faces_; }

    /// Number of depth nodes per face.
    size_t numLayers() const { return n_layers_; }

private:
    size_t n_faces_;
    size_t n_layers_;
    ThermalGPUConfig config_;

    bool initialized_ = false;
    float last_kernel_time_ms_ = 0.0f;

    // Device (or host fallback) buffers, layer-major
    ThermalSoABuffers buffers_;

#if PTM_GPU_ENABLED
    std::vector<gpuStream_t> streams_;
#endif

    std::unique_ptr<GPUTimer> timer_;

    // Launch the combined property update and column solve, one thread per face
    void launchThermalKernel(float dt);

    // Launch the property update, one thread per node
    void launchMaterialUpdateKernel();
};

/**
 * @brief Run ThermalGPUSolver over a sequence of absorbed fluxes.
 *
 * Builds the solver on the device from initializeGPU(), steps from times[t] to
 * times[t+1] under flux_per_timestep[t], and records the surface temperatures after
 * each step. Every face gets Qb = 0, so the bottom node is held at a fixed
 * temperature, and that temperature is T_initial at the bottom node of face 0 for
 * every face.
 *
 * @param n_faces           Number of mesh faces
 * @param n_layers          Depth nodes per face, >= 2
 * @param flux_per_timestep Absorbed flux [W m^-2], one vector of length n_faces per time
 * @param times             Times [s], at least one
 * @param z_grid            Node depths [m], length n_layers
 * @param rho               Density [kg m^-3], length n_faces * n_layers, layer-major
 * @param kc                Contact conductivity [W m^-1 K^-1], length n_faces * n_layers
 * @param emissivity        Surface emissivity, length n_faces
 * @param T_initial         Starting temperatures [K], length n_faces * n_layers
 * @param cp0               Constant term of cp(T) [J kg^-1 K^-1]
 * @param cp_coeffs         Coefficients of T, T^2, ... in cp(T)
 * @param R350              chi/350^3 [K^-3]
 * @param surface_temps_out Output [K]. Entry t (t < n_timesteps - 1) is the surface
 *                          state at times[t+1]. The last entry repeats the final state.
 * @param config            Solver settings
 * @return true. initialize() does not fail, so the host fallback of the
 *         ThermalGPUSolver class note also returns true with the temperatures unchanged.
 */
bool runBatchedThermalGPU(
    size_t n_faces,
    size_t n_layers,
    const std::vector<std::vector<float>>& flux_per_timestep,
    const std::vector<double>& times,
    const std::vector<float>& z_grid,
    const std::vector<float>& rho,
    const std::vector<float>& kc,
    const std::vector<float>& emissivity,
    const std::vector<float>& T_initial,
    float cp0,
    const std::vector<float>& cp_coeffs,
    float R350,
    std::vector<std::vector<float>>& surface_temps_out,
    const ThermalGPUConfig& config = ThermalGPUConfig());

}  // namespace gpu
