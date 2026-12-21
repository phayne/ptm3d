#pragma once

/**
 * @file radiosity_gpu_pool.h
 * @brief Pool of RadiosityOpenCLSolver instances, one per GPU.
 *
 * Each device holds a persistent solver loaded once with the view-factor
 * matrix, the face properties and the row normalization. Batches are assigned
 * to devices in round-robin order. Batches on one device run one at a time
 * under a per-device mutex, and different devices run in parallel.
 *
 * With warm_start off (as RadiositySolver configures the pool), the solve for
 * each timestep depends only on its own inputs (T, Q) and the static data.
 * Devices of the same model therefore give the same result for a timestep.
 * Devices of different models can differ at float32 round-off, because each
 * device compiles the kernels with relaxed-math options. RadiositySolver uses
 * the pool only when two or more devices are selected, and the single-device
 * solver directly otherwise.
 */

#ifdef PTM_GPU_OPENCL

#include "opencl_config.h"
#include "radiosity_opencl.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace gpu {
namespace opencl {

/**
 * @brief Configuration for RadiosityGPUDevicePool.
 */
struct RadiosityGPUPoolConfig {
    /// Selected device handles, one entry per device the pool will own.
    /// If empty, initialize() and submit() report an error and fail.
    std::vector<OpenCLDeviceInfo> devices;

    /// Minimum time [ms] between the end of one batch and the start of the
    /// next on the same device. 0 = no pause. A mitigation for GPU hangs
    /// (`gpusKillClientExt`) under sustained kernel load on macOS with AMD GPUs.
    int inter_batch_pause_ms = 0;

    bool verbose = false;
};

/**
 * @brief Multi-device pool of RadiosityOpenCLSolver instances.
 *
 * Construct with the devices, call initialize() to create one solver per
 * device, then uploadStaticData() to copy the matrix and face data to every
 * device. Each submit() runs a callback asynchronously on the next device in
 * round-robin order, with that device's solver, which the callback may use
 * for solve() or solveTwoBandFused().
 */
class RadiosityGPUDevicePool {
public:
    using BatchCallback = std::function<bool(RadiosityOpenCLSolver&, size_t)>;

    explicit RadiosityGPUDevicePool(RadiosityGPUPoolConfig cfg);
    ~RadiosityGPUDevicePool();

    RadiosityGPUDevicePool(const RadiosityGPUDevicePool&) = delete;
    RadiosityGPUDevicePool& operator=(const RadiosityGPUDevicePool&) = delete;

    /// Create one persistent RadiosityOpenCLSolver on each device. Call once
    /// before uploadStaticData() and submit(). Returns false at the first
    /// device that fails to initialize.
    bool initialize(size_t n_faces, const RadiosityOpenCLConfig& solver_cfg);

    /// Replicate the CSR view-factor matrix, face properties and the
    /// view-factor row normalization to every initialized device.
    ///
    /// @param csr_values float32 CSR values, the device format. Each device
    ///        uploads them from the caller's array, with no host copy.
    /// @param csr_col_indices Column index of each non-zero.
    /// @param csr_row_ptrs Row pointers, n_faces + 1 entries.
    /// @param emissivity IR emissivity per face.
    /// @param reflectivity IR reflectivity 1 - emissivity per face.
    /// @param row_norm Per-face 1/max(1, sum_j F_ij), applied inside each
    ///        device's Jacobi iteration. Pass an empty vector to leave every
    ///        device at the seed of 1.0 (F unscaled).
    /// @param emissivity_vis Visible-band absorptivity 1 - A_i. Pass empty (the
    ///        default) for a gray run. Passing it enables solveTwoBandFused() on
    ///        every device. An upload failure on any device fails the whole
    ///        pool, so no device runs with different static data from the others.
    /// @param reflectivity_vis Visible-band reflectivity A_i (paired with the above).
    /// @return false if any device upload fails.
    bool uploadStaticData(
        const std::vector<float>& csr_values,
        const std::vector<int>& csr_col_indices,
        const std::vector<int64_t>& csr_row_ptrs,
        const std::vector<float>& emissivity,
        const std::vector<float>& reflectivity,
        const std::vector<float>& row_norm = {},
        const std::vector<float>& emissivity_vis = {},
        const std::vector<float>& reflectivity_vis = {});

    /// float64 overload for callers holding a ViewFactorMatrix. Each device
    /// narrows the values itself (RadiosityOpenCLSolver's float64 overload),
    /// so the host holds at most one device's narrowed copy at a time.
    bool uploadStaticData(
        const std::vector<double>& csr_values,
        const std::vector<int>& csr_col_indices,
        const std::vector<int64_t>& csr_row_ptrs,
        const std::vector<float>& emissivity,
        const std::vector<float>& reflectivity,
        const std::vector<float>& row_norm = {},
        const std::vector<float>& emissivity_vis = {},
        const std::vector<float>& reflectivity_vis = {});

    /// Number of devices the pool dispatches across.
    size_t numDevices() const noexcept { return slots_.size(); }

    /// Device handle of pool slot i.
    const OpenCLDeviceInfo& deviceAt(size_t i) const {
        return slots_.at(i)->handle;
    }

    /**
     * @brief Submit a batch of work to the next device in round-robin order.
     *
     * The work callable is `bool(RadiosityOpenCLSolver&, size_t device_idx)`
     * and runs on its own thread (std::async). Devices are taken in round-robin
     * order, skipping unhealthy ones. If all are unhealthy one is taken anyway
     * and the batch runs if that device still has a solver. Batches on the same
     * device run one at a time, separated by at least inter_batch_pause_ms, and
     * batches on different devices run in parallel. An exception thrown by the
     * callable is caught, reported and returned as false.
     *
     * @param work Callback run with the device's solver and its pool index.
     * @return future<bool>, true if the callable returned true.
     */
    std::future<bool> submit(BatchCallback work);

private:
    struct DeviceSlot {
        OpenCLDeviceInfo handle;
        std::unique_ptr<RadiosityOpenCLSolver> solver;
        std::mutex       mtx;        // serializes batches on this device
        std::chrono::steady_clock::time_point last_finish_{};
        bool             healthy = true;
    };

    /// Round-robin index of the next healthy device. Takes mtx_.
    size_t pickNextDeviceIdx();

    /// Shared body of both uploadStaticData() overloads. `upload_csr` calls the
    /// matching uploadViewFactors() overload on one device.
    bool uploadStaticDataCommon(
        const std::function<void(RadiosityOpenCLSolver&)>& upload_csr,
        const std::vector<float>& emissivity,
        const std::vector<float>& reflectivity,
        const std::vector<float>& row_norm,
        const std::vector<float>& emissivity_vis,
        const std::vector<float>& reflectivity_vis);

    RadiosityGPUPoolConfig                    cfg_;
    std::vector<std::unique_ptr<DeviceSlot>>  slots_;
    std::mutex                                mtx_;          // protects next_idx_
    size_t                                    next_idx_ = 0;
    bool                                      initialized_ = false;
    bool                                      static_data_uploaded_ = false;
};

}  // namespace opencl
}  // namespace gpu

#endif  // PTM_GPU_OPENCL
