#pragma once

/**
 * @file thermal_gpu_pool.h
 * @brief Pool of long-lived ThermalOpenCLSolver instances, one per OpenCL device.
 *
 * The pool creates and initializes one solver per device at construction and reuses
 * it for every batch. Batches are assigned to devices in round-robin order and run on
 * std::async threads. A per-device mutex serializes the batches on one device, and
 * batches on different devices run in parallel. Each device's OpenCL context is
 * created once because repeated context creation and release has hung the macOS
 * OpenCL driver for AMD GPUs.
 *
 * ptm_thermal_sim uses the pool when the device count is not 1, when device ids are
 * given, or (on the selected-faces path) when the caller passes a pool in. Otherwise
 * it runs a single solver without the pool.
 */

#ifdef PTM_GPU_OPENCL

#include "opencl_config.h"
#include "thermal_opencl.h"

#include <chrono>
#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <vector>

namespace gpu {
namespace opencl {

/**
 * @brief Settings for ThermalGPUDevicePool.
 */
struct ThermalGPUPoolConfig {
    /// Devices the pool owns, one solver each. Must not be empty.
    std::vector<OpenCLDeviceInfo> devices;

    /// Face capacity of every solver. Buffers are allocated once at this size and
    /// submit() rejects larger batches. Must be > 0.
    size_t max_n_faces = 0;

    /// Depth nodes per face, a buffer dimension of every solver. Must be > 0.
    size_t n_layers = 0;

    /// OpenCL settings passed to every solver (work-group size, kernel path).
    ThermalOpenCLConfig solver_config;

    /// Minimum time [ms] from the end of one batch to the start of the next on the
    /// same device. 0 disables it. A pause between batches reduces the rate of
    /// macOS GPU watchdog resets (gpusKillClientExt) under long sustained kernel load.
    int inter_batch_pause_ms = 0;

    /// Print the device list at construction and a message for each failed batch.
    bool verbose = false;
};

/**
 * @brief Multi-device pool of long-lived ThermalOpenCLSolver instances.
 *
 * submit() returns a future that resolves when the batch has finished on its device.
 * The callable receives the solver pinned to that device, with its active face count
 * set to the batch size, and must size its uploads to match.
 */
class ThermalGPUDevicePool {
public:
    /// Create and initialize one solver per entry of cfg.devices. Throws
    /// std::runtime_error if cfg.devices is empty, max_n_faces or n_layers is 0, or
    /// a solver fails to initialize. The worker threads hold raw pointers into the
    /// pool, so the pool must outlive every future that submit() returns.
    explicit ThermalGPUDevicePool(ThermalGPUPoolConfig cfg);
    ~ThermalGPUDevicePool();

    ThermalGPUDevicePool(const ThermalGPUDevicePool&) = delete;
    ThermalGPUDevicePool& operator=(const ThermalGPUDevicePool&) = delete;

    /// Number of devices the pool dispatches across.
    size_t numDevices() const noexcept { return slots_.size(); }

    /// Face capacity of each solver (cfg.max_n_faces). submit() rejects larger batches.
    size_t capacity() const noexcept { return cfg_.max_n_faces; }

    /// Depth nodes per face the pool was sized for (cfg.n_layers). A caller reusing
    /// a pool must check that it matches its own layer count.
    size_t nLayers() const noexcept { return cfg_.n_layers; }

    /// Device of slot i. Throws std::out_of_range if i >= numDevices().
    const OpenCLDeviceInfo& deviceAt(size_t i) const { return slots_.at(i)->handle; }

    /**
     * @brief Run a batch on the next device in round-robin order.
     *
     * The device is chosen when submit() is called, not when a device becomes idle.
     * A batch assigned to a busy device waits for that device's mutex. The worker
     * then waits out inter_batch_pause_ms, calls
     * solver.setActiveFaceCount(n_faces_in_batch) so kernels act on the first
     * n_faces_in_batch faces of the buffers, and calls work(solver, device_idx).
     * Exceptions thrown by work are caught, printed and reported as false.
     *
     * @param n_faces_in_batch Faces in the batch, <= capacity(). 0 makes
     *                         setActiveFaceCount select the full capacity.
     * @param work             Callable bool(ThermalOpenCLSolver&, size_t device_idx)
     * @return A future holding true if work returned true, false if it returned false
     *         or threw, or if the batch was rejected (batch larger than capacity).
     */
    std::future<bool> submit(
        size_t n_faces_in_batch,
        std::function<bool(ThermalOpenCLSolver&, size_t)> work);

private:
    struct DeviceSlot {
        OpenCLDeviceInfo handle;
        std::unique_ptr<ThermalOpenCLSolver> solver;
        std::mutex       mtx;        // serializes batches on this device
        std::chrono::steady_clock::time_point last_finish_{};
        bool             healthy = true;
    };

    /// Next slot in round-robin order, skipping slots marked unhealthy. Takes mtx_.
    /// No code in this file clears DeviceSlot::healthy, so every slot stays eligible.
    size_t pickNextDeviceIdx();

    ThermalGPUPoolConfig            cfg_;
    std::vector<std::unique_ptr<DeviceSlot>> slots_;
    std::mutex                      mtx_;          // protects next_idx_
    size_t                          next_idx_ = 0;
};

}  // namespace opencl
}  // namespace gpu

#endif  // PTM_GPU_OPENCL
