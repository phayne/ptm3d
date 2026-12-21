#pragma once

/**
 * @file bvh_gpu_pool.h
 * @brief Shadow-ray tracing spread over several OpenCL devices.
 *
 * BVHGPUPool owns one BVHRayTracer per device and replicates the mesh and
 * the BVH on each. A trace call splits the rays into contiguous slices of
 * near-equal size, one per healthy device, and runs the slices concurrently
 * with std::async. With one device the whole batch runs on the calling
 * thread. Each ray is traced independently of the others in its batch.
 */

#ifdef PTM_GPU_OPENCL

#include "opencl_config.h"
#include "bvh_opencl.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace gpu {
namespace opencl {

/**
 * @brief Pool of BVHRayTracer instances, one per OpenCL device.
 *
 * A per-device mutex serializes the dispatches on one device.
 */
class BVHGPUPool {
public:
    /**
     * @brief Pool over the given devices. Tracers are created by initialize().
     *
     * @param devices              Devices, in the order slices are assigned
     * @param inter_batch_pause_ms Smallest time from the end of one dispatch on
     *                             a device to the start of the next one there
     *                             [ms], <= 0 for none
     * @param verbose              Print the device list after initialize()
     */
    explicit BVHGPUPool(std::vector<OpenCLDeviceInfo> devices,
                       int inter_batch_pause_ms = 0,
                       bool verbose = false);
    ~BVHGPUPool();

    BVHGPUPool(const BVHGPUPool&) = delete;
    BVHGPUPool& operator=(const BVHGPUPool&) = delete;

    /// Build one BVHRayTracer per device. Drops devices that fail to
    /// initialize. Returns true if at least one device succeeded.
    bool initialize();

    /// Upload the mesh to every healthy device. A device whose upload throws
    /// is dropped and the call returns false. BVHRayTracer::uploadMesh reports
    /// an OpenCL error without throwing, so that device stays in the pool (see
    /// BVHRayTracer::uploadMesh for what its next trace does).
    bool uploadMesh(const std::vector<std::array<double, 3>>& vertices,
                    const std::vector<std::array<int, 3>>& indices);
    bool uploadMesh(const std::vector<std::array<float, 3>>& vertices,
                    const std::vector<std::array<uint32_t, 3>>& indices);

    /// Upload the BVH to every healthy device, with the same drop rule.
    /// BVHRayTracer::uploadBVH throws only for an uninitialized tracer or an
    /// empty tree.
    bool uploadBVH(const BVHBuilder& bvh);

    /// True if at least one healthy device has an initialized tracer. Mesh and
    /// BVH upload are not checked. A device that never received them throws on
    /// its first trace.
    bool isReady() const noexcept;

    /// Number of healthy devices.
    size_t numDevices() const noexcept;

    /// Device of slot i in construction order, healthy or not. Throws
    /// std::out_of_range if i is out of range.
    const OpenCLDeviceInfo& deviceAt(size_t i) const;

    /// Stats summed over the devices that still have a tracer. Times are sums
    /// over devices, not wall time.
    BVHRayTracer::Stats getAggregatedStats() const;

    /// Free every device tracer's host-side scratch (see BVHRayTracer).
    void releaseHostScratch();

    /// Trace rays to infinity (tmax = 1e10) across the healthy devices.
    /// occluded_out is resized to the ray count. Each device gets one
    /// contiguous range of rays.
    void traceShadowRays(const std::vector<float>& ray_org_x,
                         const std::vector<float>& ray_org_y,
                         const std::vector<float>& ray_org_z,
                         const std::vector<float>& ray_dir_x,
                         const std::vector<float>& ray_dir_y,
                         const std::vector<float>& ray_dir_z,
                         std::vector<uint8_t>& occluded_out);

    /// Per-ray far limit, as BVHRayTracer::traceShadowRays.
    void traceShadowRays(const std::vector<float>& ray_org_x,
                         const std::vector<float>& ray_org_y,
                         const std::vector<float>& ray_org_z,
                         const std::vector<float>& ray_dir_x,
                         const std::vector<float>& ray_dir_y,
                         const std::vector<float>& ray_dir_z,
                         const std::vector<float>& ray_tmax,
                         std::vector<uint8_t>& occluded_out);

    /// Per-ray near limit, source facet and rise filter, as
    /// BVHRayTracer::traceShadowRaysEx. Throws std::runtime_error if the arrays
    /// differ in size, no device is healthy, or any slice fails. A failed slice
    /// does not drop its device.
    void traceShadowRaysEx(const std::vector<float>& ray_org_x,
                           const std::vector<float>& ray_org_y,
                           const std::vector<float>& ray_org_z,
                           const std::vector<float>& ray_dir_x,
                           const std::vector<float>& ray_dir_y,
                           const std::vector<float>& ray_dir_z,
                           const std::vector<float>& ray_tmin,
                           const std::vector<float>& ray_tmax,
                           const std::vector<int32_t>& ray_skip_prim,
                           const std::vector<float>& ray_dir_dot_n,
                           const std::vector<float>& ray_h_eps,
                           std::vector<uint8_t>& occluded_out);

    /// Array-of-structs float64 rays, rounded to float32 and traced to
    /// infinity. A size mismatch prints a message and returns an empty
    /// result without throwing.
    void traceShadowRays(const std::vector<std::array<double, 3>>& origins,
                         const std::vector<std::array<double, 3>>& directions,
                         std::vector<uint8_t>& occluded_out);

private:
    // One device: its tracer, the mutex for its dispatches and the end time of
    // its last dispatch. healthy is false after a failed initialize or upload.
    struct DeviceSlot {
        OpenCLDeviceInfo            handle{};
        std::unique_ptr<BVHRayTracer> tracer;
        std::mutex                  mtx;
        std::chrono::steady_clock::time_point last_finish_{};
        bool                        healthy = true;
    };

    int  inter_batch_pause_ms_;
    bool verbose_;
    std::vector<std::unique_ptr<DeviceSlot>> slots_;

    /// Indices of the healthy slots that have a tracer, in construction order.
    std::vector<size_t> healthyIndices() const;
};

}  // namespace opencl
}  // namespace gpu

#endif  // PTM_GPU_OPENCL
