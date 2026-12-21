#pragma once

/**
 * @file bvh_opencl.h
 * @brief OpenCL shadow-ray tracer on a binary bounding volume hierarchy (BVH).
 *
 * BVHBuilder builds a binary BVH on the CPU with the binned surface area
 * heuristic (SAH). BVHRayTracer uploads the mesh and the BVH to one OpenCL
 * device as structure-of-arrays buffers and answers any-hit occlusion queries
 * in float32. BVHGPUPool (bvh_gpu_pool.h) spreads the queries over several
 * devices. IlluminationModel uses its CPU Embree path when no device is ready.
 */

#ifdef PTM_GPU_OPENCL

#include "opencl_config.h"
#include <vector>
#include <array>
#include <memory>
#include <string>
#include <cstdint>

namespace gpu {
namespace opencl {

/**
 * @brief Node of the binary BVH, as built on the CPU and stored in the cache file.
 *
 * An internal node has tri_count = 0 and two children. A leaf has
 * tri_count > 0 and owns tri_indices[tri_start, tri_start + tri_count).
 * Node 0 is the root, so a child index of 0 means no child. Bounds are in the
 * frame and units of the vertices passed to BVHBuilder::build. The struct is
 * 40 bytes with no padding and is written to the cache file as is.
 */
struct BVHNode {
    std::array<float, 3> min_bound;
    std::array<float, 3> max_bound;
    uint32_t left_child;      // Index of left child (0 = invalid for leaves)
    uint32_t right_child;     // Index of right child (0 = invalid for leaves)
    uint32_t tri_start;       // First triangle index in tri_indices array (for leaves)
    uint32_t tri_count;       // Triangle count (0 = internal node, >0 = leaf)
};

/**
 * @brief Build parameters of BVHBuilder.
 *
 * Every field except verbose enters BVHBuilder::contentKey.
 * @note The shadow kernel's traversal stack has 64 entries, which holds any
 * tree of depth up to 63. A deeper tree can make a traversal report a stack
 * overflow, which BVHRayTracer::traceShadowRaysEx turns into an exception.
 */
struct BVHConfig {
    int max_triangles_per_leaf = 4;    // Max triangles before subdivision
    int max_depth = 32;                 // Maximum BVH depth
    bool use_sah = true;                // Use Surface Area Heuristic
    int sah_bins = 12;                  // Number of SAH bins
    float traversal_cost = 1.0f;        // Cost of BVH node traversal
    float intersection_cost = 1.0f;     // Cost of triangle intersection
    bool verbose = false;               // Print build statistics
};

/**
 * @brief Binary BVH built on the CPU with the binned SAH, with a keyed cache file.
 *
 * Each axis is divided into sah_bins bins over the centroid bounds of the
 * node, and the node is split at the bin boundary of least cost
 * C_t + C_i (N_L A_L + N_R A_R) / A_P, where N is a triangle count and A a box
 * surface area. When SAH is off, or no split costs less than a leaf (N C_i),
 * the node is split at the centroid median along the longest axis of its box.
 * Recursion stops at max_triangles_per_leaf triangles or at max_depth.
 */
class BVHBuilder {
public:
    BVHBuilder() = default;

    /**
     * @brief Build the tree, replacing any previous one.
     *
     * @param vertices Vertex positions (float32)
     * @param indices  Vertex indices of each triangle. The position of a triangle
     *                 in this list is its facet index, the index that
     *                 ray_skip_prim of traceShadowRaysEx refers to.
     * @param config   Build parameters
     */
    void build(const std::vector<std::array<float, 3>>& vertices,
               const std::vector<std::array<uint32_t, 3>>& indices,
               const BVHConfig& config = BVHConfig());

    /// Build from float64 vertices and int indices, rounded to float32 and uint32.
    void build(const std::vector<std::array<double, 3>>& vertices,
               const std::vector<std::array<int, 3>>& indices,
               const BVHConfig& config = BVHConfig());

    // Accessors
    const std::vector<BVHNode>& nodes() const { return nodes_; }
    const std::vector<uint32_t>& triIndices() const { return tri_indices_; }
    size_t numNodes() const { return nodes_.size(); }
    size_t numTriangles() const { return num_triangles_; }
    bool isEmpty() const { return nodes_.empty(); }

    /**
     * @brief Content key of a BVH build (64-bit FNV-1a hash).
     *
     * Hashes the file-format magic, sizeof(BVHNode), the vertex and triangle
     * counts, the float32 vertices and uint32 indices as passed to build(),
     * the scene origin offset, and the BVHConfig fields. A cached tree is
     * valid only for the geometry it was built from. A matching triangle
     * count is not enough: a tree built for other vertices bounds other
     * triangles, and traversal would then miss real occluders.
     *
     * @param vertices     Vertex positions (float32), as passed to build()
     * @param indices      Vertex indices of each triangle
     * @param config       Build parameters (verbose is not hashed)
     * @param scene_offset Origin offset of the frame of the vertices (hashed only)
     * @return The 64-bit key.
     */
    static uint64_t contentKey(const std::vector<std::array<float, 3>>& vertices,
                               const std::vector<std::array<uint32_t, 3>>& indices,
                               const std::array<double, 3>& scene_offset,
                               const BVHConfig& config);

    /**
     * @brief Write the tree to a cache file.
     *
     * Layout, in native byte order: the magic "BVH2" (uint32), the content
     * key (uint64, see contentKey), the node, triangle and index counts
     * (uint32 each), the BVHNode array (40 bytes per node), then the
     * tri_indices array (uint32).
     *
     * @param filename    Cache file path
     * @param content_key Key from contentKey(), stored after the magic
     * @return false on any write error.
     */
    bool write(const std::string& filename, uint64_t content_key) const;

    /**
     * @brief Read a cached tree only if it was built from the same content.
     *
     * The builder is left empty when the file is missing, is not a cache
     * file, is the unkeyed "BVH1" format, carries a different content key or
     * triangle count, or is truncated. `why` names the reason.
     *
     * @param filename           Cache file path
     * @param expected_key       Key from contentKey() for the current content
     * @param expected_triangles Triangle count of the current mesh
     * @param why                Receives the reason for a rejection, may be null
     * @return true if the tree was read.
     */
    bool read(const std::string& filename, uint64_t expected_key,
              size_t expected_triangles, std::string* why);

private:
    std::vector<BVHNode> nodes_;
    std::vector<uint32_t> tri_indices_;  // Reordered triangle indices for leaves
    size_t num_triangles_ = 0;

    // Bounds and centroid of one triangle during the build
    struct BuildPrimitive {
        std::array<float, 3> centroid;
        std::array<float, 3> min_bound;
        std::array<float, 3> max_bound;
        uint32_t index;
    };

    uint32_t buildRecursive(std::vector<BuildPrimitive>& primitives,
                            size_t start, size_t end,
                            int depth, const BVHConfig& config);

    // One SAH bin: triangle count and the union of their bounds
    struct SAHBucket {
        int count = 0;
        std::array<float, 3> min_bound = {{1e30f, 1e30f, 1e30f}};
        std::array<float, 3> max_bound = {{-1e30f, -1e30f, -1e30f}};
    };

    float evaluateSAH(const std::vector<BuildPrimitive>& primitives,
                      size_t start, size_t end,
                      int axis, float split_pos,
                      const std::array<float, 3>& node_min,
                      const std::array<float, 3>& node_max,
                      const BVHConfig& config);

    static float surfaceArea(const std::array<float, 3>& min_b,
                             const std::array<float, 3>& max_b);

    static constexpr uint32_t BVH_MAGIC_V1 = 0x31485642; // "BVH1": unkeyed, rejected
    static constexpr uint32_t BVH_MAGIC = 0x32485642;    // "BVH2": content-keyed
};

/**
 * @brief Any-hit shadow-ray tracer on one OpenCL device.
 *
 * The mesh is held as nine float32 arrays (x, y, z of the three vertices of
 * each triangle) and the BVH as structure-of-arrays node buffers. One work
 * item traces one ray, depth first with the nearer child first, and stops at
 * the first hit that blocks. The triangle test is the watertight test of
 * Woop, Benthin and Wald (2013), and the program is compiled without
 * floating-point contraction, so a ray cannot pass between two triangles that
 * share an edge. With PTM_BVH_HOST_KERNEL=1 the same kernel text runs on the
 * host instead (test use).
 */
class BVHRayTracer {
public:
    BVHRayTracer();
    ~BVHRayTracer();

    BVHRayTracer(const BVHRayTracer&) = delete;
    BVHRayTracer& operator=(const BVHRayTracer&) = delete;

    /**
     * @brief Create an OpenCL context on the default device and build the kernel.
     * @return true if the context and the kernel build succeeded
     */
    bool initialize();

    /**
     * @brief Same as initialize(), on the given device.
     *
     * BVHGPUPool uses this to place one tracer on each device.
     *
     * @param device_handle Device from OpenCLContext::enumerateGPUs()
     * @return true if the context and the kernel build succeeded
     */
    bool initialize(const OpenCLDeviceInfo& device_handle);

    /// True after a successful initialize(). Mesh and BVH upload are not checked.
    bool isAvailable() const { return initialized_; }

    /**
     * @brief Copy the triangle vertices to the device.
     *
     * Call once per mesh, after initialize(). An OpenCL error is printed and
     * ends the upload without an exception. The mesh is marked uploaded only by
     * a complete upload and the mark is not cleared when an upload starts, so a
     * failed first upload makes the next trace throw, but a failed later upload
     * leaves the tracer reporting ready with released buffers.
     *
     * @param vertices Vertex positions (float32), in the frame of the rays
     * @param indices  Vertex indices of each triangle
     */
    void uploadMesh(const std::vector<std::array<float, 3>>& vertices,
                    const std::vector<std::array<uint32_t, 3>>& indices);

    /// Upload float64 vertices and int indices, rounded to float32 and uint32.
    void uploadMesh(const std::vector<std::array<double, 3>>& vertices,
                    const std::vector<std::array<int, 3>>& indices);

    /**
     * @brief Copy the BVH to the device as structure-of-arrays buffers.
     *
     * Node bounds, children and leaf ranges go to one array per field, and
     * the leaf triangle list to one uint32 array. Throws if the tracer is not
     * initialized or the tree is empty. An OpenCL error is printed and ends the
     * upload without an exception, with the same consequences as in uploadMesh.
     *
     * @param bvh Tree built by BVHBuilder from the same indices
     */
    void uploadBVH(const BVHBuilder& bvh);

    /**
     * @brief Trace rays to infinity: occluded_out[i] = 1 if ray i is blocked, 0 if not.
     *
     * Same as the overload with per-ray tmax, with tmax = 1e10 for every ray.
     *
     * @param ray_org_x,ray_org_y,ray_org_z Ray origins, in the frame of the mesh
     * @param ray_dir_x,ray_dir_y,ray_dir_z Ray directions. Hit distances t are
     *        in units of the direction length.
     * @param occluded_out Resized to the ray count
     */
    void traceShadowRays(const std::vector<float>& ray_org_x,
                         const std::vector<float>& ray_org_y,
                         const std::vector<float>& ray_org_z,
                         const std::vector<float>& ray_dir_x,
                         const std::vector<float>& ray_dir_y,
                         const std::vector<float>& ray_dir_z,
                         std::vector<uint8_t>& occluded_out);

    /**
     * @brief Trace rays with a per-ray far limit, for visibility between two points.
     *
     * A hit beyond ray_tmax[i] does not block ray i. For a target at
     * distance d, pass tmax slightly below d. The near limit is kLegacyTmin.
     *
     * @param ray_org_x,ray_org_y,ray_org_z,ray_dir_x,ray_dir_y,ray_dir_z As in the overload above
     * @param ray_tmax     Far limit of each ray
     * @param occluded_out Resized to the ray count. 1 if blocked, 0 if not.
     */
    void traceShadowRays(const std::vector<float>& ray_org_x,
                         const std::vector<float>& ray_org_y,
                         const std::vector<float>& ray_org_z,
                         const std::vector<float>& ray_dir_x,
                         const std::vector<float>& ray_dir_y,
                         const std::vector<float>& ray_dir_z,
                         const std::vector<float>& ray_tmax,
                         std::vector<uint8_t>& occluded_out);

    /**
     * @brief Trace rays with per-ray near limit, source facet and rise filter.
     *
     * A hit at distance t on triangle j blocks ray i when
     * ray_tmin[i] <= t <= ray_tmax[i], j != ray_skip_prim[i], and, if
     * ray_h_eps[i] >= 0, the rise out of the source plane
     * t * ray_dir_dot_n[i] is at least ray_h_eps[i]. These are the rules of the
     * CPU Embree path in IlluminationModel: tnearForLocalOrigin gives the near
     * limit, and riseEpsOcclusionFilter applies the same two rejections
     * (in float64 there, float32 here).
     *
     * @param ray_org_x,ray_org_y,ray_org_z,ray_dir_x,ray_dir_y,ray_dir_z Ray
     *        origins and directions, as in traceShadowRays
     * @param ray_tmin      Near limit of each ray, 0 for rays that start on their facet
     * @param ray_tmax      Far limit of each ray
     * @param ray_skip_prim Triangle (facet) index to ignore, -1 for none
     * @param ray_dir_dot_n Dot product of the ray direction and the source facet normal
     * @param ray_h_eps     Smallest rise that blocks, < 0 to accept every hit
     * @param occluded_out  Resized to the ray count. 1 if blocked, 0 if not.
     * @throws std::runtime_error if the arrays differ in size, the tracer is
     *         not ready, an OpenCL call fails, or a traversal overflows the
     *         kernel stack. No partial result is returned.
     */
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

    /**
     * @brief Pointer form of traceShadowRaysEx for n rays.
     *
     * Results go to occluded_out[0, n). The vector form calls this one.
     * BVHGPUPool passes each device a sub-range of the caller's arrays, so a
     * slice is never copied.
     *
     * @param n Number of rays. Every array holds at least n entries.
     * @param ray_org_x,ray_org_y,ray_org_z,ray_dir_x,ray_dir_y,ray_dir_z As in the vector form.
     * @param ray_tmin,ray_tmax,ray_skip_prim,ray_dir_dot_n,ray_h_eps,occluded_out As in the vector form.
     */
    void traceShadowRaysEx(size_t n,
                           const float* ray_org_x, const float* ray_org_y,
                           const float* ray_org_z, const float* ray_dir_x,
                           const float* ray_dir_y, const float* ray_dir_z,
                           const float* ray_tmin, const float* ray_tmax,
                           const int32_t* ray_skip_prim, const float* ray_dir_dot_n,
                           const float* ray_h_eps, uint8_t* occluded_out);

    /// Near limit of the traceShadowRays overloads, which take no per-ray near
    /// limit, in mesh units (1 mm for a mesh in meters, 1 m for a mesh in km).
    /// IlluminationModel traces through traceShadowRaysEx.
    static constexpr float kLegacyTmin = 0.001f;

    /**
     * @brief Trace array-of-structs float64 rays, rounded to float32.
     *
     * @param origins      Ray origins (float64)
     * @param directions   Ray directions (float64), same size as origins (not checked)
     * @param occluded_out Resized to the ray count
     */
    void traceShadowRays(const std::vector<std::array<double, 3>>& origins,
                         const std::vector<std::array<double, 3>>& directions,
                         std::vector<uint8_t>& occluded_out);

    /// Device of this tracer (an empty record before initialize()).
    const OpenCLDeviceInfo& getDeviceInfo() const;

    /**
     * @brief Rays traced and times [ms] accumulated since the last resetStats().
     *
     * total_time_ms covers a whole device trace call, upload_time_ms the ray
     * upload and kernel_time_ms the kernel run. The host-kernel path counts
     * rays only.
     */
    struct Stats {
        size_t rays_traced = 0;
        double total_time_ms = 0;
        double upload_time_ms = 0;
        double kernel_time_ms = 0;
    };
    const Stats& getStats() const { return stats_; }

    /// Free the host scratch kept across dispatches (inverse directions).
    /// Device buffers are kept. The next dispatch allocates the scratch again.
    void releaseHostScratch() { for (auto& v : inv_dir_scratch_) std::vector<float>().swap(v); }
    void resetStats() { stats_ = Stats(); }

private:
    void buildKernels();
    size_t kernelWorkGroupSize() const;
    void createBuffers(size_t num_triangles, size_t max_rays);
    bool ensureRayBuffers(size_t num_rays);  // Returns false on error
    void release();

    std::unique_ptr<OpenCLContext> context_;
    cl_program program_ = nullptr;
    cl_kernel shadow_kernel_ = nullptr;

    // Mesh buffers: float32, one entry per triangle for each vertex and axis
    cl_mem buf_tri_v0_x_ = nullptr;
    cl_mem buf_tri_v0_y_ = nullptr;
    cl_mem buf_tri_v0_z_ = nullptr;
    cl_mem buf_tri_v1_x_ = nullptr;
    cl_mem buf_tri_v1_y_ = nullptr;
    cl_mem buf_tri_v1_z_ = nullptr;
    cl_mem buf_tri_v2_x_ = nullptr;
    cl_mem buf_tri_v2_y_ = nullptr;
    cl_mem buf_tri_v2_z_ = nullptr;

    // BVH buffers: one entry per node (float32 bounds, uint32 links and leaf
    // ranges), and the leaf triangle list
    cl_mem buf_node_min_x_ = nullptr;
    cl_mem buf_node_min_y_ = nullptr;
    cl_mem buf_node_min_z_ = nullptr;
    cl_mem buf_node_max_x_ = nullptr;
    cl_mem buf_node_max_y_ = nullptr;
    cl_mem buf_node_max_z_ = nullptr;
    cl_mem buf_node_left_ = nullptr;
    cl_mem buf_node_right_ = nullptr;
    cl_mem buf_node_tri_start_ = nullptr;
    cl_mem buf_node_tri_count_ = nullptr;
    cl_mem buf_tri_indices_ = nullptr;

    // Ray buffers, sized for max_rays_ rays
    cl_mem buf_ray_org_x_ = nullptr;
    cl_mem buf_ray_org_y_ = nullptr;
    cl_mem buf_ray_org_z_ = nullptr;
    cl_mem buf_ray_dir_x_ = nullptr;
    cl_mem buf_ray_dir_y_ = nullptr;
    cl_mem buf_ray_dir_z_ = nullptr;
    cl_mem buf_ray_inv_dir_x_ = nullptr;
    cl_mem buf_ray_inv_dir_y_ = nullptr;
    cl_mem buf_ray_inv_dir_z_ = nullptr;
    cl_mem buf_ray_tmax_ = nullptr;
    cl_mem buf_ray_tmin_ = nullptr;   // per-ray parity inputs (traceShadowRaysEx)
    cl_mem buf_ray_skip_ = nullptr;
    cl_mem buf_ray_dn_ = nullptr;
    cl_mem buf_ray_heps_ = nullptr;
    cl_mem buf_occluded_ = nullptr;

    size_t num_nodes_ = 0;
    size_t num_triangles_ = 0;
    size_t max_rays_ = 0;
    size_t work_group_size_ = 256;
    // Set by PTM_BVH_HOST_KERNEL=1 (test use): the kernel text runs on the
    // host against the host copies h_tri_, h_node_, ... below.
    bool host_kernel_ = false;
    // Inverse directions, kept across calls and only grown, so a dispatch does
    // not allocate and zero three ray-sized arrays
    std::vector<float> inv_dir_scratch_[3];
    // Host copies of the uploaded arrays, filled only when host_kernel_ is set
    std::vector<float> h_tri_[9];
    std::vector<float> h_node_[6];
    std::vector<uint32_t> h_left_, h_right_, h_tstart_, h_tcount_, h_tidx_;
    bool initialized_ = false;
    bool mesh_uploaded_ = false;
    bool bvh_uploaded_ = false;

    Stats stats_;
};

/**
 * @brief OpenCL source of the shadow-ray kernel.
 *
 * The text of bvh_shadow_kernel.inc, made a string literal at compile time,
 * preceded by `#pragma OPENCL FP_CONTRACT OFF`.
 */
std::string getBVHKernelSource();

}  // namespace opencl
}  // namespace gpu

#endif  // PTM_GPU_OPENCL
