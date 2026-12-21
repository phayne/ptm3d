/**
 * @file hmatrix_view_factor.cpp
 * @brief Construction, storage and product of the H-matrix view-factor matrix.
 *
 * build() clusters the faces with an octree, chooses a starting depth, and
 * builds one block for every pair of clusters at that depth. Each block is
 * culled, computed entry by entry, compressed to low rank (ACA or truncated
 * SVD), subdivided into child clusters, or bisected by face lists. The memory
 * and thread limits in build() bound the working set on large meshes.
 */
#include "hmatrix_view_factor.h"

#include <embree4/rtcore.h>
#include <embree4/rtcore_ray.h>
#include <omp.h>

#include <iostream>
#include <iomanip>
#include <fstream>
#include <chrono>
#include <unordered_map>
#include <atomic>
#include <random>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <Eigen/SVD>
#include <Eigen/QR>

// System memory queries and memory mapping
#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace radiation {

/**
 * @brief Memory available to the process [bytes].
 *
 * On macOS, free plus inactive pages. On Linux, sysinfo freeram, which
 * excludes buffers and page cache.
 *
 * @return Available memory [bytes], or 0 if it cannot be determined.
 */
static size_t getAvailableMemory() {
#ifdef __APPLE__
    mach_port_t host = mach_host_self();
    vm_statistics64_data_t vm_stats;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;

    if (host_statistics64(host, HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm_stats),
                          &count) == KERN_SUCCESS) {
        // Inactive pages can be reclaimed
        vm_size_t page_size;
        host_page_size(host, &page_size);
        size_t available = (vm_stats.free_count + vm_stats.inactive_count) * page_size;
        return available;
    }
    return 0;
#elif defined(__linux__)
    struct sysinfo info;
    if (sysinfo(&info) == 0) {
        return info.freeram * info.mem_unit;
    }
    return 0;
#else
    return 0;
#endif
}

/**
 * @brief Physical memory of the machine [bytes].
 * @return Total memory [bytes], or 0 if it cannot be determined.
 */
static size_t getTotalMemory() {
#ifdef __APPLE__
    int64_t memsize;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0) {
        return static_cast<size_t>(memsize);
    }
    return 0;
#elif defined(__linux__)
    struct sysinfo info;
    if (sysinfo(&info) == 0) {
        return info.totalram * info.mem_unit;
    }
    return 0;
#else
    return 0;
#endif
}

// Build counters, reset by build() and printed by printProfilingCounters().
// Times are summed over threads [us].
static std::atomic<long long> g_time_view_factor_us{0};
static std::atomic<long long> g_time_svd_us{0};
static std::atomic<long long> g_time_cluster_cull_us{0};
static std::atomic<size_t> g_view_factor_calls{0};
static std::atomic<size_t> g_svd_calls{0};
static std::atomic<size_t> g_cluster_cull_calls{0};
static std::atomic<size_t> g_cluster_culled{0};

// Block outcomes and memory, printed with the timing counters
static std::atomic<size_t> g_aca_attempts{0};
static std::atomic<size_t> g_aca_successes{0};
static std::atomic<size_t> g_aca_fail_small{0};      // fewer than aca_min_block_size rows or columns
static std::atomic<size_t> g_aca_fail_maxrank{0};    // reached aca_max_rank without compressing
static std::atomic<size_t> g_aca_fail_norank{0};     // rank 0: no nonzero pivot found
static std::atomic<size_t> g_sparse_fallback_calls{0};
static std::atomic<size_t> g_sparse_fallback_skipped{0};  // inadmissible blocks above the sparse cap stored as zero
static std::atomic<size_t> g_total_index_bytes{0};   // row and column index storage [bytes]
static std::atomic<size_t> g_peak_block_indices{0};  // never incremented, prints 0
static std::atomic<size_t> g_hierarchical_recursions{0};
static std::atomic<size_t> g_aca_fail_to_zero{0};    // large admissible blocks stored as zero
static std::atomic<size_t> g_small_blocks_count{0};  // nonzero blocks with n_rows n_cols <= min_block_size^2 kept in memory
static std::atomic<size_t> g_small_blocks_bytes{0};  // storage of those blocks [bytes]
// Bisection of large blocks (buildAdmissibleSubdivided)
static std::atomic<size_t> g_admissible_subdivided{0};   // blocks bisected rather than stored as zero
static std::atomic<size_t> g_subdiv_leaves_lowrank{0};   // leaves compressed by ACA
static std::atomic<size_t> g_subdiv_leaves_sparse{0};    // leaves computed entry by entry
static std::atomic<size_t> g_subdiv_leaves_zero{0};      // leaves with no nonzero entry
static std::atomic<size_t> g_subdiv_depth_cap_zero{0};   // leaves still too large at the depth cap, stored as zero

// SVD rank cap. tryCompressToLowRank() keeps the singular values above
// compression_tolerance * sigma_max but at most max_svd_rank of them. When the
// cap binds, the stored block does not meet the tolerance and the function
// still returns true. These counters record how often and by how much. build()
// prints a warning, and PTM_HMATRIX_RANK_CAP_FATAL=1 stops the run.
static std::atomic<size_t> g_svd_rank_capped{0};       // blocks where the cap bound
static std::atomic<size_t> g_svd_compress_calls{0};    // blocks that reached the rank choice
// Largest sigma(rank_cap)/sigma(0) over capped blocks: the relative tolerance
// delivered where compression_tolerance was asked
static std::atomic<double> g_svd_rank_cap_worst_resid{0.0};
// Largest rank the spectrum asked for, over capped blocks
static std::atomic<int> g_svd_rank_cap_worst_want{0};

// Near-field pairs whose M1 value is below the storage floor and that are
// passed to the quadrature rather than dropped
static std::atomic<size_t> g_precull_near_bypassed{0};

// Near-field pairs seen by the ACA row and column generators
// (computeViewFactorRow/Column). These generators sample the same entries as
// computeViewFactorBlock(), so a near pair must get the quadrature in both. A
// test of that agreement needs at least one such pair. The closest approach is
// kept as min r / (w d), with w the configured near-field window factor and
// d = sqrt(A_i) + sqrt(A_j), which shows how far the admissible blocks stay
// from the near field.
static std::atomic<size_t> g_cross_pairs{0};        // pairs that pass the culls in a row or column
static std::atomic<size_t> g_cross_near_pairs{0};   // of those, pairs inside the near-field window
static std::atomic<double> g_cross_min_r_over_4d{1.0e300};

/// Count one pair of the ACA generators. d4 is w d, so r/d4 < 1 is near field.
static inline void noteCrossPair(double r, double d4) {
    ++g_cross_pairs;
    const double ratio = (d4 > 0.0) ? r / d4 : 1.0e300;
    if (ratio < 1.0) ++g_cross_near_pairs;
    double prev = g_cross_min_r_over_4d.load(std::memory_order_relaxed);
    while (ratio < prev &&
           !g_cross_min_r_over_4d.compare_exchange_weak(prev, ratio,
                                                        std::memory_order_relaxed)) {
    }
}

/// Largest side [faces] of a block on which ACA is attempted, from
/// PTM_HMATRIX_ACA_CAP (default 12000, 0 for no cap). Read once. Used by
/// buildBlock() and buildAdmissibleSubdivided().
static size_t getAcaCap() {
    static const size_t v = [](){
        const char* e = std::getenv("PTM_HMATRIX_ACA_CAP");
        return e ? std::strtoul(e, nullptr, 10) : 12000UL;
    }();
    return v;
}

/// Lift of the occlusion-ray origin along the origin face's normal, as a
/// fraction of the face size sqrt(2 A), from PTM_HMATRIX_RAY_LIFT (default 0,
/// no lift). Read once.
static double getRayLiftFactor() {
    static const double v = [](){
        const char* e = std::getenv("PTM_HMATRIX_RAY_LIFT");
        return e ? std::atof(e) : 0.0;
    }();
    return v;
}

/// Whether large blocks are bisected (buildAdmissibleSubdivided) rather than
/// stored as zero. PTM_HMATRIX_SUBDIVIDE (1 or 0), when set, overrides
/// HMatrixConfig::subdivide_large_admissible.
static bool subdivideEnabled(const HMatrixConfig& c) {
    static const int env = [](){
        const char* e = std::getenv("PTM_HMATRIX_SUBDIVIDE");
        return e ? std::atoi(e) : -1;   // -1: not set, use the configuration
    }();
    return env < 0 ? c.subdivide_large_admissible : (env != 0);
}

/// Zero every build counter above.
static void resetProfilingCounters() {
    g_time_view_factor_us = 0;
    g_time_svd_us = 0;
    g_time_cluster_cull_us = 0;
    g_view_factor_calls = 0;
    g_svd_calls = 0;
    g_cluster_cull_calls = 0;
    g_cluster_culled = 0;
    g_aca_attempts = 0;
    g_aca_successes = 0;
    g_aca_fail_small = 0;
    g_aca_fail_maxrank = 0;
    g_aca_fail_norank = 0;
    g_sparse_fallback_calls = 0;
    g_sparse_fallback_skipped = 0;
    g_total_index_bytes = 0;
    g_peak_block_indices = 0;
    g_hierarchical_recursions = 0;
    g_aca_fail_to_zero = 0;
    g_small_blocks_count = 0;
    g_small_blocks_bytes = 0;
    g_admissible_subdivided = 0;
    g_subdiv_leaves_lowrank = 0;
    g_subdiv_leaves_sparse = 0;
    g_subdiv_leaves_zero = 0;
    g_subdiv_depth_cap_zero = 0;
    g_cross_pairs = 0;
    g_cross_near_pairs = 0;
    g_cross_min_r_over_4d = 1.0e300;
    g_svd_rank_capped = 0;
    g_svd_compress_calls = 0;
    g_svd_rank_cap_worst_resid = 0.0;
    g_svd_rank_cap_worst_want = 0;
    g_precull_near_bypassed = 0;
}

/// Print the build counters. total_ms is the block-build time [ms]. The
/// per-category times are summed over threads, so their shares can exceed 100%.
static void printProfilingCounters(double total_ms) {
    double vf_ms = g_time_view_factor_us.load() / 1000.0;
    double svd_ms = g_time_svd_us.load() / 1000.0;
    double cull_ms = g_time_cluster_cull_us.load() / 1000.0;

    std::cout << "  Detailed timing (inside block build):" << std::endl;
    std::cout << "    View factor computation: " << std::fixed << std::setprecision(2)
              << vf_ms << " ms (" << (100.0 * vf_ms / total_ms) << "%) - "
              << g_view_factor_calls.load() << " calls" << std::endl;
    std::cout << "    SVD/ACA compression:     " << svd_ms << " ms ("
              << (100.0 * svd_ms / total_ms) << "%) - "
              << g_svd_calls.load() << " calls" << std::endl;
    std::cout << "    Cluster culling:         " << cull_ms << " ms ("
              << (100.0 * cull_ms / total_ms) << "%) - "
              << g_cluster_cull_calls.load() << " calls, "
              << g_cluster_culled.load() << " culled" << std::endl;
    double overhead_ms = total_ms - vf_ms - svd_ms - cull_ms;
    std::cout << "    Other overhead:          " << overhead_ms << " ms ("
              << (100.0 * overhead_ms / total_ms) << "%)" << std::endl;

    std::cout << "  Memory diagnostics:" << std::endl;
    std::cout << "    ACA attempts:            " << g_aca_attempts.load() << std::endl;
    std::cout << "    ACA successes:           " << g_aca_successes.load()
              << " (" << std::fixed << std::setprecision(1)
              << (g_aca_attempts > 0 ? 100.0 * g_aca_successes.load() / g_aca_attempts.load() : 0.0)
              << "%)" << std::endl;
    std::cout << "    ACA failures:" << std::endl;
    std::cout << "      - Block too small:     " << g_aca_fail_small.load() << std::endl;
    std::cout << "      - Max rank reached:    " << g_aca_fail_maxrank.load() << std::endl;
    std::cout << "      - Zero rank (no VFs):  " << g_aca_fail_norank.load() << std::endl;
    std::cout << "    Sparse fallback calls:   " << g_sparse_fallback_calls.load() << std::endl;
    std::cout << "    Sparse fallback skipped: " << g_sparse_fallback_skipped.load()
              << " (block too large)" << std::endl;
    std::cout << "    ACA fail → zero:         " << g_aca_fail_to_zero.load()
              << " (large admissible blocks)" << std::endl;
    std::cout << "    Admissible subdivided:   " << g_admissible_subdivided.load()
              << " (leaves: lowrank=" << g_subdiv_leaves_lowrank.load()
              << ", sparse=" << g_subdiv_leaves_sparse.load()
              << ", zero=" << g_subdiv_leaves_zero.load()
              << ", depth-cap-zero=" << g_subdiv_depth_cap_zero.load() << ")" << std::endl;
    std::cout << "    Hierarchical recursions: " << g_hierarchical_recursions.load() << std::endl;
    std::cout << "    ACA cross-generator pairs: " << g_cross_pairs.load()
              << " (near field, r < 4d: " << g_cross_near_pairs.load()
              << "; closest approach r/4d = " << g_cross_min_r_over_4d.load() << ")"
              << std::endl;
    std::cout << "    Small blocks (in RAM):   " << g_small_blocks_count.load()
              << " (" << (g_small_blocks_bytes.load() / (1024.0 * 1024.0)) << " MB)" << std::endl;
    std::cout << "    Index memory usage:      " << std::fixed << std::setprecision(2)
              << (g_total_index_bytes.load() / (1024.0 * 1024.0)) << " MB" << std::endl;
    std::cout << "    Peak block indices:      " << std::fixed << std::setprecision(2)
              << (g_peak_block_indices.load() / (1024.0 * 1024.0)) << " MB" << std::endl;
}

// ============================================================================
// QuadtreeNode (not reached by build())
// ============================================================================

void QuadtreeNode::build(const std::vector<std::array<double, 3>>& face_centers,
                         const std::vector<int>& indices,
                         int max_depth, int min_size, int current_depth) {
    depth = current_depth;
    face_indices = indices;

    if (indices.empty()) {
        is_leaf = true;
        return;
    }

    // Bounding box of the centroids in x and y
    min_bound = {{face_centers[indices[0]][0], face_centers[indices[0]][1]}};
    max_bound = min_bound;

    for (int idx : indices) {
        const auto& c = face_centers[idx];
        min_bound[0] = std::min(min_bound[0], c[0]);
        min_bound[1] = std::min(min_bound[1], c[1]);
        max_bound[0] = std::max(max_bound[0], c[0]);
        max_bound[1] = std::max(max_bound[1], c[1]);
    }

    center = {{(min_bound[0] + max_bound[0]) / 2.0,
               (min_bound[1] + max_bound[1]) / 2.0}};

    double dx = max_bound[0] - min_bound[0];
    double dy = max_bound[1] - min_bound[1];
    diameter = std::sqrt(dx * dx + dy * dy);

    if (current_depth >= max_depth ||
        static_cast<int>(indices.size()) <= min_size) {
        is_leaf = true;
        return;
    }

    std::array<std::vector<int>, 4> child_indices;

    for (int idx : indices) {
        const auto& c = face_centers[idx];
        int quadrant = 0;
        if (c[0] >= center[0]) quadrant |= 1;  // East
        if (c[1] >= center[1]) quadrant |= 2;  // North
        child_indices[quadrant].push_back(idx);
    }

    // A split that leaves every face in one quadrant does not refine the node
    int non_empty = 0;
    for (int q = 0; q < 4; ++q) {
        if (!child_indices[q].empty()) non_empty++;
    }

    if (non_empty < 2) {
        is_leaf = true;
        return;
    }

    is_leaf = false;
    for (int q = 0; q < 4; ++q) {
        if (!child_indices[q].empty()) {
            children[q] = std::make_unique<QuadtreeNode>();
            children[q]->build(face_centers, child_indices[q],
                               max_depth, min_size, current_depth + 1);
        }
    }
}

void QuadtreeNode::getLeaves(std::vector<QuadtreeNode*>& leaves) {
    if (is_leaf) {
        if (!face_indices.empty()) {
            leaves.push_back(this);
        }
        return;
    }

    for (int q = 0; q < 4; ++q) {
        if (children[q]) {
            children[q]->getLeaves(leaves);
        }
    }
}

void QuadtreeNode::getNodesAtDepth(int target_depth, std::vector<QuadtreeNode*>& nodes) {
    if (depth == target_depth || is_leaf) {
        if (!face_indices.empty()) {
            nodes.push_back(this);
        }
        return;
    }

    for (int q = 0; q < 4; ++q) {
        if (children[q]) {
            children[q]->getNodesAtDepth(target_depth, nodes);
        }
    }
}

// ============================================================================
// OctreeNode
// ============================================================================

void OctreeNode::build(const std::vector<std::array<double, 3>>& face_centers,
                       const std::vector<int>& indices,
                       int max_depth, int min_size, int current_depth) {
    depth = current_depth;
    face_indices = indices;

    if (indices.empty()) {
        is_leaf = true;
        return;
    }

    // Bounding box of the centroids
    min_bound = face_centers[indices[0]];
    max_bound = min_bound;

    for (int idx : indices) {
        const auto& c = face_centers[idx];
        min_bound[0] = std::min(min_bound[0], c[0]);
        min_bound[1] = std::min(min_bound[1], c[1]);
        min_bound[2] = std::min(min_bound[2], c[2]);
        max_bound[0] = std::max(max_bound[0], c[0]);
        max_bound[1] = std::max(max_bound[1], c[1]);
        max_bound[2] = std::max(max_bound[2], c[2]);
    }

    center = {{(min_bound[0] + max_bound[0]) / 2.0,
               (min_bound[1] + max_bound[1]) / 2.0,
               (min_bound[2] + max_bound[2]) / 2.0}};

    double dx = max_bound[0] - min_bound[0];
    double dy = max_bound[1] - min_bound[1];
    double dz = max_bound[2] - min_bound[2];
    diameter = std::sqrt(dx * dx + dy * dy + dz * dz);

    if (current_depth >= max_depth ||
        static_cast<int>(indices.size()) <= min_size) {
        is_leaf = true;
        return;
    }

    std::array<std::vector<int>, 8> child_indices;

    for (int idx : indices) {
        const auto& c = face_centers[idx];
        int octant = getOctant(c);
        child_indices[octant].push_back(idx);
    }

    // A split that leaves every face in one octant does not refine the node
    int non_empty = 0;
    for (int o = 0; o < 8; ++o) {
        if (!child_indices[o].empty()) non_empty++;
    }

    if (non_empty < 2) {
        is_leaf = true;
        return;
    }

    is_leaf = false;
    for (int o = 0; o < 8; ++o) {
        if (!child_indices[o].empty()) {
            children[o] = std::make_unique<OctreeNode>();
            children[o]->build(face_centers, child_indices[o],
                               max_depth, min_size, current_depth + 1);
        }
    }
}

void OctreeNode::getLeaves(std::vector<OctreeNode*>& leaves) {
    if (is_leaf) {
        if (!face_indices.empty()) {
            leaves.push_back(this);
        }
        return;
    }

    for (int o = 0; o < 8; ++o) {
        if (children[o]) {
            children[o]->getLeaves(leaves);
        }
    }
}

void OctreeNode::getNodesAtDepth(int target_depth, std::vector<OctreeNode*>& nodes) {
    if (depth == target_depth || is_leaf) {
        if (!face_indices.empty()) {
            nodes.push_back(this);
        }
        return;
    }

    for (int o = 0; o < 8; ++o) {
        if (children[o]) {
            children[o]->getNodesAtDepth(target_depth, nodes);
        }
    }
}

// ============================================================================
// Block products. Each adds to y, which the caller zeroes.
// ============================================================================

void SparseBlock::matvec(const double* x, double* y) const {
    for (int i = 0; i < n_rows; ++i) {
        double sum = 0.0;
        for (int k = row_ptrs[i]; k < row_ptrs[i + 1]; ++k) {
            sum += values[k] * x[col_indices[k]];
        }
        y[i] += sum;
    }
}

size_t SparseBlock::memoryBytes() const {
    return values.size() * sizeof(double) +
           col_indices.size() * sizeof(int) +
           row_ptrs.size() * sizeof(int);
}

void LowRankBlock::matvec(const double* x, double* y) const {
    if (rank == 0) return;

    // y += U diag(sigma) V^T x in two passes, without Eigen temporaries.
    // First temp = diag(sigma) V^T x, on the stack for rank <= 64.
    constexpr int STACK_THRESHOLD = 64;
    double temp_stack[STACK_THRESHOLD];
    std::vector<double> temp_heap;
    double* temp = (rank <= STACK_THRESHOLD) ? temp_stack :
                   (temp_heap.resize(rank), temp_heap.data());

    for (int r = 0; r < rank; ++r) {
        double sum = 0.0;
        for (int j = 0; j < n_cols; ++j) {
            sum += V(j, r) * x[j];
        }
        temp[r] = sum * sigma(r);
    }

    // Then y += U temp
    for (int i = 0; i < n_rows; ++i) {
        double sum = 0.0;
        for (int r = 0; r < rank; ++r) {
            sum += U(i, r) * temp[r];
        }
        y[i] += sum;
    }
}

size_t LowRankBlock::memoryBytes() const {
    return U.size() * sizeof(double) +
           sigma.size() * sizeof(double) +
           V.size() * sizeof(double);
}

void DenseBlock::matvec(const double* x, double* y) const {
    for (int i = 0; i < n_rows; ++i) {
        double sum = 0.0;
        for (int j = 0; j < n_cols; ++j) {
            sum += data(i, j) * x[j];
        }
        y[i] += sum;
    }
}

size_t DenseBlock::memoryBytes() const {
    return data.size() * sizeof(double);
}

void HierarchicalBlock::matvec(const double* x, double* y) const {
    for (const auto& child : children) {
        if (child) {
            child->matvec(x, y);
        }
    }
}

size_t HierarchicalBlock::memoryBytes() const {
    size_t total = row_indices.size() * sizeof(int) +
                   col_indices.size() * sizeof(int);
    for (const auto& child : children) {
        if (child) {
            total += child->memoryBytes();
        }
    }
    return total;
}

int HMatrixBlock::numRows() const {
    return std::visit([](const auto& block) { return block.n_rows; }, data);
}

int HMatrixBlock::numCols() const {
    return std::visit([](const auto& block) { return block.n_cols; }, data);
}

void HMatrixBlock::matvec(const double* x, double* y) const {
    // x and y are global. A HierarchicalBlock stores no indices of its own and
    // passes the global vectors to its children, so it is handled before the
    // empty-index test below.
    if (std::holds_alternative<HierarchicalBlock>(data)) {
        const auto& hier = std::get<HierarchicalBlock>(data);
        hier.matvec(x, y);
        return;
    }

    // A DiskBlock reads its own global indices from the file
    if (std::holds_alternative<DiskBlock>(data)) {
        const auto& disk = std::get<DiskBlock>(data);
        disk.matvec(x, y, row_indices, col_indices);
        return;
    }

    // Any other block without index maps contributes nothing
    if (row_indices.empty() || col_indices.empty()) return;

    // Gather x for the block's columns, multiply, and scatter-add into y
    std::vector<double> x_local(col_indices.size());
    for (size_t j = 0; j < col_indices.size(); ++j) {
        x_local[j] = x[col_indices[j]];
    }

    std::vector<double> y_local(row_indices.size(), 0.0);

    std::visit([&x_local, &y_local](const auto& block) {
        block.matvec(x_local.data(), y_local.data());
    }, data);

    // Atomic, because under the Legacy matvec schedule two threads can add to one row
    for (size_t i = 0; i < row_indices.size(); ++i) {
        #pragma omp atomic
        y[row_indices[i]] += y_local[i];
    }
}

size_t HMatrixBlock::memoryBytes() const {
    size_t base = row_indices.size() * sizeof(int) +
                  col_indices.size() * sizeof(int);
    return base + std::visit([](const auto& block) {
        return block.memoryBytes();
    }, data);
}

// ============================================================================
// HMatrixViewFactor
// ============================================================================

// Normal of the local best-fit plane at each face. The face centroids within
// `radius` are weighted by area, and the eigenvector of the smallest eigenvalue
// of their covariance about the weighted mean is the plane normal. Its sign is
// chosen to agree with the facet normal. A face with fewer than 6 neighbors
// keeps its facet normal. Neighbors are found in a grid of cells of size radius.
void HMatrixViewFactor::computeSmoothedNormals(double radius) {
    const size_t N = face_centers_.size();
    smoothed_normals_.assign(N, {{0.0, 0.0, 0.0}});
    if (N == 0) return;
    const double inv = 1.0 / std::max(1e-6, radius);
    std::array<double, 3> mn = face_centers_[0], mx = face_centers_[0];
    for (size_t i = 1; i < N; ++i)
        for (int k = 0; k < 3; ++k) {
            mn[k] = std::min(mn[k], face_centers_[i][k]);
            mx[k] = std::max(mx[k], face_centers_[i][k]);
        }
    const long long ny = (long long)((mx[1] - mn[1]) * inv) + 1;
    const long long nz = (long long)((mx[2] - mn[2]) * inv) + 1;
    auto cellkey = [&](const std::array<double, 3>& p) -> long long {
        long long cx = (long long)((p[0] - mn[0]) * inv);
        long long cy = (long long)((p[1] - mn[1]) * inv);
        long long cz = (long long)((p[2] - mn[2]) * inv);
        return (cx * ny + cy) * nz + cz;
    };
    std::unordered_map<long long, std::vector<int>> grid;
    grid.reserve(N);
    for (size_t i = 0; i < N; ++i) grid[cellkey(face_centers_[i])].push_back((int)i);
    const double r2 = radius * radius;
    #pragma omp parallel for schedule(dynamic, 1024)
    for (size_t i = 0; i < N; ++i) {
        const auto& ci = face_centers_[i];
        long long cx = (long long)((ci[0] - mn[0]) * inv);
        long long cy = (long long)((ci[1] - mn[1]) * inv);
        long long cz = (long long)((ci[2] - mn[2]) * inv);
        // Area-weighted mean of the neighbor centroids in the 27 surrounding cells
        double sw = 0.0; std::array<double,3> mean = {{0,0,0}};
        std::vector<std::pair<std::array<double,3>,double>> nbr;
        nbr.reserve(64);
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    long long key = ((cx + dx) * ny + (cy + dy)) * nz + (cz + dz);
                    auto it = grid.find(key);
                    if (it == grid.end()) continue;
                    for (int j : it->second) {
                        const auto& cj = face_centers_[j];
                        double d2 = (cj[0]-ci[0])*(cj[0]-ci[0]) + (cj[1]-ci[1])*(cj[1]-ci[1]) + (cj[2]-ci[2])*(cj[2]-ci[2]);
                        if (d2 > r2) continue;
                        double w = face_areas_[j];
                        nbr.push_back({cj, w}); sw += w;
                        mean[0]+=w*cj[0]; mean[1]+=w*cj[1]; mean[2]+=w*cj[2];
                    }
                }
        if (nbr.size() < 6 || sw <= 0) { smoothed_normals_[i] = face_normals_[i]; continue; }
        mean[0]/=sw; mean[1]/=sw; mean[2]/=sw;
        // Area-weighted covariance about the mean
        Eigen::Matrix3d C = Eigen::Matrix3d::Zero();
        for (auto& pr : nbr) {
            double w = pr.second;
            double ex = pr.first[0]-mean[0], ey = pr.first[1]-mean[1], ez = pr.first[2]-mean[2];
            C(0,0)+=w*ex*ex; C(0,1)+=w*ex*ey; C(0,2)+=w*ex*ez;
            C(1,1)+=w*ey*ey; C(1,2)+=w*ey*ez; C(2,2)+=w*ez*ez;
        }
        C(1,0)=C(0,1); C(2,0)=C(0,2); C(2,1)=C(1,2);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(C);
        Eigen::Vector3d nrm = es.eigenvectors().col(0);   // eigenvalues ascend, so column 0 is the normal
        std::array<double,3> sn = {{nrm[0], nrm[1], nrm[2]}};
        // Same side as the facet normal
        const auto& fn = face_normals_[i];
        if (sn[0]*fn[0]+sn[1]*fn[1]+sn[2]*fn[2] < 0) { sn[0]=-sn[0]; sn[1]=-sn[1]; sn[2]=-sn[2]; }
        smoothed_normals_[i] = sn;
    }
}

void HMatrixViewFactor::build(const std::shared_ptr<ptm::Mesh>& mesh,
                               RTCDevice device,
                               RTCScene scene,
                               const RadiationConfig& rad_config,
                               const HMatrixConfig& hmat_config) {
    auto start_time = std::chrono::high_resolution_clock::now();
    resetProfilingCounters();

    mesh_ = mesh;
    device_ = device;
    scene_ = scene;
    config_ = hmat_config;
    rad_config_ = rad_config;

    size_t n_faces = mesh_->faces.size();
    n_rows_ = n_faces;
    n_cols_ = n_faces;

    // Above 500,000 faces, coarsen the tree to bound the number of blocks:
    // min_block_size >= sqrt(n_faces/400), the square root of the faces per
    // node with about 400 nodes, and max_tree_depth <= 6
    if (n_faces > 500000) {
        int faces_per_node_estimate = static_cast<int>(n_faces / 400);  // about 400 nodes
        int new_min_block_size = std::max(config_.min_block_size,
            static_cast<int>(std::sqrt(static_cast<double>(faces_per_node_estimate))));

        int new_max_depth = std::min(config_.max_tree_depth, 6);

        // Above 1,000,000 faces, allow one level of subdivision. An inadmissible
        // block is then split once into up to 8 x 8 child pairs, so a child of
        // a block of side n has about (n/8)^2 candidate pairs. Without any
        // subdivision, the inadmissible blocks at the starting depth are too
        // large to compute entry by entry.
        int new_hierarchical_levels = config_.max_hierarchical_levels;
        if (n_faces > 1000000) {
            new_hierarchical_levels = std::min(new_hierarchical_levels, 1);
        }

        bool any_change = (new_min_block_size > config_.min_block_size ||
                           new_max_depth < config_.max_tree_depth ||
                           new_hierarchical_levels != config_.max_hierarchical_levels);

        if (any_change) {
            std::cout << "  Large mesh optimization (>" << n_faces << " faces):" << std::endl;
            if (new_min_block_size > config_.min_block_size) {
                std::cout << "    Increasing min_block_size: " << config_.min_block_size
                          << " -> " << new_min_block_size << std::endl;
                config_.min_block_size = new_min_block_size;
            }
            if (new_max_depth < config_.max_tree_depth) {
                std::cout << "    Reducing max_tree_depth: " << config_.max_tree_depth
                          << " -> " << new_max_depth << std::endl;
                config_.max_tree_depth = new_max_depth;
            }
            if (new_hierarchical_levels != config_.max_hierarchical_levels) {
                std::cout << "    Disabling hierarchical subdivision: " << config_.max_hierarchical_levels
                          << " -> " << new_hierarchical_levels << " levels" << std::endl;
                config_.max_hierarchical_levels = new_hierarchical_levels;
            }
        }
    }

    // PTM_HMATRIX_HIER_LEVELS overrides the level count, including the limit
    // above. More levels give smaller inadmissible blocks, so less working
    // memory per block, and more blocks.
    if (const char* env_h = std::getenv("PTM_HMATRIX_HIER_LEVELS")) {
        int h = std::atoi(env_h);
        if (h >= 0) {
            std::cout << "  Env PTM_HMATRIX_HIER_LEVELS=" << h
                      << " (was " << config_.max_hierarchical_levels << ")" << std::endl;
            config_.max_hierarchical_levels = h;
        }
    }

    std::cout << "Building H-matrix view factor for " << n_faces << " faces..." << std::endl;
    {
        // Print the tolerance in default float notation, so a fixed low precision
        // left on std::cout by a caller cannot print it as 0.0. The stream state
        // is restored afterward.
        const std::ios::fmtflags saved_fmt = std::cout.flags();
        const std::streamsize saved_prec = std::cout.precision();
        std::cout.unsetf(std::ios::floatfield);
        std::cout.precision(6);
        std::cout << "  Compression tolerance: " << config_.compression_tolerance << std::endl;
        std::cout.flags(saved_fmt);
        std::cout.precision(saved_prec);
    }
    std::cout << "  Max tree depth: " << config_.max_tree_depth << std::endl;
    std::cout << "  Min block size: " << config_.min_block_size << std::endl;
    std::cout << "  Max SVD rank: " << config_.max_svd_rank << std::endl;
    std::cout << "  Max hierarchical levels: " << config_.max_hierarchical_levels << std::endl;

    // Reference sizes: the dense matrix, and a sparse matrix with 1000 entries per row [GiB]
    double estimated_dense_gb = (double(n_faces) * double(n_faces) * sizeof(double)) / (1024.0 * 1024.0 * 1024.0);
    double estimated_sparse_gb = (double(n_faces) * 1000.0 * (sizeof(double) + sizeof(int))) / (1024.0 * 1024.0 * 1024.0);
    std::cout << "  Estimated dense matrix: " << std::fixed << std::setprecision(1) << estimated_dense_gb << " GB" << std::endl;
    std::cout << "  Estimated sparse matrix (1000 nnz/row): " << estimated_sparse_gb << " GB" << std::endl;
    std::cout << "  H-matrix compression target: ~" << (estimated_sparse_gb / 10.0) << " GB" << std::endl;

    // Phase 1: face centroids, normals and areas
    auto phase1_start = std::chrono::high_resolution_clock::now();

    face_centers_.resize(n_faces);
    face_normals_.resize(n_faces);
    face_areas_.resize(n_faces);

    // Shift the geometry to the center of its vertex bounding box. A surface
    // patch in body-centered coordinates can lie about 1.7e6 m from the origin
    // on the Moon, where the float32 spacing (about 0.1 m) exceeds the size of
    // small features, and Embree's traversal degrades. RadiationExchangeManager
    // applies the same shift to the scene vertices, so rays and scene share one
    // frame. View factors depend only on relative positions, and normals and
    // areas on vertex differences, so the shift does not change them.
    const auto& V0 = mesh_->vertices;
    std::array<double,3> bbmin = {{ V0[0][0], V0[0][1], V0[0][2] }};
    std::array<double,3> bbmax = bbmin;
    for (size_t i = 1; i < V0.size(); ++i) {
        for (int k = 0; k < 3; ++k) {
            bbmin[k] = std::min(bbmin[k], V0[i][k]);
            bbmax[k] = std::max(bbmax[k], V0[i][k]);
        }
    }
    const std::array<double,3> origin_shift = {{
        0.5 * (bbmin[0] + bbmax[0]),
        0.5 * (bbmin[1] + bbmax[1]),
        0.5 * (bbmin[2] + bbmax[2])
    }};
    // Kept so the caller can check it against the shift it applied to the scene
    scene_origin_shift_ = origin_shift;

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_faces; ++i) {
        const auto& face = mesh_->faces[i];
        const auto& v0 = mesh_->vertices[face[0]];
        const auto& v1 = mesh_->vertices[face[1]];
        const auto& v2 = mesh_->vertices[face[2]];

        // Centroid, in the shifted frame
        face_centers_[i] = {{
            (v0[0] + v1[0] + v2[0]) / 3.0 - origin_shift[0],
            (v0[1] + v1[1] + v2[1]) / 3.0 - origin_shift[1],
            (v0[2] + v1[2] + v2[2]) / 3.0 - origin_shift[2]
        }};

        // Area and unit normal from the cross product of two edges. A degenerate
        // face gets the normal +z.
        auto e1 = subtract(v1, v0);
        auto e2 = subtract(v2, v0);
        auto n = cross(e1, e2);
        double area2 = length(n);
        face_areas_[i] = area2 / 2.0;

        if (area2 > 0) {
            face_normals_[i] = {{n[0] / area2, n[1] / area2, n[2] / area2}};
        } else {
            face_normals_[i] = {{0.0, 0.0, 1.0}};
        }
    }

    // Optional heightfield horizon for occlusion (PTM_HMATRIX_HORIZON_VIS). The
    // up direction is the unit vector to the bounding-box center (the local
    // vertical in body-centered coordinates), and the cell size is
    // sqrt(2 mean area). Used in place of Embree rays in computeViewFactorBlock()
    // only.
    {
        const char* hv = std::getenv("PTM_HMATRIX_HORIZON_VIS");
        use_horizon_vis_ = (hv && std::atoi(hv) != 0);
        if (use_horizon_vis_) {
            double mean_area = 0.0;
            for (size_t i = 0; i < n_faces; ++i) mean_area += face_areas_[i];
            mean_area = n_faces ? mean_area / n_faces : 1.0;
            double cell = std::sqrt(std::max(1e-6, 2.0 * mean_area));   // about the face spacing [m]
            std::array<double,3> up = origin_shift;
            double Lu = std::sqrt(up[0]*up[0]+up[1]*up[1]+up[2]*up[2]);
            if (Lu > 0) { up[0]/=Lu; up[1]/=Lu; up[2]/=Lu; } else { up = {{0,0,1}}; }
            std::cout << "  [horizon-vis] building heightfield (cell=" << cell
                      << " m, up=" << up[0] << "," << up[1] << "," << up[2] << ")" << std::endl;
            horizon_.build(face_centers_, up, cell);
        }
    }

    // Optional best-fit-plane normals for the view-factor cosines
    // (PTM_HMATRIX_SMOOTH_NORMALS, radius PTM_HMATRIX_SMOOTH_RADIUS, default 300 m).
    // On a fine rough mesh the facet normals tilt away from the mean surface,
    // so a grazing pair can get a zero cosine from one of them. The plane
    // normals change the view factors from those of the facet geometry. The
    // sparse view-factor builder uses facet normals.
    {
        const char* sn = std::getenv("PTM_HMATRIX_SMOOTH_NORMALS");
        use_smoothed_normals_ = (sn && std::atoi(sn) != 0);
        if (use_smoothed_normals_) {
            double R = 300.0;
            if (const char* sr = std::getenv("PTM_HMATRIX_SMOOTH_RADIUS")) {
                double v = std::atof(sr); if (v > 0) R = v;
            }
            std::cout << "  [smooth-normals] computing macroscopic VF normals (radius="
                      << R << " m)" << std::endl;
            computeSmoothedNormals(R);
        }
    }

    auto phase1_end = std::chrono::high_resolution_clock::now();
    double phase1_ms = std::chrono::duration<double, std::milli>(phase1_end - phase1_start).count();

    // Phase 2: cluster tree. The octree is always used. A 2-D quadtree would
    // merge faces that differ only in height, such as a crater floor and the
    // wall above it.
    auto phase2_start = std::chrono::high_resolution_clock::now();

    use_octree_ = true;

    if (config_.verbose) {
        std::cout << "  Building " << (use_octree_ ? "octree (3D)" : "quadtree (2D)") << "..." << std::endl;
    } else {
        std::cout << "  Building " << (use_octree_ ? "octree (3D)" : "quadtree (2D)") << "..." << std::endl;
    }

    std::vector<int> all_indices(n_faces);
    std::iota(all_indices.begin(), all_indices.end(), 0);

    // Target faces per node at the starting depth. ACA costs O(n k) per block
    // for rank k, but a block it cannot compress is computed entry by entry at
    // O(n^2), so larger meshes get smaller nodes (5000, 3000, 2000 faces).
    // The SVD method computes every block at O(n^2) and uses 1000.
    size_t target_faces_per_node;
    if (config_.compression_method == CompressionMethod::ACA) {
        if (n_faces > 2000000) {
            target_faces_per_node = 2000;
        } else if (n_faces > 500000) {
            target_faces_per_node = 3000;
        } else {
            target_faces_per_node = 5000;
        }
    } else {
        target_faces_per_node = 1000;
    }

    size_t target_nodes = std::max(size_t(16), (n_faces + target_faces_per_node - 1) / target_faces_per_node);

    // The number of root blocks is the square of the node count, so the node
    // count is capped: 400 nodes (160,000 blocks) above 1.5 million faces, 600
    // (360,000) above 500,000, and 1000 (1 million) otherwise, with at least 16
    size_t MAX_NODES;
    if (n_faces > 1500000) {
        MAX_NODES = 400;
    } else if (n_faces > 500000) {
        MAX_NODES = 600;
    } else {
        MAX_NODES = 1000;
    }
    const size_t MIN_NODES = 16;

    target_nodes = std::min(target_nodes, MAX_NODES);
    target_nodes = std::max(target_nodes, MIN_NODES);

    if (n_faces > 1000000) {
        std::cout << "  Large mesh optimization:" << std::endl;
        std::cout << "    Compression method: " << (config_.compression_method == CompressionMethod::ACA ? "ACA" : "SVD") << std::endl;
        std::cout << "    Spatial tree: " << (use_octree_ ? "3D octree" : "2D quadtree") << std::endl;
        std::cout << "    Target ~" << target_faces_per_node << " faces/node" << std::endl;
        std::cout << "    Max nodes: " << MAX_NODES << " (~" << MAX_NODES * MAX_NODES / 1000 << "K block pairs)" << std::endl;
    }

    // Starting depth: 2 up to 100,000 faces. Above that, ceil(log8(target_nodes)),
    // at least 2 and at most max_tree_depth - 2. It is then deepened while the
    // nodes number fewer than target_nodes/2, and made shallower while they
    // number more than MAX_NODES.
    int start_depth = 2;
    size_t num_nodes = 0;

    if (use_octree_) {
        octree_root_ = std::make_unique<OctreeNode>();
        octree_root_->build(face_centers_, all_indices,
                            config_.max_tree_depth, config_.min_block_size);

        // Up to 8^d nodes at depth d
        if (n_faces > 100000) {
            int target_depth = static_cast<int>(std::ceil(std::log(double(target_nodes)) / std::log(8.0)));
            start_depth = std::max(2, std::min(target_depth, config_.max_tree_depth - 2));

            if (n_faces > 1000000) {
                std::cout << "  Using octree depth " << start_depth
                          << " (targeting ~" << target_nodes << " nodes)" << std::endl;
            }
        }

        std::vector<OctreeNode*> octree_nodes;
        octree_root_->getNodesAtDepth(start_depth, octree_nodes);

        while (octree_nodes.size() < target_nodes / 2 && start_depth < config_.max_tree_depth - 2) {
            octree_nodes.clear();
            start_depth++;
            octree_root_->getNodesAtDepth(start_depth, octree_nodes);
            if (n_faces > 1000000) {
                std::cout << "  Increased depth to " << start_depth
                          << " (" << octree_nodes.size() << " nodes)" << std::endl;
            }
        }

        while (octree_nodes.size() > MAX_NODES && start_depth > 1) {
            octree_nodes.clear();
            start_depth--;
            octree_root_->getNodesAtDepth(start_depth, octree_nodes);
            std::cout << "  Reduced depth to " << start_depth << " (" << octree_nodes.size() << " nodes)" << std::endl;
        }

        num_nodes = octree_nodes.size();
    } else {
        // Quadtree, not reached (use_octree_ is set above)
        quadtree_root_ = std::make_unique<QuadtreeNode>();
        quadtree_root_->build(face_centers_, all_indices,
                              config_.max_tree_depth, config_.min_block_size);

        // Up to 4^d nodes at depth d
        if (n_faces > 100000) {
            int target_depth = static_cast<int>(std::ceil(std::log(double(target_nodes)) / std::log(4.0)));
            start_depth = std::max(2, std::min(target_depth, config_.max_tree_depth - 2));

            if (n_faces > 1000000) {
                std::cout << "  Using quadtree depth " << start_depth
                          << " (targeting ~" << target_nodes << " nodes)" << std::endl;
            }
        }

        std::vector<QuadtreeNode*> quadtree_nodes;
        quadtree_root_->getNodesAtDepth(start_depth, quadtree_nodes);

        while (quadtree_nodes.size() < target_nodes / 2 && start_depth < config_.max_tree_depth - 2) {
            quadtree_nodes.clear();
            start_depth++;
            quadtree_root_->getNodesAtDepth(start_depth, quadtree_nodes);
            if (n_faces > 1000000) {
                std::cout << "  Increased depth to " << start_depth
                          << " (" << quadtree_nodes.size() << " nodes)" << std::endl;
            }
        }

        while (quadtree_nodes.size() > MAX_NODES && start_depth > 1) {
            quadtree_nodes.clear();
            start_depth--;
            quadtree_root_->getNodesAtDepth(start_depth, quadtree_nodes);
            std::cout << "  Reduced depth to " << start_depth << " (" << quadtree_nodes.size() << " nodes)" << std::endl;
        }

        num_nodes = quadtree_nodes.size();
    }

    auto phase2_end = std::chrono::high_resolution_clock::now();
    double phase2_ms = std::chrono::duration<double, std::milli>(phase2_end - phase2_start).count();

    std::cout << "  " << (use_octree_ ? "Octree" : "Quadtree") << ": using depth " << start_depth
              << " (" << num_nodes << " nodes, ~" << (n_faces / std::max(num_nodes, size_t(1))) << " faces/node)" << std::endl;

    // Subdivision levels are counted from the starting depth
    start_depth_ = start_depth;

    num_zero_blocks_ = 0;
    num_sparse_blocks_ = 0;
    num_lowrank_blocks_ = 0;
    num_dense_blocks_ = 0;
    num_hierarchical_blocks_ = 0;
    total_nnz_ = 0;

    // Phase 3: one root block for every ordered pair of nodes at the starting depth
    auto phase3_start = std::chrono::high_resolution_clock::now();

    std::vector<OctreeNode*> octree_nodes;
    std::vector<QuadtreeNode*> quadtree_nodes;
    if (use_octree_) {
        octree_root_->getNodesAtDepth(start_depth, octree_nodes);
    } else {
        quadtree_root_->getNodesAtDepth(start_depth, quadtree_nodes);
    }

    size_t total_blocks = num_nodes * num_nodes;

    // Stop rather than allocate more root blocks than this. The depth search
    // above keeps the node count at or below MAX_NODES <= 1000, so the check
    // does not fire on the octree path.
    constexpr size_t MAX_BLOCKS = 4000000;
    if (total_blocks > MAX_BLOCKS) {
        std::cerr << "ERROR: H-matrix would require " << total_blocks << " blocks "
                  << "(max allowed: " << MAX_BLOCKS << ").\n"
                  << "Mesh has " << n_faces << " faces. Consider:\n"
                  << "  - Reducing mesh resolution\n"
                  << "  - Increasing H-matrix tolerance (--rad-hmatrix-tol)\n"
                  << "  - Using a coarser spatial discretization\n";
        throw std::runtime_error("H-matrix too large - block count exceeds safe limit");
    }

    // Memory estimates: 80 bytes of fixed overhead per block, and the row and
    // column index lists, one int per face of each node, for every block
    size_t estimated_min_memory = total_blocks * 80;

    size_t faces_per_node = n_faces / std::max(num_nodes, size_t(1));
    size_t index_memory_per_block = faces_per_node * 2 * sizeof(int);
    size_t estimated_index_memory = total_blocks * index_memory_per_block;

    std::cout << "  Building " << total_blocks << " block pairs:" << std::endl;
    std::cout << "    Minimum block overhead: ~" << estimated_min_memory / (1024*1024) << " MB" << std::endl;
    std::cout << "    Estimated index storage: ~" << std::fixed << std::setprecision(1)
              << estimated_index_memory / (1024.0 * 1024.0 * 1024.0) << " GB "
              << "(" << faces_per_node << " faces/node × 2 × " << total_blocks << " blocks)" << std::endl;

    size_t avail_before = getAvailableMemory();
    size_t total_mem = getTotalMemory();
    std::cout << "    System memory: " << std::fixed << std::setprecision(1)
              << avail_before / (1024.0 * 1024.0 * 1024.0) << " GB available / "
              << total_mem / (1024.0 * 1024.0 * 1024.0) << " GB total" << std::endl;

    if (estimated_index_memory > avail_before * 0.5) {
        std::cout << "    WARNING: Estimated index memory (" << estimated_index_memory / (1024*1024*1024)
                  << " GB) exceeds 50% of available memory!" << std::endl;
        std::cout << "    Consider increasing octree depth to reduce faces per node." << std::endl;
    }

    // Out-of-core storage writes each block to disk as it is built and keeps
    // only its descriptor in memory. It is enabled when the estimate exceeds
    // memory_limit_gb, or 80% of available memory (50% above 500,000 faces),
    // and always above 1,000,000 faces. The block data, sparse entries at about
    // 12 bytes and low-rank factors at 8 (n_rows + n_cols) bytes per rank, are
    // estimated as four times the index storage, an empirical factor.
    size_t estimated_block_data = estimated_index_memory * 4;
    size_t estimated_total_memory = estimated_index_memory + estimated_min_memory + estimated_block_data;

    std::cout << "    Estimated total memory (with block data): ~" << std::fixed << std::setprecision(1)
              << estimated_total_memory / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;

    bool auto_enable_out_of_core = false;

    if (config_.memory_limit_gb > 0 &&
        estimated_total_memory > config_.memory_limit_gb * 1024ULL * 1024ULL * 1024ULL) {
        auto_enable_out_of_core = true;
        std::cout << "    Auto-enabling out-of-core storage (estimate exceeds "
                  << config_.memory_limit_gb << " GB limit)" << std::endl;
    }

    // The estimate omits the working memory of blocks computed entry by entry,
    // so large meshes use the lower threshold
    double ooc_threshold = (n_faces > 500000) ? 0.5 : 0.8;
    if (estimated_total_memory > avail_before * ooc_threshold) {
        auto_enable_out_of_core = true;
        std::cout << "    Auto-enabling out-of-core storage (estimate exceeds "
                  << static_cast<int>(ooc_threshold * 100) << "% of available RAM)"
                  << std::endl;
    }

    if (n_faces > 1000000 && !config_.use_out_of_core && !auto_enable_out_of_core) {
        auto_enable_out_of_core = true;
        std::cout << "    Auto-enabling out-of-core storage (mesh > 1M faces)" << std::endl;
    }

    if (config_.use_out_of_core || auto_enable_out_of_core) {
        std::string ooc_path = config_.out_of_core_path;
        if (ooc_path.empty()) {
            // $TMPDIR if set, else /tmp
            const char* tmpdir = std::getenv("TMPDIR");
            std::string tmp_base = (tmpdir && *tmpdir) ? tmpdir : "/tmp";
            while (tmp_base.size() > 1 && tmp_base.back() == '/') tmp_base.pop_back();
            ooc_path = tmp_base + "/hmatrix_" + std::to_string(getpid());
        }
        if (!initOutOfCore(ooc_path)) {
            std::cerr << "WARNING: Failed to initialize out-of-core storage, continuing in-memory" << std::endl;
        }
    }

    std::cout << std::flush;

    root_blocks_.resize(total_blocks);

    // Progress tracking
    std::atomic<size_t> blocks_completed{0};
    const size_t progress_interval = std::max(total_blocks / 100, static_cast<size_t>(1));

    // Thread count for the block build. Each thread holds the working memory of
    // one block: the candidate pairs and their occlusion rays when the block is
    // computed entry by entry, O(n^2) for side n, or one row and one column
    // plus the factors under ACA, O(n k). The count is the smallest of the
    // memory-based limit, the hard limits by block size, hmatrix_threads, and
    // PTM_HMATRIX_THREADS, which overrides all of them.
    size_t avg_faces_per_node = n_faces / std::max(num_nodes, size_t(1));
    int max_threads = omp_get_max_threads();
    int threads_to_use = max_threads;

    size_t available_memory = getAvailableMemory();
    size_t total_memory = getTotalMemory();

    // Working memory per block: 20 KiB per face under ACA, a weighted mean of
    // blocks that compress (about 10 KiB per face) and blocks computed entry by
    // entry (about 60 KiB per face), and 200 KiB per face under SVD, which
    // computes every block entry by entry. Empirical factors.
    size_t mem_per_block;
    if (config_.compression_method == CompressionMethod::ACA) {
        mem_per_block = avg_faces_per_node * 20ULL * 1024ULL;
    } else {
        mem_per_block = avg_faces_per_node * 200ULL * 1024ULL;
    }

    std::cout << "  Thread limiting for " << avg_faces_per_node << " faces/node "
              << "(method: " << (config_.compression_method == CompressionMethod::ACA ? "ACA" : "SVD") << "):" << std::endl;
    std::cout << "    Estimated memory/block: ~" << (mem_per_block / (1024*1024)) << " MB" << std::endl;

    if (available_memory > 0 && total_memory > 0) {
        std::cout << "    System memory: " << (available_memory / (1024*1024*1024)) << " GB available, "
                  << (total_memory / (1024*1024*1024)) << " GB total" << std::endl;

        // Half of the available memory is left for other allocations of the
        // run, such as the illumination data
        size_t usable_memory = available_memory / 2;

        int safe_threads = static_cast<int>(usable_memory / mem_per_block);
        safe_threads = std::max(1, std::min(safe_threads, max_threads));
        threads_to_use = safe_threads;

        std::cout << "    Memory-based limit: " << threads_to_use << " threads "
                  << "(max was " << max_threads << ")" << std::endl;
    } else {
        std::cout << "    Memory query failed, using heuristic" << std::endl;
    }

    // Hard limits by block size, applied whatever the memory query reports
    int hard_limit = max_threads;
    if (config_.compression_method == CompressionMethod::ACA) {
        if (out_of_core_enabled_) {
            // With out-of-core storage, finished blocks leave memory, and the
            // limit is set by the working memory of blocks in progress. Above
            // 5000 faces per node the build runs on one thread: with several
            // threads, resident memory grows much faster than the per-block
            // working sets account for, which points to allocator fragmentation
            // across threads. PTM_HMATRIX_THREADS can raise the count for a
            // mesh whose blocks compress well.
            if (avg_faces_per_node > 8000 || n_faces > 2500000) {
                hard_limit = std::min(hard_limit, 1);
            } else if (avg_faces_per_node > 5000) {
                hard_limit = std::min(hard_limit, 1);
            } else if (avg_faces_per_node > 3000) {
                hard_limit = std::min(hard_limit, 2);
            } else if (n_faces > 1500000) {
                hard_limit = std::min(hard_limit, 8);
            } else if (n_faces > 1000000) {
                hard_limit = std::min(hard_limit, 12);
            } else if (n_faces > 500000) {
                hard_limit = std::min(hard_limit, 16);
            }
        } else {
            // Without out-of-core storage, finished blocks stay in memory
            if (n_faces > 1500000) {
                hard_limit = std::min(hard_limit, 2);
            } else if (n_faces > 1000000) {
                hard_limit = std::min(hard_limit, 4);
            } else if (n_faces > 500000) {
                hard_limit = std::min(hard_limit, 6);
            }
        }
    } else {
        // SVD computes every block entry by entry, O(n^2) memory per thread
        if (avg_faces_per_node > 10000) {
            hard_limit = 2;
        } else if (avg_faces_per_node > 5000) {
            hard_limit = 4;
        } else if (avg_faces_per_node > 2000) {
            hard_limit = 8;
        }
    }

    if (hard_limit < threads_to_use) {
        std::cout << "    Hard limit applied: " << hard_limit << " threads "
                  << "(block size safety)" << std::endl;
        threads_to_use = hard_limit;
    }

    // hmatrix_threads can only lower the count
    if (config_.hmatrix_threads > 0 && config_.hmatrix_threads < threads_to_use) {
        std::cout << "    Manual thread limit: " << config_.hmatrix_threads << " threads" << std::endl;
        threads_to_use = config_.hmatrix_threads;
    }

    // PTM_HMATRIX_THREADS sets the count, higher or lower, over every limit above
    if (const char* env_threads = std::getenv("PTM_HMATRIX_THREADS")) {
        int t = std::atoi(env_threads);
        if (t > 0) {
            std::cout << "    Env PTM_HMATRIX_THREADS=" << t
                      << " (overrides " << threads_to_use << ")" << std::endl;
            threads_to_use = t;
        }
    }

    std::cout << "    Final thread count: " << threads_to_use << std::endl;
    omp_set_num_threads(threads_to_use);
    hmatrix_build_threads_ = threads_to_use;
    std::cout << std::flush;

    auto block_start_time = std::chrono::high_resolution_clock::now();
    std::atomic<double> estimated_remaining_sec{-1.0};

    // Memory report every 10% of the blocks, but at most once per 5000 blocks
    size_t memory_report_interval = std::max(total_blocks / 10, static_cast<size_t>(5000));
    size_t last_memory_report = 0;

    // Root block (i, j) is stored at i * N + j, the layout prepareMatvecSchedule() relies on
    if (use_octree_) {
        #pragma omp parallel for schedule(dynamic) collapse(2)
        for (size_t i = 0; i < octree_nodes.size(); ++i) {
            for (size_t j = 0; j < octree_nodes.size(); ++j) {
                size_t block_idx = i * octree_nodes.size() + j;
                root_blocks_[block_idx] = buildBlock(octree_nodes[i], octree_nodes[j], start_depth);

                size_t completed = ++blocks_completed;
                if (completed % progress_interval == 0 || completed == total_blocks) {
                    #pragma omp critical(hmatrix_progress)
                    {
                        auto now = std::chrono::high_resolution_clock::now();
                        double elapsed_sec = std::chrono::duration<double>(now - block_start_time).count();
                        int pct = static_cast<int>(100 * completed / total_blocks);

                        std::string time_str;
                        if (completed > total_blocks / 100 && completed < total_blocks) {
                            double rate = completed / elapsed_sec;
                            double remaining = (total_blocks - completed) / rate;
                            estimated_remaining_sec.store(remaining);

                            if (remaining < 60) {
                                time_str = " (~" + std::to_string(int(remaining)) + "s remaining)";
                            } else if (remaining < 3600) {
                                int mins = int(remaining / 60);
                                int secs = int(remaining) % 60;
                                time_str = " (~" + std::to_string(mins) + "m " + std::to_string(secs) + "s remaining)";
                            } else {
                                int hours = int(remaining / 3600);
                                int mins = (int(remaining) % 3600) / 60;
                                time_str = " (~" + std::to_string(hours) + "h " + std::to_string(mins) + "m remaining)";
                            }
                        }

                        std::cout << "\r  Block build progress: " << pct << "% ("
                                  << completed << "/" << total_blocks << ")" << time_str
                                  << "          " << std::flush;

                        if (completed - last_memory_report >= memory_report_interval) {
                            last_memory_report = completed;
                            size_t avail_mem = getAvailableMemory();
                            size_t idx_mem = g_total_index_bytes.load();

                            // Warn when the blocks created so far exceed five times the
                            // root count before half the roots are done
                            size_t total_blocks_created = num_zero_blocks_ + num_sparse_blocks_ +
                                num_lowrank_blocks_ + num_hierarchical_blocks_ + num_disk_blocks_;
                            size_t expected_blocks_at_completion = (total_blocks_created * total_blocks) / std::max(completed, size_t(1));

                            if (total_blocks_created > 5 * total_blocks && completed < total_blocks / 2) {
                                std::cout << std::endl << "  [WARNING] Block explosion detected! "
                                          << total_blocks_created << " blocks created from "
                                          << completed << " root pairs" << std::endl;
                                std::cout << "  [WARNING] Expected at completion: ~"
                                          << expected_blocks_at_completion << " blocks" << std::endl;
                                std::cout << "  [WARNING] Consider increasing min_block_size or disabling H-matrix" << std::endl;
                            }

                            if (avail_mem < 10ULL * 1024 * 1024 * 1024) {
                                std::cout << std::endl << "  [WARNING] Low memory: "
                                          << (avail_mem / (1024.0 * 1024.0 * 1024.0)) << " GB available"
                                          << std::endl;
                            }

                            std::cout << std::endl << "  [MEM] Available: "
                                      << std::fixed << std::setprecision(1)
                                      << (avail_mem / (1024.0 * 1024.0 * 1024.0)) << " GB, "
                                      << "Index storage: " << (idx_mem / (1024.0 * 1024.0)) << " MB"
                                      << std::endl;

                            std::cout << "  [MEM] Blocks: Zero=" << num_zero_blocks_
                                      << ", Sparse=" << num_sparse_blocks_
                                      << ", LowRank=" << num_lowrank_blocks_
                                      << ", Hier=" << num_hierarchical_blocks_
                                      << ", Disk=" << num_disk_blocks_
                                      << std::endl;

                            // Rough per-block overheads [bytes]: 16 for a zero block, 64 for
                            // a disk descriptor, 256 for a hierarchical block with its child
                            // list, 56 for each HMatrixBlock. In-memory block data are not counted.
                            size_t zero_mem = num_zero_blocks_ * 16;
                            size_t disk_mem = num_disk_blocks_ * 64;
                            size_t hier_mem = num_hierarchical_blocks_ * 256;
                            size_t struct_overhead = (num_zero_blocks_ + num_sparse_blocks_ +
                                                      num_lowrank_blocks_ + num_hierarchical_blocks_ +
                                                      num_disk_blocks_) * 56;
                            size_t est_overhead = zero_mem + disk_mem + hier_mem + struct_overhead + idx_mem;

                            std::cout << "  [MEM] Est. tree overhead: "
                                      << (est_overhead / (1024.0 * 1024.0)) << " MB"
                                      << ", Hier recursions: " << g_hierarchical_recursions.load()
                                      << std::endl;

                            size_t small_count = g_small_blocks_count.load();
                            size_t small_bytes = g_small_blocks_bytes.load();
                            std::cout << "  [MEM] Small blocks in RAM: " << small_count
                                      << " (" << (small_bytes / (1024.0 * 1024.0)) << " MB)"
                                      << std::endl;

                            std::cout << "  [MEM] ACA: " << g_aca_successes.load() << "/" << g_aca_attempts.load()
                                      << ", Sparse fallback: " << g_sparse_fallback_calls.load()
                                      << ", Skipped: " << g_sparse_fallback_skipped.load()
                                      << std::endl;

                            constexpr size_t CRITICAL_MEMORY_GB = 20;
                            if (avail_mem < CRITICAL_MEMORY_GB * 1024ULL * 1024ULL * 1024ULL) {
                                std::cout << "  [MEM] WARNING: Available memory critically low! "
                                          << "Consider using --rad-hmatrix-threads to limit threads "
                                          << "or increasing system memory." << std::endl;
                            }

                            // No cache flush is needed here. On macOS the out-of-core file
                            // is opened with F_NOCACHE (initOutOfCore), so its writes do not
                            // stay in the buffer cache. F_FULLFSYNC would not evict pages.
                        }
                    }
                }
            }
        }
    } else {
        #pragma omp parallel for schedule(dynamic) collapse(2)
        for (size_t i = 0; i < quadtree_nodes.size(); ++i) {
            for (size_t j = 0; j < quadtree_nodes.size(); ++j) {
                size_t block_idx = i * quadtree_nodes.size() + j;
                root_blocks_[block_idx] = buildBlock(quadtree_nodes[i], quadtree_nodes[j], start_depth);

                size_t completed = ++blocks_completed;
                if (completed % progress_interval == 0 || completed == total_blocks) {
                    #pragma omp critical(hmatrix_progress)
                    {
                        auto now = std::chrono::high_resolution_clock::now();
                        double elapsed_sec = std::chrono::duration<double>(now - block_start_time).count();
                        int pct = static_cast<int>(100 * completed / total_blocks);

                        std::string time_str;
                        if (completed > total_blocks / 100 && completed < total_blocks) {
                            double rate = completed / elapsed_sec;
                            double remaining = (total_blocks - completed) / rate;
                            estimated_remaining_sec.store(remaining);

                            if (remaining < 60) {
                                time_str = " (~" + std::to_string(int(remaining)) + "s remaining)";
                            } else if (remaining < 3600) {
                                int mins = int(remaining / 60);
                                int secs = int(remaining) % 60;
                                time_str = " (~" + std::to_string(mins) + "m " + std::to_string(secs) + "s remaining)";
                            } else {
                                int hours = int(remaining / 3600);
                                int mins = (int(remaining) % 3600) / 60;
                                time_str = " (~" + std::to_string(hours) + "h " + std::to_string(mins) + "m remaining)";
                            }
                        }

                        std::cout << "\r  Block build progress: " << pct << "% ("
                                  << completed << "/" << total_blocks << ")" << time_str
                                  << "          " << std::flush;
                    }
                }
            }
        }
    }
    std::cout << std::endl;

    // The tree is not needed after the block build. Every node holds a copy of
    // its face list, so the tree takes memory of order n_faces times the depth.
    if (use_octree_ && octree_root_) {
        octree_root_.reset();
        std::cout << "  Freed octree after block building" << std::endl;
    } else if (quadtree_root_) {
        quadtree_root_.reset();
        std::cout << "  Freed quadtree after block building" << std::endl;
    }

    // Close the out-of-core file for writing, map it, and point every DiskBlock,
    // including those inside hierarchical blocks, at the mapping
    if (out_of_core_enabled_) {
        finalizeOutOfCore();

        std::function<void(HMatrixBlock*)> updateMmapBase = [&](HMatrixBlock* block) {
            if (!block) return;

            if (std::holds_alternative<DiskBlock>(block->data)) {
                auto& disk = std::get<DiskBlock>(block->data);
                disk.mmap_base = out_of_core_mmap_;
            } else if (std::holds_alternative<HierarchicalBlock>(block->data)) {
                auto& hier = std::get<HierarchicalBlock>(block->data);
                for (auto& child : hier.children) {
                    updateMmapBase(child.get());
                }
            }
        };

        for (auto& block : root_blocks_) {
            updateMmapBase(block.get());
        }

        std::cout << "  Out-of-core: " << num_disk_blocks_ << " blocks written to disk" << std::endl;
    }

    omp_set_num_threads(max_threads);

    auto phase3_end = std::chrono::high_resolution_clock::now();
    double phase3_ms = std::chrono::duration<double, std::milli>(phase3_end - phase3_start).count();

    auto end_time = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end_time - start_time).count();

    // Reports below are printed whatever the verbose setting. A clamped
    // near-field view factor means the quadrature exceeded the physical bound.
    // This report prints nothing when no clamp occurred.
    reportNearFieldBoundClamps("H-matrix builder",
                               rad_config_.nearfield_quadrature_order);
    reportVisibilityUnresolvable("H-matrix builder");

    // Entries from the ACA row and column generators, and how close those
    // pairs came to the near-field window. The printed label "r/4d" is r/(w d)
    // for the configured window factor w.
    {
        const size_t cp = g_cross_pairs.load();
        std::cout << "  ACA cross-generator entries: " << cp;
        if (cp > 0) {
            std::cout << "; near field (r < 4d): " << g_cross_near_pairs.load()
                      << "; closest approach r/4d = " << std::fixed << std::setprecision(3)
                      << g_cross_min_r_over_4d.load() << std::defaultfloat;
        } else {
            std::cout << " (ACA did not run on this mesh)";
        }
        std::cout << std::endl;
    }

    // Near-field pairs whose M1 value is below the storage floor. They are
    // passed to the quadrature, since M1 is the estimate that is wrong there.
    std::cout << "  Near pairs that bypassed the M1 pre-cull: "
              << g_precull_near_bypassed.load() << std::endl;

    // Blocks stored short of compression_tolerance because the SVD rank cap
    // bound. A warning, or a stop with PTM_HMATRIX_RANK_CAP_FATAL=1.
    {
        const size_t capped = g_svd_rank_capped.load();
        if (capped > 0) {
            std::cout << "  WARNING: SVD rank cap BOUND on " << capped << " of "
                      << g_svd_compress_calls.load() << " compressed blocks: "
                      << "compression_tolerance = " << config_.compression_tolerance
                      << " was NOT met there. max_svd_rank = " << config_.max_svd_rank
                      << ", spectrum asked for up to " << g_svd_rank_cap_worst_want.load()
                      << "; worst delivered relative residual "
                      << std::scientific << std::setprecision(3)
                      << g_svd_rank_cap_worst_resid.load() << std::defaultfloat
                      << ". This matrix is COARSER than its configured tolerance; "
                         "set PTM_HMATRIX_RANK_CAP_FATAL=1 to make that a stop "
                         "instead of a warning." << std::endl;
            const char* fatal = std::getenv("PTM_HMATRIX_RANK_CAP_FATAL");
            if (fatal && std::string(fatal) == "1") {
                std::cerr << "\nFATAL: PTM_HMATRIX_RANK_CAP_FATAL=1 and the SVD rank cap "
                             "bound on " << capped << " block(s).\n"
                             "  The H-matrix does not meet its stated compression "
                             "tolerance, so this run refuses to continue on it."
                          << std::endl;
                std::exit(1);
            }
        }
    }

    if (config_.verbose) {
        std::cout << "  H-matrix build completed in " << elapsed << " seconds" << std::endl;
        std::cout << "  Phase timing breakdown:" << std::endl;
        std::cout << "    Face precompute:  " << std::fixed << std::setprecision(2) << phase1_ms << " ms ("
                  << (100.0 * phase1_ms / (elapsed * 1000.0)) << "%)" << std::endl;
        std::cout << "    Quadtree build:   " << phase2_ms << " ms ("
                  << (100.0 * phase2_ms / (elapsed * 1000.0)) << "%)" << std::endl;
        std::cout << "    Block build:      " << phase3_ms << " ms ("
                  << (100.0 * phase3_ms / (elapsed * 1000.0)) << "%)" << std::endl;
        printProfilingCounters(phase3_ms);
        printStatistics();
    }
}

bool HMatrixViewFactor::canClustersSeeEachOther(
    QuadtreeNode* row_node,
    QuadtreeNode* col_node) const {

    // Mean normal and mean center of each cluster. The mean normal is not
    // normalized, so a cluster with spread normals is culled less often.
    std::array<double, 3> avg_normal_row = {{0, 0, 0}};
    std::array<double, 3> avg_center_row = {{0, 0, 0}};
    for (int idx : row_node->face_indices) {
        avg_normal_row[0] += face_normals_[idx][0];
        avg_normal_row[1] += face_normals_[idx][1];
        avg_normal_row[2] += face_normals_[idx][2];
        avg_center_row[0] += face_centers_[idx][0];
        avg_center_row[1] += face_centers_[idx][1];
        avg_center_row[2] += face_centers_[idx][2];
    }
    double n_row = static_cast<double>(row_node->face_indices.size());
    if (n_row > 0) {
        avg_normal_row[0] /= n_row;
        avg_normal_row[1] /= n_row;
        avg_normal_row[2] /= n_row;
        avg_center_row[0] /= n_row;
        avg_center_row[1] /= n_row;
        avg_center_row[2] /= n_row;
    }

    std::array<double, 3> avg_normal_col = {{0, 0, 0}};
    std::array<double, 3> avg_center_col = {{0, 0, 0}};
    for (int idx : col_node->face_indices) {
        avg_normal_col[0] += face_normals_[idx][0];
        avg_normal_col[1] += face_normals_[idx][1];
        avg_normal_col[2] += face_normals_[idx][2];
        avg_center_col[0] += face_centers_[idx][0];
        avg_center_col[1] += face_centers_[idx][1];
        avg_center_col[2] += face_centers_[idx][2];
    }
    double n_col = static_cast<double>(col_node->face_indices.size());
    if (n_col > 0) {
        avg_normal_col[0] /= n_col;
        avg_normal_col[1] /= n_col;
        avg_normal_col[2] /= n_col;
        avg_center_col[0] /= n_col;
        avg_center_col[1] /= n_col;
        avg_center_col[2] /= n_col;
    }

    // Unit vector from the row cluster to the column cluster
    auto r_vec = subtract(avg_center_col, avg_center_row);
    double r2 = dot(r_vec, r_vec);
    if (r2 < 1e-20) return true;  // coincident mean centers: no direction, keep the block

    double r = std::sqrt(r2);
    std::array<double, 3> r_hat = {{r_vec[0] / r, r_vec[1] / r, r_vec[2] / r}};

    // The row cluster faces the column cluster when dot_row > 0, and the column
    // cluster faces the row cluster when dot_col < 0. The block is culled when
    // either faces away by more than the threshold, which is loose because the
    // test uses means.
    double dot_row = dot(avg_normal_row, r_hat);
    double dot_col = dot(avg_normal_col, r_hat);

    static constexpr double CLUSTER_BACKFACE_THRESHOLD = -0.5;

    if (dot_row < CLUSTER_BACKFACE_THRESHOLD) return false;

    if (dot_col > -CLUSTER_BACKFACE_THRESHOLD) return false;

    return true;
}

// Same test as the quadtree version above
bool HMatrixViewFactor::canClustersSeeEachOther(
    OctreeNode* row_node,
    OctreeNode* col_node) const {

    std::array<double, 3> avg_normal_row = {{0, 0, 0}};
    std::array<double, 3> avg_center_row = {{0, 0, 0}};
    for (int idx : row_node->face_indices) {
        avg_normal_row[0] += face_normals_[idx][0];
        avg_normal_row[1] += face_normals_[idx][1];
        avg_normal_row[2] += face_normals_[idx][2];
        avg_center_row[0] += face_centers_[idx][0];
        avg_center_row[1] += face_centers_[idx][1];
        avg_center_row[2] += face_centers_[idx][2];
    }
    double n_row = static_cast<double>(row_node->face_indices.size());
    if (n_row > 0) {
        avg_normal_row[0] /= n_row;
        avg_normal_row[1] /= n_row;
        avg_normal_row[2] /= n_row;
        avg_center_row[0] /= n_row;
        avg_center_row[1] /= n_row;
        avg_center_row[2] /= n_row;
    }

    std::array<double, 3> avg_normal_col = {{0, 0, 0}};
    std::array<double, 3> avg_center_col = {{0, 0, 0}};
    for (int idx : col_node->face_indices) {
        avg_normal_col[0] += face_normals_[idx][0];
        avg_normal_col[1] += face_normals_[idx][1];
        avg_normal_col[2] += face_normals_[idx][2];
        avg_center_col[0] += face_centers_[idx][0];
        avg_center_col[1] += face_centers_[idx][1];
        avg_center_col[2] += face_centers_[idx][2];
    }
    double n_col = static_cast<double>(col_node->face_indices.size());
    if (n_col > 0) {
        avg_normal_col[0] /= n_col;
        avg_normal_col[1] /= n_col;
        avg_normal_col[2] /= n_col;
        avg_center_col[0] /= n_col;
        avg_center_col[1] /= n_col;
        avg_center_col[2] /= n_col;
    }

    // Unit vector from the row cluster to the column cluster
    auto r_vec = subtract(avg_center_col, avg_center_row);
    double r2 = dot(r_vec, r_vec);
    if (r2 < 1e-20) return true;  // coincident mean centers: no direction, keep the block

    double r = std::sqrt(r2);
    std::array<double, 3> r_hat = {{r_vec[0] / r, r_vec[1] / r, r_vec[2] / r}};

    double dot_row = dot(avg_normal_row, r_hat);
    double dot_col = dot(avg_normal_col, r_hat);

    static constexpr double CLUSTER_BACKFACE_THRESHOLD = -0.5;

    if (dot_row < CLUSTER_BACKFACE_THRESHOLD) return false;
    if (dot_col > -CLUSTER_BACKFACE_THRESHOLD) return false;

    return true;
}

std::unique_ptr<HMatrixBlock> HMatrixViewFactor::buildBlock(
    QuadtreeNode* row_node,
    QuadtreeNode* col_node,
    int depth) {

    // Index lists are copied into the block only for a block with entries.
    // A ZeroBlock carries none.
    auto block = std::make_unique<HMatrixBlock>();

    int n_rows = static_cast<int>(row_node->face_indices.size());
    int n_cols = static_cast<int>(col_node->face_indices.size());

    const std::vector<int>& row_faces = row_node->face_indices;
    const std::vector<int>& col_faces = col_node->face_indices;

    if (n_rows == 0 || n_cols == 0) {
        ZeroBlock zero;
        zero.n_rows = n_rows;
        zero.n_cols = n_cols;
        block->data = zero;
        #pragma omp atomic
        num_zero_blocks_++;
        return block;
    }

    // Back-facing cull on the cluster mean normals
    auto cull_start = std::chrono::high_resolution_clock::now();
    bool clusters_visible = canClustersSeeEachOther(row_node, col_node);
    auto cull_end = std::chrono::high_resolution_clock::now();
    g_time_cluster_cull_us += std::chrono::duration_cast<std::chrono::microseconds>(cull_end - cull_start).count();
    g_cluster_cull_calls++;

    if (!clusters_visible) {
        g_cluster_culled++;
        ZeroBlock zero;
        zero.n_rows = n_rows;
        zero.n_cols = n_cols;
        block->data = zero;
        #pragma omp atomic
        num_zero_blocks_++;
        return block;
    }

    // Small block: compute every entry, then offer it to the SVD truncation
    if (n_rows * n_cols <= config_.min_block_size * config_.min_block_size) {
        SparseBlock sparse;
        auto vf_start = std::chrono::high_resolution_clock::now();
        computeViewFactorBlock(row_faces, col_faces, sparse);
        auto vf_end = std::chrono::high_resolution_clock::now();
        g_time_view_factor_us += std::chrono::duration_cast<std::chrono::microseconds>(vf_end - vf_start).count();
        g_view_factor_calls++;

        if (sparse.values.empty()) {
            ZeroBlock zero;
            zero.n_rows = n_rows;
            zero.n_cols = n_cols;
            block->data = zero;
            #pragma omp atomic
            num_zero_blocks_++;
        } else {
            g_small_blocks_count++;

            #pragma omp atomic
            total_nnz_ += sparse.values.size();

            LowRankBlock lowrank;
            auto svd_start = std::chrono::high_resolution_clock::now();
            bool compressed = tryCompressToLowRank(sparse, lowrank, config_.compression_tolerance);
            auto svd_end = std::chrono::high_resolution_clock::now();
            g_time_svd_us += std::chrono::duration_cast<std::chrono::microseconds>(svd_end - svd_start).count();
            g_svd_calls++;

            // With out-of-core storage, small blocks also go to disk
            if (out_of_core_enabled_) {
                std::vector<int> row_faces_copy(row_faces);
                std::vector<int> col_faces_copy(col_faces);
                DiskBlock disk;
                if (compressed) {
                    disk = writeBlockToDisk(lowrank, row_faces_copy, col_faces_copy);
                } else {
                    disk = writeBlockToDisk(sparse, row_faces_copy, col_faces_copy);
                }
                block->data = disk;
                // The index lists stay on the block. writeBinary() saves them, and
                // a block loaded without them is skipped by HMatrixBlock::matvec(),
                // which would drop its flux.
                block->row_indices = row_faces;
                block->col_indices = col_faces;
                #pragma omp atomic
                num_disk_blocks_++;
            } else {
                block->row_indices = row_faces;
                block->col_indices = col_faces;
                size_t index_bytes = (n_rows + n_cols) * sizeof(int);
                g_total_index_bytes += index_bytes;

                if (compressed) {
                    size_t block_bytes = lowrank.memoryBytes();
                    g_small_blocks_bytes += block_bytes;
                    block->data = std::move(lowrank);
                    #pragma omp atomic
                    num_lowrank_blocks_++;
                } else {
                    size_t block_bytes = sparse.memoryBytes();
                    g_small_blocks_bytes += block_bytes;
                    block->data = std::move(sparse);
                    #pragma omp atomic
                    num_sparse_blocks_++;
                }
            }
        }
        return block;
    }

    // Admissible (well-separated) block: low-rank compression
    if (isAdmissible(row_node, col_node)) {

        if (config_.compression_method == CompressionMethod::ACA) {
            LowRankBlock lowrank;
            auto aca_start = std::chrono::high_resolution_clock::now();
            bool aca_success = tryCompressToLowRankACA(
                row_faces, col_faces,
                lowrank, config_.aca_tolerance);
            auto aca_end = std::chrono::high_resolution_clock::now();
            g_time_svd_us += std::chrono::duration_cast<std::chrono::microseconds>(aca_end - aca_start).count();
            g_svd_calls++;

            if (aca_success) {
                if (out_of_core_enabled_) {
                    std::vector<int> row_faces_copy(row_faces);
                    std::vector<int> col_faces_copy(col_faces);
                    DiskBlock disk = writeBlockToDisk(lowrank, row_faces_copy, col_faces_copy);

                    block->data = disk;
                    // Index lists stay on the block (see the small-block case)
                    block->row_indices = row_faces;
                    block->col_indices = col_faces;

                    #pragma omp atomic
                    num_disk_blocks_++;
                } else {
                    block->row_indices = row_faces;
                    block->col_indices = col_faces;
                    size_t index_bytes = (n_rows + n_cols) * sizeof(int);
                    g_total_index_bytes += index_bytes;

                    block->data = std::move(lowrank);
                    #pragma omp atomic
                    num_lowrank_blocks_++;
                }
                return block;
            }

            // ACA failed. A block of at most 500 faces per side is computed
            // entry by entry. A larger one is stored as zero on this path,
            // which has no bisection.
            constexpr size_t MAX_DIRECT_COMPUTE = 500;
            if (n_rows <= MAX_DIRECT_COMPUTE && n_cols <= MAX_DIRECT_COMPUTE) {
                SparseBlock sparse;
                computeViewFactorBlock(row_faces, col_faces, sparse);

                if (sparse.values.empty()) {
                    ZeroBlock zero;
                    zero.n_rows = n_rows;
                    zero.n_cols = n_cols;
                    block->data = zero;
                    #pragma omp atomic
                    num_zero_blocks_++;
                } else {
                    #pragma omp atomic
                    total_nnz_ += sparse.values.size();

                    if (out_of_core_enabled_) {
                        std::vector<int> row_faces_copy(row_faces);
                        std::vector<int> col_faces_copy(col_faces);
                        DiskBlock disk = writeBlockToDisk(sparse, row_faces_copy, col_faces_copy);
                        block->data = disk;
                        // Index lists stay on the block (see the small-block case)
                        block->row_indices = row_faces;
                        block->col_indices = col_faces;
                        #pragma omp atomic
                        num_disk_blocks_++;
                    } else {
                        block->row_indices = row_faces;
                        block->col_indices = col_faces;
                        g_total_index_bytes += (n_rows + n_cols) * sizeof(int);
                        block->data = std::move(sparse);
                        #pragma omp atomic
                        num_sparse_blocks_++;
                    }
                }
                return block;
            } else {
                g_aca_fail_to_zero++;
                ZeroBlock zero;
                zero.n_rows = n_rows;
                zero.n_cols = n_cols;
                block->data = zero;
                #pragma omp atomic
                num_zero_blocks_++;
                return block;
            }
        }

        // SVD method: compute every entry, then truncate the SVD. O(n^2) memory per block.
        if (config_.compression_method == CompressionMethod::SVD) {
            SparseBlock sparse;
            auto vf_start = std::chrono::high_resolution_clock::now();
            computeViewFactorBlock(row_faces, col_faces, sparse);
            auto vf_end = std::chrono::high_resolution_clock::now();
            g_time_view_factor_us += std::chrono::duration_cast<std::chrono::microseconds>(vf_end - vf_start).count();
            g_view_factor_calls++;

            if (sparse.values.empty()) {
                ZeroBlock zero;
                zero.n_rows = n_rows;
                zero.n_cols = n_cols;
                block->data = zero;
                #pragma omp atomic
                num_zero_blocks_++;
                return block;
            }

            block->row_indices = row_faces;
            block->col_indices = col_faces;
            size_t index_bytes = (n_rows + n_cols) * sizeof(int);
            g_total_index_bytes += index_bytes;

            #pragma omp atomic
            total_nnz_ += sparse.values.size();

            LowRankBlock lowrank;
            auto svd_start = std::chrono::high_resolution_clock::now();
            bool compressed = tryCompressToLowRank(sparse, lowrank, config_.compression_tolerance);
            auto svd_end = std::chrono::high_resolution_clock::now();
            g_time_svd_us += std::chrono::duration_cast<std::chrono::microseconds>(svd_end - svd_start).count();
            g_svd_calls++;

            if (compressed) {
                block->data = std::move(lowrank);
                #pragma omp atomic
                num_lowrank_blocks_++;
                return block;
            }

            block->data = std::move(sparse);
            #pragma omp atomic
            num_sparse_blocks_++;
            return block;
        }

        // Both compression methods return above, so an admissible block does
        // not reach the code below
    }

    // Inadmissible block: split into child-cluster pairs while fewer than
    // max_hierarchical_levels levels lie between this depth and start_depth_
    int hierarchical_depth = depth - start_depth_;
    bool hierarchical_limit_exceeded = hierarchical_depth >= config_.max_hierarchical_levels;

    if (!row_node->is_leaf && !col_node->is_leaf &&
        depth < config_.max_tree_depth && !hierarchical_limit_exceeded) {

        g_hierarchical_recursions++;

        // The children carry the index lists, so this block stores none
        HierarchicalBlock hier;
        hier.n_rows = n_rows;
        hier.n_cols = n_cols;

        int num_valid_pairs = 0;
        for (int ri = 0; ri < 4; ++ri) {
            if (!row_node->children[ri]) continue;
            for (int ci = 0; ci < 4; ++ci) {
                if (!col_node->children[ci]) continue;
                num_valid_pairs++;
            }
        }

        // A single child pair would repeat this block
        if (num_valid_pairs >= 2) {
            hier.children.reserve(num_valid_pairs);

            for (int ri = 0; ri < 4; ++ri) {
                if (!row_node->children[ri]) continue;
                for (int ci = 0; ci < 4; ++ci) {
                    if (!col_node->children[ci]) continue;

                    auto child_block = buildBlock(
                        row_node->children[ri].get(),
                        col_node->children[ci].get(),
                        depth + 1);

                    if (child_block) {
                        hier.children.push_back(std::move(child_block));
                    }
                }
            }

            if (!hier.children.empty()) {
                block->data = std::move(hier);
                #pragma omp atomic
                num_hierarchical_blocks_++;
                return block;
            }
        }
    }

    // Not subdivided: compute every entry, O(n^2) memory. Under ACA a block
    // with a side above the cap is stored as zero instead. The cap is 300 faces
    // in memory and 5000 with out-of-core storage, where finished blocks leave
    // memory. PTM_HMATRIX_SPARSE_CAP overrides it.
    static const size_t sparse_cap_override_q = [](){
        const char* e = std::getenv("PTM_HMATRIX_SPARSE_CAP");
        return e ? std::strtoul(e, nullptr, 10) : 0UL;
    }();
    const size_t max_sparse_size_q = sparse_cap_override_q ? sparse_cap_override_q
                                                           : (out_of_core_enabled_ ? 5000 : 300);

    if (config_.compression_method == CompressionMethod::ACA &&
        (n_rows > max_sparse_size_q || n_cols > max_sparse_size_q)) {
        // Near-field coupling of this block is lost. Counted and printed.
        g_sparse_fallback_skipped++;
        ZeroBlock zero;
        zero.n_rows = n_rows;
        zero.n_cols = n_cols;
        block->data = zero;
        #pragma omp atomic
        num_zero_blocks_++;
        return block;
    }

    g_sparse_fallback_calls++;
    SparseBlock sparse;
    computeViewFactorBlock(row_faces, col_faces, sparse);

    if (sparse.values.empty()) {
        ZeroBlock zero;
        zero.n_rows = n_rows;
        zero.n_cols = n_cols;
        block->data = zero;
        #pragma omp atomic
        num_zero_blocks_++;
    } else {
        block->row_indices = row_faces;
        block->col_indices = col_faces;
        size_t index_bytes = (n_rows + n_cols) * sizeof(int);
        g_total_index_bytes += index_bytes;

        #pragma omp atomic
        total_nnz_ += sparse.values.size();
        block->data = std::move(sparse);
        #pragma omp atomic
        num_sparse_blocks_++;
    }

    return block;
}

// ============================================================================
// Bisection of a large block by face lists
// ============================================================================
// The face lists are split directly, not through octree children, which may
// be leaves. Each level halves the longer list and the halves partition it, so
// the work is linear in block size. Working memory is bounded at every level:
// ACA runs on no side above the ACA cap, and a leaf computed entry by entry has
// sides of at most subdiv_leaf_size. Both sides reach that size after finitely
// many halvings, so the recursion ends there. The depth cap of 64 is a
// backstop.
std::unique_ptr<HMatrixBlock> HMatrixViewFactor::buildAdmissibleSubdivided(
    const std::vector<int>& row_faces,
    const std::vector<int>& col_faces,
    int subdiv_depth,
    bool try_aca) {

    const int n_rows = static_cast<int>(row_faces.size());
    const int n_cols = static_cast<int>(col_faces.size());
    const size_t leaf = static_cast<size_t>(std::max(1, config_.subdiv_leaf_size));
    const size_t aca_cap = getAcaCap();

    // One leaf for the pair (rf, cf): a low-rank block if ACA succeeds, else a
    // block computed entry by entry if both sides are at most `leaf`, else
    // nullptr, which means bisect. Storage follows buildBlock(), including
    // out-of-core writes and the index lists on every block with entries. ACA
    // is skipped at subdiv_depth 0, since the caller came here because ACA on
    // the whole block was skipped or failed.
    auto emit_leaf = [&](const std::vector<int>& rf,
                         const std::vector<int>& cf) -> std::unique_ptr<HMatrixBlock> {
        const int rn = static_cast<int>(rf.size());
        const int cn = static_cast<int>(cf.size());
        auto blk = std::make_unique<HMatrixBlock>();

        // (a) ACA within the cap. Not tried for inadmissible blocks
        // (try_aca false). Their entries are not low rank, so a rank-capped ACA
        // would underestimate the coupling and can give small negative entries.
        if (try_aca && subdiv_depth > 0 &&
            (aca_cap == 0 || ((size_t)rn <= aca_cap && (size_t)cn <= aca_cap)) &&
            rn >= config_.aca_min_block_size && cn >= config_.aca_min_block_size) {
            LowRankBlock lowrank;
            auto t0 = std::chrono::high_resolution_clock::now();
            bool ok = tryCompressToLowRankACA(rf, cf, lowrank, config_.aca_tolerance);
            auto t1 = std::chrono::high_resolution_clock::now();
            g_time_svd_us += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
            g_svd_calls++;
            if (ok) {
                if (out_of_core_enabled_) {
                    std::vector<int> rc(rf), cc(cf);
                    blk->data = writeBlockToDisk(lowrank, rc, cc);
                    blk->row_indices = rf;
                    blk->col_indices = cf;
                    #pragma omp atomic
                    num_disk_blocks_++;
                } else {
                    blk->row_indices = rf;
                    blk->col_indices = cf;
                    g_total_index_bytes += (rn + cn) * sizeof(int);
                    blk->data = std::move(lowrank);
                    #pragma omp atomic
                    num_lowrank_blocks_++;
                }
                g_subdiv_leaves_lowrank++;
                return blk;
            }
        }

        // (b) Every entry computed
        if ((size_t)rn <= leaf && (size_t)cn <= leaf) {
            SparseBlock sparse;
            computeViewFactorBlock(rf, cf, sparse);
            if (sparse.values.empty()) {
                ZeroBlock zero;
                zero.n_rows = rn;
                zero.n_cols = cn;
                blk->data = zero;
                #pragma omp atomic
                num_zero_blocks_++;
                g_subdiv_leaves_zero++;
            } else {
                #pragma omp atomic
                total_nnz_ += sparse.values.size();
                if (out_of_core_enabled_) {
                    std::vector<int> rc(rf), cc(cf);
                    blk->data = writeBlockToDisk(sparse, rc, cc);
                    blk->row_indices = rf;
                    blk->col_indices = cf;
                    #pragma omp atomic
                    num_disk_blocks_++;
                } else {
                    blk->row_indices = rf;
                    blk->col_indices = cf;
                    g_total_index_bytes += (rn + cn) * sizeof(int);
                    blk->data = std::move(sparse);
                    #pragma omp atomic
                    num_sparse_blocks_++;
                }
                g_subdiv_leaves_sparse++;
            }
            return blk;
        }

        // (c) Bisect
        return nullptr;
    };

    // Depth backstop. Each level halves a list, so depth 64 needs more than
    // 2^64 faces. If it is reached, the block is stored as zero with a message.
    constexpr int kAbsDepthCap = 64;
    if (subdiv_depth >= kAbsDepthCap &&
        ((size_t)n_rows > leaf || (size_t)n_cols > leaf)) {
        static std::atomic<int> cap_logs{0};
        if (cap_logs.fetch_add(1) < 8) {
            #pragma omp critical(hmatrix_progress)
            std::cout << "  [subdiv] WARNING depth cap hit, zeroing residual "
                      << n_rows << "x" << n_cols << " block (last resort)" << std::endl;
        }
        auto blk = std::make_unique<HMatrixBlock>();
        ZeroBlock zero;
        zero.n_rows = n_rows;
        zero.n_cols = n_cols;
        blk->data = zero;
        #pragma omp atomic
        num_zero_blocks_++;
        g_subdiv_depth_cap_zero++;
        g_aca_fail_to_zero++;   // also counted with the large admissible blocks stored as zero
        return blk;
    }

    // This pair as one leaf, if it qualifies
    if (auto leaf_blk = emit_leaf(row_faces, col_faces)) {
        return leaf_blk;
    }

    // Otherwise split the longer face list at its median centroid along the
    // axis of largest extent, so the halves are balanced
    const bool split_rows = (n_rows >= n_cols);
    const std::vector<int>& src = split_rows ? row_faces : col_faces;

    double lo[3] = { 1e300, 1e300, 1e300 };
    double hi[3] = { -1e300, -1e300, -1e300 };
    for (int f : src) {
        const auto& c = face_centers_[f];
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], c[a]);
            hi[a] = std::max(hi[a], c[a]);
        }
    }
    int axis = 0;
    double best_ext = hi[0] - lo[0];
    for (int a = 1; a < 3; ++a) {
        double ext = hi[a] - lo[a];
        if (ext > best_ext) { best_ext = ext; axis = a; }
    }

    std::vector<int> ordered(src);
    auto mid = ordered.begin() + ordered.size() / 2;
    std::nth_element(ordered.begin(), mid, ordered.end(),
        [&](int p, int q) { return face_centers_[p][axis] < face_centers_[q][axis]; });
    std::vector<int> a_half(ordered.begin(), mid);
    std::vector<int> b_half(mid, ordered.end());

    // If the split leaves a half empty, halve by list position instead
    if (a_half.empty() || b_half.empty()) {
        a_half.assign(src.begin(), src.begin() + src.size() / 2);
        b_half.assign(src.begin() + src.size() / 2, src.end());
    }

    auto hier_blk = std::make_unique<HMatrixBlock>();
    HierarchicalBlock hier;
    hier.n_rows = n_rows;
    hier.n_cols = n_cols;
    // The children carry the index lists
    hier.children.reserve(2);
    if (split_rows) {
        hier.children.push_back(buildAdmissibleSubdivided(a_half, col_faces, subdiv_depth + 1, try_aca));
        hier.children.push_back(buildAdmissibleSubdivided(b_half, col_faces, subdiv_depth + 1, try_aca));
    } else {
        hier.children.push_back(buildAdmissibleSubdivided(row_faces, a_half, subdiv_depth + 1, try_aca));
        hier.children.push_back(buildAdmissibleSubdivided(row_faces, b_half, subdiv_depth + 1, try_aca));
    }
    hier_blk->data = std::move(hier);
    #pragma omp atomic
    num_hierarchical_blocks_++;
    return hier_blk;
}

// ============================================================================
// Block for a pair of octree clusters
// ============================================================================

std::unique_ptr<HMatrixBlock> HMatrixViewFactor::buildBlock(
    OctreeNode* row_node,
    OctreeNode* col_node,
    int depth) {

    // Index lists are copied into the block only for a block with entries.
    // A ZeroBlock carries none, which saves memory on large meshes.
    auto block = std::make_unique<HMatrixBlock>();

    int n_rows = static_cast<int>(row_node->face_indices.size());
    int n_cols = static_cast<int>(col_node->face_indices.size());

    if (n_rows == 0 || n_cols == 0) {
        ZeroBlock zero;
        zero.n_rows = n_rows;
        zero.n_cols = n_cols;
        block->data = zero;
        #pragma omp atomic
        num_zero_blocks_++;
        return block;
    }

    // Back-facing cull on the cluster mean normals
    auto cull_start = std::chrono::high_resolution_clock::now();
    bool clusters_visible = canClustersSeeEachOther(row_node, col_node);
    auto cull_end = std::chrono::high_resolution_clock::now();
    g_time_cluster_cull_us += std::chrono::duration_cast<std::chrono::microseconds>(cull_end - cull_start).count();
    g_cluster_cull_calls++;

    if (!clusters_visible) {
        g_cluster_culled++;
        ZeroBlock zero;
        zero.n_rows = n_rows;
        zero.n_cols = n_cols;
        block->data = zero;
        #pragma omp atomic
        num_zero_blocks_++;
        return block;
    }

    const std::vector<int>& row_faces = row_node->face_indices;
    const std::vector<int>& col_faces = col_node->face_indices;

    // Small block: compute every entry, then offer it to the SVD truncation
    if (n_rows * n_cols <= config_.min_block_size * config_.min_block_size) {
        SparseBlock sparse;
        auto vf_start = std::chrono::high_resolution_clock::now();
        computeViewFactorBlock(row_faces, col_faces, sparse);
        auto vf_end = std::chrono::high_resolution_clock::now();
        g_time_view_factor_us += std::chrono::duration_cast<std::chrono::microseconds>(vf_end - vf_start).count();
        g_view_factor_calls++;

        if (sparse.values.empty()) {
            ZeroBlock zero;
            zero.n_rows = n_rows;
            zero.n_cols = n_cols;
            block->data = zero;
            #pragma omp atomic
            num_zero_blocks_++;
        } else {
            g_small_blocks_count++;

            #pragma omp atomic
            total_nnz_ += sparse.values.size();

            LowRankBlock lowrank;
            auto svd_start = std::chrono::high_resolution_clock::now();
            bool compressed = tryCompressToLowRank(sparse, lowrank, config_.compression_tolerance);
            auto svd_end = std::chrono::high_resolution_clock::now();
            g_time_svd_us += std::chrono::duration_cast<std::chrono::microseconds>(svd_end - svd_start).count();
            g_svd_calls++;

            // With out-of-core storage, small blocks also go to disk
            if (out_of_core_enabled_) {
                std::vector<int> row_faces_copy(row_faces);
                std::vector<int> col_faces_copy(col_faces);
                DiskBlock disk;
                if (compressed) {
                    disk = writeBlockToDisk(lowrank, row_faces_copy, col_faces_copy);
                } else {
                    disk = writeBlockToDisk(sparse, row_faces_copy, col_faces_copy);
                }
                block->data = disk;
                // The index lists stay on the block. writeBinary() saves them, and
                // a block loaded without them is skipped by HMatrixBlock::matvec(),
                // which would drop its flux.
                block->row_indices = row_faces;
                block->col_indices = col_faces;
                #pragma omp atomic
                num_disk_blocks_++;
            } else {
                block->row_indices = row_faces;
                block->col_indices = col_faces;
                size_t index_bytes = (n_rows + n_cols) * sizeof(int);
                g_total_index_bytes += index_bytes;

                if (compressed) {
                    size_t block_bytes = lowrank.memoryBytes();
                    g_small_blocks_bytes += block_bytes;
                    block->data = std::move(lowrank);
                    #pragma omp atomic
                    num_lowrank_blocks_++;
                } else {
                    size_t block_bytes = sparse.memoryBytes();
                    g_small_blocks_bytes += block_bytes;
                    block->data = std::move(sparse);
                    #pragma omp atomic
                    num_sparse_blocks_++;
                }
            }
        }
        return block;
    }

    // Admissible (well-separated) block: low-rank compression
    if (isAdmissible(row_node, col_node)) {

        if (config_.compression_method == CompressionMethod::ACA) {
            // ACA is not run on a block with a side above the ACA cap
            // (PTM_HMATRIX_ACA_CAP). A nearly flat surface, such as a crater
            // floor, is split little by the octree, so one node can hold a very
            // large number of faces, and ACA on such a block costs up to
            // aca_max_rank ray-traced rows and columns of that length.
            const size_t aca_cap = getAcaCap();
            if (aca_cap && ((size_t)n_rows > aca_cap || (size_t)n_cols > aca_cap)) {
                // Bisect into blocks that ACA can take. With subdivision off the
                // block is stored as zero, and its coupling, for example between
                // a crater floor and wall, is lost.
                if (subdivideEnabled(config_)) {
                    static std::atomic<int> sub_logs{0};
                    if (sub_logs.fetch_add(1) < 8) {
                        #pragma omp critical(hmatrix_progress)
                        std::cout << "  [subdiv] bisecting large admissible block "
                                  << n_rows << "x" << n_cols
                                  << " (> aca_cap " << aca_cap << ") instead of zeroing"
                                  << std::endl;
                    }
                    g_admissible_subdivided++;
                    return buildAdmissibleSubdivided(row_faces, col_faces, /*subdiv_depth=*/0);
                }
                static std::atomic<int> capped_logs{0};
                if (capped_logs.fetch_add(1) < 8) {
                    #pragma omp critical(hmatrix_progress)
                    std::cout << "  [ACA-cap] zeroed large admissible block "
                              << n_rows << "x" << n_cols
                              << " (> " << aca_cap << "); set PTM_HMATRIX_ACA_CAP to tune"
                              << std::endl;
                }
                g_aca_fail_to_zero++;
                ZeroBlock zero;
                zero.n_rows = n_rows;
                zero.n_cols = n_cols;
                block->data = zero;
                #pragma omp atomic
                num_zero_blocks_++;
                return block;
            }
            LowRankBlock lowrank;
            auto aca_start = std::chrono::high_resolution_clock::now();
            bool aca_success = tryCompressToLowRankACA(
                row_faces, col_faces,
                lowrank, config_.aca_tolerance);
            auto aca_end = std::chrono::high_resolution_clock::now();
            g_time_svd_us += std::chrono::duration_cast<std::chrono::microseconds>(aca_end - aca_start).count();
            g_svd_calls++;

            if (aca_success) {
                if (out_of_core_enabled_) {
                    std::vector<int> row_faces_copy(row_faces);
                    std::vector<int> col_faces_copy(col_faces);
                    DiskBlock disk = writeBlockToDisk(lowrank, row_faces_copy, col_faces_copy);

                    block->data = disk;
                    // Index lists stay on the block (see the small-block case)
                    block->row_indices = row_faces;
                    block->col_indices = col_faces;

                    #pragma omp atomic
                    num_disk_blocks_++;
                } else {
                    block->row_indices = row_faces;
                    block->col_indices = col_faces;
                    size_t index_bytes = (n_rows + n_cols) * sizeof(int);
                    g_total_index_bytes += index_bytes;

                    block->data = std::move(lowrank);
                    #pragma omp atomic
                    num_lowrank_blocks_++;
                }
                return block;
            }

            // ACA failed. A block of at most 500 faces per side is computed
            // entry by entry, and a larger one is bisected (or stored as zero
            // with subdivision off).
            constexpr size_t MAX_DIRECT_COMPUTE = 500;
            if (n_rows <= MAX_DIRECT_COMPUTE && n_cols <= MAX_DIRECT_COMPUTE) {
                SparseBlock sparse;
                computeViewFactorBlock(row_faces, col_faces, sparse);

                if (sparse.values.empty()) {
                    ZeroBlock zero;
                    zero.n_rows = n_rows;
                    zero.n_cols = n_cols;
                    block->data = zero;
                    #pragma omp atomic
                    num_zero_blocks_++;
                } else {
                    #pragma omp atomic
                    total_nnz_ += sparse.values.size();

                    if (out_of_core_enabled_) {
                        std::vector<int> row_faces_copy(row_faces);
                        std::vector<int> col_faces_copy(col_faces);
                        DiskBlock disk = writeBlockToDisk(sparse, row_faces_copy, col_faces_copy);
                        block->data = disk;
                        // Index lists stay on the block (see the small-block case)
                        block->row_indices = row_faces;
                        block->col_indices = col_faces;
                        #pragma omp atomic
                        num_disk_blocks_++;
                    } else {
                        block->row_indices = row_faces;
                        block->col_indices = col_faces;
                        g_total_index_bytes += (n_rows + n_cols) * sizeof(int);
                        block->data = std::move(sparse);
                        #pragma omp atomic
                        num_sparse_blocks_++;
                    }
                }
                return block;
            } else {
                if (subdivideEnabled(config_)) {
                    g_admissible_subdivided++;
                    return buildAdmissibleSubdivided(row_faces, col_faces, /*subdiv_depth=*/0);
                }
                g_aca_fail_to_zero++;
                ZeroBlock zero;
                zero.n_rows = n_rows;
                zero.n_cols = n_cols;
                block->data = zero;
                #pragma omp atomic
                num_zero_blocks_++;
                return block;
            }
        }

        // SVD method: compute every entry, then truncate the SVD. O(n^2) memory per block.
        if (config_.compression_method == CompressionMethod::SVD) {
            SparseBlock sparse;
            auto vf_start = std::chrono::high_resolution_clock::now();
            computeViewFactorBlock(row_faces, col_faces, sparse);
            auto vf_end = std::chrono::high_resolution_clock::now();
            g_time_view_factor_us += std::chrono::duration_cast<std::chrono::microseconds>(vf_end - vf_start).count();
            g_view_factor_calls++;

            if (sparse.values.empty()) {
                ZeroBlock zero;
                zero.n_rows = n_rows;
                zero.n_cols = n_cols;
                block->data = zero;
                #pragma omp atomic
                num_zero_blocks_++;
                return block;
            }

            block->row_indices = row_faces;
            block->col_indices = col_faces;
            size_t index_bytes = (n_rows + n_cols) * sizeof(int);
            g_total_index_bytes += index_bytes;

            #pragma omp atomic
            total_nnz_ += sparse.values.size();

            LowRankBlock lowrank;
            auto svd_start = std::chrono::high_resolution_clock::now();
            bool compressed = tryCompressToLowRank(sparse, lowrank, config_.compression_tolerance);
            auto svd_end = std::chrono::high_resolution_clock::now();
            g_time_svd_us += std::chrono::duration_cast<std::chrono::microseconds>(svd_end - svd_start).count();
            g_svd_calls++;

            if (compressed) {
                block->data = std::move(lowrank);
                #pragma omp atomic
                num_lowrank_blocks_++;
                return block;
            }

            block->data = std::move(sparse);
            #pragma omp atomic
            num_sparse_blocks_++;
            return block;
        }
    }

    // Inadmissible block: split into up to 8 x 8 child-cluster pairs. Each level
    // can multiply the block count by up to 64, so the levels are limited: with
    // L = max_hierarchical_levels, blocks at depth start_depth_ + L are not split
    // and go to the entry-by-entry computation below.
    int hierarchical_depth = depth - start_depth_;
    bool hierarchical_limit_exceeded = hierarchical_depth >= config_.max_hierarchical_levels;

    if (!row_node->is_leaf && !col_node->is_leaf &&
        depth < config_.max_tree_depth && !hierarchical_limit_exceeded) {

        g_hierarchical_recursions++;

        // The children carry the index lists, so this block stores none
        HierarchicalBlock hier;
        hier.n_rows = n_rows;
        hier.n_cols = n_cols;

        int num_valid_pairs = 0;
        for (int ri = 0; ri < 8; ++ri) {
            if (!row_node->children[ri]) continue;
            for (int ci = 0; ci < 8; ++ci) {
                if (!col_node->children[ci]) continue;
                num_valid_pairs++;
            }
        }

        // A single child pair would repeat this block
        if (num_valid_pairs >= 2) {
            hier.children.reserve(num_valid_pairs);

            for (int ri = 0; ri < 8; ++ri) {
                if (!row_node->children[ri]) continue;
                for (int ci = 0; ci < 8; ++ci) {
                    if (!col_node->children[ci]) continue;

                    auto child_block = buildBlock(
                        row_node->children[ri].get(),
                        col_node->children[ci].get(),
                        depth + 1);

                    if (child_block) {
                        hier.children.push_back(std::move(child_block));
                    }
                }
            }

            if (!hier.children.empty()) {
                block->data = std::move(hier);
                #pragma omp atomic
                num_hierarchical_blocks_++;
                return block;
            }
        }
    }

    // Not split further: compute every entry. The working memory is
    // O(n^2 sizeof(RayCandidate)) per thread for a block of side n, so under ACA
    // a block with a side above the cap is bisected instead (or stored as zero
    // with subdivision off). The cap is 300 faces in memory and 5000 with
    // out-of-core storage, where finished blocks leave memory.
    // PTM_HMATRIX_SPARSE_CAP overrides it. These blocks hold the near-field
    // coupling, the largest view factors of the matrix.
    static const size_t sparse_cap_override = [](){
        const char* e = std::getenv("PTM_HMATRIX_SPARSE_CAP");
        return e ? std::strtoul(e, nullptr, 10) : 0UL;
    }();
    size_t max_sparse_size = sparse_cap_override ? sparse_cap_override
                                                 : (out_of_core_enabled_ ? 5000 : 300);

    if (config_.compression_method == CompressionMethod::ACA &&
        (n_rows > max_sparse_size || n_cols > max_sparse_size)) {
        // Bisect into leaves computed entry by entry, without ACA. Stored as
        // zero with subdivision off, which drops near-field coupling such as
        // that between a crater floor and the nearby wall.
        if (subdivideEnabled(config_)) {
            g_admissible_subdivided++;
            return buildAdmissibleSubdivided(row_faces, col_faces, /*subdiv_depth=*/0,
                                             /*try_aca=*/false);
        }
        g_sparse_fallback_skipped++;
        ZeroBlock zero;
        zero.n_rows = n_rows;
        zero.n_cols = n_cols;
        block->data = zero;
        #pragma omp atomic
        num_zero_blocks_++;
        return block;
    }

    g_sparse_fallback_calls++;
    SparseBlock sparse;
    computeViewFactorBlock(row_faces, col_faces, sparse);

    if (sparse.values.empty()) {
        ZeroBlock zero;
        zero.n_rows = n_rows;
        zero.n_cols = n_cols;
        block->data = zero;
        #pragma omp atomic
        num_zero_blocks_++;
    } else {
        #pragma omp atomic
        total_nnz_ += sparse.values.size();

        // Out-of-core: only the descriptor stays in memory
        if (out_of_core_enabled_) {
            std::vector<int> row_faces_copy(row_faces);
            std::vector<int> col_faces_copy(col_faces);
            DiskBlock disk = writeBlockToDisk(sparse, row_faces_copy, col_faces_copy);

            block->data = disk;
            // Index lists stay on the block (see the small-block case)
            block->row_indices = row_faces;
            block->col_indices = col_faces;

            #pragma omp atomic
            num_disk_blocks_++;
        } else {
            block->row_indices = row_faces;
            block->col_indices = col_faces;
            size_t index_bytes = (n_rows + n_cols) * sizeof(int);
            g_total_index_bytes += index_bytes;

            block->data = std::move(sparse);
            #pragma omp atomic
            num_sparse_blocks_++;
        }
    }

    return block;
}

// Structure to hold ray data for batched visibility testing
struct RayCandidate {
    int local_row;      // Local row index in block
    int local_col;      // Local col index in block
    double estimated_F; // Pre-computed view factor (assuming visibility)
    std::array<double, 3> origin;
    std::array<double, 3> dir;
    float tfar;
};

/// True if the CPU reports AVX-512F (CPUID leaf 7, EBX bit 16). Always false
/// on other architectures. Used only to choose the ray packet width.
static bool hasAVX512() {
#if defined(__x86_64__) || defined(_M_X64)
    static bool detected = false;
    static bool has_avx512 = false;
    if (!detected) {
        detected = true;
#if defined(__GNUC__) || defined(__clang__)
        // Use cpuid to check for AVX-512F (bit 16 of EBX for leaf 7)
        unsigned int eax, ebx, ecx, edx;
        __asm__ __volatile__ (
            "cpuid"
            : "=a" (eax), "=b" (ebx), "=c" (ecx), "=d" (edx)
            : "a" (7), "c" (0)
        );
        has_avx512 = (ebx & (1 << 16)) != 0;  // AVX-512F
#elif defined(_MSC_VER)
        int cpuInfo[4];
        __cpuidex(cpuInfo, 7, 0);
        has_avx512 = (cpuInfo[1] & (1 << 16)) != 0;  // AVX-512F
#endif
    }
    return has_avx512;
#else
    return false;
#endif
}

/**
 * @brief Occlusion test of candidates [start_idx, end_idx) in 16-ray Embree packets.
 *
 * Each ray starts at the candidate's origin and runs along its unit direction
 * to tfar, in float32. A candidate is visible when its ray hits nothing.
 * Unused packet slots are masked off.
 *
 * @param scene      Committed Embree scene
 * @param candidates Pairs with origin, direction and tfar set (scene units)
 * @param visible    Output flags, already sized to candidates.size()
 * @param start_idx  First candidate tested
 * @param end_idx    One past the last candidate tested
 */
static void batchedVisibilityTest16(
    RTCScene scene,
    const std::vector<RayCandidate>& candidates,
    std::vector<bool>& visible,
    size_t start_idx,
    size_t end_idx) {

    constexpr int BATCH_SIZE = 16;

    // 64-byte aligned arrays for AVX-512
    alignas(64) float org_x[BATCH_SIZE];
    alignas(64) float org_y[BATCH_SIZE];
    alignas(64) float org_z[BATCH_SIZE];
    alignas(64) float dir_x[BATCH_SIZE];
    alignas(64) float dir_y[BATCH_SIZE];
    alignas(64) float dir_z[BATCH_SIZE];
    alignas(64) float tnear[BATCH_SIZE];
    alignas(64) float tfar_arr[BATCH_SIZE];
    alignas(64) int valid[BATCH_SIZE];

    size_t i = start_idx;
    while (i < end_idx) {
        int batch_count = 0;
        size_t batch_start = i;

        // Fill batch
        while (batch_count < BATCH_SIZE && i < end_idx) {
            const auto& c = candidates[i];
            org_x[batch_count] = static_cast<float>(c.origin[0]);
            org_y[batch_count] = static_cast<float>(c.origin[1]);
            org_z[batch_count] = static_cast<float>(c.origin[2]);
            dir_x[batch_count] = static_cast<float>(c.dir[0]);
            dir_y[batch_count] = static_cast<float>(c.dir[1]);
            dir_z[batch_count] = static_cast<float>(c.dir[2]);
            tnear[batch_count] = 0.0f;
            tfar_arr[batch_count] = c.tfar;
            valid[batch_count] = -1;  // -1 means valid ray
            batch_count++;
            i++;
        }

        // Mark remaining slots as invalid
        for (int j = batch_count; j < BATCH_SIZE; ++j) {
            valid[j] = 0;
            org_x[j] = org_y[j] = org_z[j] = 0.0f;
            dir_x[j] = dir_y[j] = dir_z[j] = 0.0f;
            tnear[j] = 0.0f;
            tfar_arr[j] = -1.0f;
        }

        // Create 16-wide ray packet
        RTCRayHit16 rayhit16;
        for (int j = 0; j < BATCH_SIZE; ++j) {
            rayhit16.ray.org_x[j] = org_x[j];
            rayhit16.ray.org_y[j] = org_y[j];
            rayhit16.ray.org_z[j] = org_z[j];
            rayhit16.ray.dir_x[j] = dir_x[j];
            rayhit16.ray.dir_y[j] = dir_y[j];
            rayhit16.ray.dir_z[j] = dir_z[j];
            rayhit16.ray.tnear[j] = tnear[j];
            rayhit16.ray.tfar[j] = tfar_arr[j];
            rayhit16.ray.mask[j] = 0xFFFFFFFF;
            rayhit16.ray.flags[j] = 0;
            rayhit16.ray.time[j] = 0.0f;
            rayhit16.ray.id[j] = static_cast<unsigned int>(batch_start + j);
            rayhit16.hit.geomID[j] = RTC_INVALID_GEOMETRY_ID;
            rayhit16.hit.primID[j] = RTC_INVALID_GEOMETRY_ID;
            rayhit16.hit.instID[0][j] = RTC_INVALID_GEOMETRY_ID;
        }

        // Execute 16-wide ray trace
        rtcIntersect16(valid, scene, &rayhit16);

        // Extract results
        for (int j = 0; j < batch_count; ++j) {
            visible[batch_start + j] = (rayhit16.hit.geomID[j] == RTC_INVALID_GEOMETRY_ID);
        }
    }
}

/// Same as batchedVisibilityTest16(), with 8-ray packets.
static void batchedVisibilityTest8(
    RTCScene scene,
    const std::vector<RayCandidate>& candidates,
    std::vector<bool>& visible,
    size_t start_idx,
    size_t end_idx) {

    constexpr int BATCH_SIZE = 8;

    // 32-byte aligned arrays for AVX2
    alignas(32) float org_x[BATCH_SIZE];
    alignas(32) float org_y[BATCH_SIZE];
    alignas(32) float org_z[BATCH_SIZE];
    alignas(32) float dir_x[BATCH_SIZE];
    alignas(32) float dir_y[BATCH_SIZE];
    alignas(32) float dir_z[BATCH_SIZE];
    alignas(32) float tnear[BATCH_SIZE];
    alignas(32) float tfar_arr[BATCH_SIZE];
    alignas(32) int valid[BATCH_SIZE];

    size_t i = start_idx;
    while (i < end_idx) {
        int batch_count = 0;
        size_t batch_start = i;

        // Fill batch
        while (batch_count < BATCH_SIZE && i < end_idx) {
            const auto& c = candidates[i];
            org_x[batch_count] = static_cast<float>(c.origin[0]);
            org_y[batch_count] = static_cast<float>(c.origin[1]);
            org_z[batch_count] = static_cast<float>(c.origin[2]);
            dir_x[batch_count] = static_cast<float>(c.dir[0]);
            dir_y[batch_count] = static_cast<float>(c.dir[1]);
            dir_z[batch_count] = static_cast<float>(c.dir[2]);
            tnear[batch_count] = 0.0f;
            tfar_arr[batch_count] = c.tfar;
            valid[batch_count] = -1;  // -1 means valid ray
            batch_count++;
            i++;
        }

        // Mark remaining slots as invalid
        for (int j = batch_count; j < BATCH_SIZE; ++j) {
            valid[j] = 0;
            org_x[j] = org_y[j] = org_z[j] = 0.0f;
            dir_x[j] = dir_y[j] = dir_z[j] = 0.0f;
            tnear[j] = 0.0f;
            tfar_arr[j] = -1.0f;
        }

        // Create 8-wide ray packet
        RTCRayHit8 rayhit8;
        for (int j = 0; j < BATCH_SIZE; ++j) {
            rayhit8.ray.org_x[j] = org_x[j];
            rayhit8.ray.org_y[j] = org_y[j];
            rayhit8.ray.org_z[j] = org_z[j];
            rayhit8.ray.dir_x[j] = dir_x[j];
            rayhit8.ray.dir_y[j] = dir_y[j];
            rayhit8.ray.dir_z[j] = dir_z[j];
            rayhit8.ray.tnear[j] = tnear[j];
            rayhit8.ray.tfar[j] = tfar_arr[j];
            rayhit8.ray.mask[j] = 0xFFFFFFFF;
            rayhit8.ray.flags[j] = 0;
            rayhit8.ray.time[j] = 0.0f;
            rayhit8.ray.id[j] = static_cast<unsigned int>(batch_start + j);
            rayhit8.hit.geomID[j] = RTC_INVALID_GEOMETRY_ID;
            rayhit8.hit.primID[j] = RTC_INVALID_GEOMETRY_ID;
            rayhit8.hit.instID[0][j] = RTC_INVALID_GEOMETRY_ID;
        }

        // Execute 8-wide ray trace
        rtcIntersect8(valid, scene, &rayhit8);

        // Extract results
        for (int j = 0; j < batch_count; ++j) {
            visible[batch_start + j] = (rayhit8.hit.geomID[j] == RTC_INVALID_GEOMETRY_ID);
        }
    }
}

/**
 * @brief Occlusion test of every candidate in Embree ray packets.
 *
 * 16-ray packets are used when the CPU reports AVX-512F and 8-ray packets
 * otherwise, including on non-x86 hosts.
 *
 * @param scene      Committed Embree scene
 * @param candidates Pairs to test
 * @param visible    Resized to candidates.size(). True where the segment is unobstructed.
 */
static void batchedVisibilityTest(
    RTCScene scene,
    const std::vector<RayCandidate>& candidates,
    std::vector<bool>& visible) {

    visible.resize(candidates.size());
    if (candidates.empty()) return;

    const size_t n_candidates = candidates.size();
    static bool use_avx512 = hasAVX512();
    static bool logged = false;
    if (!logged) {
        logged = true;
        if (use_avx512) {
            std::cout << "  Using AVX-512 16-wide ray packets for visibility testing" << std::endl;
        } else {
            std::cout << "  Using AVX2 8-wide ray packets for visibility testing" << std::endl;
        }
    }

    if (use_avx512) {
        batchedVisibilityTest16(scene, candidates, visible, 0, n_candidates);
    } else {
        batchedVisibilityTest8(scene, candidates, visible, 0, n_candidates);
    }
}

void HMatrixViewFactor::computeViewFactorBlock(
    const std::vector<int>& row_faces,
    const std::vector<int>& col_faces,
    SparseBlock& sparse) {

    sparse.n_rows = static_cast<int>(row_faces.size());
    sparse.n_cols = static_cast<int>(col_faces.size());
    sparse.row_ptrs.resize(sparse.n_rows + 1, 0);

    // A block with fewer than BATCH_THRESHOLD face pairs is evaluated pair by
    // pair through computeViewFactor(). A larger one gathers its candidates
    // first and tests their occlusion rays together.
    constexpr size_t BATCH_THRESHOLD = 1000;

    if (row_faces.size() * col_faces.size() < BATCH_THRESHOLD) {
        // One occlusion ray per pair. Entries are kept by the pair rule
        // keepPairEntryF(), on the larger of F_ij and F_ji.
        std::vector<std::vector<std::pair<int, double>>> row_entries(sparse.n_rows);

        for (size_t i = 0; i < row_faces.size(); ++i) {
            int face_i = row_faces[i];

            for (size_t j = 0; j < col_faces.size(); ++j) {
                int face_j = col_faces[j];
                if (face_i == face_j) continue;

                double F_ij = computeViewFactor(face_i, face_j);
                if (keepPairEntryF(F_ij, face_areas_[face_i], face_areas_[face_j],
                                   rad_config_.visibility_threshold)) {
                    row_entries[i].push_back({static_cast<int>(j), F_ij});
                }
            }
        }

        // Convert to CSR format
        for (int i = 0; i < sparse.n_rows; ++i) {
            sparse.row_ptrs[i + 1] = sparse.row_ptrs[i] +
                                     static_cast<int>(row_entries[i].size());
        }

        size_t nnz = sparse.row_ptrs[sparse.n_rows];
        sparse.values.resize(nnz);
        sparse.col_indices.resize(nnz);

        for (int i = 0; i < sparse.n_rows; ++i) {
            int pos = sparse.row_ptrs[i];
            std::sort(row_entries[i].begin(), row_entries[i].end());
            for (const auto& entry : row_entries[i]) {
                sparse.col_indices[pos] = entry.first;
                sparse.values[pos] = entry.second;
                pos++;
            }
        }
        return;
    }

    // Step 1: geometric culling and the entry estimate, in parallel over rows
    std::vector<std::vector<RayCandidate>> row_candidates(row_faces.size());

    // Reserve at most 500 candidates per row
    const size_t reserve_per_row = std::min(static_cast<size_t>(500), col_faces.size());

    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < row_faces.size(); ++i) {
        int face_i = row_faces[i];
        const auto& c_i = face_centers_[face_i];
        const auto& n_i = vfNormal(face_i);

        row_candidates[i].reserve(reserve_per_row);

        for (size_t j = 0; j < col_faces.size(); ++j) {
            int face_j = col_faces[j];
            if (face_i == face_j) continue;

            const auto& c_j = face_centers_[face_j];
            const auto& n_j = vfNormal(face_j);
            double A_j = face_areas_[face_j];

            // Geometric culling
            auto r_vec = subtract(c_j, c_i);
            double r2 = dot(r_vec, r_vec);
            if (r2 < 1e-20) continue;

            double r = std::sqrt(r2);
            std::array<double, 3> r_hat = {{r_vec[0] / r, r_vec[1] / r, r_vec[2] / r}};

            // The two faces must face each other
            double dot_i = dot(n_i, r_hat);
            double dot_j = dot(n_j, r_hat);
            if (dot_i <= 0.0 || dot_j >= 0.0) continue;

            double cos_i = dot_i;
            double cos_j = -dot_j;

            // Grazing cut kGrazingCosCut, the same in every entry generator and
            // in the sparse builder
            if (cos_i < kGrazingCosCut || cos_j < kGrazingCosCut) continue;

            // M1 centroid estimate F_ij = A_j cos_i cos_j / (pi r^2)
            // (Rezac and Zhao, 2020)
            double estimated_F = (A_j / M_PI) * (cos_i * cos_j) / r2;
            // Pre-cull before ray tracing: the pair rule keepPairEntryF() at a
            // tenth of visibility_threshold. Near-field pairs are exempt, since
            // M1 is not their estimator, and on a concave crease the centroid
            // line can be grazing while the facets see each other.
            // PTM_HMATRIX_PRECULL_LEGACY=1 applies the pre-cull to near pairs too.
            if (!keepPairEntryF(estimated_F, face_areas_[face_i], A_j,
                                rad_config_.visibility_threshold * 0.1)) {
                if (legacyPrecullRequested() ||
                    !isNearFieldPair(face_i, face_j, std::sqrt(r2))) continue;
                g_precull_near_bypassed++;
            }

            // Candidate for the occlusion test
            RayCandidate cand;
            cand.local_row = static_cast<int>(i);
            cand.local_col = static_cast<int>(j);
            cand.estimated_F = estimated_F;
            // Near-field pairs take the area-to-area quadrature (M2). M1
            // overestimates them and would push sum_j F_ij above 1.
            if (isNearFieldPair(face_i, face_j, r)) {
                cand.estimated_F = computeViewFactorRefined(face_i, face_j);
            }

            setCanonicalVisibilityRay(face_i, face_j, r, cand);


            row_candidates[i].push_back(cand);
        }
    }

    // Concatenate the rows' candidates in row order
    std::vector<RayCandidate> all_candidates;
    size_t total_candidates = 0;
    for (const auto& rc : row_candidates) {
        total_candidates += rc.size();
    }
    all_candidates.reserve(total_candidates);

    for (const auto& rc : row_candidates) {
        for (const auto& cand : rc) {
            all_candidates.push_back(cand);
        }
    }

    // Step 2: occlusion test
    std::vector<bool> visible(all_candidates.size(), true);

    if (!all_candidates.empty()) {
        // Only candidates with tfar >= 0.1 are traced. The others, including
        // segments that visibilityRay() marked as touching (tfar < 0), count
        // as visible.
        std::vector<RayCandidate> ray_candidates;
        std::vector<size_t> ray_indices;
        ray_candidates.reserve(all_candidates.size());

        for (size_t k = 0; k < all_candidates.size(); ++k) {
            if (all_candidates[k].tfar >= 0.1f) {
                ray_indices.push_back(k);
                ray_candidates.push_back(all_candidates[k]);
            }
        }

        if (!ray_candidates.empty()) {
            std::vector<bool> ray_visible;
            if (use_horizon_vis_ && horizon_.built()) {
                // Heightfield-horizon occlusion in place of the Embree ray
                // (PTM_HMATRIX_HORIZON_VIS=1)
                ray_visible.assign(ray_candidates.size(), true);
                for (size_t kk = 0; kk < ray_candidates.size(); ++kk)
                    ray_visible[kk] = !horizon_.occluded(
                        row_faces[ray_candidates[kk].local_row],
                        col_faces[ray_candidates[kk].local_col]);
            } else {
                batchedVisibilityTest(scene_, ray_candidates, ray_visible);
            }

            for (size_t k = 0; k < ray_candidates.size(); ++k) {
                visible[ray_indices[k]] = ray_visible[k];
            }
        }
    }

    // Step 3: visible entries with F_ij > visibility_threshold, as CSR. This
    // floor is on the directed F_ij, not the pair rule of the pair-by-pair path.
    std::vector<std::vector<std::pair<int, double>>> row_entries(sparse.n_rows);

    for (size_t k = 0; k < all_candidates.size(); ++k) {
        if (visible[k] && all_candidates[k].estimated_F > rad_config_.visibility_threshold) {
            row_entries[all_candidates[k].local_row].push_back({
                all_candidates[k].local_col,
                all_candidates[k].estimated_F
            });
        }
    }

    // Convert to CSR format
    for (int i = 0; i < sparse.n_rows; ++i) {
        sparse.row_ptrs[i + 1] = sparse.row_ptrs[i] +
                                 static_cast<int>(row_entries[i].size());
    }

    size_t nnz = sparse.row_ptrs[sparse.n_rows];
    sparse.values.resize(nnz);
    sparse.col_indices.resize(nnz);

    for (int i = 0; i < sparse.n_rows; ++i) {
        int pos = sparse.row_ptrs[i];
        std::sort(row_entries[i].begin(), row_entries[i].end());
        for (const auto& entry : row_entries[i]) {
            sparse.col_indices[pos] = entry.first;
            sparse.values[pos] = entry.second;
            pos++;
        }
    }
}

// ============================================================================
// Randomized SVD
// ============================================================================

/// Factors of A ~ U diag(sigma) V^T from computeRandomizedSVD().
struct RandomizedSVDResult {
    Eigen::MatrixXd U;      // Left singular vectors (m x rank)
    Eigen::VectorXd sigma;  // Singular values, in decreasing order (rank)
    Eigen::MatrixXd V;      // Right singular vectors (n x rank)
    int rank = 0;           // Number of singular values returned
    bool success = false;   // False only for an empty matrix
};

/**
 * @brief Randomized SVD of a dense block (Halko et al., 2011).
 *
 * With k = min(target_rank + oversampling, m, n), a Gaussian test matrix Omega
 * (n x k) gives Y = (A A^T)^q A Omega. Householder QR of Y gives an orthonormal
 * basis Q (m x k), and the SVD of the small matrix B = Q^T A = U_B Sigma V^T
 * gives U = Q U_B. The power steps are not re-orthonormalized (Halko et al.,
 * 2011, Algorithm 4.3), so singular values below about mu^(1/(2q+1)) sigma_0
 * are lost to round-off (their Remark 4.3), with mu the machine precision.
 * At the default q = 2 that is about 7e-4 sigma_0, and a truncation tolerance
 * near or below it is not met. The cost is O(m n k) against O(m n min(m, n))
 * for a full SVD. If k >= min(m, n) - 1 the full Jacobi SVD is returned instead.
 *
 * @param A                 Block, m x n
 * @param target_rank       Rank sought
 * @param oversampling      Extra columns p of Omega
 * @param power_iterations  Number q of power steps
 * @return k singular triplets (min(m, n) from the full SVD), or success = false for an empty A.
 * @note The Gaussian generator is one std::mt19937 per thread, seeded with 42
 *       when the thread first calls this function. Its state carries over
 *       between calls, so Omega for a block depends on which blocks the same
 *       thread factored before it.
 */
static RandomizedSVDResult computeRandomizedSVD(
    const Eigen::MatrixXd& A,
    int target_rank,
    int oversampling = 10,
    int power_iterations = 2) {

    RandomizedSVDResult result;

    int m = static_cast<int>(A.rows());
    int n = static_cast<int>(A.cols());

    if (m == 0 || n == 0) {
        return result;
    }

    // Columns of Omega, target rank plus oversampling, at most min(m, n)
    int k = std::min(target_rank + oversampling, std::min(m, n));

    // Nothing to gain from sampling: full SVD
    if (k >= std::min(m, n) - 1) {
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
        result.U = svd.matrixU();
        result.sigma = svd.singularValues();
        result.V = svd.matrixV();
        result.rank = static_cast<int>(result.sigma.size());
        result.success = true;
        return result;
    }

    // Step 1: Draw random Gaussian matrix
    static thread_local std::mt19937 gen(42);  // Seeded once per thread (see @note)
    std::normal_distribution<double> dist(0.0, 1.0);

    Eigen::MatrixXd Omega(n, k);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < k; ++j) {
            Omega(i, j) = dist(gen);
        }
    }

    // Step 2: Form Y = A * Omega
    Eigen::MatrixXd Y = A * Omega;

    // Step 3: power steps Y = A (A^T Y), which weight the range of Y toward the
    // dominant singular vectors
    for (int iter = 0; iter < power_iterations; ++iter) {
        Eigen::MatrixXd Z = A.transpose() * Y;
        Y = A * Z;
    }

    // Step 4: QR decomposition to get orthonormal basis Q for range of A
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(Y);
    Eigen::MatrixXd Q = qr.householderQ() * Eigen::MatrixXd::Identity(m, k);

    // Step 5: Form the small matrix B = Q^T * A
    Eigen::MatrixXd B = Q.transpose() * A;

    // Step 6: Compute SVD of the small matrix B
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(B, Eigen::ComputeThinU | Eigen::ComputeThinV);

    // Step 7: Recover left singular vectors: U = Q * U_B
    result.U = Q * svd.matrixU();
    result.sigma = svd.singularValues();
    result.V = svd.matrixV();
    result.rank = static_cast<int>(result.sigma.size());
    result.success = true;

    return result;
}

bool HMatrixViewFactor::tryCompressToLowRank(
    const SparseBlock& sparse,
    LowRankBlock& lowrank,
    double tolerance) {

    if (sparse.values.empty()) return false;

    int m = sparse.n_rows;
    int n = sparse.n_cols;

    // The SVD works on the dense form of the block
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
    for (int i = 0; i < m; ++i) {
        for (int k = sparse.row_ptrs[i]; k < sparse.row_ptrs[i + 1]; ++k) {
            A(i, sparse.col_indices[k]) = sparse.values[k];
        }
    }

    // SVD method from the configuration
    Eigen::MatrixXd U_full;
    Eigen::VectorXd sigma;
    Eigen::MatrixXd V_full;

    if (config_.svd_method == SVDMethod::Randomized) {
        // Randomized SVD (the default svd_method) with target rank
        // max_svd_rank. The rank kept is set by the tolerance below.
        auto rsvd = computeRandomizedSVD(
            A,
            config_.max_svd_rank,
            config_.randomized_oversampling,
            config_.randomized_power_iterations);

        if (!rsvd.success || rsvd.sigma.size() == 0) return false;

        U_full = std::move(rsvd.U);
        sigma = std::move(rsvd.sigma);
        V_full = std::move(rsvd.V);
    } else {
        // Full Jacobi SVD
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
        U_full = svd.matrixU();
        sigma = svd.singularValues();
        V_full = svd.matrixV();
    }

    if (sigma.size() == 0 || sigma(0) < 1e-15) return false;

    // Truncation rank: the number of singular values above tolerance * sigma_0
    int rank = 0;
    double threshold = tolerance * sigma(0);
    for (int i = 0; i < sigma.size(); ++i) {
        if (sigma(i) > threshold) {
            rank = i + 1;
        }
    }

    if (rank == 0) return false;

    // The rank is capped at max_svd_rank. A capped block does not meet the
    // tolerance, so each cap is counted and the worst sigma(rank)/sigma(0),
    // the largest discarded singular value relative to the first, is kept
    // for the build summary.
    g_svd_compress_calls++;
    const int rank_wanted = rank;
    rank = std::min(rank, config_.max_svd_rank);
    rank = std::min(rank, static_cast<int>(sigma.size()));
    if (rank_wanted > rank) {
        g_svd_rank_capped++;
        const double resid = (sigma(0) > 0.0) ? sigma(rank) / sigma(0) : 0.0;
        double prev = g_svd_rank_cap_worst_resid.load(std::memory_order_relaxed);
        while (resid > prev &&
               !g_svd_rank_cap_worst_resid.compare_exchange_weak(prev, resid)) {}
        int prev_want = g_svd_rank_cap_worst_want.load(std::memory_order_relaxed);
        while (rank_wanted > prev_want &&
               !g_svd_rank_cap_worst_want.compare_exchange_weak(prev_want, rank_wanted)) {}
    }

    // The low-rank form is kept only if it needs less than 90% of the memory
    // of the sparse block
    size_t sparse_bytes = sparse.memoryBytes();
    size_t lowrank_bytes = (m + n) * rank * sizeof(double) + rank * sizeof(double);

    if (lowrank_bytes >= sparse_bytes * 0.9) {
        return false;
    }

    // Truncated factors U, sigma, V
    lowrank.n_rows = m;
    lowrank.n_cols = n;
    lowrank.rank = rank;
    lowrank.U = U_full.leftCols(rank);
    lowrank.sigma = sigma.head(rank);
    lowrank.V = V_full.leftCols(rank);

    return true;
}

// =========== ACA (Adaptive Cross Approximation) Implementation ===========

void HMatrixViewFactor::computeViewFactorRow(
    int local_row,
    const std::vector<int>& row_faces,
    const std::vector<int>& col_faces,
    std::vector<double>& result) const {

    result.assign(col_faces.size(), 0.0);

    int face_i = row_faces[local_row];
    const auto& c_i = face_centers_[face_i];
    const auto& n_i = vfNormal(face_i);

    // Collect candidates that pass geometric culling
    std::vector<RayCandidate> candidates;
    candidates.reserve(std::min(size_t(500), col_faces.size()));

    for (size_t j = 0; j < col_faces.size(); ++j) {
        int face_j = col_faces[j];
        if (face_i == face_j) continue;

        const auto& c_j = face_centers_[face_j];
        const auto& n_j = vfNormal(face_j);
        double A_j = face_areas_[face_j];

        // Geometric culling (same as computeViewFactorBlock)
        auto r_vec = subtract(c_j, c_i);
        double r2 = dot(r_vec, r_vec);
        if (r2 < 1e-20) continue;

        double r = std::sqrt(r2);
        std::array<double, 3> r_hat = {{r_vec[0] / r, r_vec[1] / r, r_vec[2] / r}};

        // The two faces must face each other
        double dot_i = dot(n_i, r_hat);
        double dot_j = dot(n_j, r_hat);
        if (dot_i <= 0.0 || dot_j >= 0.0) continue;

        double cos_i = dot_i;
        double cos_j = -dot_j;

        // Grazing cut kGrazingCosCut, the same as in the dense-block generator
        // and the sparse builder, so that every path keeps the same entries
        if (cos_i < kGrazingCosCut || cos_j < kGrazingCosCut) continue;

        // M1 centroid estimate
        double estimated_F = (A_j / M_PI) * (cos_i * cos_j) / r2;
        // See computeViewFactorBlock: near pairs bypass the M1 pre-cull.
        if (!keepPairEntryF(estimated_F, face_areas_[face_i], A_j,
                            rad_config_.visibility_threshold * 0.1)) {
            if (legacyPrecullRequested() ||
                !isNearFieldPair(face_i, face_j, std::sqrt(r2))) continue;
            g_precull_near_bypassed++;
        }

        // Candidate for the occlusion test
        RayCandidate cand;
        cand.local_row = local_row;
        cand.local_col = static_cast<int>(j);
        cand.estimated_F = estimated_F;
        noteCrossPair(r, rad_config_.nearfield_window_factor *
                            (std::sqrt(face_areas_[face_i]) + std::sqrt(A_j)));
        // The same near-field refinement as the dense-block generator. ACA
        // samples the matrix through this function, so without it a low-rank
        // block would be built from M1 values on near pairs.
        if (isNearFieldPair(face_i, face_j, r)) {
            cand.estimated_F = computeViewFactorRefined(face_i, face_j);
        }

        setCanonicalVisibilityRay(face_i, face_j, r, cand);


        candidates.push_back(cand);
    }

    if (candidates.empty()) return;

    // Occlusion test, always by Embree ray (the heightfield horizon is not
    // used here even when enabled)
    std::vector<bool> visible(candidates.size(), true);

    // Only candidates with tfar >= 0.1 are traced, as in computeViewFactorBlock()
    std::vector<RayCandidate> ray_candidates;
    std::vector<size_t> ray_indices;
    ray_candidates.reserve(candidates.size());

    for (size_t k = 0; k < candidates.size(); ++k) {
        if (candidates[k].tfar >= 0.1f) {
            ray_indices.push_back(k);
            ray_candidates.push_back(candidates[k]);
        }
    }

    if (!ray_candidates.empty()) {
        std::vector<bool> ray_visible;
        batchedVisibilityTest(scene_, ray_candidates, ray_visible);

        for (size_t k = 0; k < ray_candidates.size(); ++k) {
            visible[ray_indices[k]] = ray_visible[k];
        }
    }

    // Visible entries with F_ij > visibility_threshold (directed floor)
    for (size_t k = 0; k < candidates.size(); ++k) {
        if (visible[k] && candidates[k].estimated_F > rad_config_.visibility_threshold) {
            result[candidates[k].local_col] = candidates[k].estimated_F;
        }
    }
}

void HMatrixViewFactor::computeViewFactorColumn(
    int local_col,
    const std::vector<int>& row_faces,
    const std::vector<int>& col_faces,
    std::vector<double>& result) const {

    result.assign(row_faces.size(), 0.0);

    int face_j = col_faces[local_col];
    const auto& c_j = face_centers_[face_j];
    const auto& n_j = vfNormal(face_j);
    double A_j = face_areas_[face_j];

    // Collect candidates that pass geometric culling
    std::vector<RayCandidate> candidates;
    candidates.reserve(std::min(size_t(500), row_faces.size()));

    for (size_t i = 0; i < row_faces.size(); ++i) {
        int face_i = row_faces[i];
        if (face_i == face_j) continue;

        const auto& c_i = face_centers_[face_i];
        const auto& n_i = vfNormal(face_i);

        // Geometric culling (same as computeViewFactorBlock)
        auto r_vec = subtract(c_j, c_i);
        double r2 = dot(r_vec, r_vec);
        if (r2 < 1e-20) continue;

        double r = std::sqrt(r2);
        std::array<double, 3> r_hat = {{r_vec[0] / r, r_vec[1] / r, r_vec[2] / r}};

        // The two faces must face each other
        double dot_i = dot(n_i, r_hat);
        double dot_j = dot(n_j, r_hat);
        if (dot_i <= 0.0 || dot_j >= 0.0) continue;

        double cos_i = dot_i;
        double cos_j = -dot_j;

        // Grazing cut kGrazingCosCut, as in computeViewFactorRow()
        if (cos_i < kGrazingCosCut || cos_j < kGrazingCosCut) continue;

        // M1 centroid estimate
        double estimated_F = (A_j / M_PI) * (cos_i * cos_j) / r2;
        // See computeViewFactorBlock: near pairs bypass the M1 pre-cull.
        if (!keepPairEntryF(estimated_F, face_areas_[face_i], A_j,
                            rad_config_.visibility_threshold * 0.1)) {
            if (legacyPrecullRequested() ||
                !isNearFieldPair(face_i, face_j, std::sqrt(r2))) continue;
            g_precull_near_bypassed++;
        }

        // Candidate for the occlusion test
        RayCandidate cand;
        cand.local_row = static_cast<int>(i);
        cand.local_col = local_col;
        cand.estimated_F = estimated_F;
        noteCrossPair(r, rad_config_.nearfield_window_factor *
                            (std::sqrt(face_areas_[face_i]) + std::sqrt(A_j)));
        // The same near-field refinement as computeViewFactorRow(). The entry
        // is the row face's F_ij, so the call takes (face_i, face_j) in that order.
        if (isNearFieldPair(face_i, face_j, r)) {
            cand.estimated_F = computeViewFactorRefined(face_i, face_j);
        }

        // Ray from the lower face index to the higher (canonical order)
        setCanonicalVisibilityRay(face_i, face_j, r, cand);


        candidates.push_back(cand);
    }

    if (candidates.empty()) return;

    // Occlusion test by Embree ray, as in computeViewFactorRow()
    std::vector<bool> visible(candidates.size(), true);

    // Only candidates with tfar >= 0.1 are traced
    std::vector<RayCandidate> ray_candidates;
    std::vector<size_t> ray_indices;
    ray_candidates.reserve(candidates.size());

    for (size_t k = 0; k < candidates.size(); ++k) {
        if (candidates[k].tfar >= 0.1f) {
            ray_indices.push_back(k);
            ray_candidates.push_back(candidates[k]);
        }
    }

    if (!ray_candidates.empty()) {
        std::vector<bool> ray_visible;
        batchedVisibilityTest(scene_, ray_candidates, ray_visible);

        for (size_t k = 0; k < ray_candidates.size(); ++k) {
            visible[ray_indices[k]] = ray_visible[k];
        }
    }

    // Visible entries with F_ij > visibility_threshold (directed floor)
    for (size_t k = 0; k < candidates.size(); ++k) {
        if (visible[k] && candidates[k].estimated_F > rad_config_.visibility_threshold) {
            result[candidates[k].local_row] = candidates[k].estimated_F;
        }
    }
}

bool HMatrixViewFactor::tryCompressToLowRankACA(
    const std::vector<int>& row_faces,
    const std::vector<int>& col_faces,
    LowRankBlock& lowrank,
    double tolerance) {

    // Partially pivoted adaptive cross approximation (Bebendorf, 2000). Each
    // step evaluates one row and one column of the block, subtracts the current
    // approximation U V^T from both, and adds the rank-one term u v^T with
    // v = residual row and u = residual column / pivot. Iteration stops when
    // |pivot| < tolerance * F_norm_est, where F_norm_est is the larger of the
    // first pivot and the largest |u| |v| so far, or at aca_max_rank.
    g_aca_attempts++;

    int m = static_cast<int>(row_faces.size());
    int n = static_cast<int>(col_faces.size());

    // A block with a side below aca_min_block_size is not attempted. The
    // caller treats false as an ACA failure (direct evaluation, subdivision
    // or a zero block, by size).
    if (m < config_.aca_min_block_size || n < config_.aca_min_block_size) {
        g_aca_fail_small++;
        return false;
    }

    int max_rank = std::min({config_.aca_max_rank, m, n});

    // Storage for U and V columns (grow incrementally)
    std::vector<Eigen::VectorXd> U_cols;
    std::vector<Eigen::VectorXd> V_cols;
    U_cols.reserve(max_rank);
    V_cols.reserve(max_rank);

    // Track used pivots
    std::vector<bool> used_rows(m, false);
    std::vector<bool> used_cols(n, false);

    // Estimate of ||F|| for relative tolerance
    double F_norm_est = 0.0;

    // First pivot row (start with row 0)
    int i_pivot = 0;

    // Working vectors
    std::vector<double> row_vec(n);
    std::vector<double> col_vec(m);

    for (int k = 0; k < max_rank; ++k) {
        // Compute row i_pivot of the view factor matrix
        computeViewFactorRow(i_pivot, row_faces, col_faces, row_vec);

        // Subtract current approximation: row_vec -= U[i_pivot,:] * V^T
        for (size_t r = 0; r < U_cols.size(); ++r) {
            double u_ir = U_cols[r](i_pivot);
            for (int j = 0; j < n; ++j) {
                row_vec[j] -= u_ir * V_cols[r](j);
            }
        }

        // Find pivot column (max absolute value in residual row, excluding used columns)
        int j_pivot = -1;
        double max_val = 0.0;
        for (int j = 0; j < n; ++j) {
            if (!used_cols[j] && std::abs(row_vec[j]) > max_val) {
                max_val = std::abs(row_vec[j]);
                j_pivot = j;
            }
        }

        if (j_pivot < 0) {
            // The residual row is zero on every unused column, as for a floor
            // facet occluded from the whole column cluster. Stopping here at
            // the first row would return rank 0 although other rows are nonzero,
            // and the caller may then store the whole block as zeros, removing
            // its infrared coupling (for a crater, floor to wall). The row is
            // marked used and the next unused row is tried without adding a
            // term, at most m times.
            used_rows[i_pivot] = true;
            int alt = -1;
            for (int i = 0; i < m; ++i) { if (!used_rows[i]) { alt = i; break; } }
            if (alt < 0) break;   // every row tried: the residual is zero
            i_pivot = alt;
            --k;                  // no rank-one term was added
            continue;
        }

        double gamma = row_vec[j_pivot];

        // Update norm estimate on first iteration
        if (k == 0) {
            F_norm_est = max_val;
        }

        // Check convergence: if pivot element is small relative to norm estimate
        if (std::abs(gamma) < tolerance * F_norm_est || std::abs(gamma) < 1e-15) {
            break;  // Converged
        }

        // Compute column j_pivot of the view factor matrix
        computeViewFactorColumn(j_pivot, row_faces, col_faces, col_vec);

        // Subtract current approximation: col_vec -= U * V[j_pivot,:]
        for (size_t r = 0; r < U_cols.size(); ++r) {
            double v_jr = V_cols[r](j_pivot);
            for (int i = 0; i < m; ++i) {
                col_vec[i] -= U_cols[r](i) * v_jr;
            }
        }

        // Create new rank-1 update vectors
        Eigen::VectorXd u_new(m), v_new(n);
        for (int i = 0; i < m; ++i) u_new(i) = col_vec[i] / gamma;
        for (int j = 0; j < n; ++j) v_new(j) = row_vec[j];

        U_cols.push_back(u_new);
        V_cols.push_back(v_new);

        // Update norm estimate
        double update_norm = u_new.norm() * v_new.norm();
        F_norm_est = std::max(F_norm_est, update_norm);

        // Mark pivots as used
        used_rows[i_pivot] = true;
        used_cols[j_pivot] = true;

        // Select next row pivot (max entry in new column vector among unused rows)
        double max_u = 0.0;
        int next_pivot = -1;
        for (int i = 0; i < m; ++i) {
            if (!used_rows[i] && std::abs(u_new(i)) > max_u) {
                max_u = std::abs(u_new(i));
                next_pivot = i;
            }
        }

        if (next_pivot < 0 || max_u < 1e-15) break;  // No more significant rows
        i_pivot = next_pivot;
    }

    int rank = static_cast<int>(U_cols.size());
    if (rank == 0) {
        g_aca_fail_norank++;
        return false;
    }

    // The result is kept even at high rank, since direct evaluation of a large
    // block needs O(m n) memory per thread. It is rejected only when it reached
    // aca_max_rank and is no smaller than the dense block, so that the caller
    // evaluates the block another way.
    size_t aca_bytes = (m + n) * rank * sizeof(double) + rank * sizeof(double);
    size_t dense_bytes = static_cast<size_t>(m) * n * sizeof(double);
    if (aca_bytes >= dense_bytes && rank >= config_.aca_max_rank) {
        g_aca_fail_maxrank++;
        return false;
    }

    // Stored as U V^T, with sigma a vector of ones
    lowrank.n_rows = m;
    lowrank.n_cols = n;
    lowrank.rank = rank;
    lowrank.U.resize(m, rank);
    lowrank.V.resize(n, rank);
    lowrank.sigma = Eigen::VectorXd::Ones(rank);

    for (int r = 0; r < rank; ++r) {
        lowrank.U.col(r) = U_cols[r];
        lowrank.V.col(r) = V_cols[r];
    }

    g_aca_successes++;
    return true;
}

// =========== End ACA Implementation ===========

bool HMatrixViewFactor::isAdmissible(QuadtreeNode* row_node, QuadtreeNode* col_node) const {
    // Admissible when max(diam_row, diam_col) <= eta d, with eta = 0.8, diam
    // the bounding-box diagonal of a cluster's face centers and d the distance
    // between the two cluster centers. This is a center-distance form of the
    // standard admissibility condition (Hackbusch, 1999), which uses the
    // distance between the clusters themselves.

    const double eta = 0.8;

    // Distance between cluster centers in the x-y plane
    double dx = row_node->center[0] - col_node->center[0];
    double dy = row_node->center[1] - col_node->center[1];
    double dist = std::sqrt(dx * dx + dy * dy);

    double max_diam = std::max(row_node->diameter, col_node->diameter);

    return max_diam <= eta * dist;
}

bool HMatrixViewFactor::isAdmissible(OctreeNode* row_node, OctreeNode* col_node) const {
    // The same condition as the quadtree version, with diameters and the
    // center distance in three dimensions

    const double eta = 0.8;

    // Distance between cluster centers
    double dx = row_node->center[0] - col_node->center[0];
    double dy = row_node->center[1] - col_node->center[1];
    double dz = row_node->center[2] - col_node->center[2];
    double dist = std::sqrt(dx * dx + dy * dy + dz * dz);

    double max_diam = std::max(row_node->diameter, col_node->diameter);

    return max_diam <= eta * dist;
}

double HMatrixViewFactor::computeViewFactor(int face_i, int face_j) const {
    // M1 centroid estimate F_ij = A_j cos_i cos_j / (pi r^2) (Rezac and Zhao,
    // 2020), replaced by the M2 quadrature for near-field pairs

    const auto& c_i = face_centers_[face_i];
    const auto& c_j = face_centers_[face_j];
    const auto& n_i = vfNormal(face_i);
    const auto& n_j = vfNormal(face_j);
    double A_j = face_areas_[face_j];

    auto r_vec = subtract(c_j, c_i);
    double r2 = dot(r_vec, r_vec);
    if (r2 < 1e-20) return 0.0;

    double r = std::sqrt(r2);
    std::array<double, 3> r_hat = {{r_vec[0] / r, r_vec[1] / r, r_vec[2] / r}};

    // Face i must face j (n_i . r_hat > 0) and face j must face i
    // (n_j . r_hat < 0)
    double dot_i = dot(n_i, r_hat);
    double dot_j = dot(n_j, r_hat);

    if (dot_i <= 0.0 || dot_j >= 0.0) {
        return 0.0;  // back to back or edge-on
    }

    double cos_i = dot_i;
    double cos_j = -dot_j;

    // Grazing cut kGrazingCosCut, shared with the other entry generators
    if (cos_i < kGrazingCosCut || cos_j < kGrazingCosCut) {
        return 0.0;
    }

    // Pre-cull on the M1 estimate before the ray, as in computeViewFactorBlock()
    double estimated_F = (A_j / M_PI) * (cos_i * cos_j) / r2;
    if (!keepPairEntryF(estimated_F, face_areas_[face_i], A_j,
                        rad_config_.visibility_threshold * 0.1)) {
        if (legacyPrecullRequested() || !isNearFieldPair(face_i, face_j, r)) {
            return 0.0;  // far pair below the floor
        }
        g_precull_near_bypassed++;
    }

    // Occlusion ray in canonical order (lower face index first). isVisible()
    // is not symmetric in its arguments under rounding, and a float32
    // traversal that answered differently from the two ends would store F_ij
    // without F_ji.
    if (!isVisible(std::min(face_i, face_j), std::max(face_i, face_j))) return 0.0;

    // M1 is a far-field approximation and overestimates near pairs, which
    // take the area-to-area quadrature instead
    if (isNearFieldPair(face_i, face_j, r)) {
        return computeViewFactorRefined(face_i, face_j);
    }
    return estimated_F;
}

// The ray runs from the lower face index to the higher, whichever way the
// caller asked, so the visibility of a pair cannot depend on direction. The
// segment comes from radiation::visibilityRay(), shared with the sparse
// builder. Its margin at each end is max(0.02 sqrt(2A), 8 float32 ulps of the
// largest coordinate), capped at min(0.25 sqrt(2A), 0.4 r). A segment of at
// most that float32 floor is marked touching (tfar < 0) and counts as visible.
// PTM_VF_RAY_LEGACY=1 selects the older rule with a 0.5 m minimum margin. With
// PTM_HMATRIX_RAY_LIFT > 0 (default 0) the origin is also lifted along the
// normal of the origin face, the lower-indexed one, by that factor times
// sqrt(2A).
void HMatrixViewFactor::setCanonicalVisibilityRay(int face_i, int face_j, double /*r*/,
                                                  RayCandidate& cand) const {
    const int fa = std::min(face_i, face_j);
    const int fb = std::max(face_i, face_j);

    // face_centers_ are already in scene coordinates (build() subtracts the
    // scene shift when it fills them), so the shift passed here is zero.
    const VisibilitySegment seg = visibilityRay(face_centers_[fa], face_centers_[fb],
                                                face_areas_[fa], face_areas_[fb],
                                                {{0.0, 0.0, 0.0}});
    if (seg.unresolvable) noteVisibilityUnresolvable();

    cand.origin = seg.origin;
    cand.dir = seg.dir;
    const double rl = getRayLiftFactor();
    if (rl > 0.0) {
        const double nl = rl * std::sqrt(2.0 * face_areas_[fa]);
        cand.origin[0] += nl * face_normals_[fa][0];
        cand.origin[1] += nl * face_normals_[fa][1];
        cand.origin[2] += nl * face_normals_[fa][2];
    }
    cand.tfar = (seg.tfar < 0.0) ? -1.0f : static_cast<float>(seg.tfar);
}

bool HMatrixViewFactor::isNearFieldPair(int fi, int fj, double r) const {
    // Near when r < w (sqrt(A_i) + sqrt(A_j)), w = nearfield_window_factor.
    // The same switch as the sparse builder (radiation::isNearFieldPair), used
    // by every entry generator here.
    return radiation::isNearFieldPair(r, face_areas_[fi], face_areas_[fj],
                                      rad_config_.nearfield_window_factor);
}

int HMatrixViewFactor::refinedQuadratureOrder(int fi, int fj) const {
    // m = max(ceil(w d / r), nearfield_quadrature_order), clamped to
    // [1, kMaxNearFieldQuadOrder], with d = sqrt(A_i) + sqrt(A_j) and w the
    // near-field window factor. The adaptive term is 1 at the window edge and
    // rises as the pair closes, to 10 for two adjacent equilateral facets at
    // the default window factor 4. The configured order, the fixed order of
    // the sparse builder, is a floor under it, not a replacement, so this
    // builder never uses a lower order than the sparse builder on the same
    // pair. The order is symmetric in (fi, fj).
    const double d = std::sqrt(face_areas_[fi]) + std::sqrt(face_areas_[fj]);
    auto rv = subtract(face_centers_[fj], face_centers_[fi]);
    const double r0 = std::sqrt(dot(rv, rv));
    // w is the configured window, so widening the window refines the newly
    // included pairs on the same scale as the others
    const double w = rad_config_.nearfield_window_factor;
    int m = (r0 > 1e-12) ? static_cast<int>(std::ceil(w * d / r0))
                         : radiation::kMaxNearFieldQuadOrder;
    m = std::max(m, rad_config_.nearfield_quadrature_order);
    if (m < 1) m = 1;
    // Resolution ceiling: numerical, and also the capacity of the shared
    // kernel's on-stack sample buffers.
    if (m > radiation::kMaxNearFieldQuadOrder) m = radiation::kMaxNearFieldQuadOrder;
    return m;
}

double HMatrixViewFactor::computeViewFactorRefined(int fi, int fj) const {
    // Near-field (M2) value from radiation::nearFieldPairIntegral(), the
    // estimator the sparse builder also uses. This builder chooses only the
    // order (refinedQuadratureOrder) and, in its callers, the occlusion ray.
    // The kernel returns g = A_i F_ij from the sub-triangle sample pairs, with
    // the grazing cut kGrazingCosCut on each sample pair. g is clamped to
    // min(A_i, A_j), and each clamp is counted and reported, since the
    // quadrature diverges on a closing concave crease. The pair is passed in
    // canonical order, so F_ij = g / A_i and F_ji = g / A_j come from the same
    // sum.
    const int fa = std::min(fi, fj);
    const int fb = std::max(fi, fj);
    const auto& tri_a = mesh_->faces[fa];
    const auto& tri_b = mesh_->faces[fb];

    const double g = radiation::nearFieldPairIntegral(
        mesh_->vertices[tri_a[0]], mesh_->vertices[tri_a[1]], mesh_->vertices[tri_a[2]],
        mesh_->vertices[tri_b[0]], mesh_->vertices[tri_b[1]], mesh_->vertices[tri_b[2]],
        vfNormal(fa), vfNormal(fb),
        face_areas_[fa], face_areas_[fb], refinedQuadratureOrder(fi, fj));

    return g / face_areas_[fi];
}

bool HMatrixViewFactor::isVisible(int face_a, int face_b) const {
    // Segment from radiation::visibilityRay(), shared with the sparse builder.
    // face_centers_ are already in scene coordinates (see build()). A touching
    // pair (auto_visible) is visible without a ray.
    const VisibilitySegment seg = visibilityRay(face_centers_[face_a], face_centers_[face_b],
                                                face_areas_[face_a], face_areas_[face_b],
                                                {{0.0, 0.0, 0.0}});
    if (seg.unresolvable) noteVisibilityUnresolvable();
    if (seg.auto_visible || seg.tfar <= 0.0) return true;

    RTCRayHit rayhit;
    rayhit.ray.org_x = static_cast<float>(seg.origin[0]);
    rayhit.ray.org_y = static_cast<float>(seg.origin[1]);
    rayhit.ray.org_z = static_cast<float>(seg.origin[2]);
    rayhit.ray.dir_x = static_cast<float>(seg.dir[0]);
    rayhit.ray.dir_y = static_cast<float>(seg.dir[1]);
    rayhit.ray.dir_z = static_cast<float>(seg.dir[2]);
    rayhit.ray.tnear = 0.0f;
    rayhit.ray.tfar = static_cast<float>(seg.tfar);
    rayhit.ray.mask = 0xFFFFFFFF;
    rayhit.ray.flags = 0;
    rayhit.ray.time = 0.0f;
    rayhit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    rayhit.hit.primID = RTC_INVALID_GEOMETRY_ID;
    rayhit.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;

    rtcIntersect1(scene_, &rayhit);

    return rayhit.hit.geomID == RTC_INVALID_GEOMETRY_ID;
}

namespace {

/// Append every global row a root block writes, through hierarchical
/// children. Returns false at a disk-backed block, although its row map is
/// also kept in memory, so an out-of-core matrix always takes the atomic schedule.
bool collectWrittenRows(const radiation::HMatrixBlock& blk, std::vector<int>& out) {
    if (const auto* hb = std::get_if<radiation::HierarchicalBlock>(&blk.data)) {
        bool ok = true;
        for (const auto& child : hb->children) {
            if (child) ok = collectWrittenRows(*child, out) && ok;
        }
        return ok;
    }
    if (std::holds_alternative<radiation::DiskBlock>(blk.data)) return false;
    out.insert(out.end(), blk.row_indices.begin(), blk.row_indices.end());
    return true;
}

} // namespace

void HMatrixViewFactor::prepareMatvecSchedule() const {
    if (matvec_schedule_ != MatvecSchedule::Unknown) return;

    const size_t nb = root_blocks_.size();
    if (nb == 0 || n_rows_ == 0) {
        matvec_schedule_ = MatvecSchedule::PerBlock;
        return;
    }

    // PTM_HMATRIX_MATVEC_ATOMIC=1 selects the atomic schedule, whose results
    // differ in the last bits between two runs. It is a control for the
    // reproducible schedules below, not a production setting.
    if (const char* atomic_env = std::getenv("PTM_HMATRIX_MATVEC_ATOMIC")) {
        if (std::string(atomic_env) == "1") {
            std::cout << "[hmatrix] WARNING: PTM_HMATRIX_MATVEC_ATOMIC=1 -- matvec uses "
                         "the legacy atomic schedule. Results are NOT reproducible run "
                         "to run. This is a control, not a production setting."
                      << std::endl;
            matvec_schedule_ = MatvecSchedule::Legacy;
            return;
        }
    }

    // Grouping. The tree builders lay the root blocks out as an N x N grid,
    // block_idx = i N + j, and every block in grid row i writes the rows of
    // tree node i, so a grid row is one group. Otherwise each block is its own
    // group. Either grouping is used only if no row is written by two groups.
    const size_t N = static_cast<size_t>(std::llround(std::sqrt(static_cast<double>(nb))));
    const bool grid = (N * N == nb);

    std::vector<int> owner(n_rows_, -1);
    std::vector<int> rows;
    bool disjoint = true;
    bool complete = true;

    for (size_t b = 0; b < nb && disjoint && complete; ++b) {
        if (!root_blocks_[b]) continue;
        rows.clear();
        complete = collectWrittenRows(*root_blocks_[b], rows);
        if (!complete) break;
        const int g = grid ? static_cast<int>(b / N) : static_cast<int>(b);
        for (int r : rows) {
            if (r < 0 || static_cast<size_t>(r) >= n_rows_) continue;
            if (owner[r] < 0) owner[r] = g;
            else if (owner[r] != g) { disjoint = false; break; }
        }
    }

    if (!complete) {
        std::cout << "[hmatrix] WARNING: matvec falls back to the ATOMIC schedule -- a "
                     "disk-backed block hides its row map, so row disjointness cannot be "
                     "verified. Results will vary in the last bits between runs."
                  << std::endl;
        matvec_schedule_ = MatvecSchedule::Legacy;
        return;
    }
    if (!disjoint) {
        std::cout << "[hmatrix] WARNING: matvec falls back to the ATOMIC schedule -- two "
                     "root blocks write the same row, so no thread can own a row. "
                     "Results will vary in the last bits between runs."
                  << std::endl;
        matvec_schedule_ = MatvecSchedule::Legacy;
        return;
    }

    matvec_schedule_ = grid ? MatvecSchedule::RowGroups : MatvecSchedule::PerBlock;
    matvec_grid_dim_ = grid ? N : 0;
    std::cout << "[hmatrix] matvec schedule: "
              << (grid ? "row groups" : "per block")
              << " (row disjointness verified over " << nb
              << " root blocks) -- reproducible run to run at any thread count."
              << std::endl;
}

void HMatrixViewFactor::matvec(const std::vector<double>& x,
                                std::vector<double>& y) const {
    y.assign(n_rows_, 0.0);

    // Memory-mapped matrix. It accumulates with omp atomic, so its results are
    // not reproducible between runs. radiation_exchange.cpp loads by mmap only
    // above 1e9 faces, so no current configuration reaches this branch.
    if (mmap_loaded_) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::cout << "[hmatrix] WARNING: the mmap matvec accumulates through omp "
                         "atomic; its results are not reproducible run to run."
                      << std::endl;
        }
        #pragma omp parallel for schedule(dynamic)
        for (size_t b = 0; b < mmap_root_indices_.size(); ++b) {
            matvecMmapBlock(mmap_root_indices_[b], x.data(), y.data());
        }
        return;
    }

    prepareMatvecSchedule();

    // In-memory matrix. Under RowGroups and PerBlock every y[i] is written by
    // one thread, in a fixed block order, so the sum is the same in every run
    // at any thread count.
    if (matvec_schedule_ == MatvecSchedule::RowGroups) {
        const size_t N = matvec_grid_dim_;
        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j < N; ++j) {
                const auto& blk = root_blocks_[i * N + j];
                if (blk) blk->matvec(x.data(), y.data());
            }
        }
        return;
    }

    // PerBlock (each row owned by one block) and Legacy (ownership not
    // verified) run the same loop. Only PerBlock is reproducible.
    // prepareMatvecSchedule() prints a warning when it selects Legacy.
    #pragma omp parallel for schedule(dynamic)
    for (size_t b = 0; b < root_blocks_.size(); ++b) {
        if (root_blocks_[b]) root_blocks_[b]->matvec(x.data(), y.data());
    }
}

size_t HMatrixViewFactor::memoryBytes() const {
    // For mmap'd matrices, report RAM usage (index only) not file size
    if (mmap_loaded_) {
        size_t index_memory = 0;
        for (const auto& info : mmap_blocks_) {
            index_memory += sizeof(MmapBlockInfo);
            index_memory += info.row_indices.capacity() * sizeof(int);
            index_memory += info.col_indices.capacity() * sizeof(int);
            index_memory += info.child_indices.capacity() * sizeof(size_t);
        }
        index_memory += mmap_root_indices_.capacity() * sizeof(size_t);
        return index_memory;
    }

    size_t total = 0;
    for (const auto& block : root_blocks_) {
        if (block) {
            total += block->memoryBytes();
        }
    }
    return total +
           face_centers_.size() * sizeof(std::array<double, 3>) +
           face_normals_.size() * sizeof(std::array<double, 3>) +
           face_areas_.size() * sizeof(double);
}

double HMatrixViewFactor::compressionRatio() const {
    size_t dense_size = n_rows_ * n_cols_ * sizeof(double);
    size_t actual_size = memoryBytes();
    return static_cast<double>(dense_size) / actual_size;
}

size_t HMatrixViewFactor::crossGeneratorPairs() { return g_cross_pairs.load(); }
size_t HMatrixViewFactor::crossGeneratorNearPairs() { return g_cross_near_pairs.load(); }
double HMatrixViewFactor::crossGeneratorMinROver4d() { return g_cross_min_r_over_4d.load(); }

void HMatrixViewFactor::computeDenseReference(std::vector<double>& out) {
    const size_t n = n_rows_;
    out.assign(n * n, 0.0);
    if (n == 0 || !mesh_) return;

    std::vector<int> all(n);
    for (size_t i = 0; i < n; ++i) all[i] = static_cast<int>(i);

    SparseBlock sparse;
    computeViewFactorBlock(all, all, sparse);

    for (int i = 0; i < sparse.n_rows; ++i) {
        for (int k = sparse.row_ptrs[i]; k < sparse.row_ptrs[i + 1]; ++k) {
            out[static_cast<size_t>(i) * n + static_cast<size_t>(sparse.col_indices[k])] =
                sparse.values[k];
        }
    }
}

void HMatrixViewFactor::printStatistics() const {
    std::cout << "H-matrix statistics:" << std::endl;
    std::cout << "  Dimensions: " << n_rows_ << " x " << n_cols_ << std::endl;
    std::cout << "  Block counts:" << std::endl;
    std::cout << "    Zero blocks: " << num_zero_blocks_ << std::endl;
    std::cout << "    Sparse blocks: " << num_sparse_blocks_ << std::endl;
    std::cout << "    Low-rank blocks: " << num_lowrank_blocks_ << std::endl;
    std::cout << "    Dense blocks: " << num_dense_blocks_ << std::endl;
    std::cout << "    Hierarchical blocks: " << num_hierarchical_blocks_ << std::endl;
    std::cout << "  Total non-zeros: " << total_nnz_ << std::endl;
    std::cout << "  Memory usage: " << (memoryBytes() / (1024.0 * 1024.0)) << " MB" << std::endl;
    std::cout << "  Compression ratio: " << compressionRatio() << "x" << std::endl;
}

void HMatrixViewFactor::printContentDigest() const {
    // Digest of the assembled matrix, for comparing two builds of the same
    // mesh. PTM_HMATRIX_CONTENT_HASH=0 skips it.
    const char* hash_env = std::getenv("PTM_HMATRIX_CONTENT_HASH");
    if (hash_env && std::string(hash_env) == "0") {
        std::cout << "  Content digest: DISABLED by PTM_HMATRIX_CONTENT_HASH=0 "
                     "(reproducibility of this matrix is unverified)" << std::endl;
        return;
    }
    const auto t0 = std::chrono::high_resolution_clock::now();
    const uint64_t digest = contentHash();
    const double secs = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - t0).count();
    if (digest == 0) return;  // contentHash() already said why
    std::cout << "  Content digest: 0x" << std::hex << std::setw(16)
              << std::setfill('0') << digest << std::dec << std::setfill(' ')
              << "  (build threads: " << hmatrix_build_threads_
              << ", digest " << std::fixed << std::setprecision(2) << secs << " s)"
              << std::defaultfloat << std::endl;
}

// ---------------------------------------------------------------------------
// Deterministic content digest
// ---------------------------------------------------------------------------
namespace {

/// 64-bit FNV-1a over raw bytes (prime 1099511628211). Order-sensitive and
/// simple to check, not cryptographic.
inline void hashBytes(uint64_t& h, const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(b[i]);
        h *= 1099511628211ULL;
    }
}

inline void hashInt(uint64_t& h, int64_t v) { hashBytes(h, &v, sizeof(v)); }

inline void hashDoubles(uint64_t& h, const double* p, size_t n) {
    hashBytes(h, p, n * sizeof(double));
}

inline void hashIndices(uint64_t& h, const std::vector<int>& v) {
    hashInt(h, static_cast<int64_t>(v.size()));
    if (!v.empty()) hashBytes(h, v.data(), v.size() * sizeof(int));
}

/// Hash a block's index maps, type and payload, through hierarchical children.
/// Returns false if the block or a descendant is disk-backed, since its
/// payload is not in memory.
bool hashBlock(uint64_t& h, const radiation::HMatrixBlock& blk) {
    hashIndices(h, blk.row_indices);
    hashIndices(h, blk.col_indices);
    hashInt(h, static_cast<int64_t>(blk.data.index()));

    if (const auto* z = std::get_if<radiation::ZeroBlock>(&blk.data)) {
        hashInt(h, z->n_rows); hashInt(h, z->n_cols);
        return true;
    }
    if (const auto* s = std::get_if<radiation::SparseBlock>(&blk.data)) {
        hashInt(h, s->n_rows); hashInt(h, s->n_cols);
        hashInt(h, static_cast<int64_t>(s->values.size()));
        if (!s->values.empty()) hashDoubles(h, s->values.data(), s->values.size());
        hashIndices(h, s->col_indices);
        hashIndices(h, s->row_ptrs);
        return true;
    }
    if (const auto* l = std::get_if<radiation::LowRankBlock>(&blk.data)) {
        hashInt(h, l->n_rows); hashInt(h, l->n_cols); hashInt(h, l->rank);
        if (l->U.size()) hashDoubles(h, l->U.data(), static_cast<size_t>(l->U.size()));
        if (l->sigma.size()) hashDoubles(h, l->sigma.data(), static_cast<size_t>(l->sigma.size()));
        if (l->V.size()) hashDoubles(h, l->V.data(), static_cast<size_t>(l->V.size()));
        return true;
    }
    if (const auto* d = std::get_if<radiation::DenseBlock>(&blk.data)) {
        hashInt(h, d->n_rows); hashInt(h, d->n_cols);
        if (d->data.size()) hashDoubles(h, d->data.data(), static_cast<size_t>(d->data.size()));
        return true;
    }
    if (const auto* hb = std::get_if<radiation::HierarchicalBlock>(&blk.data)) {
        hashInt(h, hb->n_rows); hashInt(h, hb->n_cols);
        hashIndices(h, hb->row_indices);
        hashIndices(h, hb->col_indices);
        hashInt(h, static_cast<int64_t>(hb->children.size()));
        bool ok = true;
        for (const auto& child : hb->children) {
            if (!child) { hashInt(h, -1); continue; }
            ok = hashBlock(h, *child) && ok;
        }
        return ok;
    }
    // DiskBlock: the payload lives in a file this walk does not own.
    return false;
}

} // namespace

uint64_t HMatrixViewFactor::contentHash() const {
    if (mmap_loaded_) {
        std::cout << "[hmatrix] content digest NOT computed: matrix is mmap-loaded, "
                     "its bytes are the file's. Digest the file instead." << std::endl;
        return 0;
    }
    uint64_t h = 14695981039346656037ULL;  // FNV-1a offset basis
    hashInt(h, static_cast<int64_t>(n_rows_));
    hashInt(h, static_cast<int64_t>(n_cols_));
    hashInt(h, static_cast<int64_t>(root_blocks_.size()));
    bool complete = true;
    for (size_t b = 0; b < root_blocks_.size(); ++b) {
        hashInt(h, static_cast<int64_t>(b));
        if (!root_blocks_[b]) { hashInt(h, -1); continue; }
        complete = hashBlock(h, *root_blocks_[b]) && complete;
    }
    if (!complete) {
        std::cout << "[hmatrix] content digest NOT computed: at least one block is "
                     "disk-backed (out-of-core build)." << std::endl;
        return 0;
    }
    return h;
}

// Vector utilities
std::array<double, 3> HMatrixViewFactor::subtract(
    const std::array<double, 3>& a,
    const std::array<double, 3>& b) {
    return {{a[0] - b[0], a[1] - b[1], a[2] - b[2]}};
}

double HMatrixViewFactor::dot(const std::array<double, 3>& a,
                               const std::array<double, 3>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double HMatrixViewFactor::length(const std::array<double, 3>& v) {
    return std::sqrt(dot(v, v));
}

std::array<double, 3> HMatrixViewFactor::cross(
    const std::array<double, 3>& a,
    const std::array<double, 3>& b) {
    return {{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    }};
}

// ============================================================================
// Serialization Implementation
// ============================================================================

// File layout, all in host byte order: magic and version (uint32), n_rows,
// n_cols and the number of root blocks (size_t), then for each root block a
// bool presence flag and the block, then five size_t block counts (zero,
// sparse, low-rank, dense, hierarchical) and the total number of stored
// entries (size_t). A block is its row and column index vectors, a BlockType
// byte and the payload of that type. std::vector lengths are size_t, Eigen
// matrix and vector dimensions int.
//
// The magic is the ASCII codes of "HMAT" as one integer, so a little-endian
// file begins with the bytes "TAMH".
static constexpr uint32_t HMATRIX_MAGIC = 0x484D4154;
// Version 2 stores Eigen vector lengths, sigma included, as int
static constexpr uint32_t HMATRIX_VERSION = 2;

// Block type tag in the file
enum class BlockType : uint8_t {
    Zero = 0,
    Sparse = 1,
    LowRank = 2,
    Dense = 3,
    Hierarchical = 4
};

/// Write a vector as its size_t length followed by the raw elements.
template<typename T>
static void writeVector(std::ostream& out, const std::vector<T>& vec) {
    size_t size = vec.size();
    out.write(reinterpret_cast<const char*>(&size), sizeof(size));
    if (size > 0) {
        out.write(reinterpret_cast<const char*>(vec.data()), size * sizeof(T));
    }
}

/// Read a vector written by writeVector(). The stream state is not checked.
template<typename T>
static void readVector(std::istream& in, std::vector<T>& vec) {
    size_t size;
    in.read(reinterpret_cast<char*>(&size), sizeof(size));
    vec.resize(size);
    if (size > 0) {
        in.read(reinterpret_cast<char*>(vec.data()), size * sizeof(T));
    }
}

/// Write a matrix as int rows, int cols and the column-major elements.
static void writeEigenMatrix(std::ostream& out, const Eigen::MatrixXd& mat) {
    int rows = static_cast<int>(mat.rows());
    int cols = static_cast<int>(mat.cols());
    out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
    if (rows > 0 && cols > 0) {
        out.write(reinterpret_cast<const char*>(mat.data()), rows * cols * sizeof(double));
    }
}

/// Read a matrix written by writeEigenMatrix().
static void readEigenMatrix(std::istream& in, Eigen::MatrixXd& mat) {
    int rows, cols;
    in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
    mat.resize(rows, cols);
    if (rows > 0 && cols > 0) {
        in.read(reinterpret_cast<char*>(mat.data()), rows * cols * sizeof(double));
    }
}

/// Write a vector as its int length followed by the elements.
static void writeEigenVector(std::ostream& out, const Eigen::VectorXd& vec) {
    int size = static_cast<int>(vec.size());
    out.write(reinterpret_cast<const char*>(&size), sizeof(size));
    if (size > 0) {
        out.write(reinterpret_cast<const char*>(vec.data()), size * sizeof(double));
    }
}

/// Read a vector written by writeEigenVector().
static void readEigenVector(std::istream& in, Eigen::VectorXd& vec) {
    int size;
    in.read(reinterpret_cast<char*>(&size), sizeof(size));
    vec.resize(size);
    if (size > 0) {
        in.read(reinterpret_cast<char*>(vec.data()), size * sizeof(double));
    }
}

// Forward declaration for recursive write
static void writeBlock(std::ostream& out, const HMatrixBlock& block);

// Payload writers, one per block type
static void writeZeroBlock(std::ostream& out, const ZeroBlock& block) {
    out.write(reinterpret_cast<const char*>(&block.n_rows), sizeof(block.n_rows));
    out.write(reinterpret_cast<const char*>(&block.n_cols), sizeof(block.n_cols));
}

static void writeSparseBlock(std::ostream& out, const SparseBlock& block) {
    out.write(reinterpret_cast<const char*>(&block.n_rows), sizeof(block.n_rows));
    out.write(reinterpret_cast<const char*>(&block.n_cols), sizeof(block.n_cols));
    writeVector(out, block.values);
    writeVector(out, block.col_indices);
    writeVector(out, block.row_ptrs);
}

static void writeLowRankBlock(std::ostream& out, const LowRankBlock& block) {
    out.write(reinterpret_cast<const char*>(&block.n_rows), sizeof(block.n_rows));
    out.write(reinterpret_cast<const char*>(&block.n_cols), sizeof(block.n_cols));
    out.write(reinterpret_cast<const char*>(&block.rank), sizeof(block.rank));
    writeEigenMatrix(out, block.U);
    writeEigenVector(out, block.sigma);
    writeEigenMatrix(out, block.V);
}

static void writeDenseBlock(std::ostream& out, const DenseBlock& block) {
    out.write(reinterpret_cast<const char*>(&block.n_rows), sizeof(block.n_rows));
    out.write(reinterpret_cast<const char*>(&block.n_cols), sizeof(block.n_cols));
    writeEigenMatrix(out, block.data);
}

static void writeHierarchicalBlock(std::ostream& out, const HierarchicalBlock& block) {
    out.write(reinterpret_cast<const char*>(&block.n_rows), sizeof(block.n_rows));
    out.write(reinterpret_cast<const char*>(&block.n_cols), sizeof(block.n_cols));
    writeVector(out, block.row_indices);
    writeVector(out, block.col_indices);

    // Write number of children
    size_t num_children = block.children.size();
    out.write(reinterpret_cast<const char*>(&num_children), sizeof(num_children));

    // Write each child recursively
    for (const auto& child : block.children) {
        bool has_child = (child != nullptr);
        out.write(reinterpret_cast<const char*>(&has_child), sizeof(has_child));
        if (has_child) {
            writeBlock(out, *child);
        }
    }
}

/// Write a block as its row and column index vectors, a BlockType byte and the
/// payload of that type. Children of a hierarchical block are written recursively.
static void writeBlock(std::ostream& out, const HMatrixBlock& block) {
    // Write row/col indices
    writeVector(out, block.row_indices);
    writeVector(out, block.col_indices);

    // Write block type and data
    BlockType type;
    if (std::holds_alternative<ZeroBlock>(block.data)) {
        type = BlockType::Zero;
        out.write(reinterpret_cast<const char*>(&type), sizeof(type));
        writeZeroBlock(out, std::get<ZeroBlock>(block.data));
    } else if (std::holds_alternative<SparseBlock>(block.data)) {
        type = BlockType::Sparse;
        out.write(reinterpret_cast<const char*>(&type), sizeof(type));
        writeSparseBlock(out, std::get<SparseBlock>(block.data));
    } else if (std::holds_alternative<LowRankBlock>(block.data)) {
        type = BlockType::LowRank;
        out.write(reinterpret_cast<const char*>(&type), sizeof(type));
        writeLowRankBlock(out, std::get<LowRankBlock>(block.data));
    } else if (std::holds_alternative<DenseBlock>(block.data)) {
        type = BlockType::Dense;
        out.write(reinterpret_cast<const char*>(&type), sizeof(type));
        writeDenseBlock(out, std::get<DenseBlock>(block.data));
    } else if (std::holds_alternative<HierarchicalBlock>(block.data)) {
        type = BlockType::Hierarchical;
        out.write(reinterpret_cast<const char*>(&type), sizeof(type));
        writeHierarchicalBlock(out, std::get<HierarchicalBlock>(block.data));
    } else if (std::holds_alternative<DiskBlock>(block.data)) {
        // A disk-backed block is written as the zero, sparse or low-rank block
        // it holds, read back through the out-of-core mapping
        const auto& disk = std::get<DiskBlock>(block.data);

        if (disk.block_type == 0) {
            // Zero block
            type = BlockType::Zero;
            out.write(reinterpret_cast<const char*>(&type), sizeof(type));
            ZeroBlock zero;
            zero.n_rows = disk.n_rows;
            zero.n_cols = disk.n_cols;
            writeZeroBlock(out, zero);
        } else if (disk.block_type == 1 && disk.mmap_base) {
            // Sparse block, read through the mapping
            type = BlockType::Sparse;
            out.write(reinterpret_cast<const char*>(&type), sizeof(type));

            const char* data_ptr = disk.mmap_base + disk.file_offset;

            // Skip the row and column maps at the head of the disk record,
            // written above from the parent block
            data_ptr += block.row_indices.size() * sizeof(int);
            data_ptr += block.col_indices.size() * sizeof(int);

            // Disk record order: row_ptrs, column indices, values
            SparseBlock sparse;
            sparse.n_rows = disk.n_rows;
            sparse.n_cols = disk.n_cols;

            sparse.row_ptrs.resize(disk.n_rows + 1);
            std::memcpy(sparse.row_ptrs.data(), data_ptr, (disk.n_rows + 1) * sizeof(int));
            data_ptr += (disk.n_rows + 1) * sizeof(int);

            sparse.col_indices.resize(disk.nnz);
            std::memcpy(sparse.col_indices.data(), data_ptr, disk.nnz * sizeof(int));
            data_ptr += disk.nnz * sizeof(int);

            sparse.values.resize(disk.nnz);
            std::memcpy(sparse.values.data(), data_ptr, disk.nnz * sizeof(double));

            writeSparseBlock(out, sparse);
        } else if (disk.block_type == 2 && disk.mmap_base) {
            // Low-rank block, read through the mapping
            type = BlockType::LowRank;
            out.write(reinterpret_cast<const char*>(&type), sizeof(type));

            const char* data_ptr = disk.mmap_base + disk.file_offset;

            // Skip the indices stored in the disk file
            data_ptr += block.row_indices.size() * sizeof(int);
            data_ptr += block.col_indices.size() * sizeof(int);

            LowRankBlock lowrank;
            lowrank.n_rows = disk.n_rows;
            lowrank.n_cols = disk.n_cols;
            lowrank.rank = disk.rank;

            lowrank.U.resize(disk.n_rows, disk.rank);
            std::memcpy(lowrank.U.data(), data_ptr, disk.n_rows * disk.rank * sizeof(double));
            data_ptr += disk.n_rows * disk.rank * sizeof(double);

            lowrank.sigma.resize(disk.rank);
            std::memcpy(lowrank.sigma.data(), data_ptr, disk.rank * sizeof(double));
            data_ptr += disk.rank * sizeof(double);

            lowrank.V.resize(disk.n_cols, disk.rank);
            std::memcpy(lowrank.V.data(), data_ptr, disk.n_cols * disk.rank * sizeof(double));

            writeLowRankBlock(out, lowrank);
        } else {
            // Without the out-of-core mapping the payload cannot be read, and
            // the block is written as a zero block, with no warning
            type = BlockType::Zero;
            out.write(reinterpret_cast<const char*>(&type), sizeof(type));
            ZeroBlock zero;
            zero.n_rows = disk.n_rows;
            zero.n_cols = disk.n_cols;
            writeZeroBlock(out, zero);
        }
    }
}

// Forward declaration for recursive read
static std::unique_ptr<HMatrixBlock> readBlock(std::istream& in);

// Read individual block types
static ZeroBlock readZeroBlock(std::istream& in) {
    ZeroBlock block;
    in.read(reinterpret_cast<char*>(&block.n_rows), sizeof(block.n_rows));
    in.read(reinterpret_cast<char*>(&block.n_cols), sizeof(block.n_cols));
    return block;
}

static SparseBlock readSparseBlock(std::istream& in) {
    SparseBlock block;
    in.read(reinterpret_cast<char*>(&block.n_rows), sizeof(block.n_rows));
    in.read(reinterpret_cast<char*>(&block.n_cols), sizeof(block.n_cols));
    readVector(in, block.values);
    readVector(in, block.col_indices);
    readVector(in, block.row_ptrs);
    return block;
}

static LowRankBlock readLowRankBlock(std::istream& in) {
    LowRankBlock block;
    in.read(reinterpret_cast<char*>(&block.n_rows), sizeof(block.n_rows));
    in.read(reinterpret_cast<char*>(&block.n_cols), sizeof(block.n_cols));
    in.read(reinterpret_cast<char*>(&block.rank), sizeof(block.rank));
    readEigenMatrix(in, block.U);
    readEigenVector(in, block.sigma);
    readEigenMatrix(in, block.V);
    return block;
}

static DenseBlock readDenseBlock(std::istream& in) {
    DenseBlock block;
    in.read(reinterpret_cast<char*>(&block.n_rows), sizeof(block.n_rows));
    in.read(reinterpret_cast<char*>(&block.n_cols), sizeof(block.n_cols));
    readEigenMatrix(in, block.data);
    return block;
}

static HierarchicalBlock readHierarchicalBlock(std::istream& in) {
    HierarchicalBlock block;
    in.read(reinterpret_cast<char*>(&block.n_rows), sizeof(block.n_rows));
    in.read(reinterpret_cast<char*>(&block.n_cols), sizeof(block.n_cols));
    readVector(in, block.row_indices);
    readVector(in, block.col_indices);

    // Read number of children
    size_t num_children;
    in.read(reinterpret_cast<char*>(&num_children), sizeof(num_children));
    block.children.resize(num_children);

    // Read each child recursively
    for (size_t c = 0; c < num_children; ++c) {
        bool has_child;
        in.read(reinterpret_cast<char*>(&has_child), sizeof(has_child));
        if (has_child) {
            block.children[c] = readBlock(in);
        }
    }
    return block;
}

/// Read a block written by writeBlock(), children included. Throws
/// std::runtime_error on an unknown block type.
static std::unique_ptr<HMatrixBlock> readBlock(std::istream& in) {
    auto block = std::make_unique<HMatrixBlock>();

    // Read row/col indices
    readVector(in, block->row_indices);
    readVector(in, block->col_indices);

    // Read block type
    BlockType type;
    in.read(reinterpret_cast<char*>(&type), sizeof(type));

    switch (type) {
        case BlockType::Zero:
            block->data = readZeroBlock(in);
            break;
        case BlockType::Sparse:
            block->data = readSparseBlock(in);
            break;
        case BlockType::LowRank:
            block->data = readLowRankBlock(in);
            break;
        case BlockType::Dense:
            block->data = readDenseBlock(in);
            break;
        case BlockType::Hierarchical:
            block->data = readHierarchicalBlock(in);
            break;
        default:
            throw std::runtime_error("Unknown block type in H-matrix file");
    }

    return block;
}

// ============================================================================
// Out-of-core storage: blocks written to a temporary file during the build
// ============================================================================

bool HMatrixViewFactor::initOutOfCore(const std::string& path) {
    out_of_core_file_ = path + ".hmat.tmp";

    // Open file for writing (create/truncate)
    out_of_core_fd_ = open(out_of_core_file_.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (out_of_core_fd_ < 0) {
        std::cerr << "Failed to create out-of-core file: " << out_of_core_file_ << std::endl;
        return false;
    }

    out_of_core_enabled_ = true;
    out_of_core_size_ = 0;

#ifdef __APPLE__
    // macOS: F_NOCACHE keeps the streamed block writes out of the unified
    // buffer cache. Pages there are not counted as available by
    // getAvailableMemory(), and on large meshes they can exhaust memory before
    // the build ends. F_FULLFSYNC does not release them.
    fcntl(out_of_core_fd_, F_NOCACHE, 1);
    std::cout << "  Out-of-core storage enabled (direct/uncached I/O): "
              << out_of_core_file_ << std::endl;
#else
    std::cout << "  Out-of-core storage enabled: " << out_of_core_file_ << std::endl;
#endif
    return true;
}

void HMatrixViewFactor::finalizeOutOfCore() {
    if (!out_of_core_enabled_ || out_of_core_fd_ < 0) return;

    // Sync all writes
    fsync(out_of_core_fd_);

    // Get final file size
    out_of_core_size_ = lseek(out_of_core_fd_, 0, SEEK_END);

#ifdef __APPLE__
    // Caching is restored for the read phase. The repeated matvec reads of the
    // radiosity solve benefit from it, and these pages are clean and
    // reclaimable.
    fcntl(out_of_core_fd_, F_NOCACHE, 0);
#endif

    // Memory-map the file for reading
    if (out_of_core_size_ > 0) {
        out_of_core_mmap_ = static_cast<char*>(mmap(
            nullptr, out_of_core_size_, PROT_READ, MAP_SHARED, out_of_core_fd_, 0));

        if (out_of_core_mmap_ == MAP_FAILED) {
            std::cerr << "Warning: Failed to mmap out-of-core file, will use read() instead" << std::endl;
            out_of_core_mmap_ = nullptr;
        } else {
            // Sequential access hint for matvec
            madvise(out_of_core_mmap_, out_of_core_size_, MADV_SEQUENTIAL);
        }
    }

    std::cout << "  Out-of-core file size: " << std::fixed << std::setprecision(2)
              << (out_of_core_size_ / (1024.0 * 1024.0)) << " MB" << std::endl;
}

void HMatrixViewFactor::cleanupOutOfCore() {
    if (out_of_core_mmap_ && out_of_core_mmap_ != MAP_FAILED) {
        munmap(out_of_core_mmap_, out_of_core_size_);
        out_of_core_mmap_ = nullptr;
    }

    if (out_of_core_fd_ >= 0) {
        close(out_of_core_fd_);
        out_of_core_fd_ = -1;
    }

    // Delete temporary file
    if (!out_of_core_file_.empty()) {
        unlink(out_of_core_file_.c_str());
        out_of_core_file_.clear();
    }

    out_of_core_enabled_ = false;
    out_of_core_size_ = 0;
}

DiskBlock HMatrixViewFactor::writeBlockToDisk(
    const SparseBlock& sparse,
    const std::vector<int>& row_indices,
    const std::vector<int>& col_indices) {

    DiskBlock disk;
    disk.n_rows = sparse.n_rows;
    disk.n_cols = sparse.n_cols;
    disk.block_type = 1;  // Sparse
    disk.nnz = static_cast<int>(sparse.values.size());
    disk.rank = 0;

    // Record: row map (n_rows int), column map (n_cols int), row_ptrs
    // (n_rows + 1 int), column indices (nnz int), values (nnz double)
    size_t data_size =
        row_indices.size() * sizeof(int) +
        col_indices.size() * sizeof(int) +
        sparse.row_ptrs.size() * sizeof(int) +
        sparse.col_indices.size() * sizeof(int) +
        sparse.values.size() * sizeof(double);

    disk.data_size = static_cast<int64_t>(data_size);

    // Appended under out_of_core_mutex_. The return values of write() are not
    // checked.
    {
        std::lock_guard<std::mutex> lock(out_of_core_mutex_);

        disk.file_offset = lseek(out_of_core_fd_, 0, SEEK_END);

        write(out_of_core_fd_, row_indices.data(), row_indices.size() * sizeof(int));
        write(out_of_core_fd_, col_indices.data(), col_indices.size() * sizeof(int));
        write(out_of_core_fd_, sparse.row_ptrs.data(), sparse.row_ptrs.size() * sizeof(int));
        write(out_of_core_fd_, sparse.col_indices.data(), sparse.col_indices.size() * sizeof(int));
        write(out_of_core_fd_, sparse.values.data(), sparse.values.size() * sizeof(double));
    }

    return disk;
}

DiskBlock HMatrixViewFactor::writeBlockToDisk(
    const LowRankBlock& lowrank,
    const std::vector<int>& row_indices,
    const std::vector<int>& col_indices) {

    DiskBlock disk;
    disk.n_rows = lowrank.n_rows;
    disk.n_cols = lowrank.n_cols;
    disk.block_type = 2;  // LowRank
    disk.nnz = 0;
    disk.rank = lowrank.rank;

    // Record: row map (n_rows int), column map (n_cols int), U (n_rows x rank
    // double), sigma (rank double), V (n_cols x rank double), matrices
    // column-major as Eigen stores them
    size_t data_size =
        row_indices.size() * sizeof(int) +
        col_indices.size() * sizeof(int) +
        lowrank.U.size() * sizeof(double) +
        lowrank.sigma.size() * sizeof(double) +
        lowrank.V.size() * sizeof(double);

    disk.data_size = static_cast<int64_t>(data_size);

    // Appended under out_of_core_mutex_, write() results not checked
    {
        std::lock_guard<std::mutex> lock(out_of_core_mutex_);

        disk.file_offset = lseek(out_of_core_fd_, 0, SEEK_END);

        // Write indices
        write(out_of_core_fd_, row_indices.data(), row_indices.size() * sizeof(int));
        write(out_of_core_fd_, col_indices.data(), col_indices.size() * sizeof(int));

        // Write matrix data (column-major for Eigen)
        write(out_of_core_fd_, lowrank.U.data(), lowrank.U.size() * sizeof(double));
        write(out_of_core_fd_, lowrank.sigma.data(), lowrank.sigma.size() * sizeof(double));
        write(out_of_core_fd_, lowrank.V.data(), lowrank.V.size() * sizeof(double));
    }

    return disk;
}

// Reads the row and column maps and the payload of the record through the
// out-of-core mapping and accumulates into y with omp atomic.
void DiskBlock::matvec(const double* x, double* y) const {
    if (block_type == 0) return;  // Zero block

    if (!mmap_base) {
        std::cerr << "DiskBlock::matvec called without mmap_base set!" << std::endl;
        return;
    }

    const char* data_ptr = mmap_base + file_offset;

    // Row and column maps at the head of the record
    const int* row_indices = reinterpret_cast<const int*>(data_ptr);
    data_ptr += n_rows * sizeof(int);

    const int* col_indices = reinterpret_cast<const int*>(data_ptr);
    data_ptr += n_cols * sizeof(int);

    if (block_type == 1) {
        // Sparse block
        const int* row_ptrs = reinterpret_cast<const int*>(data_ptr);
        data_ptr += (n_rows + 1) * sizeof(int);

        const int* sparse_col_indices = reinterpret_cast<const int*>(data_ptr);
        data_ptr += nnz * sizeof(int);

        const double* values = reinterpret_cast<const double*>(data_ptr);

        // CSR SpMV: y[global_row] += sum_j(A[i,j] * x[global_col_j])
        for (int i = 0; i < n_rows; ++i) {
            int global_row = row_indices[i];
            double sum = 0.0;

            for (int k = row_ptrs[i]; k < row_ptrs[i + 1]; ++k) {
                int local_col = sparse_col_indices[k];
                int global_col = col_indices[local_col];
                sum += values[k] * x[global_col];
            }

            #pragma omp atomic
            y[global_row] += sum;
        }
    } else if (block_type == 2) {
        // Low-rank block: y += U * diag(sigma) * V^T * x
        const double* U_data = reinterpret_cast<const double*>(data_ptr);
        data_ptr += n_rows * rank * sizeof(double);

        const double* sigma_data = reinterpret_cast<const double*>(data_ptr);
        data_ptr += rank * sizeof(double);

        const double* V_data = reinterpret_cast<const double*>(data_ptr);

        // Step 1: temp = V^T * x (gather from global x using col_indices)
        std::vector<double> temp(rank, 0.0);
        for (int r = 0; r < rank; ++r) {
            double sum = 0.0;
            for (int j = 0; j < n_cols; ++j) {
                int global_col = col_indices[j];
                sum += V_data[j + r * n_cols] * x[global_col];  // V is col-major
            }
            temp[r] = sigma_data[r] * sum;
        }

        // Step 2: y += U * temp (scatter to global y using row_indices)
        for (int i = 0; i < n_rows; ++i) {
            int global_row = row_indices[i];
            double sum = 0.0;
            for (int r = 0; r < rank; ++r) {
                sum += U_data[i + r * n_rows] * temp[r];  // U is col-major
            }
            #pragma omp atomic
            y[global_row] += sum;
        }
    }
}

bool HMatrixViewFactor::writeBinary(const std::string& filename) const {
    std::ofstream out(filename, std::ios::binary);
    if (!out) {
        std::cerr << "Failed to open file for writing: " << filename << std::endl;
        return false;
    }

    // 16 MiB stream buffer. Write errors are not checked, so the function
    // returns true after a failed write.
    constexpr size_t BUFFER_SIZE = 16 * 1024 * 1024;
    std::vector<char> buffer(BUFFER_SIZE);
    out.rdbuf()->pubsetbuf(buffer.data(), BUFFER_SIZE);

    std::cout << "Saving H-matrix to " << filename << "..." << std::endl;
    auto start_time = std::chrono::high_resolution_clock::now();

    try {
        // Write header
        out.write(reinterpret_cast<const char*>(&HMATRIX_MAGIC), sizeof(HMATRIX_MAGIC));
        out.write(reinterpret_cast<const char*>(&HMATRIX_VERSION), sizeof(HMATRIX_VERSION));

        // Write dimensions
        out.write(reinterpret_cast<const char*>(&n_rows_), sizeof(n_rows_));
        out.write(reinterpret_cast<const char*>(&n_cols_), sizeof(n_cols_));

        // Write number of root blocks
        size_t num_blocks = root_blocks_.size();
        out.write(reinterpret_cast<const char*>(&num_blocks), sizeof(num_blocks));

        std::cout << "  Writing " << num_blocks << " root blocks..." << std::flush;

        // Progress tracking
        size_t blocks_written = 0;
        size_t last_percent = 0;

        // Write each root block
        for (const auto& block : root_blocks_) {
            bool has_block = (block != nullptr);
            out.write(reinterpret_cast<const char*>(&has_block), sizeof(has_block));
            if (has_block) {
                writeBlock(out, *block);
            }

            // Progress update
            blocks_written++;
            size_t percent = (blocks_written * 100) / num_blocks;
            if (percent > last_percent && percent % 10 == 0) {
                std::cout << " " << percent << "%" << std::flush;
                last_percent = percent;
            }
        }
        std::cout << " done" << std::endl;

        // Block counts and total stored entries, read back by readBinary()
        out.write(reinterpret_cast<const char*>(&num_zero_blocks_), sizeof(num_zero_blocks_));
        out.write(reinterpret_cast<const char*>(&num_sparse_blocks_), sizeof(num_sparse_blocks_));
        out.write(reinterpret_cast<const char*>(&num_lowrank_blocks_), sizeof(num_lowrank_blocks_));
        out.write(reinterpret_cast<const char*>(&num_dense_blocks_), sizeof(num_dense_blocks_));
        out.write(reinterpret_cast<const char*>(&num_hierarchical_blocks_), sizeof(num_hierarchical_blocks_));
        out.write(reinterpret_cast<const char*>(&total_nnz_), sizeof(total_nnz_));

        out.flush();

        auto end_time = std::chrono::high_resolution_clock::now();
        double elapsed = std::chrono::duration<double>(end_time - start_time).count();

        std::cout << "H-matrix saved to " << filename << " (" << out.tellp() << " bytes) in "
                  << std::fixed << std::setprecision(1) << elapsed << " seconds" << std::endl;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error writing H-matrix: " << e.what() << std::endl;
        return false;
    }
}

bool HMatrixViewFactor::readBinary(const std::string& filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in) {
        std::cerr << "Failed to open file for reading: " << filename << std::endl;
        return false;
    }

    try {
        // Read and verify header
        uint32_t magic, version;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        in.read(reinterpret_cast<char*>(&version), sizeof(version));

        if (magic != HMATRIX_MAGIC) {
            std::cerr << "Invalid H-matrix file format (bad magic number)" << std::endl;
            return false;
        }
        if (version != HMATRIX_VERSION) {
            std::cerr << "Unsupported H-matrix file version: " << version << std::endl;
            return false;
        }

        // Read dimensions
        in.read(reinterpret_cast<char*>(&n_rows_), sizeof(n_rows_));
        in.read(reinterpret_cast<char*>(&n_cols_), sizeof(n_cols_));

        // Read number of root blocks
        size_t num_blocks;
        in.read(reinterpret_cast<char*>(&num_blocks), sizeof(num_blocks));
        root_blocks_.resize(num_blocks);

        // Read each root block
        for (size_t b = 0; b < num_blocks; ++b) {
            bool has_block;
            in.read(reinterpret_cast<char*>(&has_block), sizeof(has_block));
            if (has_block) {
                root_blocks_[b] = readBlock(in);
            }
        }

        // Read statistics
        in.read(reinterpret_cast<char*>(&num_zero_blocks_), sizeof(num_zero_blocks_));
        in.read(reinterpret_cast<char*>(&num_sparse_blocks_), sizeof(num_sparse_blocks_));
        in.read(reinterpret_cast<char*>(&num_lowrank_blocks_), sizeof(num_lowrank_blocks_));
        in.read(reinterpret_cast<char*>(&num_dense_blocks_), sizeof(num_dense_blocks_));
        in.read(reinterpret_cast<char*>(&num_hierarchical_blocks_), sizeof(num_hierarchical_blocks_));
        in.read(reinterpret_cast<char*>(&total_nnz_), sizeof(total_nnz_));

        std::cout << "H-matrix loaded from " << filename << std::endl;
        printStatistics();
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error reading H-matrix: " << e.what() << std::endl;
        return false;
    }
}

// ============================================================================
// Memory-mapped loading implementation
// ============================================================================

HMatrixViewFactor::~HMatrixViewFactor() {
    cleanupOutOfCore();
    cleanupMmap();
}

HMatrixViewFactor::HMatrixViewFactor(HMatrixViewFactor&& other) noexcept
    : mesh_(std::move(other.mesh_))
    , device_(other.device_)
    , scene_(other.scene_)
    , config_(std::move(other.config_))
    , rad_config_(std::move(other.rad_config_))
    , n_rows_(other.n_rows_)
    , n_cols_(other.n_cols_)
    , root_blocks_(std::move(other.root_blocks_))
    , face_centers_(std::move(other.face_centers_))
    , face_normals_(std::move(other.face_normals_))
    , face_areas_(std::move(other.face_areas_))
    , num_zero_blocks_(other.num_zero_blocks_)
    , num_sparse_blocks_(other.num_sparse_blocks_)
    , num_lowrank_blocks_(other.num_lowrank_blocks_)
    , num_dense_blocks_(other.num_dense_blocks_)
    , num_hierarchical_blocks_(other.num_hierarchical_blocks_)
    , num_disk_blocks_(other.num_disk_blocks_)
    , total_nnz_(other.total_nnz_)
    , out_of_core_enabled_(other.out_of_core_enabled_)
    , out_of_core_file_(std::move(other.out_of_core_file_))
    , out_of_core_fd_(other.out_of_core_fd_)
    , out_of_core_mmap_(other.out_of_core_mmap_)
    , out_of_core_size_(other.out_of_core_size_)
    , mmap_loaded_(other.mmap_loaded_)
    , mmap_file_(std::move(other.mmap_file_))
    , mmap_fd_(other.mmap_fd_)
    , mmap_base_(other.mmap_base_)
    , mmap_size_(other.mmap_size_)
    , mmap_blocks_(std::move(other.mmap_blocks_))
    , mmap_root_indices_(std::move(other.mmap_root_indices_))
{
    // Members not listed above keep their defaults, among them the trees, the
    // horizon field, the smoothed normals, the scene shift, the build thread
    // count and the matvec schedule. The source gives up its file descriptors
    // and mappings to this object.
    other.out_of_core_fd_ = -1;
    other.out_of_core_mmap_ = nullptr;
    other.mmap_fd_ = -1;
    other.mmap_base_ = nullptr;
}

HMatrixViewFactor& HMatrixViewFactor::operator=(HMatrixViewFactor&& other) noexcept {
    if (this != &other) {
        // Clean up existing resources
        cleanupOutOfCore();
        cleanupMmap();

        // Move everything
        mesh_ = std::move(other.mesh_);
        device_ = other.device_;
        scene_ = other.scene_;
        config_ = std::move(other.config_);
        rad_config_ = std::move(other.rad_config_);
        n_rows_ = other.n_rows_;
        n_cols_ = other.n_cols_;
        root_blocks_ = std::move(other.root_blocks_);
        face_centers_ = std::move(other.face_centers_);
        face_normals_ = std::move(other.face_normals_);
        face_areas_ = std::move(other.face_areas_);
        num_zero_blocks_ = other.num_zero_blocks_;
        num_sparse_blocks_ = other.num_sparse_blocks_;
        num_lowrank_blocks_ = other.num_lowrank_blocks_;
        num_dense_blocks_ = other.num_dense_blocks_;
        num_hierarchical_blocks_ = other.num_hierarchical_blocks_;
        num_disk_blocks_ = other.num_disk_blocks_;
        total_nnz_ = other.total_nnz_;
        out_of_core_enabled_ = other.out_of_core_enabled_;
        out_of_core_file_ = std::move(other.out_of_core_file_);
        out_of_core_fd_ = other.out_of_core_fd_;
        out_of_core_mmap_ = other.out_of_core_mmap_;
        out_of_core_size_ = other.out_of_core_size_;
        mmap_loaded_ = other.mmap_loaded_;
        mmap_file_ = std::move(other.mmap_file_);
        mmap_fd_ = other.mmap_fd_;
        mmap_base_ = other.mmap_base_;
        mmap_size_ = other.mmap_size_;
        mmap_blocks_ = std::move(other.mmap_blocks_);
        mmap_root_indices_ = std::move(other.mmap_root_indices_);

        // Clear source
        other.out_of_core_fd_ = -1;
        other.out_of_core_mmap_ = nullptr;
        other.mmap_fd_ = -1;
        other.mmap_base_ = nullptr;
    }
    return *this;
}

void HMatrixViewFactor::cleanupMmap() {
    if (mmap_base_ && mmap_base_ != MAP_FAILED) {
        munmap(mmap_base_, mmap_size_);
        mmap_base_ = nullptr;
    }
    if (mmap_fd_ >= 0) {
        close(mmap_fd_);
        mmap_fd_ = -1;
    }
    mmap_loaded_ = false;
    mmap_size_ = 0;
    mmap_file_.clear();
    mmap_blocks_.clear();
    mmap_root_indices_.clear();
}

// Indexes one serialized block at offset (index maps, type, dimensions and the
// payload's file offset) without copying the payload, and advances offset past
// it. Hierarchical children are indexed recursively after their parent.
// Returns false on a truncated record or an unknown type. Fields are read in
// place, at offsets that need not be aligned.
bool HMatrixViewFactor::scanBlockForMmap(
    const char* data, size_t file_size, size_t& offset,
    size_t& out_block_idx)
{
    // Helper macro for bounds checking with diagnostics
    #define MMAP_CHECK_BOUNDS(needed, msg) \
        if (offset + (needed) > file_size) { \
            std::cerr << "  [mmap scan] " << msg << ": need " << (needed) \
                      << " bytes at offset " << offset << " but file_size=" << file_size \
                      << " (block started at " << block_start_offset << ")" << std::endl; \
            return false; \
        }

    if (offset >= file_size) {
        std::cerr << "  [mmap scan] offset " << offset << " >= file_size " << file_size << std::endl;
        return false;
    }

    size_t block_start_offset = offset;
    MmapBlockInfo info;

    // Read row_indices
    MMAP_CHECK_BOUNDS(sizeof(size_t), "row_indices length");
    size_t num_row_indices = *reinterpret_cast<const size_t*>(data + offset);
    offset += sizeof(size_t);

    MMAP_CHECK_BOUNDS(num_row_indices * sizeof(int), "row_indices data");
    info.row_indices.resize(num_row_indices);
    std::memcpy(info.row_indices.data(), data + offset, num_row_indices * sizeof(int));
    offset += num_row_indices * sizeof(int);

    // Read col_indices
    MMAP_CHECK_BOUNDS(sizeof(size_t), "col_indices length");
    size_t num_col_indices = *reinterpret_cast<const size_t*>(data + offset);
    offset += sizeof(size_t);

    MMAP_CHECK_BOUNDS(num_col_indices * sizeof(int), "col_indices data");
    info.col_indices.resize(num_col_indices);
    std::memcpy(info.col_indices.data(), data + offset, num_col_indices * sizeof(int));
    offset += num_col_indices * sizeof(int);

    // Read block type
    MMAP_CHECK_BOUNDS(sizeof(BlockType), "block type");
    BlockType type = *reinterpret_cast<const BlockType*>(data + offset);
    offset += sizeof(BlockType);

    info.block_type = static_cast<int>(type);
    info.file_offset = static_cast<int64_t>(offset);  // Data starts here

    switch (type) {
        case BlockType::Zero: {
            // Read n_rows, n_cols
            MMAP_CHECK_BOUNDS(2 * sizeof(int), "Zero n_rows/n_cols");
            info.n_rows = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);
            info.n_cols = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);
            break;
        }
        case BlockType::Sparse: {
            // Read n_rows, n_cols
            MMAP_CHECK_BOUNDS(2 * sizeof(int), "Sparse n_rows/n_cols");
            info.n_rows = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);
            info.n_cols = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);

            // Read values vector size (writeVector uses size_t for length)
            MMAP_CHECK_BOUNDS(sizeof(size_t), "Sparse values length");
            size_t num_values = *reinterpret_cast<const size_t*>(data + offset);
            offset += sizeof(size_t);
            info.nnz = static_cast<int>(num_values);

            // Skip values data
            if (num_values > 0) {
                MMAP_CHECK_BOUNDS(num_values * sizeof(double), "Sparse values data");
                offset += num_values * sizeof(double);
            }

            // Read col_indices size and skip
            MMAP_CHECK_BOUNDS(sizeof(size_t), "Sparse col_indices length");
            size_t num_col_idx = *reinterpret_cast<const size_t*>(data + offset);
            offset += sizeof(size_t);
            if (num_col_idx > 0) {
                MMAP_CHECK_BOUNDS(num_col_idx * sizeof(int), "Sparse col_indices data");
                offset += num_col_idx * sizeof(int);
            }

            // Read row_ptrs size and skip
            MMAP_CHECK_BOUNDS(sizeof(size_t), "Sparse row_ptrs length");
            size_t num_row_ptrs = *reinterpret_cast<const size_t*>(data + offset);
            offset += sizeof(size_t);
            if (num_row_ptrs > 0) {
                MMAP_CHECK_BOUNDS(num_row_ptrs * sizeof(int), "Sparse row_ptrs data");
                offset += num_row_ptrs * sizeof(int);
            }
            break;
        }
        case BlockType::LowRank: {
            // Read n_rows, n_cols, rank
            MMAP_CHECK_BOUNDS(3 * sizeof(int), "LowRank n_rows/n_cols/rank");
            info.n_rows = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);
            info.n_cols = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);
            info.rank = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);

            // Skip U matrix (rows, cols as int, then data)
            MMAP_CHECK_BOUNDS(2 * sizeof(int), "LowRank U dims");
            int u_rows = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);
            int u_cols = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);
            if (u_rows > 0 && u_cols > 0) {
                MMAP_CHECK_BOUNDS(static_cast<size_t>(u_rows) * u_cols * sizeof(double), "LowRank U data");
                offset += static_cast<size_t>(u_rows) * u_cols * sizeof(double);
            }

            // Skip sigma (int length, as written by writeEigenVector)
            MMAP_CHECK_BOUNDS(sizeof(int), "LowRank sigma length");
            int sigma_size = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);
            if (sigma_size > 0) {
                MMAP_CHECK_BOUNDS(static_cast<size_t>(sigma_size) * sizeof(double), "LowRank sigma data");
                offset += static_cast<size_t>(sigma_size) * sizeof(double);
            }

            // Skip V matrix
            MMAP_CHECK_BOUNDS(2 * sizeof(int), "LowRank V dims");
            int v_rows = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);
            int v_cols = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);
            if (v_rows > 0 && v_cols > 0) {
                MMAP_CHECK_BOUNDS(static_cast<size_t>(v_rows) * v_cols * sizeof(double), "LowRank V data");
                offset += static_cast<size_t>(v_rows) * v_cols * sizeof(double);
            }
            break;
        }
        case BlockType::Dense: {
            // Read n_rows, n_cols
            MMAP_CHECK_BOUNDS(2 * sizeof(int), "Dense n_rows/n_cols");
            info.n_rows = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);
            info.n_cols = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);

            // Skip data matrix (writeEigenMatrix uses int for rows/cols)
            MMAP_CHECK_BOUNDS(2 * sizeof(int), "Dense data dims");
            int d_rows = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);
            int d_cols = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);
            if (d_rows > 0 && d_cols > 0) {
                MMAP_CHECK_BOUNDS(static_cast<size_t>(d_rows) * d_cols * sizeof(double), "Dense data");
                offset += static_cast<size_t>(d_rows) * d_cols * sizeof(double);
            }
            break;
        }
        case BlockType::Hierarchical: {
            // Read n_rows, n_cols
            MMAP_CHECK_BOUNDS(2 * sizeof(int), "Hierarchical n_rows/n_cols");
            info.n_rows = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);
            info.n_cols = *reinterpret_cast<const int*>(data + offset);
            offset += sizeof(int);

            // Skip row_indices (writeVector uses size_t for length)
            MMAP_CHECK_BOUNDS(sizeof(size_t), "Hierarchical row_indices length");
            size_t hier_row_idx = *reinterpret_cast<const size_t*>(data + offset);
            offset += sizeof(size_t);
            if (hier_row_idx > 0) {
                MMAP_CHECK_BOUNDS(hier_row_idx * sizeof(int), "Hierarchical row_indices data");
                offset += hier_row_idx * sizeof(int);
            }

            // Skip col_indices
            MMAP_CHECK_BOUNDS(sizeof(size_t), "Hierarchical col_indices length");
            size_t hier_col_idx = *reinterpret_cast<const size_t*>(data + offset);
            offset += sizeof(size_t);
            if (hier_col_idx > 0) {
                MMAP_CHECK_BOUNDS(hier_col_idx * sizeof(int), "Hierarchical col_indices data");
                offset += hier_col_idx * sizeof(int);
            }

            // Read number of children
            MMAP_CHECK_BOUNDS(sizeof(size_t), "Hierarchical num_children");
            size_t num_children = *reinterpret_cast<const size_t*>(data + offset);
            offset += sizeof(size_t);

            // The parent is indexed before its children, which append their
            // indices to it
            out_block_idx = mmap_blocks_.size();
            mmap_blocks_.push_back(std::move(info));

            // Recursively scan children
            for (size_t c = 0; c < num_children; ++c) {
                MMAP_CHECK_BOUNDS(sizeof(bool), "Hierarchical has_child flag");
                bool has_child = *reinterpret_cast<const bool*>(data + offset);
                offset += sizeof(bool);

                if (has_child) {
                    size_t child_idx;
                    if (!scanBlockForMmap(data, file_size, offset, child_idx)) {
                        return false;
                    }
                    mmap_blocks_[out_block_idx].child_indices.push_back(child_idx);
                }
            }
            return true;  // Already added
        }
        default:
            std::cerr << "  [mmap scan] unknown block type " << static_cast<int>(type)
                      << " at offset " << block_start_offset << std::endl;
            return false;
    }

    out_block_idx = mmap_blocks_.size();
    mmap_blocks_.push_back(std::move(info));
    #undef MMAP_CHECK_BOUNDS
    return true;
}

bool HMatrixViewFactor::readBinaryMmap(const std::string& filename) {
    // Clean up any existing mmap
    cleanupMmap();

    // Open file
    mmap_fd_ = open(filename.c_str(), O_RDONLY);
    if (mmap_fd_ < 0) {
        std::cerr << "Failed to open file for mmap: " << filename << std::endl;
        return false;
    }

    // Get file size
    struct stat st;
    if (fstat(mmap_fd_, &st) < 0) {
        std::cerr << "Failed to get file size: " << filename << std::endl;
        close(mmap_fd_);
        mmap_fd_ = -1;
        return false;
    }
    mmap_size_ = static_cast<size_t>(st.st_size);

    // Memory-map the file
    mmap_base_ = static_cast<char*>(mmap(nullptr, mmap_size_, PROT_READ, MAP_SHARED, mmap_fd_, 0));
    if (mmap_base_ == MAP_FAILED) {
        std::cerr << "Failed to mmap file: " << filename << std::endl;
        close(mmap_fd_);
        mmap_fd_ = -1;
        mmap_base_ = nullptr;
        return false;
    }

    // Advise kernel about access pattern
    madvise(mmap_base_, mmap_size_, MADV_RANDOM);  // Random access during matvec

    mmap_file_ = filename;

    // Parse header
    size_t offset = 0;
    const char* data = mmap_base_;

    // Read and verify magic/version
    if (offset + sizeof(uint32_t) * 2 > mmap_size_) {
        cleanupMmap();
        return false;
    }
    uint32_t magic = *reinterpret_cast<const uint32_t*>(data + offset);
    offset += sizeof(uint32_t);
    uint32_t version = *reinterpret_cast<const uint32_t*>(data + offset);
    offset += sizeof(uint32_t);

    if (magic != HMATRIX_MAGIC) {
        std::cerr << "Invalid H-matrix file format (bad magic)" << std::endl;
        cleanupMmap();
        return false;
    }
    if (version != HMATRIX_VERSION) {
        std::cerr << "Unsupported H-matrix version: " << version << std::endl;
        cleanupMmap();
        return false;
    }

    // Read dimensions
    if (offset + sizeof(size_t) * 3 > mmap_size_) {
        cleanupMmap();
        return false;
    }
    n_rows_ = *reinterpret_cast<const size_t*>(data + offset);
    offset += sizeof(size_t);
    n_cols_ = *reinterpret_cast<const size_t*>(data + offset);
    offset += sizeof(size_t);

    // Read number of root blocks
    size_t num_root_blocks = *reinterpret_cast<const size_t*>(data + offset);
    offset += sizeof(size_t);

    // Scan all blocks to build index
    mmap_blocks_.clear();
    mmap_blocks_.reserve(num_root_blocks * 10);  // Estimate
    mmap_root_indices_.clear();
    mmap_root_indices_.reserve(num_root_blocks);

    for (size_t b = 0; b < num_root_blocks; ++b) {
        if (offset + sizeof(bool) > mmap_size_) {
            cleanupMmap();
            return false;
        }
        bool has_block = *reinterpret_cast<const bool*>(data + offset);
        offset += sizeof(bool);

        if (has_block) {
            size_t block_idx;
            if (!scanBlockForMmap(data, mmap_size_, offset, block_idx)) {
                std::cerr << "Failed to scan block " << b << " in mmap" << std::endl;
                cleanupMmap();
                return false;
            }
            mmap_root_indices_.push_back(block_idx);
        }
    }

    // Block counts after the last root block, if present
    if (offset + 6 * sizeof(size_t) <= mmap_size_) {
        num_zero_blocks_ = *reinterpret_cast<const size_t*>(data + offset);
        offset += sizeof(size_t);
        num_sparse_blocks_ = *reinterpret_cast<const size_t*>(data + offset);
        offset += sizeof(size_t);
        num_lowrank_blocks_ = *reinterpret_cast<const size_t*>(data + offset);
        offset += sizeof(size_t);
        num_dense_blocks_ = *reinterpret_cast<const size_t*>(data + offset);
        offset += sizeof(size_t);
        num_hierarchical_blocks_ = *reinterpret_cast<const size_t*>(data + offset);
        offset += sizeof(size_t);
        total_nnz_ = *reinterpret_cast<const size_t*>(data + offset);
    }

    mmap_loaded_ = true;

    std::cout << "H-matrix loaded via mmap from " << filename << std::endl;
    std::cout << "  File size: " << std::fixed << std::setprecision(2)
              << (mmap_size_ / (1024.0 * 1024.0 * 1024.0)) << " GB" << std::endl;
    std::cout << "  Block index entries: " << mmap_blocks_.size() << std::endl;
    std::cout << "  Root blocks: " << mmap_root_indices_.size() << std::endl;
    std::cout << "  RAM usage: ~" << (mmap_blocks_.size() * sizeof(MmapBlockInfo) +
                                       mmap_root_indices_.size() * sizeof(size_t)) / (1024.0 * 1024.0)
              << " MB (index only)" << std::endl;
    printStatistics();

    return true;
}

// y += F_block x for one indexed block of the memory-mapped file, through its
// children for a hierarchical block, with omp atomic accumulation
void HMatrixViewFactor::matvecMmapBlock(size_t block_idx, const double* x, double* y) const {
    if (block_idx >= mmap_blocks_.size()) return;

    const MmapBlockInfo& info = mmap_blocks_[block_idx];
    const char* data_ptr = mmap_base_ + info.file_offset;

    switch (info.block_type) {
        case 0: // Zero block: nothing to add
            break;

        case 1: { // Sparse block
            // Skip n_rows, n_cols (already in info)
            data_ptr += 2 * sizeof(int);

            // Read values
            size_t num_values = *reinterpret_cast<const size_t*>(data_ptr);
            data_ptr += sizeof(size_t);
            const double* values = reinterpret_cast<const double*>(data_ptr);
            data_ptr += num_values * sizeof(double);

            // Read col_indices
            size_t num_col_idx = *reinterpret_cast<const size_t*>(data_ptr);
            data_ptr += sizeof(size_t);
            const int* col_idx = reinterpret_cast<const int*>(data_ptr);
            data_ptr += num_col_idx * sizeof(int);

            // Read row_ptrs
            size_t num_row_ptrs = *reinterpret_cast<const size_t*>(data_ptr);
            data_ptr += sizeof(size_t);
            const int* row_ptrs = reinterpret_cast<const int*>(data_ptr);

            // Sparse matvec: y[row] += sum(values[k] * x[col])
            int n_rows = info.n_rows;
            for (int i = 0; i < n_rows; ++i) {
                int global_row = info.row_indices[i];
                double sum = 0.0;
                for (int k = row_ptrs[i]; k < row_ptrs[i + 1]; ++k) {
                    int local_col = col_idx[k];
                    int global_col = info.col_indices[local_col];
                    sum += values[k] * x[global_col];
                }
                #pragma omp atomic
                y[global_row] += sum;
            }
            break;
        }

        case 2: { // Low-rank block
            // Skip n_rows, n_cols, rank (already in info)
            data_ptr += 3 * sizeof(int);

            int n_rows = info.n_rows;
            int n_cols = info.n_cols;
            int rank = info.rank;

            if (rank == 0) break;

            // Read U dimensions and data (writeEigenMatrix uses int for rows/cols)
            int u_rows = *reinterpret_cast<const int*>(data_ptr);
            data_ptr += sizeof(int);
            int u_cols = *reinterpret_cast<const int*>(data_ptr);
            data_ptr += sizeof(int);
            const double* U_data = reinterpret_cast<const double*>(data_ptr);
            if (u_rows > 0 && u_cols > 0) {
                data_ptr += static_cast<size_t>(u_rows) * u_cols * sizeof(double);
            }

            // Read sigma (int length, as written by writeEigenVector)
            int sigma_size = *reinterpret_cast<const int*>(data_ptr);
            data_ptr += sizeof(int);
            const double* sigma_data = reinterpret_cast<const double*>(data_ptr);
            if (sigma_size > 0) {
                data_ptr += static_cast<size_t>(sigma_size) * sizeof(double);
            }

            // Read V dimensions and data
            int v_rows = *reinterpret_cast<const int*>(data_ptr);
            data_ptr += sizeof(int);
            int v_cols = *reinterpret_cast<const int*>(data_ptr);
            data_ptr += sizeof(int);
            const double* V_data = reinterpret_cast<const double*>(data_ptr);

            // Low-rank matvec: y += U * diag(sigma) * V^T * x
            // Step 1: temp = V^T * x (gather from global x)
            std::vector<double> temp(rank, 0.0);
            for (int r = 0; r < rank; ++r) {
                double sum = 0.0;
                for (int j = 0; j < n_cols; ++j) {
                    int global_col = info.col_indices[j];
                    // V is stored column-major from Eigen
                    sum += V_data[j + r * v_rows] * x[global_col];
                }
                temp[r] = sigma_data[r] * sum;
            }

            // Step 2: y += U * temp (scatter to global y)
            for (int i = 0; i < n_rows; ++i) {
                int global_row = info.row_indices[i];
                double sum = 0.0;
                for (int r = 0; r < rank; ++r) {
                    sum += U_data[i + r * u_rows] * temp[r];
                }
                #pragma omp atomic
                y[global_row] += sum;
            }
            break;
        }

        case 3: { // Dense block
            data_ptr += 2 * sizeof(int);  // Skip n_rows, n_cols

            int d_rows = *reinterpret_cast<const int*>(data_ptr);
            data_ptr += sizeof(int);
            int d_cols = *reinterpret_cast<const int*>(data_ptr);
            data_ptr += sizeof(int);
            const double* dense_data = reinterpret_cast<const double*>(data_ptr);

            // Dense matvec
            for (int i = 0; i < d_rows; ++i) {
                int global_row = info.row_indices[i];
                double sum = 0.0;
                for (int j = 0; j < d_cols; ++j) {
                    int global_col = info.col_indices[j];
                    sum += dense_data[i + j * d_rows] * x[global_col];  // Column-major
                }
                #pragma omp atomic
                y[global_row] += sum;
            }
            break;
        }

        case 4: // Hierarchical block: recurse into the children
            for (size_t child_idx : info.child_indices) {
                matvecMmapBlock(child_idx, x, y);
            }
            break;
    }
}

} // namespace radiation
