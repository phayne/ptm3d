/**
 * @file view_factor.cpp
 * @brief Sparse view-factor matrix: CSR storage, .vf file format, and the builder.
 */
#include "view_factor.h"
#include "../thermal/thermal_model.h"  // ProgressBar

#include <embree4/rtcore.h>
#include <embree4/rtcore_ray.h>

#include <fstream>
#include <iostream>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <atomic>
#include <iomanip>
#include <chrono>

// Platform-specific includes for memory query
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#endif

namespace radiation {

// ============================================================================
// Host memory queries (memory budget of the adaptive partner selection)
// ============================================================================

/// Available host memory [bytes]: free plus inactive pages on macOS, free
/// memory from sysinfo on Linux (page cache excluded), 0 otherwise.
static size_t getAvailableMemory() {
#ifdef __APPLE__
    mach_port_t host = mach_host_self();
    vm_statistics64_data_t vm_stats;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm_stats), &count) == KERN_SUCCESS) {
        vm_size_t page_size;
        host_page_size(host, &page_size);
        // Inactive pages can be reclaimed
        return (vm_stats.free_count + vm_stats.inactive_count) * page_size;
    }
    return 0;
#elif defined(__linux__)
    struct sysinfo info;
    if (sysinfo(&info) == 0) {
        return info.freeram * info.mem_unit;
    }
    return 0;
#else
    return 0;  // Unknown platform
#endif
}

/// Total host memory [bytes], 0 if it cannot be read.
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

size_t hostAvailableMemoryBytes() {
#if defined(__linux__)
    // MemAvailable is the kernel's estimate of what a new allocation can get
    // without swapping, including reclaimable page cache. The view-factor
    // builder keeps the sysinfo reading, so its partner selection is unchanged.
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof line, f)) {
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
        }
        std::fclose(f);
        if (kb > 0) return static_cast<size_t>(kb) * 1024ull;
    }
#endif
    return getAvailableMemory();
}
size_t hostTotalMemoryBytes() { return getTotalMemory(); }

// ============================================================================
// Occlusion rays traced in packets of 16 or 8
// ============================================================================

/// True on an x86-64 CPU with AVX-512F (CPUID leaf 7). False on any other CPU.
static bool hasAVX512() {
#if defined(__x86_64__) || defined(_M_X64)
    // Check CPUID for AVX-512F support
    unsigned int eax, ebx, ecx, edx;
    #ifdef _MSC_VER
    int cpuInfo[4];
    __cpuidex(cpuInfo, 7, 0);
    ebx = cpuInfo[1];
    #else
    __asm__ __volatile__(
        "cpuid"
        : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
        : "a"(7), "c"(0)
    );
    #endif
    return (ebx & (1 << 16)) != 0;  // AVX-512F bit
#else
    return false;
#endif
}

// One occlusion ray of a batch, in scene coordinates.
//
// The type is in an anonymous namespace because hmatrix_view_factor.cpp
// defines a different radiation::RayCandidate. Two definitions of one name at
// namespace scope break the one-definition rule. The linker may then keep one
// copy of the std::vector members for both layouts, and the build crashes.
namespace {
struct RayCandidate {
    std::array<double, 3> origin;
    std::array<double, 3> dir;
    float tfar;
    int neighbor_idx;  // index of the pair in the caller's list
};
}  // namespace

/// Visibility of candidates [start_idx, end_idx) with 16-wide Embree packets.
/// visible[k] is true if ray k hits nothing before tfar.
static void batchedVisibilityTest16(
    RTCScene scene,
    const std::vector<RayCandidate>& candidates,
    std::vector<bool>& visible,
    size_t start_idx,
    size_t end_idx) {

    constexpr int BATCH_SIZE = 16;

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
            valid[batch_count] = -1;  // -1 marks an active lane
            batch_count++;
            i++;
        }

        // Unused lanes of a partial packet are inactive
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

/// As batchedVisibilityTest16(), with 8-wide packets.
static void batchedVisibilityTest8(
    RTCScene scene,
    const std::vector<RayCandidate>& candidates,
    std::vector<bool>& visible,
    size_t start_idx,
    size_t end_idx) {

    constexpr int BATCH_SIZE = 8;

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
            valid[batch_count] = -1;  // -1 marks an active lane
            batch_count++;
            i++;
        }

        // Unused lanes of a partial packet are inactive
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

// Packet width, chosen once before the parallel region (not thread-safe)
static bool g_simd_initialized = false;
static bool g_use_avx512 = false;

static void initializeSIMDVisibility() {
    if (!g_simd_initialized) {
        g_use_avx512 = hasAVX512();
        if (g_use_avx512) {
            std::cout << "  Using AVX-512 16-wide ray packets for visibility testing" << std::endl;
        } else {
            std::cout << "  Using AVX2 8-wide ray packets for visibility testing" << std::endl;
        }
        g_simd_initialized = true;
    }
}

/// Visibility of every candidate, with 16-wide packets on AVX-512 CPUs and
/// 8-wide packets otherwise. The caller treats a ray with tfar < 0 as visible
/// without using its result.
/// @note Call initializeSIMDVisibility() before using this from parallel code.
static void batchedVisibilityTest(
    RTCScene scene,
    const std::vector<RayCandidate>& candidates,
    std::vector<bool>& visible) {

    visible.resize(candidates.size());
    if (candidates.empty()) return;

    const size_t n_candidates = candidates.size();

    if (g_use_avx512) {
        batchedVisibilityTest16(scene, candidates, visible, 0, n_candidates);
    } else {
        batchedVisibilityTest8(scene, candidates, visible, 0, n_candidates);
    }
}

/// Occlusion ray for one pair by the rule shared with the H-matrix builder
/// (visibilityRay()). p1 and p2 are face centers in mesh coordinates, lower
/// face index first, and area1 and area2 the face areas [m^2]. tfar is -1
/// when the segment is too short to trace.
static RayCandidate prepareRay(
    const std::array<double, 3>& p1,
    const std::array<double, 3>& p2,
    double area1,
    double area2,
    int neighbor_idx,
    const std::array<double, 3>& scene_shift) {

    RayCandidate ray;
    ray.neighbor_idx = neighbor_idx;

    const radiation::VisibilitySegment seg =
        radiation::visibilityRay(p1, p2, area1, area2, scene_shift);
    if (seg.unresolvable) radiation::noteVisibilityUnresolvable();

    ray.origin = seg.origin;
    ray.dir = seg.dir;
    ray.tfar = (seg.tfar < 0.0) ? -1.0f : static_cast<float>(seg.tfar);
    return ray;
}

// ============================================================================
// ViewFactorMatrix Implementation
// ============================================================================

void ViewFactorMatrix::initialize(size_t n_faces, size_t estimated_nnz_per_row) {
    n_rows_ = n_faces;
    n_cols_ = n_faces;
    row_ptrs_.resize(n_faces + 1, 0);
    values_.reserve(n_faces * estimated_nnz_per_row);
    col_indices_.reserve(n_faces * estimated_nnz_per_row);
}

void ViewFactorMatrix::buildFromTriplets(size_t n_faces,
                                          const std::vector<int>& row_indices,
                                          const std::vector<int>& col_indices,
                                          const std::vector<double>& values) {
    n_rows_ = n_faces;
    n_cols_ = n_faces;
    size_t nnz = values.size();

    if (nnz == 0) {
        row_ptrs_.assign(n_faces + 1, 0);
        values_.clear();
        col_indices_.clear();
        return;
    }

    // Count entries per row
    std::vector<int> row_counts(n_faces, 0);
    for (size_t k = 0; k < nnz; ++k) {
        row_counts[row_indices[k]]++;
    }

    // Compute row pointers
    row_ptrs_.resize(n_faces + 1);
    row_ptrs_[0] = 0;
    for (size_t i = 0; i < n_faces; ++i) {
        row_ptrs_[i + 1] = row_ptrs_[i] + row_counts[i];
    }

    // Allocate values and column indices
    values_.resize(nnz);
    col_indices_.resize(nnz);

    // Fill in values (using row_counts as temporary write positions)
    std::fill(row_counts.begin(), row_counts.end(), 0);
    for (size_t k = 0; k < nnz; ++k) {
        int row = row_indices[k];
        int64_t pos = row_ptrs_[row] + row_counts[row];
        values_[pos] = values[k];
        col_indices_[pos] = col_indices[k];
        row_counts[row]++;
    }

    // Sort each row by column index, as get() requires
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < n_faces; ++i) {
        int64_t start = row_ptrs_[i];
        int64_t end = row_ptrs_[i + 1];
        if (end - start > 1) {
            // Insertion sort (rows are short)
            for (int64_t j = start + 1; j < end; ++j) {
                int col = col_indices_[j];
                double val = values_[j];
                int64_t k = j - 1;
                while (k >= start && col_indices_[k] > col) {
                    col_indices_[k + 1] = col_indices_[k];
                    values_[k + 1] = values_[k];
                    k--;
                }
                col_indices_[k + 1] = col;
                values_[k + 1] = val;
            }
        }
    }
}

void ViewFactorMatrix::setFromCSR(size_t n_faces,
                                  std::vector<int64_t>&& row_ptrs,
                                  std::vector<int>&& col_indices,
                                  std::vector<double>&& values) {
    n_rows_ = n_faces;
    n_cols_ = n_faces;
    row_ptrs_ = std::move(row_ptrs);
    col_indices_ = std::move(col_indices);
    values_ = std::move(values);
}

double ViewFactorMatrix::get(int row, int col) const {
    if (row < 0 || row >= static_cast<int>(n_rows_)) return 0.0;

    int64_t start = row_ptrs_[row];
    int64_t end = row_ptrs_[row + 1];

    // Binary search for column
    auto it = std::lower_bound(col_indices_.begin() + start,
                               col_indices_.begin() + end, col);
    if (it != col_indices_.begin() + end && *it == col) {
        return values_[it - col_indices_.begin()];
    }
    return 0.0;
}

void ViewFactorMatrix::getRow(int row, std::vector<int>& cols, std::vector<double>& vals) const {
    cols.clear();
    vals.clear();

    if (row < 0 || row >= static_cast<int>(n_rows_)) return;

    int64_t start = row_ptrs_[row];
    int64_t end = row_ptrs_[row + 1];

    cols.reserve(end - start);
    vals.reserve(end - start);

    for (int64_t i = start; i < end; ++i) {
        cols.push_back(col_indices_[i]);
        vals.push_back(values_[i]);
    }
}

int ViewFactorMatrix::getRowNNZ(int row) const {
    if (row < 0 || row >= static_cast<int>(n_rows_)) return 0;
    return static_cast<int>(row_ptrs_[row + 1] - row_ptrs_[row]);
}

void ViewFactorMatrix::matvec(const std::vector<double>& x, std::vector<double>& y) const {
    y.assign(n_rows_, 0.0);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_rows_; ++i) {
        double sum = 0.0;
        int64_t start = row_ptrs_[i];
        int64_t end = row_ptrs_[i + 1];
        for (int64_t k = start; k < end; ++k) {
            sum += values_[k] * x[col_indices_[k]];
        }
        y[i] = sum;
    }
}

void ViewFactorMatrix::matvecTranspose(const std::vector<double>& x, std::vector<double>& y) const {
    y.assign(n_cols_, 0.0);

    // Serial loop, so the atomic update is not needed for correctness
    for (size_t i = 0; i < n_rows_; ++i) {
        int64_t start = row_ptrs_[i];
        int64_t end = row_ptrs_[i + 1];
        for (int64_t k = start; k < end; ++k) {
            #pragma omp atomic
            y[col_indices_[k]] += values_[k] * x[i];
        }
    }
}

std::vector<double> ViewFactorMatrix::rowSums() const {
    std::vector<double> sums(n_rows_, 0.0);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_rows_; ++i) {
        double sum = 0.0;
        int64_t start = row_ptrs_[i];
        int64_t end = row_ptrs_[i + 1];
        for (int64_t k = start; k < end; ++k) {
            sum += values_[k];
        }
        sums[i] = sum;
    }
    return sums;
}

void ViewFactorMatrix::clear() {
    values_.clear();
    col_indices_.clear();
    row_ptrs_.clear();
    n_rows_ = 0;
    n_cols_ = 0;
}

size_t ViewFactorMatrix::memoryUsage() const {
    return values_.size() * sizeof(double) +
           col_indices_.size() * sizeof(int) +
           row_ptrs_.size() * sizeof(int64_t);
}

// .vf file layout, host byte order: magic, version (uint32 each), n_rows,
// n_cols, nnz (uint64 each), n_rows + 1 row pointers (int32), nnz column
// indices (int32), nnz values (double).
// Magic number "VFFM" as a character constant (the bytes "MFFV" on a
// little-endian host)
static constexpr uint32_t SPARSE_VF_MAGIC = 0x5646464D;

// Versions 1 and 2 have the same layout. Version 1 files were written with an
// earlier near-field estimator, one-sided, whose entries for faces that share
// an edge or vertex are about 22% low. They are read with a notice, so that a
// large matrix need not be rebuilt but the difference is visible in the log.
static constexpr uint32_t SPARSE_VF_VERSION = 2;
static constexpr uint32_t SPARSE_VF_VERSION_MIN_SUPPORTED = 1;

bool ViewFactorMatrix::writeBinary(const std::string& filename) const {
    std::ofstream file(filename, std::ios::binary);
    if (!file) return false;

    file.write(reinterpret_cast<const char*>(&SPARSE_VF_MAGIC), sizeof(SPARSE_VF_MAGIC));
    file.write(reinterpret_cast<const char*>(&SPARSE_VF_VERSION), sizeof(SPARSE_VF_VERSION));

    // Write header
    uint64_t nrows = n_rows_;
    uint64_t ncols = n_cols_;
    uint64_t nnz = values_.size();

    file.write(reinterpret_cast<const char*>(&nrows), sizeof(uint64_t));
    file.write(reinterpret_cast<const char*>(&ncols), sizeof(uint64_t));
    file.write(reinterpret_cast<const char*>(&nnz), sizeof(uint64_t));

    // Row pointers are 32-bit in the file. A matrix with a pointer beyond that
    // range is not written, rather than truncated.
    {
        std::vector<int32_t> rp32(row_ptrs_.size());
        for (size_t i = 0; i < row_ptrs_.size(); ++i) {
            if (row_ptrs_[i] > static_cast<int64_t>(INT32_MAX)) {
                std::cerr << "ViewFactorMatrix::writeBinary: row pointer "
                          << row_ptrs_[i] << " exceeds INT32_MAX; this CSR ("
                          << values_.size() << " nnz) is too large for the int32 "
                          << ".vf format. Aborting write." << std::endl;
                return false;
            }
            rp32[i] = static_cast<int32_t>(row_ptrs_[i]);
        }
        file.write(reinterpret_cast<const char*>(rp32.data()),
                   rp32.size() * sizeof(int32_t));
    }

    // Write column indices
    file.write(reinterpret_cast<const char*>(col_indices_.data()),
               col_indices_.size() * sizeof(int));

    // Write values
    file.write(reinterpret_cast<const char*>(values_.data()),
               values_.size() * sizeof(double));

    return file.good();
}

bool ViewFactorMatrix::readBinary(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) return false;

    uint32_t magic, version;
    file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    file.read(reinterpret_cast<char*>(&version), sizeof(version));

    if (magic != SPARSE_VF_MAGIC) {
        std::cerr << "Invalid sparse view factor file format (magic: 0x"
                  << std::hex << magic << std::dec << ")" << std::endl;
        return false;
    }
    if (version < SPARSE_VF_VERSION_MIN_SUPPORTED || version > SPARSE_VF_VERSION) {
        std::cerr << "Unsupported sparse view factor file version: " << version
                  << " (this build reads " << SPARSE_VF_VERSION_MIN_SUPPORTED
                  << ".." << SPARSE_VF_VERSION << ")" << std::endl;
        return false;
    }
    // Read header
    uint64_t nrows, ncols, nnz;
    file.read(reinterpret_cast<char*>(&nrows), sizeof(uint64_t));
    file.read(reinterpret_cast<char*>(&ncols), sizeof(uint64_t));
    file.read(reinterpret_cast<char*>(&nnz), sizeof(uint64_t));

    if (version < SPARSE_VF_VERSION && nnz > 0) {
        // Same layout, older near-field estimator. An empty file (nnz == 0) has
        // no near-field entries and gets no notice. The PTM_HMATRIX_VF_REPLACE
        // route loads such a file as a placeholder.
        std::cout << "\n  *** LOADED A v" << version << " SPARSE VIEW-FACTOR FILE: "
                  << filename << "\n      Its near-field (M2) entries were built by the "
                     "one-sided estimator retired on\n      2026-08-23, which reads about "
                     "-22% low on edge/vertex-touching pairs and\n      -3.9% "
                     "mass-weighted over the near field. This run reproduces THAT physics,"
                  << "\n      not the current estimator's. Rebuild the matrix to get the "
                     "corrected near\n      field -- but check the size first: "
                     "forbids rebuilding a production\n      .vf by accident. ***\n"
                  << std::endl;
    }

    n_rows_ = nrows;
    n_cols_ = ncols;

    // Row pointers are 32-bit in the file and 64-bit in memory
    {
        std::vector<int32_t> rp32(nrows + 1);
        file.read(reinterpret_cast<char*>(rp32.data()),
                  rp32.size() * sizeof(int32_t));
        row_ptrs_.resize(nrows + 1);
        for (size_t i = 0; i < rp32.size(); ++i)
            row_ptrs_[i] = static_cast<int64_t>(rp32[i]);
    }

    // Read column indices
    col_indices_.resize(nnz);
    file.read(reinterpret_cast<char*>(col_indices_.data()),
              col_indices_.size() * sizeof(int));

    // Read values
    values_.resize(nnz);
    file.read(reinterpret_cast<char*>(values_.data()),
              values_.size() * sizeof(double));

    return file.good();
}

// ============================================================================
// ViewFactorCalculator Implementation
// ============================================================================

ViewFactorCalculator::ViewFactorCalculator(const std::shared_ptr<ptm::Mesh>& mesh,
                                           RTCDevice device,
                                           RTCScene scene,
                                           const RadiationConfig& config)
    : mesh_(mesh), device_(device), scene_(scene), config_(config) {
    if (config_.verbose) {
        std::cout << "ViewFactorCalculator initialized with visibility_threshold="
                  << config_.visibility_threshold << std::endl;
    }
    precomputeFaceData();
}

ViewFactorCalculator::~ViewFactorCalculator() {
    // The Embree device and scene belong to the caller
}

void ViewFactorCalculator::precomputeFaceData() {
    if (face_data_computed_) return;

    size_t n_faces = mesh_->faces.size();
    face_centers_.resize(n_faces);
    face_normals_.resize(n_faces);
    face_areas_.resize(n_faces);

    // Use the mesh's own centers and normals when present. MeshUtils orients
    // those normals outward, away from the body center.
    bool use_mesh_data = (mesh_->face_centers.size() == n_faces &&
                          mesh_->face_normals.size() == n_faces);

    if (use_mesh_data) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n_faces; ++i) {
            face_centers_[i] = mesh_->face_centers[i];
            face_normals_[i] = mesh_->face_normals[i];

            // Area from the vertices
            const auto& face = mesh_->faces[i];
            const auto& v0 = mesh_->vertices[face[0]];
            const auto& v1 = mesh_->vertices[face[1]];
            const auto& v2 = mesh_->vertices[face[2]];
            auto e1 = subtract(v1, v0);
            auto e2 = subtract(v2, v0);
            auto n = cross(e1, e2);
            face_areas_[i] = length(n) / 2.0;
        }

        if (config_.verbose) {
            std::cout << "Using pre-computed face data from mesh (outward-oriented normals)" << std::endl;
        }
    } else {
        // Centers, normals and areas from the vertices, normals turned outward
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n_faces; ++i) {
            const auto& face = mesh_->faces[i];
            const auto& v0 = mesh_->vertices[face[0]];
            const auto& v1 = mesh_->vertices[face[1]];
            const auto& v2 = mesh_->vertices[face[2]];

            face_centers_[i] = {{
                (v0[0] + v1[0] + v2[0]) / 3.0,
                (v0[1] + v1[1] + v2[1]) / 3.0,
                (v0[2] + v1[2] + v2[2]) / 3.0
            }};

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

            // Outward means n . c >= 0, with the body center at the origin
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

        if (config_.verbose) {
            std::cout << "Computed face data with outward-oriented normals" << std::endl;
        }
    }

    face_data_computed_ = true;

    // Candidate-search grid with cells of 10 sqrt(mean face area)
    double avg_area = 0.0;
    for (double a : face_areas_) avg_area += a;
    avg_area /= n_faces;
    double cell_hint = std::sqrt(avg_area) * 10.0;
    spatial_grid_.build(face_centers_, cell_hint);
    spatial_grid_built_ = true;

    // Octree for the cluster cull applied before partner ranking
    if (config_.use_cluster_cull) {
        cluster_tree_ = std::make_unique<ClusterTree>();
        cluster_tree_->build(face_centers_, face_normals_);
        if (config_.verbose) {
            std::cout << "Cluster cull tree: " << cluster_tree_->numLeaves()
                      << " leaves, ~"
                      << (cluster_tree_->memoryBytes() / (1024 * 1024))
                      << " MB" << std::endl;
        }
    }
}

double ViewFactorCalculator::computeFaceArea(int face_idx) {
    if (face_data_computed_) {
        return face_areas_[face_idx];
    }
    const auto& face = mesh_->faces[face_idx];
    const auto& v0 = mesh_->vertices[face[0]];
    const auto& v1 = mesh_->vertices[face[1]];
    const auto& v2 = mesh_->vertices[face[2]];
    auto e1 = subtract(v1, v0);
    auto e2 = subtract(v2, v0);
    return length(cross(e1, e2)) / 2.0;
}

ViewFactorMatrix ViewFactorCalculator::computeAll() {
    std::vector<int> all_faces(mesh_->faces.size());
    std::iota(all_faces.begin(), all_faces.end(), 0);
    return computeSubset(all_faces);
}

// Pair counts for the log, far pairs (centroid formula)
static std::atomic<int> g_angle_reject{0};
static std::atomic<int> g_vis_reject{0};
static std::atomic<int> g_accepted{0};
static std::atomic<bool> g_first_accept_printed{false};

// Pair counts for the log, near pairs (quadrature)
static std::atomic<int> g_subdiv_angle_reject{0};
static std::atomic<int> g_subdiv_vis_reject{0};
static std::atomic<int> g_subdiv_accepted{0};
static std::atomic<int> g_subdiv_weight_zero{0};

// Pairs taken as visible without a ray, because the segment left after both
// end margins was too short to trace. On a mesh with facets smaller than the
// margins this is every near pair, so the count is reported.
static std::atomic<long long> g_ray_autopass{0};

// The counts of near-field values limited to their physical bound are kept in
// nearfield_quadrature.h, which the H-matrix builder shares.

ViewFactorMatrix ViewFactorCalculator::computeSubset(const std::vector<int>& face_indices) {
    size_t n_subset = face_indices.size();
    size_t n_total = mesh_->faces.size();

    if (config_.verbose) {
        std::cout << "Computing view factors for " << n_subset << " faces..." << std::endl;
    }

    // Search radius: the larger of search_radius_factor sqrt(mean face area)
    // and the diagonal of the bounding box of the face centers in face_indices,
    // so that a face can reach the opposite wall of a crater
    double avg_area = 0.0;
    for (int idx : face_indices) {
        avg_area += face_areas_[idx];
    }
    avg_area /= n_subset;
    double face_based_radius = config_.search_radius_factor * std::sqrt(avg_area);

    double min_x = std::numeric_limits<double>::max();
    double max_x = std::numeric_limits<double>::lowest();
    double min_y = std::numeric_limits<double>::max();
    double max_y = std::numeric_limits<double>::lowest();
    double min_z = std::numeric_limits<double>::max();
    double max_z = std::numeric_limits<double>::lowest();

    for (int idx : face_indices) {
        const auto& c = face_centers_[idx];
        min_x = std::min(min_x, c[0]); max_x = std::max(max_x, c[0]);
        min_y = std::min(min_y, c[1]); max_y = std::max(max_y, c[1]);
        min_z = std::min(min_z, c[2]); max_z = std::max(max_z, c[2]);
    }

    double extent_x = max_x - min_x;
    double extent_y = max_y - min_y;
    double extent_z = max_z - min_z;
    double mesh_extent = std::sqrt(extent_x * extent_x + extent_y * extent_y + extent_z * extent_z);
    double extent_based_radius = mesh_extent;  // full diagonal

    double search_radius = std::max(face_based_radius, extent_based_radius);

    if (config_.verbose) {
        std::cout << "Search radius: " << search_radius << " m "
                  << "(face-based: " << face_based_radius << ", extent-based: " << extent_based_radius << ")"
                  << std::endl;
    }

    // Triplets are collected per thread and merged after the loop
    std::vector<std::vector<int>> local_rows(omp_get_max_threads());
    std::vector<std::vector<int>> local_cols(omp_get_max_threads());
    std::vector<std::vector<double>> local_vals(omp_get_max_threads());

    // Memory budget of the adaptive selection, in entries
    size_t memory_budget = 0;
    size_t max_total_entries = 0;
    if (config_.adaptive_neighbors) {
        memory_budget = computeMemoryBudget(n_total);
        max_total_entries = memory_budget / 12;  // 12 bytes per entry (double + int)
        std::cout << "  Using adaptive neighbor selection:" << std::endl;
        std::cout << "    Target captured energy: " << (config_.captured_energy_target * 100) << "%" << std::endl;
        std::cout << "    Min neighbors/face: " << config_.min_neighbors << std::endl;
        std::cout << "    Max neighbors/face: " << config_.max_neighbors << std::endl;

        // The cluster cull acts only in the adaptive selection. It is printed
        // once per process, however many matrices are built.
        static std::atomic<bool> cluster_cull_warned{false};
        if (cluster_tree_ && !cluster_cull_warned.exchange(true)) {
            std::cerr << "\n*** WARNING: APPROXIMATE CLUSTER CULL (radiation.use_cluster_cull: true).\n"
                         "*** Candidate pairs are dropped on the mean normals of octree leaves, not of\n"
                         "*** the faces themselves. On rough terrain this drops pairs of faces that see\n"
                         "*** each other, and shadowed faces then receive too little radiation. The\n"
                         "*** default is off.\n" << std::endl;
        }
    }

    // Selection statistics for the log
    std::atomic<size_t> global_entry_count{0};
    std::atomic<size_t> total_neighbors{0};
    std::atomic<size_t> faces_at_min{0};
    std::atomic<size_t> faces_at_max{0};
    std::atomic<size_t> faces_at_target{0};

    // Choose the packet width before the parallel region
    if (config_.adaptive_neighbors) {
        initializeSIMDVisibility();
        std::cout << std::flush;
    }

    auto start_time = std::chrono::high_resolution_clock::now();

    // Progress bar, shown in every run. It is updated every n/1000 faces, and
    // at least every 1000 faces.
    std::atomic<size_t> progress_counter{0};
    const size_t progress_interval = std::min(
        std::max(n_subset / 1000, static_cast<size_t>(1)),
        static_cast<size_t>(1000)
    );
    thermal::ProgressBar progress_bar(static_cast<int>(n_subset), "View factor computation: ", 50, true);
    progress_bar.update(0);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        local_rows[tid].reserve(n_subset * 50 / omp_get_max_threads());
        local_cols[tid].reserve(n_subset * 50 / omp_get_max_threads());
        local_vals[tid].reserve(n_subset * 50 / omp_get_max_threads());

        // Candidate list reused for every face of this thread
        std::vector<int> candidates;
        candidates.reserve(10000);

        #pragma omp for schedule(dynamic, 16)
        for (size_t i = 0; i < n_subset; ++i) {
            int face_i = face_indices[i];

            findNeighbors(face_i, search_radius, candidates);

            // Adaptive selection keeps the pair geometry for the evaluation
            if (config_.adaptive_neighbors) {
                auto neighbors_with_geom = selectNeighborsAdaptive(face_i, candidates,
                                                                    global_entry_count,
                                                                    max_total_entries);

                size_t n_neighbors = neighbors_with_geom.size();
                total_neighbors.fetch_add(n_neighbors, std::memory_order_relaxed);

                if (n_neighbors == static_cast<size_t>(config_.min_neighbors)) {
                    faces_at_min.fetch_add(1, std::memory_order_relaxed);
                } else if (n_neighbors == static_cast<size_t>(config_.max_neighbors)) {
                    faces_at_max.fetch_add(1, std::memory_order_relaxed);
                } else {
                    faces_at_target.fetch_add(1, std::memory_order_relaxed);
                }

                auto view_factors = computeViewFactorsBatched(face_i, neighbors_with_geom);

                for (const auto& [face_j, F_ij] : view_factors) {
                    local_rows[tid].push_back(face_i);
                    local_cols[tid].push_back(face_j);
                    local_vals[tid].push_back(F_ij);
                }
            } else {
                // Fixed selection, each pair evaluated by computeAdaptive()
                auto neighbors = selectNeighborsFixed(face_i, candidates);

                size_t n_neighbors = neighbors.size();
                total_neighbors.fetch_add(n_neighbors, std::memory_order_relaxed);

                if (n_neighbors == static_cast<size_t>(config_.min_neighbors)) {
                    faces_at_min.fetch_add(1, std::memory_order_relaxed);
                } else if (n_neighbors == static_cast<size_t>(config_.max_neighbors)) {
                    faces_at_max.fetch_add(1, std::memory_order_relaxed);
                } else {
                    faces_at_target.fetch_add(1, std::memory_order_relaxed);
                }

                for (int face_j : neighbors) {
                    double F_ij = computeAdaptive(face_i, face_j);

                    // The storage threshold is applied to the pair, not to
                    // one direction (keepPairEntryF())
                    if (radiation::keepPairEntryF(F_ij, face_areas_[face_i],
                                                  face_areas_[face_j],
                                                  config_.visibility_threshold)) {
                        local_rows[tid].push_back(face_i);
                        local_cols[tid].push_back(face_j);
                        local_vals[tid].push_back(F_ij);
                    }
                }
            }

            // Whichever thread reaches a multiple of the interval draws the bar
            size_t current = ++progress_counter;
            if (current % progress_interval == 0) {
                #pragma omp critical(progress_update)
                {
                    progress_bar.update(static_cast<int>(current));
                }
            }
        }
    }

    progress_bar.finish();

    auto end_time = std::chrono::high_resolution_clock::now();
    double elapsed_sec = std::chrono::duration<double>(end_time - start_time).count();
    std::cout << std::endl << "  View factor computation time: " << std::fixed << std::setprecision(1)
              << elapsed_sec << " seconds" << std::endl;

    if (config_.adaptive_neighbors) {
        double avg_neighbors = static_cast<double>(total_neighbors.load()) / n_subset;
        std::cout << std::endl << "  Adaptive neighbor selection complete:" << std::endl;
        std::cout << "    Average neighbors/face: " << std::fixed << std::setprecision(1)
                  << avg_neighbors << std::endl;
        std::cout << "    Faces at minimum (" << config_.min_neighbors << "): "
                  << faces_at_min.load() << std::endl;
        std::cout << "    Faces at target energy: " << faces_at_target.load() << std::endl;
        std::cout << "    Faces at maximum (" << config_.max_neighbors << "): "
                  << faces_at_max.load() << std::endl;
        std::cout << "    Total neighbor selections: " << global_entry_count.load() << std::endl;

        size_t actual_entries = global_entry_count.load();
        size_t max_possible = n_subset * static_cast<size_t>(config_.max_neighbors);
        double savings_pct = 100.0 * (1.0 - static_cast<double>(actual_entries) / max_possible);
        std::cout << "    Memory savings vs fixed max: " << std::fixed << std::setprecision(1)
                  << savings_pct << "%" << std::endl;

        // The memory budget is shared by all faces. Once it is reached, every
        // face selected afterwards keeps fewer partners than its selection asked
        // for, in thread-scheduling order. The matrix is then incomplete, so the
        // run stops. This is the only size limit of the sparse method, and the
        // method is not switched to make a mesh fit.
        if (actual_entries >= max_total_entries) {
            std::cerr << "\nFATAL: the sparse view-factor build reached its memory budget ("
                      << max_total_entries << " entries, half of the memory available when it "
                         "started, less overhead) on " << n_subset << " faces. Faces selected "
                         "after that point lost partners, so the matrix is incomplete and is not "
                         "used.\n  Remedy: run with more free memory, or load a precomputed "
                         "matrix through radiation.view_factor_file (for large meshes, the offline "
                         "pipeline of docs/radiation-exchange.md section 4.7)." << std::endl;
            std::exit(3);
        }
    }

    if (config_.verbose) {
        std::cout << "View factor computation complete." << std::endl;
    }

    std::vector<int> all_rows, all_cols;
    std::vector<double> all_vals;

    size_t total_nnz = 0;
    for (int t = 0; t < omp_get_max_threads(); ++t) {
        total_nnz += local_rows[t].size();
    }
    all_rows.reserve(total_nnz);
    all_cols.reserve(total_nnz);
    all_vals.reserve(total_nnz);

    for (int t = 0; t < omp_get_max_threads(); ++t) {
        all_rows.insert(all_rows.end(), local_rows[t].begin(), local_rows[t].end());
        all_cols.insert(all_cols.end(), local_cols[t].begin(), local_cols[t].end());
        all_vals.insert(all_vals.end(), local_vals[t].begin(), local_vals[t].end());
    }

    ViewFactorMatrix F;
    F.buildFromTriplets(n_total, all_rows, all_cols, all_vals);

    reportNearFieldBoundClamps();
    radiation::reportVisibilityUnresolvable("sparse builder");

    // Occlusion summary, printed in every run. A ray traced in the wrong frame,
    // or one whose margins cover the whole segment, finds every pair visible,
    // and this count is the only sign of it in the log. On concave terrain a
    // count of zero indicates such a defect.
    {
        const long long far_rej = g_vis_reject.load();
        const long long near_rej = g_subdiv_vis_reject.load();
        const long long far_ok = g_accepted.load();
        const long long near_ok = g_subdiv_accepted.load();
        const long long tried = far_rej + near_rej + far_ok + near_ok;
        const long long autopass = g_ray_autopass.load();
        std::cout << "  Occlusion: " << (far_rej + near_rej) << " of " << tried
                  << " candidate pairs rejected as blocked ("
                  << far_rej << " far, " << near_rej << " near); "
                  << autopass << " never traced (segment shorter than the margins)";
        if (tried > 0 && far_rej + near_rej == 0) {
            std::cout << "\n             WARNING: NOTHING was occluded. On concave terrain "
                         "that is a defect, not a clean result.";
        }
        std::cout << std::endl;

        // Reset in every run, so the next build reports its own counts
        g_angle_reject = 0;
        g_vis_reject = 0;
        g_accepted = 0;
        g_first_accept_printed = false;
        g_subdiv_weight_zero = 0;
        g_subdiv_vis_reject = 0;
        g_subdiv_accepted = 0;
        g_ray_autopass = 0;
    }

    if (config_.verbose) {
        std::cout << "View factor matrix: " << F.numRows() << " x " << F.numCols()
                  << ", " << F.numNonZeros() << " non-zeros ("
                  << (100.0 * F.numNonZeros()) / (F.numRows() * F.numCols())
                  << "% dense)" << std::endl;
        std::cout << "Memory usage: " << F.memoryUsage() / (1024.0 * 1024.0)
                  << " MB" << std::endl;

        std::cout << "View factor rejection statistics (centroid method):" << std::endl;
        std::cout << "  Rejected by angle check: " << g_angle_reject.load() << std::endl;
        std::cout << "  Rejected by visibility: " << g_vis_reject.load() << std::endl;
        std::cout << "  Accepted: " << g_accepted.load() << std::endl;

        std::cout << "View factor rejection statistics (subdivision method):" << std::endl;
        std::cout << "  Rejected (weight_sum=0, all angles bad): " << g_subdiv_weight_zero.load() << std::endl;
        std::cout << "  Rejected by visibility: " << g_subdiv_vis_reject.load() << std::endl;
        std::cout << "  Accepted: " << g_subdiv_accepted.load() << std::endl;

        // Row-sum statistics over rows with at least one entry
        auto row_sums = F.rowSums();
        double min_sum = 1e9, max_sum = 0.0, sum_total = 0.0;
        int zero_rows = 0;
        for (size_t i = 0; i < row_sums.size(); ++i) {
            if (row_sums[i] > 0) {
                min_sum = std::min(min_sum, row_sums[i]);
                max_sum = std::max(max_sum, row_sums[i]);
                sum_total += row_sums[i];
            } else {
                zero_rows++;
            }
        }
        size_t nonzero_rows = row_sums.size() - zero_rows;
        double mean_sum = (nonzero_rows > 0) ? sum_total / nonzero_rows : 0.0;
        std::cout << "Row sum statistics (terrain view factors):" << std::endl;
        std::cout << "  Zero rows (no view factors): " << zero_rows << std::endl;
        std::cout << "  Non-zero rows: " << nonzero_rows << std::endl;
        std::cout << "  Row sum range: [" << min_sum << ", " << max_sum << "]" << std::endl;
        std::cout << "  Mean row sum: " << mean_sum << std::endl;

        // Largest row-sum ratio between faces up to 5 indices apart, among the
        // first 5000 faces. Index neighbors are usually spatial neighbors, and a
        // large ratio between them shows as speckle in the indirect flux.
        double max_neighbor_variation = 0.0;
        int high_var_face = -1;
        for (size_t i = 0; i < n_total && i < 5000; ++i) {
            if (row_sums[i] == 0) continue;
            for (int offset = 1; offset <= 5; ++offset) {
                if (i + offset < n_total && row_sums[i + offset] > 0) {
                    double ratio = row_sums[i] / row_sums[i + offset];
                    if (ratio < 1.0) ratio = 1.0 / ratio;
                    if (ratio > max_neighbor_variation) {
                        max_neighbor_variation = ratio;
                        high_var_face = static_cast<int>(i);
                    }
                }
            }
        }
        if (high_var_face >= 0) {
            std::cout << "  Max neighbor row sum ratio: " << max_neighbor_variation
                      << " at face " << high_var_face << std::endl;
            std::cout << "    Face " << high_var_face << " row sum: " << row_sums[high_var_face] << std::endl;
            for (int offset = 1; offset <= 3 && high_var_face + offset < static_cast<int>(n_total); ++offset) {
                std::cout << "    Face " << (high_var_face + offset) << " row sum: "
                          << row_sums[high_var_face + offset] << std::endl;
            }
        }
    }

    return F;
}

double ViewFactorCalculator::computePair(int face_i, int face_j) {
    return computeAdaptive(face_i, face_j);
}

double ViewFactorCalculator::computeSkyViewFactor(int face_idx) {
    // Faces beyond search_radius_factor sqrt(mean area) are not counted, so
    // for a distant horizon this overstates the sky view factor
    double terrain_sum = 0.0;

    double avg_area = 0.0;
    for (double a : face_areas_) avg_area += a;
    avg_area /= face_areas_.size();
    double search_radius = config_.search_radius_factor * std::sqrt(avg_area);

    auto neighbors = findNeighbors(face_idx, search_radius);

    for (int j : neighbors) {
        if (j == face_idx) continue;
        terrain_sum += computeAdaptive(face_idx, j);
    }

    return std::max(0.0, 1.0 - terrain_sum);
}

double ViewFactorCalculator::computeCentroid(int face_i, int face_j) {
    // Far pair, centroid formula F_ij = A_j cos_i cos_j / (pi r^2), with r the
    // distance between face centers and normals pointing outward

    const auto& c_i = face_centers_[face_i];
    const auto& c_j = face_centers_[face_j];
    const auto& n_i = face_normals_[face_i];
    const auto& n_j = face_normals_[face_j];
    double A_j = face_areas_[face_j];

    // Vector from center i to center j
    auto r_vec = subtract(c_j, c_i);
    double r2 = dot(r_vec, r_vec);
    if (r2 < 1e-20) return 0.0;

    double r = std::sqrt(r2);
    std::array<double, 3> r_hat = {{r_vec[0] / r, r_vec[1] / r, r_vec[2] / r}};

    double dot_i = dot(n_i, r_hat);
    double dot_j = dot(n_j, r_hat);

    // Both faces must face each other: cos_i = n_i . r_hat > 0 and
    // cos_j = -n_j . r_hat > 0
    double cos_i = dot_i;
    double cos_j = -dot_j;

    // Grazing and back-facing pairs contribute zero (kGrazingCosCut, shared
    // with the near-field kernel and the H-matrix builder)
    if (cos_i < kGrazingCosCut || cos_j < kGrazingCosCut) {
        g_angle_reject++;
        return 0.0;
    }

    // Occlusion ray from the lower face index to the higher. Embree traverses in
    // float32 and can answer differently from the two ends of one segment, so a
    // fixed order keeps F_ij and F_ji both zero or both nonzero.
    if (!isVisible(std::min(face_i, face_j), std::max(face_i, face_j))) {
        g_vis_reject++;
        return 0.0;
    }

    double F_ij = (A_j / M_PI) * (cos_i * cos_j) / r2;

    g_accepted++;

    return std::max(0.0, F_ij);
}

double ViewFactorCalculator::computeSubdivision(int face_i, int face_j, int order) {
    // Near pair: symmetric quadrature over both faces (nearFieldPairIntegral(),
    // shared with the H-matrix builder). Occlusion is one ray between the face
    // centers, so a partly occluded near pair counts as fully visible or fully
    // hidden.

    // The lower face index is always the outer loop of the quadrature, so both
    // directions sum in the same order and give the same g before the division
    // by the area of face_i
    const int fa = std::min(face_i, face_j);
    const int fb = std::max(face_i, face_j);

    // The occlusion ray also runs from the lower index (see computeCentroid())
    if (!isVisible(fa, fb)) {
        g_subdiv_vis_reject++;
        return 0.0;
    }

    const auto& tri_a = mesh_->faces[fa];
    const auto& tri_b = mesh_->faces[fb];

    // g = A_i F_ij = A_j F_ji [m^2], the same value for both directions
    int n_valid = 0;
    const double g = nearFieldPairIntegral(
        mesh_->vertices[tri_a[0]], mesh_->vertices[tri_a[1]], mesh_->vertices[tri_a[2]],
        mesh_->vertices[tri_b[0]], mesh_->vertices[tri_b[1]], mesh_->vertices[tri_b[2]],
        face_normals_[fa], face_normals_[fb],
        face_areas_[fa], face_areas_[fb], order, &n_valid);

    if (n_valid == 0) {
        g_subdiv_weight_zero++;
        return 0.0;
    }

    if (g > 0.0) {
        g_subdiv_accepted++;
    }
    return std::max(0.0, g / face_areas_[face_i]);
}

void ViewFactorCalculator::reportNearFieldBoundClamps() {
    radiation::reportNearFieldBoundClamps("sparse builder",
                                          config_.nearfield_quadrature_order);
}

double ViewFactorCalculator::computeAdaptive(int face_i, int face_j) {
    // Near/far choice by isNearFieldPair(), the rule the H-matrix builder uses

    const auto& c_i = face_centers_[face_i];
    const auto& c_j = face_centers_[face_j];

    auto r_vec = subtract(c_j, c_i);
    double r = std::sqrt(dot(r_vec, r_vec));

    if (isNearFieldPair(r, face_areas_[face_i], face_areas_[face_j],
                        config_.nearfield_window_factor)) {
        return computeSubdivision(face_i, face_j, config_.nearfield_quadrature_order);
    }
    return computeCentroid(face_i, face_j);
}

double ViewFactorCalculator::computeWithPrecomputed(int face_i, int face_j,
                                                     const PrecomputedGeometry& geom) {
    // Far pairs reuse the distance and cosines from partner selection. Near
    // pairs need the sample points, so they go to computeSubdivision().
    if (isNearFieldPair(geom.r, face_areas_[face_i], face_areas_[face_j],
                        config_.nearfield_window_factor)) {
        return computeSubdivision(face_i, face_j, config_.nearfield_quadrature_order);
    }

    // Centroid formula, as in computeCentroid()
    double cos_i = geom.dot_ni_rhat;
    double cos_j = -geom.dot_nj_rhat;

    if (cos_i < kGrazingCosCut || cos_j < kGrazingCosCut) {
        return 0.0;
    }

    if (!isVisible(std::min(face_i, face_j), std::max(face_i, face_j))) {
        return 0.0;
    }

    double A_j = face_areas_[face_j];
    double F_ij = (A_j / M_PI) * (cos_i * cos_j) / geom.r2;

    return std::max(0.0, F_ij);
}

std::vector<std::pair<int, double>> ViewFactorCalculator::computeViewFactorsBatched(
    int face_i,
    const std::vector<NeighborData>& neighbors) {

    std::vector<std::pair<int, double>> results;
    if (neighbors.empty()) return results;

    results.reserve(neighbors.size());

    // Split the partners into far pairs (centroid formula, rays in packets)
    // and near pairs (quadrature, one ray each) by isNearFieldPair()
    struct FarNeighbor {
        int idx;              // index in neighbors
        int face_j;
        double cos_i;
        double cos_j;
        double r2;
        double A_j;
    };
    std::vector<FarNeighbor> far_neighbors;
    std::vector<size_t> near_neighbor_indices;

    far_neighbors.reserve(neighbors.size());
    near_neighbor_indices.reserve(neighbors.size() / 10);

    for (size_t idx = 0; idx < neighbors.size(); ++idx) {
        const auto& nd = neighbors[idx];
        int face_j = nd.neighbor_idx;

        if (isNearFieldPair(nd.geom.r, face_areas_[face_i], face_areas_[face_j],
                            config_.nearfield_window_factor)) {
            near_neighbor_indices.push_back(idx);
        } else {
            double cos_i = nd.geom.dot_ni_rhat;
            double cos_j = -nd.geom.dot_nj_rhat;

            // Grazing and back-facing pairs contribute zero
            if (cos_i >= kGrazingCosCut && cos_j >= kGrazingCosCut) {
                far_neighbors.push_back({
                    static_cast<int>(idx), face_j,
                    cos_i, cos_j, nd.geom.r2, face_areas_[face_j]
                });
            }
        }
    }

    if (!far_neighbors.empty()) {
        std::vector<RayCandidate> rays;
        rays.reserve(far_neighbors.size());

        for (const auto& fn : far_neighbors) {
            // Ray from the lower face index (see computeCentroid())
            const int fa = std::min(face_i, fn.face_j);
            const int fb = std::max(face_i, fn.face_j);
            RayCandidate ray = prepareRay(face_centers_[fa], face_centers_[fb],
                                          face_areas_[fa], face_areas_[fb], fn.idx,
                                          scene_origin_shift_);
            rays.push_back(ray);
        }

        std::vector<bool> visible;
        batchedVisibilityTest(scene_, rays, visible);

        for (size_t r = 0; r < far_neighbors.size(); ++r) {
            // tfar < 0: segment too short to trace, taken as visible
            const bool auto_pass = (rays[r].tfar < 0.0f);
            bool is_visible = auto_pass ? true : visible[r];
            if (auto_pass) g_ray_autopass++;
            else if (!is_visible) g_vis_reject++;
            else g_accepted++;

            if (is_visible) {
                const auto& fn = far_neighbors[r];
                double F_ij = (fn.A_j / M_PI) * (fn.cos_i * fn.cos_j) / fn.r2;
                if (radiation::keepPairEntryF(F_ij, face_areas_[face_i],
                                              face_areas_[fn.face_j],
                                              config_.visibility_threshold)) {
                    results.push_back({fn.face_j, F_ij});
                }
            }
        }
    }

    // Near pairs, one occlusion ray each
    for (size_t idx : near_neighbor_indices) {
        const auto& nd = neighbors[idx];
        double F_ij = computeSubdivision(face_i, nd.neighbor_idx, config_.nearfield_quadrature_order);
        if (radiation::keepPairEntryF(F_ij, face_areas_[face_i],
                                      face_areas_[nd.neighbor_idx],
                                      config_.visibility_threshold)) {
            results.push_back({nd.neighbor_idx, F_ij});
        }
    }

    return results;
}

bool ViewFactorCalculator::isVisible(int face_a, int face_b) {
    // Segment by visibilityRay(), shared with the H-matrix builder. The end
    // margins scale with the face sizes. A gap below the float32 resolution of
    // the scene coordinates is taken as visible without a ray.
    const radiation::VisibilitySegment seg = radiation::visibilityRay(
        face_centers_[face_a], face_centers_[face_b],
        face_areas_[face_a], face_areas_[face_b], scene_origin_shift_);

    if (seg.unresolvable) radiation::noteVisibilityUnresolvable();
    if (seg.auto_visible || seg.tfar <= 0.0) { g_ray_autopass++; return true; }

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

std::vector<int> ViewFactorCalculator::findNeighbors(int face_idx, double radius) {
    std::vector<int> result;
    findNeighbors(face_idx, radius, result);
    return result;
}

void ViewFactorCalculator::findNeighbors(int face_idx, double radius, std::vector<int>& result) {
    result.clear();  // Clear but keep capacity

    if (!spatial_grid_built_) {
        // No grid: test every face center against the radius
        const auto& c = face_centers_[face_idx];
        double r2 = radius * radius;

        for (size_t j = 0; j < face_centers_.size(); ++j) {
            auto d = subtract(face_centers_[j], c);
            if (dot(d, d) <= r2) {
                result.push_back(static_cast<int>(j));
            }
        }
        return;
    }

    spatial_grid_.query(face_centers_[face_idx], radius, result);
}

std::array<double, 3> ViewFactorCalculator::subtract(const std::array<double, 3>& a,
                                                      const std::array<double, 3>& b) {
    return {{a[0] - b[0], a[1] - b[1], a[2] - b[2]}};
}

std::array<double, 3> ViewFactorCalculator::cross(const std::array<double, 3>& a,
                                                   const std::array<double, 3>& b) {
    return {{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    }};
}

double ViewFactorCalculator::dot(const std::array<double, 3>& a,
                                  const std::array<double, 3>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double ViewFactorCalculator::length(const std::array<double, 3>& v) {
    return std::sqrt(dot(v, v));
}

std::array<double, 3> ViewFactorCalculator::normalize(const std::array<double, 3>& v) {
    double len = length(v);
    if (len < 1e-20) return {{0.0, 0.0, 1.0}};
    return {{v[0] / len, v[1] / len, v[2] / len}};
}

// ============================================================================
// SpatialGrid Implementation
// ============================================================================

void ViewFactorCalculator::SpatialGrid::build(
    const std::vector<std::array<double, 3>>& centers, double cell_size_hint) {

    if (centers.empty()) return;

    min_bound = centers[0];
    max_bound = centers[0];

    for (const auto& c : centers) {
        for (int d = 0; d < 3; ++d) {
            min_bound[d] = std::min(min_bound[d], c[d]);
            max_bound[d] = std::max(max_bound[d], c[d]);
        }
    }

    // Pad each side by 1% of the extent plus one cell
    for (int d = 0; d < 3; ++d) {
        double margin = (max_bound[d] - min_bound[d]) * 0.01 + cell_size_hint;
        min_bound[d] -= margin;
        max_bound[d] += margin;
    }

    for (int d = 0; d < 3; ++d) {
        double extent = max_bound[d] - min_bound[d];
        grid_dims[d] = std::max(1, static_cast<int>(extent / cell_size_hint) + 1);
        cell_size[d] = extent / grid_dims[d];
    }

    int total_cells = grid_dims[0] * grid_dims[1] * grid_dims[2];
    cells.resize(total_cells);

    for (size_t i = 0; i < centers.size(); ++i) {
        int cell_idx = getCellIndex(centers[i]);
        if (cell_idx >= 0 && cell_idx < total_cells) {
            cells[cell_idx].push_back(static_cast<int>(i));
        }
    }
}

std::vector<int> ViewFactorCalculator::SpatialGrid::query(
    const std::array<double, 3>& center, double radius) const {

    std::vector<int> result;
    query(center, radius, result);
    return result;
}

// Every face in the cells that overlap the cube of half-width radius. No
// distance test is applied, by this function or by its callers.
void ViewFactorCalculator::SpatialGrid::query(
    const std::array<double, 3>& center, double radius, std::vector<int>& result) const {

    result.clear();  // Clear but keep capacity

    std::array<int, 3> min_cell, max_cell;
    for (int d = 0; d < 3; ++d) {
        min_cell[d] = std::max(0, static_cast<int>((center[d] - radius - min_bound[d]) / cell_size[d]));
        max_cell[d] = std::min(grid_dims[d] - 1,
                               static_cast<int>((center[d] + radius - min_bound[d]) / cell_size[d]));
    }

    for (int iz = min_cell[2]; iz <= max_cell[2]; ++iz) {
        for (int iy = min_cell[1]; iy <= max_cell[1]; ++iy) {
            for (int ix = min_cell[0]; ix <= max_cell[0]; ++ix) {
                int cell_idx = ix + iy * grid_dims[0] + iz * grid_dims[0] * grid_dims[1];
                result.insert(result.end(), cells[cell_idx].begin(), cells[cell_idx].end());
            }
        }
    }
}

int ViewFactorCalculator::SpatialGrid::getCellIndex(const std::array<double, 3>& point) const {
    int ix = static_cast<int>((point[0] - min_bound[0]) / cell_size[0]);
    int iy = static_cast<int>((point[1] - min_bound[1]) / cell_size[1]);
    int iz = static_cast<int>((point[2] - min_bound[2]) / cell_size[2]);

    ix = std::max(0, std::min(ix, grid_dims[0] - 1));
    iy = std::max(0, std::min(iy, grid_dims[1] - 1));
    iz = std::max(0, std::min(iz, grid_dims[2] - 1));

    return ix + iy * grid_dims[0] + iz * grid_dims[0] * grid_dims[1];
}

// ============================================================================
// Partner selection
// ============================================================================

size_t ViewFactorCalculator::computeMemoryBudget(size_t n_faces) const {
    size_t available = getAvailableMemory();
    size_t total = getTotalMemory();

    // If the query fails, assume 8 GB available
    if (available == 0) {
        std::cout << "  Warning: Could not query available memory, using conservative estimate" << std::endl;
        available = 8ULL * 1024 * 1024 * 1024;
    }

    // Use half of the available memory
    size_t budget = available / 2;

    // Less an estimated overhead per face
    size_t embree_bvh = n_faces * 80;      // Embree BVH, about 80 bytes per face
    size_t working_arrays = n_faces * 100;  // per-thread buffers
    size_t overhead = embree_bvh + working_arrays;

    if (budget <= overhead) {
        std::cerr << "  Warning: Very low available memory" << std::endl;
        // Fall back to 50 entries per face
        return n_faces * 50 * 12;
    }

    size_t sparse_budget = budget - overhead;

    std::cout << "  Memory budget for sparse view factors:" << std::endl;
    std::cout << "    Available RAM: " << available / (1024ULL * 1024 * 1024) << " GB" << std::endl;
    std::cout << "    Total RAM: " << total / (1024ULL * 1024 * 1024) << " GB" << std::endl;
    std::cout << "    Budget (50% of available): " << budget / (1024ULL * 1024 * 1024) << " GB" << std::endl;
    std::cout << "    After overhead: " << sparse_budget / (1024ULL * 1024 * 1024) << " GB" << std::endl;
    std::cout << "    Max sparse entries: " << sparse_budget / 12 << std::endl;

    return sparse_budget;
}

std::vector<NeighborData> ViewFactorCalculator::selectNeighborsAdaptive(
    int face_i,
    const std::vector<int>& candidates,
    std::atomic<size_t>& global_entry_count,
    size_t max_total_entries) const {

    if (candidates.empty()) return {};

    // Ranking weight and pair geometry of each candidate. The signed dot
    // products are kept for the view-factor evaluation.
    struct CandidateData {
        int j;
        double r;
        double r2;
        double dot_ni_rhat;
        double dot_nj_rhat;
        double potential;    // A_j cos_i cos_j / r^2
    };
    std::vector<CandidateData> candidate_data;
    candidate_data.reserve(candidates.size());

    const auto& c_i = face_centers_[face_i];
    const auto& n_i = face_normals_[face_i];

    // Cluster cull (use_cluster_cull): one test of the average centers and
    // normals of the two octree leaves per candidate. No effect without a tree.
    const ClusterTree* cluster = cluster_tree_.get();
    const int src_leaf = (cluster != nullptr) ? cluster->leafId(face_i) : -1;

    double total_potential = 0.0;

    for (int j : candidates) {
        if (j == face_i) continue;  // Skip self

        // A culled candidate is also left out of the ranking sum
        if (cluster != nullptr && src_leaf >= 0) {
            int j_leaf = cluster->leafId(j);
            if (j_leaf >= 0 && j_leaf != src_leaf &&
                !cluster->canLeavesSeeEachOther(src_leaf, j_leaf)) {
                continue;
            }
        }

        const auto& c_j = face_centers_[j];
        const auto& n_j = face_normals_[j];
        double A_j = face_areas_[j];

        auto r_vec = subtract(c_j, c_i);
        double r2 = dot(r_vec, r_vec);
        if (r2 < 1e-20) continue;

        double r = std::sqrt(r2);
        std::array<double, 3> r_hat = {{r_vec[0]/r, r_vec[1]/r, r_vec[2]/r}};

        double dot_ni = dot(n_i, r_hat);
        double dot_nj = dot(n_j, r_hat);

        // Back-facing pairs are dropped: face i must face j (n_i . r_hat > 0)
        // and face j must face i (n_j . r_hat < 0), with r_hat from i to j
        if (dot_ni <= 0.0 || dot_nj >= 0.0) continue;

        // Ranking weight, pi F_ij of the centroid formula. The target is a
        // fraction of its sum over all front-facing candidates, before occlusion.
        double potential = A_j * dot_ni * (-dot_nj) / r2;
        total_potential += potential;

        candidate_data.push_back({j, r, r2, dot_ni, dot_nj, potential});
    }

    if (candidate_data.empty()) return {};

    // Only the strongest max_neighbors candidates need to be in order
    auto cmp = [](const CandidateData& a, const CandidateData& b) {
        return a.potential > b.potential;  // strongest first
    };

    size_t max_needed = std::min(candidate_data.size(),
                                  static_cast<size_t>(config_.max_neighbors));

    if (max_needed < candidate_data.size()) {
        std::nth_element(candidate_data.begin(),
                         candidate_data.begin() + max_needed,
                         candidate_data.end(),
                         cmp);

        std::sort(candidate_data.begin(),
                  candidate_data.begin() + max_needed,
                  cmp);
    } else {
        std::sort(candidate_data.begin(), candidate_data.end(), cmp);
    }

    // Keep the strongest candidates until the target is reached
    std::vector<NeighborData> selected;
    selected.reserve(std::min(candidate_data.size(), static_cast<size_t>(config_.max_neighbors)));

    double captured = 0.0;
    double target = config_.captured_energy_target * total_potential;

    for (const auto& cand : candidate_data) {
        // Memory budget shared by all faces
        size_t current_count = global_entry_count.load(std::memory_order_relaxed);
        if (current_count >= max_total_entries) {
            break;
        }

        if (static_cast<int>(selected.size()) >= config_.max_neighbors) {
            break;
        }

        NeighborData nd;
        nd.neighbor_idx = cand.j;
        nd.geom.r = cand.r;
        nd.geom.r2 = cand.r2;
        nd.geom.dot_ni_rhat = cand.dot_ni_rhat;
        nd.geom.dot_nj_rhat = cand.dot_nj_rhat;
        nd.geom.potential = cand.potential;
        selected.push_back(nd);

        captured += cand.potential;
        global_entry_count.fetch_add(1, std::memory_order_relaxed);

        // Stop once the target is reached with at least min_neighbors
        if (captured >= target &&
            static_cast<int>(selected.size()) >= config_.min_neighbors) {
            break;
        }
    }

    return selected;
}

std::vector<int> ViewFactorCalculator::selectNeighborsFixed(
    int face_i,
    const std::vector<int>& candidates) const {

    if (candidates.empty()) return {};

    // Every candidate except face_i itself if there are at most max_neighbors
    std::vector<int> neighbors;
    neighbors.reserve(candidates.size());
    for (int j : candidates) {
        if (j != face_i) {
            neighbors.push_back(j);
        }
    }

    if (static_cast<int>(neighbors.size()) <= config_.max_neighbors) {
        return neighbors;
    }

    // Otherwise the strongest by A_j |cos_i| |cos_j| / r^2. Back-facing
    // candidates are not removed here.
    std::vector<std::pair<double, int>> potential_vf;
    potential_vf.reserve(neighbors.size());

    const auto& c_i = face_centers_[face_i];
    const auto& n_i = face_normals_[face_i];

    for (int j : neighbors) {
        const auto& c_j = face_centers_[j];
        const auto& n_j = face_normals_[j];
        double A_j = face_areas_[j];

        auto r_vec = subtract(c_j, c_i);
        double r2 = dot(r_vec, r_vec);
        if (r2 < 1e-20) {
            potential_vf.push_back({0.0, j});
            continue;
        }

        double r = std::sqrt(r2);
        std::array<double, 3> r_hat = {{r_vec[0]/r, r_vec[1]/r, r_vec[2]/r}};

        double cos_i = std::abs(dot(n_i, r_hat));
        double cos_j = std::abs(dot(n_j, r_hat));

        double potential = A_j * cos_i * cos_j / r2;
        potential_vf.push_back({-potential, j});  // negated, so the sort puts the strongest first
    }

    std::partial_sort(potential_vf.begin(),
                      potential_vf.begin() + config_.max_neighbors,
                      potential_vf.end());

    neighbors.resize(config_.max_neighbors);
    for (int k = 0; k < config_.max_neighbors; ++k) {
        neighbors[k] = potential_vf[k].second;
    }

    return neighbors;
}

} // namespace radiation
