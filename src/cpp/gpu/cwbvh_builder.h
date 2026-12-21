#pragma once

/**
 * @file cwbvh_builder.h
 * @brief Wrapper around the tinybvh builder of the compressed wide BVH8 (CWBVH).
 *
 * Builds the compressed 8-wide BVH of Ylitie, Karras and Laine (2017) on the
 * CPU with tinybvh: 80-byte nodes and 48-byte triangles. No source in the
 * repository calls this class and no CWBVH traversal kernel exists.
 * BVHRayTracer traverses the binary BVH of BVHBuilder. The CMake option
 * PTM_BVH_LAYOUT defines PTM_BVH_CWBVH, PTM_BVH_GPU or PTM_BVH_LEGACY, but no
 * source reads these macros.
 *
 * Layout of nodesData(), five 16-byte blocks per node:
 * block 0 holds the node box origin (three float32) and, in .w, the bytes
 * ex, ey, ez (power-of-two quantization exponents) and imask (bit i set if
 * child i is an internal node). Block 1 holds the child base index (uint32
 * in .x, in nodes), the triangle base index (uint32 in .y, in 16-byte
 * blocks) and one meta byte per child in .z and .w. Blocks 2 to 4 hold six
 * 8-byte rows (qlox, qloy, qloz, qhix, qhiy, qhiz), byte i of each row being
 * the quantized bound of child i.
 *
 * Layout of trisData(), the default tinybvh layout of three 16-byte blocks per
 * triangle: v2 - v0, then v1 - v0, then v0 with the original triangle index
 * in .w (uint32 bits stored in a float).
 */

#ifdef PTM_GPU_OPENCL

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gpu {
namespace opencl {

class CWBVHBuilderImpl;  // pimpl: keeps tinybvh out of the public header

/// Builds, holds and caches one CWBVH (see the file description for layouts).
class CWBVHBuilder {
public:
    CWBVHBuilder();
    ~CWBVHBuilder();

    CWBVHBuilder(const CWBVHBuilder&) = delete;
    CWBVHBuilder& operator=(const CWBVHBuilder&) = delete;

    /// Build from float32 vertices and uint32 triangle indices. The input is
    /// copied. Returns false for empty input or a failed or empty build.
    bool build(const std::vector<std::array<float, 3>>& vertices,
               const std::vector<std::array<uint32_t, 3>>& indices);

    /// Build from float64 vertices and int indices, rounded to float32 and
    /// uint32 (the input types of BVHBuilder::build).
    bool build(const std::vector<std::array<double, 3>>& vertices,
               const std::vector<std::array<int, 3>>& indices);

    /// Packed nodes, 80 bytes per node (layout above).
    const float* nodesData() const noexcept;
    size_t       nodesBytes() const noexcept;
    size_t       numNodes() const noexcept;  // = nodesBytes() / 80

    /// Packed triangles, 48 bytes per triangle (layout above).
    const float* trisData() const noexcept;
    size_t       trisBytes() const noexcept;
    size_t       numTriangles() const noexcept;

    /// Cache file through tinybvh BVH8_CWBVH::Save and Load. load() returns
    /// false if the file is missing, comes from another tinybvh version or
    /// layout, or holds another triangle count.
    /// @note The file is checked against the triangle count only, not the
    /// geometry, so a different mesh with the same count is accepted.
    bool save(const std::string& filename) const;
    bool load(const std::string& filename, size_t expected_triangles);

    bool isEmpty() const noexcept;

private:
    std::unique_ptr<CWBVHBuilderImpl> impl_;
};

}  // namespace opencl
}  // namespace gpu

#endif  // PTM_GPU_OPENCL
