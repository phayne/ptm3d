/**
 * @file view_factor.h
 * @brief Sparse view-factor matrix and its builder, the default method.
 *
 * F_ij is the fraction of the radiation leaving face i that arrives at face j.
 * Far pairs use the centroid formula F_ij = A_j cos_i cos_j / (pi r^2), and
 * near pairs (isNearFieldPair()) a symmetric quadrature over both faces
 * (nearFieldPairIntegral()). Occlusion is one ray between face centers, traced
 * with Embree. Each face keeps a selected set of partners (see RadiationConfig).
 * This is the default view-factor method of the engine.
 */
#pragma once

#include <vector>
#include <array>
#include <memory>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include <omp.h>

#include "radiation_config.h"
#include "nearfield_quadrature.h"
#include "cluster_tree.h"
#include "../mesh/mesh_utils.h"

// Forward declarations for Embree
typedef struct RTCDeviceTy* RTCDevice;
typedef struct RTCSceneTy* RTCScene;

namespace radiation {

/**
 * @brief Host memory available for a new allocation [bytes].
 *
 * Used to size the batches of the GPU radiosity pool (planPoolBatchSize()).
 * On macOS it is the free plus inactive pages, the same reading the sparse
 * builder uses. On Linux it is MemAvailable from /proc/meminfo, or the free
 * memory from sysinfo, which excludes the page cache, if that fails.
 *
 * @return Bytes, or 0 on an unknown platform or a failed query.
 */
size_t hostAvailableMemoryBytes();
/// Total host memory [bytes], or 0 if it cannot be read.
size_t hostTotalMemoryBytes();

/// Geometry of one candidate pair, kept from partner selection for the
/// view-factor evaluation.
struct PrecomputedGeometry {
    double r;           // distance between face centers [m]
    double r2;          // r^2 [m^2]
    double dot_ni_rhat; // n_i . r_hat, with r_hat the unit vector from i to j
    double dot_nj_rhat; // n_j . r_hat (negative when j faces i)
    double potential;   // ranking weight A_j cos_i cos_j / r^2, with cos_j = -dot_nj_rhat
};

/// A selected partner face and its pair geometry.
struct NeighborData {
    int neighbor_idx;
    PrecomputedGeometry geom;
};

/**
 * @brief View-factor matrix in compressed sparse row (CSR) form.
 *
 * Row i holds F_ij for the faces j that face i sees, with column indices
 * sorted in each row. The radiosity solver multiplies it by the radiosity of
 * the faces j to get the flux arriving at face i.
 */
class ViewFactorMatrix {
public:
    ViewFactorMatrix() = default;

    /// Set the size to n_faces x n_faces with empty rows, and reserve space.
    void initialize(size_t n_faces, size_t estimated_nnz_per_row = 100);

    /// Build from (row, column, value) triplets. Rows are sorted by column.
    /// Duplicate triplets are kept as separate entries.
    void buildFromTriplets(size_t n_faces,
                           const std::vector<int>& row_indices,
                           const std::vector<int>& col_indices,
                           const std::vector<double>& values);

    /// Take over CSR arrays built elsewhere (an external matrix installed with
    /// PTM_HMATRIX_VF_REPLACE). Columns must already be sorted in each row.
    void setFromCSR(size_t n_faces,
                    std::vector<int64_t>&& row_ptrs,
                    std::vector<int>&& col_indices,
                    std::vector<double>&& values);

    /// F_ij, or 0 if the entry is not stored or the row is out of range.
    double get(int row, int col) const;

    /// Columns and values of the stored entries of one row.
    void getRow(int row, std::vector<int>& cols, std::vector<double>& vals) const;

    /// Number of stored entries in one row, 0 for a row out of range.
    int getRowNNZ(int row) const;

    /// y = F x.
    void matvec(const std::vector<double>& x, std::vector<double>& y) const;

    /// y = F^T x (serial).
    void matvecTranspose(const std::vector<double>& x, std::vector<double>& y) const;

    size_t numRows() const { return n_rows_; }
    size_t numCols() const { return n_cols_; }
    size_t numNonZeros() const { return values_.size(); }

    const std::vector<double>& values() const { return values_; }
    const std::vector<int>& colIndices() const { return col_indices_; }
    /// Row pointers, 64-bit in memory so a matrix with more than 2^31 entries
    /// fits. The .vf file stores them as 32-bit integers.
    const std::vector<int64_t>& rowPointers() const { return row_ptrs_; }

    /// Sum over j of F_ij for each row. For a complete row, 1 minus the sum is
    /// the sky view factor of face i.
    std::vector<double> rowSums() const;

    void clear();

    /// Memory held by the three CSR arrays [bytes].
    size_t memoryUsage() const;

    /// Write a .vf file (version 2). Returns false on an I/O error or if a row
    /// pointer exceeds the 32-bit range of the format.
    bool writeBinary(const std::string& filename) const;

    /// Read a .vf file of version 1 or 2. Returns false on a wrong magic number,
    /// an unsupported version or an I/O error.
    bool readBinary(const std::string& filename);

private:
    size_t n_rows_ = 0;
    size_t n_cols_ = 0;
    std::vector<double> values_;      // stored F_ij
    std::vector<int> col_indices_;    // column j of each stored value
    std::vector<int64_t> row_ptrs_;   // start of each row in values_, size n_rows + 1
};

/**
 * @brief Builder of the sparse view-factor matrix.
 *
 * For each face the candidates are all faces within the search radius (see
 * computeSubset()). They are culled for back-facing, ranked, and the selected
 * partners get F_ij from the centroid formula or the near-field quadrature,
 * with one occlusion ray per pair. A pair is stored when
 * max(F_ij, F_ji) > visibility_threshold (keepPairEntryF()).
 *
 * Every computed pair satisfies A_i F_ij = A_j F_ji. Partners are selected per
 * face, so a pair can appear in one row and not in the other.
 */
class ViewFactorCalculator {
public:
    /**
     * @param mesh    Mesh with faces, vertices and, if present, outward face normals
     * @param device  Embree device (not owned)
     * @param scene   Committed Embree scene of the same mesh (not owned)
     * @param config  Settings. The calculator keeps a copy.
     */
    ViewFactorCalculator(const std::shared_ptr<ptm::Mesh>& mesh,
                         RTCDevice device,
                         RTCScene scene,
                         const RadiationConfig& config);

    ~ViewFactorCalculator();

    /// The matrix for every face of the mesh, computeSubset() of all faces.
    ViewFactorMatrix computeAll();

    /**
     * @brief Rows of the matrix for the given faces.
     *
     * The search radius is the larger of search_radius_factor times the square
     * root of the mean area of these faces and the diagonal of the bounding box
     * of their centers. The build stops the program with an error if the
     * memory budget of the adaptive selection is reached, since later faces
     * would have lost partners.
     *
     * @param face_indices  Global indices of the faces whose rows are built
     * @return An n_faces x n_faces matrix with global row and column indices.
     *         Rows of faces not in face_indices are empty.
     */
    ViewFactorMatrix computeSubset(const std::vector<int>& face_indices);

    /// F_ij for one pair, near or far, with occlusion. Not called in the tree.
    double computePair(int face_i, int face_j);

    /// 1 minus the sum of F_ij over faces within search_radius_factor times
    /// the square root of the mean face area. Not called in the tree.
    double computeSkyViewFactor(int face_idx);

    /// Print and reset the count of near-field values limited to their
    /// physical bound. The counters are shared with the H-matrix builder, so
    /// the report names this builder. Prints nothing if the limit never acted.
    void reportNearFieldBoundClamps();

    /**
     * @brief Translation from mesh coordinates to the coordinates of the Embree scene.
     *
     * RadiationExchangeManager centers the scene vertices on the mesh bounding
     * box before converting them to float32, since at a lunar radius of about
     * 1.7e6 m one float32 step is 0.125 m. Face centers here stay in the mesh
     * frame, where outward normals are defined relative to the body center at
     * the origin, and every ray is shifted when it is formed. The default is
     * zero, for a scene in mesh coordinates (vf_dump_sparse, tests).
     *
     * @note A missing shift starts every ray far from the geometry, so nothing
     *       is occluded and every pair is visible.
     *
     * @param shift  Mesh bounding-box center subtracted from the scene vertices [m]
     */
    void setSceneOriginShift(const std::array<double, 3>& shift) {
        scene_origin_shift_ = shift;
    }
    const std::array<double, 3>& sceneOriginShift() const { return scene_origin_shift_; }

    const std::vector<std::array<double, 3>>& getFaceCenters() const { return face_centers_; }
    const std::vector<std::array<double, 3>>& getFaceNormals() const { return face_normals_; }
    const std::vector<double>& getFaceAreas() const { return face_areas_; }

private:
    // Far-pair formula F_ij = A_j cos_i cos_j / (pi r^2), with occlusion
    double computeCentroid(int face_i, int face_j);
    // Near-pair quadrature of the given order, with occlusion
    double computeSubdivision(int face_i, int face_j, int order);
    // Near or far by isNearFieldPair(), then one of the two above
    double computeAdaptive(int face_i, int face_j);

    // computeAdaptive() with the pair geometry already known. Not called in the tree.
    double computeWithPrecomputed(int face_i, int face_j, const PrecomputedGeometry& geom);

    // F_ij for the selected partners of face_i, with the occlusion rays of the
    // far pairs traced in packets. Returns the (j, F_ij) pairs that pass the
    // storage threshold.
    std::vector<std::pair<int, double>> computeViewFactorsBatched(
        int face_i,
        const std::vector<NeighborData>& neighbors);

    // Mutual visibility of two faces by one Embree ray (visibilityRay()). The
    // margins at each end scale with the face sizes, so it takes indices. Pass
    // the lower index first, so the answer does not depend on the direction.
    bool isVisible(int face_a, int face_b);

    // Faces whose centers fall in grid cells overlapping the cube of half-width
    // radius around the face center (no distance test). Without a grid, the
    // faces within radius.
    std::vector<int> findNeighbors(int face_idx, double radius);
    void findNeighbors(int face_idx, double radius, std::vector<int>& result);

    // Ranked partner selection to captured_energy_target (see RadiationConfig).
    // Adds the partners kept to global_entry_count and stops adding when that
    // count reaches max_total_entries.
    std::vector<NeighborData> selectNeighborsAdaptive(
        int face_i,
        const std::vector<int>& candidates,
        std::atomic<size_t>& global_entry_count,
        size_t max_total_entries) const;

    // The max_neighbors candidates with the largest A_j |cos_i| |cos_j| / r^2,
    // or all candidates if there are fewer
    std::vector<int> selectNeighborsFixed(
        int face_i,
        const std::vector<int>& candidates) const;

    // Bytes for sparse entries: half the available memory less 180 bytes per
    // face of overhead (see the definition for the fallbacks)
    size_t computeMemoryBudget(size_t n_faces) const;

    // Face centers, outward normals and areas, the spatial grid and the cluster tree
    void precomputeFaceData();

    double computeFaceArea(int face_idx);  // [m^2]

    static std::array<double, 3> subtract(const std::array<double, 3>& a,
                                          const std::array<double, 3>& b);
    static std::array<double, 3> cross(const std::array<double, 3>& a,
                                       const std::array<double, 3>& b);
    static double dot(const std::array<double, 3>& a,
                      const std::array<double, 3>& b);
    static double length(const std::array<double, 3>& v);
    static std::array<double, 3> normalize(const std::array<double, 3>& v);

    std::shared_ptr<ptm::Mesh> mesh_;
    RTCDevice device_;
    RTCScene scene_;
    RadiationConfig config_;

    std::array<double, 3> scene_origin_shift_{{0.0, 0.0, 0.0}};
    std::vector<std::array<double, 3>> face_centers_;
    std::vector<std::array<double, 3>> face_normals_;
    std::vector<double> face_areas_;
    bool face_data_computed_ = false;

    // Uniform grid of face centers for the candidate search
    struct SpatialGrid {
        std::vector<std::vector<int>> cells;
        std::array<double, 3> min_bound;
        std::array<double, 3> max_bound;
        std::array<double, 3> cell_size;
        std::array<int, 3> grid_dims;

        void build(const std::vector<std::array<double, 3>>& centers, double cell_size_hint);
        std::vector<int> query(const std::array<double, 3>& center, double radius) const;
        void query(const std::array<double, 3>& center, double radius, std::vector<int>& result) const;
        int getCellIndex(const std::array<double, 3>& point) const;
    };
    SpatialGrid spatial_grid_;
    bool spatial_grid_built_ = false;

    // Octree of face centers for the cluster cull (use_cluster_cull)
    std::unique_ptr<ClusterTree> cluster_tree_;
};

} // namespace radiation
