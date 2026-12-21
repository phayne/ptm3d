/**
 * @file hmatrix_view_factor.h
 * @brief Hierarchical-matrix (H-matrix) representation of the view-factor matrix.
 *
 * The faces are clustered by an octree of their centroids. The matrix F, with
 * F_ij the view factor from face i to face j, is split into blocks, one per
 * pair of clusters. A pair that is well separated (admissible) is stored as a
 * low-rank product built by adaptive cross approximation (ACA) or by a
 * truncated SVD. Other pairs are subdivided or computed entry by entry
 * (Hackbusch, 1999). The sparse view-factor matrix (view_factor.h) is the
 * standard method and the default (radiation.use_hmatrix: false). This class
 * is an alternative representation with its own approximation error.
 */
#pragma once

#include <vector>
#include <array>
#include <cstdint>
#include <memory>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <mutex>
#include <omp.h>
#include <variant>
#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "radiation_config.h"
#include "nearfield_quadrature.h"
#include "../mesh/mesh_utils.h"
#include "horizon_field.h"

// Embree handles, declared here so this header does not include Embree
typedef struct RTCDeviceTy* RTCDevice;
typedef struct RTCSceneTy* RTCScene;

namespace radiation {

class HMatrixViewFactor;
struct HMatrixBlock;

/// Algorithm for the truncated SVD of a block (CompressionMethod::SVD).
enum class SVDMethod {
    Jacobi,      // Eigen::JacobiSVD of the full block, cost O(m n min(m, n))
    Randomized   // randomized range finder (Halko et al., 2011), cost O(m n k) for target rank k
};

/// How an admissible block is turned into a low-rank block.
enum class CompressionMethod {
    SVD,         // compute every entry of the block, then truncate its SVD
    ACA          // adaptive cross approximation: sample rows and columns, never the full block
};

/**
 * @brief Settings of the H-matrix build.
 *
 * Block sizes are numbers of faces. Tolerances are relative.
 * RadiationExchangeManager sets the tolerances, tree sizes, ranks, compression
 * method, subdivide_large_admissible and hmatrix_threads from RadiationConfig.
 * The other fields keep these defaults. build() can change min_block_size,
 * max_tree_depth and max_hierarchical_levels on meshes of more than 500,000
 * faces and prints each change.
 */
struct HMatrixConfig {
    double compression_tolerance = 1e-2;  // SVD truncation: keep singular values > tol * sigma_max
    int max_tree_depth = 10;              // maximum octree depth
    // A node with this many faces or fewer is a leaf, and a block with
    // n_rows n_cols <= min_block_size^2 is computed entry by entry
    int min_block_size = 64;
    bool use_sparse_svd = true;           // not used
    int max_svd_rank = 50;                // largest rank kept by the SVD truncation
    bool verbose = false;                 // print timing and block statistics
    SVDMethod svd_method = SVDMethod::Randomized;  // SVD algorithm
    int randomized_oversampling = 10;     // oversampling p of the randomized SVD
    int randomized_power_iterations = 2;  // power iterations q of the randomized SVD

    // Adaptive cross approximation
    CompressionMethod compression_method = CompressionMethod::ACA;  // compression of admissible blocks
    double aca_tolerance = 1e-3;          // stop when the residual pivot < tol times the largest rank-one term
    // Largest ACA rank. A block that reaches it is kept at that rank unless its
    // factors are no smaller than the dense block, in which case ACA fails.
    int aca_max_rank = 50;
    int aca_min_block_size = 100;         // blocks with fewer rows or columns are not compressed by ACA

    // Hierarchical subdivision
    int max_hierarchical_levels = 2;      // levels of octree subdivision allowed below the starting depth

    // Subdivision of large blocks by face lists. When ACA on an admissible block
    // is skipped (a side larger than PTM_HMATRIX_ACA_CAP) or fails on a side
    // larger than 500 faces, or an inadmissible block is too large to compute
    // entry by entry, buildAdmissibleSubdivided() bisects the face lists until
    // the pieces compress or are small enough. When false, such blocks are
    // stored as zero. The environment variable PTM_HMATRIX_SUBDIVIDE (1 or 0)
    // overrides this setting.
    bool subdivide_large_admissible = true;
    int  subdiv_leaf_size = 500;          // largest side computed entry by entry in a bisected block

    // Disk-backed (out-of-core) storage of blocks during the build
    bool use_out_of_core = false;         // write blocks to disk as they are built
    std::string out_of_core_path = "";    // block file is <path>.hmat.tmp. Empty: $TMPDIR/hmatrix_<pid>, or /tmp/hmatrix_<pid>
    size_t memory_limit_gb = 0;           // enable out-of-core when the estimate exceeds this [GiB], 0 for no limit

    // Memory-mapped loading
    bool use_mmap_loading = false;        // not used
    size_t mmap_threshold_faces = 500000; // not used

    int hmatrix_threads = 0;              // upper limit on build threads, 0 for none. PTM_HMATRIX_THREADS overrides
};

/**
 * @brief Quadtree over face centroids projected on the x-y plane.
 *
 * build() uses OctreeNode. This 2-D tree and the buildBlock() overload that
 * takes it are not reached by any caller.
 */
struct QuadtreeNode {
    std::vector<int> face_indices;  // faces in this node
    std::array<double, 2> min_bound;  // bounding box of the centroids in x and y [m]
    std::array<double, 2> max_bound;
    std::array<double, 2> center;
    double diameter;  // diagonal of the bounding box [m]

    std::unique_ptr<QuadtreeNode> children[4];  // index bit 0 for +x, bit 1 for +y (SW, SE, NW, NE)
    bool is_leaf = true;
    int depth = 0;

    QuadtreeNode() = default;

    /// Split recursively until a node has min_size faces or fewer, reaches
    /// max_depth, or would put all its faces in one quadrant.
    void build(const std::vector<std::array<double, 3>>& face_centers,
               const std::vector<int>& indices,
               int max_depth, int min_size, int current_depth = 0);

    /// Append the non-empty leaves.
    void getLeaves(std::vector<QuadtreeNode*>& leaves);

    /// Append the non-empty nodes at target_depth, or the leaf above it on a shorter branch.
    void getNodesAtDepth(int target_depth, std::vector<QuadtreeNode*>& nodes);
};

/**
 * @brief Octree over face centroids, the cluster tree of the H-matrix.
 *
 * A node is split into octants about the center of the bounding box of its
 * centroids. Every node keeps the list of its faces, so a block can be formed
 * at any depth.
 */
struct OctreeNode {
    std::vector<int> face_indices;  // faces in this node
    std::array<double, 3> min_bound;  // bounding box of the centroids [m]
    std::array<double, 3> max_bound;
    std::array<double, 3> center;    // center of the bounding box [m]
    double diameter;  // diagonal of the bounding box [m]

    std::unique_ptr<OctreeNode> children[8];  // indexed by getOctant()
    bool is_leaf = true;
    int depth = 0;

    OctreeNode() = default;

    /// Split recursively until a node has min_size faces or fewer, reaches
    /// max_depth, or would put all its faces in one octant.
    void build(const std::vector<std::array<double, 3>>& face_centers,
               const std::vector<int>& indices,
               int max_depth, int min_size, int current_depth = 0);

    /// Append the non-empty leaves.
    void getLeaves(std::vector<OctreeNode*>& leaves);

    /// Append the non-empty nodes at target_depth, or the leaf above it on a shorter branch.
    void getNodesAtDepth(int target_depth, std::vector<OctreeNode*>& nodes);

    /// Octant of a point: bit 0 for +x, bit 1 for +y, bit 2 for +z.
    int getOctant(const std::array<double, 3>& point) const {
        int octant = 0;
        if (point[0] >= center[0]) octant |= 1;
        if (point[1] >= center[1]) octant |= 2;
        if (point[2] >= center[2]) octant |= 4;
        return octant;
    }
};

// Block types. Each matvec(x, y) adds the block's product with the local x to the
// local y, y += B x, except HierarchicalBlock and DiskBlock, which work on the
// global vectors.

/// Block with no nonzero entry: culled, empty, or approximated as zero.
struct ZeroBlock {
    int n_rows = 0;
    int n_cols = 0;

    void matvec(const double* /*x*/, double* /*y*/) const { /* empty */ }
    size_t memoryBytes() const { return 0; }
};

/// Block stored in compressed sparse row form, one entry per visible face pair.
struct SparseBlock {
    int n_rows = 0;
    int n_cols = 0;
    std::vector<double> values;    // view factors
    std::vector<int> col_indices;  // local column of each value
    std::vector<int> row_ptrs;     // n_rows + 1 offsets into values

    void matvec(const double* x, double* y) const;
    size_t memoryBytes() const;
};

/// Block approximated as F ~ U diag(sigma) V^T. ACA stores sigma = 1.
struct LowRankBlock {
    int n_rows = 0;
    int n_cols = 0;
    int rank = 0;

    // U is n_rows x rank, sigma has rank entries, V is n_cols x rank
    Eigen::MatrixXd U;
    Eigen::VectorXd sigma;
    Eigen::MatrixXd V;

    void matvec(const double* x, double* y) const;
    size_t memoryBytes() const;
};

/// Block with every entry stored. build() does not create one, readBinary() can read one.
struct DenseBlock {
    int n_rows = 0;
    int n_cols = 0;
    Eigen::MatrixXd data;

    void matvec(const double* x, double* y) const;
    size_t memoryBytes() const;
};

/**
 * @brief Block subdivided into child blocks.
 *
 * Children are either pairs of child clusters (up to 8 x 8 = 64 for the
 * octree) or the two halves of a bisected face list. matvec() takes the global
 * x and y and passes them to each child, which carries its own global indices.
 */
struct HierarchicalBlock {
    int n_rows = 0;
    int n_cols = 0;

    std::vector<std::unique_ptr<HMatrixBlock>> children;

    // Not filled by the builder. Children carry the index maps.
    std::vector<int> row_indices;
    std::vector<int> col_indices;

    void matvec(const double* x, double* y) const;
    size_t memoryBytes() const;
};

/**
 * @brief Sparse or low-rank block whose data are in the out-of-core file.
 *
 * Only this descriptor is in memory. The data, including the global row and
 * column indices, are read from the memory-mapped file at each product.
 */
struct DiskBlock {
    int n_rows = 0;
    int n_cols = 0;

    int block_type = 0;        // 0 zero, 1 sparse, 2 low rank
    int64_t file_offset = 0;   // start of the block data in the file [bytes]
    int64_t data_size = 0;     // length of the block data [bytes]
    int nnz = 0;               // nonzeros, for a sparse block
    int rank = 0;              // rank, for a low-rank block

    // Base of the mapped file, set by HMatrixViewFactor after the build
    const char* mmap_base = nullptr;

    /// y += B x on the global vectors, with indices read from the file.
    void matvec(const double* x, double* y) const;

    /// Same as matvec(x, y). The index arguments are ignored.
    void matvec(const double* x, double* y,
                const std::vector<int>& /*row_indices*/,
                const std::vector<int>& /*col_indices*/) const {
        matvec(x, y);  // Delegate to primary method that reads indices from disk
    }

    size_t memoryBytes() const { return sizeof(DiskBlock); }  // descriptor only
};

/**
 * @brief One block of the H-matrix and the global faces of its rows and columns.
 *
 * row_indices[i] is the global face of local row i. A block with empty index
 * lists, other than a HierarchicalBlock or a DiskBlock, contributes nothing to
 * matvec(), so every stored block that has entries must carry both lists.
 */
struct HMatrixBlock {
    std::variant<ZeroBlock, SparseBlock, LowRankBlock, DenseBlock, HierarchicalBlock, DiskBlock> data;

    std::vector<int> row_indices;
    std::vector<int> col_indices;

    int numRows() const;
    int numCols() const;
    /// y += B x on the global vectors x and y.
    void matvec(const double* x, double* y) const;
    size_t memoryBytes() const;
};

/**
 * @brief View-factor matrix of a mesh in H-matrix form.
 *
 * Entry (i, j) is the view factor F_ij from face i to face j, from the
 * centroid formula A_j cos_i cos_j / (pi r^2) with Embree occlusion rays, and
 * from area-to-area quadrature for pairs in the near field
 * (nearfield_quadrature.h). ACA blocks are built until a stopping test on
 * sampled rows and columns is met, which does not bound their error. SVD
 * blocks keep the singular values above a fraction of the largest. A rank cap
 * can stop a block short of its tolerance in either method. Occlusion makes
 * the kernel discontinuous, so an admissible block need not be low rank. A
 * block whose clusters face away on average (canClustersSeeEachOther()) is
 * stored as zero. Some large blocks can also be stored as zero (see the
 * counters build() prints).
 */
class HMatrixViewFactor {
public:
    HMatrixViewFactor() = default;

    /**
     * @brief Build the H-matrix for a mesh.
     *
     * Face centroids are shifted by the center of the vertex bounding box
     * (sceneOriginShift()). The Embree scene must hold the vertices shifted by
     * the same vector.
     *
     * @param mesh        Triangle mesh [m]
     * @param device      Embree device
     * @param scene       Embree scene of the shifted mesh, for occlusion rays
     * @param rad_config  Near-field, grazing and visibility settings
     * @param hmat_config Tree, compression and memory settings
     */
    void build(const std::shared_ptr<ptm::Mesh>& mesh,
               RTCDevice device,
               RTCScene scene,
               const RadiationConfig& rad_config,
               const HMatrixConfig& hmat_config);

    /**
     * @brief Matrix-vector product y = F x.
     *
     * The sum order does not depend on the thread count when the root blocks
     * own disjoint rows (see MatvecSchedule).
     *
     * @param x  Vector of length numCols()
     * @param y  Receives F x, resized to numRows()
     */
    void matvec(const std::vector<double>& x, std::vector<double>& y) const;

    size_t numRows() const { return n_rows_; }
    size_t numCols() const { return n_cols_; }

    /**
     * @brief Make this an n x n matrix with no blocks and no nonzeros.
     *
     * writeBinary() then writes a valid file that readBinary() loads back with
     * numRows() == n. A tool can write such a file in place of a full build,
     * for a run whose matrix is replaced at run time (PTM_HMATRIX_VF_REPLACE).
     * ptm_thermal_sim loads a matrix file that exists and reads without error,
     * so it does not rebuild over it.
     *
     * @param n  Number of faces, the number of rows and of columns
     */
    void setEmptyDimensions(size_t n) {
        n_rows_ = n; n_cols_ = n;
        root_blocks_.clear();
        num_zero_blocks_ = num_sparse_blocks_ = num_lowrank_blocks_ =
            num_dense_blocks_ = num_hierarchical_blocks_ = total_nnz_ = 0;
    }

    /// Memory held by the blocks and the face data [bytes]. For a mapped
    /// matrix, only the in-memory block table.
    size_t memoryBytes() const;
    /// Size of the dense n x n matrix divided by memoryBytes().
    double compressionRatio() const;

    /// Print the block counts, nonzeros, memory and compression ratio.
    void printStatistics() const;

    /**
     * @brief 64-bit FNV-1a digest of the assembled matrix.
     *
     * Covers the block structure, the index maps and every stored value, in
     * root-block order and then child order, which does not depend on the
     * thread that built each block. Two runs with equal digests and different
     * results differ downstream of the build, in the order of the matvec sums.
     *
     * @return The digest, or 0 with a message when the matrix is disk-backed
     *         or memory-mapped. 0 means not computed.
     */
    uint64_t contentHash() const;

    /// Print one line with the digest, the build thread count and the time
    /// taken. PTM_HMATRIX_CONTENT_HASH=0 skips the digest, with a message.
    void printContentDigest() const;

    /// Translation build() subtracted from the face centroids. The caller must
    /// have applied the same shift to the Embree scene, and can check it here.
    const std::array<double, 3>& sceneOriginShift() const { return scene_origin_shift_; }

    /// Thread count of the block assembly, 0 before build().
    int buildThreads() const { return hmatrix_build_threads_; }

    /// Pairs evaluated by the ACA row and column generators
    /// (computeViewFactorRow/Column) in the last build(), process-wide.
    static size_t crossGeneratorPairs();
    /// Of those pairs, the ones inside the near-field window. A test that
    /// compares the ACA generators with the block generator on near pairs
    /// says nothing when this count is zero.
    static size_t crossGeneratorNearPairs();
    /// Smallest r / (w d) the ACA generators reached, with w the configured
    /// near-field window factor and d = sqrt(A_i) + sqrt(A_j). Below 1 is inside
    /// the window. The name keeps the default w = 4.
    static double crossGeneratorMinROver4d();

    /**
     * @brief The matrix without block structure or low-rank approximation.
     *
     * Evaluates every entry (i, j) with the block generator used for sparse
     * blocks (same kernel, near-field switch, grazing cut and batched
     * occlusion rays) and writes it row-major into out (n_faces^2 values). A
     * difference from the assembled matrix comes from the decomposition alone.
     * Call after build(), which supplies the mesh, scene and settings. Cost is
     * O(n^2) rays and memory, so it is meant for tests on small meshes.
     *
     * @param out  Receives F row-major, resized to n_faces^2 and filled with
     *             zeros first
     *
     * @note Building with min_block_size >= n_faces is not equivalent. That
     *       block still goes through tryCompressToLowRank(), whose rank cap
     *       (max_svd_rank) can leave it short of the tolerance and with
     *       negative entries.
     */
    void computeDenseReference(std::vector<double>& out);

    /**
     * @brief Write the matrix to a binary file.
     * @param filename  Output path
     * @return false if the file cannot be opened, else true. Write errors are
     *         not detected.
     */
    bool writeBinary(const std::string& filename) const;
    /**
     * @brief Read a matrix written by writeBinary() into memory.
     * @param filename  Matrix file
     * @return false if the file cannot be opened or is not a matrix file of
     *         this version.
     */
    bool readBinary(const std::string& filename);

    /**
     * @brief Map a matrix file and read its blocks from the mapping during matvec().
     * @param filename  Matrix file written by writeBinary()
     * @return false if the file cannot be mapped or indexed.
     */
    bool readBinaryMmap(const std::string& filename);
    /// True after a successful readBinaryMmap().
    bool isMemoryMapped() const { return mmap_loaded_; }

    /// Unmaps and closes any mapped or out-of-core file.
    ~HMatrixViewFactor();

    // Not copyable, because it owns mapped files. Movable.
    HMatrixViewFactor(const HMatrixViewFactor&) = delete;
    HMatrixViewFactor& operator=(const HMatrixViewFactor&) = delete;

    HMatrixViewFactor(HMatrixViewFactor&& other) noexcept;
    HMatrixViewFactor& operator=(HMatrixViewFactor&& other) noexcept;

private:
    // Block for a pair of quadtree nodes. Not reached: build() uses the octree.
    std::unique_ptr<HMatrixBlock> buildBlock(
        QuadtreeNode* row_node,
        QuadtreeNode* col_node,
        int depth);

    // Block for a pair of octree clusters at tree depth `depth`. In order: an
    // empty or back-facing pair is a ZeroBlock. A small pair
    // (n_rows n_cols <= min_block_size^2) is computed entry by entry and then
    // offered to the SVD truncation. An admissible pair is compressed by ACA
    // (or SVD), with buildAdmissibleSubdivided() for large blocks. Any other
    // pair is split into child-cluster pairs while the hierarchical limit
    // allows, and otherwise computed entry by entry or bisected.
    std::unique_ptr<HMatrixBlock> buildBlock(
        OctreeNode* row_node,
        OctreeNode* col_node,
        int depth);

    // Block for two face lists, built by bisection. The pair becomes a
    // low-rank leaf if ACA succeeds (when try_aca, below the ACA cap, and not
    // at subdiv_depth 0), an entry-by-entry leaf if both sides are at most
    // subdiv_leaf_size, and otherwise a HierarchicalBlock of the two halves of
    // the longer list, split at the median centroid along its longest extent.
    // The lists are partitioned, so the work is linear in block size. At
    // subdiv_depth 64 a block still larger than a leaf is stored as zero, with
    // a message. try_aca is false for inadmissible (near-field) blocks, whose
    // entries are not low rank.
    std::unique_ptr<HMatrixBlock> buildAdmissibleSubdivided(
        const std::vector<int>& row_faces,
        const std::vector<int>& col_faces,
        int subdiv_depth,
        bool try_aca = true);

    // Every entry of the block row_faces x col_faces, in CSR form, with
    // batched occlusion rays.
    void computeViewFactorBlock(
        const std::vector<int>& row_faces,
        const std::vector<int>& col_faces,
        SparseBlock& sparse);

    // Truncated SVD of a computed block: keep singular values > tolerance *
    // sigma_max, at most max_svd_rank of them. Returns false when no value is
    // kept or the factors are not smaller than 0.9 of the sparse storage. A
    // block whose rank is capped is stored short of the tolerance and counted.
    bool tryCompressToLowRank(
        const SparseBlock& sparse,
        LowRankBlock& lowrank,
        double tolerance);

    // Adaptive cross approximation

    // Row local_row of the block: result[j] = F(row_faces[local_row], col_faces[j])
    void computeViewFactorRow(
        int local_row,
        const std::vector<int>& row_faces,
        const std::vector<int>& col_faces,
        std::vector<double>& result) const;

    // Column local_col of the block: result[i] = F(row_faces[i], col_faces[local_col])
    void computeViewFactorColumn(
        int local_col,
        const std::vector<int>& row_faces,
        const std::vector<int>& col_faces,
        std::vector<double>& result) const;

    // ACA with partial pivoting: each step evaluates one row and one column of
    // the residual and adds a rank-one term. Stops when the residual pivot is
    // below tolerance times the largest rank-one term so far, or at
    // aca_max_rank. Returns false for a block with fewer than
    // aca_min_block_size rows or columns, for rank 0, or when the rank reached
    // aca_max_rank and the factors are no smaller than the dense block.
    bool tryCompressToLowRankACA(
        const std::vector<int>& row_faces,
        const std::vector<int>& col_faces,
        LowRankBlock& lowrank,
        double tolerance);

    // Admissibility: max(diam X, diam Y) <= eta dist(X, Y), eta = 0.8, with
    // the bounding-box diagonals and the distance between box centers
    // (Hackbusch, 1999). The quadtree version uses x and y only.
    bool isAdmissible(QuadtreeNode* row_node, QuadtreeNode* col_node) const;
    bool isAdmissible(OctreeNode* row_node, OctreeNode* col_node) const;

    // Back-facing test on the mean normals m_X, m_Y (not normalized) and the
    // unit vector r from the mean center of X to that of Y. The block is
    // culled when m_X . r < -0.5 or m_Y . r > 0.5.
    bool canClustersSeeEachOther(QuadtreeNode* row_node, QuadtreeNode* col_node) const;
    bool canClustersSeeEachOther(OctreeNode* row_node, OctreeNode* col_node) const;

    // View factor F_ij of one pair: the centroid formula
    // A_j cos_i cos_j / (pi r^2) (M1), or computeViewFactorRefined() in the
    // near field. Zero for back-facing, grazing or occluded pairs, and for a
    // pair outside the near field whose M1 value is below the storage floor.
    double computeViewFactor(int face_i, int face_j) const;

    // View factor F_ij by area-to-area quadrature over both triangles, from
    // radiation::nearFieldPairIntegral() (nearfield_quadrature.h), the
    // estimator the sparse builder also uses. The centroid formula overestimates
    // F_ij for close and adjacent pairs, so that the row sum can exceed 1. The
    // quadrature itself diverges on a narrow concave crease, so the shared
    // kernel clamps A_i F_ij <= min(A_i, A_j) and counts each clamp.
    double computeViewFactorRefined(int face_i, int face_j) const;

    // Quadrature order for computeViewFactorRefined():
    // clamp(max(nearfield_quadrature_order, ceil(w d / r)), 1,
    // kMaxNearFieldQuadOrder), with w the near-field window factor and
    // d = sqrt(A_i) + sqrt(A_j). The configured order is a lower bound here,
    // so this path is never coarser than the sparse builder on the same pair.
    int refinedQuadratureOrder(int face_i, int face_j) const;

    // Occlusion ray of a pair, cast from the lower face index to the higher,
    // so F_ij and F_ji get the same visibility. RayCandidate is defined in
    // the .cpp file.
    void setCanonicalVisibilityRay(int face_i, int face_j, double r,
                                   struct RayCandidate& cand) const;

    // Near-field test shared with the sparse builder (radiation::isNearFieldPair).
    // r is the centroid separation [m].
    bool isNearFieldPair(int face_i, int face_j, double r) const;

    // Mutual visibility of two faces by one Embree ray, with the margins of
    // radiation::visibilityRay(), which depend on the sizes of the two faces.
    // Callers pass the lower index first.
    bool isVisible(int face_a, int face_b) const;

    // Vector utilities
    static std::array<double, 3> subtract(const std::array<double, 3>& a,
                                          const std::array<double, 3>& b);
    static double dot(const std::array<double, 3>& a,
                      const std::array<double, 3>& b);
    static double length(const std::array<double, 3>& v);
    static std::array<double, 3> cross(const std::array<double, 3>& a,
                                       const std::array<double, 3>& b);

    // Data members
    size_t n_rows_ = 0;
    size_t n_cols_ = 0;

    // Root blocks, one per pair of clusters at the starting depth, laid out
    // as an N x N grid: block (i, j) is root_blocks_[i * N + j]
    std::vector<std::unique_ptr<HMatrixBlock>> root_blocks_;

    // Face data, in the shifted frame of build()
    std::vector<std::array<double, 3>> face_centers_;   // [m]
    std::vector<std::array<double, 3>> face_normals_;   // unit normals
    std::vector<double> face_areas_;                    // [m^2]

    // Heightfield horizon used for occlusion in place of the Embree rays in
    // computeViewFactorBlock(). The ACA row and column generators still use
    // Embree. Built by build() only when PTM_HMATRIX_HORIZON_VIS is set to a
    // nonzero value.
    HorizonField horizon_;
    bool use_horizon_vis_ = false;

    // Normals of the local best-fit plane (computeSmoothedNormals()) for the
    // cosines of the view factor, in place of the facet normals. Used only when
    // PTM_HMATRIX_SMOOTH_NORMALS is set to a nonzero value, with radius
    // PTM_HMATRIX_SMOOTH_RADIUS [m] (default 300 m). This changes the view
    // factors from those of the facet geometry.
    std::vector<std::array<double, 3>> smoothed_normals_;
    bool use_smoothed_normals_ = false;
    void computeSmoothedNormals(double radius);
    // Normal for the view-factor cosines. The cluster cull uses face_normals_.
    inline const std::array<double, 3>& vfNormal(int i) const {
        return use_smoothed_normals_ ? smoothed_normals_[i] : face_normals_[i];
    }

    // Cluster trees, freed after the block build
    std::unique_ptr<QuadtreeNode> quadtree_root_;  // not used (use_octree_ is always true)
    std::unique_ptr<OctreeNode> octree_root_;
    bool use_octree_ = true;  // set to true by build()
    int start_depth_ = 0;     // tree depth of the root blocks. Subdivision depth is counted from here

    HMatrixConfig config_;
    RadiationConfig rad_config_;

    // Mesh and Embree scene, for occlusion rays and the near-field quadrature
    std::shared_ptr<ptm::Mesh> mesh_;
    RTCDevice device_ = nullptr;
    RTCScene scene_ = nullptr;

    // Block counts by type, for printStatistics()
    mutable size_t num_zero_blocks_ = 0;
    mutable size_t num_sparse_blocks_ = 0;
    mutable size_t num_lowrank_blocks_ = 0;
    mutable size_t num_dense_blocks_ = 0;
    mutable size_t num_hierarchical_blocks_ = 0;
    mutable size_t num_disk_blocks_ = 0;
    mutable size_t total_nnz_ = 0;

    // Thread count of the block assembly. The assembled matrix depends on it,
    // so it is reported with the content digest.
    int hmatrix_build_threads_ = 0;

    // Translation subtracted from the mesh to give face_centers_ [m] (see build())
    std::array<double, 3> scene_origin_shift_{{0.0, 0.0, 0.0}};

    // Out-of-core storage
    bool out_of_core_enabled_ = false;
    std::string out_of_core_file_;
    int out_of_core_fd_ = -1;           // descriptor for writing
    char* out_of_core_mmap_ = nullptr;  // mapping for reading, after finalizeOutOfCore()
    size_t out_of_core_size_ = 0;       // length of the mapping [bytes]
    mutable std::mutex out_of_core_mutex_;  // serializes writes

    // Append a block to the out-of-core file and return its descriptor
    DiskBlock writeBlockToDisk(const SparseBlock& sparse,
                               const std::vector<int>& row_indices,
                               const std::vector<int>& col_indices);
    DiskBlock writeBlockToDisk(const LowRankBlock& lowrank,
                               const std::vector<int>& row_indices,
                               const std::vector<int>& col_indices);

    bool initOutOfCore(const std::string& path);  // open the block file at path
    void finalizeOutOfCore();  // flush writes and map the file for reading
    void cleanupOutOfCore();   // unmap and close

    // Matrix file mapped by readBinaryMmap()
    bool mmap_loaded_ = false;
    std::string mmap_file_;
    int mmap_fd_ = -1;
    char* mmap_base_ = nullptr;
    size_t mmap_size_ = 0;                // [bytes]

    // Table of the blocks in a mapped file, built by readBinaryMmap()
    struct MmapBlockInfo {
        int64_t file_offset = 0;          // start of the block data [bytes]
        int block_type = 0;               // 0 zero, 1 sparse, 2 low rank, 3 dense, 4 hierarchical
        int n_rows = 0;
        int n_cols = 0;
        int nnz = 0;                      // sparse blocks
        int rank = 0;                     // low-rank blocks
        std::vector<int> row_indices;     // global rows
        std::vector<int> col_indices;     // global columns
        std::vector<size_t> child_indices; // hierarchical blocks: entries of mmap_blocks_
    };
    std::vector<MmapBlockInfo> mmap_blocks_;  // all blocks, flattened
    std::vector<size_t> mmap_root_indices_;   // root blocks within mmap_blocks_

    // y += B x for one block of the mapped file
    void matvecMmapBlock(size_t block_idx, const double* x, double* y) const;

    // Order of the matvec sums. Floating-point addition is not associative, so
    // if several threads add into the same y[i] through omp atomic, the result
    // can change in the last bits from run to run. When no two groups of root
    // blocks write the same row, each group runs on one thread in fixed block
    // order and the result does not depend on the thread count.
    // prepareMatvecSchedule() checks that the rows are disjoint and falls back
    // to Legacy, with a warning, when it cannot show it.
    enum class MatvecSchedule {
        Unknown,      // not yet determined
        RowGroups,    // root blocks form an N x N grid, one group per block row
        PerBlock,     // every root block owns its rows alone
        Legacy        // rows shared across root blocks: atomic adds, not reproducible
    };
    mutable MatvecSchedule matvec_schedule_ = MatvecSchedule::Unknown;
    mutable size_t matvec_grid_dim_ = 0;   // N, when schedule is RowGroups
    void prepareMatvecSchedule() const;

    // Read one block entry of a mapped file into mmap_blocks_
    bool scanBlockForMmap(const char* data, size_t file_size, size_t& offset, size_t& out_block_idx);

    void cleanupMmap();  // unmap and close the matrix file
};

} // namespace radiation
