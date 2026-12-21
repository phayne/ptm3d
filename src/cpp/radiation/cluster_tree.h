/**
 * @file cluster_tree.h
 * @brief Octree of face centroids with a cluster-pair back-facing test.
 *
 * The sparse view-factor builder (ViewFactorCalculator) uses this tree to drop
 * candidate neighbors before it ranks them face by face. Each leaf stores the
 * mean center and the normalized mean normal of its faces, so the test for a
 * candidate is one leaf lookup and two dot products.
 */
#pragma once

#include <array>
#include <memory>
#include <vector>

namespace radiation {

/**
 * @brief Octree over face centroids with a per-leaf back-facing cull.
 *
 * The same subdivision rule as OctreeNode in hmatrix_view_factor.h. A node is
 * split into octants about the center of its bounding box until it holds
 * min_size faces or fewer, reaches max_depth, or would put all its faces in
 * one octant.
 */
class ClusterTree {
public:
    ClusterTree() = default;

    /**
     * @brief Build the tree and the leaf of every face.
     *
     * Face i is the i-th entry of both arrays. The defaults equal the H-matrix
     * defaults (HMatrixConfig::max_tree_depth and min_block_size).
     *
     * @param face_centers  Face centroids [m]
     * @param face_normals  Unit face normals
     * @param max_depth     Maximum depth of the tree
     * @param min_size      A node with this many faces or fewer is a leaf
     */
    void build(const std::vector<std::array<double, 3>>& face_centers,
               const std::vector<std::array<double, 3>>& face_normals,
               int max_depth = 10,
               int min_size = 64);

    /// Leaf index of a face, or -1 for an index outside the tree.
    int leafId(int face_idx) const {
        return (face_idx >= 0 && static_cast<size_t>(face_idx) < leaf_id_.size())
                   ? leaf_id_[face_idx]
                   : -1;
    }

    /// Number of non-empty leaves.
    int numLeaves() const { return static_cast<int>(leaves_.size()); }

    /**
     * @brief Back-facing test between two leaves.
     *
     * With r the unit vector from the mean center of leaf a to that of leaf b,
     * the pair is culled when n_a . r < -0.5 or n_b . r > 0.5, where n_a and
     * n_b are the normalized mean normals. Either condition is enough. The
     * threshold is the one HMatrixViewFactor::canClustersSeeEachOther() uses,
     * but that function compares the mean normal without normalizing it, so
     * for the same two sets of faces this test culls every pair that one
     * culls, and some that it keeps. The test uses mean normals
     * only, so a pair of individual faces that see each other can be culled
     * when their leaves face away on average.
     *
     * @param leaf_a  Leaf index from leafId()
     * @param leaf_b  Leaf index from leafId()
     * @return false if the pair is culled. true for the same leaf, an unknown
     *         index, or coincident mean centers.
     */
    bool canLeavesSeeEachOther(int leaf_a, int leaf_b) const;

    /// Approximate memory use [bytes]. Nodes are counted as one per leaf.
    size_t memoryBytes() const;

private:
    /// Octree node over face centroids.
    struct Node {
        std::array<double, 3> min_bound{{0, 0, 0}};
        std::array<double, 3> max_bound{{0, 0, 0}};
        std::array<double, 3> center{{0, 0, 0}};
        std::unique_ptr<Node> children[8];
        std::vector<int> face_indices;  // populated on leaves
        int leaf_id = -1;               // -1 on internal nodes
        bool is_leaf = true;
        int depth = 0;
    };

    /// Mean geometry of the faces of one leaf.
    struct Leaf {
        std::array<double, 3> avg_center{{0, 0, 0}};  // mean face centroid [m]
        std::array<double, 3> avg_normal{{0, 0, 0}};  // mean normal, normalized to unit length
    };

    // Split node until a stopping rule of build() holds. Leaves keep their faces.
    void buildRecursive(Node& node,
                        const std::vector<std::array<double, 3>>& face_centers,
                        std::vector<int>&& indices,
                        int max_depth,
                        int min_size,
                        int current_depth);

    // Number the non-empty leaves in depth-first order and fill leaves_ and leaf_id_.
    void collectLeaves(Node& node,
                       const std::vector<std::array<double, 3>>& face_centers,
                       const std::vector<std::array<double, 3>>& face_normals);

    std::unique_ptr<Node> root_;
    std::vector<Leaf> leaves_;   // leaves_[leaf_id]
    std::vector<int> leaf_id_;   // leaf_id_[face_idx] -> index into leaves_
};

}  // namespace radiation
