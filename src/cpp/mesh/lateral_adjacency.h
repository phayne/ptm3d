/**
 * @file lateral_adjacency.h
 * @brief Edge adjacency and two-point flux geometry for lateral heat conduction
 *        between facet columns.
 *
 * Built once per mesh from raw vertex and face arrays, independent of the Mesh
 * class. Facet i has three edge slots 3i + e, with edge e joining its local
 * vertices e and (e + 1) mod 3. The flux between facets i and j crosses the
 * midpoint m of their shared edge, so the path length is d_i + d_j with
 * d_i = |c_i - m| and c_i the centroid. The conductance built from these is
 * l h / (d_i/k_i + d_j/k_j), with l the edge length and h the layer thickness.
 *
 * Open-boundary, excluded-neighbor, non-manifold and degenerate cases are counted
 * and reported in the run log. A non-manifold edge (more than two included
 * facets) couples none of them, since choosing two would make the network depend
 * on facet order.
 */
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace ptm {
namespace lateral {

/// Neighbors and edge geometry of every facet, indexed by edge slot 3i + e.
struct Adjacency {
    int64_t n_faces = 0;
    std::vector<int32_t> nbr;       // [3*n_faces] facet across the edge, -1 if adiabatic
    std::vector<int8_t>  nbr_slot;  // [3*n_faces] slot of the same edge in nbr, -1 where nbr == -1
    std::vector<double>  edge_len;  // [3*n_faces] edge length l [m], equal in both slots of a pair
    std::vector<double>  d_half;    // [3*n_faces] centroid to edge midpoint d_i [m]
    std::vector<double>  area;      // [n_faces] facet area [m^2]
    std::vector<double>  mean_edge; // [n_faces] mean edge length [m], facet size for the D* rule
    // Counts, by edge (not by facet slot)
    int64_t n_interior_edges = 0;      // coupled pairs
    int64_t n_boundary_edges = 0;      // no partner, degenerate facet, or self-meeting: adiabatic
    int64_t n_excluded_edges = 0;      // one included facet, partner excluded: adiabatic
    int64_t n_nonmanifold_edges = 0;   // > 2 included facets: adiabatic for all of them
    int64_t n_degenerate_faces = 0;    // zero area or a zero-length edge (included, never coupled)

    std::string summary() const;       // one line for the run log
};

/**
 * @brief Build the lateral adjacency of a triangle mesh.
 *
 * An edge couples two facets when they are the only included facets on it and
 * neither is degenerate. Excluded facets get -1 in every slot.
 *
 * @param vertices  Vertex coordinates x, y, z, 3 per vertex [m]
 * @param faces     Vertex indices, 3 per facet
 * @param included  Per facet, 1 for a thermal column that takes part in lateral
 *                  conduction, 0 for an excluded facet (ring, occluder or hole fill).
 *                  Empty means all facets are included.
 * @return The adjacency and its edge counts.
 * @throws std::invalid_argument if an array length is not a multiple of 3,
 *         included has the wrong length, or there are 2^32 or more vertices.
 */
Adjacency build(const std::vector<double>& vertices,
                const std::vector<int64_t>& faces,
                const std::vector<uint8_t>& included);

}  // namespace lateral
}  // namespace ptm
