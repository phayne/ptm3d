#pragma once

#include <array>

/**
 * @file mc_view_factor.h
 * @brief Monte Carlo ray-gather view-factor builder.
 *
 * Each source face casts N cosine-weighted rays over its hemisphere, and the
 * fraction that first hits face j estimates F_ij. The result is a sparse CSR
 * ViewFactorMatrix used by the radiosity solver in the same way as the other
 * builders. The builder runs only when radiation.use_monte_carlo_vf is true
 * (default false). The standard method is the sparse view-factor matrix,
 * built in the engine (view_factor.cpp) or read from an offline sparse
 * assembly through PTM_HMATRIX_VF_REPLACE. This builder is not that method.
 */

#include <memory>

#include "view_factor.h"

// Embree handle types (as in view_factor.h)
typedef struct RTCDeviceTy* RTCDevice;
typedef struct RTCSceneTy* RTCScene;

namespace radiation {

/**
 * @brief Build a view-factor matrix by Monte Carlo ray gathering.
 *
 * F_ij is estimated as hits_j / N from N cosine-weighted rays launched at the
 * centroid of face i. A single entry has relative standard error
 * sqrt((1 - F_ij)/(N F_ij)) (binomial counting). Each pair is then made
 * reciprocal by averaging A_i F_ij and A_j F_ji, and pairs inside the
 * near-field window (isNearFieldPair) are replaced by the double-area
 * quadrature of nearfield_quadrature.h. The sky fraction of a row is
 * 1 - sum_j F_ij. The environment variable PTM_MC_LEGACY=1 skips the
 * reciprocity and near-field steps and is for comparison only.
 *
 * @param mesh          Triangulated mesh. Its faces are both sources and targets.
 * @param device        Embree device (not used).
 * @param scene         Committed Embree scene of @p mesh.
 * @param config        Radiation settings. Read: max_neighbors (entries kept per
 *                      row, largest first), visibility_threshold (smallest F_ij
 *                      kept), nearfield_window_factor and
 *                      nearfield_quadrature_order.
 * @param rays_per_face Rays per source face, N.
 * @param scene_origin_shift  Translation [m] the caller subtracted from the
 *                      mesh vertices when building @p scene. Ray origins are
 *                      shifted by the same amount. Zero for a scene built in
 *                      mesh coordinates.
 * @return Sparse CSR matrix F, row i holding F_ij for the faces j that i sees.
 * @note The top-K cap and the threshold act on each row separately, so a pair
 *       can be stored in one direction only. A row sum can exceed 1. Such rows
 *       are counted and reported with a warning.
 */
ViewFactorMatrix computeMonteCarlo(
    const std::shared_ptr<ptm::Mesh>& mesh,
    RTCDevice device,
    RTCScene scene,
    const RadiationConfig& config,
    int rays_per_face,
    const std::array<double, 3>& scene_origin_shift = {{0.0, 0.0, 0.0}});

}  // namespace radiation
