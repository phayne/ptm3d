#pragma once

/**
 * @file face_selection.h
 * @brief Helper functions that classify mesh faces by horizon, illumination
 *        history or depression depth.
 *
 * The FaceSelector class is declared in radiation_exchange.h. None of the
 * functions here is called elsewhere in the engine.
 */

#include "radiation_config.h"
#include "radiation_exchange.h"

namespace radiation {

/**
 * @brief Highest horizon of each face, by ray tracing.
 *
 * For each of num_azimuth_samples azimuths, the elevation of the horizon above
 * the facet plane is found by bisection on 0-90 deg, stopping when the bracket
 * is under 1 deg (about 0.7 deg after seven halvings). The returned value is
 * the lower end of the bracket, maximized over azimuth. Rays start 0.01 mesh
 * units above the centroid. Normals are taken from the vertex winding and
 * turned away from the origin, so the mesh must be body-centered.
 *
 * @param mesh                 Triangulated mesh
 * @param embree_device        Not used
 * @param embree_scene         Committed Embree scene of @p mesh (RTCScene), in
 *                             mesh coordinates. Null gives all zeros.
 * @param num_azimuth_samples  Number of azimuths
 * @return Horizon elevation per face [deg], relative to the facet plane, not
 *         from the local horizontal.
 */
std::vector<double> computeHorizonAngles(
    const std::shared_ptr<ptm::Mesh>& mesh,
    void* embree_device,
    void* embree_scene,
    int num_azimuth_samples = 36);

/**
 * @brief Faces whose illumination never exceeds a threshold.
 *
 * @param illumination_series  Per face, the illumination time series (faces
 *                             with an empty series are skipped)
 * @param threshold            Largest value counted as dark, in the units of
 *                             the series
 * @return Indices of faces dark at every time step.
 */
std::vector<int> findPermanentlyShadowedFaces(
    const std::vector<std::vector<double>>& illumination_series,
    double threshold = 1e-6);

/**
 * @brief Faces lying below the mean radius by more than a fraction of it.
 *
 * A face is selected if (R_mean - R_i)/R_mean > depth_threshold, with R_i the
 * distance of its centroid from the origin and R_mean the mean over all faces.
 * The mesh must be body-centered.
 *
 * @param mesh             Triangulated mesh, not empty
 * @param depth_threshold  Fractional depth below the mean radius
 * @return Indices of the selected faces.
 */
std::vector<int> findDepressionFaces(
    const std::shared_ptr<ptm::Mesh>& mesh,
    double depth_threshold = 0.1);

} // namespace radiation
