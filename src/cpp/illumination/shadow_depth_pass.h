/**
 * @file shadow_depth_pass.h
 * @brief Shadow depth: per face and output epoch, the greatest height above the surface at which no part of the Sun is visible.
 *
 * Height is taken along the local vertical, the unit vector from the body center through the
 * face centroid (the mesh frame is body-centered), not along the face normal. This is the vertical
 * along which ptm_flux_cube_geom places its cubes, and it needs no site frame.
 *
 * The quantity is the umbral ceiling: the visible solar fraction is zero at that height and a
 * sliver of the limb shows one step above it. The Sun is a disk of angular radius theta_sun (about
 * 0.267 deg at 1 AU), so a single ray to the disk center is not enough. Behind an occluder of height
 * Z at horizontal distance d, with the Sun at elevation eps, the ceiling is
 * h* = max(0, Z - d tan(eps + theta_sun)). Leaving out theta_sun changes it by about
 * d sec^2(eps) theta_sun, 0.19 m at d = 20 m and eps = 45 deg, about ten times the default resolution.
 *
 * The pass runs after the illumination phase, from the arrays that all illumination routes
 * (single-face, CPU batch, GPU batch) fill, so it does not depend on the route. Ray casting, the
 * resolved ray tnear and the scene offset are supplied by the caller, so the module can be tested
 * on synthetic geometry without Embree, SPICE or a GPU. Missing or inconsistent inputs are errors.
 *
 * @note The batched occlusion path takes its ray tnear from the distance to the scene origin,
 *       max(1e-6 r, 0.01) in mesh units. With the scene origin offset applied this is the 1 cm
 *       floor on a meter mesh. Without it r is the body radius (1.737e6 m on the Moon) and every
 *       ray would skip the first 1.74 m of terrain. The pass therefore requires the offset, prints
 *       the resolved tnear, and stops if tnear > h_max_m/100.
 */
#ifndef PTM_SHADOW_DEPTH_PASS_H
#define PTM_SHADOW_DEPTH_PASS_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace ptm {
namespace shadowdepth {

// Values of the per-face, per-epoch field (float32):
//   0.0f        the Sun is at least partly visible at the surface
//   finite > 0  the umbral ceiling above the surface along the vertical [m]
//   +inf        no clear height at or below h_max_m. Inside a permanently shadowed region this is
//               most of the field. Its share is reported in shadow_unresolved_frac.
//   NaN         the face was not evaluated at this epoch
constexpr float kUnresolved = std::numeric_limits<float>::infinity();

/// Inputs of runShadowDepthPass(). Pointers are borrowed and must outlive the call.
struct PassInputs {
    // --- geometry, in the mesh frame (body-centered) and mesh units -------
    const std::vector<std::array<double, 3>>* face_centers = nullptr;
    // Normals are used only by the comparison with direct_solar, to separate the
    // face-epochs where the two fields differ by definition (a facet tilted away
    // from the Sun under a clear sky has no direct flux, while a person standing
    // on it is in sunlight). They do not enter the height search.
    const std::vector<std::array<double, 3>>* face_normals = nullptr;
    size_t n_faces = 0;

    // --- time axis --------------------------------------------------------
    // The same (times, time_strings) pair given to writeTimeStepsFile. A grid
    // rebuilt from start_time + i*dt can drift from the output epochs.
    const std::vector<double>* times = nullptr;
    const std::vector<std::string>* time_strings = nullptr;
    int equilibration_steps = 0;
    int total_time_steps = 0;

    // --- ephemeris, indexed by absolute step (equilibration included) [km] -
    const std::vector<std::array<double, 3>>* sun_positions = nullptr;
    // Kilometers per mesh unit: 1e-3 for meter meshes (lunar and Europa DEMs),
    // 1 for kilometer meshes (asteroid shape models). sun_positions is in km, and
    // without this factor every ray would point into the ground.
    double mesh_to_km = 1.0;
    // Solar radius [km], > 0. A point sun would give the penumbral ceiling, a
    // smaller number at every face.
    double solar_radius_km = 0.0;
    int solar_disk_samples = 128;   // refinement directions when all five probes are blocked

    // --- the engine's direct solar flux, for the consistency check -------
    // Flat, indexed [f*total_time_steps + t] with t the absolute step. Optional.
    // If null, the manifest records that the check did not run.
    const std::vector<double>* direct_solar = nullptr;

    // --- the height search --------------------------------------------------
    // A march upward from the surface to the first clear rung, then bisection
    // inside that bracket. Bisection alone assumes one transition from blocked
    // to clear, and under an overhang it can converge on the wrong one. The
    // march finds the top of the umbral column that starts at the surface.
    // Heights are added to face centers in mesh units, so they are meters only
    // on a meter mesh.
    double h_max_m = 5.0;      // search ceiling [m]
    int march_steps = 16;      // rung spacing h_max/16 = 0.3125 m at the defaults
    int bisect_rounds = 4;     // final bracket h_max/256 = 0.0195 m at the defaults
    // The h = 0 rung is taken this far above the centroid along the vertical [m],
    // so the facet's own plane does not decide it. It is the 1 cm scale of the
    // engine's ray offset (calculateSafeRayOffset), and heights above it are
    // used as given.
    double surface_offset_m = 0.01;

    // --- ray casting, supplied by the caller -----------------------------
    // Required. Fills blocked with one byte per ray (nonzero = occluded).
    // Batched because the pass casts of order 1e8 rays, where a single-ray probe
    // (as in the flux-cube pass) would be too slow.
    std::function<void(const std::vector<std::array<double, 3>>& origins,
                       const std::vector<std::array<double, 3>>& directions,
                       std::vector<uint8_t>& blocked)> occluded_batch;
    // True if the ray scene has its origin offset applied (required, see the
    // file note)
    bool scene_has_offset = false;
    // The tnear the batched path uses for a representative origin in this scene,
    // in mesh units. Required (>= 0), printed, and limited to h_max_m/100.
    double resolved_tnear_m = -1.0;

    // --- output ------------------------------------------------------------
    std::string output_dir;         // run directory
    bool write_frames = true;       // shadow_depth/shadow_depth_<index>.bin (>= 6 digits)
    bool write_raw_stats = false;   // statistics/_raw side files for chunk merge
    std::string provenance_json;    // JSON object copied into the manifest as is
    // Overhang audit: about this many faces and epochs, on a fixed stride, are
    // re-scanned at every rung above the first clear one. A full audit would
    // about double the rays. The failures are reported in the manifest.
    int monotonicity_faces = 10000;
    int monotonicity_epochs = 10;
};

/**
 * @brief Compute the shadow depth field for every face and output epoch and write it.
 *
 * Writes shadow_depth/shadow_depth_<index>.bin per epoch (if write_frames), the window statistics
 * statistics/shadow_depth_{avg,max,min}.bin, shadow_lit_frac.bin and shadow_unresolved_frac.bin,
 * the chunk-merge sums in statistics/_raw (if write_raw_stats), and last the manifest
 * statistics/shadow_depth.json, whose presence marks the outputs complete.
 *
 * @param in   Inputs (see PassInputs)
 * @param err  On failure, the reason, which the caller reports as a fatal error
 * @return true on success.
 */
bool runShadowDepthPass(const PassInputs& in, std::string& err);

}  // namespace shadowdepth
}  // namespace ptm

#endif  // PTM_SHADOW_DEPTH_PASS_H
