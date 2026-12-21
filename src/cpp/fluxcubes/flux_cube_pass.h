/**
 * @file flux_cube_pass.h
 * @brief Engine pass that fills the flux cubes from the converged solution.
 *
 * The pass runs once, after the radiation coupling loop has converged and
 * before the location export. It is not run inside the loop: there the band
 * series are blended between iterations ((1 - w) old + w new), so they are not
 * the radiosity of any one state, and the loop has two dispatch routes
 * (single time step and the multi-GPU pool) that both write the same series by
 * the time the loop ends.
 *
 * Ray casting, the primary-body physics, the solar constant and the incidence
 * albedo are passed in as the engine's own functions, so the pass uses the
 * same physics as the run and can be tested on synthetic geometry without
 * SPICE or an illumination model. A missing cache, a cache that does not match
 * the run, a gray (not band-separated) radiosity solve, a facet whose radiosity
 * cannot be reconstructed, or a missing ray tracer stops the pass with a reason.
 */
#ifndef PTM_FLUX_CUBE_PASS_H
#define PTM_FLUX_CUBE_PASS_H

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <cstddef>

namespace ptm {
namespace fluxcubes {

/// Everything the flux-cube pass reads. Pointers are not owned.
struct PassInputs {
    // Cache and the identity of the run's mesh. A mismatch stops the pass.
    std::string cache_file;
    double geomhash_core = 0.0;     // sum_i (A_i + (i+1) A_i 1e-9) over the core facets
    size_t n_faces_core = 0;
    /// FNV-1a 64-bit hash of the occluder PLY this run uses. The ring changes
    /// every sky fraction, so a cache built with another ring does not match.
    /// 0 if the caller could not compute it, and the check is then skipped
    /// with a message.
    uint64_t ring_hash = 0;

    /// Output epochs: the same times (ephemeris time [s past J2000]) and
    /// time_strings that were written to time_steps.txt for this run. They are
    /// not in general start_time + i dt, so they must not be recomputed.
    const std::vector<double>* times = nullptr;
    const std::vector<std::string>* time_strings = nullptr;
    int equilibration_steps = 0;
    int total_time_steps = 0;

    // Fields indexed by absolute step t, with equilibration steps first
    /// Direct solar flux [W m^-2], flat with stride total_time_steps:
    /// element f total_time_steps + t. The stride is the total step count, not
    /// the output count.
    const std::vector<double>* direct_solar = nullptr;
    const std::vector<std::vector<double>>* surface_temps = nullptr;          // [f][t] [K]
    /// Absorbed indirect visible and infrared flux [W m^-2], [f][t], from the
    /// band-separated radiosity solve
    const std::vector<std::vector<double>>* indirect_solar_series = nullptr;
    const std::vector<std::vector<double>>* indirect_ir_series = nullptr;

    // Per-facet properties
    std::vector<double> emissivity;    // Emissivity the solver used
    std::vector<double> bond_albedo;   // Diffuse (Bond) albedo of the solve (setSolarAlbedo)

    // Ephemeris indexed by absolute step, body-centered [km]
    const std::vector<std::array<double, 3>>* sun_positions = nullptr;
    const std::vector<std::array<double, 3>>* primary_positions = nullptr;
    /// Primary radius [km]. 0 treats the primary as a point source (recorded in the JSON).
    double primary_radius_km = 0.0;
    int primary_disk_samples = 128;    // Points on the primary's disk per cube and epoch
    /// Factor from mesh coordinates to km: 1e-3 for meshes in meters (DEM
    /// meshes), 1 for meshes in km (asteroid shape models). The ephemerides are
    /// in km. A wrong factor places the primary in the wrong direction, every
    /// disk sample is then occluded, and the primary fluxes are zero with no
    /// error.
    double mesh_to_km = 1.0;

    // Engine functions
    /// occluded(origin, unit_direction): true when terrain blocks the ray.
    /// Required. The pass stops if it is null.
    std::function<bool(const std::array<double, 3>&, const std::array<double, 3>&)> occluded;
    /// Body-sphere test for an open mesh: body_blocks(origin, unit_direction)
    /// is the engine's direct-solar test against the sphere of radius R_occ
    /// (IlluminationModel::probeBodySphereBlocks), false on a closed mesh. It is
    /// applied before occluded to every Sun and primary ray, since an open mesh
    /// has no geometry below its terrain. Null: no sphere test (closed bodies,
    /// synthetic tests).
    std::function<bool(const std::array<double, 3>&, const std::array<double, 3>&)> body_blocks;
    /// R_occ in mesh units, 0 for none. Used only by the horizon check and the
    /// provenance record, never in a flux.
    double body_sphere_radius = 0.0;
    /// The engine's solarConstForStep(t, S) with S bound: solar flux on a
    /// surface facing the Sun at step t [W m^-2].
    std::function<double(int)> solar_const;
    /// The engine's applyIncidenceAlbedo(base_A, direct_flux, S) with the
    /// two-band source-albedo coefficients bound. Null: the Bond albedo is used
    /// for the direct beam too, and the JSON records source_albedo as
    /// bond_fallback.
    std::function<double(double, double, double)> source_albedo;
    /// The engine's primary-body thermal flux (mean_cos, distance [km]) [W m^-2].
    /// It takes mean_cos, the sum of max(0, n.d) over the unoccluded disk samples
    /// divided by the number of all samples, not a normal.
    std::function<double(double, double)> primary_heating;
    /// The engine's primary-body reflected flux (mean_cos, unit direction to
    /// the primary, Sun position [km], primary position [km], distance [km]) [W m^-2].
    std::function<double(double, const std::array<double, 3>&,
                         const std::array<double, 3>&,
                         const std::array<double, 3>&, double)> primary_reflected;

    // Output
    std::string output_dir;            // Run directory. Files go to output_dir/flux_cubes/.
    /// File stem inside flux_cubes/, without extension. The default gives
    /// flux_cubes/flux_cubes.fcb and flux_cubes/csv/. A run that reads caches
    /// at several heights gives each pass its own stem. Each .fcb records its
    /// height in the header and the JSON.
    std::string output_stem = "flux_cubes";
    bool write_binary = true;
    bool write_csv = true;
    int  write_csv_max_cubes = 0;      // 0 = every cube. Ignored if the cache has named locations.
    int  shadow_probe_rays = 5;        // 1 = center only, >= 5 = center and four points at +-edge/2
    /// Solar radius [km] for the finite solar disk, 0 for a point Sun (recorded
    /// in the JSON). The disk, about 0.27 deg in angular radius at 1 AU, spreads
    /// a shadow edge over a penumbra 2 d tan(alpha) wide at distance d from the
    /// occluder (about 9 cm at 10 m, perpendicular to the rays, and wider on the
    /// ground at low Sun), so a point Sun gives 0 or 1 where the disk is partly
    /// visible.
    double solar_radius_km = 0.0;
    int    solar_disk_samples = 128;   // Disk directions traced when the probe is split
    std::string provenance_json;       // Run provenance (JSON), copied into the output JSON
    /// Location names in the configuration. The pass stops if the cache lacks
    /// any of them, since the cache, not the configuration, fixes the cubes.
    /// Empty: no check.
    std::vector<std::string> expected_location_names;
    /// Configured positions of those names. Each entry with has_lat_lon is
    /// compared with its CubeRecord, with the site-frame offset recomputed from
    /// latitude and longitude by the geometry tool's formula, and the pass
    /// stops beyond kLocationTolM. height_m and edge_m are compared when given
    /// (> 0) and compare_location_size is true. This catches a location moved
    /// in the configuration without rebuilding the cache.
    struct ExpectedLocation {
        std::string name;
        bool has_lat_lon = false;
        double lat_deg = 0.0;
        double lon_deg = 0.0;
        double height_m = -1.0;   // <= 0 => not stated by the config
        double edge_m = -1.0;     // <= 0 => not stated by the config
    };
    std::vector<ExpectedLocation> expected_locations;
    /// False when the run reads caches at several heights. One configured
    /// height_m cannot match every pass, so height_m and edge_m are then not
    /// compared (with a message). Positions are always compared.
    bool compare_location_size = true;
};

/// Horizontal tolerance between a named location's configured position and
/// its cached position [m]. Both come from the same formula, so equal
/// coordinates agree to round-off.
constexpr double kLocationTolM = 0.01;
/// Tolerance on a configured height_m or edge_m [m]. edge_m is float32 in the cache.
constexpr double kLocationSizeTolM = 1.0e-4;

/**
 * @brief Evaluate the flux cubes over the output epochs and write the products.
 *
 * For each output step t = equilibration_steps + k, the radiosities of the
 * facets the cubes see are reconstructed from the run's absorbed fluxes (see
 * radiation/radiosity_reconstruction.h), and each face of each cube receives
 *   direct:       V_sun S(t) max(0, n.s),
 *   terrain_vis:  sum_j F_j B_vis,j,   terrain_ir: sum_j F_j B_ir,j,
 *   primary_refl and primary_ir from the engine's primary-body functions,
 * with V_sun the visible fraction of the solar disk averaged over the shadow
 * probes. Writes output_dir/flux_cubes/<stem>.fcb (flux_cube_format.h), one CSV
 * per cube, and appends the body-sphere record to output_dir/provenance.txt.
 *
 * @param in   Inputs. See PassInputs.
 * @param err  Receives the reason on failure.
 * @return false on any failure. The caller reports err and stops the run.
 */
bool runFluxCubePass(const PassInputs& in, std::string& err);

}  // namespace fluxcubes
}  // namespace ptm

#endif  // PTM_FLUX_CUBE_PASS_H
