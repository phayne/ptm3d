#pragma once
#include <cstddef>
#include <cstdint>
#include <atomic>
#include <vector>
#include <string>
#include <array>
#include <memory>
#include <map>
#include <functional>
#include <limits>
#include <iostream>
#include "../constants/physics_constants.h"
#include "../thermal/thermal_model.h"
#include "../mesh/mesh_utils.h"
#include "../radiation/horizon_field.h"
#include "solar_disk_chord.h"
#include "primary_disk.h"   // PrimaryPhotometry (member below)

// Add these Embree headers
#include <embree4/rtcore.h>
#include <embree4/rtcore_ray.h>

// Forward declarations for Embree
typedef struct RTCDeviceTy* RTCDevice;
typedef struct RTCSceneTy* RTCScene;

// GPU BVH ray tracer forward declarations
#ifdef PTM_GPU_OPENCL
namespace gpu {
namespace opencl {
    class BVHBuilder;
    class BVHRayTracer;
    class BVHGPUPool;
}
}
#endif

// Forward declarations for orbital mechanics
namespace orbital {
    class KeplerianPropagator;
    class BodyFixedFrame;
    struct GenericBody;
}

namespace ptm {

class IlluminationModel {
public:
    // Constructor and destruction
    IlluminationModel(bool debug_output = false);
    ~IlluminationModel();

    void setUseGeometricHorizon(bool enable) { use_geometric_horizon_ = enable; }

    // local-horizon (skyline) culling of the grazing DIRECT-sun shadow. Default OFF
    // (byte-identical). Mirrors setUseGeometricHorizon. Also settable via env
    // PTM_ILLUM_HORIZON_CULL=1 (+ PTM_ILLUM_HORIZON_SLACK_DEG / _CELL_SCALE tunables), read in
    // initializeScene. CPU illumination path only (warns if GPU ray tracing is active).
    void setHorizonCull(bool enable) { use_horizon_cull_ = enable; }
    void setHorizonSlackDeg(double deg) { horizon_slack_deg_ = deg; }
    void setHorizonCellScale(double s) { horizon_cell_scale_ = s; }

    // Shadow-ray rise-epsilon P1: topological self-skip for the grazing DIRECT-sun shadow ray. When enabled, the CPU
    // occlusion test starts the ray AT the face (eps_n=eps_d=0, tnear=0) and skips the source face +
    // its <= selfskip_rings_ edge-neighbors by primID (an iterative rtcIntersect1 re-trace) instead
    // of relying on a large geometric ray-origin offset, so a real mm-scale local rim occluder is
    // detected rather than hopped by the 1 cm offset. Default OFF -> byte-identical. Also settable
    // via env PTM_ILLUM_TOPO_SELFSKIP=1 (+ PTM_ILLUM_SELFSKIP_RINGS=<n>), read in initializeScene.
    // CPU illumination path only (warns if GPU ray tracing is active).
    void setTopoSelfSkip(bool enable) { use_topo_selfskip_ = enable; }
    void setSelfSkipRings(int rings) { if (rings >= 1) selfskip_rings_ = rings; }

    // Shadow-ray rise-epsilon: the physical self-relief discriminator for the grazing DIRECT-sun shadow
    // ray. When enabled, the CPU occlusion test marches from the TRUE face centroid (eps_n=eps_d=0,
    // tnear~0, NO metric offset, NO ring skip) and rejects a hit as self-relief iff its out-of-plane
    // rise dz = (P_hit - c_src)*n_src is below a facet-scaled floor h_eps = rise_keps_ * local_edge(src);
    // the FIRST hit rising >= h_eps out of the source tangent plane is a real occluder. Separates the
    // ~0.12 mm coplanar self-relief from the ~2.47 mm real rim occluder the 1 cm offset hops.
    // Resolution-independent (h_eps scales with the facet, so polar-site m-DEM occluders are always
    // kept). Independent of the topological self-skip flag. Default OFF -> byte-identical. Also settable
    // via env PTM_ILLUM_RISE_EPS=1 (+ PTM_ILLUM_RISE_KEPS=<k>), read in initializeScene. CPU path only
    // (warns if GPU ray tracing is active).
    void setRiseEps(bool enable) { use_rise_eps_ = enable; }
    // illumination.solar_disk_scheme (Fermi solar-disk spec 2026-11-05): "legacy" (default; the
    // center-ray rule, byte-identical to earlier engines), "chord" or "reference"
    // (validation only). Returns false for an unknown name. CPU batch direct solar only: a non-legacy
    // scheme routes direct solar off the GPU tracer with a warning.
    enum class SolarDiskScheme { Legacy, Chord, Reference };
    bool setSolarDiskScheme(const std::string& name);
    SolarDiskScheme solarDiskScheme() const { return solar_disk_scheme_; }
    static std::string solarDiskSchemeName(SolarDiskScheme s);
    // provenance.txt lines: the scheme and, for a non-legacy scheme, its face-frame class counts.
    std::string solarDiskProvenanceBlock() const;
    // illumination.solar_limb_darkening: "none" (uniform disk, default) or "neckel_labs" (bolometric
    // Neckel & Labs 1994 law, solar_disk_chord.h). Redistributes brightness across the disk; the disk
    // total is unchanged. Honored only by the non-legacy solar_disk_scheme values. false = unknown name.
    bool setSolarLimbDarkening(const std::string& name);
    // Results-changing chord speedups, default off (each prints a notice and lands in provenance):
    //   illumination.solar_disk_chord_check_adaptive_n = N > 0: when every screen probe lies on the side
    //       of the fitted edge the fit predicts, check the fit with N points instead of 128 (else 128).
    //   illumination.solar_disk_chord_fallback_n = N (default 1024): fallback Hammersley sample count.
    // Returns false for an out-of-range value. Effective only under solar_disk_scheme = chord.
    bool setSolarDiskChordCheckAdaptiveN(int n);
    bool setSolarDiskChordFallbackN(int n);
    //   illumination.solar_disk_chord_temporal = delta > 0 (disk radii): bracket each column's edge search
    //       around the edge extrapolated from the face's two previous frames (see the .cpp).
    bool setSolarDiskChordTemporal(double delta);
    const std::string& solarLimbDarkening() const { return solar_limb_darkening_; }
    void setRiseKeps(double k) { if (k > 0.0) rise_keps_ = k; }

    // interior-hole seal for the grazing DIRECT-sun shadow. Small INTERIOR boundary-edge loops
    // in the core mesh (missing triangles / T-junction cracks -- NOT the outer patch perimeter) let a
    // low grazing sun thread through to shadowed floor faces via the finite-disk penumbra path, a
    // spurious "flash" the rise-epsilon / true-normal fixes cannot touch (it is a mesh topology defect,
    // not an occlusion-verdict error). When enabled, initializeScene() triangulates each small interior
    // boundary loop and appends the fill triangles to the shadow BVH (occluder-only, like the ring);
    // the standard occlusion then blocks the threaded rays. Default OFF -> byte-identical (no fill).
    // Also settable via env PTM_ILLUM_SEAL_HOLES=1, read in initializeScene.
    void setSealInteriorHoles(bool enable) { seal_interior_holes_ = enable; }

    // Setup and configuration
    void setMeshResolution(int resolution);
    void setTimeSteps(int steps);
    void setAlbedo(double albedo);

    // Supply an externally-built, possibly non-uniform ephemeris-time grid.
    // When set (non-empty), calculateIllumination / calculateIlluminationFromMesh
    // populate times_, time_strings_, sun_positions_, primary_positions_ from
    // these ETs instead of the internal uniform grid. Size must equal time_steps_.
    // Used for decoupled equilibration/output cadences.
    void setExternalTimeGrid(const std::vector<double>& ets_tdb);
    void clearExternalTimeGrid();
    bool hasExternalTimeGrid() const { return !external_ets_.empty(); }
    void setKernelsPath(const std::string& path) {
        kernels_path_ = path;
        kernels_path_explicit_ = true;
        kernels_path_resolved_ = false;   // re-report with this rung on top
    }

    // Every directory the SPICE kernel-resolution ladder considered, in order,
    // with the source of each rung and which one was taken. Populated by
    // initialize_spice(); empty before the first call.
    //
    // Exposed because the failure this diagnoses happens LATER and ELSEWHERE:
    // a run whose kernel directory carries no leapseconds kernel dies in
    // str2et_c with a bare SPICE(NOLEAPSECONDS), several screens after the one
    // line that named the directory. The report lets that message name every
    // location that was searched instead of only the fetch command.
    static const std::string& spiceKernelSearchReport();

    // Set the target body (e.g., "EUROPA", "MOON")
    void setTargetBody(const std::string& body_name) {
        target_body_name_ = body_name;
        // Update reference frame automatically
        target_body_frame_ = "IAU_" + body_name;
        // Update SPICE ID via lookup function
        target_body_id_ = getSpiceIdForBody(body_name);
    }

    // Set the target body using a planetary body enum
    void setMetaKernel(const std::string& filename) {
        meta_kernel_filename_ = filename;
    }
    
    // Add getter for meta-kernel filename
    std::string getMetaKernel() const {
        return meta_kernel_filename_;
    }

    // Set the primary body (e.g., "JUPITER", "EARTH") 
    void setPrimaryBody(const std::string& body_name) {
        primary_body_name_ = body_name;
        
        // CRITICAL: Update the primary_is_sun_ flag and radius
        if (body_name == "SUN") {
            primary_is_sun_ = true;
            primary_radius_ = constants::SUN_RADIUS;
        } else {
            primary_is_sun_ = false;
            
            // Set the appropriate radius for non-Sun primaries
            if (body_name == "JUPITER") {
                primary_radius_ = constants::JUPITER_RADIUS;
            } else if (body_name == "EARTH") {
                primary_radius_ = constants::EARTH_RADIUS;
            } else if (body_name == "SATURN") {
                primary_radius_ = constants::SATURN_RADIUS;
            } else if (body_name == "MARS") {
                primary_radius_ = constants::MARS_RADIUS;
            } else {
                // Default to Earth for unknown bodies
                primary_radius_ = constants::EARTH_RADIUS;
                std::cerr << "Warning: Unknown primary body '" << body_name 
                        << "', using Earth radius as default" << std::endl;
            }
        }
        refreshPrimaryPhaseLaw();
        
        // // Debug output to confirm
        // std::cout << "setPrimaryBody: " << body_name 
        //         << " (is_sun=" << (primary_is_sun_ ? "true" : "false")
        //         << ", radius=" << primary_radius_ << ")" << std::endl;
    }

    // Set both target and primary bodies using a planetary body enum
    void setPlanetaryBody(thermal::PlanetaryBody body);

    // Configure from a generic body definition (uses Keplerian propagation)
    void setGenericBody(const orbital::GenericBody& body);

    // Check if using Keplerian propagation (vs SPICE)
    bool isKeplerian() const { return use_keplerian_; }

    // Check if a primary body is configured
    bool hasPrimaryBody() const { return has_primary_body_; }

    // Get the albedo for the specific planetary body
    double getAlbedo() const { return albedo_; }
    
    // Helper function to get SPICE ID for a body
    static std::string getSpiceIdForBody(const std::string& body_name);
    
    // Get current target and primary body names
    std::string getTargetBodyName() const { return target_body_name_; }
    std::string getPrimaryBodyName() const { return primary_body_name_; }

    /**
     * Calculate illumination for a mesh
     * @param mesh_vertices Vector of 3D point coordinates (x,y,z)
     * @param mesh_faces Vector of face indices (triplets)
     * @param start_time Starting time in ISO format
     * @param duration_days Simulation duration in Earth days
     * @return True if calculation was successful
     */

    bool calculateIlluminationFromMesh(
        const std::shared_ptr<Mesh>& mesh,
        const std::string& start_time,
        double duration_days);

    bool calculateIllumination(
        const std::vector<std::array<double, 3>>& mesh_vertices,
        const std::vector<std::array<int, 3>>& mesh_faces,
        const std::string& start_time,
        double duration_days
    );
    
    bool calculateIlluminationOptimized(
        const std::vector<std::array<double, 3>>& mesh_vertices,
        const std::vector<std::array<int, 3>>& mesh_faces,
        const std::string& start_time,
        double duration_days);
    
    /**
     * Calculate illumination for specific locations
     * @param locations Vector of latitude/longitude pairs (degrees)
     * @param start_time Starting time in ISO format
     * @param duration_days Simulation duration in Earth days
     * @return Map of location index to illumination time series
     */
    std::map<int, std::vector<double>> calculateLocationIllumination(
        const std::vector<std::pair<double, double>>& locations,
        const std::string& start_time,
        double duration_days
    );
    
    // Access results
    const std::vector<double>& getIllumination() const;
    const std::vector<double>& getTimes() const;
    const std::vector<std::string>& getTimeStrings() const { return time_strings_; }
    std::vector<std::pair<double, double>> getIlluminationForFace(int face_idx) const;
    std::vector<std::array<double, 3>> getSunPositions() const;
    std::vector<std::array<double, 3>> getPrimaryPositions() const;
    
    bool loadPositionsFromFile(const std::string& filename);
    bool initialize_spice(bool verbose = false);
    double convertTimeToET(const std::string& time_str);
    std::array<double, 3> getSunPosition(double et);
    std::array<double, 3> getPrimaryPosition(double et);

    // ----------------------------------------------------------------------
    // Ephemeris provenance
    // ----------------------------------------------------------------------
    // getSunPosition() falls back to Keplerian propagation whenever spkpos_c
    // fails -- typically an epoch outside the loaded SPK's coverage. That
    // fallback used to emit nothing at all: a run could be 100 % Keplerian,
    // exit 0, write non-degenerate temperatures and record
    // `ephemeris_source: spice` in its provenance, with the startup banner's
    // "Keplerian fallback: enabled" (a statement of AVAILABILITY) the only
    // related line in the log. 14 of 15 Justitia SPICE runs were exactly that,
    // and on Bennu the cost was measured at up to 24 K.
    //
    // Two halves, because neither alone is sufficient: the counter catches a
    // run whose window is only PARTLY covered, the pre-check catches a config
    // before it burns the wall clock.
    struct EphemerisFallbackReport {
        bool        spice_mode      = false;  // false = configured Keplerian; the
                                              // rest of this struct is then moot
        long long   sun_queries     = 0;      // getSunPosition() calls in SPICE mode
        long long   sun_fallbacks   = 0;      // ...of which the fallback served
        // ET span actually served by Kepler. Seeded to the empty interval so
        // the accumulator needs no first-time branch; `sun_fallbacks > 0` is
        // the only "is this span real?" test, rather than a second flag that
        // could disagree with the count.
        double      fallback_et_min =  std::numeric_limits<double>::infinity();
        double      fallback_et_max = -std::numeric_limits<double>::infinity();
        bool        have_coverage   = false;  // spkcov_c succeeded for this body
        double      coverage_et_min = 0.0;
        double      coverage_et_max = 0.0;
        bool        have_window     = false;  // run window as pre-checked
        double      window_et_min   = 0.0;
        double      window_et_max   = 0.0;
        bool        coverage_checked = false; // checkSpkCoverage() was called
        bool        window_covered   = false;
    };
    const EphemerisFallbackReport& ephemerisFallbackReport() const {
        return ephemeris_report_;
    }

    // Compare the loaded SPK coverage for the target body against the run
    // window [et_start, et_end] (which must already INCLUDE the equilibration
    // prefix -- spin-up integrates before start_time, and that is precisely
    // where an earlier HORIZONS fetch found every epoch falling outside a forward-only kernel).
    //
    // Returns true when the run may proceed. Warns and returns true when the
    // window is not covered and `strict` is false; prints the same coverage
    // line and returns FALSE when `strict` is true. A configured-Keplerian run
    // returns true without printing: there is no SPK to check.
    bool checkSpkCoverage(double et_start, double et_end, bool strict);

    // One line at end of run: how many epochs the fallback actually served.
    // Silent for a configured-Keplerian run (nothing was substituted) and for
    // a SPICE run with zero engagements it prints the clean verdict, because
    // "the log said nothing" is what made the Justitia SPK coverage gap invisible.
    void reportEphemerisFallback() const;

    // `key=value` lines for provenance.txt, in the same shape the file already
    // uses. Built here rather than in the caller so the UTC formatting stays in
    // the one translation unit that links CSPICE.
    std::string ephemerisProvenanceBlock() const;

    // `key=value` lines for provenance.txt: whether GPU illumination was
    // requested, how many direct-solar passes it actually traced, and the
    // first pass that fell back to the CPU path and why. Empty when the GPU
    // tracer was never requested.
    std::string gpuIlluminationProvenanceBlock() const;

    static std::array<double, 3> cartesianFromLatLon(double lat, double lon, double radius = 1.0);
    static std::pair<double, double> latLonFromCartesian(double x, double y, double z);

    const std::vector<double>& getPrimaryIRFlux() const {
        return primary_ir_values_;
    }

    std::vector<std::pair<double, double>> getPrimaryIRFluxForFace(int face_idx) const;

    // Add these to the public methods
    void setIncludePrimaryReflection(bool include) { include_primary_reflection_ = include; }
    bool getIncludePrimaryReflection() const { return include_primary_reflection_; }

    // illumination.primary_phase_function: the phase law of the primary's
    // reflected light (primary_disk.h). "auto" (default), "lambert" or
    // "earth_empirical". Returns false for any other name (the caller makes
    // that fatal). `force_any_primary` lets earth_empirical run on a primary
    // other than Earth; without it primaryPhaseFunctionRefusal() refuses.
    bool setPrimaryPhaseFunction(const std::string& name, bool force_any_primary);
    // The law names setPrimaryPhaseFunction accepts (one list, used by main too).
    static bool isKnownPrimaryPhaseFunction(const std::string& name);
    // The law actually applied to the configured primary ("lambert" or
    // "earth_empirical"): "auto" resolved, see the DEFAULT SWITCH in the .cpp.
    std::string primaryPhaseFunctionResolved() const;
    // Empty when the configured law fits the configured primary; otherwise the
    // reason it does not. Call after setPlanetaryBody / setGenericBody.
    std::string primaryPhaseFunctionRefusal() const;
    // provenance.txt lines: requested and resolved law, A_B, p, q, coefficients.
    std::string primaryPhaseFunctionProvenanceBlock() const;

    // Arm the per-face primary-disk ray budget (primary_disk.h). `emissivity`
    // and `floor_flux_w_m2` are the body's surface emissivity and deep-heat
    // flux Qb -- the same pair the thermal solver's own T_geo comes from, so
    // the floor the budget prices against is the floor the temperature field
    // actually has. Call it before calculateIllumination*; a non-positive Qb
    // leaves the budget unreachable everywhere, which is the pre-2026-08-16
    // behavior and is announced once.
    void setPrimaryDiskBudget(double emissivity, double floor_flux_w_m2);

    // Getter methods for component values
    const std::vector<double>& getDirectSolarValues() const { return direct_solar_values_; }
    // Cadence advisor probe (thermal/cadence_advisor.h). For each face, over the sampled sun positions
    // [km, body frame] at which the sun is above the face's own plane: the smallest angular size
    // delta_i = l_b / d_b [rad] of a blocking CORE triangle (mean edge l_b, distance d_b); pi when the only
    // blocks are by another geometry (ring, seam curtain), whose size is not measured; +inf where no sample
    // is blocked. Read-only on the scene; CPU Embree only (empty vector when there is no CPU scene). Not
    // used by any illumination result; the advisor uses only "occluded or not".
    std::vector<float> probeBlockerAngles(const std::vector<std::array<double, 3>>& face_centers,
                                          const std::vector<std::array<double, 3>>& face_normals,
                                          const std::vector<std::array<double, 3>>& sun_positions_km) const;
    const std::vector<double>& getPrimaryReflectedValues() const { return primary_reflected_values_; }

    // Add a setter for debug output
    void setDebugOutput(bool enabled) { debug_output_enabled_ = enabled; }

    // New setter method for controlling progress bar visibility
    void setShowProgress(bool show) { show_progress_ = show; }

    /**
     * Register occluder-only geometry (e.g. a coarse LOLA ring/annulus
     * surrounding the SfS core). These triangles are appended to the
     * ray-tracing BVH so distant topography shadows the core, but are
     * NOT thermally solved, NOT in the radiosity matrix, and NOT output —
     * they exist only to block direct-solar rays. Must be called BEFORE
     * initializeScene()/calculateIlluminationFromMesh(). Empty = no-op
     * (the core-only path is then byte-identical to before).
     *
     * CPU (Embree) feature: this only sets occluder_vertices_/occluder_faces_,
     * which initializeScene() appends to the Embree shadow BVH. It must NOT
     * live inside the #ifdef PTM_GPU_OPENCL block — the portable CPU-only build
     * calls it unconditionally (ptm_thermal_sim.cpp), and gating it there
     * silently drops distant-terrain shadowing on CPU builds.
     */
    void setOccluderGeometry(
        const std::vector<std::array<double, 3>>& vertices,
        const std::vector<std::array<int, 3>>& faces) {
        occluder_vertices_ = vertices;
        occluder_faces_ = faces;
    }

    // GPU ray tracing support
#ifdef PTM_GPU_OPENCL
    /**
     * @brief Enable GPU-accelerated ray tracing for illumination
     * @param enable If true, use GPU BVH ray tracer instead of CPU Embree
     * @return true if GPU was successfully initialized, false otherwise
     */
    bool enableGPURayTracing(bool enable = true);

    /**
     * @brief Configure multi-GPU ray tracing.
     *
     * Must be called BEFORE initializeScene() so the device list is set
     * when the BVH/mesh upload happens. Defaults preserve single-GPU
     * behavior.
     *
     * @param gpu_devices N (>=1) or 0 for "all available GPUs".
     * @param gpu_device_ids If non-empty, exactly those device indices
     *        (overrides gpu_devices). Indices come from
     *        OpenCLContext::enumerateGPUs().
     * @param inter_batch_pause_ms Optional sleep between batches on the
     *        same device (watchdog mitigation knob).
     */
    void configureGPURayTracingDevices(int gpu_devices,
                                       const std::vector<int>& gpu_device_ids,
                                       int inter_batch_pause_ms = 0);

    /**
     * @brief Set the BVH disk cache path. Empty string disables caching.
     * If the file exists at scene-init time, the BVH is loaded from it
     * (skipping the SAH build, which dominates first-run startup for
     * 5 M-face meshes). After the build, the BVH is written back to
     * the file for future runs to consume.
     */
    void setBVHCacheFile(const std::string& path) { bvh_cache_file_ = path; }
    const std::string& getBVHCacheFile() const { return bvh_cache_file_; }

    /**
     * @brief Check if GPU ray tracing is currently enabled and available
     */
    bool isGPURayTracingEnabled() const { return use_gpu_ray_tracer_; }

    /**
     * @brief Get GPU ray tracer statistics
     */
    struct GPURayTracerStats {
        size_t rays_traced = 0;
        double total_time_ms = 0;
        double kernel_time_ms = 0;
    };
    GPURayTracerStats getGPURayTracerStats() const;
#endif

    // Accessor methods that work with chunked storage
    double getIlluminationValue(size_t face_idx, size_t time_idx) const;
    double getDirectSolarValue(size_t face_idx, size_t time_idx) const;
    double getPrimaryReflectedValue(size_t face_idx, size_t time_idx) const;
    double getPrimaryIRValue(size_t face_idx, size_t time_idx) const;

    // Enable/disable shadow flux calculation
    void enableShadowFlux(bool enable, double diameter_depth_ratio = 8.0) {
        enable_shadow_flux_ = enable;
        crater_diameter_depth_ratio_ = diameter_depth_ratio;
        if (diameter_depth_ratio < 1.0) {
            std::cerr << "Warning: diameter/depth ratio should be > 1. Using inverse." << std::endl;
            crater_diameter_depth_ratio_ = 1.0 / diameter_depth_ratio;
        }
    }
    
    // Set body optical properties for shadow flux calculation
    void setBodyOpticalProperties(double albedo, double emissivity) {
        body_albedo_ = albedo;
        body_emissivity_ = emissivity;
    }
    
    // Calculate shadow flux based on Ingersoll et al. (1992)
    double calculateShadowFlux(
        const std::array<double, 3>& face_center,
        const std::array<double, 3>& face_normal,
        const std::array<double, 3>& sun_position
    ) const;

private:
    // Thread-local ray batch structure
    struct RayBatch {
        std::vector<std::array<double, 3>> origins;
        std::vector<std::array<double, 3>> directions;
        std::vector<int> results;
        std::vector<size_t> indices;
        size_t current_size = 0;
        bool processed = false;
    };
    // Ray tracing methods
    // The tnear rule for the batched occlusion path, in ONE place. Declared
    // here and called from both traceOccluded and the public shadowRayTnear, so
    // the number a caller is told is the number the rays actually use.
    static float tnearForLocalOrigin(const std::array<double, 3>& org_local);

    std::vector<uint8_t> traceOccluded(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions,
        bool coherent = false);

    // Shadow-ray rise-epsilon P1: occlusion test with topological self-skip. Per ray, iteratively rtcIntersect1 and
    // skip any hit on the source face or its <= selfskip_rings_ edge-neighbors (face_skip_off_/
    // face_skip_nbr_), returning blocked only on the first NON-neighbor hit. Callers pass origins AT
    // the face (no geometric offset) so the near local occluder is detected. CPU path; used only
    // when use_topo_selfskip_ is set. src_faces[i] = source core-face id for ray i (-1 = no skip).
    std::vector<uint8_t> traceOccludedSelfSkip(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions,
        const std::vector<int>& src_faces);

    // Build the per-core-face self-skip CSR (BFS over <= selfskip_rings_ edge rings of the merged
    // mesh). Called from initializeScene when use_topo_selfskip_ is set. n_core = # illuminated
    // (core) faces; faces_all = merged core+occluder connectivity (primID space).
    void buildSelfSkipAdjacency(const std::vector<std::array<int, 3>>& faces_all, size_t n_core);

    // Shadow-ray rise-epsilon occlusion: march from the true centroid (tnear~0, no offset, no ring skip),
    // rejecting a hit as self-relief iff its out-of-plane rise dz = (P_hit - c_src)*n_src < h_eps
    // (per-face, = rise_keps_ * face_edge_local_[src]); the first hit with dz >= h_eps is a real
    // occluder. Callers pass origins AT the face (eps_n=eps_d=0) so c_src = origin and dz =
    // t_hit*(dir*n_src). The origin primID is also skipped (dz~0) for float robustness. CPU path; used
    // when use_rise_eps_ is set. src_faces[i]/src_normals[i] = source core-face id / effective outward
    // normal for ray i.
    std::vector<uint8_t> traceOccludedRiseEps(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions,
        const std::vector<int>& src_faces,
        const std::vector<std::array<double, 3>>& src_normals);
    // One ray of traceOccludedRiseEps. Default path: a single rtcOccluded1 whose argument filter rejects
    // the source primID and hits rising less than h_eps (any-hit; the GPU kernel's semantics). Under
    // RISE_EPS2 it runs the closest-hit march, which the OR layer needs.
    bool occludedRiseEps1(const std::array<double, 3>& origin,
                          const std::array<double, 3>& direction,
                          int src,
                          const std::array<double, 3>& src_normal) const;
    // Up to 16 rays of occludedRiseEps1 from one origin and source face, traced as one Embree packet
    // (rtcOccluded16). Each lane is given exactly the float ray and filter inputs occludedRiseEps1 builds.
    // Only valid on the default filter path: callers must check riseEpsPacketOK() first.
    void occludedRiseEpsPacket(const std::array<double, 3>& origin, const std::array<double, 3>* directions,
                               int m, int src, const std::array<double, 3>& src_normal, bool* blocked,
                               int packet_width) const;
    bool riseEpsPacketOK() const { return embree_scene_ && use_rise_eps_ && !use_rise_eps2_ && !rise_filter_audit_; }
    // The closest-hit march (the pre-filter implementation). org_local is recentered, (ddx, ddy, ddz) unit.
    bool riseEpsMarch(const std::array<double, 3>& org_local, double ddx, double ddy, double ddz,
                      int src, const std::array<double, 3>& ns, double h_eps, double dir_dot_n) const;

    // build fan-triangulated fill for the SMALL INTERIOR boundary-edge loops of the core mesh
    // (missing-triangle holes / T-junction cracks), EXCLUDING the outer patch perimeter (the boundary
    // component whose spatial extent spans the mesh). Returns occluder-only triangles in CORE vertex
    // index space (appended to the shadow BVH by initializeScene). Only well-formed closed loops are
    // filled; open/non-manifold components are skipped with a warning (silence is not an option).
    // Called from initializeScene when seal_interior_holes_ is set.
    std::vector<std::array<int, 3>> buildInteriorHoleFill(
        const std::vector<std::array<double, 3>>& vertices,
        const std::vector<std::array<int, 3>>& faces) const;

    bool checkLunarHorizon(
        const std::array<double, 3>& ray_origin,
        const std::array<double, 3>& ray_direction,
        double lunar_radius = 1737400.0) const;
    
    bool use_geometric_horizon_ = true; // if true, re-enable geometric horizon clipping
    
    // Thread-local batch storage
    static thread_local RayBatch tls_batch;
    
    // Thread-local batching vectors for optimized ray tracing
    static thread_local std::vector<std::array<double, 3>> tls_ray_origins;
    static thread_local std::vector<std::array<double, 3>> tls_ray_directions;
    static thread_local std::vector<int> tls_ray_results;
    static thread_local size_t tls_batch_size;
    
    // Batch collection parameters
    static constexpr size_t COLLECTION_BATCH_SIZE = 64;   // Size to collect before processing
    static constexpr size_t MAX_BATCH_SIZE = 16;          // Optimal for AVX-512

    // Chunked storage for very large meshes
    bool using_chunked_storage_ = false;
    size_t chunk_size_ = 1000000; // 1 million faces per chunk
    std::vector<std::vector<double>> illumination_chunks_;
    std::vector<std::vector<double>> direct_solar_chunks_;
    std::vector<std::vector<double>> primary_reflected_chunks_;
    std::vector<std::vector<double>> primary_ir_chunks_;
    
    // Helper methods for chunked storage
    void initializeChunkedStorage(size_t total_faces, int time_steps);
    void storeChunkedValue(std::vector<std::vector<double>>& chunks, size_t face_idx, size_t time_idx, double value);
    double getChunkedValue(const std::vector<std::vector<double>>& chunks, size_t face_idx, size_t time_idx) const;

public:
    // TRUE when this model still holds illumination in the chunk store, i.e.
    // when getDirectSolarValue(f,t) / getPrimaryReflectedValue(f,t) /
    // getPrimaryIRValue(f,t) can still answer for every (face, timestep).
    // A caller that reads the FLAT arrays has to know whether they were ever
    // extracted; the flat arrays being empty is not by itself proof that the
    // chunks can answer, because releaseChunkedStorage() empties them too.
    // Checks every chunk, not just the outer vector: a partially released
    // store would otherwise report ready and then return 0.0 per element,
    // which is the exact silent-zero failure this accessor exists to prevent.
    bool hasChunkedIllumination() const {
        if (!using_chunked_storage_) return false;
        // Every one of the four OUTER vectors has to be non-empty in its own
        // right. Testing only direct_solar_chunks_ and then range-for-ing the
        // other three would pass an empty outer vector for free -- its loop
        // body never runs -- and the corresponding getter would return 0.0 per
        // element, which is the silent zero this accessor exists to prevent.
        // They are resized together by initializeChunkedStorage(), so this is a
        // tripwire, not a live case; a tripwire that cannot fire is not one.
        auto chunks_ready = [](const std::vector<std::vector<double>>& chunks) {
            if (chunks.empty()) return false;
            for (const auto& c : chunks) if (c.empty()) return false;
            return true;
        };
        return chunks_ready(direct_solar_chunks_) &&
               chunks_ready(primary_reflected_chunks_) &&
               chunks_ready(primary_ir_chunks_) &&
               chunks_ready(illumination_chunks_);
    }

    // Release chunked storage memory after extraction to flat arrays.
    // Hand the chunked per-face series to the caller as four flat
    // [face * time_steps + t] arrays, emptying the chunks as it goes. Chunk i
    // holds faces [i*chunk_size_, ...) in that same layout, so the flat array
    // is the chunks concatenated: one bulk copy per chunk (a single chunk is
    // moved), the four series in parallel. `illumination` receives the
    // illumination chunks' storage; the caller must overwrite it (it is not a
    // product of this call). Returns false, touching nothing, unless the
    // storage is chunked, the step count is the caller's, and every series
    // holds exactly num_faces * total_time_steps values.
    bool takeChunkedSeries(size_t num_faces, int total_time_steps,
                           std::vector<double>& illumination,
                           std::vector<double>& direct_solar,
                           std::vector<double>& primary_reflected,
                           std::vector<double>& primary_ir);

    void releaseChunkedStorage() {
        for (auto& c : illumination_chunks_)       std::vector<double>().swap(c);
        for (auto& c : direct_solar_chunks_)        std::vector<double>().swap(c);
        for (auto& c : primary_reflected_chunks_)   std::vector<double>().swap(c);
        for (auto& c : primary_ir_chunks_)          std::vector<double>().swap(c);
        illumination_chunks_.clear();
        direct_solar_chunks_.clear();
        primary_reflected_chunks_.clear();
        primary_ir_chunks_.clear();
        using_chunked_storage_ = false;
    }

    // --- passive-probe access (flux cubes) --------------------------------
    // A flux cube is a measurement fixture, not a body: it must ask the scene
    // "is this ray blocked?" and reuse the engine's own primary-body physics
    // WITHOUT becoming part of either -- it never occludes, emits, scatters, or
    // enters the view-factor matrix.
    //
    // These are thin PUBLIC wrappers over machinery that is otherwise private.
    // They add no physics of their own; that is the point. A probe that wrote
    // its own shadow test or its own Earthshine formula would be a second
    // spelling, and the two would agree today and drift later.
    //
    // probeOccluded returns false when the scene is not built, and says so once
    // rather than reporting "clear" forever -- an unbuilt scene must not read as
    // an unshadowed sky.
    bool probeOccluded(const std::array<double, 3>& origin,
                       const std::array<double, 3>& direction);
    // PTM-823: the direct Sun's open-mesh body-sphere test, for a probe ray. True
    // when the forward ray from `origin` along unit `direction` hits the R_occ
    // sphere at t > 0; false on a closed mesh or with no R_occ (the same
    // mesh_is_open_ && R_occ > 0 gate as calculateDirect*). probeOccluded is
    // Embree only: on an open patch it has no geometry below the terrain, so a
    // probe needs both.
    bool probeBodySphereBlocks(const std::array<double, 3>& origin,
                               const std::array<double, 3>& direction) const;
    double probePrimaryHeating(double mean_cos, double primary_distance);
    double probePrimaryReflected(double mean_cos,
                                 const std::array<double, 3>& primary_direction,
                                 const std::array<double, 3>& sun_position,
                                 const std::array<double, 3>& primary_position,
                                 double primary_distance);
    // Primary-body radius in km, or 0 when this body has no primary (in which
    // case a probe treats it as absent, not as a point source at the origin).
    double primaryRadiusKm() const { return has_primary_body_ ? primary_radius_ : 0.0; }
    bool hasEmbreeScene() const { return embree_scene_ != nullptr; }

    // ---- illumination.resolve_occultations (occultation.h) ------------------------------------------
    // Keep a copy of the illumination normals calculateIlluminationFromMesh() derives (radial flip or
    // true normals), so an eclipse-free retrace uses exactly the frames' normals. Off by default (no
    // copy, no change).
    void setRetainIlluminationNormals(bool on) { retain_illum_normals_ = on; }
    const std::vector<std::array<double, 3>>& illuminationNormals() const { return illum_normals_; }
    // The frame's direct solar flux with the primary's occultation switched off, for every face:
    // the CPU direct-solar dispatcher (the configured solar-disk scheme, terrain, horizon, rise
    // epsilon), with the primary-occultation tests disabled for the duration of the call. Those tests
    // are all gated by primary_is_sun_, a runtime flag, so the traced code is the frames' own code.
    void calculateDirectSolarUnocculted(const std::vector<std::array<double, 3>>& face_centers,
                                        const std::vector<std::array<double, 3>>& face_normals,
                                        const std::array<double, 3>& sun_position,
                                        std::vector<double>& direct_solar_values);
    // The primary's figure from the loaded SPICE kernels: equatorial and polar radii (bodvrd RADII,
    // km) and its pole as a unit vector in the target's body-fixed frame at `et` (pxform). False, with
    // the reason in `why`, when the kernels do not supply them or positions do not come from SPICE.
    bool primaryFigureFromSpice(double et, double& a_km, double& c_km, std::array<double, 3>& pole,
                                std::string& why);
    // True when getSunPosition()/getPrimaryPosition() are SPICE ephemerides (not a precomputed
    // positions file, not Keplerian), i.e. valid at any epoch between the frames.
    bool positionsFromSpice() const { return !use_keplerian_ && !precomputed_positions_loaded_; }
    // Open-mesh body-sphere radius R_occ (native units; 0 until the scene is
    // built) and which geometry supplied it: "core" or "ring". Read-only; the
    // regression test test_rocc_core_plus_ring checks both.
    double bodyOcclusionRadius() const { return body_radius_occ_native_; }
    const std::string& bodyOcclusionRadiusSource() const { return body_radius_occ_source_; }
    bool meshIsOpen() const { return mesh_is_open_; }

    // PTM-819: primary-disk (Earthshine / planetshine) probe and sample rays take
    // the SAME open-mesh body-sphere cull as the direct Sun (forward ray-sphere
    // hit on R_occ, gated on mesh topology). Default ON. OFF reproduces pre-fix
    // runs, in which a face tilted toward a primary that had set below the body
    // limb still received its IR and reflected light, through the body.
    // Config key illumination.primary_disk_body_cull; recorded in provenance.txt.
    void setPrimaryDiskBodyCull(bool on) { primary_disk_body_cull_ = on; }
    bool primaryDiskBodyCull() const { return primary_disk_body_cull_; }
    // Cumulative primary-disk rays the body cull blocked over this model's life
    // (0 when OFF, on a closed mesh, or if the primary never sets below the limb).
    size_t primaryDiskBodyCulledRays() const { return primary_disk_body_culled_rays_; }

    // --- BATCHED passive probe (shadow depth) -----------------------------
    // probeOccluded above is one ray per call, routed through intersectsFirst.
    // That is fine for the flux cubes' ~1e6 probes and it is NOT fine for the
    // ~1e8 a per-face vertical search casts: the shadow-depth pass needs the
    // OMP-parallel batched path (and its GPU route), so it gets one.
    //
    // This adds no physics. It is traceOccluded, which is private only because
    // nothing outside had a reason to call it.
    void probeOccludedBatch(const std::vector<std::array<double, 3>>& origins,
                            const std::vector<std::array<double, 3>>& directions,
                            std::vector<uint8_t>& blocked);

    // ⛔ THE ONE NUMBER THAT SILENTLY INVALIDATES A HEIGHT SEARCH.
    // The batched path derives each ray's tnear from the distance to the SCENE
    // origin: max(16*ulp, max(1e-6*r, 0.01)). With the scene origin offset
    // applied r is meters and tnear is the 1 cm floor. WITHOUT it, r is the body
    // radius -- 1.737e6 m on the Moon -- and tnear is 1.74 m, so every ray skips
    // the first 1.74 m of terrain. A 0-5 m vertical search would then return a
    // confident, wrong field with no error anywhere; this is the
    // ptm-shadow-ray-1cm-offset-floor-psr-leak class.
    //
    // So the value is EXPOSED rather than assumed, and it is computed by the
    // same function traceOccluded calls, not by a second copy of the formula.
    double shadowRayTnear(const std::array<double, 3>& origin_world) const;
    bool sceneHasOriginOffset() const { return scene_has_offset_; }

private:
    
    // Mutex for thread synchronization when processing batches
    std::mutex batch_mutex_;
    std::vector<RayBatch*> shared_batches_;
    bool batches_being_processed_ = false;
    
    // Ray batch handling methods
    void initRayBatch();
    void initRayBatchCollection();
    size_t addRayToBatch(const std::array<double, 3>& origin, const std::array<double, 3>& direction);
    void processRayBatches();
    void processRayBatch();
    bool getRayHitResult(size_t batch_index);

    // Shadow flux calculation parameters
    bool enable_shadow_flux_ = false;
    double crater_diameter_depth_ratio_ = 8.0;  // D = diameter/depth (>1)
    double body_albedo_ = 0.1;  // Will be set from body parameters
    double body_emissivity_ = 0.98;  // Will be set from body parameters
    
    // prototype for SIMD debugging
    void printSIMDInfoTemporary();
    
    // Set default target body and primary body
    std::string target_body_name_ = "EUROPA";       // Default target body
    std::string primary_body_name_ = "JUPITER";     // Default primary body
    std::string target_body_frame_ = "IAU_EUROPA";  // Default reference frame
    std::string target_body_id_ = "502";            // Default SPICE ID for Europa
    std::string meta_kernel_filename_ = "europa.tm";  // Default meta-kernel

    // Primary body; flag to indicate if primary is the Sun
    bool primary_is_sun_ = false;
    bool retain_illum_normals_ = false;                       // resolve_occultations
    std::vector<std::array<double, 3>> illum_normals_;        // copy of the frames' illumination normals
    double primary_radius_ = constants::JUPITER_RADIUS;  // Default, updated when body changes
    bool has_primary_body_ = true;  // True for satellites (Europa→Jupiter), false for heliocentric

    // Finite-disk visibility memo. Visibility depends only on the mesh
    // and the primary's position (NOT on the Sun), and calculatePrimaryIRBatch
    // and calculatePrimaryReflectedBatch are always called back to back with
    // the same arguments, so one evaluation serves both. Both call sites are
    // outside every OpenMP region -> no lock. Key: the two vector data()
    // pointers, the face count and the primary position, all matched exactly.
    std::vector<double> primary_vis_mean_cos_;   // <cos theta> over the disk
    std::vector<double> primary_vis_dist_km_;    // face -> primary center, km
    const void* primary_vis_key_centers_ = nullptr;
    const void* primary_vis_key_normals_ = nullptr;
    std::array<double, 3> primary_vis_key_pos_ = {0.0, 0.0, 0.0};
    std::array<double, 3> primary_vis_key_sun_ = {0.0, 0.0, 0.0};
    size_t primary_vis_key_n_ = static_cast<size_t>(-1);

    // Temporal reuse of the ray-derived terrain factor only (see
    // PRIMARY_DISK_REUSE_CELL_FRACTION in primary_disk.h). The horizon clip A
    // and the distance are recomputed from the TRUE primary position on every
    // call; only this cached V is held across steps, and its lattice cell --
    // not a step count -- decides when it is refreshed, so the schedule is a
    // pure function of geometry and survives chunking and warm starts.
    std::vector<double> primary_vis_terrain_;    // V in [0,1], per face
    std::array<long long, 3> primary_vis_cell_ = {0, 0, 0};
    const void* primary_vis_terrain_centers_ = nullptr;
    const void* primary_vis_terrain_normals_ = nullptr;
    bool primary_vis_cell_valid_ = false;

    // Reuse cell size, read once from PRIMARY_DISK_REUSE_CELL_FRACTION and the
    // optional PTM_PRIMARY_DISK_REUSE_FRACTION override. Reports itself when
    // overridden -- a knob that changes physics must never be silent.
    static double primaryDiskReuseFraction();

    // Per-face primary-disk ray budget (primary_disk.h). Two scalars, both from
    // the body's own thermophysics, both supplied by the caller: without them
    // the floor flux is 0, the budget is unreachable on every face, and every
    // escalation falls back to PRIMARY_DISK_SAMPLES -- i.e. exactly the
    // pre-2026-08-16 behavior. That fallback ANNOUNCES itself once.
    double primary_budget_eps_sigma_  = 0.0;   // emissivity * sigma
    double primary_budget_floor_flux_ = 0.0;   // Qb, W/m^2
    bool   primary_budget_configured_ = false;
    void warnPrimaryBudgetUnconfiguredOnce() const;

    // Generic body / Keplerian propagation support
    bool use_keplerian_ = false;
    std::unique_ptr<orbital::KeplerianPropagator> keplerian_propagator_;
    std::unique_ptr<orbital::BodyFixedFrame> body_fixed_frame_;
    double keplerian_epoch_et_ = 0.0;  // ET offset for Keplerian epoch

    // Per-epoch Keplerian fallback counters. Plain (non-atomic) counters on purpose: every
    // getSunPosition() call site in this file is a serial `for (t...)` loop
    // (the epoch grid is built once, before the parallel face work), and
    // CSPICE is not reentrant, so a parallel caller would be a defect in its
    // own right rather than a reason to make these atomic.
    EphemerisFallbackReport ephemeris_report_;

    // Embree ray tracing methods
    bool initializeEmbree();
    void cleanupEmbree();
    bool initializeScene(
        const std::vector<std::array<double, 3>>& vertices,
        const std::vector<std::array<int, 3>>& faces);
    
    // Ray tracing and intersection detection
    std::vector<int> intersectsFirst(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions);
    std::vector<int> intersectsFirstSIMD(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions);
    std::vector<int> intersectsFirstAVX512(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions);
    std::vector<int> traceRays(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions);
    bool isAVX512Supported();
    double calculateSafeRayOffset(const std::array<double, 3>& face_center, 
                             const std::array<double, 3>& face_normal) const;
    
    // SPICE methods for ephemeris calculations
    void cleanupSpice();
    
    // SPICE error checking helper
    static void checkSpiceError(const std::string& operation);
    
    // Illumination physics calculations

    // <cos theta> over the primary's finite disk, horizon-clipped and
    // terrain-weighted. Results in primary_vis_mean_cos_ / primary_vis_dist_km_.
    // The sun position is needed for the PER-FACE ray budget, not for the
    // visibility itself: the budget prices a face against the primary flux it
    // could actually receive, and half of that flux is reflected sunlight whose
    // magnitude depends on the phase angle. It joins the memo key for the same
    // reason -- two calls at the same primary position but different sun
    // positions are not the same question any more.
    void updatePrimaryDiskVisibility(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<std::array<double, 3>>& face_normals,
        const std::array<double, 3>& primary_position,
        const std::array<double, 3>& sun_position);

    // Both take mean_cos from updatePrimaryDiskVisibility in place of the old
    // dot(face_normal, primary_direction); the two agree exactly for a fully
    // visible disk.
    double calculatePrimaryHeating(
        double mean_cos,
        double primary_distance);

    double calculatePrimaryReflectedLight(
        double mean_cos,
        const std::array<double, 3>& primary_direction,
        const std::array<double, 3>& sun_position,
        const std::array<double, 3>& primary_position,
        double primary_distance);
    // Same quantity under a non-Lambert primary phase law (out of line).
    double calculatePrimaryReflectedLightPhaseLaw(
        double mean_cos,
        const std::array<double, 3>& primary_direction,
        const std::array<double, 3>& sun_position,
        const std::array<double, 3>& primary_position,
        double primary_distance);

    double calculateSolarIlluminationWithFiniteDisk(
        const std::array<double, 3>& face_center,
        const std::array<double, 3>& face_normal,
        const std::array<double, 3>& sun_position,
        const std::array<double, 3>& primary_position,
        int num_samples = 9,     // Default to 9 samples (3x3 grid)
        int src_face = -1);      // rise-epsilon P1: source core-face id for topological self-skip (-1 = off)

    void calculatePrimaryIRBatch(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<std::array<double, 3>>& face_normals,
        const std::array<double, 3>& primary_position,
        const std::array<double, 3>& sun_position,
        std::vector<double>& ir_values);

public:
    // The legacy center-ray rule (the body of calculateDirectSolarBatchWithFiniteDisk before the
    // solar_disk_scheme dispatch), evaluated for the faces `face_ids` only.
    //
    // face_centers / face_normals are ALWAYS the full mesh arrays, indexed by face id, and the value of
    // face f is written to direct_solar_values[f] (resized to the mesh if smaller; entries of faces not
    // in face_ids are left as they are). There is deliberately no way to pass a compacted subset: the
    // face id is the self-skip / rise-epsilon source primitive and the sample-rotation seed, so a
    // subset position used in its place makes a face's shadow ray hit its own triangle (PTM-1053).
    // Public for the regression test; requires an initialized scene.
    void calculateDirectSolarBatchLegacy(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<std::array<double, 3>>& face_normals,
        const std::vector<size_t>& face_ids,
        const std::array<double, 3>& sun_position,
        const std::array<double, 3>& primary_position,
        std::vector<double>& direct_solar_values,
        int num_samples = constants::N_SOLAR_SAMPLES);
private:
    void calculateDirectSolarBatchDiskScheme(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<std::array<double, 3>>& face_normals,
        const std::array<double, 3>& sun_position,
        const std::array<double, 3>& primary_position,
        std::vector<double>& direct_solar_values,
        int num_samples);
    bool occludedOffsetCPU1(const std::array<double, 3>& origin, const std::array<double, 3>& direction) const;
    const ptm::sdisk::LimbLaw& solarLimbLaw() const { return *solar_limb_law_; }
    const ptm::sdisk::LimbLaw* solar_limb_law_ = &ptm::sdisk::uniformLaw();
    std::string solar_limb_darkening_ = "none";
    SolarDiskScheme solar_disk_scheme_ = SolarDiskScheme::Legacy;
    // Chord screen: center + chord_ring_n_[0] probes at chord_ring_r_[0] + chord_ring_n_[1] at chord_ring_r_[1].
    // Defaults chosen by the restated G2 sweep at Moon3D (2026-11-06; docs/solar-disk-scheme.md): the
    // 9-probe r = 0.85 screen missed limb slivers (dropout 1.6%), 9 at 0.999 left a 228 W/m2 edge-fit tail.
    int    chord_ring_n_[2] = {16, 8};
    double chord_ring_r_[2] = {0.999, 0.6};
    int    chord_verify_n_ = 128;         // edge-consistency check points (0 = off)
    double chord_verify_margin_ = 0.005;  // ignore check points within this distance (disk radii) of the fit
    int    chord_fallback_n_ = 1024;      // Hammersley samples when the chord does not apply
    int    chord_packets_ = 16;           // Embree packet width for the chord rays; PTM_SOLAR_CHORD_PACKETS=0|4|8|16 (A/B)
    bool   chord_fallback_env_ = false;   // PTM_SOLAR_CHORD_FALLBACK_N was applied
    int    chord_check_adaptive_n_ = 0;   // 0 = off (see setSolarDiskChordCheckAdaptiveN)
    double chord_temporal_delta_ = 0.0;   // 0 = off (see setSolarDiskChordTemporal)
    struct SdFitHist { uint64_t call = ~0ull; int8_t st = 0; float y[3] = {0.f, 0.f, 0.f}; };
    std::vector<SdFitHist> sd_hist_;      // 2 slots per face, by call parity
    std::array<std::array<double,3>, 2> sd_sun_dir_{};
    std::array<uint64_t, 2> sd_sun_call_{ {~0ull, ~0ull} };
    std::atomic<uint64_t> sd_temporal_cold_calls_{0}, sd_hist_n_reset_{0};
    std::string chord_dump_dir_;          // PTM_SOLAR_CHORD_DUMP=<dir>: per-call chord-fit records (diagnostic)
    int    chord_profile_ = 0;            // PTM_SOLAR_CHORD_PROFILE: 1 = per-call stage rays/times, 2 = per-call wall only
    struct SolarDiskCounts {
        std::atomic<uint64_t> below_plane{0}, sphere_cone{0}, full{0}, zero{0}, chord{0}, fb_noedge{0},
            fb_disagree{0}, fb_verify{0}, ref_grid{0}, eclipse_legacy{0}, rays{0},
            adaptive_reduced{0}, adaptive_full{0}, temporal_hit{0}, temporal_miss{0};
    };
    mutable SolarDiskCounts sd_counts_;
    std::atomic<uint64_t> sd_call_index_{0};
    void calculateDirectSolarBatchWithFiniteDisk(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<std::array<double, 3>>& face_normals,
        const std::array<double, 3>& sun_position,
        const std::array<double, 3>& primary_position,
        std::vector<double>& direct_solar_values,
        int num_samples = 9);

    void calculatePrimaryReflectedBatch(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<std::array<double, 3>>& face_normals,
        const std::array<double, 3>& sun_position,
        const std::array<double, 3>& primary_position,
        std::vector<double>& reflected_values);

    // Vector math utilities
    inline double dotProduct(const std::array<double, 3>& v1, const std::array<double, 3>& v2) const;
    inline std::array<double, 3> normalize(const std::array<double, 3>& v) const;
    inline double vectorLength(const std::array<double, 3>& v) const;
    inline std::array<double, 3> crossProduct(const std::array<double, 3>& v1, const std::array<double, 3>& v2) const;
    
    // Vector utilities
    static std::array<double, 3> vectorSubtract(
        const std::array<double, 3>& v1,
        const std::array<double, 3>& v2);
    
    // Ray-sphere intersection test
    static bool raySphereIntersect(
        const std::array<double, 3>& ray_origin,
        const std::array<double, 3>& ray_direction,
        const std::array<double, 3>& sphere_center,
        double sphere_radius,
        double& t1,
        double& t2);

    // Create orthogonal basis for a direction vector
    static void createCoordinateSystem(
        const std::array<double, 3>& direction,
        std::array<double, 3>& u,
        std::array<double, 3>& v);
    
    // Configuration parameters
    int mesh_resolution_ = 32;
    int time_steps_ = 24;
    double albedo_ = 0.5;
    // SPICE kernel directory. Intentionally EMPTY by default: it is resolved in
    // initialize_spice() from (in order) an explicit setKernelsPath() call,
    // $PTM_SPICE_KERNELS, $PTM_DATA_ROOT/kernels, then the compiled-in
    // SPICE_KERNELS_DIR (CMake cache var, default <repo>/data/kernels). Never a
    // hardcoded developer path (portability audit P0, PORT-02).
    std::string kernels_path_;
    // True only when a caller supplied the directory through setKernelsPath().
    // Without this flag a second initialize_spice() call on the same object
    // would read its OWN previous result back as if a caller had set it, and
    // report the wrong rung.
    bool kernels_path_explicit_ = false;
    // The ladder runs once per object; re-running it would re-print the
    // directory line and overwrite the search report with a one-rung version.
    bool kernels_path_resolved_ = false;
    
    // Embree ray tracing resources
    RTCDevice embree_device_ = nullptr;
    RTCScene embree_scene_ = nullptr;

    // Scene origin shift to improve numerical robustness (applied in Embree space)
    std::array<double,3> scene_origin_offset_{0.0, 0.0, 0.0};
    bool scene_has_offset_ = false;

    // Mesh topology flag: true if the CORE mesh is an OPEN patch (has boundary
    // edges belonging to exactly one triangle), false if watertight/closed (0
    // boundary edges). Computed once in initializeScene() over the core faces
    // (occluders excluded). Gates the analytic body-occlusion pre-check:
    //   - CLOSED mesh (e.g. 623 Chimaera): the Embree BVH holds the full body and
    //     self-occludes, so the analytic pre-check is DISABLED (it over-culls
    //     sunward grazing facets on shaped bodies). This matches the GPU path,
    //     which has never had a pre-check and is correct on closed bodies.
    //   - OPEN mesh (e.g. the lunar/Europa micro-patch): the BVH has no far-side
    //     geometry so shadow rays pass through the bulk body; the analytic body-
    //     sphere is the SOLE self-occlusion guard, so the pre-check runs. It culls
    //     a face only when the body sphere lies BETWEEN the face and the sun
    //     (forward ray-sphere hit at t>0) -- NOT gated by mu, and NOT a bare
    //     |fc x sun| < R line test, which would wrongly cull sunward-tilted facets
    //     just past the terminator. Applied to the CPU AND GPU paths identically.
    // See docs/illumination-model.md and memory
    // ptm-mu-gate-open-mesh-selfocclusion-fail.
    bool mesh_is_open_ = false;
    // Core faces of the scene built by initializeScene (0 = none yet). Per-face arrays passed to the
    // direct-solar samplers must have exactly this many entries (PTM-1053).
    size_t scene_core_faces_ = 0;

    // Body-level occluding-sphere radius (NATIVE mesh units, same units as the
    // runtime face-center radius |fc|). Used by the OPEN-mesh analytic body-
    // occlusion pre-check as the sphere the shadow ray must clear. Computed once
    // in initializeScene() as min over core AND occluder-ring face-centroid radii
    // -- the solid bulk of the body reaches down to its lowest MODELED face, so a
    // shadow ray whose closest approach falls inside this sphere is blocked by
    // the body. Before PTM-780 the ring was left out: on a core that sits high
    // above its ring (massif/plateau sites) the core-only sphere shadowed grazing
    // rays that pass over the lower ring terrain unblocked, and R_occ depended on
    // how the core was tiled (PTM-777). body_radius_occ_source_ names which set
    // ("core" or "ring") supplied the minimum; both are logged at scene build. This REPLACES the
    // former per-face 0.998*|fc| inset, which put the occluder ~0.2% (thousands of
    // m on the Moon) BELOW the surface and left a ~3.6 deg blind band: on a near-
    // tangent micro-patch the grazing night-side ray cleared the sunken sphere and
    // leaked. min(|fc|) keys the sphere to the true body radius (relief-adaptive:
    // it is the lowest crater floor) so tangent grazing rays are caught, while no
    // face is ever culled by a sphere larger than its own radius (0 daytime loss).
    // 0 until the scene is built.
    double body_radius_occ_native_ = 0.0;
    std::string body_radius_occ_source_ = "core";

    // PTM-819 primary-disk body cull (see setPrimaryDiskBodyCull).
    bool primary_disk_body_cull_ = true;
    bool primary_disk_body_cull_announced_ = false;
    size_t primary_disk_body_culled_rays_ = 0;
    size_t primary_disk_body_epoch_rays_ = 0;   // this epoch's count (omp atomic in the sweep)
    // The direct-solar open-mesh pre-check, for one primary-disk direction d
    // (unit) from face center fc (native units): true when the forward ray hits
    // the R_occ sphere at t > 0. Caller gates on mesh_is_open_ && R_occ > 0.
    bool primaryRayHitsBodySphere(const std::array<double, 3>& fc,
                                  const std::array<double, 3>& d) const;
    // Where a disk of angular radius asin(sin_alpha) around d sits relative to
    // the body cap R_occ subtends from fc: 0 wholly clear, 1 straddling the
    // limb, 2 wholly behind the body. Same sphere and criterion as above.
    int primaryDiskBodyOverlap(const std::array<double, 3>& fc,
                               const std::array<double, 3>& d, double sin_alpha) const;
    // Per-face class for the current epoch (filled by the function below).
    std::vector<uint8_t> primary_body_class_;
    size_t classifyPrimaryDiskBodyFaces(const std::vector<std::array<double, 3>>& face_centers,
                                        const std::vector<std::array<double, 3>>& face_normals,
                                        const std::array<double, 3>& primary_position,
                                        bool centers_in_meters);

    // local-horizon (skyline) direct-shadow cull. horizon_direct_ is a macroscopic
    // running-max terrain-elevation grid built once in initializeScene() when use_horizon_cull_
    // is set (env PTM_ILLUM_HORIZON_CULL=1 or setHorizonCull(true)); it culls the grazing-sun
    // leak (spurious DIRECT sun inside PSRs) resolution-independently, where the single Embree
    // shadow ray hops the mm rim. Azimuth-specific. Default OFF -> byte-identical. See the
    // rise-epsilon notes above.
    radiation::HorizonField horizon_direct_;
    bool   use_horizon_cull_ = false;
    double horizon_slack_deg_ = 0.25;   // skyline slack (tunable; acne<->leak borderline)
    double horizon_cell_scale_ = 1.0;   // height-grid cell = scale * median face pitch

    // Shadow-ray rise-epsilon P1: topological self-skip adjacency (CSR). face_skip_off_[c]..[c+1] index into
    // face_skip_nbr_ the sorted primIDs to skip for CORE face c (itself + <= selfskip_rings_ edge
    // neighbors). Built in initializeScene when use_topo_selfskip_ is set; empty otherwise. Default
    // OFF -> byte-identical (no build, no re-trace).
    std::vector<uint32_t> face_skip_off_;
    std::vector<int>      face_skip_nbr_;
    bool use_topo_selfskip_ = false;
    int  selfskip_rings_ = 2;

    // Shadow-ray rise-epsilon: per-core-face local edge length [m] (mean of the 3 triangle edges), the
    // facet scale for the out-of-plane-rise self-relief floor h_eps = rise_keps_ * face_edge_local_[c].
    // Built in initializeScene when use_rise_eps_ is set; empty otherwise. Default OFF ->
    // byte-identical.
    std::vector<float> face_edge_local_;
    bool   use_rise_eps_ = false;
    double rise_keps_    = 0.2;   // h_eps = rise_keps_ * local edge (~0.5 mm at a 2.5 mm facet)
    // Shadow-ray rise-epsilon Class-2 fix: absolute self-relief floor override (meters). When >= 0 (env
    // PTM_ILLUM_RISE_HABS), traceOccludedRiseEps uses h_eps = rise_habs_ INSTEAD of the
    // edge-proportional rise_keps_*face_edge_local_[src]. Paul's scale ruling (2026-07-17): spatial
    // scale is arbitrary (no lateral conduction), so resolved mesh relief SHOULD shadow and an
    // edge-proportional floor is conceptually wrong; an absolute floor at numerical-noise scale (or 0
    // = exact source-triangle-only self-exclusion) kills the grazing occlusion leak with no acne.
    // Phase-2 knob table (scripts/ptm_illum_deepdive/phase2_knob_table_grazing.csv): 0.2*edge kills
    // 0.9% of 8854 float64-confirmed grazing occlusions; h_abs=0 kills 100% with 0/778 grazing acne.
    // Sentinel -1.0 => override OFF -> byte-identical (edge-proportional floor as before).
    double rise_habs_    = -1.0;
    // PTM_ILLUM_RISE_FILTER_AUDIT=1: count rays where the any-hit filter and the march disagree.
    bool rise_filter_audit_ = false;
    mutable std::atomic<uint64_t> rise_filter_audit_rays_{0};
    mutable std::atomic<uint64_t> rise_filter_audit_mismatch_{0};

    // Shadow-ray rise-epsilon MULTI-HIT refinement (OPTION 3, sub-mode of rise-eps): the single hit-POINT
    // rise dz misses a near-coplanar occluder that is CROSSED near its shared edge (dz<h_eps) yet whose
    // TRIANGLE rises >= h_eps at a farther vertex. When use_rise_eps2_ is set, traceOccludedRiseEps adds
    // an OR layer: a hit ALSO counts as a real occluder iff it is a genuine FLOAT64-INTERIOR crossing
    // (barycentric min > rise_bary_eps_, which rejects the float32 edge-clip artifacts that are the
    // entire acne source) AND the hit TRIANGLE's max-vertex out-of-plane rise >= h_eps. Strict superset
    // of the base rise-eps blocks (never removes a block), so ON only ever darkens more; requires the
    // per-core-face recentered triangle vertices (face_verts_local_), built only when set. Implies
    // use_rise_eps_ (base build + CPU routing). Default OFF -> byte-identical. STEP-1 measurement
    // (scripts/ptm_riseeps2_multihit/): near-coplanar leak recall 24%->84%, ZERO incremental acne on
    // open terrain AND steep grazing-lit walls.
    std::vector<std::array<std::array<double, 3>, 3>> face_verts_local_;  // per core face: 3 recentered verts
    bool   use_rise_eps2_ = false;
    double rise_bary_eps_ = 0.0;  // interior-crossing barycentric floor (>0 => strictly inside the tri)

    // Occluder-only geometry (shadow ray-tracing); appended to the BVH in
    // initializeScene(). Never thermally solved / output. See
    // docs/extended-occluder-architecture.md.
    std::vector<std::array<double, 3>> occluder_vertices_;
    std::vector<std::array<int, 3>>    occluder_faces_;

    // seal small interior mesh holes for the grazing-sun flash (env PTM_ILLUM_SEAL_HOLES=1 or
    // setSealInteriorHoles). Fill triangles are appended to the shadow BVH like the occluder ring;
    // never thermally solved / output. Default OFF -> byte-identical.
    bool seal_interior_holes_ = false;
    
    // Results storage
    std::vector<double> times_;  // Ephemeris times
    std::vector<std::string> time_strings_;  // Human-readable times
    // External ET grid (optional). When non-empty, overrides uniform grid construction.
    std::vector<double> external_ets_;
    std::vector<std::array<double, 3>> sun_positions_;
    std::vector<std::array<double, 3>> primary_positions_;
    std::vector<double> illumination_values_;  // Flattened: [face_idx * time_steps + time_idx]
    std::vector<double> primary_ir_values_;  // Flattened: [face_idx * time_steps + time_idx]

    // Add these to the private member variables
    bool include_primary_reflection_ = true;
    std::string primary_phase_function_ = "auto";   // illumination.primary_phase_function
    bool primary_phase_force_ = false;              // ... _force_any_primary
    // primaryPhaseFunctionResolved() != "lambert", cached because it is read
    // per face per step; refreshed whenever the law or the primary changes.
    bool primary_phase_law_nonlambert_ = false;
    void refreshPrimaryPhaseLaw();
    // Photometry of the configured primary under the resolved law (law, Bond
    // albedo, coefficients). Computed by primaryPhotometry() and cached by
    // refreshPrimaryPhaseLaw(); read per face by the non-Lambert path and by
    // the provenance block.
    ptm::disk::PrimaryPhotometry primaryPhotometry() const;
    ptm::disk::PrimaryPhotometry primary_phase_photometry_;
    std::vector<double> direct_solar_values_;      // Direct solar only
    std::vector<double> primary_reflected_values_;  // Primary reflection only

    bool debugSpice();
    bool precomputed_positions_loaded_ = false;

    struct Ray {
        std::array<double, 3> origin;
        std::array<double, 3> direction;
        
        RTCRayHit toRTCRayHit() const {
            RTCRayHit rayhit;
            rayhit.ray.org_x = origin[0];
            rayhit.ray.org_y = origin[1];
            rayhit.ray.org_z = origin[2];
            rayhit.ray.dir_x = direction[0];
            rayhit.ray.dir_y = direction[1];
            rayhit.ray.dir_z = direction[2];
            rayhit.ray.tnear = 1.0f;
            rayhit.ray.tfar = 1.0e30f; // Far distance (replaced std::numeric_limits<float>::infinity())
            rayhit.ray.mask = 0xFFFFFFFF; // Use a mask to allow all rays
            rayhit.ray.flags = 0;
            rayhit.ray.time = 0.0f;
            
            rayhit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
            rayhit.hit.primID = RTC_INVALID_GEOMETRY_ID;
            rayhit.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
            
            return rayhit;
        }
    };

    // Add a helper method to trace a single ray
    bool traceRaySingle(const Ray& ray);

    // Face normal and center calculation
    std::array<double, 3> calculateFaceNormal(
        const std::array<double, 3>& v1,
        const std::array<double, 3>& v2,
        const std::array<double, 3>& v3);

    // Replace the simple debugPrint method with a template version that supports streaming
    template<typename T>
    void debugPrint(const T& message) const {
        if (debug_output_enabled_) {
            std::cout << message << std::endl;
        }
    }

    // Variadic template version to support multiple arguments with << operators
    template<typename T, typename... Args>
    void debugPrint(const T& first, const Args&... args) const {
        if (debug_output_enabled_) {
            std::cout << first;
            debugPrint(args...);
        }
    }

    // Add a new private member
    bool debug_output_enabled_ = false;

    // Flag to control progress bar visibility
    bool show_progress_ = true;

    // GPU ray tracing members
    // use_gpu_ray_tracer_ is always declared (defaults false) so the CPU-only
    // build (PTM_ENABLE_GPU=OFF => PTM_GPU_OPENCL undefined) can still reference
    // it in the shared code paths (e.g. the CPU/GPU-mirror warnings and the
    // isGPURayTracingEnabled() accessor). The GPU-specific handles below stay
    // GPU-only. On a CPU build nothing ever sets it true, so the guarded
    // branches elide with zero behavior change.
    bool use_gpu_ray_tracer_ = false;
    // GPU illumination record for provenance.txt (see gpuIlluminationProvenanceBlock).
    bool gpu_illum_requested_ = false;
    long long gpu_direct_passes_seen_ = 0;    // direct-solar passes since the request
    long long gpu_direct_passes_on_gpu_ = 0;  // ...of which traced on the GPU
    long long gpu_fallback_pass_ = -1;        // first pass on the CPU after a failure; -1 none
    std::string gpu_fallback_reason_;
    long long gpu_call_fallbacks_ = 0;        // single traceOccluded calls retried on the CPU
    void recordGpuFallback(const std::string& reason) {
        if (gpu_fallback_pass_ < 0) {
            gpu_fallback_pass_ = gpu_direct_passes_seen_;
            gpu_fallback_reason_ = reason;
        }
    }

    // ⛔ THE ONE SPELLING OF "the GPU ray path is usable".
    //
    // The members it tests (gpu_ray_pool_, gpu_mesh_uploaded_) are declared ONLY
    // under PTM_GPU_OPENCL, so any code that compiles in BOTH configurations and
    // names them directly builds green here and fails the CPU-only build. That
    // is not hypothetical: probeOccludedBatch did exactly that and broke CI,
    // while the canonical rebuild.sh builds GPU-ON and every validation arm is a
    // GPU arm -- so no local gate could have caught it.
    //
    // Declared unconditionally, defined in both configurations (CPU-only returns
    // false, and nothing on a CPU build can make it true). Call it instead of
    // re-spelling the condition; a call to a GPU-only FUNCTION still has to sit
    // inside a guard, because the function does not exist, but the CONDITION
    // never needs one again.
    bool gpuRayPathReady() const;
    // Direct-solar dispatcher (GPU mirror when supported; false => run the CPU path).
    bool runDirectSolarGPU(const std::vector<std::array<double, 3>>& face_centers,
                           const std::vector<std::array<double, 3>>& face_normals,
                           const std::array<double, 3>& sun_position,
                           const std::array<double, 3>& primary_position,
                           std::vector<double>& direct_solar_values,
                           int num_samples);

#ifdef PTM_GPU_OPENCL
    std::unique_ptr<gpu::opencl::BVHBuilder> gpu_bvh_;
    std::unique_ptr<gpu::opencl::BVHGPUPool> gpu_ray_pool_;
    bool gpu_mesh_uploaded_ = false;

    // Multi-GPU dispatch config (defaults preserve single-GPU behavior).
    int                gpu_devices_count_         = 1;
    std::vector<int>   gpu_device_ids_;
    int                gpu_inter_batch_pause_ms_  = 0;
    // BVH disk cache path (empty = disabled).
    std::string        bvh_cache_file_;

    // Initialize GPU BVH ray tracer
    bool initializeGPURayTracer();

    // Upload mesh to GPU for ray tracing
    void uploadMeshToGPU();

    // GPU-accelerated occlusion test (serialized, for compatibility)
    std::vector<uint8_t> traceOccludedGPU(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions);

    // One batch of GPU shadow rays with the CPU path's per-ray query
    // semantics: local float origin/direction, tnear (CPU rule, or 0 for an
    // at-face rise-epsilon ray), source facet to skip, rise-epsilon filter.
    struct GPURayBatch {
        std::vector<float> ox, oy, oz, dx, dy, dz, tmin, dn, heps;
        std::vector<int32_t> skip;
        std::vector<float> tmax;   // always 1e30 (unbounded shadow ray)
        size_t size() const { return ox.size(); }
        // Size to k rays. Capacity is kept across calls, so a batch reused
        // frame after frame allocates (and page-faults in) its arrays once.
        void resize(size_t k) {
            for (auto* v : {&ox, &oy, &oz, &dx, &dy, &dz, &tmin, &dn, &heps}) v->resize(k);
            skip.resize(k);
            tmax.resize(k, 1.0e30f);
        }
        // Fill ray k. Distinct k may be set concurrently.
        // tmin_override < 0 => the CPU Embree tnear rule for this origin.
        // h_eps < 0 => no rise-epsilon filter.
        void set(size_t k, const std::array<double,3>& origin_world, const std::array<double,3>& dir,
                 const std::array<double,3>& offset, float tmin_override, int32_t skip_prim,
                 double dir_dot_n, double h_eps);
    };

    // Per-frame working storage of the GPU direct-solar path, reused across
    // frames (grow-only). Allocating, serially filling, and freeing these
    // arrays every frame cost ~8x the GPU kernel on MP038 (profile of
    // 2026-11-04: 94 s of host work around 10.5 s of kernel). Released by
    // releaseGpuDirectScratch() when the frame loop ends, so it does not stay
    // resident through the thermal phase. Not shared across threads: the
    // direct-solar pass runs one frame at a time.
    struct GpuDirectPrep {
        std::array<double,3> sun_dir, ray_o, fn_unit;
        double cos_inc0, disk_scale, sun_dist_km, sun_dist_n, eps_d, h_eps;
        bool eclipse_partial;
    };
    struct GpuDirectScratch {
        std::vector<GpuDirectPrep> prep;
        // One byte per face for the serial scans (a Prep is ~128 B, so a
        // scan of prep[i].state touched every cache line of ~0.2 GB on MP038).
        std::vector<uint8_t> state;         // DONE / CENTER / DISK
        std::vector<uint8_t> heavy;         // eclipse_partial (penumbral sample count)
        GPURayBatch center, disk;
        std::vector<uint8_t> occ_center, occ_disk;
        std::vector<size_t> center_idx, disk_idx;
        std::vector<size_t> slot_first;     // per disk face: first sample slot (upper bound N_i)
        std::vector<size_t> ray_first;      // per disk face: first ray in `disk`
        std::vector<uint32_t> n_kept, n_attempted;
        std::vector<double> dirs;           // 3 doubles per sample slot
    };
    GpuDirectScratch gpu_direct_scratch_;
    void releaseGpuDirectScratch();

    // Batched GPU ray tracing for maximum throughput. Throws on GPU failure
    // (the caller falls back to the CPU path and says so).
    void traceOccludedBatchedGPU(const GPURayBatch& rays, std::vector<uint8_t>& occluded);

    // GPU-optimized version of calculateDirectSolarBatchWithFiniteDisk
    // Uses batched GPU ray tracing for all faces
    void calculateDirectSolarBatchWithFiniteDiskGPU(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<std::array<double, 3>>& face_normals,
        const std::array<double, 3>& sun_position,
        const std::array<double, 3>& primary_position,
        std::vector<double>& direct_solar_values,
        int num_samples = 9);
#endif
};

/**
 * The core functions for illumination calculations are:
 * 
 * - calculateIlluminationOptimized: Main entry point for optimized calculations
 * - calculateDirectSolarBatchWithFiniteDisk: High performance batch calculation of direct solar flux
 * - calculatePrimaryReflectedBatch: Calculates primary-reflected solar flux
 * - calculatePrimaryIRBatch: Calculates primary's thermal IR flux
 *
 * Vector math utilities have been standardized for consistency.
 * Ray tracing uses Embree with SIMD optimizations where appropriate.
 */

} // namespace ptm