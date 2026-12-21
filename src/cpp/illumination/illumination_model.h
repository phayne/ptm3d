/**
 * @file illumination_model.h
 * @brief Solar and primary-body irradiance on every mesh facet over a time grid (IlluminationModel).
 */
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

/**
 * @brief Direct solar, primary-reflected and primary thermal irradiance on mesh facets over a time grid.
 *
 * For every facet and epoch the model computes the incident (not absorbed) irradiance [W m^-2]: direct
 * sunlight over the finite solar disk with terrain shadowing by Embree ray tracing (or the GPU BVH
 * tracer), sunlight reflected by the primary body, and the primary's thermal emission. The Sun and
 * primary positions come from SPICE (body-fixed frame IAU_<target>, light time and stellar aberration
 * corrected), from Keplerian propagation for a generic body, or from a positions file. Positions are
 * in km. Mesh coordinates are in mesh units: meters for DEM and site meshes, km for global meshes.
 *
 * Typical use: set the body (setPlanetaryBody() or setGenericBody()), the time grid
 * (setTimeSteps(), setExternalTimeGrid()) and the options, then call calculateIlluminationFromMesh()
 * and read the per-facet series with the get*Value() accessors.
 */
class IlluminationModel {
public:
    /// @param debug_output  Print debug messages (see setDebugOutput()).
    IlluminationModel(bool debug_output = false);
    /// Prints the rise-epsilon filter audit if it was enabled and releases Embree. SPICE kernels
    /// stay loaded for the rest of the process (see initialize_spice()).
    ~IlluminationModel();

    /// Test the center ray of the single-facet direct-solar path against a sphere of the facet's own
    /// radius (default on). Not used by the batch paths.
    void setUseGeometricHorizon(bool enable) { use_geometric_horizon_ = enable; }

    /**
     * @brief Cull direct sunlight below the local skyline (default off).
     *
     * A terrain-elevation grid built in initializeScene() blocks a grazing Sun that a single shadow
     * ray can pass between facets. Also enabled by PTM_ILLUM_HORIZON_CULL=1, with
     * PTM_ILLUM_HORIZON_SLACK_DEG and PTM_ILLUM_HORIZON_CELL_SCALE. Call before the scene is built.
     * @param enable  true enables the cull
     * @note Applied on the CPU and GPU direct-solar paths. It is turned off, with a message, when
     *       the mesh spans more than 0.25 deg of arc, since the grid uses one vertical for the
     *       whole patch.
     */
    void setHorizonCull(bool enable) { use_horizon_cull_ = enable; }
    /// Skyline slack [deg] for setHorizonCull() (default 0.25).
    void setHorizonSlackDeg(double deg) { horizon_slack_deg_ = deg; }
    /// Skyline grid cell as a multiple of the median facet spacing (default 1).
    void setHorizonCellScale(double s) { horizon_cell_scale_ = s; }

    /**
     * @brief Topological self-skip for the direct-solar shadow ray (default off).
     *
     * The ray starts at the facet centroid with no offset (tnear = 0) and hits on the source facet
     * and its neighbors within setSelfSkipRings() edge rings are skipped. A millimeter-scale rim
     * next to the facet then blocks the ray instead of being passed by the 1 cm origin offset. Also
     * enabled by PTM_ILLUM_TOPO_SELFSKIP=1 (and PTM_ILLUM_SELFSKIP_RINGS=<n>). Call before the scene is built.
     * @param enable  true enables the self-skip
     * @note There is no GPU version. With GPU ray tracing on, direct solar runs on the CPU path
     *       for the whole run, with a warning.
     */
    void setTopoSelfSkip(bool enable) { use_topo_selfskip_ = enable; }
    /// Edge rings skipped by setTopoSelfSkip() (default 2). Values below 1 are ignored.
    void setSelfSkipRings(int rings) { if (rings >= 1) selfskip_rings_ = rings; }

    /**
     * @brief Rise-epsilon test for the direct-solar shadow ray (default off).
     *
     * The ray starts at the true facet centroid with no offset and no ring skip. A hit counts as the
     * facet's own relief, and is passed, if its rise above the source facet's plane,
     * dz = (P_hit - c_src) . n_src, is below h_eps = k l, with l the mean edge of the source facet
     * and k = setRiseKeps(). The first hit with dz >= h_eps blocks the ray. h_eps scales with the
     * facet, so the test does not depend on mesh resolution. Independent of setTopoSelfSkip(), and
     * takes precedence when both are set. Also enabled by PTM_ILLUM_RISE_EPS=1 (and
     * PTM_ILLUM_RISE_KEPS=<k>). Call before the scene is built.
     * @param enable  true enables the rise-epsilon test
     * @note The GPU direct-solar path applies the same test. The multi-hit variant
     *       (PTM_ILLUM_RISE_EPS2) has no GPU version, and with it direct solar runs on the CPU
     *       path, with a warning.
     */
    void setRiseEps(bool enable) { use_rise_eps_ = enable; }
    /// Integration of the direct solar flux over the solar disk (illumination.solar_disk_scheme,
    /// docs/solar-disk-scheme.md).
    enum class SolarDiskScheme { Legacy, Chord, Reference };
    /**
     * @brief Select the solar disk scheme: "legacy" (default), "chord", or "reference" (validation only).
     *
     * legacy takes the full disk when the ray to the disk center is clear and samples the disk
     * otherwise. chord locates the edge of the visible part of the disk and integrates it
     * analytically (solar_disk_chord.h). reference samples a dense grid. The diagnostic variables
     * PTM_SOLAR_CHORD_SCREEN, PTM_SOLAR_CHORD_VERIFY and PTM_SOLAR_CHORD_FALLBACK_N are read here
     * for a non-legacy scheme.
     * @param name  "legacy", "chord" or "reference"
     * @return false for an unknown name.
     * @note chord and reference run on the CPU batch path only. With either, direct solar does not
     *       use the GPU tracer, and the single-face path still applies the legacy rule (with a warning).
     */
    bool setSolarDiskScheme(const std::string& name);
    /// The selected solar disk scheme.
    SolarDiskScheme solarDiskScheme() const { return solar_disk_scheme_; }
    /// Configuration name of a scheme ("legacy", "chord", "reference").
    static std::string solarDiskSchemeName(SolarDiskScheme s);
    /// provenance.txt lines: the scheme, the limb darkening and, for a non-legacy scheme, the count
    /// of face-frames in each class and the rays cast.
    std::string solarDiskProvenanceBlock() const;
    /**
     * @brief Select the solar limb darkening: "none" (uniform disk, default) or "neckel_labs".
     *
     * neckel_labs is the bolometric law of solar_disk_chord.h (after Neckel and Labs, 1994). Fluxes are
     * normalized by the disk-mean intensity, so the flux of the full disk is unchanged. Only the chord
     * and reference schemes apply it.
     * @param name  "none" or "neckel_labs"
     * @return false for an unknown name.
     */
    bool setSolarLimbDarkening(const std::string& name);
    /**
     * @brief Check the chord fit with n points instead of 128 when every screen probe agrees with it.
     *
     * illumination.solar_disk_chord_check_adaptive_n. 0 is off (the default). Changes results, and
     * prints a notice when set. Used by the chord scheme only.
     * @param n  Check points when every screen probe agrees, 0 (off) to 4096
     * @return false unless 0 <= n <= 4096.
     */
    bool setSolarDiskChordCheckAdaptiveN(int n);
    /**
     * @brief Number of Hammersley samples for chord fallbacks (illumination.solar_disk_chord_fallback_n, default 1024).
     *
     * Changes results, and prints a notice when changed. PTM_SOLAR_CHORD_FALLBACK_N, if set, takes
     * precedence, with a warning if the two differ.
     * @param n  Sample count, 8 to 4096
     * @return false unless 8 <= n <= 4096.
     */
    bool setSolarDiskChordFallbackN(int n);
    /**
     * @brief Start each chord column search from the edge extrapolated from the facet's two previous frames.
     *
     * illumination.solar_disk_chord_temporal: the half-width of the starting bracket in disk radii,
     * 0 for off (the default). Changes results and makes them depend on the frame sequence, so a
     * chunked or restarted run differs from a single run in the first two frames after each start.
     * @param delta  Half-width of the starting bracket [disk radii], 0 (off) to 1
     * @return false unless 0 <= delta <= 1.
     */
    bool setSolarDiskChordTemporal(double delta);
    /// Name of the selected limb-darkening law ("none" or "neckel_labs").
    const std::string& solarLimbDarkening() const { return solar_limb_darkening_; }
    /// Factor k of the rise-epsilon floor h_eps = k l (default 0.2). Values <= 0 are ignored.
    void setRiseKeps(double k) { if (k > 0.0) rise_keps_ = k; }

    /**
     * @brief Fill small interior holes of the core mesh in the shadow geometry (default off).
     *
     * Interior boundary loops (missing triangles, T-junction cracks, not the outer perimeter of a
     * patch) let a grazing Sun reach shadowed facets. initializeScene() triangulates each small
     * closed interior loop and adds the triangles to the shadow BVH as occluders only, like the
     * ring. Also enabled by PTM_ILLUM_SEAL_HOLES=1. Call before the scene is built.
     * @param enable  true fills the holes
     */
    void setSealInteriorHoles(bool enable) { seal_interior_holes_ = enable; }

    /// Stored, not read by the illumination calculation.
    void setMeshResolution(int resolution);
    /// Number of epochs in the time grid. Set before any calculateIllumination* call.
    void setTimeSteps(int steps);
    /// Stored and returned by getAlbedo(). The fluxes are incident irradiance and do not use it.
    void setAlbedo(double albedo);

    /**
     * @brief Use the given ephemeris times as the time grid instead of a uniform grid.
     *
     * The grid may be nonuniform, for example a coarse equilibration block followed by the output
     * cadence. Its size must equal setTimeSteps(). Ignored, with a warning, after loadPositionsFromFile().
     *
     * @param ets_tdb  Ephemeris times [s past J2000, TDB]
     * @note calculateIlluminationOptimized() stops with an error on a size mismatch, while
     *       calculateIlluminationFromMesh() and calculateLocationIllumination() use the uniform grid.
     */
    void setExternalTimeGrid(const std::vector<double>& ets_tdb);
    /// Remove the grid set by setExternalTimeGrid().
    void clearExternalTimeGrid();
    /// True if an external time grid is set.
    bool hasExternalTimeGrid() const { return !external_ets_.empty(); }
    /// SPICE kernel directory. Takes precedence over PTM_SPICE_KERNELS, PTM_DATA_ROOT/kernels and the
    /// compiled-in SPICE_KERNELS_DIR, and is used as given (see initialize_spice()).
    void setKernelsPath(const std::string& path) {
        kernels_path_ = path;
        kernels_path_explicit_ = true;
        kernels_path_resolved_ = false;   // re-report with this rung on top
    }

    /**
     * @brief Every kernel directory that initialize_spice() considered, in order, with its source and the one chosen.
     *
     * Empty before the first initialize_spice(). A missing leapseconds kernel stops a run later, in
     * str2et_c with SPICE(NOLEAPSECONDS), and a caller reporting that failure can print this list.
     */
    static const std::string& spiceKernelSearchReport();

    /// Set the target body by SPICE name (e.g. "EUROPA", "MOON"). The body-fixed frame becomes
    /// IAU_<name> and the NAIF ID is looked up with getSpiceIdForBody().
    void setTargetBody(const std::string& body_name) {
        target_body_name_ = body_name;
        target_body_frame_ = "IAU_" + body_name;
        target_body_id_ = getSpiceIdForBody(body_name);
    }

    /// SPICE metakernel file to load in initialize_spice().
    void setMetaKernel(const std::string& filename) {
        meta_kernel_filename_ = filename;
    }

    /// SPICE metakernel file name.
    std::string getMetaKernel() const {
        return meta_kernel_filename_;
    }

    /**
     * @brief Set the primary body by SPICE name ("JUPITER", "EARTH", "SATURN", "MARS", or "SUN" for none).
     *
     * Sets the primary's radius [km] from the constants. An unknown name gets Earth's radius with a
     * warning. Re-resolves the primary phase law.
     * @param body_name  SPICE name of the primary
     */
    void setPrimaryBody(const std::string& body_name) {
        primary_body_name_ = body_name;
        
        if (body_name == "SUN") {
            primary_is_sun_ = true;
            primary_radius_ = constants::SUN_RADIUS;
        } else {
            primary_is_sun_ = false;
            
            if (body_name == "JUPITER") {
                primary_radius_ = constants::JUPITER_RADIUS;
            } else if (body_name == "EARTH") {
                primary_radius_ = constants::EARTH_RADIUS;
            } else if (body_name == "SATURN") {
                primary_radius_ = constants::SATURN_RADIUS;
            } else if (body_name == "MARS") {
                primary_radius_ = constants::MARS_RADIUS;
            } else {
                primary_radius_ = constants::EARTH_RADIUS;
                std::cerr << "Warning: Unknown primary body '" << body_name 
                        << "', using Earth radius as default" << std::endl;
            }
        }
        refreshPrimaryPhaseLaw();
    }

    /**
     * @brief Configure a built-in body: target, primary, metakernel and albedo from thermal::PlanetaryData.
     *
     * Positions come from SPICE. Call before initialize_spice(), so that the body's own metakernel is loaded.
     * @param body  Built-in body
     */
    void setPlanetaryBody(thermal::PlanetaryBody body);

    /**
     * @brief Configure a generic heliocentric body (no primary) from its orbit and spin definition.
     *
     * With a Keplerian ephemeris source the Sun position is propagated from the orbital elements.
     * With a SPICE source (an SPK from HORIZONS) it comes from SPICE. In both cases the body-fixed
     * frame comes from the spin state, since such SPK files carry no body-fixed frame. Call before
     * initialize_spice().
     * @param body  Orbit, spin state and ephemeris source of the body
     */
    void setGenericBody(const orbital::GenericBody& body);

    /// True if positions come from Keplerian propagation (a generic body with a Keplerian ephemeris).
    bool isKeplerian() const { return use_keplerian_; }

    /// True if the body has a primary (a satellite), false for a heliocentric body.
    bool hasPrimaryBody() const { return has_primary_body_; }

    /// Albedo set by setAlbedo(), setPlanetaryBody() or setGenericBody().
    double getAlbedo() const { return albedo_; }
    
    /// NAIF ID string for a body name. An unknown name returns Europa's ID "502" with a warning.
    static std::string getSpiceIdForBody(const std::string& body_name);
    
    /// SPICE name of the target body.
    std::string getTargetBodyName() const { return target_body_name_; }
    /// SPICE name of the primary body ("SUN" when there is none).
    std::string getPrimaryBodyName() const { return primary_body_name_; }

    /**
     * @brief Compute the illumination of every facet of a mesh at every epoch. The engine's entry point.
     *
     * Builds the Embree scene (and the GPU scene if enabled), initializes SPICE, builds the time grid
     * (the external grid if its size equals setTimeSteps(), otherwise a uniform grid of
     * setTimeSteps() epochs over [start_time, start_time + duration_days)), and fills the Sun and
     * primary positions and, per facet and epoch, the direct solar, primary-reflected and primary IR
     * irradiance [W m^-2]. Illumination is direct plus reflected. The primary IR is kept separately.
     * Above 1e8 facet-epochs the series are held in chunks (see hasChunkedIllumination()).
     *
     * Facet normals are the mesh normals, each flipped to point away from the body center, or,
     * with PTM_ILLUM_TRUE_NORMALS=1, oriented consistently across the mesh so that overhangs keep
     * their downward normals. PTM_ILLUM_TRUE_NORMALS is ignored, with a message, for a mesh whose
     * normals were already replaced by analytic radial ones. These normals are used for illumination
     * only.
     *
     * @param mesh           Mesh with face_centers and face_normals computed, in mesh units
     * @param start_time     UTC start time, any format str2et_c accepts (not used with an external grid)
     * @param duration_days  Length of the uniform grid [days of 86,400 s]
     * @return false if the face properties, the scene or SPICE are not available.
     * @note Positions always come from SPICE or Keplerian propagation here. A positions file loaded
     *       with loadPositionsFromFile() is not used.
     */
    bool calculateIlluminationFromMesh(
        const std::shared_ptr<Mesh>& mesh,
        const std::string& start_time,
        double duration_days);

    /**
     * @brief Older single-facet path: illumination of every facet from vertices and faces, one facet at a time.
     *
     * Normals come from the triangle winding. Direct solar only, by the legacy rule of
     * calculateSolarIlluminationWithFiniteDisk(). Prints a warning once.
     *
     * @param mesh_vertices, mesh_faces  Vertices in mesh units and the vertex indices of each triangle
     * @param start_time     UTC start time (str2et_c format)
     * @param duration_days  Length of the uniform grid [days]
     * @return false on a failure of SPICE, the scene, or the size of the external grid.
     */
    bool calculateIllumination(
        const std::vector<std::array<double, 3>>& mesh_vertices,
        const std::vector<std::array<int, 3>>& mesh_faces,
        const std::string& start_time,
        double duration_days
    );
    
    /**
     * @brief Illumination of every facet from vertices and faces with the batch paths.
     *
     * As calculateIlluminationFromMesh(), with normals computed from the triangle winding and turned
     * to point away from the body center, and chunked storage above 5e8 facet-epochs. Positions from
     * loadPositionsFromFile() are used if loaded. A component (direct, reflected or primary IR) that
     * throws at an epoch is reported on stderr and set to zero for that epoch, and the calculation
     * continues.
     *
     * @param mesh_vertices  Vertex coordinates in mesh units
     * @param mesh_faces     Vertex indices of each triangle
     * @param start_time     UTC start time (str2et_c format)
     * @param duration_days  Length of the uniform grid [days]
     * @return false on a failure of the scene, SPICE, or the size of the external grid.
     */
    bool calculateIlluminationOptimized(
        const std::vector<std::array<double, 3>>& mesh_vertices,
        const std::vector<std::array<int, 3>>& mesh_faces,
        const std::string& start_time,
        double duration_days);
    
    /**
     * @brief Direct solar irradiance [W m^-2] at points on a sphere of radius constants::BODY_RADIUS
     *        (Europa's radius [km], whatever the body).
     *
     * Each point has the radial normal. The single-facet legacy rule is used, with terrain
     * shadowing only if a scene has already been built. If Sun and primary positions are already
     * present (from an earlier calculation or loadPositionsFromFile()), they and their time grid
     * are reused, and start_time and duration_days are ignored.
     *
     * @param locations      (latitude, longitude) pairs [deg]
     * @param start_time     UTC start time (str2et_c format)
     * @param duration_days  Length of the uniform grid [days]
     * @return Map from location index to the series over the time grid. Empty if SPICE fails.
     */
    std::map<int, std::vector<double>> calculateLocationIllumination(
        const std::vector<std::pair<double, double>>& locations,
        const std::string& start_time,
        double duration_days
    );
    
    /// Illumination (direct plus primary-reflected) [W m^-2], flat [face * time_steps + t]. Empty
    /// when the series are held in chunks.
    const std::vector<double>& getIllumination() const;
    /// Epochs of the time grid, ephemeris time [s past J2000].
    const std::vector<double>& getTimes() const;
    /// Epochs of the time grid as UTC strings (ISO calendar to the millisecond, or "Time <i>"
    /// after loadPositionsFromFile()).
    const std::vector<std::string>& getTimeStrings() const { return time_strings_; }
    /// Declared but not defined. Use getIlluminationValue().
    std::vector<std::pair<double, double>> getIlluminationForFace(int face_idx) const;
    /// Sun position at each epoch, target body-fixed frame [km].
    std::vector<std::array<double, 3>> getSunPositions() const;
    /// Primary position at each epoch, target body-fixed frame [km]. Zero vectors for a body without a primary.
    std::vector<std::array<double, 3>> getPrimaryPositions() const;
    
    /**
     * @brief Read the time grid and the Sun and primary positions from a text file instead of SPICE.
     *
     * Lines starting with # at the top are skipped. Each data line is
     * "index, ET, sun_x, sun_y, sun_z, primary_x, primary_y, primary_z", with positions in the
     * target body-fixed frame [km]. A count other than setTimeSteps() is warned about, not refused.
     * Used by calculateIllumination(), calculateIlluminationOptimized() and
     * calculateLocationIllumination(), not by calculateIlluminationFromMesh().
     * @param filename  Path of the positions file
     * @return false if the file cannot be opened.
     */
    bool loadPositionsFromFile(const std::string& filename);
    /**
     * @brief Resolve the kernel directory and load SPICE kernels (once per process).
     *
     * The directory is, in order: setKernelsPath(), PTM_SPICE_KERNELS, PTM_DATA_ROOT/kernels, and the
     * compiled-in SPICE_KERNELS_DIR. The first two are used as given. The last two are skipped if
     * they contain no lsk/naif0012.tls. For a Keplerian body only the leapseconds kernel is loaded.
     * Otherwise the metakernel is loaded.
     * @param verbose  Print the kernel loads and run the SPICE diagnostic checks
     * @return false if the kernel directory is unresolved or the metakernel cannot be loaded. In
     *         Keplerian mode a missing leapseconds kernel gives a warning, not false.
     * @note The loaded state is process-wide: after the first successful call, later calls (from any
     *       object) do not load another metakernel. Set the body before the first call.
     */
    bool initialize_spice(bool verbose = false);
    /// Ephemeris time [s past J2000] of a time string (str2et_c). Needs the leapseconds kernel.
    double convertTimeToET(const std::string& time_str);
    /**
     * @brief Sun position relative to the target at ephemeris time et, target body-fixed frame [km].
     *
     * SPICE: spkpos_c in IAU_<target> with light time and stellar aberration (LT+S), or for a generic
     * body the inertial position rotated by the spin state. If SPICE fails at et (for example outside
     * the SPK coverage), Keplerian propagation is used where an orbit is configured and a zero vector
     * otherwise. Such epochs are counted for reportEphemerisFallback().
     * @param et  Ephemeris time [s past J2000]
     * @return Sun position [km], or a zero vector as described above.
     * @note Not thread-safe: it updates the fallback counters, and CSPICE is not reentrant.
     */
    std::array<double, 3> getSunPosition(double et);
    /// Primary position relative to the target at et, target body-fixed frame [km] (spkpos_c, LT+S).
    /// A zero vector for a body without a primary or in Keplerian mode.
    std::array<double, 3> getPrimaryPosition(double et);

    // ----------------------------------------------------------------------
    // Ephemeris provenance
    // ----------------------------------------------------------------------

    /**
     * @brief Record of the Keplerian fallback of getSunPosition() and of the SPK coverage check.
     *
     * The fallback counter detects a run window that is only partly covered by the SPK.
     * checkSpkCoverage() detects an uncovered window before the run starts.
     */
    struct EphemerisFallbackReport {
        bool        spice_mode      = false;  // false: configured Keplerian, the other fields are not used
        long long   sun_queries     = 0;      // getSunPosition() calls in SPICE mode
        long long   sun_fallbacks   = 0;      // of which served by the fallback
        // ET span served by the fallback [s past J2000]. Starts as an empty interval and is
        // meaningful only when sun_fallbacks > 0.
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
    /// The fallback and coverage record.
    const EphemerisFallbackReport& ephemerisFallbackReport() const {
        return ephemeris_report_;
    }

    /**
     * @brief Check that the loaded SPK covers the target body over the run window.
     *
     * The window must include the equilibration prefix, which starts before start_time.
     *
     * @param et_start, et_end  Window [s past J2000]
     * @param strict            Return false if the window is not covered (otherwise warn and continue)
     * @return true if the run may proceed. Always true, with nothing printed, for a Keplerian body.
     */
    bool checkSpkCoverage(double et_start, double et_end, bool strict);

    /// Print, at the end of a run, how many Sun epochs the Keplerian fallback served (also when none
    /// did). Prints nothing for a Keplerian body.
    void reportEphemerisFallback() const;

    /// key=value lines for provenance.txt: ephemeris mode, fallback count, fraction and span, and the
    /// coverage check.
    std::string ephemerisProvenanceBlock() const;

    /// key=value lines for provenance.txt: whether GPU illumination was requested, how many
    /// direct-solar passes ran on the GPU, and the first pass that fell back to the CPU and why.
    /// Empty if the GPU tracer was never requested.
    std::string gpuIlluminationProvenanceBlock() const;

    /// Point at latitude lat [deg], longitude lon [deg] on a sphere of the given radius (x toward lon = 0, z north).
    static std::array<double, 3> cartesianFromLatLon(double lat, double lon, double radius = 1.0);
    /// (latitude, longitude) [deg] of a point, longitude in (-180, 180].
    static std::pair<double, double> latLonFromCartesian(double x, double y, double z);

    /// Primary thermal IR irradiance [W m^-2], flat [face * time_steps + t]. Empty when chunked.
    const std::vector<double>& getPrimaryIRFlux() const {
        return primary_ir_values_;
    }

    /// (ephemeris time [s], primary IR irradiance [W m^-2]) at every epoch for one facet.
    std::vector<std::pair<double, double>> getPrimaryIRFluxForFace(int face_idx) const;

    /// Include sunlight reflected by the primary (default true).
    void setIncludePrimaryReflection(bool include) { include_primary_reflection_ = include; }
    /// True if sunlight reflected by the primary is included.
    bool getIncludePrimaryReflection() const { return include_primary_reflection_; }

    /**
     * @brief Select the phase law of the light reflected by the primary (illumination.primary_phase_function).
     *
     * "auto" (default) gives "earth_empirical" when the primary is Earth and "lambert" otherwise.
     * The laws are in primary_disk.h.
     *
     * @param name               "auto", "lambert" or "earth_empirical"
     * @param force_any_primary  Allow "earth_empirical" for a primary other than Earth
     * @return false for any other name.
     */
    bool setPrimaryPhaseFunction(const std::string& name, bool force_any_primary);
    /// True for a name setPrimaryPhaseFunction() accepts.
    static bool isKnownPrimaryPhaseFunction(const std::string& name);
    /// The law applied to the configured primary, "lambert" or "earth_empirical" ("auto" resolved).
    std::string primaryPhaseFunctionResolved() const;
    /// Empty if the selected law suits the configured primary, otherwise the reason it does not
    /// ("earth_empirical" for a primary other than Earth without force_any_primary). Call after
    /// setPlanetaryBody() or setGenericBody().
    std::string primaryPhaseFunctionRefusal() const;
    /// provenance.txt lines: requested and resolved law, and A_B, p, q and the coefficients.
    std::string primaryPhaseFunctionProvenanceBlock() const;

    /**
     * @brief Enable the per-facet ray budget for the primary's disk (primary_disk.h).
     *
     * The budget uses the coldest temperature a facet can have, T_floor = (Qb/(eps sigma))^(1/4),
     * from the same emissivity and interior heat flow as the thermal model. Call before
     * calculateIllumination*. Without this call every split probe gets PRIMARY_DISK_SAMPLES rays,
     * with a warning.
     *
     * @param emissivity       Surface emissivity, > 0 (otherwise ignored with a warning)
     * @param floor_flux_w_m2  Interior heat flow Qb [W m^-2]. With Qb <= 0 no tier meets the budget,
     *                         which is reported once.
     */
    void setPrimaryDiskBudget(double emissivity, double floor_flux_w_m2);

    /// Direct solar irradiance [W m^-2], flat [face * time_steps + t]. Empty when chunked.
    const std::vector<double>& getDirectSolarValues() const { return direct_solar_values_; }
    /**
     * @brief Smallest angular size of the core triangle that blocks the Sun, per facet, for the cadence advisor.
     *
     * Over the given Sun positions at which the Sun is above the facet's plane, a ray from the facet
     * centroid toward the Sun passes the source triangle and the facet's own relief (rise below 0.2
     * times the source's mean edge), and the first remaining hit is the occluder. Its angular size is
     * delta = l_b/d_b [rad], with l_b its mean edge and d_b the hit distance. Ring, filled-hole and
     * seam-curtain triangles are in the same Embree geometry as the core and are sized the same way.
     * The result is +inf when no sample is blocked, and pi only for a block at zero distance. Reads
     * the scene only and changes no result.
     *
     * @param face_centers, face_normals  Per-facet arrays in core-facet order (facet i is Embree
     *                                    primitive i, which is skipped as the source), mesh units
     * @param sun_positions_km            Sun positions, target body-fixed frame [km]
     * @return Per-facet delta, or an empty vector without a CPU Embree scene.
     */
    std::vector<float> probeBlockerAngles(const std::vector<std::array<double, 3>>& face_centers,
                                          const std::vector<std::array<double, 3>>& face_normals,
                                          const std::vector<std::array<double, 3>>& sun_positions_km) const;
    /// Primary-reflected irradiance [W m^-2], flat [face * time_steps + t]. Empty when chunked.
    const std::vector<double>& getPrimaryReflectedValues() const { return primary_reflected_values_; }

    /// Print debug messages.
    void setDebugOutput(bool enabled) { debug_output_enabled_ = enabled; }

    /// Show the progress bar of the illumination loop (default true).
    void setShowProgress(bool show) { show_progress_ = show; }

    /**
     * @brief Add occluder-only geometry, such as a coarse ring of terrain around the core mesh.
     *
     * The triangles are added to the shadow BVH so that distant terrain shadows the core. They are
     * not solved thermally, not in the view factors, and not written out. Call before the scene is
     * built. An empty set changes nothing.
     * @note Available on CPU-only builds as well. Do not move it inside the PTM_GPU_OPENCL block.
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
     * @brief Use the GPU BVH ray tracer for the direct-solar shadow rays.
     *
     * Initializes the tracer on the devices set by configureGPURayTracingDevices(). Passes the GPU
     * cannot run fall back to the CPU and are recorded in gpuIlluminationProvenanceBlock(). Call
     * before the scene is built (calculateIllumination*), which uploads the BVH and mesh.
     * @param enable  false turns the GPU tracer off
     * @return true if the tracer is ready (or enable is false).
     */
    bool enableGPURayTracing(bool enable = true);

    /**
     * @brief Select the GPUs for ray tracing.
     *
     * Call before enableGPURayTracing(), which creates the device pool from these settings. The
     * defaults use one GPU.
     *
     * @param gpu_devices           Number of GPUs (>= 1), or 0 for all available
     * @param gpu_device_ids        If not empty, these device indices (from
     *                              OpenCLContext::enumerateGPUs()) instead of gpu_devices
     * @param inter_batch_pause_ms  Pause between batches on one device [ms], to stay within the
     *                              driver's watchdog limit
     */
    void configureGPURayTracingDevices(int gpu_devices,
                                       const std::vector<int>& gpu_device_ids,
                                       int inter_batch_pause_ms = 0);

    /**
     * @brief File for caching the GPU BVH between runs. Empty disables the cache.
     *
     * If the file exists when the scene is built, the BVH is read from it instead of being built
     * (the SAH build dominates the start-up time on meshes of millions of facets). Otherwise it is
     * written there after the build.
     * @param path  Cache file, empty for none
     */
    void setBVHCacheFile(const std::string& path) { bvh_cache_file_ = path; }
    /// BVH cache file, empty if none.
    const std::string& getBVHCacheFile() const { return bvh_cache_file_; }

    /// True if GPU ray tracing is enabled.
    bool isGPURayTracingEnabled() const { return use_gpu_ray_tracer_; }

    /// Counters of the GPU ray tracer, summed over devices.
    struct GPURayTracerStats {
        size_t rays_traced = 0;
        double total_time_ms = 0;
        double kernel_time_ms = 0;
    };
    /// Counters of the GPU ray tracer (zero without a device pool).
    GPURayTracerStats getGPURayTracerStats() const;
#endif

    /// Illumination (direct plus reflected) [W m^-2] of facet face_idx at epoch time_idx, from the
    /// flat or chunked store. 0 for an index out of range.
    double getIlluminationValue(size_t face_idx, size_t time_idx) const;
    /// Direct solar irradiance [W m^-2], as getIlluminationValue().
    double getDirectSolarValue(size_t face_idx, size_t time_idx) const;
    /// Primary-reflected irradiance [W m^-2], as getIlluminationValue().
    double getPrimaryReflectedValue(size_t face_idx, size_t time_idx) const;
    /// Primary thermal IR irradiance [W m^-2], as getIlluminationValue().
    double getPrimaryIRValue(size_t face_idx, size_t time_idx) const;

    /**
     * @brief Replace zero direct flux in shadow by the bowl-crater estimate of calculateShadowFlux() (default off).
     *
     * @param enable                true enables the estimate
     * @param diameter_depth_ratio  Crater diameter/depth D. A value below 1 is inverted, with a warning.
     * @note The engine enables it while it parses --body on the command line, if
     *       thermal.enable_shadow_flux or an earlier --shadow-flux is set.
     */
    void enableShadowFlux(bool enable, double diameter_depth_ratio = 8.0) {
        enable_shadow_flux_ = enable;
        crater_diameter_depth_ratio_ = diameter_depth_ratio;
        if (diameter_depth_ratio < 1.0) {
            std::cerr << "Warning: diameter/depth ratio should be > 1. Using inverse." << std::endl;
            crater_diameter_depth_ratio_ = 1.0 / diameter_depth_ratio;
        }
    }
    
    /// Albedo and emissivity used by calculateShadowFlux().
    void setBodyOpticalProperties(double albedo, double emissivity) {
        body_albedo_ = albedo;
        body_emissivity_ = emissivity;
    }
    
    /**
     * @brief Flux [W m^-2] on a shadowed floor of a spherical bowl crater, after Ingersoll et al. (1992).
     *
     * f = 1/(1 + D^2/4) is the fraction of the hemisphere the bowl occupies seen from its floor, with
     * D the diameter/depth ratio. For D > 10 the result is F sin(e0) (1 - A)/(D^2/4) [1 + A(1 - f)/eps],
     * with F the solar flux at the body and e0 the Sun's elevation above the local horizontal
     * (radial vertical). For D <= 10 only the scattered sunlight is included, without the thermal
     * emission of the walls. 0 when the Sun is below the horizon.
     *
     * @param face_center    Facet center, body-centered, same units as sun_position
     * @param face_normal    Not used
     * @param sun_position   Sun position, target body-fixed frame
     * @return Flux [W m^-2], 0 when the Sun is below the horizon.
     * @note F is computed as SOLAR_CONSTANT/(|sun - face|/KM_PER_AU)^2, which needs positions in km.
     *       The single-facet and batch direct-solar paths pass them in meters.
     */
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
    // tnear of the batched occlusion path for an origin in scene coordinates (see shadowRayTnear()).
    // traceOccluded and shadowRayTnear both call it.
    static float tnearForLocalOrigin(const std::array<double, 3>& org_local);

    std::vector<uint8_t> traceOccluded(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions,
        bool coherent = false);

    // Occlusion test with topological self-skip (setTopoSelfSkip). Repeated rtcIntersect1 per ray,
    // skipping hits on the source facet and its neighbors within selfskip_rings_ edge rings
    // (face_skip_off_, face_skip_nbr_). Blocked only on the first hit outside that set. Origins are
    // at the facet, with no offset. src_faces[i] is the source core facet of ray i (-1: no skip).
    std::vector<uint8_t> traceOccludedSelfSkip(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions,
        const std::vector<int>& src_faces);

    // Build the self-skip lists in CSR form (breadth-first search over selfskip_rings_ edge rings of
    // the merged mesh). Called from initializeScene when use_topo_selfskip_ is set. n_core is the
    // number of core facets, faces_all the merged core and occluder connectivity (primID order).
    void buildSelfSkipAdjacency(const std::vector<std::array<int, 3>>& faces_all, size_t n_core);

    // Rise-epsilon occlusion test (setRiseEps). The ray starts at the source centroid c_src with no
    // offset, so a hit at distance t rises dz = t (dir . n_src) above the source plane. Hits with
    // dz < h_eps = rise_keps_ face_edge_local_[src] are the facet's own relief and are passed. The
    // first hit with dz >= h_eps blocks. The source primID is skipped as well, since dz is about 0
    // there and float32 rounding decides it. src_faces[i] and src_normals[i] are the source core
    // facet and its outward normal for ray i.
    std::vector<uint8_t> traceOccludedRiseEps(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions,
        const std::vector<int>& src_faces,
        const std::vector<std::array<double, 3>>& src_normals);
    // One ray of traceOccludedRiseEps. By default a single rtcOccluded1 whose filter rejects the
    // source primID and hits rising less than h_eps (any hit, as in the GPU kernel). With
    // use_rise_eps2_ it runs the closest-hit march (riseEpsMarch), which the multi-hit test needs.
    bool occludedRiseEps1(const std::array<double, 3>& origin,
                          const std::array<double, 3>& direction,
                          int src,
                          const std::array<double, 3>& src_normal) const;
    // Up to 16 rays of occludedRiseEps1 from one origin and source facet, as one Embree packet
    // (rtcOccluded16). Each lane gets the same float ray and filter inputs occludedRiseEps1 builds.
    // Valid only on the default filter path: callers check riseEpsPacketOK() first.
    void occludedRiseEpsPacket(const std::array<double, 3>& origin, const std::array<double, 3>* directions,
                               int m, int src, const std::array<double, 3>& src_normal, bool* blocked,
                               int packet_width) const;
    bool riseEpsPacketOK() const { return embree_scene_ && use_rise_eps_ && !use_rise_eps2_ && !rise_filter_audit_; }
    // Closest-hit march of the rise-epsilon test. org_local in scene coordinates, (ddx, ddy, ddz) unit.
    bool riseEpsMarch(const std::array<double, 3>& org_local, double ddx, double ddy, double ddz,
                      int src, const std::array<double, 3>& ns, double h_eps, double dir_dot_n) const;

    // Fan triangulation of the small interior boundary loops of the core mesh (missing triangles,
    // T-junction cracks), excluding the outer perimeter (the boundary component whose extent spans
    // the mesh). Returns occluder-only triangles in core vertex indices, which initializeScene adds
    // to the shadow BVH when seal_interior_holes_ is set. Only closed, well-formed loops are filled.
    // Open or non-manifold components are skipped with a warning.
    std::vector<std::array<int, 3>> buildInteriorHoleFill(
        const std::vector<std::array<double, 3>>& vertices,
        const std::vector<std::array<int, 3>>& faces) const;

    // True if the ray meets the sphere of radius lunar_radius about the body center at t > 0.001
    // (same units as the origin). Used with the facet's own radius by the single-facet path.
    bool checkLunarHorizon(
        const std::array<double, 3>& ray_origin,
        const std::array<double, 3>& ray_direction,
        double lunar_radius = 1737400.0) const;
    
    bool use_geometric_horizon_ = true; // see setUseGeometricHorizon()
    
    // Thread-local batch storage
    static thread_local RayBatch tls_batch;
    
    // Thread-local batching vectors for optimized ray tracing
    static thread_local std::vector<std::array<double, 3>> tls_ray_origins;
    static thread_local std::vector<std::array<double, 3>> tls_ray_directions;
    static thread_local std::vector<int> tls_ray_results;
    static thread_local size_t tls_batch_size;
    
    // Batch collection parameters
    static constexpr size_t COLLECTION_BATCH_SIZE = 64;   // rays collected before processing
    static constexpr size_t MAX_BATCH_SIZE = 16;          // packet width, 16 lanes for AVX-512

    // Chunked storage for very large meshes: chunk i holds facets [i chunk_size_, (i + 1) chunk_size_)
    // as [local_face * time_steps + t]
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
    /**
     * @brief True if the series are held in chunks and every chunk of all four series is still filled.
     *
     * The get*Value() accessors can then answer for every facet and epoch. Empty flat arrays do not
     * prove this, since releaseChunkedStorage() and takeChunkedSeries() empty the chunks too, after
     * which the accessors return 0.
     */
    bool hasChunkedIllumination() const {
        if (!using_chunked_storage_) return false;
        // Each of the four outer vectors must be nonempty, and each of their chunks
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

    /**
     * @brief Move the chunked series into four flat arrays [face * time_steps + t], emptying the chunks.
     *
     * Chunk i holds facets [i chunk_size, ...) in the same layout, so each flat array is its chunks
     * concatenated (a single chunk is moved). illumination receives the storage of the illumination
     * chunks, which the caller must overwrite.
     *
     * @param num_faces          Facet count of the mesh
     * @param total_time_steps   Epoch count, must equal setTimeSteps()
     * @param illumination, direct_solar, primary_reflected, primary_ir  Receive the four series [W m^-2]
     * @return false, with nothing changed, unless the storage is chunked, total_time_steps equals the
     *         model's step count, and each series holds num_faces * total_time_steps values.
     */
    bool takeChunkedSeries(size_t num_faces, int total_time_steps,
                           std::vector<double>& illumination,
                           std::vector<double>& direct_solar,
                           std::vector<double>& primary_reflected,
                           std::vector<double>& primary_ir);

    /// Free the chunked series and return to flat storage.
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

    // --- probes for passive measurement products (flux cubes) ------------
    // A probe asks the scene whether a ray is blocked and uses the engine's
    // primary-body photometry, without becoming part of the scene: it does not
    // occlude, emit, scatter or enter the view factors. These wrappers add no
    // physics of their own.

    /**
     * @brief True if the ray from origin along direction hits the Embree scene (one ray).
     *
     * @param origin     Ray origin, mesh frame and units
     * @param direction  Unit direction
     * @note With no scene this returns false (not blocked) and warns once, so a caller must check
     *       hasEmbreeScene() first. probeOccludedBatch() returns blocked in that case.
     */
    bool probeOccluded(const std::array<double, 3>& origin,
                       const std::array<double, 3>& direction);
    /**
     * @brief The open-mesh body-sphere test of the direct Sun, for a probe ray.
     *
     * True if the forward ray from origin along the unit direction hits the sphere of radius R_occ
     * (bodyOcclusionRadius()) about the body center at t > 0. False on a closed mesh or with no R_occ.
     * On an open patch the Embree scene has no geometry below the terrain, so a probe needs both tests.
     *
     * @param origin     Ray origin, mesh frame and units
     * @param direction  Unit direction
     * @return true if the ray hits the R_occ sphere at t > 0.
     */
    bool probeBodySphereBlocks(const std::array<double, 3>& origin,
                               const std::array<double, 3>& direction) const;
    /// Primary thermal IR irradiance [W m^-2] for a mean disk cosine and the distance to the
    /// primary [km], by the engine's own formula.
    double probePrimaryHeating(double mean_cos, double primary_distance);
    /// Primary-reflected irradiance [W m^-2] by the engine's own formula and phase law. Positions
    /// in km, target body-fixed frame. primary_direction is the unit vector toward the primary.
    double probePrimaryReflected(double mean_cos,
                                 const std::array<double, 3>& primary_direction,
                                 const std::array<double, 3>& sun_position,
                                 const std::array<double, 3>& primary_position,
                                 double primary_distance);
    /// Radius of the primary [km], or 0 for a body without a primary (a probe then treats the
    /// primary as absent, not as a point at the origin).
    double primaryRadiusKm() const { return has_primary_body_ ? primary_radius_ : 0.0; }
    /// True once the Embree scene is built.
    bool hasEmbreeScene() const { return embree_scene_ != nullptr; }

    // ---- illumination.resolve_occultations (occultation.h) ------------------------------------------

    /// Keep a copy of the illumination normals of calculateIlluminationFromMesh() (default off), so
    /// that calculateDirectSolarUnocculted() can use the same normals as the frames.
    void setRetainIlluminationNormals(bool on) { retain_illum_normals_ = on; }
    /// The retained illumination normals, empty unless setRetainIlluminationNormals(true).
    const std::vector<std::array<double, 3>>& illuminationNormals() const { return illum_normals_; }
    /**
     * @brief Direct solar irradiance [W m^-2] of every facet with the primary's occultation of the Sun switched off.
     *
     * Runs the CPU direct-solar dispatcher (the selected solar disk scheme, terrain, horizon, rise
     * epsilon) with every primary-occultation test disabled for the duration of the call. Those tests
     * depend on a runtime flag only, so the traced code is the code that computed the frames.
     *
     * @param face_centers, face_normals  Full mesh arrays (use illuminationNormals())
     * @param sun_position                Sun position, target body-fixed frame [km]
     * @param direct_solar_values         Output, one value per facet
     */
    void calculateDirectSolarUnocculted(const std::vector<std::array<double, 3>>& face_centers,
                                        const std::vector<std::array<double, 3>>& face_normals,
                                        const std::array<double, 3>& sun_position,
                                        std::vector<double>& direct_solar_values);
    /**
     * @brief Figure of the primary from the loaded SPICE kernels.
     *
     * a_km is the mean of the two equatorial radii and c_km the polar radius (bodvrd RADII) [km].
     * pole is the primary's +z axis, IAU_<primary>, as a unit vector in the target's body-fixed frame
     * at et (pxform).
     * @param et    Ephemeris time [s past J2000]
     * @param a_km  Receives the mean equatorial radius [km]
     * @param c_km  Receives the polar radius [km]
     * @param pole  Receives the unit pole vector, target body-fixed frame
     * @param why   Receives the reason on failure
     * @return false, with the reason in why, if the kernels do not supply them or positions do not
     *         come from SPICE.
     */
    bool primaryFigureFromSpice(double et, double& a_km, double& c_km, std::array<double, 3>& pole,
                                std::string& why);
    /// True if getSunPosition() and getPrimaryPosition() come from SPICE (not a positions file, not
    /// Keplerian), so they are valid at any epoch between the frames.
    bool positionsFromSpice() const { return !use_keplerian_ && !precomputed_positions_loaded_; }
    /// Radius R_occ of the open-mesh body sphere (mesh units, 0 until the scene is built): the
    /// smallest centroid radius over the core and ring facets.
    double bodyOcclusionRadius() const { return body_radius_occ_native_; }
    /// Which geometry supplied R_occ, "core" or "ring".
    const std::string& bodyOcclusionRadiusSource() const { return body_radius_occ_source_; }
    /// True if the core mesh is an open patch (has boundary edges).
    bool meshIsOpen() const { return mesh_is_open_; }

    /**
     * @brief Test primary-disk probe and sample rays against the open-mesh body sphere (default on).
     *
     * The test is the one applied to the direct Sun. Off lets a facet tilted toward a primary below
     * the body's limb receive its IR and reflected light through the body, with a warning.
     * Config key illumination.primary_disk_body_cull, recorded in provenance.txt.
     * @param on  false disables the cull
     */
    void setPrimaryDiskBodyCull(bool on) { primary_disk_body_cull_ = on; }
    /// True if the primary-disk body cull is on.
    bool primaryDiskBodyCull() const { return primary_disk_body_cull_; }
    /// Primary-disk rays blocked by the body cull over the life of this model (0 when off, on a
    /// closed mesh, or if the primary never sets below the limb).
    size_t primaryDiskBodyCulledRays() const { return primary_disk_body_culled_rays_; }

    /**
     * @brief Occlusion of many rays at once, on the parallel batch path (and the GPU when it is ready).
     *
     * For passes that cast of order 1e8 rays, such as the shadow-depth pass. It is the engine's own
     * batched occlusion test and adds no physics.
     *
     * @param origins     Ray origins, mesh frame and units
     * @param directions  Ray directions
     * @param blocked     Output, one byte per ray, 1 if blocked
     * @note With no scene every ray is reported blocked, with a warning once.
     */
    void probeOccludedBatch(const std::vector<std::array<double, 3>>& origins,
                            const std::vector<std::array<double, 3>>& directions,
                            std::vector<uint8_t>& blocked);

    /**
     * @brief The tnear the batched occlusion path uses for a ray from origin_world, in mesh units.
     *
     * tnear = max(16 ulp(r), max(1e-6 r, 0.01)) with r the distance of the origin from the scene
     * origin. With the scene origin offset applied this is 0.01 (1 cm on a meter mesh). Without it,
     * r is the body radius and tnear is 1.74 m on the Moon, so rays would skip the first 1.74 m of
     * terrain. Computed by the same function the rays use.
     *
     * @param origin_world  Ray origin, mesh frame and units
     * @return tnear [mesh units].
     */
    double shadowRayTnear(const std::array<double, 3>& origin_world) const;
    /// True if the scene coordinates are shifted to an origin near the mesh (see shadowRayTnear()).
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
    
    void printSIMDInfoTemporary();
    
    // Default target and primary bodies
    std::string target_body_name_ = "EUROPA";       // Default target body
    std::string primary_body_name_ = "JUPITER";     // Default primary body
    std::string target_body_frame_ = "IAU_EUROPA";  // Default reference frame
    std::string target_body_id_ = "502";            // Default SPICE ID for Europa
    std::string meta_kernel_filename_ = "europa.tm";  // Default meta-kernel

    // True when the body has no primary (primary set to "SUN"). Also set temporarily by
    // calculateDirectSolarUnocculted() to switch off every primary-occultation test.
    bool primary_is_sun_ = false;
    bool retain_illum_normals_ = false;                       // resolve_occultations
    std::vector<std::array<double, 3>> illum_normals_;        // copy of the frames' illumination normals
    double primary_radius_ = constants::JUPITER_RADIUS;  // primary radius [km], set with the primary
    bool has_primary_body_ = true;  // true for a satellite (Europa and Jupiter), false for a heliocentric body

    // Memo of the primary-disk visibility. calculatePrimaryIRBatch and calculatePrimaryReflectedBatch
    // are called back to back with the same arguments, so one evaluation serves both. Both call
    // sites are outside OpenMP regions, so no lock is needed. Key: the data() pointers of the two
    // vectors, the facet count, and the primary and Sun positions, all compared for equality. The Sun
    // position is in the key for the per-facet ray budget, not for the visibility itself.
    std::vector<double> primary_vis_mean_cos_;   // <cos theta> over the disk
    std::vector<double> primary_vis_dist_km_;    // facet to primary center [km]
    const void* primary_vis_key_centers_ = nullptr;
    const void* primary_vis_key_normals_ = nullptr;
    std::array<double, 3> primary_vis_key_pos_ = {0.0, 0.0, 0.0};
    std::array<double, 3> primary_vis_key_sun_ = {0.0, 0.0, 0.0};
    size_t primary_vis_key_n_ = static_cast<size_t>(-1);

    // Reuse of the terrain-visible fraction V across steps (PRIMARY_DISK_REUSE_CELL_FRACTION in
    // primary_disk.h). The horizon clip and the distance are recomputed from the true primary position
    // on every call. V is refreshed when the lattice cell changes, not after a step count, so chunked
    // and warm-started runs agree with a single run.
    std::vector<double> primary_vis_terrain_;    // V in [0, 1] per facet, -1 if not evaluated in this cell
    std::array<long long, 3> primary_vis_cell_ = {0, 0, 0};
    const void* primary_vis_terrain_centers_ = nullptr;
    const void* primary_vis_terrain_normals_ = nullptr;
    bool primary_vis_cell_valid_ = false;

    // Reuse lattice spacing as a fraction of the primary radius, read once from
    // PRIMARY_DISK_REUSE_CELL_FRACTION or the PTM_PRIMARY_DISK_REUSE_FRACTION override, which is
    // reported when used.
    static double primaryDiskReuseFraction();

    // Per-facet primary-disk ray budget (setPrimaryDiskBudget). Unset, the budget is off and every
    // split probe gets PRIMARY_DISK_SAMPLES rays, which is reported once.
    double primary_budget_eps_sigma_  = 0.0;   // emissivity * sigma
    double primary_budget_floor_flux_ = 0.0;   // Qb [W m^-2]
    bool   primary_budget_configured_ = false;
    void warnPrimaryBudgetUnconfiguredOnce() const;

    // Generic body / Keplerian propagation support
    bool use_keplerian_ = false;
    std::unique_ptr<orbital::KeplerianPropagator> keplerian_propagator_;
    std::unique_ptr<orbital::BodyFixedFrame> body_fixed_frame_;
    double keplerian_epoch_et_ = 0.0;  // ET offset for Keplerian epoch

    // Keplerian fallback counters. Not atomic: getSunPosition() is called from serial loops over
    // epochs only, and CSPICE is not reentrant, so it must not be called in parallel anyway.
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

    // Mean of max(cos theta, 0) over the primary's disk, clipped by the horizon plane and weighted by
    // the terrain-visible fraction, into primary_vis_mean_cos_ and primary_vis_dist_km_. The Sun
    // position is used only by the per-facet ray budget, which prices a facet by the primary flux it
    // could receive, including reflected sunlight that depends on the phase angle.
    void updatePrimaryDiskVisibility(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<std::array<double, 3>>& face_normals,
        const std::array<double, 3>& primary_position,
        const std::array<double, 3>& sun_position);

    // Primary IR and reflected irradiance [W m^-2] for a mean disk cosine from
    // updatePrimaryDiskVisibility, which equals dot(normal, primary direction) for a disk wholly
    // above the horizon and unobstructed. Distance to the primary [km].
    double calculatePrimaryHeating(
        double mean_cos,
        double primary_distance);

    double calculatePrimaryReflectedLight(
        double mean_cos,
        const std::array<double, 3>& primary_direction,
        const std::array<double, 3>& sun_position,
        const std::array<double, 3>& primary_position,
        double primary_distance);
    // The same quantity under a non-Lambert phase law. A separate copy of the geometry, so a change to
    // the geometry of one must be made in both.
    double calculatePrimaryReflectedLightPhaseLaw(
        double mean_cos,
        const std::array<double, 3>& primary_direction,
        const std::array<double, 3>& sun_position,
        const std::array<double, 3>& primary_position,
        double primary_distance);

    // num_samples is the number of disk samples when the full-disk shortcut does not apply (at
    // least 8, more during an eclipse).
    double calculateSolarIlluminationWithFiniteDisk(
        const std::array<double, 3>& face_center,
        const std::array<double, 3>& face_normal,
        const std::array<double, 3>& sun_position,
        const std::array<double, 3>& primary_position,
        int num_samples = 9,     // disk samples (see above)
        int src_face = -1);      // source core facet for self-skip and rise epsilon (-1 = off)

    // Primary thermal IR irradiance per facet [W m^-2]. Takes (primary, sun), the reverse of
    // calculatePrimaryReflectedBatch, which takes (sun, primary).
    void calculatePrimaryIRBatch(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<std::array<double, 3>>& face_normals,
        const std::array<double, 3>& primary_position,
        const std::array<double, 3>& sun_position,
        std::vector<double>& ir_values);

public:
    /**
     * @brief Direct solar irradiance [W m^-2] by the legacy center-ray rule, for the facets face_ids only.
     *
     * face_centers and face_normals are the full mesh arrays, indexed by facet id, and the value of
     * facet f is written to direct_solar_values[f] (resized to the mesh if smaller, other entries
     * unchanged). A compacted subset cannot be passed: the facet id is the source primitive for
     * self-skip and rise epsilon and the seed of the sample rotation, so a subset position in its
     * place would let a facet's shadow ray hit its own triangle. Public for the regression test.
     * Requires a built scene, and throws if the arrays do not match its core facet count.
     *
     * @param face_centers, face_normals      Full mesh arrays, mesh units
     * @param face_ids                        Facets to compute
     * @param sun_position, primary_position  Target body-fixed frame [km]
     * @param num_samples                     Disk samples when the center ray is blocked or the Sun's
     *                                        center is below the facet plane (at least 8),
     *                                        max(64, 4 num_samples) while the primary overlaps the Sun
     * @param direct_solar_values             Output, indexed by facet id [W m^-2]
     */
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
    // Chord screen: the center, chord_ring_n_[0] probes at radius chord_ring_r_[0] and chord_ring_n_[1]
    // at chord_ring_r_[1] (disk radii). Sparser screens miss slivers at the limb or occluders at the
    // side of the disk (docs/solar-disk-scheme.md).
    int    chord_ring_n_[2] = {16, 8};
    double chord_ring_r_[2] = {0.999, 0.6};
    int    chord_verify_n_ = 128;         // edge-consistency check points (0 = off)
    double chord_verify_margin_ = 0.005;  // ignore check points within this distance (disk radii) of the fit
    int    chord_fallback_n_ = 1024;      // Hammersley samples when the chord does not apply
    int    chord_packets_ = 16;           // Embree packet width for the chord rays, PTM_SOLAR_CHORD_PACKETS=0|4|8|16
    bool   chord_fallback_env_ = false;   // PTM_SOLAR_CHORD_FALLBACK_N was applied
    int    chord_check_adaptive_n_ = 0;   // 0 = off (see setSolarDiskChordCheckAdaptiveN)
    double chord_temporal_delta_ = 0.0;   // 0 = off (see setSolarDiskChordTemporal)
    struct SdFitHist { uint64_t call = ~0ull; int8_t st = 0; float y[3] = {0.f, 0.f, 0.f}; };
    std::vector<SdFitHist> sd_hist_;      // 2 slots per facet, by call parity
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

    // Primary-reflected irradiance per facet [W m^-2]. Takes (sun, primary), the reverse of
    // calculatePrimaryIRBatch.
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
    // SPICE kernel directory. Empty until initialize_spice() resolves it from setKernelsPath(),
    // PTM_SPICE_KERNELS, PTM_DATA_ROOT/kernels, or the compiled-in SPICE_KERNELS_DIR (CMake cache
    // variable, default <repo>/data/kernels).
    std::string kernels_path_;
    // True only if a caller set the directory with setKernelsPath(). Without it a second
    // initialize_spice() call would take its own earlier result for an explicit setting.
    bool kernels_path_explicit_ = false;
    // The directory is resolved once per object, so the search report is not overwritten
    bool kernels_path_resolved_ = false;
    
    // Embree ray tracing resources
    RTCDevice embree_device_ = nullptr;
    RTCScene embree_scene_ = nullptr;

    // Origin shift of the Embree scene coordinates, so that float32 keeps its precision near the mesh
    std::array<double,3> scene_origin_offset_{0.0, 0.0, 0.0};
    bool scene_has_offset_ = false;

    // True if the core mesh (occluders excluded) is an open patch, with edges that belong to one
    // triangle only. Computed in initializeScene(). It decides the analytic body-occlusion test.
    // On a closed mesh the BVH holds the whole body, which shadows itself, and the test is off (it
    // would remove sunward grazing facets on irregular bodies). On an open patch the BVH has no
    // geometry below the terrain, so the body sphere R_occ is the only body occlusion, and a facet is
    // shadowed when the forward ray toward the Sun hits that sphere at t > 0. The test does not use
    // the incidence angle and is not a distance-to-line test, either of which would also remove
    // sunward-tilted facets just past the terminator. The CPU and GPU paths apply it the same way
    // (docs/illumination-model.md).
    bool mesh_is_open_ = false;
    // Core facets of the scene built by initializeScene (0 before). Per-facet arrays passed to the
    // direct-solar samplers must have this many entries.
    size_t scene_core_faces_ = 0;

    // Radius R_occ of the body sphere for the open-mesh occlusion test, in mesh units: the smallest
    // facet-centroid radius over the core and the occluder ring, computed in initializeScene() (0
    // before). The solid body reaches down to its lowest modeled facet, so a shadow ray that enters
    // this sphere is blocked by the body. The ring is included because a core standing high above its
    // ring would otherwise give a sphere that blocks rays passing over the lower ring terrain. No
    // facet lies inside the sphere, so none is shadowed by it in daylight. body_radius_occ_source_
    // names the set ("core" or "ring") that gave the minimum.
    double body_radius_occ_native_ = 0.0;
    std::string body_radius_occ_source_ = "core";

    // Primary-disk body cull (see setPrimaryDiskBodyCull)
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

    // Skyline cull (setHorizonCull): a running-maximum terrain elevation grid, built in
    // initializeScene(), that blocks a grazing Sun a single shadow ray can pass between facets.
    // Depends on azimuth.
    radiation::HorizonField horizon_direct_;
    bool   use_horizon_cull_ = false;
    double horizon_slack_deg_ = 0.25;   // skyline slack [deg], trades false shadows against light leaks
    double horizon_cell_scale_ = 1.0;   // height-grid cell = scale * median face pitch

    // Self-skip lists (CSR): face_skip_nbr_[face_skip_off_[c] .. face_skip_off_[c + 1]) are the sorted
    // primIDs skipped for core facet c (itself and its neighbors within selfskip_rings_ edge rings).
    // Built in initializeScene when use_topo_selfskip_ is set, empty otherwise.
    std::vector<uint32_t> face_skip_off_;
    std::vector<int>      face_skip_nbr_;
    bool use_topo_selfskip_ = false;
    int  selfskip_rings_ = 2;

    // Mean edge length of each core facet (mesh units), the scale of the rise-epsilon floor
    // h_eps = rise_keps_ face_edge_local_[c]. Built in initializeScene when use_rise_eps_ is set,
    // empty otherwise.
    std::vector<float> face_edge_local_;
    bool   use_rise_eps_ = false;
    double rise_keps_    = 0.2;   // h_eps = rise_keps_ * mean edge (0.5 mm on a 2.5 mm facet)
    // Absolute rise-epsilon floor (mesh units). When >= 0 (PTM_ILLUM_RISE_HABS), h_eps = rise_habs_
    // replaces the edge-proportional floor. Without lateral conduction the facet size sets no
    // physical scale, so resolved relief should shadow, and a floor at round-off scale (or 0, which
    // excludes only the source triangle) blocks grazing rays that an edge-proportional floor lets
    // through. -1 (default): off.
    double rise_habs_    = -1.0;
    // PTM_ILLUM_RISE_FILTER_AUDIT=1: count rays where the any-hit filter and the march disagree.
    bool rise_filter_audit_ = false;
    mutable std::atomic<uint64_t> rise_filter_audit_rays_{0};
    mutable std::atomic<uint64_t> rise_filter_audit_mismatch_{0};

    // Multi-hit rise-epsilon test (use_rise_eps2_, implies use_rise_eps_). The rise of the hit point
    // misses a nearly coplanar occluder crossed near its shared edge (dz < h_eps) whose triangle
    // rises above h_eps farther along. With this option a hit also blocks if it crosses the
    // triangle's interior in float64 (smallest barycentric coordinate > rise_bary_eps_, which rejects
    // float32 crossings at an edge) and the triangle's highest vertex rises >= h_eps. It only adds
    // blocks to the base test. It needs the triangle vertices in scene coordinates
    // (face_verts_local_), built only when it is set.
    std::vector<std::array<std::array<double, 3>, 3>> face_verts_local_;  // per core facet: 3 vertices, scene coordinates
    bool   use_rise_eps2_ = false;
    double rise_bary_eps_ = 0.0;  // smallest barycentric coordinate of an interior crossing

    // Occluder-only geometry (setOccluderGeometry), added to the BVH in initializeScene(). Not
    // solved thermally or written out. See docs/extended-occluder-architecture.md.
    std::vector<std::array<double, 3>> occluder_vertices_;
    std::vector<std::array<int, 3>>    occluder_faces_;

    // See setSealInteriorHoles()
    bool seal_interior_holes_ = false;
    
    // Results storage
    std::vector<double> times_;  // ephemeris times [s past J2000]
    std::vector<std::string> time_strings_;  // UTC strings of times_
    // External ET grid (setExternalTimeGrid), empty if none
    std::vector<double> external_ets_;
    std::vector<std::array<double, 3>> sun_positions_;      // per epoch, target body-fixed [km]
    std::vector<std::array<double, 3>> primary_positions_;  // per epoch, target body-fixed [km]
    std::vector<double> illumination_values_;  // direct + reflected [W m^-2], [face_idx * time_steps + time_idx]
    std::vector<double> primary_ir_values_;  // primary IR [W m^-2], same layout

    bool include_primary_reflection_ = true;
    std::string primary_phase_function_ = "auto";   // illumination.primary_phase_function
    bool primary_phase_force_ = false;              // illumination.primary_phase_function_force_any_primary
    // primaryPhaseFunctionResolved() != "lambert", cached because it is read per facet and step.
    // Refreshed whenever the law or the primary changes.
    bool primary_phase_law_nonlambert_ = false;
    void refreshPrimaryPhaseLaw();
    // Photometry of the configured primary under the resolved law (law, Bond albedo, coefficients),
    // computed by primaryPhotometry() and cached by refreshPrimaryPhaseLaw(). Read by the
    // non-Lambert path and the provenance block. An unknown primary gets a Bond albedo of 0.3.
    ptm::disk::PrimaryPhotometry primaryPhotometry() const;
    ptm::disk::PrimaryPhotometry primary_phase_photometry_;
    std::vector<double> direct_solar_values_;      // direct solar [W m^-2], same layout
    std::vector<double> primary_reflected_values_;  // primary-reflected [W m^-2], same layout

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
            rayhit.ray.tfar = 1.0e30f; // unbounded
            rayhit.ray.mask = 0xFFFFFFFF; // all geometry
            rayhit.ray.flags = 0;
            rayhit.ray.time = 0.0f;
            
            rayhit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
            rayhit.hit.primID = RTC_INVALID_GEOMETRY_ID;
            rayhit.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
            
            return rayhit;
        }
    };

    bool traceRaySingle(const Ray& ray);

    // Unit normal of a triangle from its winding, (v2 - v1) x (v3 - v1)
    std::array<double, 3> calculateFaceNormal(
        const std::array<double, 3>& v1,
        const std::array<double, 3>& v2,
        const std::array<double, 3>& v3);

    // Print the arguments, streamed in order, when debug output is on
    template<typename T>
    void debugPrint(const T& message) const {
        if (debug_output_enabled_) {
            std::cout << message << std::endl;
        }
    }

    template<typename T, typename... Args>
    void debugPrint(const T& first, const Args&... args) const {
        if (debug_output_enabled_) {
            std::cout << first;
            debugPrint(args...);
        }
    }

    bool debug_output_enabled_ = false;

    bool show_progress_ = true;

    // GPU ray tracing. use_gpu_ray_tracer_ is declared in every build so that shared code can
    // test it. On a CPU-only build (PTM_GPU_OPENCL undefined) nothing sets it true.
    bool use_gpu_ray_tracer_ = false;
    // GPU illumination record for provenance.txt (see gpuIlluminationProvenanceBlock).
    bool gpu_illum_requested_ = false;
    long long gpu_direct_passes_seen_ = 0;    // direct-solar passes since the request
    long long gpu_direct_passes_on_gpu_ = 0;  // ...of which traced on the GPU
    long long gpu_fallback_pass_ = -1;        // first pass on the CPU after a failure, -1 if none
    std::string gpu_fallback_reason_;
    long long gpu_call_fallbacks_ = 0;        // single traceOccluded calls retried on the CPU
    void recordGpuFallback(const std::string& reason) {
        if (gpu_fallback_pass_ < 0) {
            gpu_fallback_pass_ = gpu_direct_passes_seen_;
            gpu_fallback_reason_ = reason;
        }
    }

    // True if the GPU ray path is usable (tracer enabled, device pool present, mesh uploaded).
    // Always false on a CPU-only build. Shared code calls this instead of naming gpu_ray_pool_
    // or gpu_mesh_uploaded_, which exist only under PTM_GPU_OPENCL.
    bool gpuRayPathReady() const;
    // Run the direct-solar pass on the GPU when possible. false: the caller runs the CPU path.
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

} // namespace ptm