#include "illumination_model.h"
#include "solar_disk_chord.h"
#include "../mesh/face_orientation.h"   // shared surface-side rule
#include "primary_disk.h"
#include "embree_isa_report.h"
#include "../constants/physics_constants.h"
#include "../constants/numeric_constants.h"
#include "../constants/constants.h"  // For ptm_thermal::constants
#include "../thermal/thermal_model.h"
#include "../thermal/planetary_properties.h"
#include "../orbital/kepler_propagator.h"
#include "../orbital/body_fixed_frame.h"
#include "../orbital/generic_body.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <algorithm>
#include <exception>
#include <iostream>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <memory>
#include <sstream>
#include <utility>
#include <vector>
#include <map>
#include <unordered_map>
#include <random>
#include <limits>
#include <cassert>
#include <array>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>

// Conditionally include x86-specific SIMD headers
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <emmintrin.h>  // SSE2 intrinsics
#include <immintrin.h>  // AVX/AVX2/AVX-512 intrinsics
#endif

#include <filesystem>  // For std::filesystem::exists
#include "config.h"    // For SPICE_KERNELS_DIR

// Embree includes
#include <embree4/rtcore.h>
#include <embree4/rtcore_ray.h>
#include <embree4/rtcore_common.h>

// SPICE includes
#include <SpiceUsr.h>  // Angle brackets to use system include path

// GPU BVH ray tracer (optional)
#ifdef PTM_GPU_OPENCL
#include "../gpu/bvh_opencl.h"
#include "../gpu/bvh_gpu_pool.h"
#endif
#include "../gpu/gpu_dispatch_log.h"

namespace constants = ptm_thermal::constants;  

namespace numeric = ptm::numeric;             // For numeric constants

namespace {
// Helper: convert km vectors from SPICE to meters (mesh units)
inline std::array<double,3> kmToMeters(const std::array<double,3>& vkm) {
    return { vkm[0]*1000.0, vkm[1]*1000.0, vkm[2]*1000.0 };
}
// Helper: convert meters to km when needed for irradiance
inline std::array<double,3> metersToKm(const std::array<double,3>& vm) {
    return { vm[0]/1000.0, vm[1]/1000.0, vm[2]/1000.0 };
}
// km -> MESH-NATIVE scale factor for the primary-body (eclipse) shadow sphere.
//
// PTM3D mesh units are NOT uniform: global icosphere meshes are built in KM
// (mesh_utils.cpp createIcosphereMesh scales vertices to body_radius_km_) while
// DEM/site meshes are in METERS. raySphereIntersect() is unit-agnostic -- the ray
// origin, the sphere center and the sphere RADIUS must all share one unit -- so the
// primary position and primary_radius_ (always km, see setPrimaryBody) must be
// converted with the SAME factor. Converting only the center (kmToMeters) shrank
// Jupiter's shadow 1000x and deleted every Europa eclipse; same for Earth/Moon.
// Uses the identical |face_center| > 10000 discriminator already trusted by
// calculatePrimaryIRBatch and calculatePrimaryReflectedBatch.
inline double kmToNativeScale(const std::array<double,3>& face_center) {
    const double mag = std::sqrt(face_center[0]*face_center[0]
                               + face_center[1]*face_center[1]
                               + face_center[2]*face_center[2]);
    return (mag > 10000.0) ? 1000.0 : 1.0;   // meters : kilometers
}

// ONE definition of the penumbral "heavy" solar-disk sample count.
//
// It used to be spelled three different ways -- single face max(64, baseN*4)
// (:3082), CPU batch max(64, baseN) (:3836), GPU batch max(64, N) (:5017) --
// which agree at the default N_SOLAR_SAMPLES = 9 (all 64) and diverge above 16
// samples, at which point the single-face and batch paths would sample the
// SAME geometry differently. The *4 spelling is adopted because "heavy" should
// scale with the requested base count; it is the finer of the two, so
// unifying on it can only improve the batch paths, never coarsen them.
inline uint32_t heavySolarSamples(int num_samples) {
    const uint32_t baseN = static_cast<uint32_t>(std::max(1, num_samples));
    return std::max<uint32_t>(64u, baseN * 4u);
}

// Rule 7: an unrecognized primary body is a silent substitution in
// four different places. Say it ONCE per (body, context) instead of never.
inline void warnUnknownPrimaryOnce(const std::string& body,
                                   const char* context,
                                   const char* consequence) {
    static std::mutex mtx;
    static std::set<std::string> seen;
    const std::string key = body + "|" + context;
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (!seen.insert(key).second) return;
    }
    std::cerr << "[illumination] WARNING: primary body '" << body
              << "' is not one of EARTH / JUPITER / SATURN / MARS. " << context
              << ": " << consequence
              << " (warned once; see docs/KNOWN_LIMITATIONS.md)." << std::endl;
}

// The per-body Bond albedo of the Lambert sphere. The Lambert branch of
// calculatePrimaryReflectedLight keeps its own inline copy of this table (for
// the bytes, see there); scripts/test_earth_phase_function.py (E1) checks that
// copy against 0.306 for Earth.
bool knownPrimaryBondAlbedo(const std::string& body, double* out) {
    if (body == "JUPITER") { *out = constants::JUPITER_BOND_ALBEDO; return true; }
    if (body == "EARTH")   { *out = constants::EARTH_BOND_ALBEDO;   return true; }
    if (body == "SATURN")  { *out = constants::SATURN_BOND_ALBEDO;  return true; }
    if (body == "MARS")    { *out = constants::MARS_BOND_ALBEDO;    return true; }
    return false;
}

// The horizon-oriented 5-point probe found nothing above the
// face's horizon while the analytic clip still says the disk is (barely) lit.
// Rule 7: the fallback keeps the analytic value, and it announces itself.
inline void warnPrimaryProbeUnderflowOnce() {
    static std::once_flag once;
    std::call_once(once, [](){
        std::cerr << "[illumination] NOTE: primary-disk probe found no "
                     "above-horizon sample on a face whose analytic horizon "
                     "clip is still positive (a ~sin^3(alpha)/2 sliver at the "
                     "bottom of the band). Keeping the analytic, unoccluded "
                     "value there; the flux involved is ~0. Warned once."
                  << std::endl;
    });
}

// does the primary body overlap ANY part of the finite solar disk seen
// from this ray origin?  True in the penumbra AND in the umbra; false when the
// Sun is completely clear of the primary.
//
// The center-ray fast paths test only the ray to the disk CENTER, which the
// primary does not cover until roughly half the disk is already gone.  Left
// ungated, a face 40 % obscured takes the fast path and reports FULL sun, so no
// amount of fixing the sampling denominator can produce a penumbra.  This test
// is a strict superset of the center-ray test (a center hit implies
// sep < ang_primary < ang_primary + disk_ang), so vetoing the fast path on it
// only ever routes MORE faces into the finite-disk sampling that already
// handles partial obscuration correctly -- and it is exactly false whenever no
// eclipse is in progress, which keeps every non-eclipse run byte-identical.
//
// All lengths in mesh-native units (see kmToNativeScale); disk_ang in radians.
inline bool primaryDiskOverlap(const std::array<double,3>& ray_origin,
                               const std::array<double,3>& sun_dir,
                               const std::array<double,3>& primary_pos_n,
                               double primary_radius_n,
                               double sun_dist_n,
                               double disk_ang)
{
    const std::array<double,3> pc = { primary_pos_n[0] - ray_origin[0],
                                      primary_pos_n[1] - ray_origin[1],
                                      primary_pos_n[2] - ray_origin[2] };
    const double d = std::sqrt(pc[0]*pc[0] + pc[1]*pc[1] + pc[2]*pc[2]);
    if (d <= primary_radius_n) return true;      // inside the primary (degenerate)
    if (d >= sun_dist_n)       return false;     // primary is farther than the Sun
    const double along = pc[0]*sun_dir[0] + pc[1]*sun_dir[1] + pc[2]*sun_dir[2];
    if (along <= 0.0)          return false;     // primary is behind the face
    double cs = along / d;
    if (cs >  1.0) cs =  1.0;
    if (cs < -1.0) cs = -1.0;
    const double sep   = std::acos(cs);                        // Sun-center vs primary-center
    const double ang_p = std::asin(primary_radius_n / d);      // primary angular radius
    return sep < (ang_p + disk_ang);
}
} // anonymous namespace

namespace {
inline double solarDiskHorizonVisibility(double altitude_rad, double disk_rad) {
    if (disk_rad <= 0.0) return 0.0;
    if (altitude_rad >= disk_rad) return 1.0;
    if (altitude_rad <= -disk_rad) return 0.0;
    const double r = disk_rad;
    const double r2 = r*r;
    if (altitude_rad >= 0.0) {
        double y = altitude_rad;
        double A_cut = r2 * std::acos(y / r) - y * std::sqrt(std::max(0.0, r2 - y*y));
        return 1.0 - A_cut / (M_PI * r2);
    } else {
        double y = -altitude_rad;
        double A_vis = r2 * std::acos(y / r) - y * std::sqrt(std::max(0.0, r2 - y*y));
        return A_vis / (M_PI * r2);
    }
}
// Limb attenuation factor (empirical smooth projection correction)
inline double limbProjectionFactor(double altitude_rad, double disk_rad) {
    if (altitude_rad >= disk_rad) return 1.0;
    if (altitude_rad <= -disk_rad) return 0.0;
    double x = (altitude_rad + disk_rad) / (2.0 * disk_rad); // 0→1 across partial phase
    // Smooth cubic easing (better than linear near edges)
    return std::clamp(x*x*(3.0 - 2.0*x), 0.0, 1.0);
}

inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16; return x;
}
inline uint32_t hashFaceSeed(const std::array<double,3>& c, const std::array<double,3>& n,
                             const std::array<double,3>& sun_pos) {
    auto q = [&](double v)->uint32_t {
        int64_t i = static_cast<int64_t>(std::llround(v * 1e-3)); // mm→m bucket
        return mix32(static_cast<uint32_t>(i) ^ static_cast<uint32_t>(i>>32));
    };
    uint32_t h = 2166136261u;
    h = mix32(h ^ q(c[0])); h = mix32(h ^ q(c[1])); h = mix32(h ^ q(c[2]));
    h = mix32(h ^ q(n[0])); h = mix32(h ^ q(n[1])); h = mix32(h ^ q(n[2]));
    h = mix32(h ^ q(sun_pos[0])); h = mix32(h ^ q(sun_pos[1])); h = mix32(h ^ q(sun_pos[2]));
    return h;
}
// The QMC disk sampler now lives in primary_disk.h so the solar-disk path and
// the primary-disk path share ONE definition (and so the standalone
// test_primary_disk gate can exercise the same arithmetic). Definitions moved
// verbatim; every call site below is unchanged.
using ptm::disk::vanDerCorput;
using ptm::disk::hammersley;
using ptm::disk::squareToConcentricDisk;
inline void rotateBasis(const std::array<double,3>& u, const std::array<double,3>& v,
                        double ang, std::array<double,3>& ur, std::array<double,3>& vr) {
    double c = std::cos(ang), s = std::sin(ang);
    ur = { c*u[0] - s*v[0], c*u[1] - s*v[1], c*u[2] - s*v[2] };
    vr = { s*u[0] + c*v[0], s*u[1] + c*v[1], s*u[2] + c*v[2] };
}
} // anonymous namespace

namespace ptm {

// Thread-local storage definitions
thread_local std::vector<std::array<double, 3>> IlluminationModel::tls_ray_origins;
thread_local std::vector<std::array<double, 3>> IlluminationModel::tls_ray_directions;
thread_local std::vector<int> IlluminationModel::tls_ray_results;
thread_local size_t IlluminationModel::tls_batch_size = 0;

thread_local IlluminationModel::RayBatch IlluminationModel::tls_batch;

// Error handling function for Embree
namespace {
inline void embreeErrorFunction(void* userPtr, RTCError error, const char* str) {
    std::cerr << "[Embree] Error " << int(error) << ": " << (str ? str : "(null)") << std::endl;
}
}

IlluminationModel::IlluminationModel(bool debug_output) 
    : embree_device_(nullptr), embree_scene_(nullptr), debug_output_enabled_(debug_output), show_progress_(true) {
    // Default initialization
    mesh_resolution_ = 32;
    time_steps_ = 24;
    albedo_ = 0.5;

    // NOTE: kernels_path_ is deliberately left EMPTY here. Pinning it to the
    // compiled-in SPICE_KERNELS_DIR at construction made initialize_spice()'s
    // resolution ladder dead code, so $PTM_SPICE_KERNELS never took effect even
    // though docs/ENVIRONMENT.md advertises it as an override.
    // The directory is resolved lazily in initialize_spice(): an explicit
    // setKernelsPath() call, then $PTM_SPICE_KERNELS, then SPICE_KERNELS_DIR.

    // NOTE: Do NOT initialize SPICE here. At construction the target body is not
    // yet known, so meta_kernel_filename_ is still the "europa.tm" default. Eagerly
    // furnsh'ing it (a) loads the wrong metakernel for every non-Europa body, and
    // (b) — because a partial/failed load latches a SPICE error and the one-shot
    // `spice_initialized` guard — permanently blocks the correct per-body metakernel
    // from ever loading, silently producing a garbage epoch.
    // SPICE is initialized lazily/explicitly AFTER setPlanetaryBody()/setGenericBody()
    // has set the correct metakernel (see initialize_spice() callers).
}

IlluminationModel::~IlluminationModel() {
    if (rise_filter_audit_)
        std::cout << "[IlluminationModel] PTM_ILLUM_RISE_FILTER_AUDIT: "
                  << rise_filter_audit_mismatch_.load() << " of " << rise_filter_audit_rays_.load()
                  << " rise-epsilon rays differ between the any-hit filter and the closest-hit march"
                  << std::endl;
    cleanupEmbree();
    cleanupSpice();
}

void IlluminationModel::setMeshResolution(int resolution) {
    mesh_resolution_ = resolution;
}

void IlluminationModel::setTimeSteps(int steps) {
    time_steps_ = steps;
}

void IlluminationModel::setExternalTimeGrid(const std::vector<double>& ets_tdb) {
    if (precomputed_positions_loaded_) {
        std::cerr << "[IlluminationModel] Warning: setExternalTimeGrid ignored because "
                     "a precomputed positions file is already loaded." << std::endl;
        return;
    }
    external_ets_ = ets_tdb;
    std::cout << "[IlluminationModel] External ET grid set: " << external_ets_.size()
              << " samples";
    if (!external_ets_.empty()) {
        const double span_s = external_ets_.back() - external_ets_.front();
        std::cout << " spanning " << span_s << " s (" << span_s / 86400.0 << " days)";
    }
    std::cout << std::endl;
}

void IlluminationModel::clearExternalTimeGrid() {
    external_ets_.clear();
}

void IlluminationModel::setAlbedo(double albedo) {
    albedo_ = albedo;
}

// Embree error callback definition
static void EmbreeErrorCallback(void* /*userPtr*/, RTCError error, const char* str) {
    std::cerr << "[Embree] Error " << int(error) << ": " << (str ? str : "(null)") << std::endl;
}

// Which Embree did we actually link, and does it have kernels for this CPU?
// That disclosure now lives in illumination/embree_isa_report.h as
// ptm::reportEmbreeIsaOnce(), shared by every Embree consumer (illumination,
// view factors, camera, viewshed) so the banner prints exactly once per
// process no matter which of them creates the first RTCDevice. This file used
// to carry a local static copy; it was removed in the merge that brought the
// two together -- see that header for the rationale and the measurements.

bool IlluminationModel::initializeEmbree() {
    if (!embree_device_) {
        embree_device_ = rtcNewDevice("");
        if (!embree_device_) {
            std::cerr << "Failed to create Embree device" << std::endl;
            return false;
        }
        rtcSetDeviceErrorFunction(embree_device_, EmbreeErrorCallback, nullptr);
        ptm::reportEmbreeIsaOnce(embree_device_);
    }
    return true;
}

void IlluminationModel::cleanupEmbree() {
    // Release Embree resources
    if (embree_scene_) {
        rtcReleaseScene(embree_scene_);
        embree_scene_ = nullptr;
    }
    
    if (embree_device_) {
        rtcReleaseDevice(embree_device_);
        embree_device_ = nullptr;
    }
}

// Minimum face-centroid radius |c| over a triangle set (native units), or
// numeric_limits<double>::max() for an empty set. Feeds R_occ.
static double minFaceCentroidRadius(const std::vector<std::array<double, 3>>& V,
                                    const std::vector<std::array<int, 3>>& F)
{
    double r_min = std::numeric_limits<double>::max();
    for (const auto& f : F) {
        const auto& a = V[f[0]];
        const auto& b = V[f[1]];
        const auto& c = V[f[2]];
        const double cx = (a[0] + b[0] + c[0]) / 3.0;
        const double cy = (a[1] + b[1] + c[1]) / 3.0;
        const double cz = (a[2] + b[2] + c[2]) / 3.0;
        const double rc = std::sqrt(cx*cx + cy*cy + cz*cz);
        if (rc < r_min) r_min = rc;
    }
    return r_min;
}

// Boundary edges of a triangle set: directed (a, b) pairs, in face order, of the
// undirected edges used by exactly one triangle. Deterministic (no hash-map
// iteration order leaks into the result).
static std::vector<std::pair<int, int>> boundaryEdges(const std::vector<std::array<int, 3>>& F)
{
    std::unordered_map<uint64_t, uint32_t> cnt;
    cnt.reserve(F.size() * 3);
    auto key = [](int a, int b) -> uint64_t {
        const uint32_t lo = static_cast<uint32_t>(a < b ? a : b);
        const uint32_t hi = static_cast<uint32_t>(a < b ? b : a);
        return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    };
    for (const auto& f : F) {
        ++cnt[key(f[0], f[1])]; ++cnt[key(f[1], f[2])]; ++cnt[key(f[2], f[0])];
    }
    std::vector<std::pair<int, int>> out;
    for (const auto& f : F)
        for (int k = 0; k < 3; ++k) {
            const int a = f[k], b = f[(k + 1) % 3];
            if (cnt.find(key(a, b))->second == 1) out.push_back({a, b});
        }
    return out;
}

// Seam curtain (PTM-780 companion). For every boundary edge (a, b) of a mesh,
// append a shadow-only quad hanging radially from the edge down to radius
// r_bottom: (A, B, B', A') with P' = P * r_bottom/|P|. The top vertices are
// COPIES of A and B (identical coordinates, new indices) so the curtain shares
// no topology with the source mesh. Returns the number of edges curtained.
// Valid only where the edge lies on or below the true surface; see the overlap
// exception at the call site in initializeScene().
static size_t appendSeamCurtain(const std::vector<std::array<double, 3>>& V,
                                const std::vector<std::array<int, 3>>& F,
                                double r_bottom,
                                std::vector<std::array<double, 3>>& cv,
                                std::vector<std::array<int, 3>>& cf,
                                double& depth_max)
{
    size_t n = 0;
    for (const auto& e : boundaryEdges(F)) {
        const auto& A = V[e.first];
        const auto& B = V[e.second];
        const double ra = std::sqrt(A[0]*A[0] + A[1]*A[1] + A[2]*A[2]);
        const double rb = std::sqrt(B[0]*B[0] + B[1]*B[1] + B[2]*B[2]);
        if (!(ra > r_bottom && rb > r_bottom)) continue;   // cannot happen with r_bottom < min |v|
        const double sa = r_bottom / ra, sb = r_bottom / rb;
        const int i0 = static_cast<int>(cv.size());
        cv.push_back(A);
        cv.push_back(B);
        cv.push_back({B[0]*sb, B[1]*sb, B[2]*sb});
        cv.push_back({A[0]*sa, A[1]*sa, A[2]*sa});
        cf.push_back({i0, i0 + 1, i0 + 2});
        cf.push_back({i0, i0 + 2, i0 + 3});
        depth_max = std::max(depth_max, std::max(ra, rb) - r_bottom);
        ++n;
    }
    return n;
}

static double minVertexRadius(const std::vector<std::array<double, 3>>& V)
{
    double m = std::numeric_limits<double>::max();
    for (const auto& v : V) m = std::min(m, std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]));
    return m;
}

bool IlluminationModel::initializeScene(
    const std::vector<std::array<double, 3>>& vertices,
    const std::vector<std::array<int, 3>>& faces)
{
    try {
        if (vertices.empty() || faces.empty()) {
            std::cerr << "[IlluminationModel] initializeScene: empty mesh" << std::endl;
            return false;
        }
        scene_core_faces_ = faces.size();

        // Occluder-only geometry: append the ring/annulus triangles to the
        // ray-tracing BVH so distant topography shadows the core. They are
        // shadow-only (boolean rtcOccluded path returns no face id), never
        // thermally solved / radiosity-coupled / output. When there are no
        // occluders, Vv/Ff alias the inputs verbatim → byte-identical to
        // the pre-occluder behavior. See docs/extended-occluder-architecture.md
        // interior-hole seal gate (env; also settable via setSealInteriorHoles). Compute the
        // fill BEFORE the merge so the fills (CORE-vertex indices) append after core [+ occluder ring]
        // in primID space. Default OFF -> no fill -> byte-identical (below preserves the input alias).
        if (const char* sh = std::getenv("PTM_ILLUM_SEAL_HOLES"))
            if (sh[0]=='1'||sh[0]=='t'||sh[0]=='T'||sh[0]=='y'||sh[0]=='Y') seal_interior_holes_ = true;
        std::vector<std::array<int, 3>> seal_faces;
        if (seal_interior_holes_)
            seal_faces = buildInteriorHoleFill(vertices, faces);

        std::vector<std::array<double, 3>> verts_merged;
        std::vector<std::array<int, 3>>    faces_merged;
        const std::vector<std::array<double, 3>>* Vsrc = &vertices;
        const std::vector<std::array<int, 3>>*    Fsrc = &faces;
        const bool have_occ = (!occluder_faces_.empty() && !occluder_vertices_.empty());

        // R_occ inputs (used by the topology block below and by the seam curtain).
        const double r_min_core = minFaceCentroidRadius(vertices, faces);
        const double r_min_ring = have_occ
            ? minFaceCentroidRadius(occluder_vertices_, occluder_faces_)
            : std::numeric_limits<double>::max();

        // Seam curtain (PTM-780 companion; core + ring runs only). A registered
        // ring leaves a 0-260 m gap between the core's outer boundary and the
        // ring's inner loop; a grazing ray dips through it and then runs UNDER the
        // single-sheet ring, where nothing blocks it. Hang a shadow-only radial
        // curtain from every boundary edge of the core and of the ring down to just
        // below the body sphere. ASSUMPTION: every boundary edge lies on or below
        // the true surface. Terrain is continuous, so every point directly below
        // such an edge is underground: the curtain can only turn lit to dark, and
        // only for rays that are underground. A ray that passes beneath a curtain
        // is below R_occ, where the sphere test culls it.
        // EXCEPTION (overlap): where a ring's inner-loop edge sits ABOVE the core
        // inside the core's footprint (ring overlapping the core, not carved), the
        // curtain hangs through open air above the core and can wrongly darken
        // rays. Registered (carved) rings have no such edges (0 at the 7 AGT
        // ring-fix sites); the Haworth fig8 ring does (5 core faces, ~70 face-
        // frames per year on warm rim faces). Carve the ring to remove it.
        // Appended LAST (after core, ring and hole fills) and excluded from the
        // scene-origin bbox, so rays that never meet it are unchanged.
        std::vector<std::array<double, 3>> curtain_verts;
        std::vector<std::array<int, 3>>    curtain_faces;
        if (have_occ) {
            const double r_occ_pre = std::min(r_min_core, r_min_ring);
            const double r_bottom = std::min({r_occ_pre, minVertexRadius(vertices),
                                              minVertexRadius(occluder_vertices_)}) - 1.0;
            double depth_max = 0.0;
            const size_t ec = appendSeamCurtain(vertices, faces, r_bottom,
                                                curtain_verts, curtain_faces, depth_max);
            if (ec == 0) {
                // Closed core: no seam to seal (and the sphere pre-check is off).
                curtain_verts.clear();
                curtain_faces.clear();
                std::cout << "[IlluminationModel] seam curtain: none (core has no boundary "
                             "edges; closed mesh).\n";
            } else {
                const size_t er = appendSeamCurtain(occluder_vertices_, occluder_faces_, r_bottom,
                                                    curtain_verts, curtain_faces, depth_max);
                std::cout << "[IlluminationModel] seam curtain: + " << curtain_faces.size()
                          << " shadow-only triangles hanging from " << ec << " core and " << er
                          << " ring boundary edges down to r = " << std::fixed
                          << std::setprecision(2) << r_bottom << std::defaultfloat
                          << std::setprecision(6) << " (1 below min(R_occ, lowest vertex); "
                             "deepest drop " << depth_max << "). Seals the core/ring seam gap.\n";
                if (er == 0)
                    std::cerr << "[IlluminationModel] WARNING: the occluder ring has no boundary "
                                 "edges; only the core edge is curtained.\n";
            }
            if (const char* dump = std::getenv("PTM_ILLUM_SEAM_CURTAIN_PLY")) {
                if (dump[0] != '\0') {
                    std::ofstream o(dump, std::ios::binary);
                    o << "ply\nformat binary_little_endian 1.0\nelement vertex " << curtain_verts.size()
                      << "\nproperty double x\nproperty double y\nproperty double z\nelement face "
                      << curtain_faces.size() << "\nproperty list uchar int vertex_indices\nend_header\n";
                    for (const auto& v : curtain_verts) o.write(reinterpret_cast<const char*>(v.data()), 24);
                    for (const auto& f : curtain_faces) {
                        const unsigned char three = 3;
                        o.write(reinterpret_cast<const char*>(&three), 1);
                        o.write(reinterpret_cast<const char*>(f.data()), 12);
                    }
                    std::cout << "[IlluminationModel] seam curtain written to " << dump
                              << (o ? "" : " (WRITE FAILED)") << " (env PTM_ILLUM_SEAM_CURTAIN_PLY).\n";
                }
            }
        }

        if (have_occ || !seal_faces.empty()) {
            verts_merged = vertices;
            faces_merged = faces;
            faces_merged.reserve(faces.size()
                                 + (have_occ ? occluder_faces_.size() : 0)
                                 + seal_faces.size() + curtain_faces.size());
            if (have_occ) {
                const int voff = static_cast<int>(vertices.size());
                verts_merged.insert(verts_merged.end(),
                                    occluder_vertices_.begin(),
                                    occluder_vertices_.end());
                for (const auto& f : occluder_faces_)
                    faces_merged.push_back({ f[0] + voff, f[1] + voff, f[2] + voff });
                std::cout << "[IlluminationModel] + " << occluder_faces_.size()
                          << " occluder triangles (shadow-only; core faces="
                          << faces.size() << ")\n";
            }
            // Interior-hole fills reference CORE vertices (indices < vertices.size()); append verbatim
            // as shadow-only occluders after the core [+ ring].
            for (const auto& f : seal_faces) faces_merged.push_back(f);
            // Seam curtain last: its own vertices, indices offset past everything else.
            if (!curtain_faces.empty()) {
                const int coff = static_cast<int>(verts_merged.size());
                verts_merged.insert(verts_merged.end(), curtain_verts.begin(), curtain_verts.end());
                for (const auto& f : curtain_faces)
                    faces_merged.push_back({ f[0] + coff, f[1] + coff, f[2] + coff });
            }
            Vsrc = &verts_merged;
            Fsrc = &faces_merged;
        }
        const std::vector<std::array<double, 3>>& Vv = *Vsrc;
        const std::vector<std::array<int, 3>>&    Ff = *Fsrc;
        // Vertices/faces that define the scene (everything but the curtain): the
        // scene-origin bbox and the horizon field use only these.
        const size_t n_scene_verts = Vv.size() - curtain_verts.size();
        const size_t n_scene_faces = Ff.size() - curtain_faces.size();

        if (!embree_device_) {
            embree_device_ = rtcNewDevice("");
            if (!embree_device_) {
                std::cerr << "[IlluminationModel] Failed to create Embree device" << std::endl;
                return false;
            }
            // FIX: use the canonical callback with exact signature
            rtcSetDeviceErrorFunction(embree_device_, EmbreeErrorCallback, nullptr);
            ptm::reportEmbreeIsaOnce(embree_device_);
        }

        if (embree_scene_) {
            rtcReleaseScene(embree_scene_);
            embree_scene_ = nullptr;
        }

        embree_scene_ = rtcNewScene(embree_device_);
        if (!embree_scene_) {
            std::cerr << "[IlluminationModel] Failed to create Embree scene" << std::endl;
            return false;
        }

        rtcSetSceneFlags(embree_scene_, RTC_SCENE_FLAG_ROBUST | RTC_SCENE_FLAG_COMPACT);
        rtcSetSceneBuildQuality(embree_scene_, RTC_BUILD_QUALITY_HIGH);

        // FIX: avoid infinity initializers (compatible with -ffinite-math-only)
        std::array<double,3> bb_min = { std::numeric_limits<double>::max(),
                                        std::numeric_limits<double>::max(),
                                        std::numeric_limits<double>::max() };
        std::array<double,3> bb_max = { -std::numeric_limits<double>::max(),
                                        -std::numeric_limits<double>::max(),
                                        -std::numeric_limits<double>::max() };

        for (size_t iv = 0; iv < n_scene_verts; ++iv) {
            const auto& v = Vv[iv];
            bb_min[0] = std::min(bb_min[0], v[0]); bb_max[0] = std::max(bb_max[0], v[0]);
            bb_min[1] = std::min(bb_min[1], v[1]); bb_max[1] = std::max(bb_max[1], v[1]);
            bb_min[2] = std::min(bb_min[2], v[2]); bb_max[2] = std::max(bb_max[2], v[2]);
        }

        scene_origin_offset_ = {
            0.5 * (bb_min[0] + bb_max[0]),
            0.5 * (bb_min[1] + bb_max[1]),
            0.5 * (bb_min[2] + bb_max[2])
        };
        scene_has_offset_ = true;

        // Closed-vs-open mesh detection (topology, not shape). Count boundary
        // edges: an undirected edge shared by exactly one triangle is a boundary
        // edge. 0 boundary edges => watertight/closed; any => open patch. Uses the
        // CORE faces only (an occluder ring is legitimately open and must NOT flip
        // the body pre-check on for a closed core). O(edges) with a hash set.
        // Gates the analytic body-occlusion pre-check on the CPU AND GPU paths;
        // see the mesh_is_open_ note in the header and memory
        // ptm-mu-gate-open-mesh-selfocclusion-fail.
        {
            const auto t_topo0 = std::chrono::steady_clock::now();
            // Map each undirected edge (min,max vertex id) -> incidence count.
            std::unordered_map<uint64_t, uint32_t> edge_count;
            edge_count.reserve(faces.size() * 3);
            auto edge_key = [](int a, int b) -> uint64_t {
                uint32_t lo = static_cast<uint32_t>(a < b ? a : b);
                uint32_t hi = static_cast<uint32_t>(a < b ? b : a);
                return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
            };
            for (const auto& f : faces) {
                ++edge_count[edge_key(f[0], f[1])];
                ++edge_count[edge_key(f[1], f[2])];
                ++edge_count[edge_key(f[2], f[0])];
            }
            size_t boundary_edges = 0;
            for (const auto& kv : edge_count) {
                if (kv.second == 1) ++boundary_edges;
            }
            mesh_is_open_ = (boundary_edges > 0);

            // Body-level occluding-sphere radius for the OPEN-mesh pre-check:
            // min over core AND occluder-ring face centroid radii (native units,
            // matching runtime |fc|). See the body_radius_occ_native_ note in the
            // header. Only meaningful/used when mesh_is_open_; harmless to compute
            // for closed. The ring counts because it is modeled terrain: a sphere
            // above the lowest ring face shadows rays that the ring itself lets
            // through (PTM-780; also makes R_occ independent of how the core is
            // tiled, PTM-777). Seal-fill triangles are not included.
            const double r_min = std::min(r_min_core, r_min_ring);
            body_radius_occ_native_ = (r_min == std::numeric_limits<double>::max())
                                          ? 0.0 : r_min;
            body_radius_occ_source_ = (r_min_ring < r_min_core) ? "ring" : "core";

            const auto t_topo1 = std::chrono::steady_clock::now();
            const double topo_ms =
                std::chrono::duration<double, std::milli>(t_topo1 - t_topo0).count();
            std::cout << "[IlluminationModel] mesh topology: "
                      << (mesh_is_open_ ? "OPEN patch" : "CLOSED (watertight)")
                      << " (" << boundary_edges << " boundary edges / "
                      << edge_count.size() << " unique edges, "
                      << faces.size() << " core faces; detect "
                      << topo_ms << " ms). Analytic body-occlusion pre-check "
                      << (mesh_is_open_ ? "ENABLED (open: sole self-occlusion guard)."
                                        : "DISABLED (closed: Embree self-occludes).")
                      << " R_occ(body) = " << body_radius_occ_native_
                      << " (native units).\n";
            // R_occ provenance, always printed: which geometry set the sphere,
            // and by how much the ring lowered it relative to the core alone.
            const std::ios_base::fmtflags cout_flags = std::cout.flags();
            const std::streamsize cout_prec = std::cout.precision();
            std::cout << "[IlluminationModel] R_occ = " << std::fixed
                      << std::setprecision(2) << body_radius_occ_native_
                      << " (native units), source = " << body_radius_occ_source_
                      << " (min face-centroid radius over core";
            if (have_occ) {
                std::cout << " + occluder ring; core min = " << r_min_core
                          << ", ring min = " << r_min_ring
                          << ", ring lowers it by "
                          << std::max(0.0, r_min_core - r_min_ring);
            } else {
                std::cout << "; no occluder ring";
            }
            std::cout << ")" << (mesh_is_open_ ? "" : "; unused, mesh is closed")
                      << ".\n";
            std::cout.flags(cout_flags);
            std::cout.precision(cout_prec);
            // A ring that reaches far below the core (a skirt, a seam drop, or
            // mixed units) would shrink the sphere until it no longer stands in
            // for the body beyond the modeled terrain. Lunar relief is <~20 km,
            // so a drop beyond 10 km (or 0.5 % of R) is worth a loud line.
            if (have_occ && mesh_is_open_) {
                const double drop = r_min_core - r_min_ring;
                const double warn_at = std::min(1.0e4, 5.0e-3 * r_min_core);
                if (drop > warn_at) {
                    std::cerr << "[IlluminationModel] WARNING: the occluder ring lowers R_occ by "
                              << drop << " native units (> " << warn_at
                              << "). Check the ring for skirts, seam drops or a unit mismatch; "
                                 "beyond the ring the sphere now catches only rays that pass "
                                 "below the lowest ring face.\n";
                }
            }
        }

        // build the local-horizon (skyline) field for the grazing DIRECT-sun shadow
        // cull IF requested. Default OFF -> byte-identical (no build, no cull). Env knobs:
        // PTM_ILLUM_HORIZON_CULL=1 enable; PTM_ILLUM_HORIZON_SLACK_DEG / _CELL_SCALE tune it.
        // The cull is azimuth-specific and resolution-independent (see horizon_field.h); it is
        // the physics fix for the mm-relief PSR leak that the single Embree shadow ray hops.
        {
            if (const char* he = std::getenv("PTM_ILLUM_HORIZON_CULL"))
                if (he[0]=='1'||he[0]=='t'||he[0]=='T'||he[0]=='y'||he[0]=='Y') use_horizon_cull_ = true;
            if (const char* se = std::getenv("PTM_ILLUM_HORIZON_SLACK_DEG")) horizon_slack_deg_ = std::atof(se);
            if (const char* ce = std::getenv("PTM_ILLUM_HORIZON_CELL_SCALE")) horizon_cell_scale_ = std::atof(ce);
        }
        if (use_horizon_cull_) {
            const size_t Fh = n_scene_faces;   // the seam curtain is not terrain
            // Local up = outward radial (direction of the selenocentric bbox center for a
            // recentered planetary patch). A SINGLE global up is valid only for a small patch
            // (curvature negligible) -- gated on angular extent below; warned + disabled otherwise.
            std::array<double,3> up = scene_has_offset_ ? scene_origin_offset_
                                                        : std::array<double,3>{{0.0,0.0,1.0}};
            { double L = std::sqrt(up[0]*up[0]+up[1]*up[1]+up[2]*up[2]); if (L>0){up[0]/=L;up[1]/=L;up[2]/=L;} }
            const double body_r = scene_has_offset_
                ? std::sqrt(scene_origin_offset_[0]*scene_origin_offset_[0]
                          + scene_origin_offset_[1]*scene_origin_offset_[1]
                          + scene_origin_offset_[2]*scene_origin_offset_[2]) : 0.0;
            std::vector<std::array<double,3>> fcs(Fh);
            std::vector<double> pitches(Fh, 0.0);
            std::array<double,3> bmin{{1e300,1e300,1e300}}, bmax{{-1e300,-1e300,-1e300}};
            for (size_t f = 0; f < Fh; ++f) {
                const auto& a = Vv[Ff[f][0]]; const auto& b = Vv[Ff[f][1]]; const auto& c = Vv[Ff[f][2]];
                std::array<double,3> ctr{{(a[0]+b[0]+c[0])/3.0,(a[1]+b[1]+c[1])/3.0,(a[2]+b[2]+c[2])/3.0}};
                if (scene_has_offset_) { ctr[0]-=scene_origin_offset_[0]; ctr[1]-=scene_origin_offset_[1]; ctr[2]-=scene_origin_offset_[2]; }
                fcs[f] = ctr;
                for (int k=0;k<3;++k){ bmin[k]=std::min(bmin[k],ctr[k]); bmax[k]=std::max(bmax[k],ctr[k]); }
                const double dx=a[0]-b[0], dy=a[1]-b[1], dz=a[2]-b[2];
                pitches[f] = std::sqrt(dx*dx+dy*dy+dz*dz);
            }
            const double extent = std::max({bmax[0]-bmin[0], bmax[1]-bmin[1], bmax[2]-bmin[2]});
            std::nth_element(pitches.begin(), pitches.begin()+Fh/2, pitches.end());
            const double med_pitch = (Fh>0 && pitches[Fh/2]>0.0) ? pitches[Fh/2] : 1.0;
            const double cell = horizon_cell_scale_ * med_pitch;
            const double gate = (body_r>0.0) ? body_r*(0.25*M_PI/180.0) : 1e300;  // 0.25 deg of arc
            if (body_r>0.0 && extent>gate) {
                std::cout << "[IlluminationModel] horizon cull DISABLED: mesh extent " << extent
                          << " m exceeds the single-up validity limit " << gate << " m (0.25 deg arc at "
                          << "body radius " << body_r << " m); curvature would invalidate the global-up "
                          << "skyline. Keeping the Embree shadow test.\n";
                use_horizon_cull_ = false;
            } else {
                horizon_direct_.setSlackDeg(horizon_slack_deg_);
                horizon_direct_.build(fcs, up, cell);
                std::cout << "[IlluminationModel] local-horizon direct-shadow cull ENABLED (cell="
                          << cell*1000.0 << " mm, slack=" << horizon_slack_deg_ << " deg, " << Fh
                          << " faces, azimuth-specific skyline; resolution-independent).\n";
                if (use_gpu_ray_tracer_)
                    std::cout << "[IlluminationModel] NOTE: the horizon cull is mirrored on the GPU "
                                 "direct-solar path.\n";
            }
        }

        // Shadow-ray rise-epsilon P1: build the topological self-skip adjacency (source + N-ring edge neighbors) for
        // the grazing DIRECT-sun shadow ray IF requested. Default OFF -> byte-identical (no build, no
        // re-trace). Env knobs: PTM_ILLUM_TOPO_SELFSKIP=1 enable; PTM_ILLUM_SELFSKIP_RINGS=<n> depth.
        // When ON, the CPU direct-solar occlusion starts the ray AT the face (eps_n=eps_d=0, tnear=0)
        // and skips the source + its <= N edge rings by primID, so the ~mm-scale local rim occluder
        // (present in the mesh) is detected instead of hopped by the 1 cm offset.
        {
            if (const char* se = std::getenv("PTM_ILLUM_TOPO_SELFSKIP"))
                if (se[0]=='1'||se[0]=='t'||se[0]=='T'||se[0]=='y'||se[0]=='Y') use_topo_selfskip_ = true;
            if (const char* re = std::getenv("PTM_ILLUM_SELFSKIP_RINGS")) {
                int rr = std::atoi(re); if (rr >= 1) selfskip_rings_ = rr;
            }
        }
        if (use_topo_selfskip_) {
            const auto t_ss0 = std::chrono::steady_clock::now();
            buildSelfSkipAdjacency(Ff, faces.size());
            const auto t_ss1 = std::chrono::steady_clock::now();
            const size_t ncore = faces.size();
            const double mean_nbr = (ncore > 0)
                ? static_cast<double>(face_skip_nbr_.size()) / static_cast<double>(ncore) : 0.0;
            std::cout << "[IlluminationModel] topological self-skip ENABLED (rings="
                      << selfskip_rings_ << ", " << ncore << " core faces, mean " << mean_nbr
                      << " skip-ids/face incl self; ray starts AT face, eps_n=eps_d=0, tnear=0; build "
                      << std::chrono::duration<double, std::milli>(t_ss1 - t_ss0).count()
                      << " ms). The mm-scale rim occluder is detected topologically instead of hopped "
                         "by the 1 cm offset.\n";
            if (use_gpu_ray_tracer_)
                std::cout << "[IlluminationModel] WARNING: topological self-skip applies on the CPU "
                             "illumination path only; GPU ray tracing is active, so it will NOT engage. "
                             "Set illumination.use_gpu:false to apply it (or add the GPU mirror). The "
                             "GPU batch shadow origin additionally uses eps_d=8x "
                             "(see docs/KNOWN_LIMITATIONS.md).\n";
        }

        // Shadow-ray rise-epsilon: build the per-core-face facet scale for the out-of-plane-rise
        // self-relief discriminator IF requested. Default OFF -> byte-identical (no build, no
        // re-trace). Env knobs: PTM_ILLUM_RISE_EPS=1 enable; PTM_ILLUM_RISE_KEPS=<k> the facet
        // fraction (h_eps = k * local edge; default 0.2 -> ~0.5 mm at a 2.5 mm facet). Independent
        // of the self-skip flag: it separates self-relief from a real occluder by out-of-plane RISE
        // (self-relief ~0.12 mm vs the ~2.47 mm rim the 1 cm offset hops), not by distance or ring.
        {
            if (const char* re = std::getenv("PTM_ILLUM_RISE_EPS"))
                if (re[0]=='1'||re[0]=='t'||re[0]=='T'||re[0]=='y'||re[0]=='Y') use_rise_eps_ = true;
            if (const char* ke = std::getenv("PTM_ILLUM_RISE_KEPS")) {
                double kk = std::atof(ke); if (kk > 0.0) rise_keps_ = kk;
            }
            // Shadow-ray rise-epsilon OPTION 3 multi-hit refinement (sub-mode). RISE_EPS2 implies RISE_EPS so the base
            // build + CPU routing engage; the OR layer lives inside traceOccludedRiseEps.
            if (const char* r2 = std::getenv("PTM_ILLUM_RISE_EPS2"))
                if (r2[0]=='1'||r2[0]=='t'||r2[0]=='T'||r2[0]=='y'||r2[0]=='Y') { use_rise_eps2_ = true; use_rise_eps_ = true; }
            if (const char* be = std::getenv("PTM_ILLUM_RISE_BARY_EPS")) {
                double bb = std::atof(be); if (bb >= 0.0) rise_bary_eps_ = bb;
            }
            // Shadow-ray rise-epsilon Class-2 fix: absolute self-relief floor override (meters). >=0 replaces the
            // edge-proportional h_eps with a fixed floor (0 => exact source-triangle-only exclusion).
            // Default unset -> rise_habs_ stays -1.0 -> byte-identical (edge-proportional floor).
            if (const char* ha = std::getenv("PTM_ILLUM_RISE_HABS")) {
                double hh = std::atof(ha); if (hh >= 0.0) rise_habs_ = hh;
            }
            // Diagnostic: re-run the closest-hit march next to every any-hit filter query and count the
            // rays where the two disagree (printed when the model is destroyed). Costs the march again.
            if (const char* au = std::getenv("PTM_ILLUM_RISE_FILTER_AUDIT"))
                if (au[0]=='1'||au[0]=='t'||au[0]=='T'||au[0]=='y'||au[0]=='Y') rise_filter_audit_ = true;
        }
        if (use_rise_eps_) {
            const size_t ncore = faces.size();
            face_edge_local_.assign(ncore, 0.0f);
            auto elen = [](const std::array<double,3>& p, const std::array<double,3>& q) {
                const double dx=p[0]-q[0], dy=p[1]-q[1], dz=p[2]-q[2];
                return std::sqrt(dx*dx+dy*dy+dz*dz);
            };
            double sum_e = 0.0;
            for (size_t c = 0; c < ncore; ++c) {
                const auto& a = Vv[Ff[c][0]]; const auto& b = Vv[Ff[c][1]]; const auto& d = Vv[Ff[c][2]];
                const double em = (elen(a,b) + elen(b,d) + elen(d,a)) / 3.0;
                face_edge_local_[c] = static_cast<float>(em);
                sum_e += em;
            }
            const double mean_e = (ncore > 0) ? sum_e / static_cast<double>(ncore) : 0.0;
            std::cout << "[IlluminationModel] rise-epsilon self-relief discriminator ENABLED (k="
                      << rise_keps_ << ", mean facet edge " << mean_e*1000.0 << " mm -> mean h_eps "
                      << rise_keps_*mean_e*1000.0 << " mm, " << ncore << " core faces; ray marches from "
                         "the centroid, a hit counts as a real occluder iff it rises >= h_eps out of the "
                         "source face plane). Separates ~0.12 mm self-relief from the ~2.47 mm rim the "
                         "1 cm offset hops.\n";
            if (rise_habs_ >= 0.0) {
                std::cout << "[IlluminationModel] Class-2 fix: ABSOLUTE self-relief floor "
                             "OVERRIDE h_eps = " << rise_habs_*1000.0 << " mm (env PTM_ILLUM_RISE_HABS), "
                             "replacing the edge-proportional " << rise_keps_ << "*edge (~"
                          << rise_keps_*mean_e*1000.0 << " mm). h_abs=0 => exact source-triangle-only "
                             "self-exclusion (resolved relief shadows). "
                             "knob table: 0.2*edge kills 0.9% of grazing occlusions, h_abs=0 kills 100% "
                             "with 0 acne.\n";
            }
            if (use_rise_eps2_) {
                // OPTION 3: store the recentered double vertices of every core face so the OR layer can
                // recompute a float64-interior test + the hit-triangle max-vertex rise per hit.
                face_verts_local_.assign(ncore, {{{{0,0,0}},{{0,0,0}},{{0,0,0}}}});
                for (size_t c = 0; c < ncore; ++c) {
                    for (int k = 0; k < 3; ++k) {
                        const auto& vv = Vv[Ff[c][k]];
                        face_verts_local_[c][k] = {{ vv[0] - scene_origin_offset_[0],
                                                     vv[1] - scene_origin_offset_[1],
                                                     vv[2] - scene_origin_offset_[2] }};
                    }
                }
                std::cout << "[IlluminationModel] rise-epsilon MULTI-HIT refinement (OPTION 3) "
                             "ENABLED (bary_eps=" << rise_bary_eps_ << "): a hit ALSO blocks iff it is a "
                             "float64-INTERIOR crossing whose TRIANGLE max-vertex rise >= h_eps (catches "
                             "the near-coplanar occluder crossed near its shared edge; STEP-1 recall "
                             "24%->84%, ~0 incremental acne). Strict superset of the base rise-eps blocks.\n";
            }
            if (use_topo_selfskip_)
                std::cout << "[IlluminationModel] NOTE: both rise-epsilon and topological self-skip are "
                             "enabled; rise-epsilon takes precedence on the CPU direct-solar path.\n";
            if (use_gpu_ray_tracer_)
                std::cout << "[IlluminationModel] NOTE: rise-epsilon is mirrored on the GPU "
                             "direct-solar path (kernel per-hit filter)"
                          << (use_rise_eps2_ ? "; RISE_EPS2 is NOT, so direct solar runs on the CPU path"
                                             : "") << ".\n";
        }

        RTCGeometry geom = rtcNewGeometry(embree_device_, RTC_GEOMETRY_TYPE_TRIANGLE);
        if (!geom) {
            std::cerr << "[IlluminationModel] Failed to create Embree geometry" << std::endl;
            return false;
        }
        rtcSetGeometryBuildQuality(geom, RTC_BUILD_QUALITY_HIGH);
        rtcSetGeometryMask(geom, 0xFFFFFFFFu);

        const size_t V = Vv.size();
        const size_t F = Ff.size();

        float* vbuf = static_cast<float*>(rtcSetNewGeometryBuffer(
            geom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3,
            sizeof(float) * 3, V));
        if (!vbuf) {
            std::cerr << "[IlluminationModel] Failed to allocate vertex buffer" << std::endl;
            rtcReleaseGeometry(geom);
            return false;
        }
        for (size_t i = 0; i < V; ++i) {
            vbuf[i*3 + 0] = static_cast<float>(Vv[i][0] - scene_origin_offset_[0]);
            vbuf[i*3 + 1] = static_cast<float>(Vv[i][1] - scene_origin_offset_[1]);
            vbuf[i*3 + 2] = static_cast<float>(Vv[i][2] - scene_origin_offset_[2]);
        }

        uint32_t* ibuf = static_cast<uint32_t*>(rtcSetNewGeometryBuffer(
            geom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
            sizeof(uint32_t) * 3, F));
        if (!ibuf) {
            std::cerr << "[IlluminationModel] Failed to allocate index buffer" << std::endl;
            rtcReleaseGeometry(geom);
            return false;
        }
        for (size_t i = 0; i < F; ++i) {
            ibuf[i*3 + 0] = static_cast<uint32_t>(Ff[i][0]);
            ibuf[i*3 + 1] = static_cast<uint32_t>(Ff[i][1]);
            ibuf[i*3 + 2] = static_cast<uint32_t>(Ff[i][2]);
        }

        rtcCommitGeometry(geom);
        rtcAttachGeometry(embree_scene_, geom);
        rtcReleaseGeometry(geom);

        // The rise-epsilon trace passes its hit filter as a query argument, which Embree honors only on
        // a scene built with FILTER_FUNCTION_IN_ARGUMENTS. Set it only on that path, so every other
        // configuration builds the scene exactly as before.
        if (use_rise_eps_ && !use_rise_eps2_)
            rtcSetSceneFlags(embree_scene_, RTC_SCENE_FLAG_ROBUST | RTC_SCENE_FLAG_COMPACT |
                                            RTC_SCENE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS);

        rtcCommitScene(embree_scene_);

        std::cout << "[IlluminationModel] Embree scene ready. V=" << V
                  << " F=" << F
                  << " origin shift=("
                  << scene_origin_offset_[0] << ", "
                  << scene_origin_offset_[1] << ", "
                  << scene_origin_offset_[2] << ")\n";

#ifdef PTM_GPU_OPENCL
        // Build and upload BVH to GPU if GPU ray tracing is enabled
        if (use_gpu_ray_tracer_ && gpu_ray_pool_ && gpu_ray_pool_->isReady()) {
            try {
                auto bvh_start = std::chrono::high_resolution_clock::now();

                // Build BVH with SAH (CPU-side, replicated across all pool devices)
                gpu_bvh_ = std::make_unique<gpu::opencl::BVHBuilder>();
                gpu::opencl::BVHConfig bvh_config;
                bvh_config.max_triangles_per_leaf = 4;
                bvh_config.use_sah = true;
                bvh_config.verbose = false;

                // Convert vertices to local coordinates (same as Embree)
                std::vector<std::array<float, 3>> local_vertices(V);
                for (size_t i = 0; i < V; ++i) {
                    local_vertices[i] = {{
                        static_cast<float>(Vv[i][0] - scene_origin_offset_[0]),
                        static_cast<float>(Vv[i][1] - scene_origin_offset_[1]),
                        static_cast<float>(Vv[i][2] - scene_origin_offset_[2])
                    }};
                }

                // Convert indices
                std::vector<std::array<uint32_t, 3>> indices(F);
                for (size_t i = 0; i < F; ++i) {
                    indices[i] = {{
                        static_cast<uint32_t>(Ff[i][0]),
                        static_cast<uint32_t>(Ff[i][1]),
                        static_cast<uint32_t>(Ff[i][2])
                    }};
                }

                // Try to load BVH from disk cache first (saves the ~500 ms
                // SAH build on 5 M-face lunar meshes). If load fails or file
                // is missing, build from scratch and persist for next run.
                // The cache is keyed on the CONTENT it was built from (PTM-800):
                // a same-face-count mesh used to be accepted.
                bool loaded_from_cache = false;
                const bool use_cache = !bvh_cache_file_.empty() && bvh_cache_file_ != "off";
                const uint64_t bvh_key = use_cache
                    ? gpu::opencl::BVHBuilder::contentKey(local_vertices, indices,
                                                          scene_origin_offset_, bvh_config)
                    : 0;
                if (use_cache) {
                    std::string why;
                    loaded_from_cache = gpu_bvh_->read(bvh_cache_file_, bvh_key, F, &why);
                    if (!loaded_from_cache && why != "no cache file") {
                        std::cout << "[IlluminationModel] BVH cache " << bvh_cache_file_
                                  << " not used: " << why << "; rebuilding\n";
                    }
                }
                if (!loaded_from_cache) {
                    gpu_bvh_->build(local_vertices, indices, bvh_config);
                    if (use_cache) {
                        if (gpu_bvh_->write(bvh_cache_file_, bvh_key)) {
                            std::cout << "[IlluminationModel] BVH cache written to "
                                      << bvh_cache_file_ << "\n";
                        }
                    }
                }

                auto bvh_end = std::chrono::high_resolution_clock::now();
                double bvh_time = std::chrono::duration<double>(bvh_end - bvh_start).count();

                std::cout << "[IlluminationModel] BVH "
                          << (loaded_from_cache ? "loaded from cache: " : "built: ")
                          << gpu_bvh_->numNodes()
                          << " nodes in " << std::fixed << std::setprecision(2)
                          << bvh_time << "s\n";

                // Upload mesh and BVH to every pool device.
                auto upload_start = std::chrono::high_resolution_clock::now();
                gpu_ray_pool_->uploadMesh(local_vertices, indices);
                gpu_ray_pool_->uploadBVH(*gpu_bvh_);
                gpu_mesh_uploaded_ = gpu_ray_pool_->isReady();
                auto upload_end = std::chrono::high_resolution_clock::now();
                double upload_time = std::chrono::duration<double>(upload_end - upload_start).count();

                std::cout << "[IlluminationModel] GPU mesh/BVH uploaded to "
                          << gpu_ray_pool_->numDevices() << " device(s) in "
                          << std::fixed << std::setprecision(2) << upload_time << "s\n";
            } catch (const std::exception& e) {
                std::cerr << "[IlluminationModel] GPU BVH setup failed: " << e.what()
                          << ", falling back to CPU\n";
                recordGpuFallback(std::string("GPU BVH setup failed: ") + e.what());
                gpu_bvh_.reset();
                gpu_mesh_uploaded_ = false;
                use_gpu_ray_tracer_ = false;
            }
        }
#endif

        return true;
    } catch (const std::exception& e) {
        std::cerr << "[IlluminationModel] initializeScene exception: " << e.what() << std::endl;
        return false;
    } catch (...) {
        std::cerr << "[IlluminationModel] initializeScene unknown exception" << std::endl;
        return false;
    }
}

std::vector<int> IlluminationModel::intersectsFirst(
    const std::vector<std::array<double, 3>>& origins,
    const std::vector<std::array<double, 3>>& directions)
{
    const size_t n = std::min(origins.size(), directions.size());
    std::vector<int> face_ids(n, -1);
    if (!embree_scene_ || n == 0) return face_ids;

    auto estimate_tnear = [](const std::array<double,3>& org_local) -> float {
        const double r = std::sqrt(org_local[0]*org_local[0] +
                                   org_local[1]*org_local[1] +
                                   org_local[2]*org_local[2]);
        return static_cast<float>(std::max(1e-3, r * 1e-7));
    };

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        // Shift to Embree local space for robustness
        const std::array<double,3> org_local = {
            origins[i][0] - (scene_has_offset_ ? scene_origin_offset_[0] : 0.0),
            origins[i][1] - (scene_has_offset_ ? scene_origin_offset_[1] : 0.0),
            origins[i][2] - (scene_has_offset_ ? scene_origin_offset_[2] : 0.0)
        };

        // Normalize direction
        const double dl = std::sqrt(directions[i][0]*directions[i][0] +
                                    directions[i][1]*directions[i][1] +
                                    directions[i][2]*directions[i][2]);
        const double inv_dl = (dl > 0.0) ? (1.0 / dl) : 1.0;

        RTCRayHit rayhit{};
        rayhit.ray.org_x = static_cast<float>(org_local[0]);
        rayhit.ray.org_y = static_cast<float>(org_local[1]);
        rayhit.ray.org_z = static_cast<float>(org_local[2]);
        rayhit.ray.dir_x = static_cast<float>(directions[i][0] * inv_dl);
        rayhit.ray.dir_y = static_cast<float>(directions[i][1] * inv_dl);
        rayhit.ray.dir_z = static_cast<float>(directions[i][2] * inv_dl);

        rayhit.ray.tnear = estimate_tnear(org_local);
        rayhit.ray.tfar  = 1.0e30f;
        rayhit.ray.time  = 0.0f;
        rayhit.ray.mask  = 0xFFFFFFFFu;
        rayhit.ray.flags = 0;

        rayhit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        rayhit.hit.primID = RTC_INVALID_GEOMETRY_ID;

        RTCIntersectArguments args;
        rtcInitIntersectArguments(&args);
        args.flags = RTC_RAY_QUERY_FLAG_INCOHERENT;

        rtcIntersect1(embree_scene_, &rayhit, &args);

        if (rayhit.hit.geomID != RTC_INVALID_GEOMETRY_ID) {
            face_ids[i] = static_cast<int>(rayhit.hit.primID);
        }
    }

    return face_ids;
}

// SIMD version for improved performance when tracing multiple rays
std::vector<int> IlluminationModel::intersectsFirstSIMD(
    const std::vector<std::array<double, 3>>& origins,
    const std::vector<std::array<double, 3>>& directions)
{
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    const size_t n = std::min(origins.size(), directions.size());
    std::vector<int> face_ids(n, -1);
    if (!embree_scene_ || n == 0) return face_ids;

    auto estimate_tnear = [](float ox, float oy, float oz) -> float {
        const double r = std::sqrt(double(ox)*ox + double(oy)*oy + double(oz)*oz);
        return static_cast<float>(std::max(1e-3, r * 1e-7));
    };

    size_t processed = 0;
    while (processed < n) {
        const size_t packet_size = std::min<size_t>(8, n - processed);

        alignas(32) int valid[8];
        std::memset(valid, 0, sizeof(valid));

        alignas(32) RTCRayHit8 rayhit{};
        for (size_t lane = 0; lane < packet_size; ++lane) {
            valid[lane] = -1;
            const size_t idx = processed + lane;

            // Shift to Embree local space
            const float org_x = static_cast<float>(origins[idx][0] - (scene_has_offset_ ? scene_origin_offset_[0] : 0.0));
            const float org_y = static_cast<float>(origins[idx][1] - (scene_has_offset_ ? scene_origin_offset_[1] : 0.0));
            const float org_z = static_cast<float>(origins[idx][2] - (scene_has_offset_ ? scene_origin_offset_[2] : 0.0));

            // Normalize direction
            const double dl = std::sqrt(directions[idx][0]*directions[idx][0] +
                                        directions[idx][1]*directions[idx][1] +
                                        directions[idx][2]*directions[idx][2]);
            const double inv_dl = (dl > 0.0) ? (1.0 / dl) : 1.0;

            rayhit.ray.org_x[lane] = org_x;
            rayhit.ray.org_y[lane] = org_y;
            rayhit.ray.org_z[lane] = org_z;

            rayhit.ray.dir_x[lane] = static_cast<float>(directions[idx][0] * inv_dl);
            rayhit.ray.dir_y[lane] = static_cast<float>(directions[idx][1] * inv_dl);
            rayhit.ray.dir_z[lane] = static_cast<float>(directions[idx][2] * inv_dl);

            rayhit.ray.tnear[lane] = estimate_tnear(org_x, org_y, org_z);
            rayhit.ray.tfar[lane]  = 1.0e30f;
            rayhit.ray.mask[lane]  = 0xFFFFFFFFu;
            rayhit.ray.flags[lane] = 0;
            rayhit.ray.time[lane]  = 0.0f;

            rayhit.hit.geomID[lane] = RTC_INVALID_GEOMETRY_ID;
            rayhit.hit.primID[lane] = RTC_INVALID_GEOMETRY_ID;
            rayhit.hit.instID[0][lane] = RTC_INVALID_GEOMETRY_ID;
        }

        RTCIntersectArguments args;
        rtcInitIntersectArguments(&args);
        args.flags = RTC_RAY_QUERY_FLAG_INCOHERENT;

        rtcIntersect8(valid, embree_scene_, &rayhit, &args);

        for (size_t lane = 0; lane < packet_size; ++lane) {
            const size_t idx = processed + lane;
            if (rayhit.hit.geomID[lane] != RTC_INVALID_GEOMETRY_ID) {
                face_ids[idx] = static_cast<int>(rayhit.hit.primID[lane]);
            }
        }

        processed += packet_size;
    }

    return face_ids;
#else
    // Fallback to scalar implementation
    return intersectsFirst(origins, directions);
#endif
}

void IlluminationModel::initRayBatch() {
    // Clear previous results
    tls_ray_results.clear();
    tls_batch_size = 0;
    
    // Ensure vectors are preallocated for efficiency
    if (tls_ray_origins.size() < MAX_BATCH_SIZE) {
        tls_ray_origins.resize(MAX_BATCH_SIZE);
        tls_ray_directions.resize(MAX_BATCH_SIZE);
    }
}

// Initialize the batch collection system
void IlluminationModel::initRayBatchCollection() {
    // Clear thread-local batch
    tls_batch.origins.clear();
    tls_batch.directions.clear();
    tls_batch.results.clear();
    tls_batch.indices.clear();
    tls_batch.current_size = 0;
    tls_batch.processed = false;
    
    // Preallocate memory for efficiency
    tls_batch.origins.reserve(COLLECTION_BATCH_SIZE);
    tls_batch.directions.reserve(COLLECTION_BATCH_SIZE);
    tls_batch.indices.reserve(COLLECTION_BATCH_SIZE);
    
    // Clear shared batches under lock protection
    {
        std::lock_guard<std::mutex> lock(batch_mutex_);
        // Don't actually delete the RayBatch objects, just clear the pointers
        shared_batches_.clear();
        batches_being_processed_ = false;
    }
}

// Add a ray to the thread-local batch
size_t IlluminationModel::addRayToBatch(const std::array<double, 3>& origin, const std::array<double, 3>& direction) {
    // Add ray to thread-local batch
    size_t batch_index = tls_batch.current_size;
    
    tls_batch.origins.push_back(origin);
    tls_batch.directions.push_back(direction);
    tls_batch.current_size++;
    
    // Check if the thread-local batch is full
    if (tls_batch.current_size >= COLLECTION_BATCH_SIZE) {
        // Only submit batch if it's not already being processed
        if (!tls_batch.processed) {
            std::lock_guard<std::mutex> lock(batch_mutex_);
            
            // If not currently processing batches, add this batch
            if (!batches_being_processed_) {
                shared_batches_.push_back(&tls_batch);
                tls_batch.processed = true;
                
                // If we have enough batches or the batch is large enough,
                // start processing
                if (shared_batches_.size() >= 4 || tls_batch.current_size >= 64) {
                    processRayBatches();
                }
            }
        }
    }
    
    return batch_index;
}

// Process all collected ray batches in SIMD-friendly chunks
void IlluminationModel::processRayBatches() {
    std::vector<std::array<double, 3>> all_origins;
    std::vector<std::array<double, 3>> all_directions;
    std::vector<RayBatch*> batches_to_process;
    
    // Under lock: mark that we're processing and collect all batches
    {
        std::lock_guard<std::mutex> lock(batch_mutex_);
        
        if (shared_batches_.empty()) {
            return;
        }
        
        batches_being_processed_ = true;
        batches_to_process = shared_batches_;
        shared_batches_.clear();
    }
    
    // Calculate total rays
    size_t total_rays = 0;
    for (auto* batch : batches_to_process) {
        total_rays += batch->current_size;
    }
    
    // Allocate enough space for all rays
    all_origins.reserve(total_rays);
    all_directions.reserve(total_rays);
    
    // Combine all ray batches
    for (auto* batch : batches_to_process) {
        all_origins.insert(all_origins.end(), batch->origins.begin(), batch->origins.begin() + batch->current_size);
        all_directions.insert(all_directions.end(), batch->directions.begin(), batch->directions.begin() + batch->current_size);
    }
    
    // Process rays with optimal SIMD batching
    std::vector<int> all_results = traceRays(all_origins, all_directions);
    
    // Distribute results back to thread-local batches
    size_t result_offset = 0;
    for (auto* batch : batches_to_process) {
        batch->results.resize(batch->current_size);
        std::copy(all_results.begin() + result_offset, 
                  all_results.begin() + result_offset + batch->current_size, 
                  batch->results.begin());
        result_offset += batch->current_size;
        batch->processed = true;
    }
    
    // Mark processing as done
    {
        std::lock_guard<std::mutex> lock(batch_mutex_);
        batches_being_processed_ = false;
    }
}

// Get the hit result for a ray in the thread-local batch
bool IlluminationModel::getRayHitResult(size_t batch_index) {
    // Check if the batch has been processed
    if (!tls_batch.processed) {
        // Process the batch now if needed
        if (tls_batch.current_size > 0) {
            std::vector<std::array<double, 3>> origins(tls_batch.origins.begin(), 
                                                     tls_batch.origins.begin() + tls_batch.current_size);
            std::vector<std::array<double, 3>> directions(tls_batch.directions.begin(), 
                                                        tls_batch.directions.begin() + tls_batch.current_size);
            
            tls_batch.results = traceRays(origins, directions);
            tls_batch.processed = true;
        } else {
            return false;  // Empty batch
        }
    }
    
    // Check if the index is valid
    if (batch_index < tls_batch.results.size()) {
        return tls_batch.results[batch_index] >= 0;
    }
    
    return false;
}

void IlluminationModel::processRayBatch() {
    if (tls_batch_size == 0) return;
    
    // Trace all rays in the batch at once
    tls_ray_results = traceRays(
        std::vector<std::array<double, 3>>(tls_ray_origins.begin(), tls_ray_origins.begin() + tls_batch_size),
        std::vector<std::array<double, 3>>(tls_ray_directions.begin(), tls_ray_directions.begin() + tls_batch_size)
    );
    
    // Reset batch counter but keep results
    tls_batch_size = 0;
}

// The ONE spelling of "the GPU ray path is usable" -- see the header. This is
// the exact three-term condition traceOccluded has always used; the only change
// is that it now has a name, so a caller that compiles in both configurations
// can ask the question without naming GPU-only members.
bool IlluminationModel::gpuRayPathReady() const {
#ifdef PTM_GPU_OPENCL
    return use_gpu_ray_tracer_ && gpu_ray_pool_ && gpu_mesh_uploaded_;
#else
    // On a CPU-only build there is no pool and no uploaded mesh, and nothing
    // ever sets use_gpu_ray_tracer_ true. Returning false unconditionally is
    // the same answer, arrived at without naming members that do not exist.
    return false;
#endif
}

// The tnear rule for the batched occlusion path. Extracted from the lambda that
// used to live inside traceOccluded so that shadowRayTnear() can report the value
// the rays ACTUALLY use rather than a second copy of the formula that would agree
// today and drift later. Arithmetic unchanged.
float IlluminationModel::tnearForLocalOrigin(const std::array<double,3>& org_local) {
    const double r = std::sqrt(org_local[0]*org_local[0] +
                               org_local[1]*org_local[1] +
                               org_local[2]*org_local[2]);
    const double ulp = std::numeric_limits<double>::epsilon() * r;
    const double scaled = std::max(1e-6 * r, 0.01);  // 1 ppm of radius, min 1 cm
    return static_cast<float>(std::max(16.0 * ulp, scaled));
}

std::vector<uint8_t> IlluminationModel::traceOccluded(
    const std::vector<std::array<double, 3>>& origins,
    const std::vector<std::array<double, 3>>& directions,
    bool /*coherent*/)
{
    const size_t n = origins.size();
    std::vector<uint8_t> blocked(n, 0);
    if (n == 0) return blocked;

#ifdef PTM_GPU_OPENCL
    // Use GPU ray tracer if available. The CONDITION is gpuRayPathReady(); the
    // CALL stays inside the guard because traceOccludedGPU does not exist on a
    // CPU build.
    if (gpuRayPathReady()) {
        return traceOccludedGPU(origins, directions);
    }
#endif

    // Fall back to CPU Embree
    if (!embree_scene_) return blocked;

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        // Shift to Embree local space (scene origin removal)
        const std::array<double,3> org_local_d = {
            origins[i][0] - (scene_has_offset_ ? scene_origin_offset_[0] : 0.0),
            origins[i][1] - (scene_has_offset_ ? scene_origin_offset_[1] : 0.0),
            origins[i][2] - (scene_has_offset_ ? scene_origin_offset_[2] : 0.0)
        };

        // Normalize direction
        const double dl = std::sqrt(directions[i][0]*directions[i][0] +
                                    directions[i][1]*directions[i][1] +
                                    directions[i][2]*directions[i][2]);
        const double inv_dl = (dl > 0.0) ? (1.0 / dl) : 1.0;

        RTCRay ray{};
        ray.org_x = static_cast<float>(org_local_d[0]);
        ray.org_y = static_cast<float>(org_local_d[1]);
        ray.org_z = static_cast<float>(org_local_d[2]);
        ray.dir_x = static_cast<float>(directions[i][0] * inv_dl);
        ray.dir_y = static_cast<float>(directions[i][1] * inv_dl);
        ray.dir_z = static_cast<float>(directions[i][2] * inv_dl);
        ray.tnear = tnearForLocalOrigin(org_local_d);
        ray.tfar  = 1.0e30f;
        ray.mask  = 0xFFFFFFFFu;
        ray.flags = 0;
        ray.time  = 0.0f;

        RTCOccludedArguments args;                 // CHANGE: use occluded args
        rtcInitOccludedArguments(&args);           // CHANGE: init occluded args
        args.flags = RTC_RAY_QUERY_FLAG_INCOHERENT;

        rtcOccluded1(embree_scene_, &ray, &args);  // CHANGE: pass RTCOccludedArguments*
        blocked[i] = static_cast<uint8_t>(ray.tfar < 0.0f ? 1 : 0);
    }
    return blocked;
}

// Shadow-ray rise-epsilon P1: build the per-core-face self-skip CSR. For each CORE face c in [0, n_core), collect
// c plus every face reachable within selfskip_rings_ edge-neighbor hops over the merged mesh
// (primID space), sorted, into face_skip_nbr_[face_skip_off_[c] .. face_skip_off_[c+1]). This lets
// the direct-solar occlusion re-trace skip self/near-neighbor hits by primID so it can start the
// ray AT the face and still detect the mm-scale local occluder. Called only when the flag is set.
void IlluminationModel::buildSelfSkipAdjacency(
    const std::vector<std::array<int, 3>>& faces_all, size_t n_core)
{
    face_skip_off_.clear();
    face_skip_nbr_.clear();
    const size_t F = faces_all.size();
    if (F == 0 || n_core == 0) return;

    // Undirected-edge -> (up to two) incident faces, over the merged mesh.
    auto ekey = [](int a, int b) -> uint64_t {
        uint32_t lo = static_cast<uint32_t>(a < b ? a : b);
        uint32_t hi = static_cast<uint32_t>(a < b ? b : a);
        return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    };
    std::unordered_map<uint64_t, std::pair<int,int>> edge_faces;
    edge_faces.reserve(F * 3);
    for (size_t f = 0; f < F; ++f) {
        const auto& t = faces_all[f];
        const int e[3][2] = { {t[0],t[1]}, {t[1],t[2]}, {t[2],t[0]} };
        for (int k = 0; k < 3; ++k) {
            const uint64_t key = ekey(e[k][0], e[k][1]);
            auto it = edge_faces.find(key);
            if (it == edge_faces.end()) edge_faces.emplace(key, std::make_pair(static_cast<int>(f), -1));
            else if (it->second.second < 0) it->second.second = static_cast<int>(f);
            // >2 faces on an edge (non-manifold): keep the first two; extra sharing is rare here.
        }
    }

    // 1-ring (edge-adjacent) neighbors for every face, as a fixed [F][3] table (-1 = boundary).
    std::vector<std::array<int,3>> nb1(F, {{-1,-1,-1}});
    for (size_t f = 0; f < F; ++f) {
        const auto& t = faces_all[f];
        const int e[3][2] = { {t[0],t[1]}, {t[1],t[2]}, {t[2],t[0]} };
        for (int k = 0; k < 3; ++k) {
            auto it = edge_faces.find(ekey(e[k][0], e[k][1]));
            int other = -1;
            if (it != edge_faces.end()) {
                if (it->second.first == static_cast<int>(f)) other = it->second.second;
                else if (it->second.second == static_cast<int>(f)) other = it->second.first;
            }
            nb1[f][k] = other;
        }
    }

    // BFS to selfskip_rings_ per core face, using a per-face generation stamp (no set allocation).
    face_skip_off_.assign(n_core + 1, 0);
    std::vector<int> stamp(F, -1), acc, frontier, nextf;
    for (size_t c = 0; c < n_core; ++c) {
        face_skip_off_[c] = static_cast<uint32_t>(face_skip_nbr_.size());
        acc.clear(); frontier.clear();
        const int gen = static_cast<int>(c);
        stamp[c] = gen; acc.push_back(gen); frontier.push_back(gen);
        for (int r = 0; r < selfskip_rings_; ++r) {
            nextf.clear();
            for (int f : frontier) {
                for (int k = 0; k < 3; ++k) {
                    const int nb = nb1[f][k];
                    if (nb >= 0 && stamp[nb] != gen) { stamp[nb] = gen; acc.push_back(nb); nextf.push_back(nb); }
                }
            }
            frontier.swap(nextf);
        }
        std::sort(acc.begin(), acc.end());
        for (int x : acc) face_skip_nbr_.push_back(x);
    }
    face_skip_off_[n_core] = static_cast<uint32_t>(face_skip_nbr_.size());
}

// Shadow-ray rise-epsilon P1: occlusion test with topological self-skip. Per ray, march via rtcIntersect1, skipping
// any hit whose primID is the source face or one of its <= selfskip_rings_ edge-neighbors, until the
// first NON-neighbor hit (=> blocked) or no hit (=> clear). The callers pass origins AT the face and
// zero geometric offset, so the ~mm local occluder present in the mesh is detected rather than hopped
// by the 1 cm offset. CPU Embree only; used when use_topo_selfskip_ is set.
std::vector<uint8_t> IlluminationModel::traceOccludedSelfSkip(
    const std::vector<std::array<double, 3>>& origins,
    const std::vector<std::array<double, 3>>& directions,
    const std::vector<int>& src_faces)
{
    const size_t n = origins.size();
    std::vector<uint8_t> blocked(n, 0);
    if (n == 0 || !embree_scene_) return blocked;

    auto in_skip = [&](int src, unsigned int prim) -> bool {
        if (src < 0) return false;
        if (static_cast<size_t>(src) + 1 >= face_skip_off_.size()) return static_cast<int>(prim) == src;
        const uint32_t b = face_skip_off_[static_cast<size_t>(src)];
        const uint32_t e = face_skip_off_[static_cast<size_t>(src) + 1];
        return std::binary_search(face_skip_nbr_.begin() + b, face_skip_nbr_.begin() + e,
                                  static_cast<int>(prim));
    };

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        // Shift into Embree-local (recentered) space, as traceOccluded does.
        const std::array<double,3> org_local = {
            origins[i][0] - (scene_has_offset_ ? scene_origin_offset_[0] : 0.0),
            origins[i][1] - (scene_has_offset_ ? scene_origin_offset_[1] : 0.0),
            origins[i][2] - (scene_has_offset_ ? scene_origin_offset_[2] : 0.0)
        };
        const double dl = std::sqrt(directions[i][0]*directions[i][0] +
                                    directions[i][1]*directions[i][1] +
                                    directions[i][2]*directions[i][2]);
        const double inv_dl = (dl > 0.0) ? (1.0 / dl) : 1.0;
        const float dx = static_cast<float>(directions[i][0] * inv_dl);
        const float dy = static_cast<float>(directions[i][1] * inv_dl);
        const float dz = static_cast<float>(directions[i][2] * inv_dl);
        const int src = (i < src_faces.size()) ? src_faces[i] : -1;

        float tnear = 0.0f;
        bool occ = false;
        // Bounded march: the skip set is small (~1 + 3*rings), so a few iterations suffice; the
        // cap guards degenerate/non-manifold fans. tnear strictly increases => no infinite loop.
        for (int iter = 0; iter < 64; ++iter) {
            RTCRayHit rh{};
            rh.ray.org_x = static_cast<float>(org_local[0]);
            rh.ray.org_y = static_cast<float>(org_local[1]);
            rh.ray.org_z = static_cast<float>(org_local[2]);
            rh.ray.dir_x = dx; rh.ray.dir_y = dy; rh.ray.dir_z = dz;
            rh.ray.tnear = tnear;
            rh.ray.tfar  = 1.0e30f;
            rh.ray.mask  = 0xFFFFFFFFu;
            rh.ray.flags = 0;
            rh.ray.time  = 0.0f;
            rh.hit.geomID = RTC_INVALID_GEOMETRY_ID;
            rh.hit.primID = RTC_INVALID_GEOMETRY_ID;

            RTCIntersectArguments args;
            rtcInitIntersectArguments(&args);
            args.flags = RTC_RAY_QUERY_FLAG_INCOHERENT;
            rtcIntersect1(embree_scene_, &rh, &args);

            if (rh.hit.geomID == RTC_INVALID_GEOMETRY_ID) { occ = false; break; }  // clear to the sun
            const unsigned int prim = rh.hit.primID;
            const float t_hit = rh.ray.tfar;  // Embree writes the hit distance into ray.tfar
            if (in_skip(src, prim)) {
                const float t_next = t_hit + std::max(t_hit * 1.0e-4f, 1.0e-6f);
                if (!(t_next > tnear)) { occ = false; break; }  // no forward progress -> treat as clear
                tnear = t_next;
                continue;
            }
            occ = true; break;  // first non-neighbor hit is a real occluder
        }
        blocked[i] = occ ? 1u : 0u;
    }
    return blocked;
}

// Shadow-ray rise-epsilon occlusion test. Per ray, march via rtcIntersect1 from the TRUE face centroid
// (callers pass origins AT the face, eps_n=eps_d=0) and reject a hit as self-relief iff its
// out-of-plane rise above the source face's own tangent plane, dz = (P_hit - c_src)*n_src, is below
// the facet-scaled floor h_eps = rise_keps_ * face_edge_local_[src]; the FIRST hit with dz >= h_eps
// is a real occluder (=> blocked), no hit => clear. The origin IS the centroid so c_src = org_local
// and dz = t_hit * (dir_hat . n_src). The origin primID is skipped (dz~0 there) for float robustness.
// This separates the ~0.12 mm coplanar self-relief from the ~2.47 mm real rim occluder that the 1 cm
// offset hops; it is resolution-independent (h_eps scales with the facet). CPU
// Embree only; used when use_rise_eps_ is set.
// OPTION 3 (use_rise_eps2_): the single hit-POINT dz misses a near-coplanar occluder CROSSED near its
// shared edge (dz<h_eps) whose TRIANGLE rises >= h_eps farther along. When set, a would-be-skip hit
// STILL blocks iff it is a genuine float64-INTERIOR crossing (double Moller-Trumbore, bary_min >
// rise_bary_eps_) of a triangle whose max-vertex rise >= h_eps. The interior test rejects the float32
// edge-clip artifacts that are the entire acne source; it is a strict superset of the base blocks.
// Cadence advisor probe: smallest angular size of a real core occluder per face (see the header). Ray from the
// face centroid toward the sun, marching past the source triangle and past near-coplanar self-relief
// (rise above the source plane below 0.2 x the source's mean edge, the default rise-epsilon floor); the
// first remaining hit is the occluder, and delta = (its mean edge) / (hit distance). Read-only.
std::vector<float> IlluminationModel::probeBlockerAngles(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<std::array<double, 3>>& face_normals,
    const std::vector<std::array<double, 3>>& sun_positions_km) const
{
    const size_t nf = face_centers.size();
    if (!embree_scene_ || nf == 0 || face_normals.size() != nf || sun_positions_km.empty()) return {};
    RTCGeometry g0 = rtcGetGeometry(embree_scene_, 0);
    if (!g0) return {};
    const float* vb = static_cast<const float*>(rtcGetGeometryBufferData(g0, RTC_BUFFER_TYPE_VERTEX, 0));
    const uint32_t* ib = static_cast<const uint32_t*>(rtcGetGeometryBufferData(g0, RTC_BUFFER_TYPE_INDEX, 0));
    if (!vb || !ib) return {};
    auto mean_edge = [&](unsigned prim) {
        const float* a = vb + 3 * ib[3 * prim]; const float* b = vb + 3 * ib[3 * prim + 1];
        const float* c = vb + 3 * ib[3 * prim + 2];
        auto L = [](const float* p, const float* q) {
            const double dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
            return std::sqrt(dx * dx + dy * dy + dz * dz);
        };
        return (L(a, b) + L(b, c) + L(c, a)) / 3.0;
    };
    std::vector<std::array<double, 3>> sun_m(sun_positions_km.size());
    for (size_t k = 0; k < sun_m.size(); ++k) sun_m[k] = kmToMeters(sun_positions_km[k]);
    std::vector<float> out(nf, std::numeric_limits<float>::infinity());
    #pragma omp parallel for schedule(dynamic, 1024)
    for (long long ii = 0; ii < static_cast<long long>(nf); ++ii) {
        const size_t i = static_cast<size_t>(ii);
        const auto& fc = face_centers[i];
        std::array<double, 3> fn = face_normals[i];
        const double nl = std::sqrt(fn[0] * fn[0] + fn[1] * fn[1] + fn[2] * fn[2]);
        if (!(nl > 0.0)) continue;
        for (auto& x : fn) x /= nl;
        const double h_eps = 0.2 * mean_edge(static_cast<unsigned>(i));
        const std::array<double, 3> o = {fc[0] - (scene_has_offset_ ? scene_origin_offset_[0] : 0.0),
                                         fc[1] - (scene_has_offset_ ? scene_origin_offset_[1] : 0.0),
                                         fc[2] - (scene_has_offset_ ? scene_origin_offset_[2] : 0.0)};
        double best = std::numeric_limits<double>::infinity();
        for (const auto& sp : sun_m) {
            double d[3] = {sp[0] - fc[0], sp[1] - fc[1], sp[2] - fc[2]};
            const double dl = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            if (!(dl > 0.0)) continue;
            for (double& x : d) x /= dl;
            const double dn = d[0] * fn[0] + d[1] * fn[1] + d[2] * fn[2];
            if (dn <= 0.0) continue;   // sun below the face's own plane: no direct sun to block
            float tnear = 0.0f;
            for (int it = 0; it < 64; ++it) {
                RTCRayHit rh{};
                rh.ray.org_x = static_cast<float>(o[0]); rh.ray.org_y = static_cast<float>(o[1]);
                rh.ray.org_z = static_cast<float>(o[2]);
                rh.ray.dir_x = static_cast<float>(d[0]); rh.ray.dir_y = static_cast<float>(d[1]);
                rh.ray.dir_z = static_cast<float>(d[2]);
                rh.ray.tnear = tnear; rh.ray.tfar = 1.0e30f; rh.ray.mask = 0xFFFFFFFFu;
                rh.hit.geomID = RTC_INVALID_GEOMETRY_ID; rh.hit.primID = RTC_INVALID_GEOMETRY_ID;
                RTCIntersectArguments args;
                rtcInitIntersectArguments(&args);
                args.flags = RTC_RAY_QUERY_FLAG_INCOHERENT;
                rtcIntersect1(embree_scene_, &rh, &args);
                if (rh.hit.geomID == RTC_INVALID_GEOMETRY_ID) break;   // clear to the sun
                const float t = rh.ray.tfar;
                if (rh.hit.geomID == 0 && (rh.hit.primID == i || static_cast<double>(t) * dn < h_eps)) {
                    tnear = t + std::max(t * 1.0e-4f, 1.0e-6f);
                    continue;
                }
                // Core triangle: its angular size. Any other geometry (ring, seam curtain): occluded, but
                // its size is not measured here -> pi (cadence_advisor.h kDeltaNonCore). The advisor uses
                // only "occluded or not"; the size feeds no recommendation.
                if (rh.hit.geomID == 0 && t > 0.0f) best = std::min(best, mean_edge(rh.hit.primID) / t);
                else best = std::min(best, M_PI);
                break;
            }
        }
        out[i] = static_cast<float>(best);
    }
    return out;
}

namespace {
// Per-ray inputs of the rise-epsilon any-hit filter. Embree passes the filter the query context it was
// given, so the struct extends RTCRayQueryContext (it must be the first member).
struct RiseEpsQueryContext {
    RTCRayQueryContext base;
    int src;
    double dir_dot_n;
    double h_eps;
};

// Reject exactly the hits the rise-epsilon march skips: the origin primID, or an out-of-plane rise
// dz = t_hit * (dir . n_src) below h_eps. The hit distance is in ray.tfar during the filter call.
void riseEpsOcclusionFilter(const RTCFilterFunctionNArguments* args) {
    const auto* q = reinterpret_cast<const RiseEpsQueryContext*>(args->context);
    for (unsigned int k = 0; k < args->N; ++k) {
        if (args->valid[k] != -1) continue;
        const unsigned int prim = RTCHitN_primID(args->hit, args->N, k);
        const float t_hit = RTCRayN_tfar(args->ray, args->N, k);
        const double dz = static_cast<double>(t_hit) * q->dir_dot_n;
        if (static_cast<int>(prim) == q->src || dz < q->h_eps) args->valid[k] = 0;
    }
}
}  // namespace

namespace {
// Packet form of RiseEpsQueryContext: one source face, per-lane dir . n_src (indexed by ray id).
struct RiseEpsPacketContext {
    RTCRayQueryContext base;
    int src;
    double h_eps;
    double dir_dot_n[16];
};
void riseEpsPacketFilter(const RTCFilterFunctionNArguments* args) {
    const auto* q = reinterpret_cast<const RiseEpsPacketContext*>(args->context);
    for (unsigned int k = 0; k < args->N; ++k) {
        if (args->valid[k] != -1) continue;
        const unsigned int prim = RTCHitN_primID(args->hit, args->N, k);
        const unsigned int id = RTCRayN_id(args->ray, args->N, k);
        const float t_hit = RTCRayN_tfar(args->ray, args->N, k);
        const double dz = static_cast<double>(t_hit) * q->dir_dot_n[id & 15u];
        if (static_cast<int>(prim) == q->src || dz < q->h_eps) args->valid[k] = 0;
    }
}
}  // namespace

void IlluminationModel::occludedRiseEpsPacket(const std::array<double, 3>& origin,
                                              const std::array<double, 3>* directions, int m, int src,
                                              const std::array<double, 3>& src_normal, bool* blocked,
                                              int packet_width) const
{
    // The scalar arithmetic below is occludedRiseEps1's, line for line (origin shift, direction and
    // normal normalization, h_eps, dir . n), so every lane carries that function's float ray.
    const std::array<double,3> org_local = {
        origin[0] - (scene_has_offset_ ? scene_origin_offset_[0] : 0.0),
        origin[1] - (scene_has_offset_ ? scene_origin_offset_[1] : 0.0),
        origin[2] - (scene_has_offset_ ? scene_origin_offset_[2] : 0.0)
    };
    std::array<double,3> ns = src_normal;
    {
        const double nl = std::sqrt(ns[0]*ns[0] + ns[1]*ns[1] + ns[2]*ns[2]);
        if (nl > 0.0) { ns[0]/=nl; ns[1]/=nl; ns[2]/=nl; }
    }
    const double h_eps = (rise_habs_ >= 0.0)
                       ? rise_habs_
                       : ((src >= 0 && static_cast<size_t>(src) < face_edge_local_.size())
                          ? rise_keps_ * static_cast<double>(face_edge_local_[src]) : 0.0);
    RiseEpsPacketContext q;
    rtcInitRayQueryContext(&q.base);
    q.src = src;
    q.h_eps = h_eps;
    auto run = [&](auto& ray, int* valid, int K, auto occl) {
    for (int b = 0; b < m; b += K) {
        const int nb = std::min(K, m - b);
        for (int k = 0; k < K; ++k) {
            if (k >= nb) {
                valid[k] = 0;
                ray.org_x[k] = ray.org_y[k] = ray.org_z[k] = 0.0f; ray.dir_x[k] = 1.0f; ray.dir_y[k] = ray.dir_z[k] = 0.0f;
                ray.tnear[k] = 0.0f; ray.tfar[k] = 1.0e30f; ray.mask[k] = 0xFFFFFFFFu; ray.flags[k] = 0;
                ray.time[k] = 0.0f; ray.id[k] = static_cast<unsigned>(k);
                q.dir_dot_n[k] = 0.0;
                continue;
            }
            const auto& direction = directions[b + k];
            const double dl = std::sqrt(direction[0]*direction[0] +
                                        direction[1]*direction[1] +
                                        direction[2]*direction[2]);
            const double inv_dl = (dl > 0.0) ? (1.0 / dl) : 1.0;
            const double ddx = direction[0] * inv_dl;
            const double ddy = direction[1] * inv_dl;
            const double ddz = direction[2] * inv_dl;
            q.dir_dot_n[k] = ddx*ns[0] + ddy*ns[1] + ddz*ns[2];
            valid[k] = -1;
            ray.org_x[k] = static_cast<float>(org_local[0]);
            ray.org_y[k] = static_cast<float>(org_local[1]);
            ray.org_z[k] = static_cast<float>(org_local[2]);
            ray.dir_x[k] = static_cast<float>(ddx);
            ray.dir_y[k] = static_cast<float>(ddy);
            ray.dir_z[k] = static_cast<float>(ddz);
            ray.tnear[k] = 0.0f;
            ray.tfar[k]  = 1.0e30f;
            ray.mask[k]  = 0xFFFFFFFFu;
            ray.flags[k] = 0;
            ray.time[k]  = 0.0f;
            ray.id[k]    = static_cast<unsigned>(k);
        }
        RTCOccludedArguments args;
        rtcInitOccludedArguments(&args);
        args.flags = static_cast<RTCRayQueryFlags>(RTC_RAY_QUERY_FLAG_COHERENT |
                                                   RTC_RAY_QUERY_FLAG_INVOKE_ARGUMENT_FILTER);
        args.context = &q.base;
        args.filter = riseEpsPacketFilter;
        occl(valid, embree_scene_, &ray, &args);
        for (int k = 0; k < nb; ++k) blocked[b + k] = ray.tfar[k] < 0.0f;
    }
    };
    if (packet_width == 16) {
        alignas(64) int valid[16]; alignas(64) RTCRay16 ray;
        run(ray, valid, 16, [](const int* v, RTCScene sc, RTCRay16* r, RTCOccludedArguments* a) { rtcOccluded16(v, sc, r, a); });
    } else if (packet_width == 8) {
        alignas(32) int valid[8]; alignas(32) RTCRay8 ray;
        run(ray, valid, 8, [](const int* v, RTCScene sc, RTCRay8* r, RTCOccludedArguments* a) { rtcOccluded8(v, sc, r, a); });
    } else {
        alignas(16) int valid[4]; alignas(16) RTCRay4 ray;
        run(ray, valid, 4, [](const int* v, RTCScene sc, RTCRay4* r, RTCOccludedArguments* a) { rtcOccluded4(v, sc, r, a); });
    }
}

// Single-ray core of traceOccludedRiseEps (see the header). The per-face direct-solar loops call it
// directly, so a face no longer allocates three heap vectors per center ray and opens a nested
// OpenMP region of n = 1 or 9.
bool IlluminationModel::occludedRiseEps1(const std::array<double, 3>& origin,
                                         const std::array<double, 3>& direction,
                                         int src,
                                         const std::array<double, 3>& src_normal) const
{
    if (!embree_scene_) return false;
    // Shift into Embree-local (recentered) space, as traceOccluded / self-skip do. Under
    // rise-epsilon the callers set eps_n=eps_d=0, so this origin IS the source centroid c_src.
    const std::array<double,3> org_local = {
        origin[0] - (scene_has_offset_ ? scene_origin_offset_[0] : 0.0),
        origin[1] - (scene_has_offset_ ? scene_origin_offset_[1] : 0.0),
        origin[2] - (scene_has_offset_ ? scene_origin_offset_[2] : 0.0)
    };
    const double dl = std::sqrt(direction[0]*direction[0] +
                                direction[1]*direction[1] +
                                direction[2]*direction[2]);
    const double inv_dl = (dl > 0.0) ? (1.0 / dl) : 1.0;
    const double ddx = direction[0] * inv_dl;
    const double ddy = direction[1] * inv_dl;
    const double ddz = direction[2] * inv_dl;


    // Source face effective outward normal (unit); defensive re-normalize.
    std::array<double,3> ns = src_normal;
    {
        const double nl = std::sqrt(ns[0]*ns[0] + ns[1]*ns[1] + ns[2]*ns[2]);
        if (nl > 0.0) { ns[0]/=nl; ns[1]/=nl; ns[2]/=nl; }
    }
    // Per-facet self-relief floor: h_eps = rise_keps_ * local edge. Fallback 0 (unknown src)
    // leaves only the origin-primID skip, so an unknown source still cannot self-light on its
    // own facet; in practice src>=0 and face_edge_local_ is populated for every core face.
    // Absolute floor override (Class-2 fix) when rise_habs_ >= 0, else the edge-proportional floor.
    const double h_eps = (rise_habs_ >= 0.0)
                       ? rise_habs_
                       : ((src >= 0 && static_cast<size_t>(src) < face_edge_local_.size())
                          ? rise_keps_ * static_cast<double>(face_edge_local_[src]) : 0.0);
    // Ray-along component of the source normal: dz = t_hit * (dir_hat . n_src).
    const double dir_dot_n = ddx*ns[0] + ddy*ns[1] + ddz*ns[2];

    // Any-hit query with an argument filter (the default path, use_rise_eps2_ off). The filter rejects
    // exactly the hits the closest-hit march below skips -- the origin primID, or a rise dz < h_eps --
    // and Embree stops at the first hit it keeps, so "blocked" means "some kept hit exists on
    // [0, inf)". That is the march's answer except where the march itself gives up: a kept hit
    // inside the 1e-4*t advance window after a skipped hit, the 64-step cap, or a stalled tnear (all
    // counted by PTM_ILLUM_RISE_FILTER_AUDIT=1). Same semantics as the GPU kernel's per-hit filter.
    // One rtcOccluded1 per ray instead of 1.7-4.6 rtcIntersect1 calls (Fermi solar-disk spec, item 1).
    if (!use_rise_eps2_) {
        RiseEpsQueryContext q;
        rtcInitRayQueryContext(&q.base);
        q.src = src;
        q.dir_dot_n = dir_dot_n;
        q.h_eps = h_eps;
        RTCRay ray{};
        ray.org_x = static_cast<float>(org_local[0]);
        ray.org_y = static_cast<float>(org_local[1]);
        ray.org_z = static_cast<float>(org_local[2]);
        ray.dir_x = static_cast<float>(ddx);
        ray.dir_y = static_cast<float>(ddy);
        ray.dir_z = static_cast<float>(ddz);
        ray.tnear = 0.0f;
        ray.tfar  = 1.0e30f;
        ray.mask  = 0xFFFFFFFFu;
        ray.flags = 0;
        ray.time  = 0.0f;
        RTCOccludedArguments args;
        rtcInitOccludedArguments(&args);
        args.flags = static_cast<RTCRayQueryFlags>(RTC_RAY_QUERY_FLAG_INCOHERENT |
                                                   RTC_RAY_QUERY_FLAG_INVOKE_ARGUMENT_FILTER);
        args.context = &q.base;
        args.filter = riseEpsOcclusionFilter;
        rtcOccluded1(embree_scene_, &ray, &args);
        const bool occ_filter = ray.tfar < 0.0f;
        if (rise_filter_audit_) {
            const bool occ_march = riseEpsMarch(org_local, ddx, ddy, ddz, src, ns, h_eps, dir_dot_n);
            rise_filter_audit_rays_.fetch_add(1, std::memory_order_relaxed);
            if (occ_march != occ_filter)
                rise_filter_audit_mismatch_.fetch_add(1, std::memory_order_relaxed);
        }
        return occ_filter;
    }
    return riseEpsMarch(org_local, ddx, ddy, ddz, src, ns, h_eps, dir_dot_n);
}

// The closest-hit march (the pre-filter implementation, kept verbatim): the RISE_EPS2 OR layer needs
// every hit in order, and the filter audit compares against it.
bool IlluminationModel::riseEpsMarch(const std::array<double,3>& org_local,
                                     double ddx, double ddy, double ddz, int src,
                                     const std::array<double,3>& ns, double h_eps,
                                     double dir_dot_n) const
{
    float tnear = 0.0f;   // start AT the centroid (~machine eps); src-primID + dz test guard self-hits
    bool occ = false;
    // Bounded march: at most a handful of near-coplanar self-relief hits; the cap guards
    // degenerate/non-manifold fans. tnear strictly increases => no infinite loop.
    for (int iter = 0; iter < 64; ++iter) {
        RTCRayHit rh{};
        rh.ray.org_x = static_cast<float>(org_local[0]);
        rh.ray.org_y = static_cast<float>(org_local[1]);
        rh.ray.org_z = static_cast<float>(org_local[2]);
        rh.ray.dir_x = static_cast<float>(ddx);
        rh.ray.dir_y = static_cast<float>(ddy);
        rh.ray.dir_z = static_cast<float>(ddz);
        rh.ray.tnear = tnear;
        rh.ray.tfar  = 1.0e30f;
        rh.ray.mask  = 0xFFFFFFFFu;
        rh.ray.flags = 0;
        rh.ray.time  = 0.0f;
        rh.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        rh.hit.primID = RTC_INVALID_GEOMETRY_ID;

        RTCIntersectArguments args;
        rtcInitIntersectArguments(&args);
        args.flags = RTC_RAY_QUERY_FLAG_INCOHERENT;
        rtcIntersect1(embree_scene_, &rh, &args);

        if (rh.hit.geomID == RTC_INVALID_GEOMETRY_ID) { occ = false; break; }  // clear to the sun
        const unsigned int prim = rh.hit.primID;
        const float t_hit = rh.ray.tfar;  // Embree writes the hit distance into ray.tfar
        // Out-of-plane rise of this hit above the source face's own tangent plane.
        const double dz = static_cast<double>(t_hit) * dir_dot_n;
        // Self-relief: the origin's own facet (dz~0; skipped by primID for float robustness) or
        // any hit rising less than h_eps out of the plane. Skip it and march past it.
        bool self_or_low = (static_cast<int>(prim) == src) || (dz < h_eps);
        // OPTION 3 OR layer: a hit the single hit-POINT rise would skip STILL blocks iff it is a
        // genuine float64-INTERIOR crossing of a triangle whose max-vertex out-of-plane rise
        // >= h_eps -- i.e. the near-coplanar occluder crossed near its shared edge (dz<h_eps) whose
        // TRIANGLE rises higher farther along. The interior test (double Moller-Trumbore, bary_min
        // > rise_bary_eps_) rejects the float32 edge-clip artifacts that are the whole acne source
        // (STEP-1: acne set is 100% edge-clip, bary<0; real occluders 89% interior). Never removes a
        // block; only promotes a would-be-skip to a block -> strict superset, byte-identical when off.
        if (self_or_low && use_rise_eps2_ && static_cast<int>(prim) != src &&
            static_cast<size_t>(prim) < face_verts_local_.size()) {
            const auto& tv = face_verts_local_[prim];
            const std::array<double,3> A = tv[0], B = tv[1], Cc = tv[2];
            // hit-triangle max-vertex rise above the source plane (org_local IS c_src)
            double tri_max = -1.0e300;
            for (int k = 0; k < 3; ++k) {
                const double rk = (tv[k][0]-org_local[0])*ns[0]
                                + (tv[k][1]-org_local[1])*ns[1]
                                + (tv[k][2]-org_local[2])*ns[2];
                if (rk > tri_max) tri_max = rk;
            }
            if (tri_max >= h_eps) {
                // double Moller-Trumbore of the marched ray vs this triangle -> barycentric interior
                const double e1x=B[0]-A[0], e1y=B[1]-A[1], e1z=B[2]-A[2];
                const double e2x=Cc[0]-A[0], e2y=Cc[1]-A[1], e2z=Cc[2]-A[2];
                const double px=ddy*e2z-ddz*e2y, py=ddz*e2x-ddx*e2z, pz=ddx*e2y-ddy*e2x;
                const double det=e1x*px+e1y*py+e1z*pz;
                if (std::fabs(det) > 1.0e-30) {
                    const double invd=1.0/det;
                    const double sx=org_local[0]-A[0], sy=org_local[1]-A[1], sz=org_local[2]-A[2];
                    const double u=(sx*px+sy*py+sz*pz)*invd;
                    const double qx=sy*e1z-sz*e1y, qy=sz*e1x-sx*e1z, qz=sx*e1y-sy*e1x;
                    const double vv=(ddx*qx+ddy*qy+ddz*qz)*invd;
                    const double bmin=std::min(u, std::min(vv, 1.0-u-vv));
                    if (bmin > rise_bary_eps_) self_or_low = false;  // real interior occluder
                }
            }
        }
        if (self_or_low) {
            const float t_next = t_hit + std::max(t_hit * 1.0e-4f, 1.0e-6f);
            if (!(t_next > tnear)) { occ = false; break; }  // no forward progress -> treat as clear
            tnear = t_next;
            continue;
        }
        occ = true; break;  // first hit rising >= h_eps out of the plane is a real occluder
    }
    return occ;
}

std::vector<uint8_t> IlluminationModel::traceOccludedRiseEps(
    const std::vector<std::array<double, 3>>& origins,
    const std::vector<std::array<double, 3>>& directions,
    const std::vector<int>& src_faces,
    const std::vector<std::array<double, 3>>& src_normals)
{
    const size_t n = origins.size();
    std::vector<uint8_t> blocked(n, 0);
    if (n == 0 || !embree_scene_) return blocked;

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const int src = (i < src_faces.size()) ? src_faces[i] : -1;
        const std::array<double,3> ns = (i < src_normals.size()) ? src_normals[i]
                                                                 : std::array<double,3>{{0.0,0.0,0.0}};
        blocked[i] = occludedRiseEps1(origins[i], directions[i], src, ns) ? 1u : 0u;
    }
    return blocked;
}

// fan-triangulate the SMALL INTERIOR boundary-edge loops of the core mesh (missing-triangle
// holes / T-junction cracks) that let a low grazing sun thread through to shadowed floor faces via the
// finite-disk penumbra path (the "crater-center flash"). The outer patch perimeter (the boundary
// component whose spatial extent spans the mesh) is NOT a hole and is excluded. Only clean closed loops
// are filled; open/non-manifold components are skipped WITH A WARNING (no silent no-op). Returns
// occluder-only triangles in CORE vertex index space; initializeScene appends them to the shadow BVH.
std::vector<std::array<int, 3>> IlluminationModel::buildInteriorHoleFill(
    const std::vector<std::array<double, 3>>& vertices,
    const std::vector<std::array<int, 3>>& faces) const
{
    std::vector<std::array<int, 3>> fills;
    if (faces.empty() || vertices.empty()) return fills;

    // 1. boundary edges = undirected edges incident to exactly one triangle.
    auto edge_key = [](int a, int b) -> uint64_t {
        uint32_t lo = static_cast<uint32_t>(a < b ? a : b);
        uint32_t hi = static_cast<uint32_t>(a < b ? b : a);
        return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    };
    std::unordered_map<uint64_t, uint32_t> ecount;
    ecount.reserve(faces.size() * 3);
    for (const auto& f : faces) {
        ++ecount[edge_key(f[0], f[1])];
        ++ecount[edge_key(f[1], f[2])];
        ++ecount[edge_key(f[2], f[0])];
    }
    std::vector<std::array<int, 2>> bedges;
    for (const auto& kv : ecount) {
        if (kv.second == 1)
            bedges.push_back({ static_cast<int>(kv.first >> 32),
                               static_cast<int>(kv.first & 0xffffffffu) });
    }
    if (bedges.empty()) return fills;  // watertight core -> nothing to seal

    // 2. connected components of the boundary edges (union-find over boundary vertices).
    std::unordered_map<int, int> parent;
    for (const auto& e : bedges) {
        if (!parent.count(e[0])) parent[e[0]] = e[0];
        if (!parent.count(e[1])) parent[e[1]] = e[1];
    }
    auto find = [&](int x) -> int { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    for (const auto& e : bedges) { int ra = find(e[0]), rb = find(e[1]); if (ra != rb) parent[ra] = rb; }
    std::unordered_map<int, std::vector<std::array<int, 2>>> comp;
    for (const auto& e : bedges) comp[find(e[0])].push_back(e);

    // Full-mesh bbox diagonal for the outer-perimeter test (spatial extent, resolution-independent).
    std::array<double, 3> mn = { std::numeric_limits<double>::max(),
                                 std::numeric_limits<double>::max(),
                                 std::numeric_limits<double>::max() };
    std::array<double, 3> mx = { std::numeric_limits<double>::lowest(),
                                 std::numeric_limits<double>::lowest(),
                                 std::numeric_limits<double>::lowest() };
    for (const auto& v : vertices)
        for (int k = 0; k < 3; ++k) { mn[k] = std::min(mn[k], v[k]); mx[k] = std::max(mx[k], v[k]); }
    const double meshD = std::sqrt((mx[0]-mn[0])*(mx[0]-mn[0]) + (mx[1]-mn[1])*(mx[1]-mn[1]) + (mx[2]-mn[2])*(mx[2]-mn[2]));

    int n_holes = 0, n_skip_outer = 0, n_skip_open = 0;
    for (auto& kv : comp) {
        const auto& edges = kv.second;
        // component vertex adjacency + spatial extent
        std::unordered_map<int, std::vector<int>> adj;
        std::array<double, 3> cmn = { std::numeric_limits<double>::max(), std::numeric_limits<double>::max(), std::numeric_limits<double>::max() };
        std::array<double, 3> cmx = { std::numeric_limits<double>::lowest(), std::numeric_limits<double>::lowest(), std::numeric_limits<double>::lowest() };
        for (const auto& e : edges) { adj[e[0]].push_back(e[1]); adj[e[1]].push_back(e[0]); }
        for (const auto& av : adj) {
            const auto& v = vertices[av.first];
            for (int k = 0; k < 3; ++k) { cmn[k] = std::min(cmn[k], v[k]); cmx[k] = std::max(cmx[k], v[k]); }
        }
        const double compD = std::sqrt((cmx[0]-cmn[0])*(cmx[0]-cmn[0]) + (cmx[1]-cmn[1])*(cmx[1]-cmn[1]) + (cmx[2]-cmn[2])*(cmx[2]-cmn[2]));
        if (meshD > 0.0 && compD > 0.5 * meshD) { ++n_skip_outer; continue; }  // outer patch perimeter, not a hole

        // A clean closed simple loop has every vertex at degree exactly 2.
        bool closed = (adj.size() >= 3 && adj.size() <= 4096);
        for (const auto& av : adj) if (av.second.size() != 2) { closed = false; break; }
        if (!closed) { ++n_skip_open; continue; }

        // Walk the loop in order, then fan-triangulate from the first vertex.
        std::vector<int> loop; loop.reserve(adj.size());
        int start = adj.begin()->first, prev = -1, cur = start;
        while (true) {
            loop.push_back(cur);
            int nx = -1;
            for (int w : adj[cur]) if (w != prev) { nx = w; break; }
            if (nx < 0 || nx == start) break;
            prev = cur; cur = nx;
            if (loop.size() > adj.size() + 1) break;  // guard degenerate fans
        }
        if (loop.size() != adj.size()) { ++n_skip_open; continue; }  // not a single clean loop
        for (size_t k = 1; k + 1 < loop.size(); ++k)
            fills.push_back({ loop[0], loop[k], loop[k + 1] });
        ++n_holes;
    }

    std::cout << "[IlluminationModel] interior hole-seal ENABLED: sealed " << n_holes
              << " interior hole(s) -> " << fills.size() << " shadow-only fill triangle(s); excluded "
              << n_skip_outer << " outer/spanning boundary component(s); skipped " << n_skip_open
              << " open/non-manifold boundary component(s) (NOT sealed -- a residual grazing-sun flash "
                 "may persist there; see docs/KNOWN_LIMITATIONS.md). Default OFF -> "
                 "byte-identical.\n";
    return fills;
}

// Batch ray tracing with 16-wide AVX-512 packets for maximum performance on supported hardware
std::vector<int> IlluminationModel::intersectsFirstAVX512(
    const std::vector<std::array<double, 3>>& origins,
    const std::vector<std::array<double, 3>>& directions) {

    // Ensure Embree is initialized
    if (!embree_scene_) {
        std::cerr << "Embree scene not initialized" << std::endl;
        return std::vector<int>(origins.size(), -1);
    }
    
    // 
    size_t num_rays = origins.size();
    std::vector<int> face_ids(num_rays, -1);  // Initialize all to -1 (no hit)

// parenthesized. `&&` binds tighter than `||`, so the old guard was
// `defined(__x86_64__) || (...)` and took this 16-wide branch on EVERY x86-64
// build. Unreachable in production either way (addRayToBatch has no caller).
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512DQ__)
    // Process rays in SIMD packets of 16
    size_t processed = 0;
    while (processed < num_rays) {
        // Number of rays in this packet (up to 16)
        size_t packet_size = std::min(size_t(16), num_rays - processed);
        
        // Initialize SIMD ray packet
        alignas(64) int valid[16];
        alignas(64) RTCRayHit16 rayhit;
        
        // Clear valid array
        std::memset(valid, 0, sizeof(valid));
        
        // Set up rays for this packet
        for (size_t i = 0; i < packet_size; ++i) {
            valid[i] = -1;  // Mark ray as active
            
            size_t idx = processed + i;
            
            // Set ray origin and direction
            rayhit.ray.org_x[i] = origins[idx][0];
            rayhit.ray.org_y[i] = origins[idx][1];
            rayhit.ray.org_z[i] = origins[idx][2];
            rayhit.ray.dir_x[i] = directions[idx][0];
            rayhit.ray.dir_y[i] = directions[idx][1];
            rayhit.ray.dir_z[i] = directions[idx][2];
            
            // Other ray parameters
            rayhit.ray.tnear[i] = 1.0e-4f;
            rayhit.ray.tfar[i]  = 1.0e30f;
            rayhit.ray.mask[i] = 0xFFFFFFFF;
            rayhit.ray.flags[i] = 0;
            rayhit.ray.time[i] = 0.0f;
            
            // Initialize hit fields
            rayhit.hit.geomID[i] = RTC_INVALID_GEOMETRY_ID;
            rayhit.hit.primID[i] = RTC_INVALID_GEOMETRY_ID;
            rayhit.hit.instID[0][i] = RTC_INVALID_GEOMETRY_ID;
        }
        
        // Trace ray packet
        RTCIntersectArguments args;
        rtcInitIntersectArguments(&args);
        rtcIntersect16(valid, embree_scene_, &rayhit, &args);
        
        // Process results
        for (size_t i = 0; i < packet_size; ++i) {
            size_t idx = processed + i;
            if (rayhit.hit.geomID[i] != RTC_INVALID_GEOMETRY_ID) {
                face_ids[idx] = static_cast<int>(rayhit.hit.primID[i]);
            }
        }
        
        processed += packet_size;
    }
    
    return face_ids;

#else
    // Fallback to SIMD or non-SIMD version on platforms without AVX-512
    #if defined(__x86_64__) || defined(_M_X64)
        return intersectsFirstSIMD(origins, directions);
    #else
        return intersectsFirst(origins, directions);
    #endif
#endif
}

// Auto-select best ray tracing method based on hardware and ray count
std::vector<int> IlluminationModel::traceRays(
    const std::vector<std::array<double, 3>>& origins,
    const std::vector<std::array<double, 3>>& directions) {
    
    size_t num_rays = origins.size();
    
#if defined(__x86_64__) || defined(_M_X64)
    // Use different methods based on ray count and CPU features
    if (num_rays >= 16 && isAVX512Supported()) {
        // std::cerr << "Using AVX-512 ray tracing for " << num_rays << " rays" << std::endl;
        return intersectsFirstAVX512(origins, directions);
    } else if (num_rays >= 8) {
        // std::cerr << "Using SIMD ray tracing for " << num_rays << " rays" << std::endl;
        return intersectsFirstSIMD(origins, directions);
    } else {
        // std::cerr << "Using scalar ray tracing for " << num_rays << " rays" << std::endl;
        return intersectsFirst(origins, directions);
    }
#else
    // On non-x86 architectures, always use the scalar version
        // std::cerr << "Using scalar ray tracing (non-x86 architecture) for " << num_rays << " rays" << std::endl;
    return intersectsFirst(origins, directions);
#endif
}

// Helper to check if AVX-512 is supported
bool IlluminationModel::isAVX512Supported() {
    static bool checked = false;
    static bool avx512_supported = false;
    
    if (!checked) {
        checked = true;
        
#if defined(__x86_64__) || defined(_M_X64)
    #if defined(__AVX512F__) && defined(__AVX512DQ__)
        // Compile-time check passed
        
        // Additional runtime detection could be added here if needed
        // This ensures the binary has AVX512 instructions AND the CPU supports them
        
        // On Intel CPUs with AVX-512, also check for thermal throttling issues
        // by trying vectorized code on a small test case first
        static bool tested = false;
        static bool avx512_works = false;
        
        if (!tested) {
            // Simple runtime test to verify AVX-512 actually works
            tested = true;
            avx512_works = true;  // Default to true, could add actual test here
        }
        
        avx512_supported = avx512_works;
        
        // TEMPORARY: Always output SIMD support info regardless of debug flag
        std::cerr << "AVX-512 support detected: " << (avx512_supported ? "Yes" : "No") << std::endl;
    #else
        // TEMPORARY: Always output SIMD support info regardless of debug flag
        std::cerr << "AVX-512 not supported at compile time" << std::endl;
        avx512_supported = false;
    #endif
#else
        // TEMPORARY: Always output SIMD support info regardless of debug flag
        std::cerr << "Non-x86 architecture detected, AVX-512 not supported" << std::endl;
        avx512_supported = false;
#endif

        // TEMPORARY: Print detailed SIMD support information
        printSIMDInfoTemporary();
    }
    
    return avx512_supported;
}

// TEMPORARY: Helper function to print detailed SIMD information
void IlluminationModel::printSIMDInfoTemporary() {
    std::cerr << "=== SIMD Support Information ===" << std::endl;

#if defined(__x86_64__) || defined(_M_X64)
    std::cerr << "x86-64 architecture detected" << std::endl;

    #if defined(__SSE2__)
        std::cerr << "SSE2: Supported" << std::endl;
    #else
        std::cerr << "SSE2: Not supported" << std::endl;
    #endif
    
    #if defined(__AVX__)
        std::cerr << "AVX: Supported" << std::endl;
    #else
        std::cerr << "AVX: Not supported" << std::endl;
    #endif
    
    #if defined(__AVX2__)
        std::cerr << "AVX2: Supported" << std::endl;
    #else
        std::cerr << "AVX2: Not supported" << std::endl;
    #endif
    
    #if defined(__AVX512F__)
        std::cerr << "AVX-512F: Supported" << std::endl;
    #else
        std::cerr << "AVX-512F: Not supported" << std::endl;
    #endif
    
    #if defined(__AVX512DQ__)
        std::cerr << "AVX-512DQ: Supported" << std::endl;
    #else
        std::cerr << "AVX-512DQ: Not supported" << std::endl;
    #endif
#else
    std::cerr << "Non-x86 architecture detected" << std::endl;
#endif

    std::cerr << "===============================" << std::endl;
}

// Clean up SPICE resources
void IlluminationModel::cleanupSpice() {
    // Unload all kernels
    unload_c("all");
}

bool IlluminationModel::calculateIllumination(
    const std::vector<std::array<double, 3>>& mesh_vertices,
    const std::vector<std::array<int, 3>>& mesh_faces,
    const std::string& start_time,
    double duration_days) {
    
    static bool warned = false;
    if (!warned) {
        std::cerr << "Warning: Using non-optimized illumination calculation path. "
                  << "Consider using calculateIlluminationOptimized instead." << std::endl;
        warned = true;
    }
    
    // Initialize SPICE for ephemeris calculations
    if (!precomputed_positions_loaded_ && !initialize_spice()) { 
        std::cerr << "Failed to initialize SPICE" << std::endl;
        return false;
    }
    
    // Initialize Embree for ray tracing
    if (!initializeEmbree()) {
        std::cerr << "Failed to initialize Embree" << std::endl;
        return false;
    }
    
    // Set up Embree scene with the mesh
    if (!initializeScene(mesh_vertices, mesh_faces)) {
        std::cerr << "Failed to initialize Embree scene" << std::endl;
        return false;
    }
    
    // Skip position calculations if precomputed positions were loaded
    if (!precomputed_positions_loaded_) {
        times_.resize(time_steps_);
        time_strings_.resize(time_steps_);

        if (!external_ets_.empty()) {
            // External (possibly non-uniform) ET grid supplied by caller
            if (static_cast<int>(external_ets_.size()) != time_steps_) {
                std::cerr << "[IlluminationModel] ERROR: external ET grid size ("
                          << external_ets_.size() << ") != time_steps ("
                          << time_steps_ << ")" << std::endl;
                return false;
            }
            for (int t = 0; t < time_steps_; ++t) {
                times_[t] = external_ets_[t];
                char time_str[41];
                et2utc_c(times_[t], "ISOC", 3, sizeof(time_str), time_str);
                time_strings_[t] = std::string(time_str);
            }
        } else {
            // Uniform grid (legacy behavior)
            double start_et = convertTimeToET(start_time);
            double duration_seconds = duration_days * constants::SECONDS_PER_DAY;
            double step_size = duration_seconds / time_steps_;
            for (int t = 0; t < time_steps_; ++t) {
                double et = start_et + t * step_size;
                times_[t] = et;
                char time_str[41];
                et2utc_c(et, "ISOC", 3, sizeof(time_str), time_str);
                time_strings_[t] = std::string(time_str);
            }
        }

        // Compute Sun and Primary positions for each time step
        sun_positions_.resize(time_steps_);
        primary_positions_.resize(time_steps_);

        for (int t = 0; t < time_steps_; ++t) {
            sun_positions_[t] = getSunPosition(times_[t]);
            primary_positions_[t] = getPrimaryPosition(times_[t]);
        }
    }

    // Calculate face normals and centers
    std::vector<std::array<double, 3>> face_normals(mesh_faces.size());
    std::vector<std::array<double, 3>> face_centers(mesh_faces.size());

    for (size_t f = 0; f < mesh_faces.size(); ++f) {
        const auto& face = mesh_faces[f];
        const auto& v0 = mesh_vertices[face[0]];
        const auto& v1 = mesh_vertices[face[1]];
        const auto& v2 = mesh_vertices[face[2]];

        face_normals[f] = calculateFaceNormal(v0, v1, v2);
        face_centers[f] = {{
            (v0[0] + v1[0] + v2[0]) / 3.0,
            (v0[1] + v1[1] + v2[1]) / 3.0,
            (v0[2] + v1[2] + v2[2]) / 3.0
        }};
    }
    
    // Resize illumination values array
    illumination_values_.resize(mesh_faces.size() * time_steps_, 0.0);
    
    // Process each time step
    for (int t = 0; t < time_steps_; ++t) {
        const auto& sun_pos = sun_positions_[t];
        const auto& primary_pos = primary_positions_[t];

        // Use calculateSolarIlluminationOptimized for each face
        #pragma omp parallel for schedule(dynamic)
        for (size_t f = 0; f < mesh_faces.size(); ++f) {
            // This calls our optimized method which includes Primary eclipse checking
            double illumination = calculateSolarIlluminationWithFiniteDisk(
                face_centers[f],
                face_normals[f],
                sun_pos,
                primary_pos,
                constants::N_SOLAR_SAMPLES,  // Number of solar samples (sqrt(N) should be integer)
                static_cast<int>(f)          // rise-epsilon P1: source core-face id for topological self-skip
            );
            
            // Store illumination value
            illumination_values_[f * time_steps_ + t] = illumination;
        }
    }
    
    return true;
}

bool IlluminationModel::calculateIlluminationOptimized(
    const std::vector<std::array<double, 3>>& mesh_vertices,
    const std::vector<std::array<int, 3>>& mesh_faces,
    const std::string& start_time,
    double duration_days) {
    
    debugPrint("Debug: Entering calculateIlluminationOptimized");
    
    // Check for very large meshes and adjust thread count accordingly
    size_t face_count = mesh_faces.size();
    bool is_large_mesh = face_count > 1000000;
    bool is_very_large_mesh = face_count > 10000000;
    
    // Auto-adjust thread count for large meshes to prevent memory pressure
    int original_thread_count = 0;
    #ifdef _OPENMP
    original_thread_count = omp_get_max_threads();
    if (is_very_large_mesh) {
        int adjusted_threads = std::min(8, original_thread_count);
        debugPrint("Very large mesh detected (", face_count, " faces). Limiting to ", 
                  adjusted_threads, " threads to reduce memory pressure.");
        omp_set_num_threads(adjusted_threads);
    } else if (is_large_mesh) {
        int adjusted_threads = std::min(16, original_thread_count);
        debugPrint("Large mesh detected (", face_count, " faces). Limiting to ", 
                  adjusted_threads, " threads.");
        omp_set_num_threads(adjusted_threads);
    }
    #endif
    
    // Initialize SPICE for ephemeris calculations
    if (!precomputed_positions_loaded_ && !initialize_spice()) {
        std::cerr << "Failed to initialize SPICE" << std::endl;
        return false;
    }
    
    debugPrint("Debug: SPICE initialization complete");
    
    // Initialize Embree for ray tracing
    debugPrint("Debug: Starting Embree initialization");
    if (!initializeEmbree()) {
        std::cerr << "Failed to initialize Embree" << std::endl;
        return false;
    }
    debugPrint("Debug: Embree initialization complete");
    
    // Set up Embree scene with the mesh
    debugPrint("Debug: Starting scene initialization with " + std::to_string(mesh_vertices.size()) + " vertices and " + std::to_string(mesh_faces.size()) + " faces");
    
    try {
        if (!initializeScene(mesh_vertices, mesh_faces)) {
            debugPrint("Debug: Failed to initialize Embree scene");
            return false;
        }
        debugPrint("Debug: Scene initialization complete");
    } catch (const std::exception& e) {
        debugPrint("Debug: Exception during scene initialization: " + std::string(e.what()));
        return false;
    } catch (...) {
        debugPrint("Debug: Unknown exception during scene initialization");
        return false;
    }
    
    // Skip position calculations if precomputed positions were loaded
    if (!precomputed_positions_loaded_) {
        debugPrint("Debug: Calculating celestial body positions");
        // Initialize time array
        times_.resize(time_steps_);
        time_strings_.resize(time_steps_);

        if (!external_ets_.empty()) {
            if (static_cast<int>(external_ets_.size()) != time_steps_) {
                std::cerr << "[IlluminationModel] ERROR: external ET grid size ("
                          << external_ets_.size() << ") != time_steps ("
                          << time_steps_ << ")" << std::endl;
                return false;
            }
            for (int t = 0; t < time_steps_; ++t) {
                times_[t] = external_ets_[t];
                char time_str[41];
                et2utc_c(times_[t], "ISOC", 3, sizeof(time_str), time_str);
                time_strings_[t] = std::string(time_str);
            }
        } else {
            double start_et = convertTimeToET(start_time);
            double duration_seconds = duration_days * constants::SECONDS_PER_DAY;
            double step_size = duration_seconds / time_steps_;
            for (int t = 0; t < time_steps_; ++t) {
                double et = start_et + t * step_size;
                times_[t] = et;
                char time_str[41];
                et2utc_c(et, "ISOC", 3, sizeof(time_str), time_str);
                time_strings_[t] = std::string(time_str);
            }
        }

        // Compute Sun and Primary positions for each time step
        debugPrint("Debug: Resizing position arrays for " + std::to_string(time_steps_) + " time steps");
        sun_positions_.resize(time_steps_);
        primary_positions_.resize(time_steps_);

        debugPrint("Debug: Computing Sun and Primary positions");
        for (int t = 0; t < time_steps_; ++t) {
            try {
                sun_positions_[t] = getSunPosition(times_[t]);
                primary_positions_[t] = getPrimaryPosition(times_[t]);
            } catch (const std::exception& e) {
                debugPrint("Debug: Exception during position calculation at time step " + std::to_string(t) + ": " + std::string(e.what()));
                return false;
            } catch (...) {
                debugPrint("Debug: Unknown exception during position calculation at time step " + std::to_string(t));
                return false;
            }
        }
        debugPrint("Debug: Sun and Primary positions computed successfully");
    }
    
    debugPrint("Debug: Calculating face normals and centers");
    // Calculate face normals and centers (parallel) WITH outward enforcement
    std::vector<std::array<double, 3>> face_normals(mesh_faces.size());
    std::vector<std::array<double, 3>> face_centers(mesh_faces.size());

    bool strict_horizon = true;
    if (const char* ev = std::getenv("PTM_DISABLE_STRICT_HORIZON")) {
        if (std::atoi(ev) != 0) strict_horizon = false;
    }

    // Choose a reasonable OpenMP chunk size (avoid using undeclared 'chunk_size')
    int omp_chunk = static_cast<int>(std::max<size_t>(1, chunk_size_ / 64));
    if (omp_chunk < 32) omp_chunk = 32;
    #pragma omp parallel for schedule(dynamic, omp_chunk)
    for (size_t f = 0; f < mesh_faces.size(); ++f) {
        try {
            const auto& face = mesh_faces[f];
            const auto& v0 = mesh_vertices[face[0]];
            const auto& v1 = mesh_vertices[face[1]];
            const auto& v2 = mesh_vertices[face[2]];

            // Center
            std::array<double,3> center = {
                (v0[0] + v1[0] + v2[0]) / 3.0,
                (v0[1] + v1[1] + v2[1]) / 3.0,
                (v0[2] + v1[2] + v2[2]) / 3.0
            };

            // Normal (raw)
            std::array<double,3> e1 = { v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2] };
            std::array<double,3> e2 = { v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2] };
            std::array<double,3> n = {
                e1[1]*e2[2] - e1[2]*e2[1],
                e1[2]*e2[0] - e1[0]*e2[2],
                e1[0]*e2[1] - e1[1]*e2[0]
            };
            double len = std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
            if (len > 0.0) {
                n[0] /= len; n[1] /= len; n[2] /= len;
            } else {
                n = {0.0,0.0,1.0};
            }

            // Enforce outward orientation: dot(center, normal) must be > 0
            double dcn = center[0]*n[0] + center[1]*n[1] + center[2]*n[2];
            if (dcn < 0.0) {
                n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2];
            }

            face_centers[f] = center;
            face_normals[f] = n;
        } catch (...) {
            face_centers[f] = {0.0,0.0,0.0};
            face_normals[f] = {0.0,0.0,1.0};
        }
    }
    
    debugPrint("Debug: Finished calculating normals and centers");
    
    debugPrint("Debug: Resizing result arrays for " + std::to_string(mesh_faces.size()) + " faces and " + std::to_string(time_steps_) + " time steps");
    
    // Pre-calculate the total size needed
    size_t total_faces = mesh_faces.size();
    size_t total_values = total_faces * time_steps_;
    
    // Check if we need to use chunked storage (over 500 million elements)
    const size_t chunked_threshold = 500000000;
    
    try {
        if (total_values > chunked_threshold) {
            std::cout << "Using chunked storage for very large mesh (" 
                      << total_faces << " faces, " << time_steps_ << " time steps)" << std::endl;
            
            // Initialize chunked storage
            initializeChunkedStorage(total_faces, time_steps_);
            
            // Clear standard arrays to save memory
            illumination_values_.clear();
            direct_solar_values_.clear();
            primary_reflected_values_.clear();
            primary_ir_values_.clear();
            
            // Shrink to fit to release memory
            illumination_values_.shrink_to_fit();
            direct_solar_values_.shrink_to_fit();
            primary_reflected_values_.shrink_to_fit();
            primary_ir_values_.shrink_to_fit();
        } else {
            // Regular storage approach
            using_chunked_storage_ = false;
            
            // Check for size overflow to prevent integer overflow
            if (mesh_faces.size() > std::numeric_limits<size_t>::max() / time_steps_) {
                throw std::overflow_error("Mesh size causes integer overflow in array allocation");
            }
            
            // Resize arrays with zero initialization
            illumination_values_.resize(total_values, 0.0);
            direct_solar_values_.resize(total_values, 0.0);
            primary_reflected_values_.resize(total_values, 0.0);
            primary_ir_values_.resize(total_values, 0.0);
        }
        
        debugPrint("Debug: Arrays resized successfully");
    } catch (const std::exception& e) {
        debugPrint("Debug: Exception during array resizing: " + std::string(e.what()));
        std::cerr << "Failed to allocate memory for illumination arrays: " << e.what() << std::endl;
        std::cerr << "Try using a lower resolution mesh or running with fewer time steps" << std::endl;
        return false;
    }
    
    debugPrint("Debug: Starting illumination calculations for " + std::to_string(time_steps_) + " time steps");
    
    // Create progress bar
    thermal::ProgressBar progressBar(time_steps_, "Illumination calculation", 50, show_progress_);
    
    // For very large meshes, use smaller thread-local batches to reduce memory pressure
    size_t batch_size = is_very_large_mesh ? 16 : (is_large_mesh ? 32 : COLLECTION_BATCH_SIZE);
    
    // Process each time step with batch processing
    for (int t = 0; t < time_steps_; ++t) {
        debugPrint("Debug: Processing time step " + std::to_string(t+1) + " of " + std::to_string(time_steps_));
        const auto& sun_pos = sun_positions_[t];
        const auto& primary_pos = primary_positions_[t];
        
        // Temporary vectors to store values for this time step
        // For large meshes, allocate these in chunks to reduce peak memory usage
        const size_t chunk_faces = is_very_large_mesh ? 1000000 : mesh_faces.size();
        
        std::vector<double> timestep_direct_solar(mesh_faces.size(), 0.0);
        std::vector<double> timestep_primary_reflected(mesh_faces.size(), 0.0);
        std::vector<double> timestep_primary_ir(mesh_faces.size(), 0.0);
        
        // Initialize thread-local ray batching system
        initRayBatchCollection();
        
        // Calculate direct solar illumination
        debugPrint("Debug: Calculating direct solar illumination for time step " + std::to_string(t+1));
        try {
if (!runDirectSolarGPU(face_centers, face_normals, sun_pos, primary_pos,
                                   timestep_direct_solar, constants::N_SOLAR_SAMPLES)) {
                calculateDirectSolarBatchWithFiniteDisk(
                    face_centers,
                    face_normals,
                    sun_pos,
                    primary_pos,
                    timestep_direct_solar,
                    constants::N_SOLAR_SAMPLES
                );
            }
            debugPrint("Debug: Direct solar calculation complete for time step " + std::to_string(t+1));
        } catch (const std::exception& e) {
            debugPrint("Debug: Exception during direct solar calculation at time step " + std::to_string(t) + ": " + std::string(e.what()));
            std::cerr << "Exception during direct solar calculation: " << e.what() << std::endl;
            // Continue with zeros rather than failing completely
            std::fill(timestep_direct_solar.begin(), timestep_direct_solar.end(), 0.0);
        } catch (...) {
            debugPrint("Debug: Unknown exception during direct solar calculation at time step " + std::to_string(t));
            std::cerr << "Unknown exception during direct solar calculation" << std::endl;
            // Continue with zeros rather than failing completely
            std::fill(timestep_direct_solar.begin(), timestep_direct_solar.end(), 0.0);
        }

        // Calculate Primary reflected solar (if enabled)
        if (include_primary_reflection_ && !primary_is_sun_) {
            debugPrint("Debug: Calculating Primary reflection for time step " + std::to_string(t+1));
            try {
                calculatePrimaryReflectedBatch(
                    face_centers,
                    face_normals,
                    sun_pos,
                    primary_pos,
                    timestep_primary_reflected
                );
                debugPrint("Debug: Primary reflection calculation complete for time step " + std::to_string(t+1));
            } catch (const std::exception& e) {
                debugPrint("Debug: Exception during Primary reflection calculation at time step " + std::to_string(t) + ": " + std::string(e.what()));
                std::cerr << "Exception during Primary reflection calculation: " << e.what() << std::endl;
                // Continue with zeros rather than failing completely
                std::fill(timestep_primary_reflected.begin(), timestep_primary_reflected.end(), 0.0);
            } catch (...) {
                debugPrint("Debug: Unknown exception during Primary reflection calculation at time step " + std::to_string(t));
                std::cerr << "Unknown exception during Primary reflection calculation" << std::endl;
                // Continue with zeros rather than failing completely
                std::fill(timestep_primary_reflected.begin(), timestep_primary_reflected.end(), 0.0);
            }
        } else {
            // Fill with zeros when primary is Sun or reflection is disabled
            std::fill(timestep_primary_reflected.begin(), timestep_primary_reflected.end(), 0.0);
        }

        // Calculate Primary IR heating
        if (!primary_is_sun_) {
            debugPrint("Debug: Calculating Primary IR for time step " + std::to_string(t+1));
            try {
                calculatePrimaryIRBatch(
                    face_centers,
                    face_normals,
                    primary_pos,
                    sun_pos,
                    timestep_primary_ir
                );
                debugPrint("Debug: Primary IR calculation complete for time step " + std::to_string(t+1));
            } catch (const std::exception& e) {
                debugPrint("Debug: Exception during Primary IR calculation at time step " + std::to_string(t) + ": " + std::string(e.what()));
                std::cerr << "Exception during Primary IR calculation at time step " + std::to_string(t)
                        << " with exception: " + std::string(e.what()) << std::endl;
                std::cerr << "Caught exception in calculatePrimaryIRBatch at time step " + std::to_string(t)
                        << ": " + std::string(e.what()) << std::endl;
                // Continue with zeros rather than failing completely
                std::fill(timestep_primary_ir.begin(), timestep_primary_ir.end(), 0.0);
            } catch (...) {
                std::cerr << "Unknown exception during Primary IR calculation at time step " + std::to_string(t) << std::endl;
                // Continue with zeros rather than failing completely
                std::fill(timestep_primary_ir.begin(), timestep_primary_ir.end(), 0.0);
            }
        } else {
            // Fill with zeros when primary is Sun
            std::fill(timestep_primary_ir.begin(), timestep_primary_ir.end(), 0.0);
        }
        
        // Calculate total illumination
        std::vector<double> timestep_total(mesh_faces.size(), 0.0);
        for (size_t i = 0; i < timestep_total.size(); ++i) {
            // Total = Direct + Reflected
            timestep_total[i] = timestep_direct_solar[i] + 
                              (include_primary_reflection_ ? timestep_primary_reflected[i] : 0.0);
        }
        
        // Copy batch results to main storage in face-major order
        // Process in smaller chunks for better cache behavior
        const size_t copy_chunk_size = 4096;
        for (size_t chunk_start = 0; chunk_start < mesh_faces.size(); chunk_start += copy_chunk_size) {
            size_t chunk_end = std::min(chunk_start + copy_chunk_size, mesh_faces.size());
            
            #pragma omp parallel for schedule(static)
            for (size_t f = chunk_start; f < chunk_end; ++f) {
                if (using_chunked_storage_) {
                    storeChunkedValue(illumination_chunks_, f, t, timestep_total[f]);
                    storeChunkedValue(direct_solar_chunks_, f, t, timestep_direct_solar[f]);
                    storeChunkedValue(primary_reflected_chunks_, f, t, timestep_primary_reflected[f]);
                    storeChunkedValue(primary_ir_chunks_, f, t, timestep_primary_ir[f]);
                } else {
                    size_t index = f * time_steps_ + t;
                    if (index < illumination_values_.size()) {  // Safety check
                        illumination_values_[index] = timestep_total[f];  // Store correct total
                        direct_solar_values_[index] = timestep_direct_solar[f];
                        primary_reflected_values_[index] = timestep_primary_reflected[f];
                        primary_ir_values_[index] = timestep_primary_ir[f];
                    }
                }
            }
        }
        
        // Update progress bar
        progressBar.update(t + 1);
    }
    
    // Ensure progress bar is completed
    progressBar.finish();
#ifdef PTM_GPU_OPENCL
    releaseGpuDirectScratch();
#endif
    
    // Restore original thread count if we modified it
    #ifdef _OPENMP
    if ((is_large_mesh || is_very_large_mesh) && original_thread_count > 0) {
        omp_set_num_threads(original_thread_count);
        debugPrint("Debug: Restored original thread count: ", original_thread_count);
    }
    #endif
    
    debugPrint("Debug: Illumination calculation completed successfully");
    return true;
}

std::map<int, std::vector<double>> IlluminationModel::calculateLocationIllumination(
    const std::vector<std::pair<double, double>>& locations,
    const std::string& start_time,
    double duration_days) {
    
    // Initialize SPICE for ephemeris calculations (if not already initialized)
    if (!precomputed_positions_loaded_ && !initialize_spice()) { 
        std::cerr << "Failed to initialize SPICE" << std::endl;
        return {};
    }
    
    // If positions not already loaded, calculate them
    if (sun_positions_.empty() || primary_positions_.empty()) {
        // Initialize time array
        times_.resize(time_steps_);
        time_strings_.resize(time_steps_);
        sun_positions_.resize(time_steps_);
        primary_positions_.resize(time_steps_);

        if (!external_ets_.empty() &&
            static_cast<int>(external_ets_.size()) == time_steps_) {
            for (int t = 0; t < time_steps_; ++t) {
                times_[t] = external_ets_[t];
                char time_str[41];
                et2utc_c(times_[t], "ISOC", 3, sizeof(time_str), time_str);
                time_strings_[t] = std::string(time_str);
                sun_positions_[t] = getSunPosition(times_[t]);
                primary_positions_[t] = getPrimaryPosition(times_[t]);
            }
        } else {
            double start_et = convertTimeToET(start_time);
            double duration_seconds = duration_days * constants::SECONDS_PER_DAY;
            double step_size = duration_seconds / time_steps_;
            for (int t = 0; t < time_steps_; ++t) {
                double et = start_et + t * step_size;
                times_[t] = et;
                char time_str[41];
                et2utc_c(et, "ISOC", 3, sizeof(time_str), time_str);
                time_strings_[t] = std::string(time_str);
                sun_positions_[t] = getSunPosition(times_[t]);
                primary_positions_[t] = getPrimaryPosition(times_[t]);
            }
        }
    }

    // Result container
    std::map<int, std::vector<double>> location_illumination;
    
    // Convert locations to 3D positions and normals
    std::vector<std::array<double, 3>> positions;
    std::vector<std::array<double, 3>> normals;
    
    for (const auto& [lat, lon] : locations) {
        // Convert lat/lon to 3D position on Body's surface
        std::array<double, 3> position = cartesianFromLatLon(lat, lon, constants::BODY_RADIUS);
        positions.push_back(position);
        
        // Normal vector at this position (points outward from center)
        normals.push_back(normalize(position));
    }
    
    // For each time step
    for (int t = 0; t < times_.size(); ++t) {
        const auto& sun_pos = sun_positions_[t];
        const auto& primary_pos = primary_positions_[t];

        // Process all locations for this time step
        for (size_t loc_idx = 0; loc_idx < locations.size(); ++loc_idx) {
            const auto& position = positions[loc_idx];
            const auto& normal = normals[loc_idx];
            
            // Calculate illumination with our advanced model
            double illumination = calculateSolarIlluminationWithFiniteDisk(
                position,
                normal,
                sun_pos,
                primary_pos,
                constants::N_SOLAR_SAMPLES  // Number of solar samples (sqrt(N) should be integer)
            );
            
            // Store result
            if (location_illumination.find(loc_idx) == location_illumination.end()) {
                location_illumination[loc_idx] = std::vector<double>(times_.size(), 0.0);
            }
            
            location_illumination[loc_idx][t] = illumination;
        }
    }
    
    return location_illumination;
}

const std::vector<double>& IlluminationModel::getIllumination() const {
    return illumination_values_;
}

const std::vector<double>& IlluminationModel::getTimes() const {
    return times_;
}

std::vector<std::pair<double, double>> IlluminationModel::getPrimaryIRFluxForFace(int face_idx) const {
    std::vector<std::pair<double, double>> result;
    result.reserve(times_.size());
    
    for (size_t t = 0; t < times_.size(); ++t) {
        double ir_flux;
        if (using_chunked_storage_) {
            ir_flux = getChunkedValue(primary_ir_chunks_, face_idx, t);
        } else {
            size_t index = face_idx * time_steps_ + t;
            ir_flux = (index < primary_ir_values_.size()) ? 
                primary_ir_values_[index] : 0.0;
        }
        result.emplace_back(times_[t], ir_flux);
    }
    
    return result;
}

std::vector<std::array<double, 3>> IlluminationModel::getSunPositions() const {
    return sun_positions_;
}

std::vector<std::array<double, 3>> IlluminationModel::getPrimaryPositions() const {
    return primary_positions_;
}

// Static utility methods
std::array<double, 3> IlluminationModel::cartesianFromLatLon(double lat, double lon, double radius) {
    double lat_rad = lat * constants::DEG_TO_RAD;
    double lon_rad = lon * constants::DEG_TO_RAD;
    
    return {{
        radius * std::cos(lat_rad) * std::cos(lon_rad),
        radius * std::cos(lat_rad) * std::sin(lon_rad),
        radius * std::sin(lat_rad)
    }};
}

std::pair<double, double> IlluminationModel::latLonFromCartesian(double x, double y, double z) {
    double radius = std::sqrt(x*x + y*y + z*z);
    double lat_rad = std::asin(z / radius);
    double lon_rad = std::atan2(y, x);
    
    return {
        lat_rad * constants::RAD_TO_DEG,
        lon_rad * constants::RAD_TO_DEG
    };
}

// The kernel-directory resolution report, filled in by initialize_spice() and
// read back by whoever reports a downstream SPICE failure (see the header).
namespace {
std::string g_spice_kernel_search_report;

// A kernel directory is USABLE by this engine only if it carries the
// leapseconds kernel the engine actually loads. Every entry point hardcodes
// this same relative name (initialize_spice's Keplerian branch,
// camera_simulator.cpp, ptm/paths.py), and without it str2et_c cannot resolve
// an epoch on ANY path -- SPICE or Keplerian.
bool kernelDirIsUsable(const std::string& dir) {
    if (dir.empty()) return false;
    std::error_code ec;
    return std::filesystem::exists(
        std::filesystem::path(dir) / "lsk" / "naif0012.tls", ec);
}
}  // namespace

const std::string& IlluminationModel::spiceKernelSearchReport() {
    return g_spice_kernel_search_report;
}

bool IlluminationModel::initialize_spice(bool verbose) {
    static bool spice_initialized = false;

    // Resolve the kernel directory. The ladder, in order:
    //   1. an explicit setKernelsPath() value  -- library callers, camera CLI
    //   2. $PTM_SPICE_KERNELS                  -- documented override
    //   3. $PTM_DATA_ROOT/kernels              -- the data-root contract
    //   4. compiled-in SPICE_KERNELS_DIR       -- last resort (CMake cache var,
    //                                             default <repo>/data/kernels)
    //
    // Rungs 1 and 2 are EXPLICIT instructions and are taken exactly as given,
    // usable or not: silently demoting one would hide a typo and would undo the
    // env override restored by the generic-body metakernel fix. Rungs 3 and 4 are implicit, so a rung that
    // carries no leapseconds kernel is passed over -- otherwise a build whose
    // compiled-in directory is empty (any fresh worktree or clone: the *.tm
    // files are tracked, lsk/ pck/ spk/ are not) ends the search on a directory
    // that cannot serve any run, and dies screens later in str2et_c with a bare
    // SPICE(NOLEAPSECONDS). If no implicit rung is usable the compiled-in
    // default is still taken, so the diagnostics keep naming it.
    //
    // Never fall back to a developer-machine path (portability audit P0,
    // PORT-02); every rung is recorded and printed on any failure below.
    if (!kernels_path_resolved_) {
        struct Rung {
            std::string source;
            std::string path;
            bool is_explicit;
        };
        std::vector<Rung> rungs;
        if (kernels_path_explicit_ && !kernels_path_.empty()) {
            rungs.push_back({"setKernelsPath()/CLI", kernels_path_, true});
        }
        if (const char* env_kernels = std::getenv("PTM_SPICE_KERNELS")) {
            if (*env_kernels) rungs.push_back({"$PTM_SPICE_KERNELS", env_kernels, true});
        }
        if (const char* env_data_root = std::getenv("PTM_DATA_ROOT")) {
            if (*env_data_root) {
                rungs.push_back({"$PTM_DATA_ROOT/kernels",
                                 (std::filesystem::path(env_data_root) / "kernels")
                                     .lexically_normal().string(),
                                 false});
            }
        }
        rungs.push_back({"compiled-in SPICE_KERNELS_DIR",
                         ptm_thermal::config::SPICE_KERNELS_DIR, false});

        std::string chosen;
        std::string chosen_source;
        for (const Rung& r : rungs) {
            if (r.path.empty()) continue;
            if (r.is_explicit || kernelDirIsUsable(r.path)) {
                chosen = r.path;
                chosen_source = r.source;
                break;
            }
        }
        if (chosen.empty()) {
            // No usable implicit rung: keep the compiled-in default, which is
            // what this resolved to before the ladder gained rung 3.
            chosen = rungs.back().path;
            chosen_source = rungs.back().source;
        }

        std::ostringstream report;
        report << "  SPICE kernel directory resolution (in order):\n";
        for (const Rung& r : rungs) {
            const bool taken = (r.path == chosen && r.source == chosen_source);
            report << "    " << (taken ? "-> " : "   ") << r.source << " = "
                   << (r.path.empty() ? "(empty)" : r.path);
            if (r.is_explicit) {
                report << "  [explicit, taken as given]";
            } else {
                report << (kernelDirIsUsable(r.path)
                               ? "  [has lsk/naif0012.tls]"
                               : "  [no lsk/naif0012.tls]");
            }
            report << "\n";
        }
        report << "    (unlisted rungs are unset. Populate a kernel directory with:"
                  "  python3 scripts/fetch_kernels.py\n"
                  "     -- see INSTALL.md \"SPICE kernel data\" -- or point"
                  " $PTM_SPICE_KERNELS at an existing one.)";
        g_spice_kernel_search_report = report.str();

        kernels_path_ = chosen;
        kernels_path_resolved_ = true;
        // Say which directory the run is using, unconditionally. Which kernels
        // a run read is provenance, not debug output, and the same argument
        // that made "Loaded SPICE meta-kernel:" unconditional applies here.
        std::cout << "SPICE kernel directory: " << kernels_path_
                  << "  (" << chosen_source << ")" << std::endl;
    }
    if (kernels_path_.empty()) {
        std::cerr << "Error: SPICE kernel directory is unresolved (empty).\n"
                  << g_spice_kernel_search_report << std::endl;
        return false;
    }

    // If using Keplerian propagation, skip full SPICE initialization
    // but still load the leapseconds kernel for time conversion
    if (use_keplerian_) {
        if (!spice_initialized) {
            try {
                erract_c("SET", 0, const_cast<char*>("RETURN"));
                errprt_c("SET", 0, const_cast<char*>("NONE"));

                // Load just the leapseconds kernel for str2et_c time conversion
                std::string lsk_path = kernels_path_ + "/lsk/naif0012.tls";
                if (std::filesystem::exists(lsk_path)) {
                    furnsh_c(lsk_path.c_str());
                    if (verbose) {
                        std::cout << "Keplerian mode: loaded leapseconds kernel for time conversion" << std::endl;
                    }
                } else {
                    // No "may use approximation": there is no approximation
                    // path. str2et_c cannot convert the configured start_time
                    // without an LSK and the run dies on it a few screens
                    // later, so say what will happen and name every directory
                    // the ladder looked in.
                    std::cerr << "WARNING: Keplerian mode, but the leapseconds kernel is missing:\n"
                              << "  " << lsk_path << "\n"
                              << "  The absolute epoch cannot be resolved without it; the run will\n"
                              << "  stop at str2et_c with SPICE(NOLEAPSECONDS).\n"
                              << g_spice_kernel_search_report << std::endl;
                }
                spice_initialized = true;
            } catch (const std::exception& e) {
                std::cerr << "SPICE LSK initialization error: " << e.what() << std::endl;
            }
        }
        std::cout << "Using Keplerian orbit propagation for " << target_body_name_ << std::endl;
        return true;
    }

    if (!spice_initialized) {
        try {
            // Reset error handling
            erract_c("SET", 0, const_cast<char*>("RETURN"));
            errprt_c("SET", 0, const_cast<char*>("NONE"));

            std::cout << "Initializing SPICE with meta-kernel" << std::endl;

            // Resolve the meta-kernel path from the configured value.
            //
            // An ABSOLUTE value is used EXACTLY as given; only a RELATIVE value is
            // resolved against a directory. The previous unconditional concatenation
            // (kernels_path_ + "/" + value) turned an absolute path into
            // "<kernel dir>//Users/.../metakernel.tm", which cannot exist -- so every
            // config carrying an absolute generic_body.spice_metakernel (i.e. every
            // EMA asteroid config) missed, and then fell through to the substitution
            // below.
            //
            // A RELATIVE value is tried in a fixed order, and every candidate is
            // named if none of them exists:
            //   1. <kernel dir>/<value>  -- the built-in moon.tm / europa.tm pattern
            //   2. <cwd>/<value>         -- the repo-root-relative pattern used by the
            //                               committed data/horizons_cache body configs
            // The resolved path is echoed on success, so the log always states which
            // file was actually furnsh'd rather than the raw config string.
            const std::filesystem::path meta_kernel_arg(meta_kernel_filename_);
            std::vector<std::string> meta_kernel_candidates;
            if (meta_kernel_arg.is_absolute()) {
                meta_kernel_candidates.push_back(
                    meta_kernel_arg.lexically_normal().string());
            } else {
                meta_kernel_candidates.push_back(
                    (std::filesystem::path(kernels_path_) / meta_kernel_arg)
                        .lexically_normal().string());
                std::error_code cwd_ec;
                const std::filesystem::path cwd = std::filesystem::current_path(cwd_ec);
                if (!cwd_ec) {
                    const std::string from_cwd =
                        (cwd / meta_kernel_arg).lexically_normal().string();
                    if (from_cwd != meta_kernel_candidates.front()) {
                        meta_kernel_candidates.push_back(from_cwd);
                    }
                }
            }

            std::string meta_kernel;
            for (const std::string& candidate : meta_kernel_candidates) {
                if (std::filesystem::exists(candidate)) {
                    meta_kernel = candidate;
                    break;
                }
            }

            // A Europa/Galilean metakernel (europa.tm) references jup365.bsp,
            // which the default Moon kernel fetch omits. Point the user at the
            // fetch set that actually includes it, so the bare command in the
            // hint does not leave them failing on the same missing kernel.
            const bool galilean_metakernel =
                (meta_kernel_filename_.find("europa") != std::string::npos);
            const char* fetch_bodies_flag = galilean_metakernel ? " --bodies europa" : "";

            if (meta_kernel.empty()) {
                std::cerr << "Error: SPICE meta-kernel not found for target '"
                          << target_body_name_ << "'.\n"
                          << "  Configured value: '" << meta_kernel_filename_ << "' ("
                          << (meta_kernel_arg.is_absolute() ? "absolute, used as given"
                                                            : "relative, resolved below")
                          << ")\n"
                          << "  Paths tried:\n";
                for (const std::string& candidate : meta_kernel_candidates) {
                    std::cerr << "    " << candidate << "\n";
                }
                std::cerr << "  Kernel directory in use: " << kernels_path_ << "\n"
                          << g_spice_kernel_search_report << "\n"
                          << "  Fetch kernels + metakernels with:\n"
                          << "  python3 scripts/fetch_kernels.py" << fetch_bodies_flag << "\n"
                          << "  (see INSTALL.md \"SPICE kernel data\"), or correct\n"
                          << "  generic_body.spice_metakernel in the configuration."
                          << std::endl;
                // No substitution. This used to fall back to europa.tm, which for
                // any non-Europa body meant proceeding with EUROPA's ephemeris and
                // then silently dropping to the Keplerian fallback -- a completed
                // rc=0 run with the wrong physics, off by up to 52 K per face on a
                // measured Chimaera case. A metakernel that was
                // explicitly configured and cannot be found is fatal.
                return false;
            }

            furnsh_c(meta_kernel.c_str());

            // Fail loud if furnsh could not load the metakernel or any kernel it
            // references. Under erract=RETURN a missing file (e.g. europa.tm's
            // jup365.bsp, which the default Moon kernel fetch omits) does NOT throw:
            // it latches a SPICE error and leaves subsequent str2et_c/spkpos_c as
            // silent no-ops, producing a garbage epoch. Do not cache a failed init
            // (leave spice_initialized false) and return false so the caller aborts
            // instead of running with an uninitialized epoch.
            if (failed_c()) {
                SpiceChar short_msg[81] = {0};
                SpiceChar long_msg[1841] = {0};
                getmsg_c("SHORT", 81, short_msg);
                getmsg_c("LONG", 1841, long_msg);
                reset_c();
                std::cerr << "Error: SPICE furnsh_c failed while loading metakernel '"
                          << meta_kernel << "': " << short_msg << "\n"
                          << "  " << long_msg << "\n"
                          << "  A referenced kernel is missing or unresolved. Populate the kernel\n"
                          << "  directory with:  python3 scripts/fetch_kernels.py" << fetch_bodies_flag << "\n"
                          << "  (see INSTALL.md, section \"SPICE kernel data\")." << std::endl;
                return false;
            }

            // Always state which file was furnsh'd, resolved, not as configured:
            // "europa.tm" and a per-body absolute path look identical in a config
            // dump, and only the resolved path distinguishes them.
            std::cout << "Loaded SPICE meta-kernel: " << meta_kernel << std::endl;

            // Only print detailed messages if verbose mode is enabled
            if (verbose) {
                std::cout << "Set planetary body to " << target_body_name_
                        << " with primary " << primary_body_name_
                        << " using meta-kernel " << meta_kernel_filename_ << std::endl;
            }
            // Only run diagnostic checks if verbose mode is enabled
            if (verbose) {
                debugSpice();
            }

            spice_initialized = true;
            return true;
        } catch (const std::exception& e) {
            std::cerr << "SPICE initialization error: " << e.what() << std::endl;
            return false;
        }
    }
    return true;
}

double IlluminationModel::convertTimeToET(const std::string& time_str) {
    // Convert time string to SPICE ephemeris time
    double et;
    str2et_c(time_str.c_str(), &et);
    return et;
}

namespace {
// Seconds from the SPIN epoch, for the body-fixed rotation.
//
// The Keplerian branches used to rotate the body by the seconds from the
// ORBIT epoch. That was invisible only because both epochs were pinned to
// J2000 (neither generic_body key was wired); with orbit.epoch honored it
// would have shifted the rotational phase by omega * (orbit epoch - J2000).
//
// The expression is deliberately the propagator's own
// (KeplerianPropagator::etToSecondsFromEpoch: JD round trip, then scale), so
// that when spin.epoch_jd == orbit.epoch_jd -- every config written before
// this change -- the angle is BIT-identical to what it was.
inline double secondsFromSpinEpoch(double et, const orbital::SpinState& spin) {
    const double jd = 2451545.0 + et / 86400.0;
    return (jd - spin.epoch_jd) * 86400.0;
}
}  // namespace

std::array<double, 3> IlluminationModel::getSunPosition(double et) {
    if (use_keplerian_ && keplerian_propagator_ && body_fixed_frame_) {
        // Keplerian mode: compute body position from orbital elements (time
        // from the ORBIT epoch), then rotate into the body-fixed frame (time
        // from the SPIN epoch).
        double t_sec = keplerian_propagator_->etToSecondsFromEpoch(et);
        auto body_pos = keplerian_propagator_->getPosition(t_sec);
        return body_fixed_frame_->getSunInBodyFixed(
            secondsFromSpinEpoch(et, body_fixed_frame_->spinState()), body_pos);
    }

    // SPICE mode
    double position[3];
    double lt;

    ephemeris_report_.spice_mode = true;
    ephemeris_report_.sun_queries++;

    // Use the configurable target body and frame
    spkpos_c("SUN", et, target_body_frame_.c_str(), "LT+S",
             target_body_name_.c_str(), position, &lt);

    // Check if SPICE failed (e.g. SPK data doesn't cover this epoch).
    // Fall back to Keplerian propagation for out-of-range times.
    if (failed_c()) {
        reset_c();
        // reset_c() clears the SPICE error and emits nothing,
        // so before this counter existed a substituted epoch left no trace
        // anywhere. Count it and remember the span; reportEphemerisFallback()
        // prints the one summary line at end of run. Deliberately NOT a
        // per-epoch message: a fully-uncovered run would print one line per
        // timestep and be scrolled past exactly like the noise it would be.
        ephemeris_report_.fallback_et_min =
            std::min(ephemeris_report_.fallback_et_min, et);
        ephemeris_report_.fallback_et_max =
            std::max(ephemeris_report_.fallback_et_max, et);
        ephemeris_report_.sun_fallbacks++;
        if (keplerian_propagator_ && body_fixed_frame_) {
            double t_sec = keplerian_propagator_->etToSecondsFromEpoch(et);
            auto body_pos = keplerian_propagator_->getPosition(t_sec);
            return body_fixed_frame_->getSunInBodyFixed(
                secondsFromSpinEpoch(et, body_fixed_frame_->spinState()), body_pos);
        }
        return {{0.0, 0.0, 0.0}};
    }

    // For generic SPICE bodies (HORIZONS SPK), we get the Sun position in
    // ECLIPJ2000 (inertial) and must rotate to body-fixed using the spin state.
    // Built-in bodies use IAU body-fixed frames directly from SPICE.
    if (body_fixed_frame_ && !use_keplerian_) {
        // spkpos_c returns Sun relative to body in ECLIPJ2000.
        // getSunInBodyFixed expects body position relative to Sun in ecliptic J2000.
        // body_pos_ecliptic = -(Sun relative to body) = body relative to Sun.
        std::array<double, 3> body_pos = {{-position[0], -position[1], -position[2]}};

        // Convert SPICE et to seconds from spin epoch
        double spin_epoch_et = (body_fixed_frame_->spinState().epoch_jd - 2451545.0) * 86400.0;
        double t_sec = et - spin_epoch_et;

        return body_fixed_frame_->getSunInBodyFixed(t_sec, body_pos);
    }

    return {{position[0], position[1], position[2]}};
}

// ---------------------------------------------------------------------------
// Ephemeris provenance
// ---------------------------------------------------------------------------

namespace {

// ET -> "YYYY-MM-DDTHH:MM:SS" for a human-readable coverage line. Whole
// seconds: this is a diagnostic span, not an epoch grid.
std::string etToUtcString(double et) {
    char buf[64];
    et2utc_c(et, "ISOC", 0, static_cast<SpiceInt>(sizeof(buf)), buf);
    if (failed_c()) {
        reset_c();
        std::ostringstream os;
        os << "ET " << std::fixed << std::setprecision(1) << et;
        return os.str();
    }
    return std::string(buf);
}

// Name a SPICE call that failed, clear the latched error, and say what the
// caller lost by it. The caller has already tested failed_c(), so unlike
// IlluminationModel::checkSpiceError this does not re-test -- and unlike it,
// the "what is missing because of this" half is the load-bearing part.
void reportSpiceError(const char* what, const char* which) {
    SpiceChar short_msg[81] = {0};
    getmsg_c("SHORT", sizeof(short_msg), short_msg);
    reset_c();
    std::cerr << "[ephemeris] WARNING: " << what << " failed for " << which
              << " (" << short_msg << "). Its contribution to the coverage"
                 " reported below is MISSING." << std::endl;
}

}  // namespace

bool IlluminationModel::checkSpkCoverage(double et_start, double et_end, bool strict) {
    // A configured-Keplerian run has no SPK and nothing to check. Say nothing:
    // it did not ask for SPICE, so there is no substitution to disclose.
    if (use_keplerian_) {
        return true;
    }

    ephemeris_report_.spice_mode    = true;
    ephemeris_report_.have_window   = true;
    ephemeris_report_.window_et_min = std::min(et_start, et_end);
    ephemeris_report_.window_et_max = std::max(et_start, et_end);

    // Resolve the target to a NAIF integer code. bods2c_c accepts both a name
    // ("MOON") and an integer string ("20000269"), which is what the generic
    // body path stores in target_body_name_.
    SpiceInt    body_id = 0;
    SpiceBoolean found  = SPICEFALSE;
    bods2c_c(target_body_name_.c_str(), &body_id, &found);
    if (failed_c()) { reset_c(); found = SPICEFALSE; }
    if (!found) {
        // NOT a pass. `coverage_checked` stays false so provenance.txt records
        // "unresolved" rather than a measured verdict, and `strict` is honored
        // here as everywhere else -- this branch is REACHABLE on exactly the
        // configs the check exists for. setGenericBody() only substitutes the
        // NAIF ID into target_body_name_ when generic_body.naif_id is set, and
        // that key is optional and empty by default, so a small-body SPICE
        // config without it keeps a human-readable name that SPICE cannot
        // resolve -- then spkpos_c fails at every epoch and the whole run is
        // Keplerian. Returning true here would have made strict mode degrade
        // to permissive on precisely the Justitia SPK coverage scenario.
        std::cerr << "\n[ephemeris] WARNING: cannot resolve '" << target_body_name_
                  << "' to a NAIF body code, so the SPK coverage of this run's window"
                     " could not be checked.\n"
                     "  For a generic body this usually means generic_body.naif_id is"
                     " unset: SPICE does not\n"
                     "  recognize human-readable small-body names from an SPK. Every"
                     " epoch would then be\n"
                     "  served silently by the Keplerian fallback;"
                     " the end-of-run fallback\n"
                     "  summary is the only remaining detector."
                  << std::endl;
        if (strict) {
            std::cerr << "[ephemeris] FATAL: simulation.spice_coverage_strict is set,"
                         " and coverage could not be checked at all.\n"
                         "  Refusing rather than proceeding unverified. Set"
                         " generic_body.naif_id, or clear the strict flag."
                      << std::endl;
            return false;
        }
        return true;
    }

    ephemeris_report_.coverage_checked = true;

    // Union the coverage of every loaded SPK for this body. spkcov_c ADDS to
    // the window, so one cell accumulates across kernels -- which is what a
    // metakernel naming several SPKs needs. 10,000 intervals of headroom: a
    // planetary or small-body SPK normally has one, and overflowing the cell
    // signals SPICE(WINDOWEXCESS) rather than truncating, which the loop below
    // reports instead of swallowing.
    SPICEDOUBLE_CELL(cover, 20000);
    SPICEDOUBLE_CELL(one, 20000);      // one kernel's coverage, reused per kernel
    scard_c(0, &cover);

    SpiceInt spk_count = 0;
    ktotal_c("SPK", &spk_count);
    if (failed_c()) { reset_c(); spk_count = 0; }

    // A kernel this loop cannot read is a HOLE in the coverage it reports, and
    // a coverage check with an unreported hole is worse than none: it would
    // bless a window the SPK does not actually span. Name every skip.
    int kernels_with_body = 0, kernels_unreadable = 0;

    for (SpiceInt i = 0; i < spk_count; ++i) {
        char file[1024], filtyp[64], srcfil[1024];
        SpiceInt handle = 0;
        SpiceBoolean kfound = SPICEFALSE;
        kdata_c(i, "SPK", sizeof(file), sizeof(filtyp), sizeof(srcfil),
                file, filtyp, srcfil, &handle, &kfound);
        if (failed_c()) {
            reportSpiceError("kdata_c", "an SPK slot in the kernel pool");
            ++kernels_unreadable;
            continue;
        }
        if (!kfound) continue;

        // Whether THIS kernel carries the body is asked of a scratch cell, not
        // inferred from the union's interval count: spkcov_c UNIONS into the
        // cell it is given, so a second kernel overlapping the first adds no
        // interval (and a kernel bridging two intervals removes one). Counting
        // `wncard_c` growth reported "1 of 4" for a metakernel naming four
        // overlapping SPKs -- which is the case the union exists to handle.
        //
        // Two spkcov_c calls rather than a third cell plus wnunid_c/copy_c:
        // the accumulation is what spkcov_c already does, and reading a loaded
        // kernel's DAF summary records twice is far cheaper than 160 KiB of
        // stack and four more failure branches.
        scard_c(0, &one);
        spkcov_c(file, body_id, &one);
        if (failed_c()) {
            reportSpiceError("spkcov_c", file);
            ++kernels_unreadable;
            continue;
        }
        if (wncard_c(&one) > 0) {
            ++kernels_with_body;
            spkcov_c(file, body_id, &cover);   // union into the accumulator
            if (failed_c()) {
                reportSpiceError("spkcov_c (accumulate)", file);
                ++kernels_unreadable;
                continue;
            }
        }
    }
    if (kernels_unreadable > 0) {
        std::cerr << "[ephemeris] WARNING: " << kernels_unreadable << " of "
                  << spk_count << " loaded SPK kernel(s) could not be read for"
                     " coverage. Treat the verdict below as a LOWER BOUND on"
                     " coverage, not a measurement." << std::endl;
    }

    const SpiceInt n_intervals = wncard_c(&cover);
    if (n_intervals <= 0) {
        std::cerr << "\n[ephemeris] WARNING: none of the " << spk_count
                  << " loaded SPK kernel(s) covers NAIF body " << body_id
                  << " ('" << target_body_name_ << "') at ANY epoch.\n"
                     "  Run window (equilibration included): "
                  << etToUtcString(ephemeris_report_.window_et_min) << " .. "
                  << etToUtcString(ephemeris_report_.window_et_max) << "\n"
                     "  Every epoch of this run will be served by the Keplerian"
                     " fallback,\n"
                     "  which is NOT the ephemeris precision"
                     " `ephemeris_source: spice` advertises."
                  << std::endl;
        ephemeris_report_.window_covered = false;
        if (strict) {
            std::cerr << "[ephemeris] FATAL: simulation.spice_coverage_strict is set."
                         " Refusing to run on the fallback." << std::endl;
            return false;
        }
        return true;
    }

    // erract is RETURN, so a latched SPICE error turns every LATER call into a
    // no-op -- including the first getSunPosition, which would then take the
    // fallback branch spuriously and mis-seed the counter. Clear it here and
    // report the verdict as unmeasured rather than as a measurement.
    auto unverified = [&](const char* what) {
        reportSpiceError(what, "the accumulated coverage window");
        std::cerr << "[ephemeris] WARNING: this run's window was NOT verified"
                     " against the SPK coverage." << std::endl;
        ephemeris_report_.coverage_checked = false;
        return !strict;
    };

    double cov_lo = 0.0, cov_hi = 0.0, scratch = 0.0;
    wnfetd_c(&cover, 0, &cov_lo, &scratch);
    wnfetd_c(&cover, n_intervals - 1, &scratch, &cov_hi);
    if (failed_c()) return unverified("wnfetd_c");
    ephemeris_report_.have_coverage   = true;
    ephemeris_report_.coverage_et_min = cov_lo;
    ephemeris_report_.coverage_et_max = cov_hi;

    const SpiceBoolean covered = wnincd_c(ephemeris_report_.window_et_min,
                                          ephemeris_report_.window_et_max, &cover);
    if (failed_c()) return unverified("wnincd_c");
    ephemeris_report_.window_covered = (covered == SPICETRUE);

    if (ephemeris_report_.window_covered) {
        std::cout << "[ephemeris] SPK coverage for " << target_body_name_
                  << " (NAIF " << body_id << ", " << kernels_with_body
                  << " kernel(s), " << n_intervals << " interval(s)): "
                  << etToUtcString(cov_lo) << " .. " << etToUtcString(cov_hi)
                  << " -- contains the run window "
                  << etToUtcString(ephemeris_report_.window_et_min) << " .. "
                  << etToUtcString(ephemeris_report_.window_et_max) << "."
                  << std::endl;
        return true;
    }

    // Not covered. Same line in both polarities, so the strict and the
    // permissive run report the identical fact and differ only in the verdict.
    std::ostringstream msg;
    msg << "\n[ephemeris] SPK COVERAGE DOES NOT SPAN THE RUN WINDOW for "
        << target_body_name_ << " (NAIF " << body_id << ").\n"
           "  SPK coverage: " << etToUtcString(cov_lo) << " .. " << etToUtcString(cov_hi)
        << "  (" << n_intervals << " interval(s) from " << kernels_with_body
        << " of " << spk_count << " loaded SPK kernel(s))\n"
           "  Run window:   " << etToUtcString(ephemeris_report_.window_et_min)
        << " .. " << etToUtcString(ephemeris_report_.window_et_max)
        << "  (equilibration spin-up included -- it integrates BEFORE start_time)\n";
    // With more than one interval the span above is the HULL, not the covered
    // set, so the window can sit inside the printed span and still fall in a
    // gap. A reader who sees a coverage line that visibly brackets the run
    // window under a banner saying it does not span it will read a false
    // positive and clear the flag. List the intervals rather than leave it
    // inferable.
    if (n_intervals > 1) {
        msg << "  The span above is the HULL of " << n_intervals
            << " intervals, NOT one continuous span.\n";
        const SpiceInt to_list = (n_intervals < 8) ? n_intervals : 8;
        for (SpiceInt k = 0; k < to_list; ++k) {
            double lo = 0.0, hi = 0.0;
            wnfetd_c(&cover, k, &lo, &hi);
            if (failed_c()) { reset_c(); break; }
            msg << "    covered: " << etToUtcString(lo) << " .. "
                << etToUtcString(hi) << "\n";
        }
        if (to_list < n_intervals) {
            msg << "    ... and " << (n_intervals - to_list) << " more interval(s)\n";
        }
    }
    msg << "  Epochs outside the coverage are served by the Keplerian fallback"
           ",\n"
           "  which is a two-body approximation, not the SPK's precision. The"
           " end-of-run summary\n"
           "  reports how many epochs it actually served.";

    if (strict) {
        std::cerr << msg.str() << "\n"
                  << "[ephemeris] FATAL: simulation.spice_coverage_strict is set."
                     " Refusing rather than substituting.\n"
                     "  Fetch a kernel spanning the window, or move start_time /"
                     " shorten equilibration_orbits,\n"
                     "  or clear simulation.spice_coverage_strict to accept the"
                     " fallback deliberately."
                  << std::endl;
        return false;
    }
    std::cerr << msg.str() << "\n"
              << "[ephemeris] WARNING only. Set simulation.spice_coverage_strict:"
                 " true (or PTM_SPICE_COVERAGE_STRICT=1) to make this fatal."
              << std::endl;
    return true;
}

void IlluminationModel::reportEphemerisFallback() const {
    // Nothing was substituted on a configured-Keplerian run, and nothing was
    // asked of SPICE: silence is honest there.
    if (!ephemeris_report_.spice_mode || ephemeris_report_.sun_queries == 0) {
        return;
    }

    const long long n = ephemeris_report_.sun_fallbacks;
    const long long m = ephemeris_report_.sun_queries;

    if (n == 0) {
        std::cout << "[ephemeris] Keplerian fallback: 0 of " << m
                  << " Sun-position epochs (SPK served the whole run)." << std::endl;
        return;
    }

    std::ostream& os = std::cerr;
    os << "\n[ephemeris] WARNING: " << n << " of " << m
       << " Sun-position epochs were served by the KEPLERIAN FALLBACK, not the SPK";
    if (ephemeris_report_.sun_fallbacks > 0) {
        os << "\n  Substituted epochs span "
           << etToUtcString(ephemeris_report_.fallback_et_min) << " .. "
           << etToUtcString(ephemeris_report_.fallback_et_max);
    }
    if (ephemeris_report_.have_coverage) {
        os << "\n  SPK coverage " << etToUtcString(ephemeris_report_.coverage_et_min)
           << " .. " << etToUtcString(ephemeris_report_.coverage_et_max);
    }
    if (ephemeris_report_.have_window) {
        os << "\n  Run window  " << etToUtcString(ephemeris_report_.window_et_min)
           << " .. " << etToUtcString(ephemeris_report_.window_et_max);
    }
    if (!keplerian_propagator_ || !body_fixed_frame_) {
        os << "\n  ...and there is no Keplerian propagator on this body, so those"
              " epochs received a ZERO Sun vector.";
    }
    os << "\n  This run's ephemeris is NOT purely `spice`. ."
       << std::endl;
}

std::string IlluminationModel::gpuIlluminationProvenanceBlock() const {
    if (!gpu_illum_requested_) return "";
    std::ostringstream o;
    o << "illumination_gpu_requested=true\n"
      << "illumination_gpu_direct_passes=" << gpu_direct_passes_on_gpu_ << " of "
      << gpu_direct_passes_seen_ << " on the GPU\n"
      << "illumination_gpu_fallback_pass="
      << (gpu_fallback_pass_ < 0 ? std::string("none") : std::to_string(gpu_fallback_pass_))
      << (gpu_fallback_pass_ < 0 ? "" : " (0-based direct-solar pass; it and every later pass ran on the CPU)")
      << "\n";
    if (gpu_fallback_pass_ >= 0) o << "illumination_gpu_fallback_reason=" << gpu_fallback_reason_ << "\n";
    o << "illumination_gpu_call_fallbacks=" << gpu_call_fallbacks_ << "\n";
    return o.str();
}

std::string IlluminationModel::ephemerisProvenanceBlock() const {
    std::ostringstream os;
    const auto& r = ephemeris_report_;

    os << "ephemeris_mode=" << (r.spice_mode ? "spice" : "keplerian") << '\n';
    if (!r.spice_mode) {
        // Configured Keplerian: no SPK, no substitution, and saying so is the
        // point -- an absent key would read as "not recorded".
        os << "ephemeris_keplerian_fallback_epochs=0 of 0 (not applicable:"
              " configured Keplerian)\n";
        return os.str();
    }

    os << "ephemeris_target=" << target_body_name_ << '\n';
    os << "ephemeris_sun_epochs=" << r.sun_queries << '\n';
    os << "ephemeris_keplerian_fallback_epochs=" << r.sun_fallbacks << '\n';
    os << "ephemeris_keplerian_fallback_fraction="
       << (r.sun_queries > 0
               ? static_cast<double>(r.sun_fallbacks) / static_cast<double>(r.sun_queries)
               : 0.0)
       << '\n';
    if (r.sun_fallbacks > 0) {
        os << "ephemeris_keplerian_fallback_span="
           << etToUtcString(r.fallback_et_min) << " .. "
           << etToUtcString(r.fallback_et_max) << '\n';
    }
    os << "ephemeris_spk_coverage_checked=" << (r.coverage_checked ? "true" : "false") << '\n';
    if (r.have_coverage) {
        os << "ephemeris_spk_coverage=" << etToUtcString(r.coverage_et_min) << " .. "
           << etToUtcString(r.coverage_et_max) << '\n';
    } else if (r.coverage_checked) {
        os << "ephemeris_spk_coverage=none (no loaded SPK covers this body)\n";
    } else {
        // "Not measured" and "measured as absent" are different facts, and a
        // provenance file that conflates them is the per-epoch Keplerian fallback failure mode in a
        // new place. `window_within_coverage` is omitted below for the same
        // reason: false would read as a measurement.
        os << "ephemeris_spk_coverage=not measured (see the [ephemeris] warning"
              " in this run's log)\n";
    }
    if (r.have_window) {
        os << "ephemeris_run_window=" << etToUtcString(r.window_et_min) << " .. "
           << etToUtcString(r.window_et_max) << '\n';
    }
    if (r.coverage_checked) {
        os << "ephemeris_window_within_coverage=" << (r.window_covered ? "true" : "false") << '\n';
    }
    return os.str();
}

std::array<double, 3> IlluminationModel::getPrimaryPosition(double et) {
    // For heliocentric bodies without a primary, return zero vector
    if (!has_primary_body_ || use_keplerian_) {
        return {{0.0, 0.0, 0.0}};
    }

    // SPICE mode
    double position[3];
    double lt;

    // Use the configurable primary and target bodies
    spkpos_c(primary_body_name_.c_str(), et, target_body_frame_.c_str(), "LT+S",
             target_body_name_.c_str(), position, &lt);
    checkSpiceError("getPrimaryPosition");

    return {{position[0], position[1], position[2]}};
}

// Helper method for SPICE in IlluminationModel class
void IlluminationModel::checkSpiceError(const std::string& operation) {
    if (failed_c()) {
        SpiceChar short_msg[81];
        SpiceChar long_msg[241];
        
        getmsg_c("SHORT", 80, short_msg);
        getmsg_c("LONG", 240, long_msg);
        
        std::cerr << "SPICE error in " << operation << ": " << short_msg << std::endl;
        std::cerr << long_msg << std::endl;
        
        // Clear the error state
        reset_c();
    }
}

bool IlluminationModel::debugSpice() {
    std::cout << "==== SPICE Debug Information ====" << std::endl;
    
    // Test body ID lookups
    SpiceInt sunID, europaID, jupiterID;
    SpiceBoolean found;
    
    // Try all possible name formats
    bodn2c_c("SUN", &sunID, &found);
    std::cout << "Body lookup 'SUN': " << (found ? "Found (ID: " + std::to_string(sunID) + ")" : "Not found") << std::endl;
    
    bodn2c_c("10", &sunID, &found);
    std::cout << "Body lookup '10': " << (found ? "Found (ID: " + std::to_string(sunID) + ")" : "Not found") << std::endl;
    
    bodn2c_c("EUROPA", &europaID, &found);
    std::cout << "Body lookup 'EUROPA': " << (found ? "Found (ID: " + std::to_string(europaID) + ")" : "Not found") << std::endl;
    
    bodn2c_c("502", &europaID, &found);
    std::cout << "Body lookup '502': " << (found ? "Found (ID: " + std::to_string(europaID) + ")" : "Not found") << std::endl;
    
    // Test frame lookups
    SpiceInt j2000ID, iauEuropaID;
    
    namfrm_c("J2000", &j2000ID);
    std::cout << "Frame lookup 'J2000': " << (j2000ID != 0 ? "Found (ID: " + std::to_string(j2000ID) + ")" : "Not found") << std::endl;
    
    namfrm_c("IAU_EUROPA", &iauEuropaID);
    std::cout << "Frame lookup 'IAU_EUROPA': " << (iauEuropaID != 0 ? "Found (ID: " + std::to_string(iauEuropaID) + ")" : "Not found") << std::endl;
    
    std::cout << "==== End Debug Information ====" << std::endl;
    return true;
}

bool IlluminationModel::loadPositionsFromFile(const std::string& filename) {
    std::ifstream file(filename);
    if (!file) {
        std::cerr << "Error: Unable to open positions file " << filename << std::endl;
        return false;
    }
    
    std::string line;
    int line_number = 0;
    
    // Skip header lines that start with #
    while (std::getline(file, line)) {
        line_number++;
        if (!line.empty() && line[0] != '#') {
            break;
        }
    }
    
    // Reset file position
    file.clear();
    file.seekg(0);
    
    // Skip header lines again
    for (int i = 0; i < line_number - 1; i++) {
        std::getline(file, line);
    }
    
    // Parse data
    int expected_time_steps = time_steps_;
    sun_positions_.clear();
    primary_positions_.clear();
    times_.clear();
    
    int time_index;
    double et, sun_x, sun_y, sun_z, primary_x, primary_y, primary_z;
    char comma;

    while (file >> time_index >> comma >> et >> comma >> sun_x >> comma >> sun_y >> comma >>
           sun_z >> comma >> primary_x >> comma >> primary_y >> comma >> primary_z) {

        times_.push_back(et);
        sun_positions_.push_back({{sun_x, sun_y, sun_z}});
        primary_positions_.push_back({{primary_x, primary_y, primary_z}});
    }
    
    if (sun_positions_.size() != expected_time_steps) {
        std::cerr << "Warning: Expected " << expected_time_steps << " time steps, but loaded " 
                  << sun_positions_.size() << std::endl;
    }
    
    // Convert ephemeris times to strings
    time_strings_.resize(times_.size());
    for (size_t i = 0; i < times_.size(); i++) {
        // Format time as ISO string (simplified approach)
        std::stringstream ss;
        ss << "Time " << i;
        time_strings_[i] = ss.str();
    }
    
    precomputed_positions_loaded_ = true;
    std::cout << "Loaded " << sun_positions_.size() << " positions from file." << std::endl;
    return true;
}

double IlluminationModel::dotProduct(const std::array<double, 3>& v1, const std::array<double, 3>& v2) const {
    return v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
}

std::array<double, 3> IlluminationModel::normalize(const std::array<double, 3>& v) const {
    double length = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    
    if (length < constants::EPSILON) {
        return {{0.0, 0.0, 0.0}}; // Return zero vector if the input is too short
    }
    
    return {{
        v[0] / length,
        v[1] / length,
        v[2] / length
    }};
}

std::array<double, 3> IlluminationModel::calculateFaceNormal(
    const std::array<double, 3>& v1,
    const std::array<double, 3>& v2,
    const std::array<double, 3>& v3) {
    
    // Calculate two edges of the triangle
    std::array<double, 3> edge1 = {{
        v2[0] - v1[0],
        v2[1] - v1[1],
        v2[2] - v1[2]
    }};
    
    std::array<double, 3> edge2 = {{
        v3[0] - v1[0],
        v3[1] - v1[1],
        v3[2] - v1[2]
    }};
    
    // Calculate cross product of edges
    std::array<double, 3> normal = {{
        edge1[1] * edge2[2] - edge1[2] * edge2[1],
        edge1[2] * edge2[0] - edge1[0] * edge2[2],
        edge1[0] * edge2[1] - edge1[1] * edge2[0]
    }};
    
    // Normalize the resulting vector
    return normalize(normal);
}

double IlluminationModel::calculateShadowFlux(
    const std::array<double, 3>& face_center,
    const std::array<double, 3>& face_normal,
    const std::array<double, 3>& sun_position) const {
    
    // Calculate sun direction and distance
    std::array<double, 3> sun_rel = {
        sun_position[0] - face_center[0],
        sun_position[1] - face_center[1],
        sun_position[2] - face_center[2]
    };
    
    double sun_dist = vectorLength(sun_rel);
    
    if (sun_dist < constants::EPSILON) {
        return 0.0;
    }
    
    std::array<double, 3> sun_dir = {
        sun_rel[0] / sun_dist,
        sun_rel[1] / sun_dist,
        sun_rel[2] / sun_dist
    };
    
    // Calculate solar elevation angle (angle from horizontal plane)
    // For a spherical body, the local "up" is the normalized face center
    std::array<double, 3> up_dir = face_center;
    double body_radius = vectorLength(up_dir);
    if (body_radius > constants::EPSILON) {
        up_dir[0] /= body_radius;
        up_dir[1] /= body_radius;
        up_dir[2] /= body_radius;
    }
    
    // Solar elevation is the angle between sun direction and horizontal plane
    // sin(elevation) = dot product of sun direction with local up
    double sin_elevation = dotProduct(sun_dir, up_dir);
    
    // If sun is below local horizon, no shadow flux
    if (sin_elevation <= 0.0) {
        return 0.0;
    }
    
    // Calculate the f parameter based on crater geometry
    // From the paper: f = 1/(1 + D²/4) where D is diameter/depth ratio
    double D = crater_diameter_depth_ratio_;
    double f = 1.0 / (1.0 + D * D / 4.0);
    
    // Calculate solar flux at body distance
    double sun_dist_au = sun_dist / constants::KM_PER_AU;
    double solar_flux = constants::SOLAR_CONSTANT / (sun_dist_au * sun_dist_au);
    
    // Use the body's albedo and emissivity
    double A = body_albedo_;
    double e = body_emissivity_;
    
    double shadow_flux = 0.0;
    
    if (D > 10.0) {
        // Use simplified equation (10) for large D (shallow craters)
        // σT⁴ = F₀ sin(e₀) * (1-A)/(D²/4) * [1 + A(1-f)/e]
        double D2_4 = D * D / 4.0;
        double term1 = (1.0 - A) / D2_4;
        double term2 = 1.0 + A * (1.0 - f) / e;
        shadow_flux = solar_flux * sin_elevation * term1 * term2;
    } else {
        // Use full equation (8) for more accurate calculation
        double Af = A * f;
        double denominator_solar = 1.0 - Af;
        
        // Solar scattering term
        double solar_term = solar_flux * sin_elevation * (1.0 - A) * f / denominator_solar;
        
        // Multiple scattering enhancement
        double scattering_enhancement = 1.0 + Af / denominator_solar;
        
        // For the thermal term, we'd need wall temperatures
        // For now, we'll use a simplified approach
        double ir_contribution = 0.0;
        
        shadow_flux = solar_term * scattering_enhancement + ir_contribution;
    }
    
    return std::max(0.0, shadow_flux);
}


// Implementation of the finite solar disk model with shadow flux
double IlluminationModel::calculateSolarIlluminationWithFiniteDisk(
    const std::array<double, 3>& face_center,
    const std::array<double, 3>& face_normal,
    const std::array<double, 3>& sun_position,        // SPICE in km
    const std::array<double, 3>& primary_position,    // SPICE in km
    int num_samples,
    int src_face)                                     // rise-epsilon P1: source core-face id (-1 = no self-skip)
{
    if (solar_disk_scheme_ != SolarDiskScheme::Legacy) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::cerr << "[solar-disk] WARNING: the single-face direct-solar path (location series, "
                         "non-batch illumination) implements the legacy rule only; solar_disk_scheme = "
                      << solarDiskSchemeName(solar_disk_scheme_)
                      << " applies to the batch (mesh) path. Values from this path use the legacy rule."
                      << std::endl;
    }
    // Shadow-ray rise-epsilon P1: topological self-skip is active only with a valid mesh source face id (the lat/lon
    // point path passes -1). Default OFF -> byte-identical. Rise-epsilon is the independent
    // rise-based discriminator (takes precedence when both are set). Either starts the ray AT the face.
    const bool selfskip = use_topo_selfskip_ && src_face >= 0;
    const bool riseeps  = use_rise_eps_ && src_face >= 0;
    const bool at_face  = selfskip || riseeps;
    // Convert SPICE positions to meters for geometric tests
    const std::array<double,3> sun_pos_m     = kmToMeters(sun_position);
    // the eclipse sphere must live in MESH-NATIVE units (km for global
    // icosphere meshes, m for DEM/site meshes) -- center AND radius together.
    const double km_to_native = kmToNativeScale(face_center);
    const std::array<double,3> primary_pos_n = {
        primary_position[0] * km_to_native,
        primary_position[1] * km_to_native,
        primary_position[2] * km_to_native
    };
    const double primary_radius_n = primary_radius_ * km_to_native;

    // Geometry in meters: vector from face to Sun (meters)
    std::array<double, 3> sun_rel_m = {
        sun_pos_m[0] - face_center[0],
        sun_pos_m[1] - face_center[1],
        sun_pos_m[2] - face_center[2]
    };
    double sun_dist_m = vectorLength(sun_rel_m);
    if (sun_dist_m <= constants::EPSILON) {
        return enable_shadow_flux_ ? calculateShadowFlux(face_center, face_normal, sun_pos_m) : 0.0;
    }
    std::array<double, 3> sun_dir = { sun_rel_m[0]/sun_dist_m, sun_rel_m[1]/sun_dist_m, sun_rel_m[2]/sun_dist_m };
    // ray parameters t from raySphereIntersect are in MESH-NATIVE units
    // (sun_dir is a unit vector), so the "nearer than the Sun" bound must be too.
    const double sun_dist_n = sun_dist_m * (km_to_native / 1000.0);

    // Solar angular radius uses km distance
    const std::array<double,3> face_center_km = metersToKm(face_center);
    std::array<double,3> sun_rel_km = {
        sun_position[0] - face_center_km[0],
        sun_position[1] - face_center_km[1],
        sun_position[2] - face_center_km[2]
    };
    double sun_dist_km = std::sqrt(sun_rel_km[0]*sun_rel_km[0] + sun_rel_km[1]*sun_rel_km[1] + sun_rel_km[2]*sun_rel_km[2]);
    double s = constants::SUN_RADIUS / sun_dist_km; // SUN_RADIUS is in km
    if (s > 1.0) s = 1.0;
    const double disk_ang   = std::asin(s);
    const double disk_scale = std::sin(disk_ang);

    // Finite-disk-aware outward-facing test
    double cos_inc0 = dotProduct(face_normal, sun_dir);
    if (cos_inc0 <= -std::sin(disk_ang)) {
        return enable_shadow_flux_ ? calculateShadowFlux(face_center, face_normal, sun_pos_m) : 0.0;
    }

    // Analytical body-occlusion pre-check (same logic as batch/GPU paths).
    // TOPOLOGY GATE (not shape): run this cull ONLY on OPEN patch meshes. On a
    // CLOSED (watertight) mesh the Embree BVH holds the full body and self-
    // occludes, so this analytic sphere test is unnecessary and over-culls
    // sunward-tilted grazing facets on shaped bodies -- disable it and let Embree
    // do all occlusion (matching the GPU path, correct on closed bodies). On an
    // OPEN micro-patch (lunar/Europa) the BVH has no far-side geometry, so shadow
    // rays would pass THROUGH the bulk body; here the analytic body-sphere is the
    // SOLE self-occlusion guard.
    //
    // Cull only when the body SPHERE actually lies BETWEEN the face and the sun,
    // i.e. the forward ray (origin=fc, dir=sun) intersects the body sphere at
    // t>0. This forward test -- NOT a bare |fc x sun| < R_occ line test -- is
    // what distinguishes a genuine far-side/behind-the-limb face from a sunward-
    // tilted face just past the geometric terminator whose grazing ray only comes
    // near the near limb going AWAY from the body. The old bare-line test (with a
    // 0.998*|fc| inset that masked it) wrongly culled mu>0 sunward facets once the
    // inset was tightened. R_occ = body-level radius (min core + occluder-ring
    // face-centroid radius, PTM-780), which is relief-adaptive and never exceeds a
    // face's own radius, so no lit face is culled. Ungated by mu -- the forward-intersection condition
    // already excludes lit sunward facets. See mesh_is_open_ / body_radius_occ_
    // notes and memory ptm-mu-gate-open-mesh-selfocclusion-fail.
    if (mesh_is_open_ && body_radius_occ_native_ > 0.0) {
        const double fc_dot_sun = face_center[0]*sun_dir[0] + face_center[1]*sun_dir[1] + face_center[2]*sun_dir[2];
        if (fc_dot_sun < 0.0) {  // cheap early-out; a forward hit implies this
            const std::array<double,3> body_center = {0.0, 0.0, 0.0};
            double tb1, tb2;
            if (raySphereIntersect(face_center, sun_dir, body_center,
                                   body_radius_occ_native_, tb1, tb2)) {
                if (tb1 > 0.0 || tb2 > 0.0) {
                    return enable_shadow_flux_ ? calculateShadowFlux(face_center, face_normal, sun_pos_m) : 0.0;
                }
            }
        }
    }

    // local-horizon (skyline) cull of the grazing DIRECT sun. Azimuth-specific;
    // catches the over-tessellation/grazing leak where the single Embree ray hops the mm
    // rim. Gated (default OFF -> byte-identical). CPU path; built in initializeScene().
    if (use_horizon_cull_ && horizon_direct_.built()) {
        const std::array<double,3> p_local = {
            face_center[0] - (scene_has_offset_ ? scene_origin_offset_[0] : 0.0),
            face_center[1] - (scene_has_offset_ ? scene_origin_offset_[1] : 0.0),
            face_center[2] - (scene_has_offset_ ? scene_origin_offset_[2] : 0.0)
        };
        if (horizon_direct_.sunBelowLocalHorizon(p_local, sun_dir))
            return enable_shadow_flux_ ? calculateShadowFlux(face_center, face_normal, sun_pos_m) : 0.0;
    }

    // Local up and elevation
    std::array<double, 3> up = face_center;
    double r_up = vectorLength(up);
    if (r_up > constants::EPSILON) { up[0]/=r_up; up[1]/=r_up; up[2]/=r_up; }
    const double sin_elev = dotProduct(sun_dir, up);

    // Robust origin offsets (meters). Self-skip (P1) / rise-epsilon: under self-skip or rise-epsilon the ray
    // starts AT the face (eps_n=eps_d=0) and self/self-relief hits are rejected by primID / out-of-plane
    // rise. Default OFF -> unchanged (2x/1x).
    const double eps_base = calculateSafeRayOffset(face_center, face_normal);
    const double eps_n = at_face ? 0.0 : 2.0 * eps_base;
    const double eps_d = at_face ? 0.0 : 1.0 * eps_base;

    std::array<double, 3> ray_origin_base = {
        face_center[0] + face_normal[0] * eps_n + sun_dir[0] * eps_d,
        face_center[1] + face_normal[1] * eps_n + sun_dir[1] * eps_d,
        face_center[2] + face_normal[2] * eps_n + sun_dir[2] * eps_d
    };

    // is the primary anywhere on the solar disk (penumbra OR umbra)?
    // See primaryDiskOverlap(). False outside an eclipse -> byte-identical.
    const bool eclipse_partial = (!primary_is_sun_) &&
        primaryDiskOverlap(ray_origin_base, sun_dir, primary_pos_n, primary_radius_n,
                           sun_dist_n, disk_ang);

    // Center-ray fast path; use meters for eclipse/horizon
    // !eclipse_partial vetoes the fast path for the WHOLE eclipse. The
    // old center-ray test broke the penumbra at both ends: before the primary
    // covered the disk center it returned FULL sun, and the moment it did it
    // returned ZERO -- while the limb of the Sun was still visible. Falling
    // through to the finite-disk sampler is correct at both ends, and in full
    // umbra the sampler returns exactly the same 0 / shadow-flux this branch did
    // (every sample is eclipse-skipped, so sum_cos == 0).
    if (!eclipse_partial && sin_elev > 2.0 * std::sin(disk_ang) && cos_inc0 > 0.10) {
        if (use_geometric_horizon_ && checkLunarHorizon(ray_origin_base, sun_dir, vectorLength(face_center))) {
            return enable_shadow_flux_ ? calculateShadowFlux(face_center, face_normal, sun_pos_m) : 0.0;
        }
        // Terrain occlusion via Embree. Rise-epsilon / self-skip re-trace when active (default OFF).
        {
            std::vector<std::array<double,3>> o(1, ray_origin_base);
            std::vector<std::array<double,3>> d(1, sun_dir);
            std::vector<uint8_t> occ;
            if (riseeps)
                occ = traceOccludedRiseEps(o, d, std::vector<int>(1, src_face),
                                           std::vector<std::array<double,3>>(1, face_normal));
            else if (selfskip)
                occ = traceOccludedSelfSkip(o, d, std::vector<int>(1, src_face));
            else
                occ = traceOccluded(o, d, /*coherent=*/true);
            if (!occ.empty() && occ[0] == 0) {
                double sun_dist_au = sun_dist_km / constants::KM_PER_AU;
                double solar_irr = constants::SOLAR_CONSTANT / (sun_dist_au * sun_dist_au);
                return solar_irr * cos_inc0;
            }
        }
        // If center ray blocked, fall back to finite-disk sampling
    }

    // Disk basis with decorrelation
    std::array<double, 3> u, v; createCoordinateSystem(sun_dir, u, v);
    uint32_t seed = hashFaceSeed(face_center, face_normal, sun_position);
    double theta = (seed & 0xFFFFu) * (2.0*M_PI / 65536.0);
    std::array<double,3> ur, vr; rotateBasis(u, v, theta, ur, vr);
    double uoff = ((seed >> 16) & 0xFFu) / 256.0;
    double voff = ((seed >> 24) & 0xFFu) / 256.0;

    // Irradiance with km
    double sun_dist_au = sun_dist_km / constants::KM_PER_AU;
    double solar_irr = constants::SOLAR_CONSTANT / (sun_dist_au * sun_dist_au);

    const uint32_t baseN   = static_cast<uint32_t>(std::max(1, num_samples));
    uint32_t heavyN        = heavySolarSamples(num_samples);   // one shared definition
    // in the penumbra, 8 samples quantize the eclipsed fraction at
    // ~12.5 % (~21 K near half-obscuration). Start heavy when the primary
    // overlaps the disk. Outside an eclipse this is the old initialN exactly.
    uint32_t initialN      = eclipse_partial ? heavyN : std::max<uint32_t>(8, baseN);

    auto sample_and_accumulate = [&](uint32_t N, double& sum_cos_out,
                                     uint32_t& total_out, uint32_t& visible_out,
                                     uint32_t& blocked_visible_out)
    {
        sum_cos_out = 0.0;
        total_out = visible_out = blocked_visible_out = 0;

        std::vector<std::array<double, 3>> dirs;
        std::vector<uint8_t> skip;
        dirs.reserve(N);
        skip.reserve(N);

        for (uint32_t k = 0; k < N; ++k) {
            double su, sv; hammersley(k, N, uoff, voff, su, sv);
            double dx, dy; squareToConcentricDisk(su, sv, dx, dy);
            if (dx*dx + dy*dy > 1.0) continue;

            const double ox = disk_scale * dx, oy = disk_scale * dy;
            std::array<double, 3> sd = {
                sun_dir[0] + ox * ur[0] + oy * vr[0],
                sun_dir[1] + ox * ur[1] + oy * vr[1],
                sun_dir[2] + ox * ur[2] + oy * vr[2]
            };
            double l = vectorLength(sd);
            if (l <= constants::EPSILON) continue;
            sd[0]/=l; sd[1]/=l; sd[2]/=l;

            bool sskip = false;

            // Eclipse clip
            if (!primary_is_sun_) {
                double t1, t2;
                if (raySphereIntersect(ray_origin_base, sd, primary_pos_n, primary_radius_n, t1, t2)) {
                    if ((t1 > 0.0 && t1 < sun_dist_n) || (t2 > 0.0 && t2 < sun_dist_n)) sskip = true;
                }
            }

            skip.push_back(sskip ? 1 : 0);
            if (!sskip) dirs.push_back(sd);
            total_out++;
        }

        // Start each survivor ray slightly along its own direction too (eps_d=0 under self-skip)
        std::vector<std::array<double,3>> origins;
        origins.reserve(dirs.size());
        for (const auto& sd : dirs) {
            origins.push_back({ ray_origin_base[0] + sd[0]*eps_d,
                                ray_origin_base[1] + sd[1]*eps_d,
                                ray_origin_base[2] + sd[2]*eps_d });
        }

        // Terrain occlusion for survivors. Rise-epsilon / self-skip re-trace (default OFF).
        std::vector<uint8_t> occ;
        if (riseeps)
            occ = traceOccludedRiseEps(origins, dirs, std::vector<int>(dirs.size(), src_face),
                                       std::vector<std::array<double,3>>(dirs.size(), face_normal));
        else if (selfskip)
            occ = traceOccludedSelfSkip(origins, dirs, std::vector<int>(dirs.size(), src_face));
        else
            occ = traceOccluded(origins, dirs, /*coherent=*/true);

        size_t m = 0;
        for (uint32_t sidx = 0; sidx < total_out; ++sidx) {
            if (skip[sidx]) continue;
            const bool blocked = (m < occ.size()) && (occ[m] != 0);
            const auto& sd = dirs[m];
            m++;
            if (blocked) {
                blocked_visible_out++;
            } else {
                double c = dotProduct(face_normal, sd);
                if (c > 0.0) { sum_cos_out += c; visible_out++; }
            }
        }
    };

    // First pass
    double sum_cos = 0.0;
    uint32_t total_samples = 0, visible_cnt = 0, blocked_visible_cnt = 0;
    sample_and_accumulate(initialN, sum_cos, total_samples, visible_cnt, blocked_visible_cnt);

    if (total_samples == 0) {
        return enable_shadow_flux_ ? calculateShadowFlux(face_center, face_normal, sun_pos_m) : 0.0;
    }

    // Upsample if partial terrain occlusion detected
    const bool partial_by_topo = (visible_cnt > 0 && blocked_visible_cnt > 0 && blocked_visible_cnt < visible_cnt);
    if (partial_by_topo && heavyN > initialN) {
        double sc2 = 0.0; uint32_t ts2=0, v2=0, bv2=0;
        sample_and_accumulate(heavyN, sc2, ts2, v2, bv2);
        if (ts2 > 0) { sum_cos = sc2; total_samples = ts2; }
    }

    double flux = solar_irr * (sum_cos / std::max<uint32_t>(1, total_samples));
    if (flux <= 0.0 && enable_shadow_flux_) {
        flux = calculateShadowFlux(face_center, face_normal, sun_pos_m);
    }
    return flux;
}

bool IlluminationModel::checkLunarHorizon(
    const std::array<double, 3>& ray_origin,
    const std::array<double, 3>& ray_direction,
    double lunar_radius) const {
    
    // Ray-sphere intersection with lunar body centered at origin
    std::array<double, 3> lunar_center = {{0.0, 0.0, 0.0}};
    double t1, t2;
    
    // Use existing ray-sphere intersection method
    if (raySphereIntersect(ray_origin, ray_direction, lunar_center, lunar_radius, t1, t2)) {
        // Check if intersection occurs in front of the ray origin
        // t1 is the near intersection, t2 is the far intersection
        
        // For horizon checking, we care about the nearest positive intersection
        double nearest_t = -1.0;
        if (t1 > 0.001) {  // Small epsilon to avoid self-intersection
            nearest_t = t1;
        } else if (t2 > 0.001) {
            nearest_t = t2;
        }
        
        if (nearest_t > 0.0) {
            // Ray hits lunar surface before reaching infinity
            return true;  // Blocked by lunar horizon
        }
    }
    
    return false;  // Ray escapes to space - sun is visible
}

bool IlluminationModel::calculateIlluminationFromMesh(
    const std::shared_ptr<Mesh>& mesh,
    const std::string& start_time,
    double duration_days) {
    
    // Ensure the mesh has pre-calculated face properties
    if (mesh->face_normals.empty() || mesh->face_centers.empty()) {
        std::cerr << "Error: Mesh face properties not calculated. Please call calculateFaceProperties first." << std::endl;
        return false;
    }
    
    // CRITICAL FIX: Create corrected copies of normals and centers
    // We need to ensure normals point outward for topographic meshes
    std::vector<std::array<double, 3>> corrected_normals = mesh->face_normals;
    const std::vector<std::array<double, 3>>& face_centers = mesh->face_centers;

    // PTM-Class1 fix (env PTM_ILLUM_TRUE_NORMALS): replace the per-face radial flip -- which REVERSES
    // genuine overhang faces (true winding normal radial-negative), manufacturing mu>0 and spurious
    // direct sun on the underside of ledges / rock-base slope breaks -- with a topology-propagated
    // consistent orientation. On a consistently-wound manifold the winding normal IS the true outward
    // (up to a per-connected-component global sign, resolved by majority radial-outward vote, which
    // equals seeding from a definitely-up face and BFS across shared edges). The radial test only
    // breaks ties per disconnected component. Default OFF -> byte-identical (radial flip below runs
    // verbatim). Phase-2 census (scripts/ptm_illum_deepdive/phase2_overhang_census.csv): winding
    // globally consistent (0/763,839 inconsistent manifold edges); 15,476 overhangs (3.0%), 90.1% of
    // the >380K radoff hot tail. Applies to the ILLUMINATION normal only (direct-solar cos_inc + the
    // rise-eps source normal); thermal-emission and view-factor normals are unchanged (radoff energy
    // balance depends on the normal only via direct_solar, so this is the complete radoff fix; the VF
    // path would need a rebuild and is out of scope).
    bool use_true_normals = false;
    if (const char* tn = std::getenv("PTM_ILLUM_TRUE_NORMALS"))
        if (tn[0]=='1'||tn[0]=='t'||tn[0]=='T'||tn[0]=='y'||tn[0]=='Y') use_true_normals = true;

    // DECLINE on a mesh whose normals were ANALYTICALLY substituted.
    // MeshUtils::setupMesh() deliberately replaces the winding normal with the
    // radial normal on a smooth icosphere to remove a ~0.5 K pentagon-vertex bias
    // (test_pentagon_bias). Recomputing the winding normal here would silently undo
    // that fix -- measured on ico3: 1,208 / 1,280 faces (94.4%) of direct_solar_avg
    // changed, up to 1.86 K in temperature_max, while the banner reported "0
    // overhang faces". The discriminator is the mesh's own record of the
    // substitution, NOT a guess at mesh type, so imported/DEM meshes (which never
    // carry it) are untouched bit-for-bit. There is nothing to gain here either
    // way: on an analytic sphere every radial normal already points outward, so the
    // overhang population this override exists to rescue is empty by construction.
    if (use_true_normals && mesh->analytic_radial_normals) {
        std::cout << "[IlluminationModel] TRUE normals DECLINED (env "
                     "PTM_ILLUM_TRUE_NORMALS is set): this mesh carries ANALYTIC RADIAL "
                     "normals that MeshUtils::setupMesh deliberately substituted for the "
                     "geometric winding normals (the smooth-icosphere pentagon-vertex bias "
                     "fix). Recomputing winding normals would undo that fix. Keeping the "
                     "radial normals; 0 of " << mesh->faces.size()
                  << " illumination normals overridden. A smooth icosphere has no overhang "
                     "faces by construction, so this override has nothing to correct here.\n";
        use_true_normals = false;
    }

    if (use_true_normals) {
        const size_t nfc = mesh->faces.size();
        // 1. raw winding normals from the mesh's own vertex order (BEFORE any flip)
        std::vector<std::array<double,3>> nwv(nfc);
        for (size_t i = 0; i < nfc; ++i) {
            const auto& f = mesh->faces[i];
            const auto& a = mesh->vertices[f[0]];
            const auto& b = mesh->vertices[f[1]];
            const auto& c = mesh->vertices[f[2]];
            std::array<double,3> e1 = {{b[0]-a[0], b[1]-a[1], b[2]-a[2]}};
            std::array<double,3> e2 = {{c[0]-a[0], c[1]-a[1], c[2]-a[2]}};
            std::array<double,3> n = {{ e1[1]*e2[2]-e1[2]*e2[1],
                                        e1[2]*e2[0]-e1[0]*e2[2],
                                        e1[0]*e2[1]-e1[1]*e2[0] }};
            double L = std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
            if (L > 0) { n[0]/=L; n[1]/=L; n[2]/=L; }
            nwv[i] = n;
        }
        // 2. union-find connected components over shared edges + winding-consistency audit
        std::vector<int> parent(nfc);
        for (size_t i = 0; i < nfc; ++i) parent[i] = static_cast<int>(i);
        auto uf_find = [&parent](int x){ while (parent[x]!=x){ parent[x]=parent[parent[x]]; x=parent[x]; } return x; };
        auto uf_union = [&](int a,int b){ int ra=uf_find(a), rb=uf_find(b); if (ra!=rb) parent[ra]=rb; };
        std::unordered_map<uint64_t,std::pair<int,int>> emap;  // undirected edge -> (last face, dir)
        emap.reserve(nfc*3);
        size_t inconsistent = 0;
        for (size_t i = 0; i < nfc; ++i) {
            const auto& f = mesh->faces[i];
            const int vv[3] = { f[0], f[1], f[2] };
            for (int e = 0; e < 3; ++e) {
                int s = vv[e], d = vv[(e+1)%3];
                int dir = (s < d) ? 1 : -1;
                uint32_t lo = static_cast<uint32_t>(s < d ? s : d);
                uint32_t hi = static_cast<uint32_t>(s < d ? d : s);
                uint64_t key = (static_cast<uint64_t>(lo) << 32) | hi;
                auto it = emap.find(key);
                if (it == emap.end()) { emap.emplace(key, std::make_pair(static_cast<int>(i), dir)); }
                else {
                    uf_union(static_cast<int>(i), it->second.first);
                    if (it->second.second == dir) ++inconsistent;  // same directed traversal => inconsistent
                    it->second.first = static_cast<int>(i);        // track last (tolerate >2 fans)
                }
            }
        }
        // 3. per-component majority-outward global sign (== seed-from-up-face BFS on a consistent mesh)
        std::unordered_map<int,long> vote;
        for (size_t i = 0; i < nfc; ++i) {
            const auto& c = face_centers[i];
            double dr = c[0]*nwv[i][0] + c[1]*nwv[i][1] + c[2]*nwv[i][2];
            vote[uf_find(static_cast<int>(i))] += (dr >= 0.0) ? 1 : -1;
        }
        // 4. winding-consistency gate: a junk (non-manifold / inconsistent) winding cannot be oriented
        //    topologically -> WARN LOUDLY and fall back to the radial flip (never silently proceed).
        if (inconsistent > nfc / 100) {
            std::cout << "[IlluminationModel] TRUE normals REFUSED: winding INCONSISTENT ("
                      << inconsistent << " same-direction manifold half-edges > 1% of " << nfc
                      << " faces); falling back to the radial-flip orientation.\n";
            use_true_normals = false;
        } else {
            // Report what the override ACTUALLY did, not just the overhang subset:
            // count every face whose illumination normal ends up different from the
            // default radial-flip normal, and the largest angular change. An earlier
            // banner reported only the overhang count, which read "0 overhang faces
            // (0.00 %)" on a run that in fact replaced all 1,280 normals.
            int overhang = 0;
            size_t differ = 0;    // differ from the default normal at all (incl. round-off)
            size_t reversed = 0;  // differ by more than 90 deg, i.e. orientation reversed
            double max_dot = 1.0; // smallest cos(angle) seen => largest rotation
            for (size_t i = 0; i < nfc; ++i) {
                const auto& c = face_centers[i];
                // What the default (radial-flip) path would have used for this face.
                std::array<double,3> n0 = mesh->face_normals[i];
                if (c[0]*n0[0] + c[1]*n0[1] + c[2]*n0[2] < 0.0) {
                    n0[0] = -n0[0]; n0[1] = -n0[1]; n0[2] = -n0[2];
                }
                double S = (vote[uf_find(static_cast<int>(i))] >= 0) ? 1.0 : -1.0;
                corrected_normals[i] = {{ S*nwv[i][0], S*nwv[i][1], S*nwv[i][2] }};
                if (corrected_normals[i] != n0) {
                    ++differ;
                    double d = corrected_normals[i][0]*n0[0] + corrected_normals[i][1]*n0[1]
                             + corrected_normals[i][2]*n0[2];
                    if (d < max_dot) max_dot = d;
                    if (d < 0.0) ++reversed;
                }
                if (c[0]*corrected_normals[i][0] + c[1]*corrected_normals[i][1]
                        + c[2]*corrected_normals[i][2] < 0.0)
                    ++overhang;
            }
            const double max_rot_deg =
                (differ == 0) ? 0.0
                              : std::acos(std::max(-1.0, std::min(1.0, max_dot))) * 180.0 / M_PI;
            std::ostringstream rot;
            rot << std::scientific << std::setprecision(3) << max_rot_deg;
            // Report the whole picture. "differ" counts every face whose illumination
            // normal is not bit-identical to the default one, which on a well-wound mesh
            // is dominated by last-ulp round-off between two algebraically equal ways of
            // normalizing the same cross product -- read it together with the max
            // rotation. "reversed" is the physically meaningful subset: the faces whose
            // orientation the radial flip actually had backwards.
            std::cout << "[IlluminationModel] TRUE (winding-consistent) normals ENABLED "
                         "(env PTM_ILLUM_TRUE_NORMALS): winding "
                      << (inconsistent==0 ? "GLOBALLY CONSISTENT" : "near-consistent") << " ("
                      << inconsistent << " inconsistent half-edges); illumination normal differs "
                         "from the default radial-flip normal on " << differ << " of " << nfc
                      << " faces (" << std::fixed << std::setprecision(2)
                      << (100.0*differ/std::max<size_t>(nfc,1)) << "%, max rotation "
                      << rot.str() << " deg), of which " << reversed << " ("
                      << (100.0*reversed/std::max<size_t>(nfc,1))
                      << "%) are orientation REVERSALS; " << overhang << " overhang faces ("
                      << (100.0*overhang/std::max<size_t>(nfc,1)) << "%) keep their true radial-INWARD "
                         "normal instead of being flipped outward -> darkens spurious direct sun on "
                         "ledge undersides / rock-base slope breaks (Class 1). Illumination normal only; "
                         "thermal/VF normals unchanged.\n";
        }
    }

    // Radial-flip orientation (default; and the fallback when TRUE normals are refused). Byte-identical
    // to the historical path whenever PTM_ILLUM_TRUE_NORMALS is unset.
    if (!use_true_normals) {
        // Check and fix normal orientations for topographic meshes
        // This is essential for correct primary IR and reflection calculations
        int flipped_count = 0;
        for (size_t i = 0; i < corrected_normals.size(); i++) {
            const auto& center = face_centers[i];
            auto& normal = corrected_normals[i];

            // For a mesh centered at the origin, the face center vector
            // should point in the same general direction as the normal (both outward)
            double dot = center[0] * normal[0] +
                         center[1] * normal[1] +
                         center[2] * normal[2];

            // If dot product is negative, the normal points inward
            if (dot < 0) {
                // Flip the normal to point outward
                normal[0] = -normal[0];
                normal[1] = -normal[1];
                normal[2] = -normal[2];
                flipped_count++;
            }
        }

        if (flipped_count > 0) {
            std::cout << "Corrected " << flipped_count << " inward-pointing normals ("
                      << std::fixed << std::setprecision(1)
                      << (100.0 * flipped_count / corrected_normals.size())
                      << "% of faces)" << std::endl;
        }
    }
    
    // Shared surface-side rule self-check: the surface side these illumination normals face must be EXACTLY the
    // one the shared rule (src/cpp/mesh/face_orientation.h) gives, because that rule is what
    // mc_ref_pp traces and what the VF_REPLACE gate compares a CSR against. Read-only (cannot
    // change any output); runs only when a VF_REPLACE CSR is in use. Any disagreement is FATAL:
    // it would mean the engine and the referee define "up" differently.
    if (const char* vfr = std::getenv("PTM_HMATRIX_VF_REPLACE"); vfr && vfr[0]) {
        const bool want = ptm::orient::trueNormalsRequestedFromEnv() && !mesh->analytic_radial_normals;
        const ptm::orient::FaceOrientation ref =
            ptm::orient::computeFaceOrientation(mesh->vertices, mesh->faces, want);
        size_t disagree = 0, first = 0;
        for (size_t i = 0; i < mesh->faces.size(); ++i) {
            const auto& f = mesh->faces[i];
            const auto& a = mesh->vertices[f[0]]; const auto& b = mesh->vertices[f[1]];
            const auto& c = mesh->vertices[f[2]];
            const double e1[3] = { b[0]-a[0], b[1]-a[1], b[2]-a[2] };
            const double e2[3] = { c[0]-a[0], c[1]-a[1], c[2]-a[2] };
            const double nr[3] = { e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0] };
            const auto& n = corrected_normals[i];
            const int8_t side = (n[0]*nr[0] + n[1]*nr[1] + n[2]*nr[2] < 0.0) ? -1 : 1;
            if (side != ref.sign[i]) { if (disagree == 0) first = i; ++disagree; }
        }
        if (disagree) {
            std::cerr << "[IlluminationModel] FATAL: illumination normals face a different side than "
                         "the shared orientation rule " << ref.rule << " on " << disagree << " of "
                      << mesh->faces.size() << " faces (first: face " << first << "). The engine and the "
                         "view-factor referee would disagree about which side is the surface.\n";
            std::exit(3);
        }
        std::cout << "[IlluminationModel] orientation self-check: illumination normals match the "
                     "shared rule " << ref.rule << " on all " << mesh->faces.size() << " faces (reversed "
                  << ref.n_reversed << " vs raw winding, digest " << ptm::orient::hex16(ref.digest) << ").\n";
    }

    // Initialize Embree for ray tracing
    if (!initializeEmbree() || !initializeScene(mesh->vertices, mesh->faces)) {
        std::cerr << "Failed to initialize ray tracing." << std::endl;
        return false;
    }
    
    // Get the number of faces for allocation
    size_t num_faces = mesh->faces.size();
    
    // Start timer for performance measurement
    auto start_time_point = std::chrono::high_resolution_clock::now();
    
    // Initialize SPICE if not already done
    if (!initialize_spice(debug_output_enabled_)) {
        std::cerr << "Failed to initialize SPICE." << std::endl;
        return false;
    }
    
    // Set up time steps for simulation
    // External grid (non-uniform) overrides the uniform grid when set.
    const bool use_external_grid = !external_ets_.empty() &&
        static_cast<int>(external_ets_.size()) == time_steps_;
    double et_start = 0.0;
    double et_end = 0.0;
    double et_step = 0.0;
    if (use_external_grid) {
        et_start = external_ets_.front();
        et_end   = external_ets_.back();
        et_step  = 0.0;  // not used in this branch
    } else {
        et_start = convertTimeToET(start_time);
        et_end = et_start + duration_days * constants::SECONDS_PER_DAY;
        // HALF-OPEN cadence: time_steps_ samples covering [et_start, et_end),
        // i.e. et_start + t*(span/time_steps_). This matches the other three
        // uniform-grid constructions in this file (calculateIllumination,
        // calculateIlluminationBatch, calculateLocationIllumination), which
        // have always divided by time_steps_.
        //
        // It used to divide by (time_steps_ - 1) -- a closed grid whose last
        // sample sits exactly on et_end. That is wrong for any windowed or
        // chunked use: consecutive windows then either overlap by one sample or
        // gap, and when the caller's span includes an equilibration prefix the
        // stretch displaces every OUTPUT epoch. ptm_thermal_sim no longer
        // reaches this branch at all (it always installs an explicit two-block
        // grid via setExternalTimeGrid), but any other caller gets the tiling
        // convention. See docs/chunked-run-equivalence.md.
        et_step = (et_end - et_start) / time_steps_;
    }
    
    // Check if we should use chunked storage for very large meshes
    using_chunked_storage_ = (num_faces * time_steps_ > 100000000); // Over 100M elements
    
    // Initialize storage for results
    if (using_chunked_storage_) {
        initializeChunkedStorage(num_faces, time_steps_);
    } else {
        // Resize all result vectors
        illumination_values_.resize(num_faces * time_steps_, 0.0);
        direct_solar_values_.resize(num_faces * time_steps_, 0.0);
        primary_reflected_values_.resize(num_faces * time_steps_, 0.0);
        primary_ir_values_.resize(num_faces * time_steps_, 0.0);
    }
    
    // Resize and calculate ephemeris data
    times_.resize(time_steps_);
    time_strings_.resize(time_steps_);
    sun_positions_.resize(time_steps_);
    primary_positions_.resize(time_steps_);
    
    
    // std::ostringstream progress_prefix;
    // progress_prefix << "Computing " << time_steps_ << " time steps: ";
    // thermal::ProgressBar progress_bar(time_steps_, progress_prefix.str(), 50, show_progress_);
    
    // resolve_occultations: the eclipse-free retrace must use these exact normals.
    if (retain_illum_normals_) illum_normals_ = corrected_normals;

    // Generate time steps and get positions
    for (int t = 0; t < time_steps_; t++) {
        // Calculate ephemeris time
        double et = use_external_grid
            ? external_ets_[t]
            : (et_start + t * et_step);
        times_[t] = et;

        // Convert ET to string
        char time_string[100];
        et2utc_c(et, "ISOC", 3, 100, time_string);
        time_strings_[t] = std::string(time_string);

        // Get positions of sun and primary body relative to target body
        sun_positions_[t] = getSunPosition(et);
        primary_positions_[t] = getPrimaryPosition(et);

        //progress_bar.update(t + 1);
    }

    // progress_bar.finish();

    // Calculate illumination for each time step with CORRECTED face properties
    thermal::ProgressBar illum_progress(time_steps_, "Calculating illumination: ", 50, show_progress_);
    
    for (int t = 0; t < time_steps_; t++) {
        // Get positions for this time step
        const auto& sun_position = sun_positions_[t];
        const auto& primary_position = primary_positions_[t];
        
        // Initialize temporary arrays for batch processing
        std::vector<double> direct_solar_batch(num_faces, 0.0);
        std::vector<double> primary_reflected_batch(num_faces, 0.0);
        std::vector<double> primary_ir_batch(num_faces, 0.0);
        
        // CRITICAL: Use corrected_normals instead of mesh->face_normals
        using frame_clock = std::chrono::steady_clock;
        const auto fr_t0 = frame_clock::now();
        bool fr_on_gpu = true;

        // Calculate direct solar illumination with finite disk model
if (!runDirectSolarGPU(face_centers, corrected_normals, sun_position, primary_position,
                               direct_solar_batch, constants::N_SOLAR_SAMPLES)) {
            fr_on_gpu = false;
            calculateDirectSolarBatchWithFiniteDisk(
                face_centers,                    // Use original face centers
                corrected_normals,                // Use CORRECTED normals
                sun_position,
                primary_position,
                direct_solar_batch
            );
        }
        const auto fr_t1 = frame_clock::now();
        
        // Calculate primary IR heating
        calculatePrimaryIRBatch(
            face_centers,                    // Use original face centers
            corrected_normals,                // Use CORRECTED normals
            primary_position,
            sun_position,
            primary_ir_batch
        );
        const auto fr_t2 = frame_clock::now();
        
        // Calculate primary-reflected solar light if enabled
        if (include_primary_reflection_) {
            calculatePrimaryReflectedBatch(
                face_centers,                // Use original face centers
                corrected_normals,            // Use CORRECTED normals
                sun_position, 
                primary_position, 
                primary_reflected_batch
            );
        }
        const auto fr_t3 = frame_clock::now();
        
        // Store results. Parallel over faces: every (f, t) is its own slot,
        // and the only arithmetic is one add, so this is the serial loop's
        // answer exactly. Serial, it cost as much as the direct-solar pass
        // (2026-11-04 MP038 production profile: 56 s of 338 s): each write
        // lands time_steps doubles past the last one.
        if (using_chunked_storage_) {
            // Store in chunked storage for large meshes
            #pragma omp parallel for schedule(static)
            for (size_t f = 0; f < num_faces; f++) {
                // Compute total illumination
                double total_illumination = direct_solar_batch[f] + 
                                          primary_reflected_batch[f];
                
                // Store using the chunked storage methods
                storeChunkedValue(illumination_chunks_, f, t, total_illumination);
                storeChunkedValue(direct_solar_chunks_, f, t, direct_solar_batch[f]);
                storeChunkedValue(primary_reflected_chunks_, f, t, primary_reflected_batch[f]);
                storeChunkedValue(primary_ir_chunks_, f, t, primary_ir_batch[f]);
            }
        } else {
            // Store in regular arrays
            #pragma omp parallel for schedule(static)
            for (size_t f = 0; f < num_faces; f++) {
                size_t idx = f * time_steps_ + t;
                
                // Compute total illumination
                double total_illumination = direct_solar_batch[f] + 
                                          primary_reflected_batch[f];
                // Note: Primary IR is typically not included in "illumination"
                // but stored separately
                
                illumination_values_[idx] = total_illumination;
                direct_solar_values_[idx] = direct_solar_batch[f];
                primary_reflected_values_[idx] = primary_reflected_batch[f];
                primary_ir_values_[idx] = primary_ir_batch[f];
            }
        }
        
        if (gpu::gpuDispatchLogOn()) {
            auto ms = [](frame_clock::time_point a, frame_clock::time_point b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "path=illum-frame t=%d direct=%s direct_ms=%.3f primary_ir_ms=%.3f "
                          "reflected_ms=%.3f store_ms=%.3f",
                          t, fr_on_gpu ? "gpu" : "cpu", ms(fr_t0, fr_t1), ms(fr_t1, fr_t2),
                          ms(fr_t2, fr_t3), ms(fr_t3, frame_clock::now()));
            gpu::gpuDispatchLog(buf);
        }
        illum_progress.update(t + 1);
    }
    
    illum_progress.finish();
#ifdef PTM_GPU_OPENCL
    releaseGpuDirectScratch();
#endif
    
    // Calculate statistics for reporting
    double total_flux = 0.0;
    double max_flux = 0.0;
    double min_flux = std::numeric_limits<double>::max();
    double total_direct = 0.0;
    double total_reflected = 0.0;
    double total_ir = 0.0;
    double max_direct = 0.0;
    double max_reflected = 0.0;
    double max_ir = 0.0;
    
    size_t non_zero_count = 0;
    
    for (size_t f = 0; f < num_faces; f++) {
        for (int t = 0; t < time_steps_; t++) {
            double direct_val, reflected_val, ir_val;
            
            if (using_chunked_storage_) {
                direct_val = getDirectSolarValue(f, t);
                reflected_val = getPrimaryReflectedValue(f, t);
                ir_val = getPrimaryIRValue(f, t);
            } else {
                size_t idx = f * time_steps_ + t;
                direct_val = direct_solar_values_[idx];
                reflected_val = primary_reflected_values_[idx];
                ir_val = primary_ir_values_[idx];
            }
            
            double total = direct_val + reflected_val + ir_val;
            
            if (total > 0) {
                total_flux += total;
                total_direct += direct_val;
                total_reflected += reflected_val;
                total_ir += ir_val;
                non_zero_count++;
                
                max_flux = std::max(max_flux, total);
                max_direct = std::max(max_direct, direct_val);
                max_reflected = std::max(max_reflected, reflected_val);
                max_ir = std::max(max_ir, ir_val);
                
                if (total < min_flux) {
                    min_flux = total;
                }
            }
        }
    }
    
    // Report results
    double avg_flux = (non_zero_count > 0) ? total_flux / non_zero_count : 0.0;
    double avg_direct = (non_zero_count > 0) ? total_direct / non_zero_count : 0.0;
    double avg_reflected = (non_zero_count > 0) ? total_reflected / non_zero_count : 0.0;
    double avg_ir = (non_zero_count > 0) ? total_ir / non_zero_count : 0.0;
    
    // End timing
    auto end_time_point = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time_point - start_time_point);
    
    std::cout << "Illumination calculation completed in " 
              << std::fixed << std::setprecision(3) 
              << duration.count() / 1000.0 << " seconds." << std::endl;
    
    // Print summary statistics if not suppressed
    if (show_progress_) {
        std::cout << "Results:" << std::endl;
        std::cout << "  Average total flux: " << std::fixed << std::setprecision(9) 
                  << avg_flux << " W/m^2" << std::endl;
        std::cout << "    - Direct solar: " << avg_direct << " W/m^2" << std::endl;
        std::cout << "    - Primary reflected: " << avg_reflected << " W/m^2" << std::endl;
        std::cout << "    - Primary IR: " << avg_ir << " W/m^2" << std::endl;
        std::cout << "  Maximum total flux: " << max_flux << " W/m^2" << std::endl;
        std::cout << "    - Direct solar: " << max_direct << " W/m^2" << std::endl;
        std::cout << "    - Primary reflected: " << max_reflected << " W/m^2" << std::endl;
        std::cout << "    - Primary IR: " << max_ir << " W/m^2" << std::endl;
        std::cout << "  Minimum flux (non-zero): " 
                  << ((min_flux < std::numeric_limits<double>::max()) ? min_flux : 0.0) 
                  << " W/m^2" << std::endl;
    }
    
    return true;
}

// Batch processing for direct solar illumination with finite disk model
// Direct-solar dispatcher: the GPU mirror when the GPU tracer is ready and the
// active shadow-ray mode is mirrored on the GPU; otherwise false (caller runs
// the CPU path). Never silent: an unmirrored mode or a GPU failure is announced.
bool IlluminationModel::runDirectSolarGPU(const std::vector<std::array<double, 3>>& face_centers,
                                          const std::vector<std::array<double, 3>>& face_normals,
                                          const std::array<double, 3>& sun_position,
                                          const std::array<double, 3>& primary_position,
                                          std::vector<double>& direct_solar_values,
                                          int num_samples)
{
#ifdef PTM_GPU_OPENCL
    struct PassCounter {  // every direct-solar pass after a GPU request is counted
        IlluminationModel* m;
        ~PassCounter() { if (m->gpu_illum_requested_) ++m->gpu_direct_passes_seen_; }
    } pass_counter{this};
    if (solar_disk_scheme_ != SolarDiskScheme::Legacy) {
        // The GPU kernel implements the legacy center-ray rule only. Never mix: the whole direct-solar
        // pass runs on the CPU scheme instead, and the run says so.
        if (gpu_illum_requested_) {
            recordGpuFallback("solar_disk_scheme=" + solarDiskSchemeName(solar_disk_scheme_) +
                              " has no GPU implementation");
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::cerr << "[Illum GPU] WARNING: illumination.solar_disk_scheme = "
                          << solarDiskSchemeName(solar_disk_scheme_)
                          << " has no GPU implementation; direct solar runs on the CPU (Embree) path for "
                             "this run." << std::endl;
            }
        }
        return false;
    }
    if (!(use_gpu_ray_tracer_ && gpu_ray_pool_ && gpu_mesh_uploaded_)) {
        if (gpu_illum_requested_) recordGpuFallback("GPU ray tracer not available");
        return false;
    }
    if (use_topo_selfskip_ || use_rise_eps2_) {
        recordGpuFallback(use_rise_eps2_ ? "PTM_ILLUM_RISE_EPS2 has no GPU mirror"
                                         : "PTM_ILLUM_TOPO_SELFSKIP has no GPU mirror");
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::cerr << "[Illum GPU] WARNING: "
                      << (use_rise_eps2_ ? "PTM_ILLUM_RISE_EPS2" : "PTM_ILLUM_TOPO_SELFSKIP")
                      << " has no GPU mirror; direct solar runs on the CPU (Embree) path "
                         "for this run." << std::endl;
        }
        return false;
    }
    try {
        calculateDirectSolarBatchWithFiniteDiskGPU(face_centers, face_normals, sun_position,
                                                   primary_position, direct_solar_values,
                                                   num_samples);
        ++gpu_direct_passes_on_gpu_;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[Illum GPU] ERROR: GPU direct-solar trace failed (" << e.what()
                  << "). Disabling GPU ray tracing for the rest of this run; this and all "
                     "later frames use the CPU (Embree) path." << std::endl;
        recordGpuFallback(std::string("GPU direct-solar trace failed: ") + e.what());
        use_gpu_ray_tracer_ = false;
        return false;
    }
#else
    (void)face_centers; (void)face_normals; (void)sun_position; (void)primary_position;
    (void)direct_solar_values; (void)num_samples;
    return false;
#endif
}

void IlluminationModel::calculateDirectSolarBatchWithFiniteDisk(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<std::array<double, 3>>& face_normals,
    const std::array<double, 3>& sun_position,
    const std::array<double, 3>& primary_position,
    std::vector<double>& direct_solar_values,
    int num_samples)
{
    // illumination.solar_disk_scheme: the legacy body below is untouched; any other scheme is a
    // separate function (a runtime branch inside the legacy loop moves its fast-math codegen).
    if (solar_disk_scheme_ != SolarDiskScheme::Legacy) {
        calculateDirectSolarBatchDiskScheme(face_centers, face_normals, sun_position, primary_position,
                                            direct_solar_values, num_samples);
        return;
    }
    const size_t n = face_centers.size();
    std::vector<size_t> all_faces(n);
    for (size_t f = 0; f < n; ++f) all_faces[f] = f;
    direct_solar_values.assign(n, 0.0);
    calculateDirectSolarBatchLegacy(face_centers, face_normals, all_faces, sun_position, primary_position,
                                    direct_solar_values, num_samples);
}

void IlluminationModel::calculateDirectSolarUnocculted(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<std::array<double, 3>>& face_normals,
    const std::array<double, 3>& sun_position,
    std::vector<double>& direct_solar_values)
{
    // Every primary-occultation test in the direct-solar paths (center-ray veto, heavy sampling,
    // per-sample sphere clip, the chord scheme's eclipse routing) is gated by !primary_is_sun_.
    // Setting it for the duration of the call disables them and nothing else; the primary position
    // passed below is then never read. Restored on every exit path.
    struct Restore {
        bool& flag; bool saved;
        ~Restore() { flag = saved; }
    } restore{primary_is_sun_, primary_is_sun_};
    primary_is_sun_ = true;
    const std::array<double, 3> no_primary = {{0.0, 0.0, 0.0}};
    calculateDirectSolarBatchWithFiniteDisk(face_centers, face_normals, sun_position, no_primary,
                                            direct_solar_values);
}

bool IlluminationModel::primaryFigureFromSpice(double et, double& a_km, double& c_km,
                                               std::array<double, 3>& pole, std::string& why) {
    if (!has_primary_body_ || primary_is_sun_) { why = "this body has no primary"; return false; }
    if (!positionsFromSpice()) { why = "positions do not come from SPICE"; return false; }
    SpiceInt n = 0;
    SpiceDouble radii[3] = {0.0, 0.0, 0.0};
    SpiceInt code = 0;
    SpiceBoolean found = SPICEFALSE;
    bodn2c_c(primary_body_name_.c_str(), &code, &found);
    if (failed_c()) { reset_c(); found = SPICEFALSE; }
    if (!found || !bodfnd_c(code, "RADII")) {
        why = "no RADII for " + primary_body_name_ + " in the loaded kernels";
        return false;
    }
    bodvrd_c(primary_body_name_.c_str(), "RADII", 3, &n, radii);
    if (failed_c() || n != 3) {
        reset_c();
        why = "bodvrd(" + primary_body_name_ + ", RADII) failed";
        return false;
    }
    SpiceDouble R[3][3];
    const std::string from = "IAU_" + primary_body_name_;
    pxform_c(from.c_str(), target_body_frame_.c_str(), et, R);
    if (failed_c()) {
        reset_c();
        why = "pxform(" + from + " -> " + target_body_frame_ + ") failed";
        return false;
    }
    // Spheroid: equatorial radius = mean of the two equatorial axes (Jupiter 71492/71492, Earth
    // 6378.1366/6378.1366 in pck00010/11), polar radius = the third.
    a_km = 0.5 * (radii[0] + radii[1]);
    c_km = radii[2];
    pole = {{R[0][2], R[1][2], R[2][2]}};   // the primary's +z axis in the target frame
    const double np = std::sqrt(pole[0]*pole[0] + pole[1]*pole[1] + pole[2]*pole[2]);
    if (!(np > 0.5)) { why = "degenerate pole from pxform"; return false; }
    pole = {{pole[0]/np, pole[1]/np, pole[2]/np}};
    return true;
}

void IlluminationModel::calculateDirectSolarBatchLegacy(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<std::array<double, 3>>& face_normals,
    const std::vector<size_t>& face_ids,
    const std::array<double, 3>& sun_position,
    const std::array<double, 3>& primary_position,
    std::vector<double>& direct_solar_values,
    int num_samples)
{
    // Every array here is indexed by the real face id (see the header): the id is the self-skip /
    // rise-epsilon source primitive and the sample-rotation seed (PTM-1053).
    const size_t n = face_centers.size();
    if (face_normals.size() != n)
        throw std::invalid_argument("calculateDirectSolarBatchLegacy: face_normals size " +
                                    std::to_string(face_normals.size()) + " != face_centers size " +
                                    std::to_string(n));
    if (scene_core_faces_ != 0 && n != scene_core_faces_)
        throw std::invalid_argument("calculateDirectSolarBatchLegacy: " + std::to_string(n) +
                                    " face centers, but the scene has " + std::to_string(scene_core_faces_) +
                                    " core faces; pass the full mesh arrays and select faces by id");
    for (size_t f : face_ids)
        if (f >= n)
            throw std::out_of_range("calculateDirectSolarBatchLegacy: face id " + std::to_string(f) +
                                    " outside the mesh (" + std::to_string(n) + " faces)");
    if (direct_solar_values.size() < n) direct_solar_values.resize(n, 0.0);
    if (n == 0 || face_ids.empty()) return;
    const size_t n_ids = face_ids.size();

    // Convert SPICE positions from km to meters for direction computation
    // (SPICE returns km; the Sun is far enough that the mesh-unit mismatch on
    // global km meshes is a ~1e-9 direction error, and sun_dist_km below is exact)
    const std::array<double,3> sun_pos_m = kmToMeters(sun_position);
    // the eclipse sphere must live in MESH-NATIVE units (km for global
    // icosphere meshes, m for DEM/site meshes) -- center AND radius together.
    const double km_to_native = kmToNativeScale(face_centers[0]);
    const std::array<double,3> primary_pos_n = {
        primary_position[0] * km_to_native,
        primary_position[1] * km_to_native,
        primary_position[2] * km_to_native
    };
    const double primary_radius_n = primary_radius_ * km_to_native;

    auto hash32 = [](uint32_t x) -> uint32_t {
        x ^= x >> 17; x *= 0xed5ad4bbU; x ^= x >> 11; x *= 0xac4c1b51U; x ^= x >> 15; x *= 0x31848babU; x ^= x >> 14;
        return x;
    };
    auto u01 = [&](uint32_t s) -> double { return (hash32(s) & 0xFFFFFFU) / double(0x1000000U); };

    // Pre-compute a conservative body radius for the analytical body-
    // occlusion pre-check below. Use the MEAN face-center radius so that
    // faces genuinely elevated above the mean sphere (mountain tops near
    // the terminator) can still pass to the Embree terrain check.
    double body_radius_m_ = 0.0;
    {
        double sum_r = 0.0;
        for (size_t i = 0; i < n; ++i) {
            sum_r += vectorLength(face_centers[i]);
        }
        body_radius_m_ = sum_r / static_cast<double>(n);
    }

    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t k = 0; k < n_ids; ++k) {
        const size_t i = face_ids[k];   // the real face id, never a position in a subset
        const auto& fc = face_centers[i];
        const auto& fn = face_normals[i];

        // Sun vector from this face (both in meters)
        std::array<double, 3> sun_rel = {
            sun_pos_m[0] - fc[0],
            sun_pos_m[1] - fc[1],
            sun_pos_m[2] - fc[2]
        };
        double sun_dist_m = vectorLength(sun_rel);
        if (sun_dist_m <= constants::EPSILON) { direct_solar_values[i] = 0.0; continue; }
        std::array<double, 3> sun_dir = { sun_rel[0]/sun_dist_m, sun_rel[1]/sun_dist_m, sun_rel[2]/sun_dist_m };
        // ray parameters t are in MESH-NATIVE units (sun_dir is unit).
        const double sun_dist_n = sun_dist_m * (km_to_native / 1000.0);

        // Incidence cosine
        double cos_inc0 = dotProduct(fn, sun_dir);

        // Solar disk geometry (SUN_RADIUS and sun_dist_km both in km)
        double sun_dist_km = sun_dist_m / 1000.0;
        double s = constants::SUN_RADIUS / sun_dist_km;
        if (s > 1.0) s = 1.0;
        const double disk_ang   = std::asin(s);
        const double disk_scale = std::sin(disk_ang); // equals s

        // Finite-disk horizon gate:
        // Entire disk below horizon if n·s <= -sin(disk_ang)
        if (cos_inc0 <= -std::sin(disk_ang)) {
            direct_solar_values[i] = enable_shadow_flux_ ? calculateShadowFlux(fc, fn, sun_pos_m) : 0.0;
            continue;
        }

        // Analytical body-occlusion pre-check. A face whose center is behind
        // the terminator plane (dot(fc, sun_dir) < 0) AND whose shadow ray
        // passes through the occluding sphere (closest approach < R_occ) cannot
        // see the sun regardless of terrain-slope normal orientation. This
        // catches nightside faces that Embree's mesh trace misses, which
        // otherwise produce spurious illumination up to ~8° past the
        // terminator on topographic meshes.
        //
        // TOPOLOGY GATE (not shape): run this cull ONLY on OPEN patch meshes. On a
        // CLOSED (watertight) mesh the Embree BVH self-occludes, so the pre-check
        // is unnecessary and over-culls sunward-tilted grazing facets on shaped
        // bodies -- disable it and let Embree do all occlusion. On an OPEN micro-
        // patch the BVH has no far-side geometry, so the analytic body-sphere is
        // the SOLE self-occlusion guard.
        //
        // Cull only when the body SPHERE lies BETWEEN the face and the sun: the
        // forward ray (origin=fc, dir=sun) must intersect the body sphere at t>0.
        // A bare |fc x sun| < R_occ line test culls sunward-tilted (mu>0) facets
        // just past the terminator whose ray only grazes the near limb going away
        // from the body -- the forward-intersection condition excludes them. R_occ
        // = body-level radius (min core-face centroid radius), relief-adaptive and
        // never larger than a face's own radius, so no lit face is culled. See
        // mesh_is_open_ / body_radius_occ_ notes and memory
        // ptm-mu-gate-open-mesh-selfocclusion-fail.
        if (mesh_is_open_ && body_radius_occ_native_ > 0.0) {
            const double fc_dot_sun = fc[0]*sun_dir[0] + fc[1]*sun_dir[1] + fc[2]*sun_dir[2];
            if (fc_dot_sun < 0.0) {  // cheap early-out; a forward hit implies this
                const std::array<double,3> body_center = {0.0, 0.0, 0.0};
                double tb1, tb2;
                if (raySphereIntersect(fc, sun_dir, body_center,
                                       body_radius_occ_native_, tb1, tb2)) {
                    if (tb1 > 0.0 || tb2 > 0.0) {
                        direct_solar_values[i] = enable_shadow_flux_
                            ? calculateShadowFlux(fc, fn, sun_pos_m) : 0.0;
                        continue;
                    }
                }
            }
        }

        // local-horizon (skyline) cull of the grazing DIRECT sun (mirror of the
        // single-face path). Gated (default OFF -> byte-identical). CPU batch path.
        if (use_horizon_cull_ && horizon_direct_.built()) {
            const std::array<double,3> p_local = {
                fc[0] - (scene_has_offset_ ? scene_origin_offset_[0] : 0.0),
                fc[1] - (scene_has_offset_ ? scene_origin_offset_[1] : 0.0),
                fc[2] - (scene_has_offset_ ? scene_origin_offset_[2] : 0.0)
            };
            if (horizon_direct_.sunBelowLocalHorizon(p_local, sun_dir)) {
                direct_solar_values[i] = enable_shadow_flux_ ? calculateShadowFlux(fc, fn, sun_pos_m) : 0.0;
                continue;
            }
        }

        // Robust origin. Self-skip (P1) / rise-epsilon: with topological self-skip OR rise-epsilon the ray
        // starts AT the face (eps_n=eps_d=0) and self/self-relief hits are rejected by primID / out-of-
        // plane rise, so a real mm-scale local occluder is detected instead of hopped by the 1 cm
        // offset. Default OFF -> unchanged (2x/1x).
        const bool at_face = use_topo_selfskip_ || use_rise_eps_;
        const double eps_base = calculateSafeRayOffset(fc, fn);
        const double eps_n = at_face ? 0.0 : 2.0 * eps_base;
        const double eps_d = at_face ? 0.0 : 1.0 * eps_base;

        std::array<double, 3> ray_o = {
            fc[0] + fn[0] * eps_n + sun_dir[0] * eps_d,
            fc[1] + fn[1] * eps_n + sun_dir[1] * eps_d,
            fc[2] + fn[2] * eps_n + sun_dir[2] * eps_d
        };

        // is the primary anywhere on the solar disk (penumbra OR umbra)?
        // Computed once per face and used twice: to veto the center-ray fast path
        // (which would otherwise report full sun for any face less than ~50 %
        // obscured) and to escalate the disk sampling below. False whenever no
        // eclipse is in progress -> byte-identical outside eclipses.
        const bool eclipse_partial = (!primary_is_sun_) &&
            primaryDiskOverlap(ray_o, sun_dir, primary_pos_n, primary_radius_n,
                               sun_dist_n, disk_ang);

        // Center-ray fast path only if center is above horizon
        if (cos_inc0 > 0.0) {
            // any overlap of the primary with the solar disk sends this
            // face to the finite-disk sampler. The old center-ray-only test is a
            // strict subset of eclipse_partial, so this is never less
            // conservative than before.
            bool blocked = eclipse_partial;

            if (!blocked) {
                bool center_clear;
                if (use_rise_eps_) {
                    // single-ray core: no per-face heap vectors, no nested OpenMP region
                    center_clear = !occludedRiseEps1(ray_o, sun_dir, static_cast<int>(i), fn);
                } else {
                    std::vector<std::array<double,3>> o(1, ray_o), d(1, sun_dir);
                    std::vector<uint8_t> occ;
                    if (use_topo_selfskip_)
                        occ = traceOccludedSelfSkip(o, d, std::vector<int>(1, static_cast<int>(i)));
                    else
                        occ = traceOccluded(o, d, /*coherent=*/true);
                    center_clear = !occ.empty() && occ[0] == 0;
                }
                if (center_clear) {
                    double sun_dist_au = sun_dist_km / constants::KM_PER_AU;
                    double solar_irr = constants::SOLAR_CONSTANT / (sun_dist_au * sun_dist_au);
                    direct_solar_values[i] = solar_irr * cos_inc0;
                    continue;
                }
            }
            // if blocked, fall through to finite-disk sampling
        }
        // If cos_inc0 <= 0 but disk is partially visible, we also fall through to sampling

        // Finite disk sampling (decorrelated), single Embree packet query
        std::array<double, 3> u, v;
        createCoordinateSystem(sun_dir, u, v);

        // Per-face decorrelation to reduce spatial banding
        uint32_t seed = 0x9E3779B1u ^ uint32_t(i);
        double theta = u01(seed) * 2.0 * M_PI;
        std::array<double,3> ur, vr; rotateBasis(u, v, theta, ur, vr);
        double uoff = u01(seed ^ 0x85EBCA6Bu);
        double voff = u01(seed ^ 0xC2B2AE35u);

        // the default 9 samples (constants::N_SOLAR_SAMPLES) quantize the
        // eclipsed fraction at ~11 %, ~21 K near half-obscuration. Escalate to the same heavy count
        // the single-face path uses (illumination_model.cpp heavyN) whenever the
        // primary overlaps the disk. Untouched -> byte-identical -- outside an
        // eclipse.
        const uint32_t baseN = static_cast<uint32_t>(std::max(8, num_samples));
        // ONE heavyN definition, shared with the single-face and
        // GPU batch paths. Identical at the default 9 samples (all 64).
        const uint32_t N = eclipse_partial ? heavySolarSamples(num_samples) : baseN;
        std::vector<std::array<double, 3>> dirs; dirs.reserve(N);
        std::vector<uint8_t> skip; skip.reserve(N);

        // Generate directions on the solar disk and filter only by eclipse (terrain via Embree)
        for (uint32_t k = 0; k < N; ++k) {
            double su, sv; hammersley(k, N, uoff, voff, su, sv);
            double dx, dy; squareToConcentricDisk(su, sv, dx, dy);
            if (dx*dx + dy*dy > 1.0) continue;

            const double ox = disk_scale * dx, oy = disk_scale * dy;
            std::array<double, 3> sd = {
                sun_dir[0] + ox * ur[0] + oy * vr[0],
                sun_dir[1] + ox * ur[1] + oy * vr[1],
                sun_dir[2] + ox * ur[2] + oy * vr[2]
            };
            double l = vectorLength(sd);
            if (l <= constants::EPSILON) continue;
            sd[0]/=l; sd[1]/=l; sd[2]/=l;

            bool sskip = false;

            // Eclipse clip (before occlusion) — mesh-native units
            if (!primary_is_sun_) {
                double t1, t2;
                if (raySphereIntersect(ray_o, sd, primary_pos_n, primary_radius_n, t1, t2)) {
                    if ((t1 > 0.0 && t1 < sun_dist_n) || (t2 > 0.0 && t2 < sun_dist_n)) sskip = true;
                }
            }

            // A sample at or below the face's own plane adds exactly 0 to sum_cos below (c <= 0), but it
            // is a disk sample, so it stays in the skip.size() denominator. Do not trace it (code 2).
            if (!sskip && !(dotProduct(fn, sd) > 0.0)) { skip.push_back(2); continue; }
            skip.push_back(sskip ? 1 : 0);
            if (!sskip) dirs.push_back(sd);
        }

        // No valid samples (full eclipse). Below-plane samples are not eclipse-skipped: they count in
        // total_out exactly as before, so a face whose only surviving samples are below its plane
        // still reaches the flux <= 0 branch at the end, not this one.
        bool any_unskipped = !dirs.empty();
        if (!any_unskipped)
            for (uint8_t sk : skip) if (sk == 2) { any_unskipped = true; break; }
        if (!any_unskipped) {
            direct_solar_values[i] = enable_shadow_flux_ ? calculateShadowFlux(fc, fn, sun_pos_m) : 0.0;
            continue;
        }

        // Start each sample a bit along its own direction as well (eps_d=0 under self-skip -> at fc)
        std::vector<std::array<double,3>> origins; origins.reserve(dirs.size());
        for (const auto& sd : dirs) {
            origins.push_back({ ray_o[0] + sd[0]*eps_d,
                                ray_o[1] + sd[1]*eps_d,
                                ray_o[2] + sd[2]*eps_d });
        }

        // Terrain occlusion for survivors. Rise-epsilon / self-skip re-trace (default OFF -> traceOccluded).
        std::vector<uint8_t> occ;
        if (use_rise_eps_) {
            occ.assign(dirs.size(), 0);
            for (size_t k = 0; k < dirs.size(); ++k)
                occ[k] = occludedRiseEps1(origins[k], dirs[k], static_cast<int>(i), fn) ? 1u : 0u;
        } else if (use_topo_selfskip_)
            occ = traceOccludedSelfSkip(origins, dirs, std::vector<int>(dirs.size(), static_cast<int>(i)));
        else
            occ = traceOccluded(origins, dirs, /*coherent=*/true);

        // Accumulate cosine-weighted contributions for unblocked samples
        double sum_cos = 0.0;
        uint32_t total_out = 0;
        size_t m = 0;
        for (uint32_t k = 0; k < skip.size(); ++k) {
            if (skip[k] == 1) continue;
            if (skip[k] == 2) { total_out++; continue; }   // below the face plane: counted, adds 0
            const bool blocked = (m < occ.size()) && (occ[m] != 0);
            const auto& sd = dirs[m];
            m++;
            total_out++;
            if (!blocked) {
                double c = dotProduct(fn, sd);
                if (c > 0.0) sum_cos += c;
            }
        }

        if (total_out == 0) {
            direct_solar_values[i] = enable_shadow_flux_ ? calculateShadowFlux(fc, fn, sun_pos_m) : 0.0;
            continue;
        }

        double sun_dist_au = sun_dist_km / constants::KM_PER_AU;
        double solar_irr = constants::SOLAR_CONSTANT / (sun_dist_au * sun_dist_au);
        // normalize by the ATTEMPTED disk samples, not the survivors.
        // total_out counts only the samples that were NOT eclipse-skipped, so a
        // face with 95 % of the solar disk behind the primary renormalized its
        // 5 % of surviving samples back up to FULL SUN -- the eclipse was a step
        // function at totality instead of a ramp through the penumbra.
        // Terrain-blocked samples were always (correctly) kept in the
        // denominator; only the eclipse-skipped ones were deleted. skip.size()
        // == total_out whenever nothing is eclipse-skipped, so this is exactly a
        // no-op outside an eclipse.
        double flux = solar_irr * (sum_cos / double(skip.size()));
        if (flux <= 0.0 && enable_shadow_flux_) {
            flux = calculateShadowFlux(fc, fn, sun_pos_m);
        }
        direct_solar_values[i] = flux;
    }
}


// ---------------------------------------------------------------------------------------------------
// Probe-then-chord solar disk (illumination.solar_disk_scheme: chord | reference).
// Fermi solar-disk spec 2026-11-05 section 2; solar_disk_chord.h holds the area integrals.
//
// The legacy rule (calculateDirectSolarBatchWithFiniteDisk) returns the FULL disk whenever the disk
// center is visible and otherwise counts 9 Hammersley samples, with the R_occ body sphere tested on
// the center ray only. This rule instead:
//   1. analytic pre-culls: the whole disk below the face plane, or the whole disk inside the body
//      sphere's occluding cone (float64 cone test) -> 0 with no rays;
//   2. a 25-probe screen in a limb-aligned frame (y = local vertical): the center, 16 probes on the
//      limb (r = 0.999) and 8 at r = 0.6. All clear -> the full disk with the face-plane clip; all
//      blocked -> 0. (The first version used a 2/4 limb ladder; it missed side occluders, PTM-838.)
//   3. otherwise bisects three columns (x = 0 and +/-0.6 of the chord half-width at the center-column
//      edge, K = 10 halvings) and integrates the piecewise-linear edge exactly with the cosine weight;
//   4. checks the fitted edge with 128 rays and falls back to 1024 rotated Hammersley samples when a
//      column has no edge, the columns disagree, or a check ray lands on the wrong side of the fit.
// Every ray's "blocked" is: body sphere hit OR at/below the face plane OR terrain (the same Embree
// predicate the legacy path uses). Faces whose disk the primary overlaps (eclipses) keep the legacy
// heavy path. "reference" is the validation scheme: a 57-ray screen, then a jittered 128 x 128
// stratified grid (~12,900 rays inside the disk) wherever the screen is not all clear.
// ---------------------------------------------------------------------------------------------------
std::string IlluminationModel::solarDiskSchemeName(SolarDiskScheme s) {
    switch (s) {
        case SolarDiskScheme::Legacy:      return "legacy";
        case SolarDiskScheme::Chord:       return "chord";
        case SolarDiskScheme::Reference:   return "reference";
    }
    return "legacy";
}

bool IlluminationModel::setSolarDiskScheme(const std::string& name) {
    if (name == "legacy")            solar_disk_scheme_ = SolarDiskScheme::Legacy;
    else if (name == "chord")        solar_disk_scheme_ = SolarDiskScheme::Chord;
    else if (name == "reference")    solar_disk_scheme_ = SolarDiskScheme::Reference;
    else return false;
    if (solar_disk_scheme_ != SolarDiskScheme::Legacy) {
        // Diagnostic overrides of the chord's screen / check / fallback (each printed when used).
        if (const char* sc = std::getenv("PTM_SOLAR_CHORD_SCREEN")) {   // "n1:r1[,n2:r2]"
            int n1 = 0, n2 = 0; double r1 = 0.0, r2 = 0.0;
            const int got = std::sscanf(sc, "%d:%lf,%d:%lf", &n1, &r1, &n2, &r2);
            if (got >= 2 && n1 > 0 && r1 > 0.0 && r1 < 1.0) {
                chord_ring_n_[0] = n1; chord_ring_r_[0] = r1;
                chord_ring_n_[1] = (got == 4 && n2 > 0 && r2 > 0.0 && r2 < 1.0) ? n2 : 0; chord_ring_r_[1] = r2;
                std::cerr << "[solar-disk] WARNING: PTM_SOLAR_CHORD_SCREEN=" << sc << " overrides the probe screen "
                             "(diagnostic): center + " << chord_ring_n_[0] << " at r=" << chord_ring_r_[0]
                          << " + " << chord_ring_n_[1] << " at r=" << chord_ring_r_[1] << std::endl;
            } else {
                std::cerr << "[solar-disk] WARNING: PTM_SOLAR_CHORD_SCREEN=" << sc << " is malformed; ignored." << std::endl;
            }
        }
        if (const char* vf = std::getenv("PTM_SOLAR_CHORD_VERIFY")) {   // "n:margin"
            int n = 0; double m = 0.0;
            if (std::sscanf(vf, "%d:%lf", &n, &m) == 2 && n >= 0 && m >= 0.0) {
                chord_verify_n_ = n; chord_verify_margin_ = m;
                std::cerr << "[solar-disk] WARNING: PTM_SOLAR_CHORD_VERIFY=" << vf << " overrides the edge check "
                             "(diagnostic)." << std::endl;
            } else {
                std::cerr << "[solar-disk] WARNING: PTM_SOLAR_CHORD_VERIFY=" << vf << " is malformed; ignored." << std::endl;
            }
        }
        if (const char* fb = std::getenv("PTM_SOLAR_CHORD_FALLBACK_N")) {
            const int n = std::atoi(fb);
            if (n >= 8 && n <= 4096) {
                chord_fallback_n_ = n; chord_fallback_env_ = true;
                std::cerr << "[solar-disk] WARNING: PTM_SOLAR_CHORD_FALLBACK_N=" << n << " overrides the fallback "
                             "sample count (diagnostic)." << std::endl;
            } else {
                std::cerr << "[solar-disk] WARNING: PTM_SOLAR_CHORD_FALLBACK_N=" << fb << " out of [8, 4096]; ignored." << std::endl;
            }
        }
        if (const char* pk = std::getenv("PTM_SOLAR_CHORD_PACKETS")) {
            const int w = std::atoi(pk);
            chord_packets_ = (w == 0 || w == 4 || w == 8 || w == 16) ? w : chord_packets_;
            std::cerr << "[solar-disk] WARNING: PTM_SOLAR_CHORD_PACKETS=" << pk << ": the chord traces "
                      << (chord_packets_ == 0 ? std::string("one Embree query per ray")
                                              : std::to_string(chord_packets_) + "-ray packets")
                      << " (A/B diagnostic)" << ((w == chord_packets_) ? "" : "; value not in {0,4,8,16}, ignored")
                      << "." << std::endl;
        }
        if (const char* dd = std::getenv("PTM_SOLAR_CHORD_DUMP")) {
            chord_dump_dir_ = dd;
            std::cerr << "[solar-disk] WARNING: PTM_SOLAR_CHORD_DUMP=" << dd << ": one chord-fit record file per "
                         "call (diagnostic; results unchanged)." << std::endl;
        }
        if (const char* pf = std::getenv("PTM_SOLAR_CHORD_PROFILE")) {
            chord_profile_ = std::atoi(pf);
            if (chord_profile_ == 1)
                std::cerr << "[solar-disk] WARNING: PTM_SOLAR_CHORD_PROFILE=1: per-frame stage profile "
                             "([solar-disk-prof] lines); the per-ray timers add overhead, so do not time production "
                             "with it on. Results are unchanged." << std::endl;
            else if (chord_profile_ == 2)
                std::cerr << "[solar-disk] PTM_SOLAR_CHORD_PROFILE=2: per-frame wall time and class counts "
                             "([solar-disk-prof] lines, no per-ray timers)." << std::endl;
            else chord_profile_ = 0;
        }
        std::cout << "[solar-disk] illumination.solar_disk_scheme = " << name
                  << ": direct solar uses the probe-then-chord rule"
                  << (solar_disk_scheme_ == SolarDiskScheme::Reference
                          ? " in its REFERENCE form (validation only: ~12,900 rays per partly lit face-frame)"
                          : "")
                  << " on the CPU batch path. Eclipse frames keep the legacy heavy path." << std::endl;
        if (solar_disk_scheme_ == SolarDiskScheme::Reference)
            std::cerr << "[solar-disk] WARNING: solar_disk_scheme = reference is a validation scheme; it is "
                         "orders of magnitude more expensive than chord and is not meant for production."
                      << std::endl;
    }
    return true;
}

bool IlluminationModel::setSolarLimbDarkening(const std::string& name) {
    if (name == "none") solar_limb_law_ = &ptm::sdisk::uniformLaw();
    else if (name == "neckel_labs") solar_limb_law_ = &ptm::sdisk::neckelLabs1994Bolometric();
    else return false;
    solar_limb_darkening_ = name;
    if (name != "none")
        std::cout << "[solar-disk] illumination.solar_limb_darkening = " << name
                  << ": bolometric Neckel & Labs (1994) limb darkening, F/I = "
                  << solar_limb_law_->mean() << "; the disk total is unchanged (fluxes divide by <I>)."
                  << std::endl;
    return true;
}

bool IlluminationModel::setSolarDiskChordCheckAdaptiveN(int n) {
    if (n < 0 || n > 4096) return false;
    chord_check_adaptive_n_ = n;
    if (n > 0)
        std::cerr << "[solar-disk] NOTICE: illumination.solar_disk_chord_check_adaptive_n = " << n
                  << " (RESULTS-CHANGING, not a default): when every screen probe agrees with the fitted edge, "
                     "the fit is checked with " << n << " points instead of " << chord_verify_n_ << "." << std::endl;
    return true;
}

bool IlluminationModel::setSolarDiskChordTemporal(double delta) {
    if (!(delta >= 0.0) || delta > 1.0) return false;
    chord_temporal_delta_ = delta;
    if (delta > 0.0)
        std::cerr << "[solar-disk] NOTICE: illumination.solar_disk_chord_temporal = " << delta
                  << " (RESULTS-CHANGING, not a default): chord columns start from a bracket of +/-" << delta
                  << " disk radii around the edge extrapolated from the face's two previous frames. The result "
                     "depends on the frame sequence: a chunked or restarted run differs from a single-shot run "
                     "in the first two frames after each start." << std::endl;
    return true;
}

bool IlluminationModel::setSolarDiskChordFallbackN(int n) {
    if (n < 8 || n > 4096) return false;
    if (chord_fallback_env_) {   // the diagnostic env override wins; say so if the config disagrees
        if (n != chord_fallback_n_)
            std::cerr << "[solar-disk] WARNING: illumination.solar_disk_chord_fallback_n = " << n
                      << " is overridden by PTM_SOLAR_CHORD_FALLBACK_N=" << chord_fallback_n_ << "." << std::endl;
        return true;
    }
    if (n != chord_fallback_n_)
        std::cerr << "[solar-disk] NOTICE: illumination.solar_disk_chord_fallback_n = " << n
                  << " (RESULTS-CHANGING, default 1024): fallback face-frames use " << n
                  << " Hammersley samples." << std::endl;
    chord_fallback_n_ = n;
    return true;
}

std::string IlluminationModel::solarDiskProvenanceBlock() const {
    std::ostringstream o;
    o << "solar_disk_scheme=" << solarDiskSchemeName(solar_disk_scheme_) << "\n";
    o << "solar_limb_darkening=" << solar_limb_darkening_
      << (solar_limb_darkening_ == "none" ? " (uniform disk)" : "") << "\n";
    if (solar_disk_scheme_ == SolarDiskScheme::Legacy) {
        o << "solar_disk_scheme_effect=legacy center-ray rule (center clear -> full disk, else "
          << constants::N_SOLAR_SAMPLES << " samples)\n";
        return o.str();
    }
    const auto& c = sd_counts_;
    o << "solar_disk_scheme_effect=face-frames: below-plane " << c.below_plane.load()
      << ", sphere-cone " << c.sphere_cone.load() << ", full " << c.full.load() << ", zero " << c.zero.load()
      << ", chord " << c.chord.load() << ", fallback-no-edge " << c.fb_noedge.load()
      << ", fallback-disagree " << c.fb_disagree.load() << ", fallback-verify " << c.fb_verify.load()
      << ", reference-grid " << c.ref_grid.load()
      << ", eclipse-legacy " << c.eclipse_legacy.load() << "; rays " << c.rays.load() << "\n";
    // Results-changing speedups: printed only when set, so a default run's provenance is unchanged.
    if (chord_check_adaptive_n_ > 0)
        o << "solar_disk_chord_check_adaptive_n=" << chord_check_adaptive_n_ << " (reduced checks "
          << c.adaptive_reduced.load() << ", full checks " << c.adaptive_full.load() << ")\n";
    if (chord_fallback_n_ != 1024)
        o << "solar_disk_chord_fallback_n=" << chord_fallback_n_ << "\n";
    if (chord_temporal_delta_ > 0.0)
        o << "solar_disk_chord_temporal=" << chord_temporal_delta_ << " (bracketed columns " << c.temporal_hit.load()
          << ", bracket missed -> full column " << c.temporal_miss.load() << ", calls without usable history "
          << sd_temporal_cold_calls_.load() << ", state resets " << sd_hist_n_reset_.load() << ")\n";
    return o.str();
}

void IlluminationModel::calculateDirectSolarBatchDiskScheme(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<std::array<double, 3>>& face_normals,
    const std::array<double, 3>& sun_position,
    const std::array<double, 3>& primary_position,
    std::vector<double>& direct_solar_values,
    int num_samples)
{
    const size_t n = face_centers.size();
    direct_solar_values.assign(n, 0.0);
    if (n == 0) return;
    if (use_horizon_cull_ && horizon_direct_.built()) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::cerr << "[solar-disk] WARNING: the local-horizon direct-sun cull is a center-ray test and is "
                         "NOT applied under solar_disk_scheme = " << solarDiskSchemeName(solar_disk_scheme_)
                      << "; the probes and chord trace the disk instead." << std::endl;
        }
    }
    const bool reference = (solar_disk_scheme_ == SolarDiskScheme::Reference);
    const ptm::sdisk::LimbLaw& law = solarLimbLaw();
    const uint64_t call_index = sd_call_index_.fetch_add(1, std::memory_order_relaxed);

    const std::array<double,3> sun_pos_m = kmToMeters(sun_position);
    const double km_to_native = kmToNativeScale(face_centers[0]);
    const std::array<double,3> primary_pos_n = {
        primary_position[0] * km_to_native, primary_position[1] * km_to_native,
        primary_position[2] * km_to_native };
    const double primary_radius_n = primary_radius_ * km_to_native;
    auto hash32 = [](uint32_t x) -> uint32_t {
        x ^= x >> 17; x *= 0xed5ad4bbU; x ^= x >> 11; x *= 0xac4c1b51U; x ^= x >> 15; x *= 0x31848babU; x ^= x >> 14;
        return x;
    };
    auto u01 = [&](uint32_t sd) -> double { return (hash32(sd) & 0xFFFFFFU) / double(0x1000000U); };
    const bool sphere_on = mesh_is_open_ && body_radius_occ_native_ > 0.0;
    const double R_occ = body_radius_occ_native_;
    // Packet tracing needs the rise-epsilon origin (eps_d = 0: every ray of a face starts at its centroid).
    const bool packets = chord_packets_ != 0 && riseEpsPacketOK();

    // Temporal bracket state: two fit slots per face, valid only for consecutive calls whose Sun steps
    // agree (equal frame spacing), so a cadence change, a new pass or a different face set starts over.
    const bool temporal_on = (chord_temporal_delta_ > 0.0) && !reference;
    bool temporal_ok = false;
    if (temporal_on) {
        if (sd_hist_.size() != 2 * n) {
            sd_hist_.assign(2 * n, SdFitHist{});
            sd_hist_n_reset_.fetch_add(1, std::memory_order_relaxed);
        }
        const double sl = vectorLength(sun_position);
        const std::array<double,3> su = { sun_position[0]/sl, sun_position[1]/sl, sun_position[2]/sl };
        const uint64_t c1 = call_index - 1, c2 = call_index - 2;
        if (call_index >= 2 && sd_sun_call_[c1 & 1u] == c1 && sd_sun_call_[c2 & 1u] == c2) {
            const auto& p1 = sd_sun_dir_[c1 & 1u]; const auto& p2 = sd_sun_dir_[c2 & 1u];
            auto ang = [](const std::array<double,3>& u, const std::array<double,3>& v) {
                const double cr[3] = { u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0] };
                return std::atan2(std::sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]), u[0]*v[0]+u[1]*v[1]+u[2]*v[2]); };
            const double t1 = ang(p1, su), t2 = ang(p2, p1);
            temporal_ok = t1 > 0.0 && t1 < 2.0 * M_PI / 180.0 && std::fabs(t1 - t2) <= 0.05 * std::max(t1, t2);
        }
        sd_sun_dir_[call_index & 1u] = su; sd_sun_call_[call_index & 1u] = call_index;
        if (!temporal_ok) sd_temporal_cold_calls_.fetch_add(1, std::memory_order_relaxed);
    }

    std::vector<uint8_t> eclipse_face(n, 0);
    // Per-thread class counters (summed into sd_counts_ after the loop: the same totals without a shared
    // atomic cache line per face) and, under PTM_SOLAR_CHORD_PROFILE, per-stage ray and time tallies.
    using SdClock = std::chrono::steady_clock;
    const bool prof = (chord_profile_ == 1);   // per-stage timers (overhead); 2 = per-call wall + counts only
    const auto t_call0 = SdClock::now();
    enum : int { kCull = 0, kScreenFull, kScreenZero, kScreenPartial, kColumns, kVerify, kFallback, kScreenTmp, kNStage };
    struct alignas(64) SdThreadTally {
        uint64_t below_plane = 0, sphere_cone = 0, full = 0, zero = 0, chord = 0, fb_noedge = 0, fb_disagree = 0,
                 fb_verify = 0, ref_grid = 0, rays = 0, adaptive_reduced = 0, adaptive_full = 0,
                 temporal_hit = 0, temporal_miss = 0, temporal_hit_rays = 0, temporal_miss_rays = 0;
        std::vector<float> dump;   // PTM_SOLAR_CHORD_DUMP: face, status, xa, y0, y1, y2 per partial face-frame
        uint64_t p_rays[kNStage] = {}, p_blocked[kNStage] = {}, p_faces[kNStage] = {}, p_noedge_clear = 0;
        double p_t[kNStage] = {}, p_emb[kNStage] = {};
    };
#ifdef _OPENMP
    std::vector<SdThreadTally> tally(static_cast<size_t>(std::max(1, omp_get_max_threads())));
#else
    std::vector<SdThreadTally> tally(1);
#endif
    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t i = 0; i < n; ++i) {
#ifdef _OPENMP
        SdThreadTally& L = tally[static_cast<size_t>(omp_get_thread_num())];
#else
        SdThreadTally& L = tally[0];
#endif
        int stage = kCull;
        SdClock::time_point t_mark;
        if (prof) t_mark = SdClock::now();
        // Close the current stage's wall interval and attribute it to bin `to` (profile only).
        auto profSplit = [&](int to) {
            if (!prof) return;
            const auto t = SdClock::now();
            L.p_t[to] += std::chrono::duration<double>(t - t_mark).count();
            t_mark = t;
        };
        const auto& fc = face_centers[i];
        const auto& fn = face_normals[i];
        std::array<double,3> sun_rel = { sun_pos_m[0]-fc[0], sun_pos_m[1]-fc[1], sun_pos_m[2]-fc[2] };
        const double sun_dist_m = vectorLength(sun_rel);
        if (sun_dist_m <= constants::EPSILON) continue;
        const std::array<double,3> s = { sun_rel[0]/sun_dist_m, sun_rel[1]/sun_dist_m, sun_rel[2]/sun_dist_m };
        const double sun_dist_n = sun_dist_m * (km_to_native / 1000.0);
        const double c0 = dotProduct(fn, s);
        const double sun_dist_km = sun_dist_m / 1000.0;
        double sa = constants::SUN_RADIUS / sun_dist_km; if (sa > 1.0) sa = 1.0;
        const double alpha = std::asin(sa);
        const double sun_dist_au = sun_dist_km / constants::KM_PER_AU;
        const double S = constants::SOLAR_CONSTANT / (sun_dist_au * sun_dist_au);
        auto shadow_or_zero = [&]() { return enable_shadow_flux_ ? calculateShadowFlux(fc, fn, sun_pos_m) : 0.0; };

        // 1a. whole disk below the face plane (same gate as legacy)
        if (c0 <= -std::sin(alpha)) {
            ++L.below_plane;
            direct_solar_values[i] = shadow_or_zero();
            if (prof) { ++L.p_faces[kCull]; profSplit(kCull); }
            continue;
        }
        // 1b. whole disk inside the body sphere's occluding cone (open meshes only)
        if (sphere_on) {
            const double rf = vectorLength(fc);
            if (rf > R_occ) {
                const std::array<double,3> down = { -fc[0]/rf, -fc[1]/rf, -fc[2]/rf };
                double cs = dotProduct(down, s); cs = std::max(-1.0, std::min(1.0, cs));
                const double theta = std::acos(cs);
                const double beta = std::asin(R_occ / rf);
                if (theta + alpha < beta - 1e-9) {
                    ++L.sphere_cone;
                    direct_solar_values[i] = shadow_or_zero();
                    if (prof) { ++L.p_faces[kCull]; profSplit(kCull); }
                    continue;
                }
            }
        }
        // Ray origin exactly as the legacy batch path derives it.
        const bool at_face = use_topo_selfskip_ || use_rise_eps_;
        const double eps_base = calculateSafeRayOffset(fc, fn);
        const double eps_n = at_face ? 0.0 : 2.0 * eps_base;
        const double eps_d = at_face ? 0.0 : 1.0 * eps_base;
        const std::array<double,3> ray_o = { fc[0] + fn[0]*eps_n + s[0]*eps_d,
                                             fc[1] + fn[1]*eps_n + s[1]*eps_d,
                                             fc[2] + fn[2]*eps_n + s[2]*eps_d };
        if (!primary_is_sun_ &&
            primaryDiskOverlap(ray_o, s, primary_pos_n, primary_radius_n, sun_dist_n, alpha)) {
            eclipse_face[i] = 1;   // legacy heavy path below
            if (prof) { ++L.p_faces[kCull]; profSplit(kCull); }
            continue;
        }

        uint64_t rays = 0;
        // The per-ray predicate: sphere, face plane, terrain.
        auto blockedDir = [&](const std::array<double,3>& d) -> bool {
            if (!(dotProduct(fn, d) > 0.0)) return true;
            if (sphere_on && dotProduct(fc, d) < 0.0) {
                double t1, t2;
                if (raySphereIntersect(fc, d, std::array<double,3>{0.0, 0.0, 0.0}, R_occ, t1, t2) &&
                    (t1 > 0.0 || t2 > 0.0)) return true;
            }
            ++rays;
            const std::array<double,3> o = { ray_o[0] + d[0]*eps_d, ray_o[1] + d[1]*eps_d, ray_o[2] + d[2]*eps_d };
            if (prof && use_rise_eps_) {
                const auto t0 = SdClock::now();
                const bool b = occludedRiseEps1(o, d, static_cast<int>(i), fn);
                L.p_emb[stage] += std::chrono::duration<double>(SdClock::now() - t0).count();
                ++L.p_rays[stage]; if (b) ++L.p_blocked[stage];
                return b;
            }
            if (use_rise_eps_) return occludedRiseEps1(o, d, static_cast<int>(i), fn);
            if (use_topo_selfskip_) {
                const auto occ = traceOccludedSelfSkip(std::vector<std::array<double,3>>(1, o),
                                                       std::vector<std::array<double,3>>(1, d),
                                                       std::vector<int>(1, static_cast<int>(i)));
                return !occ.empty() && occ[0] != 0;
            }
            return occludedOffsetCPU1(o, d);
        };
        // Limb-aligned frame: v = local vertical projected on the sky plane, u = v x s.
        std::array<double,3> vv{}, uu{};
        {
            const double rf = vectorLength(fc);
            bool ok = false;
            if (rf > 0.0) {
                const std::array<double,3> up = { fc[0]/rf, fc[1]/rf, fc[2]/rf };
                const double us = dotProduct(up, s);
                vv = { up[0]-us*s[0], up[1]-us*s[1], up[2]-us*s[2] };
                const double vl = vectorLength(vv);
                if (vl > 1e-9) { vv = { vv[0]/vl, vv[1]/vl, vv[2]/vl }; ok = true; }
            }
            if (!ok) { std::array<double,3> a, b; createCoordinateSystem(s, a, b); vv = b; }
            uu = crossProduct(vv, s);
        }
        const double ta = std::tan(alpha);
        auto dirXY = [&](double x, double y) {
            std::array<double,3> d = { s[0] + ta*(x*uu[0] + y*vv[0]), s[1] + ta*(x*uu[1] + y*vv[1]),
                                       s[2] + ta*(x*uu[2] + y*vv[2]) };
            const double l = vectorLength(d);
            return std::array<double,3>{ d[0]/l, d[1]/l, d[2]/l };
        };
        auto blockedXY = [&](double x, double y) { return blockedDir(dirXY(x, y)); };
        // Many directions at once, with blockedDir's answer for each. The free tests (face plane, body
        // sphere) run per direction as in blockedDir; the survivors go to Embree as 16-ray packets on the
        // default rise-epsilon filter path, else one by one through blockedDir. traced[k] says whether
        // direction k reached Embree; `rays` is NOT updated here (callers count the rays they would have
        // traced sequentially, so the provenance ray total is unchanged).
        // blockedDir's ray-free part: at/below the face plane, or into the body sphere.
        auto freeBlocked = [&](const std::array<double,3>& d) -> bool {
            if (!(dotProduct(fn, d) > 0.0)) return true;
            if (sphere_on && dotProduct(fc, d) < 0.0) {
                double t1, t2;
                if (raySphereIntersect(fc, d, std::array<double,3>{0.0, 0.0, 0.0}, R_occ, t1, t2) &&
                    (t1 > 0.0 || t2 > 0.0)) return true;
            }
            return false;
        };
        auto blockedMany = [&](const std::array<double,3>* ds, int m, bool* out, bool* traced) {
            if (!packets) {
                for (int k = 0; k < m; ++k) {
                    const uint64_t r0 = rays;
                    out[k] = blockedDir(ds[k]);
                    traced[k] = (rays != r0);
                    rays = r0;
                }
                return;
            }
            for (int b = 0; b < m; b += 64) {
                const int nb = std::min(64, m - b);
                std::array<double,3> td[64]; int ti[64]; bool tb[64]; int nt = 0;
                for (int k = b; k < b + nb; ++k) {
                    traced[k] = false; out[k] = true;
                    if (freeBlocked(ds[k])) continue;
                    traced[k] = true; td[nt] = ds[k]; ti[nt] = k; ++nt;
                }
                if (nt == 0) continue;
                SdClock::time_point t0;
                if (prof) t0 = SdClock::now();
                occludedRiseEpsPacket(ray_o, td, nt, static_cast<int>(i), fn, tb, chord_packets_);
                if (prof) {
                    L.p_emb[stage] += std::chrono::duration<double>(SdClock::now() - t0).count();
                    L.p_rays[stage] += static_cast<uint64_t>(nt);
                }
                for (int j = 0; j < nt; ++j) { out[ti[j]] = tb[j]; if (prof && tb[j]) ++L.p_blocked[stage]; }
            }
        };
        const double Bx = ta * dotProduct(fn, uu), By = ta * dotProduct(fn, vv);
        const double P = 0.999;
        auto fullDisk = [&]() {
            return law.uniform ? std::max(0.0, ptm::disk::diskMeanCosAboveHorizon(c0, alpha))
                               : ptm::sdisk::fullDiskFraction(c0, Bx, By, law);
        };
        // chord_fallback_n_ rotated Hammersley samples (the legacy sampler's basis and per-face rotation), every ray
        // through the full predicate. Limb-darkened when a law is set. Kept one ray at a time, exactly as written in
        // edd3ca6: a chunked/packet form (tried 2026-11-07) changed the -ffast-math codegen of the sample direction
        // and flipped one grazing sample in 1.3e8 face-frames (AGT 72-h gate); the fallback is ~1% of chord time.
        auto hammersley64 = [&]() {
            std::array<double,3> u0, v0; createCoordinateSystem(s, u0, v0);
            const uint32_t seed = 0x9E3779B1u ^ uint32_t(i);
            std::array<double,3> ur, vr; rotateBasis(u0, v0, u01(seed) * 2.0 * M_PI, ur, vr);
            const double uoff = u01(seed ^ 0x85EBCA6Bu), voff = u01(seed ^ 0xC2B2AE35u);
            double sum = 0.0, wsum = 0.0;
            const uint32_t N = static_cast<uint32_t>(chord_fallback_n_);
            for (uint32_t k = 0; k < N; ++k) {
                double su, sv, dx, dy; hammersley(k, N, uoff, voff, su, sv); squareToConcentricDisk(su, sv, dx, dy);
                const double r2 = dx*dx + dy*dy;
                if (r2 > 1.0) continue;
                const double wl = law.uniform ? 1.0 : law(std::sqrt(std::max(0.0, 1.0 - r2)));
                wsum += wl;
                std::array<double,3> sd = { s[0] + sa*(dx*ur[0] + dy*vr[0]), s[1] + sa*(dx*ur[1] + dy*vr[1]),
                                            s[2] + sa*(dx*ur[2] + dy*vr[2]) };
                const double l = vectorLength(sd); sd = { sd[0]/l, sd[1]/l, sd[2]/l };
                if (!blockedDir(sd)) { const double c = dotProduct(fn, sd); if (c > 0.0) sum += c * wl; }
            }
            return wsum > 0.0 ? sum / wsum : 0.0;
        };
        // Column bisection at x: 0 clear, 1 blocked, 2 blocked below / visible above the edge, 3 inverted.
        auto column = [&](double x, double& ye) -> int {
            const double h = std::sqrt(std::max(0.0, 1.0 - x*x)) * 0.9999;
            const bool bl = blockedXY(x, -h), bh = blockedXY(x, h);
            if (bl == bh) { ye = bl ? h : -h; return bl ? 1 : 0; }
            double lo = -h, hi = h;
            for (int it = 0; it < 10; ++it) {
                const double m = 0.5 * (lo + hi);
                if (blockedXY(x, m) == bl) lo = m; else hi = m;
            }
            ye = 0.5 * (lo + hi);
            return bl ? 2 : 3;
        };
        // Temporal bracket (solar_disk_chord_temporal = delta > 0, results-changing): the column's edge is
        // predicted by extrapolating this face's fits from the two previous calls, the two ends of
        // [y_pred - delta, y_pred + delta] are traced, and if they bracket an edge of the expected
        // orientation the bisection runs inside the bracket, with enough halvings to end no wider than
        // column()'s final interval. Otherwise the full column(). Returns column()'s status codes.
        auto columnT = [&](double x, double ypred, bool bl_exp, double& ye) -> int {
            const uint64_t r_in = rays;
            const double h = std::sqrt(std::max(0.0, 1.0 - x*x)) * 0.9999;
            const double a = std::max(-h, ypred - chord_temporal_delta_), b = std::min(h, ypred + chord_temporal_delta_);
            if (b > a) {
                const bool ba = blockedXY(x, a), bb = blockedXY(x, b);
                if (ba == bl_exp && bb != bl_exp) {
                    double lo = a, hi = b;
                    const double target = 2.0 * h / 1024.0;
                    int it = 0;
                    while (hi - lo > target && it < 10) {
                        const double m = 0.5 * (lo + hi);
                        if (blockedXY(x, m) == bl_exp) lo = m; else hi = m;
                        ++it;
                    }
                    ye = 0.5 * (lo + hi);
                    ++L.temporal_hit; L.temporal_hit_rays += rays - r_in;
                    return bl_exp ? 2 : 3;
                }
            }
            ++L.temporal_miss;
            const int st = column(x, ye);
            L.temporal_miss_rays += rays - r_in;
            return st;
        };
        // This face's two previous fits, if both were chord fits of the last two calls with one orientation.
        bool have_hist = false; double yp[3] = {0.0, 0.0, 0.0}; bool bl_hist = false;
        if (temporal_ok) {
            const auto& h1 = sd_hist_[2 * i + ((call_index - 1) & 1u)];
            const auto& h2 = sd_hist_[2 * i + ((call_index - 2) & 1u)];
            if (h1.call == call_index - 1 && h2.call == call_index - 2 && h1.st == h2.st) {
                have_hist = true; bl_hist = (h1.st == 2);
                for (int c = 0; c < 3; ++c) yp[c] = 2.0 * h1.y[c] - h2.y[c];
            }
        }
        auto recordHist = [&](int st, double a0, double a1, double a2) {
            if (!temporal_on) return;
            auto& hn = sd_hist_[2 * i + (call_index & 1u)];
            hn.call = call_index; hn.st = static_cast<int8_t>(st);
            hn.y[0] = static_cast<float>(a1); hn.y[1] = static_cast<float>(a0); hn.y[2] = static_cast<float>(a2);
        };

        double f = 0.0;
        if (!reference) {
            // Probe screen (PTM-838): the center, chord_ring_n_[0] probes on the limb (r = 0.999) and
            // chord_ring_n_[1] at r = 0.6, offset by half a step. Full disk only if all are clear, zero only
            // if all are blocked; anything else goes to the chord. Every probe is traced (no short circuit).
            int nclear = 0, nprobe = 1;
            stage = kScreenTmp;
            // Probe positions and answers, kept for the adaptive check (first kScrKeep probes).
            constexpr int kScrKeep = 64;
            double scr_x[kScrKeep], scr_y[kScrKeep]; bool scr_b[kScrKeep]; int n_scr = 0;
            bool mixed_screen = false;
            {
                // The probes in the sequential order, in chunks of 64. With packets the screen stops at the
                // first 16-ray packet after which it has seen both a clear and a blocked probe: the class
                // (partial) is then decided and no later probe can change it. `rays` still counts every
                // probe the full screen traces (the free tests run for all of them), so the provenance
                // ray total is the rule's count. The adaptive check needs every probe, so it keeps all.
                const bool early = packets && chord_check_adaptive_n_ == 0;
                std::array<double,3> pd[64]; bool bk[64], tr[64]; int m = 0, nblk = 0;
                bool mixed = false;
                auto flush = [&]() {
                    if (!early) {
                        blockedMany(pd, m, bk, tr);
                        for (int j = 0; j < m; ++j) {
                            if (tr[j]) ++rays;
                            if (!bk[j]) ++nclear;
                            if (n_scr < kScrKeep) scr_b[n_scr++] = bk[j];
                        }
                        m = 0;
                        return;
                    }
                    std::array<double,3> td[64]; int nt = 0;
                    for (int j = 0; j < m; ++j) {
                        if (freeBlocked(pd[j])) ++nblk; else td[nt++] = pd[j];
                    }
                    rays += static_cast<uint64_t>(nt);
                    for (int b = 0; b < nt && !mixed; b += 16) {
                        const int nb = std::min(16, nt - b); bool tb[16];
                        SdClock::time_point t0;
                        if (prof) t0 = SdClock::now();
                        occludedRiseEpsPacket(ray_o, td + b, nb, static_cast<int>(i), fn, tb, chord_packets_);
                        if (prof) {
                            L.p_emb[stage] += std::chrono::duration<double>(SdClock::now() - t0).count();
                            L.p_rays[stage] += static_cast<uint64_t>(nb);
                        }
                        for (int j = 0; j < nb; ++j) {
                            if (tb[j]) { ++nblk; if (prof) ++L.p_blocked[stage]; } else ++nclear;
                        }
                        if (nclear > 0 && nblk > 0) mixed = true;
                    }
                    if (nclear > 0 && nblk > 0) mixed = true;
                    m = 0;
                };
                scr_x[0] = 0.0; scr_y[0] = 0.0;
                pd[m++] = dirXY(0.0, 0.0);
                for (int ring = 0; ring < 2; ++ring) {
                    const int nr = chord_ring_n_[ring];
                    const double rr = chord_ring_r_[ring], a0 = ring == 0 ? 0.0 : M_PI / std::max(1, nr);
                    for (int k = 0; k < nr; ++k, ++nprobe) {
                        const double a = a0 + k * (2.0 * M_PI / nr);
                        if (m == 64) flush();
                        if (nprobe < kScrKeep) { scr_x[nprobe] = rr * std::cos(a); scr_y[nprobe] = rr * std::sin(a); }
                        pd[m++] = dirXY(rr * std::cos(a), rr * std::sin(a));
                    }
                }
                flush();
                mixed_screen = mixed;
            }
            bool partial = false;
            if (mixed_screen) partial = true;
            else if (nclear == nprobe) { f = fullDisk(); ++L.full; }
            else if (nclear == 0) { f = 0.0; ++L.zero; }
            else partial = true;
            if (prof) {   // move the screen's tallies into its class bin
                const int to = partial ? kScreenPartial : (nclear == 0 ? kScreenZero : kScreenFull);
                L.p_rays[to] += L.p_rays[kScreenTmp]; L.p_blocked[to] += L.p_blocked[kScreenTmp];
                L.p_emb[to] += L.p_emb[kScreenTmp];
                L.p_rays[kScreenTmp] = L.p_blocked[kScreenTmp] = 0; L.p_emb[kScreenTmp] = 0.0;
                ++L.p_faces[to]; profSplit(to); stage = to;
            }
            if (partial) {
                double y0;
                stage = kColumns;
                int s0;
                if (have_hist) s0 = columnT(0.0, yp[1], bl_hist, y0);
                else s0 = column(0.0, y0);
                if (s0 < 2) {
                    if (prof) { ++L.p_faces[kColumns]; profSplit(kColumns); if (s0 == 0) ++L.p_noedge_clear; }
                    stage = kFallback;
                    f = hammersley64(); ++L.fb_noedge;
                    if (prof) { ++L.p_faces[kFallback]; profSplit(kFallback); }
                } else {
                    const double xa = 0.6 * std::sqrt(std::max(0.0, 1.0 - y0*y0));
                    double y1, y2;
                    int s1, s2;
                    if (have_hist && s0 == (bl_hist ? 2 : 3)) {
                        s1 = columnT(-xa, yp[0], bl_hist, y1); s2 = columnT(xa, yp[2], bl_hist, y2);
                    } else {
                        s1 = column(-xa, y1); s2 = column(xa, y2);
                    }
                    if (prof) { ++L.p_faces[kColumns]; profSplit(kColumns); }
                    if (s1 == s0 && s2 == s0) recordHist(s0, y0, y1, y2);
                    if (s1 != s0 || s2 != s0) {
                        stage = kFallback;
                        f = hammersley64(); ++L.fb_disagree;
                        if (prof) { ++L.p_faces[kFallback]; profSplit(kFallback); }
                    } else {
                        const double xs[3] = { -xa, 0.0, xa }, ys[3] = { y1, y0, y2 };
                        const int side = (s0 == 2) ? +1 : -1;
                        // Edge-consistency check: trace chord_verify_n_ points well away from the fitted edge
                        // (more than chord_verify_margin_ disk radii) where the face sees the Sun; any point on
                        // the wrong side of the fit means the 3-column edge does not describe this disk.
                        bool consistent = true;
                        stage = kVerify;
                        int vn = chord_verify_n_;
                        if (chord_check_adaptive_n_ > 0) {
                            // The screen probes against the fit, with the check's own rules (margin, face
                            // plane): all agree -> chord_check_adaptive_n_ check points, else the full check.
                            bool agree = true;
                            for (int j = 0; j < std::min(n_scr, nprobe) && agree; ++j) {
                                const double dx = scr_x[j], dy = scr_y[j];
                                const double e = (dx <= 0.0) ? y1 + (dx + xa) * (y0 - y1) / xa : y0 + dx * (y2 - y0) / xa;
                                if (std::fabs(dy - e) < chord_verify_margin_) continue;
                                if (!(c0 + Bx * dx + By * dy > 0.0)) continue;
                                const bool pvis = (side > 0) ? (dy > e) : (dy < e);
                                if (pvis == scr_b[j]) agree = false;
                            }
                            if (agree && n_scr == nprobe) { vn = chord_check_adaptive_n_; ++L.adaptive_reduced; }
                            else ++L.adaptive_full;
                        }
                        // Check points in k order, up to 128 per chunk. The chunk is traced as two packet
                        // groups, the points predicted visible and those predicted blocked (coherent lanes
                        // resolve together), then walked in k order: the walk stops at the first inconsistent
                        // point and counts only the rays up to it (the sequential loop's answer and count).
                        int k = 0;
                        while (k < vn && consistent) {
                            constexpr int kChunk = 128;
                            std::array<double,3> vd[kChunk]; bool pv[kChunk], bk[kChunk], tr[kChunk]; int m = 0;
                            for (; k < vn && m < kChunk; ++k) {
                                double su, sv, dx, dy;
                                hammersley(static_cast<uint32_t>(k), static_cast<uint32_t>(vn),
                                           u01(0x51ED270Bu ^ uint32_t(i)), u01(0x2C1B3C6Du ^ uint32_t(i)), su, sv);
                                squareToConcentricDisk(su, sv, dx, dy);
                                dx *= 0.98; dy *= 0.98;
                                const double e = (dx <= 0.0) ? y1 + (dx + xa) * (y0 - y1) / xa : y0 + dx * (y2 - y0) / xa;
                                if (std::fabs(dy - e) < chord_verify_margin_) continue;
                                if (!(c0 + Bx * dx + By * dy > 0.0)) continue;
                                pv[m] = (side > 0) ? (dy > e) : (dy < e);
                                vd[m] = dirXY(dx, dy); ++m;
                            }
                            {
                                std::array<double,3> gd[kChunk]; int gi[kChunk]; bool gb[kChunk], gt[kChunk];
                                for (int pass = 0; pass < 2; ++pass) {
                                    int g = 0;
                                    for (int j = 0; j < m; ++j)
                                        if (pv[j] == (pass == 0)) { gd[g] = vd[j]; gi[g] = j; ++g; }
                                    blockedMany(gd, g, gb, gt);
                                    for (int j = 0; j < g; ++j) { bk[gi[j]] = gb[j]; tr[gi[j]] = gt[j]; }
                                }
                            }
                            for (int j = 0; j < m; ++j) {
                                if (tr[j]) ++rays;
                                if (pv[j] == bk[j]) { consistent = false; break; }
                            }
                        }
                        if (prof) { ++L.p_faces[kVerify]; profSplit(kVerify); }
                        if (!chord_dump_dir_.empty())
                            L.dump.insert(L.dump.end(), { static_cast<float>(i), consistent ? 1.0f : 2.0f,
                                                          static_cast<float>(xa), static_cast<float>(y0),
                                                          static_cast<float>(y1), static_cast<float>(y2) });
                        if (consistent) {
                            stage = kColumns;   // the edge integral is charged to the chord fit
                            f = ptm::sdisk::chordFraction(c0, Bx, By, xs, ys, 3, side, law);
                            ++L.chord;
                        } else {
                            stage = kFallback;
                            f = hammersley64(); ++L.fb_verify;
                            if (prof) { ++L.p_faces[kFallback]; profSplit(kFallback); }
                        }
                    }
                }
            }
        } else {
            // Screen: 9 probes, a 32-point limb ring at r = 0.999 and a 16-point ring at r = 0.7.
            int nclear = 0, ntot = 0;
            auto probe = [&](double x, double y) { ++ntot; if (!blockedXY(x, y)) ++nclear; };
            probe(0.0, 0.0);
            for (int k = 0; k < 8; ++k) { const double a = k * M_PI / 4.0; probe(P*std::cos(a), P*std::sin(a)); }
            for (int k = 0; k < 32; ++k) { const double a = (k + 0.5) * M_PI / 16.0; probe(P*std::cos(a), P*std::sin(a)); }
            for (int k = 0; k < 16; ++k) { const double a = (k + 0.25) * M_PI / 8.0; probe(0.7*std::cos(a), 0.7*std::sin(a)); }
            if (nclear == ntot) {
                f = fullDisk(); ++L.full;
            } else {
                // Stratified jittered grid, NG x NG cells over [-1,1]^2; each cell's jittered point that
                // falls inside the disk carries the cell's area. Deterministic jitter (face, call, cell).
                const int NG = 128;
                const double cell = 2.0 / NG, ca = cell * cell;
                const uint32_t base = hash32(static_cast<uint32_t>(i) * 0x9E3779B1u ^
                                             hash32(static_cast<uint32_t>(call_index) + 0x51ED270Bu));
                double acc = 0.0;
                for (int ax = 0; ax < NG; ++ax) {
                    for (int by = 0; by < NG; ++by) {
                        const uint32_t h = hash32(base ^ static_cast<uint32_t>(ax * NG + by) * 0x27D4EB2Fu);
                        const double x = -1.0 + cell * (ax + (h & 0xFFFFu) / 65536.0);
                        const double y = -1.0 + cell * (by + (h >> 16) / 65536.0);
                        const double r2 = x*x + y*y;
                        if (r2 >= 1.0) continue;
                        const auto d = dirXY(x, y);
                        const double w = dotProduct(fn, d);
                        if (!(w > 0.0)) continue;
                        if (blockedDir(d)) continue;
                        acc += w * (law.uniform ? 1.0 : law(std::sqrt(1.0 - r2)));
                    }
                }
                f = acc * ca / (M_PI * (law.uniform ? 1.0 : law.mean()));
                ++L.ref_grid;
            }
        }
        L.rays += rays;
        const double flux = S * f;
        direct_solar_values[i] = (flux > 0.0) ? flux : shadow_or_zero();
        if (prof) profSplit(stage == kScreenTmp ? kScreenFull : stage);
    }
    {
        SdThreadTally T;
        for (const auto& t : tally) {
            T.below_plane += t.below_plane; T.sphere_cone += t.sphere_cone; T.full += t.full; T.zero += t.zero;
            T.chord += t.chord; T.fb_noedge += t.fb_noedge; T.fb_disagree += t.fb_disagree;
            T.fb_verify += t.fb_verify; T.ref_grid += t.ref_grid; T.rays += t.rays;
            T.adaptive_reduced += t.adaptive_reduced; T.adaptive_full += t.adaptive_full;
            T.temporal_hit += t.temporal_hit; T.temporal_miss += t.temporal_miss;
            T.temporal_hit_rays += t.temporal_hit_rays; T.temporal_miss_rays += t.temporal_miss_rays;
            for (int k = 0; k < kNStage; ++k) {
                T.p_rays[k] += t.p_rays[k]; T.p_blocked[k] += t.p_blocked[k]; T.p_faces[k] += t.p_faces[k];
                T.p_t[k] += t.p_t[k]; T.p_emb[k] += t.p_emb[k];
            }
            T.p_noedge_clear += t.p_noedge_clear;
        }
        const auto mo = std::memory_order_relaxed;
        sd_counts_.below_plane.fetch_add(T.below_plane, mo); sd_counts_.sphere_cone.fetch_add(T.sphere_cone, mo);
        sd_counts_.full.fetch_add(T.full, mo); sd_counts_.zero.fetch_add(T.zero, mo);
        sd_counts_.chord.fetch_add(T.chord, mo); sd_counts_.fb_noedge.fetch_add(T.fb_noedge, mo);
        sd_counts_.fb_disagree.fetch_add(T.fb_disagree, mo); sd_counts_.fb_verify.fetch_add(T.fb_verify, mo);
        sd_counts_.ref_grid.fetch_add(T.ref_grid, mo); sd_counts_.rays.fetch_add(T.rays, mo);
        sd_counts_.adaptive_reduced.fetch_add(T.adaptive_reduced, mo);
        sd_counts_.adaptive_full.fetch_add(T.adaptive_full, mo);
        sd_counts_.temporal_hit.fetch_add(T.temporal_hit, mo); sd_counts_.temporal_miss.fetch_add(T.temporal_miss, mo);
        if (!chord_dump_dir_.empty()) {
            std::ostringstream fnm; fnm << chord_dump_dir_ << "/chordfit_" << std::setw(6) << std::setfill('0') << call_index << ".f32";
            std::ofstream df(fnm.str(), std::ios::binary);
            for (const auto& t : tally) df.write(reinterpret_cast<const char*>(t.dump.data()), t.dump.size() * sizeof(float));
            if (!df) std::cerr << "[solar-disk] WARNING: could not write " << fnm.str() << std::endl;
        }
        if (chord_profile_ != 0) {
            // One line per call (frame). Times are thread-seconds; emb = inside rtcOccluded1 (incl. the
            // filter callback); host = stage time minus emb. The tally does not cover the eclipse subset.
            static const char* names[kNStage] = { "cull", "screen_full", "screen_zero", "screen_partial",
                                                  "columns", "verify", "fallback", "tmp" };
            std::ostringstream o;
            o << std::setprecision(6) << "[solar-disk-prof] call=" << call_index << " n=" << n
              << " wall_s=" << std::chrono::duration<double>(SdClock::now() - t_call0).count()
              << " below=" << T.below_plane << " cone=" << T.sphere_cone << " full=" << T.full
              << " zero=" << T.zero << " chord=" << T.chord << " fb_noedge=" << T.fb_noedge
              << " fb_noedge_clear=" << T.p_noedge_clear << " fb_disagree=" << T.fb_disagree
              << " fb_verify=" << T.fb_verify << " tp_hit=" << T.temporal_hit << " tp_hit_rays=" << T.temporal_hit_rays
              << " tp_miss=" << T.temporal_miss << " tp_miss_rays=" << T.temporal_miss_rays;
            for (int k = 0; k < kScreenTmp; ++k)
                o << " " << names[k] << "=" << T.p_faces[k] << "/" << T.p_rays[k] << "/" << T.p_blocked[k]
                  << "/" << T.p_t[k] << "/" << T.p_emb[k];
            std::cout << o.str() << std::endl;
        }
    }

    // Eclipse faces: the legacy heavy path for those face ids only. It reads the full arrays by real
    // face id (self-skip / rise-epsilon source primitive, sample-rotation seed), so each eclipse face
    // gets exactly the value a legacy-scheme run gives it. Before PTM-1053 this passed a compacted
    // copy, and the subset position stood in for the face id: under rise-epsilon with
    // PTM_ILLUM_RISE_HABS=0 or topological self-skip, about half of the eclipse faces hit their own
    // triangle and read 0.
    std::vector<size_t> ecl;
    for (size_t i = 0; i < n; ++i) if (eclipse_face[i]) ecl.push_back(i);
    if (!ecl.empty()) {
        sd_counts_.eclipse_legacy.fetch_add(ecl.size(), std::memory_order_relaxed);
        if (!law.uniform) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true))
                std::cerr << "[solar-disk] WARNING: eclipse face-frames (the primary overlaps the solar disk) "
                             "keep the legacy heavy path, which samples a UNIFORM disk; solar_limb_darkening = "
                          << solar_limb_darkening_ << " is not applied to them (count in provenance.txt)."
                          << std::endl;
        }
        calculateDirectSolarBatchLegacy(face_centers, face_normals, ecl, sun_position, primary_position,
                                        direct_solar_values, num_samples);
    }
}

// CPU Embree occlusion for one offset-path ray: the arithmetic of traceOccluded's CPU branch, without
// its GPU dispatch (a solar-disk scheme must never mix CPU and GPU rays inside one face's disk).
bool IlluminationModel::occludedOffsetCPU1(const std::array<double, 3>& origin,
                                           const std::array<double, 3>& direction) const {
    if (!embree_scene_) return false;
    const std::array<double,3> org_local_d = {
        origin[0] - (scene_has_offset_ ? scene_origin_offset_[0] : 0.0),
        origin[1] - (scene_has_offset_ ? scene_origin_offset_[1] : 0.0),
        origin[2] - (scene_has_offset_ ? scene_origin_offset_[2] : 0.0) };
    const double dl = std::sqrt(direction[0]*direction[0] + direction[1]*direction[1] + direction[2]*direction[2]);
    const double inv_dl = (dl > 0.0) ? (1.0 / dl) : 1.0;
    RTCRay ray{};
    ray.org_x = static_cast<float>(org_local_d[0]);
    ray.org_y = static_cast<float>(org_local_d[1]);
    ray.org_z = static_cast<float>(org_local_d[2]);
    ray.dir_x = static_cast<float>(direction[0] * inv_dl);
    ray.dir_y = static_cast<float>(direction[1] * inv_dl);
    ray.dir_z = static_cast<float>(direction[2] * inv_dl);
    ray.tnear = tnearForLocalOrigin(org_local_d);
    ray.tfar  = 1.0e30f;
    ray.mask  = 0xFFFFFFFFu;
    ray.flags = 0;
    ray.time  = 0.0f;
    RTCOccludedArguments args;
    rtcInitOccludedArguments(&args);
    args.flags = RTC_RAY_QUERY_FLAG_INCOHERENT;
    rtcOccluded1(embree_scene_, &ray, &args);
    return ray.tfar < 0.0f;
}


// Calculate safe ray offset based on face center and normal
double IlluminationModel::calculateSafeRayOffset(
    const std::array<double, 3>& face_center, 
    const std::array<double, 3>& /*face_normal*/) const 
{
    // Scale-aware offset in meters: robust across global meshes and DEM roughness.
    // The radius MUST be measured in the same recentered frame the Embree/BVH scene
    // lives in (scene_origin_offset_ is subtracted in initializeScene), exactly as the
    // sibling estimate_tnear lambda in traceOccluded does. Using the raw selenocentric
    // center here inflated the offset ~175x (1.74 m vs ~1 cm) on lunar meshes, lifting
    // grazing-sun shadow rays ~3.5 m and lowering a 200 m-distant rim's apparent horizon
    // by ~1 deg -> spurious illumination of permanently-shadowed crater floors.
    const std::array<double, 3> c_local = {
        face_center[0] - (scene_has_offset_ ? scene_origin_offset_[0] : 0.0),
        face_center[1] - (scene_has_offset_ ? scene_origin_offset_[1] : 0.0),
        face_center[2] - (scene_has_offset_ ? scene_origin_offset_[2] : 0.0)
    };
    const double r = vectorLength(c_local);                         // local radius [m]
    const double ulp = std::numeric_limits<double>::epsilon() * r;  // machine epsilon scaled
    const double scaled = std::max(1e-6 * r, 0.01);                 // 1 ppm of radius, min 1 cm
    return std::max(16.0 * ulp, scaled);
}

std::array<double, 3> IlluminationModel::vectorSubtract(
    const std::array<double, 3>& v1,
    const std::array<double, 3>& v2) {
    return {{
        v1[0] - v2[0],
        v1[1] - v2[1],
        v1[2] - v2[2]
    }};
}

std::array<double, 3> IlluminationModel::crossProduct(
    const std::array<double, 3>& v1,
    const std::array<double, 3>& v2) const {
    return {{
        v1[1] * v2[2] - v1[2] * v2[1],
        v1[2] * v2[0] - v1[0] * v2[2],
        v1[0] * v2[1] - v1[1] * v2[0]
    }};
}

double IlluminationModel::vectorLength(const std::array<double, 3>& v) const {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

bool IlluminationModel::raySphereIntersect(
    const std::array<double, 3>& ray_origin,
    const std::array<double, 3>& ray_direction,
    const std::array<double, 3>& sphere_center,
    double sphere_radius,
    double& t1,
    double& t2) {
    
    // Compute relative position of sphere to ray origin
    std::array<double, 3> rel_pos = {{
        ray_origin[0] - sphere_center[0],
        ray_origin[1] - sphere_center[1],
        ray_origin[2] - sphere_center[2]
    }};
    
    // Ray-sphere intersection coefficients
    double b = 2.0 * (ray_direction[0] * rel_pos[0] + 
                     ray_direction[1] * rel_pos[1] + 
                     ray_direction[2] * rel_pos[2]);
    
    double c = rel_pos[0] * rel_pos[0] +
               rel_pos[1] * rel_pos[1] + 
               rel_pos[2] * rel_pos[2] - 
               sphere_radius * sphere_radius;
    
    double discriminant = b*b - 4.0*c;
    
    if (discriminant > 0.0) {
        t1 = (-b - std::sqrt(discriminant)) / 2.0;
        t2 = (-b + std::sqrt(discriminant)) / 2.0;
        return true;
    }
    
    t1 = t2 = 0.0;
    return false;
}

void IlluminationModel::createCoordinateSystem(
    const std::array<double, 3>& direction,
    std::array<double, 3>& u,
    std::array<double, 3>& v) {
    
    // Choose a suitable up vector for creating the basis
    std::array<double, 3> up = {0.0, 0.0, 1.0};
    
    // If direction is nearly parallel to up, use a different up vector
    if (std::abs(direction[2]) > 0.9) {
        up = {0.0, 1.0, 0.0};
    }
    
    // Implement cross product directly instead of calling member function
    u[0] = up[1] * direction[2] - up[2] * direction[1];
    u[1] = up[2] * direction[0] - up[0] * direction[2];
    u[2] = up[0] * direction[1] - up[1] * direction[0];
    
    // Normalize directly
    double len = std::sqrt(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]);
    if (len > constants::EPSILON) {
        u[0] /= len;
        u[1] /= len;
        u[2] /= len;
    }
    
    // Second cross product directly
    v[0] = direction[1] * u[2] - direction[2] * u[1];
    v[1] = direction[2] * u[0] - direction[0] * u[2];
    v[2] = direction[0] * u[1] - direction[1] * u[0];
}

// PTM-819: the direct-solar open-mesh body pre-check (calculateDirect*: the
// forward ray from fc along d must hit the R_occ sphere at t > 0), applied to one
// primary-disk direction. Same sphere, same criterion, same function; the caller
// applies the same gate (mesh_is_open_ && R_occ > 0). Out of line on purpose: the
// sweep below is sensitive to codegen under -ffast-math (see the REUSE note).
__attribute__((noinline))
bool IlluminationModel::primaryRayHitsBodySphere(const std::array<double, 3>& fc,
                                                 const std::array<double, 3>& d) const {
    if (fc[0]*d[0] + fc[1]*d[1] + fc[2]*d[2] >= 0.0) return false;  // a forward hit implies < 0
    const std::array<double, 3> body_center = {0.0, 0.0, 0.0};
    double tb1, tb2;
    if (!raySphereIntersect(fc, d, body_center, body_radius_occ_native_, tb1, tb2)) return false;
    return tb1 > 0.0 || tb2 > 0.0;
}

// The same sphere as a cone: from fc, R_occ covers every direction whose zenith
// angle exceeds pi - asin(R_occ/|fc|), which is exactly where the forward test
// above hits. A disk of angular radius alpha centered at zenith angle gamma spans
// [gamma - alpha, gamma + alpha]. Selects the faces the cull pass re-evaluates, and
// decides the one case no ray can (probe underflow with the disk behind the body).
__attribute__((noinline))
int IlluminationModel::primaryDiskBodyOverlap(const std::array<double, 3>& fc,
                                              const std::array<double, 3>& d,
                                              double sin_alpha) const {
    const double r = vectorLength(fc);
    if (!(r > 0.0)) return 0;
    const double cos_gamma = std::max(-1.0, std::min(1.0, (fc[0]*d[0] + fc[1]*d[1] + fc[2]*d[2]) / r));
    const double gamma = std::acos(cos_gamma);
    const double alpha = std::asin(std::max(0.0, std::min(1.0, sin_alpha)));
    const double cap_edge = M_PI - std::asin(std::min(1.0, body_radius_occ_native_ / r));
    // 1e-9 rad of slack on both sides: a disk this close to tangency counts as
    // straddling, so the per-ray test (not this cone) has the final say.
    constexpr double kSlack = 1.0e-9;
    if (gamma + alpha <= cap_edge - kSlack) return 0;
    if (gamma - alpha >= cap_edge + kSlack) return 2;
    return 1;
}

// Fills primary_body_class_ (0 clear, 1 straddling, 2 behind; see above) for
// every face whose disk is not already wholly below its own horizon plane, at
// the TRUE primary position. Returns the number of faces with class != 0.
size_t IlluminationModel::classifyPrimaryDiskBodyFaces(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<std::array<double, 3>>& face_normals,
    const std::array<double, 3>& primary_position, bool centers_in_meters) {
    const size_t nf = face_centers.size();
    primary_body_class_.assign(nf, 0);
    size_t n = 0;
    #pragma omp parallel for schedule(static) reduction(+:n)
    for (size_t i = 0; i < nf; ++i) {
        const std::array<double, 3> fc_km = centers_in_meters ? metersToKm(face_centers[i])
                                                              : face_centers[i];
        const std::array<double, 3> rel = {primary_position[0] - fc_km[0],
                                           primary_position[1] - fc_km[1],
                                           primary_position[2] - fc_km[2]};
        const double dist = vectorLength(rel);
        if (!(dist > constants::EPSILON)) continue;
        const std::array<double, 3> dir = {rel[0] / dist, rel[1] / dist, rel[2] / dist};
        const double sin_alpha = std::min(1.0, primary_radius_ / dist);
        if (dotProduct(face_normals[i], dir) <= -sin_alpha) continue;   // dark in both passes
        const int c = primaryDiskBodyOverlap(face_centers[i], dir, sin_alpha);
        primary_body_class_[i] = static_cast<uint8_t>(c);
        if (c != 0) ++n;
    }
    return n;
}

// ===========================================================================
// fractional visibility of the PRIMARY's finite disk.
//
// Both primary-flux paths used to decide visibility with ONE ray to the disk
// center and to zero the flux the instant cos(theta) <= 0. The primary is not a
// point -- Jupiter's angular RADIUS from Europa is 5.98 deg, Earth's from the
// Moon 0.95 deg -- so a crater rim sweeping across it switched a face between
// 100 % and 0 % with a hard step, and a face whose normal fell 0.1 deg past the
// primary's horizon lost all of it. The finite SOLAR disk already gets this
// treatment (:3727 uses the identical `cos_inc0 <= -sin(disk_ang)` criterion);
// this brings the primary paths level.
//
// The result is <cos theta> over the disk, eq. (8) of
// docs/primary-reflected-flux-derivation.md, factored as
//
//     <cos theta> = A(h, alpha) * V_terrain
//
//   A         analytic horizon clip, ptm::disk::diskMeanCosAboveHorizon.
//             EXACTLY cos(theta_0) when the whole disk is above the horizon, so
//             the arithmetic for those faces is bit-identical to the old code.
//   V_terrain cosine-weighted unoccluded fraction of the disk, from rays.
//
// Cost control (fast-path criterion, documented in the derivation note 7.3):
//   * whole disk below the horizon        -> 0, NO rays;
//   * no BVH at all                       -> analytic A, NO rays;
//   * 5-ray probe (center + 4 rim points, above-horizon directions only)
//     unanimous                           -> V_terrain = 1 or 0, no more rays;
//   * probe split                         -> PRIMARY_DISK_SAMPLES rays; see
//                                            primary_disk.h for the MEASURED
//                                            quantization that fixes the count.
//
// AUDITED 2026-08-14, because the escalation is the single most expensive thing
// the illumination phase does: under the default knobs the sampler at the
// bottom of the loop is reachable ONLY with 0 < probes_clear < probes_up, i.e.
// a genuinely SPLIT probe. Every other outcome -- disk below the horizon,
// A <= 0, no BVH, probe underflow, probe unanimously clear, probe unanimously
// blocked -- takes a `continue` above it. Fully-visible and fully-occluded
// faces therefore cost 5 rays, never PRIMARY_DISK_SAMPLES. The one override is
// PTM_PRIMARY_DISK_ALWAYS_SAMPLE=1, which disables the short-circuit on purpose
// so that arm is a true upper bound on the fast path's error; it is off by
// default, read once, and reported by the census. This function is also the
// only place in the ENGINE that reads PRIMARY_DISK_SAMPLES -- the one other
// reader anywhere is the standalone gate, tools/test_primary_disk.cpp.
//
// On a convex body (every icosphere) an above-horizon ray from an offset origin
// almost always escapes, so global meshes pay 5 rays per face instead of 1 and
// get the analytic horizon ramp for free. "Almost": measured on a Europa ico6
// global, 76 of 144 epochs escalate exactly 0 faces and the rest escalate 1 to
// 6 of 81,920 -- limb-grazing faces whose rim probes clip the body. Not zero,
// but ~5e-5 of the mesh.
//
// Results land in the memo members and are consumed by BOTH batch functions:
// visibility depends only on (mesh, primary position) -- not on the Sun -- and
// the two batches are always called back to back with the same arguments
// (:2223/:2251 and :3530/:3539), so one evaluation serves both. Both call sites
// are outside every OpenMP region, so the memo needs no lock.
// ===========================================================================
void IlluminationModel::updatePrimaryDiskVisibility(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<std::array<double, 3>>& face_normals,
    const std::array<double, 3>& primary_position,
    const std::array<double, 3>& sun_position) {

    const size_t num_faces = face_centers.size();

    if (primary_vis_key_n_ == num_faces &&
        primary_vis_key_centers_ == static_cast<const void*>(face_centers.data()) &&
        primary_vis_key_normals_ == static_cast<const void*>(face_normals.data()) &&
        primary_vis_key_pos_[0] == primary_position[0] &&
        primary_vis_key_pos_[1] == primary_position[1] &&
        primary_vis_key_pos_[2] == primary_position[2] &&
        primary_vis_key_sun_[0] == sun_position[0] &&
        primary_vis_key_sun_[1] == sun_position[1] &&
        primary_vis_key_sun_[2] == sun_position[2] &&
        primary_vis_mean_cos_.size() == num_faces) {
        return;                                   // memo hit
    }

    // The memo key is published only AFTER the loop completes: if the loop
    // throws, the next call must recompute rather than serve a half-filled
    // array (the two batch callers catch and zero-fill, which would otherwise
    // hide it).
    primary_vis_key_centers_ = nullptr;
    primary_vis_key_normals_ = nullptr;
    primary_vis_key_n_       = static_cast<size_t>(-1);
    primary_vis_mean_cos_.assign(num_faces, 0.0);
    primary_vis_dist_km_.assign(num_faces, 0.0);
    if (num_faces == 0) return;

    // ---- temporal reuse of the terrain factor (primary_disk.h) -------------
    // Everything in this block is geometry, never step counting: the lattice
    // cell is computed from the primary's position alone, so two runs that
    // reach the same epoch by different routes (one shot, chunked, warm
    // started) take the same branch here.
    const double reuse_fraction = primaryDiskReuseFraction();
    const bool reuse_enabled = (reuse_fraction > 0.0) && (primary_radius_ > 0.0);
    std::array<double, 3> ray_primary_position = primary_position;
    bool reuse_terrain = false;
    if (reuse_enabled) {
        const double cell = reuse_fraction * primary_radius_;   // km
        const std::array<long long, 3> cellid = {
            static_cast<long long>(std::llround(primary_position[0] / cell)),
            static_cast<long long>(std::llround(primary_position[1] / cell)),
            static_cast<long long>(std::llround(primary_position[2] / cell))
        };
        // The rays are cast at the lattice point, not at the true position.
        // That is what makes the cached V a function of the cell alone.
        ray_primary_position = { cellid[0] * cell, cellid[1] * cell, cellid[2] * cell };
        // Diagnostic: snap exactly as usual but never serve the cache. Running
        // a config with and without this must give BYTE-IDENTICAL output, and
        // that equality IS the chunk-invariance property -- it says the cached
        // V equals what any process would compute on entering the same cell,
        // so where a run's chunk boundaries fall cannot matter. Without it the
        // property is only an argument about the code.
        static const bool verify_no_cache = [](){
            const char* e = std::getenv("PTM_PRIMARY_DISK_REUSE_VERIFY");
            const bool on = e && std::atoi(e) != 0;
            if (on) {
                std::cerr << "[illumination] PTM_PRIMARY_DISK_REUSE_VERIFY=1: snapping the "
                          << "primary position as usual but recomputing the terrain factor "
                          << "every step (no cache hits). Slow; for the equivalence check only."
                          << std::endl;
            }
            return on;
        }();

        reuse_terrain = !verify_no_cache
                     && primary_vis_cell_valid_
                     && cellid == primary_vis_cell_
                     && primary_vis_terrain_.size() == num_faces
                     && primary_vis_terrain_centers_ == static_cast<const void*>(face_centers.data())
                     && primary_vis_terrain_normals_ == static_cast<const void*>(face_normals.data());
        if (!reuse_terrain) {
            primary_vis_cell_valid_ = false;   // published after the loop
            // NEGATIVE sentinel = "not evaluated in this cell yet", which is a
            // different statement from "evaluated, and nothing blocks it"
            // (V = 1). Conflating the two was a real bug: a face whose TRUE
            // horizon clip is <= 0 exits above the ray section, so the sweep
            // that owns the cell never fills it in, and a later step in the
            // same cell -- where the true position has drifted just enough to
            // lift the disk -- would then read a 1 that no ray ever supported.
            // Caught by PTM_PRIMARY_DISK_REUSE_VERIFY, not by inspection.
            primary_vis_terrain_.assign(num_faces, -1.0);
            primary_vis_cell_ = cellid;
        }
    } else {
        primary_vis_cell_valid_ = false;
        primary_vis_terrain_.clear();
    }

    // Same |face_center| > 10000 unit discriminator the rest of this file uses
    // (the mesh length-unit guard makes it visible and refuses the ambiguous cases at startup).
    const bool centers_in_meters = (vectorLength(face_centers[0]) > 10000.0);
    const double km_to_native = centers_in_meters ? 1000.0 : 1.0;

    static const bool always_sample = [](){
        const char* e = std::getenv("PTM_PRIMARY_DISK_ALWAYS_SAMPLE");
        return e && std::atoi(e) != 0;
    }();
    // Opt-in branch census. Without it there is no way to tell from a run's
    // outputs whether the escalation path ever fired, and "it must have" is not
    // evidence.
    static const bool report_stats = [](){
        const char* e = std::getenv("PTM_PRIMARY_DISK_STATS");
        return e && std::atoi(e) != 0;
    }();
    // ---- per-face ray budget (primary_disk.h) ------------------------------
    // OFF only by explicit opt-out or by the ALWAYS_SAMPLE upper-bound arm,
    // which has to keep meaning "always sample" or it stops being an upper
    // bound on the fast path's error.
    static const bool budget_opt_out = [](){
        const char* e = std::getenv("PTM_PRIMARY_DISK_BUDGET");
        const bool off = e && std::atoi(e) == 0;
        if (off) {
            std::cerr << "[illumination] PTM_PRIMARY_DISK_BUDGET=0: the per-face "
                         "primary-disk ray budget is DISABLED; every escalating face "
                         "gets " << ptm::disk::PRIMARY_DISK_SAMPLES
                      << " rays. THIS CHANGES RESULTS (back to the pre-2026-08-16 "
                         "behavior)." << std::endl;
        }
        return off;
    }();
    if (!budget_opt_out && !always_sample && !primary_budget_configured_) {
        warnPrimaryBudgetUnconfiguredOnce();
    }
    const bool budget_on = !budget_opt_out && !always_sample
                        && (primary_budget_eps_sigma_ > 0.0);
    const double budget_eps_sigma  = primary_budget_eps_sigma_;
    const double budget_floor_flux = primary_budget_floor_flux_;

    // PTM-819: the open-mesh body sphere culls primary-disk rays exactly as it
    // culls the direct Sun. Without it an open patch has nothing below its own
    // terrain, so a face tilted toward a primary that has set below the limb
    // sees it through the body. Closed meshes: off (Embree self-occludes).
    const bool body_cull = primary_disk_body_cull_ && mesh_is_open_
                        && body_radius_occ_native_ > 0.0;
    if (!primary_disk_body_cull_announced_) {
        primary_disk_body_cull_announced_ = true;
        if (!primary_disk_body_cull_) {
            std::cerr << "[illumination] WARNING: illumination.primary_disk_body_cull = false: "
                         "primary-disk rays are NOT tested against the body sphere (pre-PTM-819 "
                         "behavior). On an open patch a face tilted toward a primary below the "
                         "limb receives its IR and reflected light through the body. THIS "
                         "CHANGES RESULTS; use only to reproduce pre-fix runs." << std::endl;
        } else {
            std::cout << "[illumination] primary-disk body cull: "
                      << (body_cull ? "ON (open mesh; R_occ, same test as the direct Sun)"
                                    : (mesh_is_open_ ? "inactive (no R_occ)"
                                                     : "inactive (closed mesh: Embree self-occludes)"))
                      << std::endl;
        }
    }

    size_t n_below = 0, n_full = 0, n_dark = 0, n_sampled = 0;
    // Census of the ladder: one bucket per rung plus the "budget unreachable,
    // kept PRIMARY_DISK_SAMPLES" bucket, and the actual ray count. Without the
    // ray count the census cannot be checked against a stopwatch.
    std::array<size_t, ptm::disk::PRIMARY_DISK_NUM_TIERS> n_tier{};
    size_t n_capped = 0, n_rays = 0;
    primary_disk_body_epoch_rays_ = 0;   // PTM-819: rays the body sphere blocked this epoch
    // Horizon-clip accounting: faces whose analytic clip A is POSITIVE but which end
    // at zero anyway, and why. On a closed convex mesh the limb legitimately
    // blocks grazing rays, so this is not expected to be zero -- but it must be
    // attributable to rays, never to a probe that simply missed the crescent.
    size_t n_zero_by_rays = 0, n_probe_underflow = 0;
    size_t n_reused = 0;

    const uint32_t N_SAMP = ptm::disk::PRIMARY_DISK_SAMPLES;

    // The face sweep is instantiated TWICE, on a compile-time REUSE flag, and
    // dispatched once per call. That is not style: with reuse compiled out the
    // loop body is character for character the pre-reuse code, so the compiler
    // emits the same contractions and the same rounding. Carrying the flag as
    // a runtime bool instead -- three loop-invariant branches and one extra
    // captured variable, no arithmetic change whatsoever -- was enough to move
    // illumination/primary_ir by ~1e-17 W/m^2 on 43 of 260 lunar output files
    // under -ffast-math. Measured, twice, before this was written.
    // PTM-819: CULL is a second compile-time flag, and it is never mixed into the
    // main sweep. The main sweep (CULL = false) is the pre-fix loop exactly; a
    // second, CULL = true pass then re-evaluates ONLY the faces whose disk reaches
    // the body (primary_body_class_ != 0), with every probe and sample ray tested
    // against R_occ. Measured: a runtime flag in the loop moved closed-mesh
    // outputs by ~1 ulp, and a single CULL instantiation over every face moved
    // untouched open-mesh faces by 1 ulp. Two passes keep every face the cull
    // cannot touch bit-identical to the pre-fix engine by construction.
    auto sweep = [&](auto reuse_tag, auto cull_tag) {
    constexpr bool REUSE = decltype(reuse_tag)::value;
    constexpr bool CULL = decltype(cull_tag)::value;
    size_t n_below_l = 0, n_full_l = 0, n_dark_l = 0, n_sampled_l = 0;
    size_t n_zero_by_rays_l = 0, n_probe_underflow_l = 0, n_reused_l = 0;
    size_t n_capped_l = 0, n_rays_l = 0;
    size_t nt0 = 0, nt1 = 0, nt2 = 0, nt3 = 0, nt4 = 0, nt5 = 0;
    static_assert(ptm::disk::PRIMARY_DISK_NUM_TIERS == 6,
                  "the census reduction below names one accumulator per rung");
    #pragma omp parallel for schedule(dynamic) \
        reduction(+:n_below_l, n_full_l, n_dark_l, n_sampled_l, \
                    n_zero_by_rays_l, n_probe_underflow_l, n_reused_l, \
                    n_capped_l, n_rays_l, nt0, nt1, nt2, nt3, nt4, nt5)
    for (size_t i = 0; i < num_faces; ++i) {
        const auto& fn = face_normals[i];
        if constexpr (CULL) {                                   // PTM-819 pass: flagged faces only;
            if (primary_body_class_[i] == 0) continue;          // every dark exit below is a bare
            primary_vis_mean_cos_[i] = 0.0;                     // continue, so clear pass 1's value
        }

        std::array<double, 3> fc_km = centers_in_meters
            ? metersToKm(face_centers[i]) : face_centers[i];

        const std::array<double, 3> rel = {
            primary_position[0] - fc_km[0],
            primary_position[1] - fc_km[1],
            primary_position[2] - fc_km[2]
        };
        const double dist = vectorLength(rel);
        if (dist <= constants::EPSILON) continue;
        primary_vis_dist_km_[i] = dist;

        const std::array<double, 3> dir = { rel[0]/dist, rel[1]/dist, rel[2]/dist };
        const double c0 = dotProduct(fn, dir);

        double sin_alpha = primary_radius_ / dist;
        if (sin_alpha > 1.0) sin_alpha = 1.0;          // degenerate: inside the primary
        const double alpha = std::asin(sin_alpha);

        // Whole disk below the face's own horizon plane -> no flux, no rays.
        if (c0 <= -sin_alpha) { ++n_below_l; continue; }

        // The horizon clip is closed-form and is ALWAYS evaluated at the true
        // position -- reuse never freezes the primary's rise and set, only the
        // terrain factor that multiplies it.
        const double A = ptm::disk::diskMeanCosAboveHorizon(c0, alpha);
        if (A <= 0.0) { ++n_below_l; continue; }

        if (!embree_scene_) {                          // no BVH -> nothing occludes
            primary_vis_mean_cos_[i] = A;
            ++n_full_l;
            continue;
        }

        // ---- per-face ray budget (primary_disk.h) --------------------------
        // F_full is what a FULLY VISIBLE disk delivers to this face: the same
        // two photometric models the two batch functions apply downstream,
        // evaluated at mean_cos = A, so the budget prices the exact quantity a
        // visibility error moves. Calling them rather than restating them is
        // deliberate -- a second copy of the Lambert sphere is how the primary/eclipse fallbacks
        // happened. The reflected half is counted only when the run actually
        // delivers it.
        uint32_t n_samp_face = N_SAMP;
        bool budget_unreachable = false;
        if (budget_on) {
            double f_full = calculatePrimaryHeating(A, dist);
            if (include_primary_reflection_) {
                f_full += calculatePrimaryReflectedLight(
                    A, dir, sun_position, primary_position, dist);
            }
            const double dv_allowed = ptm::disk::primaryDiskAllowedVisibilityError(
                f_full, budget_floor_flux, budget_eps_sigma);
            n_samp_face = ptm::disk::primaryDiskSamplesForAllowedError(dv_allowed);
            budget_unreachable = (dv_allowed <
                ptm::disk::PRIMARY_DISK_TIERS[ptm::disk::PRIMARY_DISK_NUM_TIERS-1]
                    .worst_visibility_error);
            if constexpr (CULL) {                                   // PTM-819: the disk reaches
                if (n_samp_face == 0)                               // the body, so the no-ray
                    n_samp_face = ptm::disk::PRIMARY_DISK_PROBES;   // rung cannot apply: probe
            }
            if (n_samp_face == 0) {
                // This face could absorb dV = 1 -- the whole range -- inside the
                // kelvin budget. There is nothing a ray could tell it that is
                // worth the ray, so it takes the analytic clip and casts none,
                // not even the probe. Bounded by construction: F_full here is
                // small enough that all of it is worth < the budget.
                //
                // It does NOT write the reuse cache. V = 1 here is an
                // affordability statement about THIS step's A, not a terrain
                // measurement, and A is recomputed from the true primary
                // position every step: a later step in the same lattice cell,
                // with A grown enough to need rays, would otherwise read a 1
                // that no ray supports. That is the exact bug the negative
                // "not evaluated" sentinel exists to prevent
                // (PTM_PRIMARY_DISK_REUSE_VERIFY caught it once already).
                primary_vis_mean_cos_[i] = A;
                ++n_full_l;
                ++nt0;
                continue;
            }
        }

        if constexpr (REUSE) {
            if (reuse_terrain) {
                const double v_cached = primary_vis_terrain_[i];
                if (v_cached >= 0.0) {                 // cached V, no rays
                    primary_vis_mean_cos_[i] = A * v_cached;
                    ++n_reused_l;
                    continue;
                }
                // Not evaluated in this cell yet -- fall through and evaluate
                // it now, at the SAME snapped position the cell's first sweep
                // would have used, and cache it. The value is therefore the
                // same whenever it is first asked for, which is what makes the
                // whole scheme independent of where a run's chunk boundaries
                // fall.
            }
        }

        // The rays below are cast at ray_primary_position. With reuse compiled
        // out that IS the true position and these four names alias the values
        // already computed above, so no second evaluation of the same formula
        // ever happens on the default path.
        double ray_dist = dist;
        std::array<double, 3> ray_dir = dir;
        double ray_c0 = c0;
        double ray_sin_alpha = sin_alpha;
        if constexpr (REUSE) {
            const std::array<double, 3> ray_rel = {
                ray_primary_position[0] - fc_km[0],
                ray_primary_position[1] - fc_km[1],
                ray_primary_position[2] - fc_km[2]
            };
            ray_dist = vectorLength(ray_rel);
            if (ray_dist <= constants::EPSILON) {      // degenerate lattice point
                primary_vis_mean_cos_[i] = A;
                primary_vis_terrain_[i] = 1.0;
                ++n_full_l;
                continue;
            }
            ray_dir = { ray_rel[0]/ray_dist, ray_rel[1]/ray_dist, ray_rel[2]/ray_dist };
            ray_c0 = dotProduct(fn, ray_dir);
            ray_sin_alpha = primary_radius_ / ray_dist;
            if (ray_sin_alpha > 1.0) ray_sin_alpha = 1.0;
        }

        const double safe_offset = calculateSafeRayOffset(face_centers[i], fn);
        const std::array<double, 3> ray_origin_local = {
            face_centers[i][0] + fn[0]*safe_offset - (scene_has_offset_ ? scene_origin_offset_[0] : 0.0),
            face_centers[i][1] + fn[1]*safe_offset - (scene_has_offset_ ? scene_origin_offset_[1] : 0.0),
            face_centers[i][2] + fn[2]*safe_offset - (scene_has_offset_ ? scene_origin_offset_[2] : 0.0)
        };
        // Stop the ray at the primary's near surface, exactly as the single
        // center ray did. Mesh-native units.
        const float tfar_dist = static_cast<float>((ray_dist - primary_radius_) * km_to_native);

        // the probe basis is oriented to the HORIZON, not arbitrarily.
        // u points along the horizon gradient, so probe (+1, 0) is the disk's
        // HIGHEST point. With an arbitrary basis (createCoordinateSystem) all
        // five probes can miss a thin above-horizon crescent, probes_up comes
        // back 0, and the face is zeroed even though the analytic clip A says
        // it is lit -- measured at 10851 of 1082503 A>0 face-steps on the
        // Europa arm before this fix.
        std::array<double, 3> u, v;
        {
            std::array<double, 3> up = { fn[0] - ray_c0*ray_dir[0],
                                         fn[1] - ray_c0*ray_dir[1],
                                         fn[2] - ray_c0*ray_dir[2] };
            const double ul = vectorLength(up);
            if (ul > 1.0e-12) {
                u = { up[0]/ul, up[1]/ul, up[2]/ul };
                v = crossProduct(ray_dir, u);      // orthonormal: |dir x u| = 1
            } else {
                // fn parallel to dir: no horizon gradient exists, and the disk
                // is entirely above the horizon anyway (|c0| = 1), so any basis
                // will do.
                createCoordinateSystem(ray_dir, u, v);
            }
        }

        // Direction toward the disk point offset by (dx, dy) in units of the
        // disk's angular radius. Same construction (and same sin(alpha) scale)
        // as the solar-disk sampler at :3868.
        auto disk_dir = [&](double dx, double dy) {
            std::array<double, 3> sd = {
                ray_dir[0] + ray_sin_alpha*(dx*u[0] + dy*v[0]),
                ray_dir[1] + ray_sin_alpha*(dx*u[1] + dy*v[1]),
                ray_dir[2] + ray_sin_alpha*(dx*u[2] + dy*v[2])
            };
            const double l = vectorLength(sd);
            if (l > constants::EPSILON) { sd[0]/=l; sd[1]/=l; sd[2]/=l; }
            return sd;
        };

        // Visibility only: the caller reads a boolean and never touches u/v/Ng/
        // geomID, so this is an ANY-hit query, not a closest-hit one. It used
        // rtcIntersect1, which computes and writes the full hit record and
        // cannot stop at the first blocker; rtcOccluded1 is the query the rest
        // of this file already uses for exactly this question (:1186-1190). The ray
        // itself is unchanged field for field -- same origin, direction, tnear,
        // tfar, mask -- and rtcInitOccludedArguments defaults flags to
        // RTC_RAY_QUERY_FLAG_INCOHERENT, the same value :1188 sets explicitly,
        // so this is a query-kernel swap and nothing else. Both kernels answer
        // "is there a hit in [tnear, tfar]" from the same triangle intersector,
        // and the scene is built RTC_SCENE_FLAG_ROBUST (:413), which is the
        // mode in which Embree guarantees they agree. VERIFIED, not assumed:
        // every output file byte-identical across the swap on the lunar
        // polar patch, the Europa Pwyll patch and the Europa ico6 global (see
        // the commit message for the digests).
        auto occluded = [&](const std::array<double, 3>& sd) {
            if constexpr (CULL) {                                   // PTM-819
                if (primaryRayHitsBodySphere(face_centers[i], sd)) {
                    #pragma omp atomic
                    ++primary_disk_body_epoch_rays_;
                    return true;
                }
            }
            RTCRay ray{};
            ray.org_x = ray_origin_local[0];
            ray.org_y = ray_origin_local[1];
            ray.org_z = ray_origin_local[2];
            ray.dir_x = sd[0];
            ray.dir_y = sd[1];
            ray.dir_z = sd[2];
            ray.tnear = 1.0e-4f;
            ray.tfar  = tfar_dist;
            ray.mask  = 0xFFFFFFFF;
            ray.flags = 0;
            ray.time  = 0.0f;
            RTCOccludedArguments args;
            rtcInitOccludedArguments(&args);
            rtcOccluded1(embree_scene_, &ray, &args);
            return ray.tfar < 0.0f;                    // Embree's "occluded" flag
        };

        // ---- cheap probe: center + 4 rim points, above-horizon only ---------
        // The two cosine accumulators are the probe's own estimate of V, on the
        // same weighting the escalation uses. They are pure additions: no
        // control flow moved, and both short-circuits below still assign the
        // literals 1.0 and 0.0, so a unanimous probe is unaffected.
        uint32_t probes_up = 0, probes_clear = 0;
        double probe_w_total = 0.0, probe_w_clear = 0.0;
        for (uint32_t k = 0; k < ptm::disk::PRIMARY_DISK_PROBES; ++k) {
            double dx, dy;
            ptm::disk::probeOffset(k, dx, dy);
            const std::array<double, 3> sd = disk_dir(dx, dy);
            const double pw = dotProduct(fn, sd);
            if (pw <= 0.0) continue;                   // carries no flux anyway
            ++probes_up;
            probe_w_total += pw;
            if (!occluded(sd)) { ++probes_clear; probe_w_clear += pw; }
        }
        n_rays_l += probes_up;

        // Everything below is a SHORT-CIRCUIT of the sampler, so all of it is
        // gated on !always_sample: PTM_PRIMARY_DISK_ALWAYS_SAMPLE has to mean
        // "always sample", or the ALWAYS_SAMPLE arm is not an upper bound on
        // the fast path's error.
        if constexpr (CULL) {                                       // PTM-819: no probe up and
            if (!always_sample && probes_up == 0                    // the disk wholly behind the
                && primary_body_class_[i] == 2) {
                ++n_dark_l;                                         // body -> 0, not A
                ++n_zero_by_rays_l;
                // No reuse-cache write: this pass runs with REUSE off. A flagged face
                // is re-evaluated by this pass every epoch it stays flagged, so the
                // uncut cache value the main sweep left for it is never served.
                continue;
            }
        }
        if (!always_sample && probes_up == 0) {
            // With the horizon-oriented basis this is confined to a sliver of
            // width ~sin^3(alpha)/2 in cos(theta_0) at the very bottom of the
            // band (5.6e-4 of 0.208 at Jupiter/Europa), where the probe rim
            // sits at atan(sin alpha) rather than alpha and so falls just
            // short of the true rim. A is essentially zero there. Keep the
            // analytic value rather than discarding it -- "no probe above the
            // horizon" is absence of terrain evidence, not evidence of
            // blockage -- and say so once. It is NOT counted as n_below, so
            // the census stays comparable with the geometric count.
            warnPrimaryProbeUnderflowOnce();
            primary_vis_mean_cos_[i] = A;
            if constexpr (REUSE) primary_vis_terrain_[i] = 1.0;
            ++n_full_l;
            ++n_probe_underflow_l;
            continue;
        }
        if (!always_sample) {
            if (probes_up > 0 && probes_clear == probes_up) {
                primary_vis_mean_cos_[i] = A;          // fully visible
                if constexpr (REUSE) primary_vis_terrain_[i] = 1.0;
                ++n_full_l;
                continue;
            }
            if (probes_clear == 0) {
                ++n_dark_l;
                ++n_zero_by_rays_l;
                if constexpr (REUSE) primary_vis_terrain_[i] = 0.0;
                continue;                              // fully occluded -> 0
            }
        }
        ++n_sampled_l;

        // The probe is already paid for. A face whose budget covers the probe's
        // own worst error stops here and spends nothing further -- this is the
        // rung that most of a polar-site mesh lands on, and it is why the census's
        // "sampled" count and its RAY count no longer move together.
        if (n_samp_face == ptm::disk::PRIMARY_DISK_PROBES) {
            const double v_probe = (probe_w_total > 0.0)
                ? (probe_w_clear / probe_w_total) : 0.0;
            if (v_probe <= 0.0) ++n_zero_by_rays_l;
            // Not cached, for the same reason the no-ray rung is not: a probe
            // fraction is only good enough for the rung that asked for it, and
            // the cache is read by whatever rung comes next in the cell.
            primary_vis_mean_cos_[i] = A * v_probe;
            ++nt1;
            continue;
        }
        // Census bucket is looked up in the ladder rather than hard-coded on
        // the sample count, so editing the ladder cannot silently mislabel a
        // rung. Rungs 0 and 1 are the two no-extra-ray sentinels handled above.
        {
            int rung = ptm::disk::PRIMARY_DISK_NUM_TIERS - 1;
            for (int t = 2; t < ptm::disk::PRIMARY_DISK_NUM_TIERS; ++t) {
                if (ptm::disk::PRIMARY_DISK_TIERS[t].samples == n_samp_face) { rung = t; break; }
            }
            switch (rung) {
                case 2:  ++nt2; break;
                case 3:  ++nt3; break;
                case 4:  ++nt4; break;
                default: ++nt5; if (budget_unreachable) ++n_capped_l; break;
            }
        }
        n_rays_l += n_samp_face;

        // ---- escalate: cosine-weighted unoccluded fraction of the disk ------
        // V is a RATIO over the same sample set, so the O(alpha^2) bias of
        // sampling a projected disk cancels and V == 1 reproduces A exactly.
        double w_total = 0.0, w_clear = 0.0;
        for (uint32_t k = 0; k < n_samp_face; ++k) {
            double su, sv;
            ptm::disk::hammersley(k, n_samp_face, 0.0, 0.0, su, sv);
            double dx, dy;
            ptm::disk::squareToConcentricDisk(su, sv, dx, dy);
            const std::array<double, 3> sd = disk_dir(dx, dy);
            const double w = dotProduct(fn, sd);
            if (w <= 0.0) continue;                    // below the horizon: no flux
            w_total += w;
            if (!occluded(sd)) w_clear += w;
        }
        if (w_total <= 0.0) {                          // no sample carries flux
            ++n_zero_by_rays_l;
            if constexpr (REUSE) primary_vis_terrain_[i] = 0.0;
            continue;
        }
        if (w_clear <= 0.0) ++n_zero_by_rays_l;
        if constexpr (REUSE) primary_vis_terrain_[i] = w_clear / w_total;
        primary_vis_mean_cos_[i] = A * (w_clear / w_total);
    }
    n_below += n_below_l;   n_full += n_full_l;   n_dark += n_dark_l;
    n_sampled += n_sampled_l;  n_zero_by_rays += n_zero_by_rays_l;
    n_probe_underflow += n_probe_underflow_l;  n_reused += n_reused_l;
    n_capped += n_capped_l;  n_rays += n_rays_l;
    n_tier[0] += nt0;  n_tier[1] += nt1;  n_tier[2] += nt2;
    n_tier[3] += nt3;  n_tier[4] += nt4;  n_tier[5] += nt5;
    };  // sweep

    if (reuse_enabled) sweep(std::true_type{}, std::false_type{});
    else               sweep(std::false_type{}, std::false_type{});

    // PTM-819 pass: re-evaluate only the faces whose disk reaches the body cap,
    // with the cull. Never cached (REUSE off): the class is a function of the
    // true primary position. The census above stays the main sweep's; this
    // pass reports on its own line.
    size_t n_body_faces = 0, n_body_pass_rays = 0;
    if (body_cull) {
        n_body_faces = classifyPrimaryDiskBodyFaces(face_centers, face_normals, primary_position,
                                                    centers_in_meters);
        if (n_body_faces > 0) {
            const std::array<size_t, 10> keep = {n_below, n_full, n_dark, n_sampled, n_zero_by_rays,
                                                 n_probe_underflow, n_reused, n_capped, n_rays, 0};
            const auto keep_tier = n_tier;
            sweep(std::false_type{}, std::true_type{});
            n_body_pass_rays = n_rays - keep[8];
            n_below = keep[0]; n_full = keep[1]; n_dark = keep[2]; n_sampled = keep[3];
            n_zero_by_rays = keep[4]; n_probe_underflow = keep[5]; n_reused = keep[6];
            n_capped = keep[7]; n_rays = keep[8]; n_tier = keep_tier;
        }
    }
    const size_t n_body_rays = primary_disk_body_epoch_rays_;

    // PTM_LOG_PRIMARY_VIS_HASH=1 (test only): FNV-1a of the per-face primary-disk
    // visibility arrays, one line per evaluated epoch -- the identity gate for
    // any change to how these rays are traced (they feed primary IR and
    // reflected light directly).
    static const bool vis_hash = [](){
        const char* e = std::getenv("PTM_LOG_PRIMARY_VIS_HASH");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    if (vis_hash) {
        auto fnv = [](const std::vector<double>& v) {
            uint64_t h = 1469598103934665603ULL;
            const unsigned char* q = reinterpret_cast<const unsigned char*>(v.data());
            for (size_t b = 0; b < v.size() * sizeof(double); ++b) { h ^= q[b]; h *= 1099511628211ULL; }
            return h;
        };
        std::fprintf(stderr, "[primary-vis-hash] faces=%zu rays=%zu mean_cos=%016llx dist=%016llx terrain=%016llx\n",
                     num_faces, n_rays, static_cast<unsigned long long>(fnv(primary_vis_mean_cos_)),
                     static_cast<unsigned long long>(fnv(primary_vis_dist_km_)),
                     static_cast<unsigned long long>(fnv(primary_vis_terrain_)));
    }


    primary_vis_key_centers_ = static_cast<const void*>(face_centers.data());
    primary_vis_key_normals_ = static_cast<const void*>(face_normals.data());
    primary_vis_key_pos_     = primary_position;
    primary_vis_key_sun_     = sun_position;
    primary_vis_key_n_       = num_faces;
    if (reuse_enabled) {
        primary_vis_terrain_centers_ = static_cast<const void*>(face_centers.data());
        primary_vis_terrain_normals_ = static_cast<const void*>(face_normals.data());
        primary_vis_cell_valid_      = true;
    }

    if (report_stats) {
        std::cerr << "[illumination] primary disk: " << num_faces << " faces -- "
                  << n_below << " below horizon, " << n_full << " fully visible, "
                  << n_dark << " fully occluded, " << n_sampled << " sampled"
                  << "; A>0 zeroed BY RAYS " << n_zero_by_rays
                  << ", probe-underflow fallbacks " << n_probe_underflow
                  << "; terrain factor " << (reuse_terrain ? "REUSED" : "recomputed")
                  << " for " << n_reused << " faces"
                  << std::endl;
        // The ladder census. "budget" is the per-face rung; "rays" is what the
        // epoch actually cast, probes included, which is the number a stopwatch
        // can be checked against.
        std::cerr << "[illumination] primary disk budget: ";
        if (!budget_on) {
            std::cerr << "OFF (" << (budget_opt_out ? "opt-out" : "no floor flux supplied")
                      << ") -- ";
        } else {
            std::cerr << "floor " << budget_floor_flux << " W/m^2, T_floor "
                      << std::pow(budget_floor_flux / budget_eps_sigma, 0.25) << " K, "
                      << ptm::disk::PRIMARY_DISK_TEMPERATURE_BUDGET_K << " K -- ";
        }
        for (int t = 0; t < ptm::disk::PRIMARY_DISK_NUM_TIERS; ++t) {
            std::cerr << "N=" << ptm::disk::PRIMARY_DISK_TIERS[t].samples
                      << ":" << n_tier[t] << " ";
        }
        std::cerr << "(" << n_capped << " over budget at the cap); "
                  << n_rays << " primary-disk rays this epoch" << std::endl;
        std::cerr << "[illumination] primary disk body cull (PTM-819): "
                  << (body_cull ? "on" : "off") << "; " << n_body_faces
                  << " faces with the disk reaching the body re-evaluated, "
                  << n_body_pass_rays << " rays cast, " << n_body_rays
                  << " blocked by the body sphere this epoch" << std::endl;
    }
    primary_disk_body_culled_rays_ += n_body_rays;
}

// Rule 7: a caller that never armed the budget gets the pre-2026-08-16 cost,
// which is a silent 34.5x ray bill if nothing says so.
void IlluminationModel::warnPrimaryBudgetUnconfiguredOnce() const {
    static std::once_flag once;
    std::call_once(once, [](){
        std::cerr << "[illumination] NOTE: the per-face primary-disk ray budget was "
                     "never armed (setPrimaryDiskBudget not called, or Qb <= 0). "
                     "Every escalating face keeps PRIMARY_DISK_SAMPLES rays -- the "
                     "pre-2026-08-16 cost, and the pre-2026-08-16 accuracy. "
                     "Warned once." << std::endl;
    });
}

void IlluminationModel::setPrimaryDiskBudget(double emissivity, double floor_flux_w_m2) {
    if (!(emissivity > 0.0)) {
        std::cerr << "[illumination] WARNING: setPrimaryDiskBudget(emissivity="
                  << emissivity << ") is not positive -- IGNORED, the per-face "
                     "primary-disk ray budget stays disarmed." << std::endl;
        return;
    }
    primary_budget_eps_sigma_  = emissivity * constants::STEFAN_BOLTZMANN;
    primary_budget_floor_flux_ = (floor_flux_w_m2 > 0.0) ? floor_flux_w_m2 : 0.0;
    primary_budget_configured_ = true;
    if (!(floor_flux_w_m2 > 0.0)) {
        std::cerr << "[illumination] NOTE: primary-disk ray budget armed with a "
                     "deep-heat flux of " << floor_flux_w_m2 << " W/m^2. With no "
                     "floor the coldest a face can be is 0 K, so the budget is "
                     "unreachable on every face and every escalation keeps "
                  << ptm::disk::PRIMARY_DISK_SAMPLES << " rays." << std::endl;
    }
}

// Reuse cell size as a fraction of the primary's angular radius. Compile-time
// default from primary_disk.h; PTM_PRIMARY_DISK_REUSE_FRACTION overrides it for
// the budget sweep. The override announces itself on first use -- a knob that
// moves temperatures must never be silent (crew rule: every override warns).
double IlluminationModel::primaryDiskReuseFraction() {
    static const double f = [](){
        double value = ptm::disk::PRIMARY_DISK_REUSE_CELL_FRACTION;
        const char* e = std::getenv("PTM_PRIMARY_DISK_REUSE_FRACTION");
        if (e && *e) {
            char* end = nullptr;
            const double parsed = std::strtod(e, &end);
            if (end == e || parsed < 0.0 || !std::isfinite(parsed)) {
                std::cerr << "[illumination] WARNING: PTM_PRIMARY_DISK_REUSE_FRACTION='"
                          << e << "' is not a non-negative number -- IGNORED, using the "
                          << "compiled-in " << value << std::endl;
            } else {
                std::cerr << "[illumination] PTM_PRIMARY_DISK_REUSE_FRACTION=" << parsed
                          << " overrides the compiled-in primary-disk terrain-reuse cell of "
                          << value << " (fraction of the primary's angular radius). "
                          << "THIS CHANGES RESULTS." << std::endl;
                value = parsed;
            }
        }
        if (value > 0.0) {
            std::cerr << "[illumination] primary-disk terrain visibility is REUSED across "
                      << "timesteps within " << value << " x the primary's angular radius"
                      << std::endl;
        }
        return value;
    }();
    return f;
}

void IlluminationModel::calculatePrimaryIRBatch(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<std::array<double, 3>>& face_normals,
    const std::array<double, 3>& primary_position,
    const std::array<double, 3>& sun_position,
    std::vector<double>& ir_values) {
    
    size_t num_faces = face_centers.size();
    ir_values.assign(num_faces, 0.0);

    // Skip if primary is the sun
    if (primary_is_sun_) {
        return;
    }

    // Get primary IR flux based on body
    double primary_ir_flux = 0.0;
    if (primary_body_name_ == "EARTH") {
        primary_ir_flux = constants::EARTH_IR_FLUX;
    } else if (primary_body_name_ == "JUPITER") {
        primary_ir_flux = constants::JUPITER_IR_FLUX;
    } else if (primary_body_name_ == "SATURN") {
        primary_ir_flux = constants::SATURN_IR_FLUX;
    } else if (primary_body_name_ == "MARS") {
        primary_ir_flux = constants::MARS_IR_FLUX;
    } else {
        // unknown primary body -> no IR flux. Behavior unchanged;
        // the single-face path now agrees, and both say so.
        warnUnknownPrimaryOnce(primary_body_name_, "primary IR heating (batch)",
                               "contributing 0 W/m^2 for every face");
        return;
    }
    
    // one evaluation of the finite disk's visibility, shared with
    // calculatePrimaryReflectedBatch. Replaces the per-face center ray AND the
    // hard cos_angle <= 0 cut that used to live in this loop.
    updatePrimaryDiskVisibility(face_centers, face_normals, primary_position, sun_position);

    // Process each face in parallel
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < num_faces; ++i) {
        const double mean_cos = primary_vis_mean_cos_[i];
        if (mean_cos <= 0.0) {
            continue;    // below the horizon, fully occluded, or degenerate
        }
        ir_values[i] = calculatePrimaryHeating(mean_cos, primary_vis_dist_km_[i]);
    }
}

// Complete implementation of calculatePrimaryReflectedBatch with unit conversion fix
void IlluminationModel::calculatePrimaryReflectedBatch(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<std::array<double, 3>>& face_normals,
    const std::array<double, 3>& sun_position,
    const std::array<double, 3>& primary_position,
    std::vector<double>& reflected_values) {
    
    size_t num_faces = face_centers.size();
    reflected_values.assign(num_faces, 0.0);
    
    // Skip if primary is the sun
    if (primary_is_sun_) {
        return;
    }
    
    // The photometry is applied per face by calculatePrimaryReflectedLight.
    // Same class as the primary/eclipse fallbacks: an unknown primary gets a
    // substituted Bond albedo (UNCHANGED at 0.3), announced rather than silent.
    {
        double unused_albedo = 0.0;
        if (!knownPrimaryBondAlbedo(primary_body_name_, &unused_albedo) &&
            !primary_phase_law_nonlambert_) {
            warnUnknownPrimaryOnce(primary_body_name_, "primary reflected light (batch)",
                                   "substituting a Bond albedo of 0.3");
        }
    }

    // shared finite-disk visibility (memoized -- the IR batch that runs
    // beside this one gets the same evaluation, not a second set of rays).
    updatePrimaryDiskVisibility(face_centers, face_normals, primary_position, sun_position);

    // Detect if face centers are in meters or kilometers (needed only to put
    // the face center in km for the phase-angle geometry).
    const bool centers_in_meters =
        (!face_centers.empty() && vectorLength(face_centers[0]) > 10000.0);

    // Process each face in parallel
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < num_faces; ++i) {
        const double mean_cos = primary_vis_mean_cos_[i];
        if (mean_cos <= 0.0) {
            continue;    // below the horizon, fully occluded, or degenerate
        }
        const double primary_dist = primary_vis_dist_km_[i];
        if (primary_dist <= constants::EPSILON) {
            continue;
        }

        const std::array<double, 3> face_center_km = centers_in_meters
            ? metersToKm(face_centers[i]) : face_centers[i];
        const std::array<double, 3> primary_rel = {
            primary_position[0] - face_center_km[0],
            primary_position[1] - face_center_km[1],
            primary_position[2] - face_center_km[2]
        };
        const std::array<double, 3> primary_dir = {
            primary_rel[0] / primary_dist,
            primary_rel[1] / primary_dist,
            primary_rel[2] / primary_dist
        };

        reflected_values[i] = calculatePrimaryReflectedLight(
            mean_cos, primary_dir, sun_position, primary_position, primary_dist);
    }
}

bool IlluminationModel::traceRaySingle(const Ray& ray) {
    // Create vectors with a single ray
    std::vector<std::array<double, 3>> origins = {ray.origin};
    std::vector<std::array<double, 3>> directions = {ray.direction};
    
    // Use existing ray tracing infrastructure to perform the intersection test
    std::vector<int> result = traceRays(origins, directions);
    
    // If the result indicates a hit (not -1), there was an intersection
    return !result.empty() && result[0] >= 0;
}

// `mean_cos` is <cos theta> over the primary's disk: the horizon clip
// and the terrain-visible fraction are already folded in by
// updatePrimaryDiskVisibility, and it equals the old dot(normal, primary_dir)
// exactly whenever the whole disk is above the horizon and unoccluded.
double IlluminationModel::calculatePrimaryHeating(
    double mean_cos,
    double primary_distance) {

    // If Primary is below the horizon or fully hidden, no heating
    if (mean_cos <= 0.0) {
        return 0.0;
    }

    // Calculate the angular size of Primary as seen from Body
    // Use the class member variable for primary radius instead of constant
    double primary_angular_radius = std::asin(primary_radius_ / primary_distance);
    double solid_angle = 2 * M_PI * (1.0 - std::cos(primary_angular_radius));

    // view factor from a differential area to a sphere.
    //
    // The correct factor is F_dA->sphere = sin^2(alpha) * cos(theta), which for
    // a sphere of uniform radiosity J gives E = J * F (by reciprocity,
    // A_dA * F_dA->S = A_S * F_S->dA). Since Omega = 2*pi*(1 - cos alpha), that
    // is Omega/pi to better than 0.3 % for alpha <= 6 deg (Jupiter from Europa,
    // the largest primary disk PTM3D models).
    //
    // The old divisor was 4*pi, i.e. Omega/(4*pi) = the fraction of the FULL
    // SPHERE of directions the primary covers. That is not an irradiance view
    // factor, and it made every primary-IR flux 4x too low: Jupiter at the
    // sub-Jovian Europa face read 0.037 W/m^2 instead of 0.150, and Earth at the
    // sub-Earth lunar face 0.017 instead of 0.066.
    //
    // The IR flux constants this multiplies are EMITTER-SURFACE fluxes, which is
    // what J has to be: JUPITER_IR_FLUX 13.8 = sigma*(124.5 K)^4 and
    // EARTH_IR_FLUX 240 = sigma*(255 K)^4, both matching the body's effective
    // temperature, not any at-target irradiance. (SATURN_IR_FLUX and
    // MARS_IR_FLUX do NOT match their own stated temperatures -- see the primary-body constant-pair check;
    // Titan/Enceladus/Phobos-class runs are affected by that, not by this fix.)
    double view_factor = solid_angle / M_PI * mean_cos;
    
    // Use appropriate IR flux based on the primary body
    double primary_ir_flux = 0.0;
    
    if (primary_is_sun_) {
        // For Sun as primary, use solar constant scaled by distance
        double dist_au = primary_distance / constants::KM_PER_AU;
        primary_ir_flux = constants::SOLAR_CONSTANT / (dist_au * dist_au);
    } 
    else if (primary_body_name_ == "JUPITER") {
        primary_ir_flux = constants::JUPITER_IR_FLUX;
    }
    else if (primary_body_name_ == "EARTH") {
        primary_ir_flux = constants::EARTH_IR_FLUX;
    }
    else if (primary_body_name_ == "SATURN") {
        primary_ir_flux = constants::SATURN_IR_FLUX;
    }
    else if (primary_body_name_ == "MARS") {
        primary_ir_flux = constants::MARS_IR_FLUX;
    }
    else {
        // unknown primary body.
        //
        // This used to fall through to primary_temp = 250 K and emit
        // sigma*250^4 = 221 W/m^2 with no warning, while the batch path
        // (calculatePrimaryIRBatch) returned 0.0 for the SAME body. Two paths,
        // two answers, both silent. The four per-body branches that preceded
        // the 250 K line -- JUPITER / EARTH / SATURN / MARS -- were dead: the
        // if-chain above already claims all four, so nothing could reach them.
        // That dead code is the only reason the 250 K default never produced a
        // wrong number.
        //
        // Unified on the batch path's behavior (0.0), and now it warns.
        warnUnknownPrimaryOnce(primary_body_name_, "primary IR heating",
                               "contributing 0 W/m^2, matching the batch path "
                               "(it used to silently assume 250 K here)");
        return 0.0;
    }
    
    // Apply the appropriate IR flux, scaled by view factor
    return primary_ir_flux * view_factor;
}

// disk-integrated reflected irradiance from a LAMBERT SPHERE primary.
//
//     E = p * F * sin^2(alpha) * Phi_L(a) * <cos theta>
//     p       = (2/3) * A_bond          (Lambert sphere: phase integral q = 3/2)
//     Phi_L(a)= [sin a + (pi - a) cos a] / pi
//
// Full derivation, limits and the numerical check:
// docs/primary-reflected-flux-derivation.md.
//
// What this replaces, and why the previous "the two errors cancel" note was
// only half right. The old expression was
//
//     E_old = F * A_bond * [(1+cos a)/2] * (Omega/(4 pi)) * cos theta
//           = F * (A_bond/4) * sin^2(alpha) * Phi_old(a) * cos theta
//
// The 1/4 in Omega/(4 pi) does belong to an ISOTROPIC re-radiator -- an
// isotropic sphere has Phi == 1 and phase integral q = 4, so p_iso = A_bond/4.
// But the code then multiplied that isotropic normalization by a NON-isotropic
// phase function whose own phase integral is
//
//     q_old = 2 * Int_0^pi [(1+cos a)/2] sin a da = 2
//
// so the implied total reflected power was F*pi*R^2 * A_bond * (2/4), i.e.
// EXACTLY HALF the sunlight the primary reflects. The pre-fix term was not just
// mis-shaped in phase, it broke energy conservation by a factor 2, and at full
// phase it was 8/3 = 2.667x low (ratio truth/old = (8/3) Phi_L/Phi_old, which
// falls to 1.70 at quadrature and crosses 1 near a = 125 deg -- near NEW phase
// the old code over-estimated). The declined blanket x4 of the primary IR view-factor fix would have
// given 2x the correct total power; the radiosity and the phase function had to
// be repaired together, which is what this does. With p = (2/3) A_bond and
// Phi_L, q = 3/2 and the energy budget closes exactly.
//
// Model choice: a Lambert sphere, energy-consistent with the *_BOND_ALBEDO
// constants. Jupiter's measured V-band geometric albedo (~0.52) would be 2.3x
// brighter at full phase, but pairing it with A_bond = 0.343 implies q = 0.66,
// which is not Jupiter's phase integral, and it is a V-band number applied to a
// bolometric flux. A body-specific measured (p, Phi) pair is a separate ticket.
double IlluminationModel::calculatePrimaryReflectedLight(
    double mean_cos,
    const std::array<double, 3>& primary_direction,
    const std::array<double, 3>& sun_position,
    const std::array<double, 3>& primary_position,
    double primary_distance) {

    // illumination.primary_phase_function: any law other than the Lambert
    // sphere is evaluated out of line, and the Lambert body below is the
    // pre-existing code, unchanged. That split is load-bearing. Measured on
    // the crater80N vfbuild arms (statistics/_raw/primary_reflected_sum.bin,
    // which keeps doubles): routing the Lambert case through a shared photometry
    // lookup and dispatcher, even with the other law out of line, moved 9,400
    // of 12,800 faces by ~1 ulp under -ffast-math.
    if (primary_phase_law_nonlambert_) {
        return calculatePrimaryReflectedLightPhaseLaw(mean_cos, primary_direction, sun_position,
                                                      primary_position, primary_distance);
    }

    // If Primary is below the horizon or fully hidden, no reflection.
    // mean_cos is <cos theta> over the disk; it equals the old
    // dot(normal, primary_dir) for a fully visible disk.
    if (mean_cos <= 0.0) {
        return 0.0;
    }

    // Get vector from Primary to Sun
    std::array<double, 3> primary_to_sun = {
        sun_position[0] - primary_position[0],
        sun_position[1] - primary_position[1],
        sun_position[2] - primary_position[2]
    };
    double sun_dist = vectorLength(primary_to_sun);
    if (sun_dist <= constants::EPSILON || primary_distance <= constants::EPSILON) {
        return 0.0;
    }

    // Normalize
    std::array<double, 3> sun_direction = {
        primary_to_sun[0] / sun_dist,
        primary_to_sun[1] / sun_dist,
        primary_to_sun[2] / sun_dist
    };

    // Phase angle: Sun-primary-face angle. primary_direction points *toward*
    // the primary, so -primary_direction is the primary->face direction.
    // a = 0 is "full" primary (and, on the sub-primary hemisphere, local
    // midnight); a = pi is "new".
    double cos_phase = -dotProduct(sun_direction, primary_direction);
    cos_phase = std::max(-1.0, std::min(1.0, cos_phase));
    const double phase_angle = std::acos(cos_phase);

    // Get Primary's albedo based on the current primary body. The same table
    // is primaryPhotometry() below; this copy stays inline for the bytes.
    double primary_albedo = 0.0;

    if (primary_body_name_ == "JUPITER") {
        primary_albedo = constants::JUPITER_BOND_ALBEDO;
    }
    else if (primary_body_name_ == "EARTH") {
        primary_albedo = constants::EARTH_BOND_ALBEDO;
    }
    else if (primary_body_name_ == "SATURN") {
        primary_albedo = constants::SATURN_BOND_ALBEDO;
    }
    else if (primary_body_name_ == "MARS") {
        primary_albedo = constants::MARS_BOND_ALBEDO;
    }
    else {
        // Same class as the batch path above: substituted value,
        // UNCHANGED at 0.3, now announced.
        warnUnknownPrimaryOnce(primary_body_name_, "primary reflected light",
                               "substituting a Bond albedo of 0.3");
        primary_albedo = 0.3; // Default albedo for other bodies
    }

    // Angular radius of the primary seen from THIS FACE. The pre-fix code used
    // vectorLength(primary_position), i.e. the BODY-CENTER distance, while the
    // IR path next door used the face-relative one; that inconsistency was
    // worth 0.5 % at Europa and 0.9 % on a lunar DEM patch.
    double sin_angular_radius = primary_radius_ / primary_distance;
    if (sin_angular_radius > 1.0) sin_angular_radius = 1.0;

    // Solar flux at the primary
    double sun_dist_au = sun_dist / constants::KM_PER_AU;
    double solar_flux_at_primary = constants::SOLAR_CONSTANT / (sun_dist_au * sun_dist_au);

    return ptm::disk::lambertSphereIrradiance(solar_flux_at_primary,
                                              primary_albedo,
                                              sin_angular_radius,
                                              phase_angle,
                                              mean_cos);
}

// The same geometry as calculatePrimaryReflectedLight, for a primary phase law
// other than the Lambert sphere (primary_disk.h primaryReflectedIrradiance).
// The geometry is deliberately a second copy (the Lambert body must stay
// verbatim, see there); a fix to one copy must go into both.
// scripts/test_earth_phase_function.py (E1) holds BOTH copies to an
// independent SPICE evaluation, so a drift between them fails a test.
__attribute__((noinline))
double IlluminationModel::calculatePrimaryReflectedLightPhaseLaw(
    double mean_cos,
    const std::array<double, 3>& primary_direction,
    const std::array<double, 3>& sun_position,
    const std::array<double, 3>& primary_position,
    double primary_distance) {
    if (mean_cos <= 0.0) return 0.0;
    const std::array<double, 3> primary_to_sun = {
        sun_position[0] - primary_position[0],
        sun_position[1] - primary_position[1],
        sun_position[2] - primary_position[2]
    };
    const double sun_dist = vectorLength(primary_to_sun);
    if (sun_dist <= constants::EPSILON || primary_distance <= constants::EPSILON) return 0.0;
    const std::array<double, 3> sun_direction = {
        primary_to_sun[0] / sun_dist, primary_to_sun[1] / sun_dist, primary_to_sun[2] / sun_dist
    };
    const double cos_phase = std::max(-1.0, std::min(1.0, -dotProduct(sun_direction, primary_direction)));
    const double phase_angle = std::acos(cos_phase);
    const double sin_angular_radius = std::min(1.0, primary_radius_ / primary_distance);
    const double sun_dist_au = sun_dist / constants::KM_PER_AU;
    const double solar_flux_at_primary = constants::SOLAR_CONSTANT / (sun_dist_au * sun_dist_au);
    return ptm::disk::primaryReflectedIrradiance(primary_phase_photometry_,
                                                 solar_flux_at_primary, sin_angular_radius,
                                                 phase_angle, mean_cos);
}

// ---------------------------------------------------------------------------
// illumination.primary_phase_function
// ---------------------------------------------------------------------------

namespace {

// >>> DEFAULT SWITCH <<<
// The law `primary_phase_function: auto` (the default) gives EARTH: Earth's
// measured phase curve. Every other primary is Lambert. Explicit "lambert"
// reproduces engines before this default bit for bit, and is the kill switch
// for any comparison across the change (docs/dev/validation-baselines.md).
// Code follows this value automatically (provenance.txt records the resolved
// law, and scripts/ptm_primary_flux_check.py reads it from there). Prose that
// states the default and must change with it: docs/configuration.md and
// docs/USER_GUIDE.md (the primary_phase_function rows),
// docs/primary-reflected-flux-derivation.md section 8, docs/KNOWN_LIMITATIONS.md
// item 15, docs/dev/validation-baselines.md, CHANGELOG.md.
constexpr const char* kAutoPhaseFunctionForEarth = "earth_empirical";

}  // namespace

bool IlluminationModel::isKnownPrimaryPhaseFunction(const std::string& name) {
    return name == "auto" || name == "lambert" || name == "earth_empirical";
}

bool IlluminationModel::setPrimaryPhaseFunction(const std::string& name, bool force_any_primary) {
    if (!isKnownPrimaryPhaseFunction(name)) return false;
    primary_phase_function_ = name;
    primary_phase_force_ = force_any_primary;
    refreshPrimaryPhaseLaw();
    return true;
}

void IlluminationModel::refreshPrimaryPhaseLaw() {
    primary_phase_law_nonlambert_ = (primaryPhaseFunctionResolved() != "lambert");
    primary_phase_photometry_ = primaryPhotometry();
}

std::string IlluminationModel::primaryPhaseFunctionResolved() const {
    if (primary_phase_function_ != "auto") return primary_phase_function_;
    return (!primary_is_sun_ && primary_body_name_ == "EARTH")
        ? std::string(kAutoPhaseFunctionForEarth) : std::string("lambert");
}

std::string IlluminationModel::primaryPhaseFunctionRefusal() const {
    if (primary_phase_function_ != "earth_empirical") return "";
    if (!primary_is_sun_ && primary_body_name_ == "EARTH") return "";
    if (primary_phase_force_) return "";
    const std::string primary = primary_is_sun_ ? std::string("none (heliocentric body)")
                                                : primary_body_name_;
    return "illumination.primary_phase_function = 'earth_empirical' is Earth's measured phase "
           "curve (with Earth's own Bond albedo 0.294), but this body's primary is " + primary +
           ". Use 'lambert' or 'auto', or set illumination.primary_phase_function_force_any_primary: "
           "true to apply Earth's curve to this primary deliberately.";
}

ptm::disk::PrimaryPhotometry IlluminationModel::primaryPhotometry() const {
    ptm::disk::PrimaryPhotometry ph;
    if (primaryPhaseFunctionResolved() == "earth_empirical") {
        // The law carries its own normalization; no per-body albedo is used.
        ph.law = ptm::disk::PrimaryPhaseLaw::EarthEmpirical;
        for (int k = 0; k < 3; ++k) ph.c[k] = ptm::disk::EARTH_EMPIRICAL_PHASE_COEFFS[k];
        ph.bond_albedo = ptm::disk::quadraticBondAlbedo(ph.c);   // 0.294, reported only
        return ph;
    }
    if (!knownPrimaryBondAlbedo(primary_body_name_, &ph.bond_albedo)) {
        ph.bond_albedo = 0.3;   // the substitution warned by both reflected paths
    }
    return ph;
}

std::string IlluminationModel::primaryPhaseFunctionProvenanceBlock() const {
    std::ostringstream o;
    o << std::setprecision(10);
    const std::string resolved = primaryPhaseFunctionResolved();
    o << "primary_phase_function=" << primary_phase_function_;
    if (primary_phase_function_ == "auto") o << " (resolves to " << resolved << ")";
    if (primary_phase_force_) o << " [force_any_primary]";
    o << "\nprimary_phase_function_effect=";
    if (primary_is_sun_ || !has_primary_body_) {
        o << "not used: no primary body\n";
        return o.str();
    }
    if (!include_primary_reflection_) {
        o << "not used: primary reflection is off\n";
        return o.str();
    }
    const ptm::disk::PrimaryPhotometry& ph = primary_phase_photometry_;
    if (ph.law == ptm::disk::PrimaryPhaseLaw::Lambert) {
        o << "lambert sphere, A_B = " << ph.bond_albedo << ", p = "
          << ptm::disk::lambertSphereGeometricAlbedo(ph.bond_albedo)
          << ", q = 1.5 (primary " << primary_body_name_ << ")\n";
    } else {
        const double p = ptm::disk::quadraticGeometricAlbedo(ph.c);
        o << resolved << ": apparent albedo A*(a) = c0 + c1 cos a + c2 cos^2 a times the "
          << "Lambert-sphere phase, c = [" << ph.c[0] << ", " << ph.c[1] << ", " << ph.c[2]
          << "], A_B = " << ph.bond_albedo << ", p = " << p << ", q = " << ph.bond_albedo / p
          << " (primary " << primary_body_name_ << ")\n";
    }
    return o.str();
}

// Helper function to map body names to SPICE IDs
std::string IlluminationModel::getSpiceIdForBody(const std::string& body_name) {
    // Common SPICE IDs for solar system bodies
    static const std::map<std::string, std::string> spice_ids = {
        {"SUN", "10"},
        {"MERCURY", "199"},
        {"VENUS", "299"},
        {"EARTH", "399"},
        {"MOON", "301"},
        {"MARS", "499"},
        {"JUPITER", "599"},
        {"EUROPA", "502"},
        {"GANYMEDE", "503"},
        {"CALLISTO", "504"},
        {"IO", "501"},
        {"SATURN", "699"},
        {"TITAN", "606"},
        {"ENCELADUS", "602"},
        {"URANUS", "799"},
        {"NEPTUNE", "899"},
        {"PLUTO", "999"}
    };
    
    auto it = spice_ids.find(body_name);
    if (it != spice_ids.end()) {
        return it->second;
    }
    
    // Default to Europa if not found
    // Replace debugPrint with std::cout since this is a static method
    std::cout << "Warning: No SPICE ID found for body: " << body_name 
              << ". Using Europa's ID as default." << std::endl;
    return "502";
}

// Set planetary body from enum
void IlluminationModel::setPlanetaryBody(thermal::PlanetaryBody body) {
    // Get properties for this body to access meta-kernel info
    thermal::ThermophysicalProperties props = thermal::PlanetaryData::getProperties(body);
    
    // Set meta-kernel from properties
    meta_kernel_filename_ = props.spice_metakernel;

    // Set albedo from planetary properties for consistency
    setAlbedo(props.albedo);
    
    use_keplerian_ = false;  // Built-in bodies use SPICE

    switch (body) {
        case thermal::PlanetaryBody::EUROPA:
            setTargetBody("EUROPA");
            setPrimaryBody("JUPITER");
            primary_radius_ = constants::JUPITER_RADIUS;
            primary_is_sun_ = false;
            has_primary_body_ = true;
            break;
        case thermal::PlanetaryBody::MOON:
            setTargetBody("MOON");
            setPrimaryBody("EARTH");
            primary_radius_ = constants::EARTH_RADIUS;
            primary_is_sun_ = false;
            has_primary_body_ = true;
            break;
        case thermal::PlanetaryBody::MERCURY:
            setTargetBody("MERCURY");
            setPrimaryBody("SUN");
            primary_is_sun_ = true;
            has_primary_body_ = false;
            break;
        case thermal::PlanetaryBody::ENCELADUS:
            setTargetBody("ENCELADUS");
            setPrimaryBody("SATURN");
            primary_radius_ = constants::SATURN_RADIUS;
            primary_is_sun_ = false;
            has_primary_body_ = true;
            break;
        case thermal::PlanetaryBody::TITAN:
            setTargetBody("TITAN");
            setPrimaryBody("SATURN");
            primary_radius_ = constants::SATURN_RADIUS;
            primary_is_sun_ = false;
            has_primary_body_ = true;
            break;
        case thermal::PlanetaryBody::MARS:
            setTargetBody("MARS");
            setPrimaryBody("SUN");
            primary_is_sun_ = true;
            has_primary_body_ = false;
            break;
        case thermal::PlanetaryBody::CERES:
            setTargetBody("CERES");
            setPrimaryBody("SUN");
            primary_is_sun_ = true;
            has_primary_body_ = false;
            break;
        default:
            setTargetBody("EUROPA"); // Default
            setPrimaryBody("JUPITER");
            has_primary_body_ = true;
            break;
    }
    
    refreshPrimaryPhaseLaw();   // primary_is_sun_ may have changed after setPrimaryBody

    // Use standard cout since debugPrint is non-static
    // std::cout << "Set planetary body to " << target_body_name_ 
    //           << " with primary " << primary_body_name_
    //           << " using meta-kernel " << meta_kernel_filename_ << std::endl;
}

void IlluminationModel::setGenericBody(const orbital::GenericBody& body) {
    target_body_name_ = body.name;
    has_primary_body_ = false;  // Heliocentric bodies have no primary
    primary_is_sun_ = true;

    // Set albedo from body properties
    setAlbedo(body.thermo.albedo);

    // Always create BodyFixedFrame from spin state for generic bodies.
    // HORIZONS SPK files don't include body-fixed frame data, so we need
    // the spin state to rotate SPICE J2000 positions to body-fixed.
    body_fixed_frame_ = std::make_unique<orbital::BodyFixedFrame>(body.spin);

    if (body.ephemeris_source == orbital::GenericBody::KEPLERIAN) {
        // Keplerian mode
        use_keplerian_ = true;
        keplerian_propagator_ = std::make_unique<orbital::KeplerianPropagator>(body.orbit);

        // No SPICE frame or ID needed
        target_body_frame_ = "J2000";  // Placeholder (not used in Keplerian mode)
        target_body_id_ = "0";

        std::cout << "Configured generic body '" << body.name
                  << "' with Keplerian propagation (a=" << body.orbit.semi_major_axis_au
                  << " AU, e=" << body.orbit.eccentricity
                  << ", P_rot=" << body.spin.spin_period_s / 3600.0 << " h)" << std::endl;
    } else {
        // SPICE mode with user-provided metakernel
        use_keplerian_ = false;
        meta_kernel_filename_ = body.spice_metakernel;

        // Also create Keplerian propagator as fallback for times outside SPK coverage.
        // Equilibration orbits can extend before the SPK start time.
        keplerian_propagator_ = std::make_unique<orbital::KeplerianPropagator>(body.orbit);

        // Use the NAIF body ID for SPICE queries (e.g. "2000269" for asteroid 269).
        // SPICE doesn't recognize human-readable names for small bodies from SPK files.
        if (!body.spice_body_id.empty()) {
            target_body_name_ = body.spice_body_id;
        }

        // Use ecliptic J2000 frame for SPICE position queries.
        // We then rotate to body-fixed using BodyFixedFrame (from spin state).
        target_body_frame_ = "ECLIPJ2000";

        std::cout << "Configured generic body '" << body.name
                  << "' with SPICE ephemeris (kernel: " << body.spice_metakernel
                  << ", NAIF ID: " << target_body_name_
                  << ", Keplerian fallback: enabled)" << std::endl;
    }
    refreshPrimaryPhaseLaw();
}

void IlluminationModel::initializeChunkedStorage(size_t total_faces, int time_steps) {
    using_chunked_storage_ = true;
    
    // Calculate number of chunks needed
    size_t num_chunks = (total_faces + chunk_size_ - 1) / chunk_size_;
    
    // Initialize chunk vectors
    illumination_chunks_.resize(num_chunks);
    direct_solar_chunks_.resize(num_chunks);
    primary_reflected_chunks_.resize(num_chunks);
    primary_ir_chunks_.resize(num_chunks);
    
    // Initialize each chunk
    for (size_t i = 0; i < num_chunks; i++) {
        // Calculate size of this chunk
        size_t this_chunk_size = (i == num_chunks - 1) ? 
            (total_faces - i * chunk_size_) * time_steps : 
            chunk_size_ * time_steps;
            
        illumination_chunks_[i].resize(this_chunk_size, 0.0);
        direct_solar_chunks_[i].resize(this_chunk_size, 0.0);
        primary_reflected_chunks_[i].resize(this_chunk_size, 0.0);
        primary_ir_chunks_[i].resize(this_chunk_size, 0.0);
    }
    
    std::cout << "Initialized chunked storage with " << num_chunks 
              << " chunks of up to " << chunk_size_ << " faces each" << std::endl;
}

bool IlluminationModel::takeChunkedSeries(size_t num_faces, int total_time_steps,
                                          std::vector<double>& illumination,
                                          std::vector<double>& direct_solar,
                                          std::vector<double>& primary_reflected,
                                          std::vector<double>& primary_ir) {
    if (!using_chunked_storage_ || total_time_steps != time_steps_) return false;
    const size_t total = num_faces * static_cast<size_t>(time_steps_);
    auto holds = [total](const std::vector<std::vector<double>>& chunks) {
        size_t s = 0;
        for (const auto& c : chunks) s += c.size();
        return s == total;
    };
    if (!holds(illumination_chunks_) || !holds(direct_solar_chunks_) ||
        !holds(primary_reflected_chunks_) || !holds(primary_ir_chunks_)) return false;
    auto take = [total](std::vector<std::vector<double>>* chunks, std::vector<double>* out) {
        if (chunks->size() == 1) { *out = std::move((*chunks)[0]); return; }
        std::vector<double> flat;
        flat.reserve(total);
        for (auto& c : *chunks) {
            flat.insert(flat.end(), c.begin(), c.end());
            std::vector<double>().swap(c);          // free as we go: lower peak RSS
        }
        *out = std::move(flat);
    };
    std::thread t1(take, &illumination_chunks_, &illumination);
    std::thread t2(take, &direct_solar_chunks_, &direct_solar);
    std::thread t3(take, &primary_reflected_chunks_, &primary_reflected);
    take(&primary_ir_chunks_, &primary_ir);
    t1.join(); t2.join(); t3.join();
    return true;
}

void IlluminationModel::storeChunkedValue(std::vector<std::vector<double>>& chunks, 
                                         size_t face_idx, size_t time_idx, double value) {
    size_t chunk_idx = face_idx / chunk_size_;
    size_t local_face_idx = face_idx % chunk_size_;
    size_t local_idx = local_face_idx * time_steps_ + time_idx;
    
    // Bounds checking
    if (chunk_idx >= chunks.size()) {
        debugPrint("Warning: chunk_idx out of bounds in storeChunkedValue: ", 
                  chunk_idx, " >= ", chunks.size());
        return;
    }
    
    if (local_idx >= chunks[chunk_idx].size()) {
        debugPrint("Warning: local_idx out of bounds in storeChunkedValue: ", 
                  local_idx, " >= ", chunks[chunk_idx].size());
        return;
    }
    
    chunks[chunk_idx][local_idx] = value;
}

double IlluminationModel::getChunkedValue(const std::vector<std::vector<double>>& chunks, 
                                         size_t face_idx, size_t time_idx) const {
    if (!using_chunked_storage_) {
        // If we're not using chunked storage, this is an error
        return 0.0;
    }
    
    size_t chunk_idx = face_idx / chunk_size_;
    size_t local_face_idx = face_idx % chunk_size_;
    size_t local_idx = local_face_idx * time_steps_ + time_idx;
    
    // Bounds checking
    if (chunk_idx >= chunks.size()) {
        return 0.0;
    }
    
    if (local_idx >= chunks[chunk_idx].size()) {
        return 0.0;
    }
    
    return chunks[chunk_idx][local_idx];
}

// Accessor methods implementation
double IlluminationModel::getIlluminationValue(size_t face_idx, size_t time_idx) const {
    if (using_chunked_storage_) {
        return getChunkedValue(illumination_chunks_, face_idx, time_idx);
    } else if (face_idx * time_steps_ + time_idx < illumination_values_.size()) {
        return illumination_values_[face_idx * time_steps_ + time_idx];
    }
    return 0.0;
}

double IlluminationModel::getDirectSolarValue(size_t face_idx, size_t time_idx) const {
    if (using_chunked_storage_) {
        return getChunkedValue(direct_solar_chunks_, face_idx, time_idx);
    } else if (face_idx * time_steps_ + time_idx < direct_solar_values_.size()) {
        return direct_solar_values_[face_idx * time_steps_ + time_idx];
    }
    return 0.0;
}

double IlluminationModel::getPrimaryReflectedValue(size_t face_idx, size_t time_idx) const {
    if (using_chunked_storage_) {
        return getChunkedValue(primary_reflected_chunks_, face_idx, time_idx);
    } else if (face_idx * time_steps_ + time_idx < primary_reflected_values_.size()) {
        return primary_reflected_values_[face_idx * time_steps_ + time_idx];
    }
    return 0.0;
}

double IlluminationModel::getPrimaryIRValue(size_t face_idx, size_t time_idx) const {
    if (using_chunked_storage_) {
        return getChunkedValue(primary_ir_chunks_, face_idx, time_idx);
    } else if (face_idx * time_steps_ + time_idx < primary_ir_values_.size()) {
        return primary_ir_values_[face_idx * time_steps_ + time_idx];
    }
    return 0.0;
}

//=============================================================================
// GPU ray tracing support
//=============================================================================

#ifdef PTM_GPU_OPENCL

bool IlluminationModel::enableGPURayTracing(bool enable) {
    if (!enable) {
        use_gpu_ray_tracer_ = false;
        return true;
    }
    gpu_illum_requested_ = true;

    if (use_gpu_ray_tracer_ && gpu_ray_pool_ && gpu_ray_pool_->isReady()) {
        // Already enabled
        return true;
    }

    return initializeGPURayTracer();
}

bool IlluminationModel::initializeGPURayTracer() {
    try {
        // Resolve the device list from configureGPURayTracingDevices() state.
        auto all_gpus = gpu::opencl::OpenCLContext::enumerateGPUs(/*only_available=*/true);
        std::vector<gpu::opencl::OpenCLDeviceInfo> selected;
        if (!gpu_device_ids_.empty()) {
            for (int id : gpu_device_ids_) {
                if (id < 0 || static_cast<size_t>(id) >= all_gpus.size()) {
                    std::cerr << "Warning: invalid illumination gpu_device_id " << id
                              << " (only " << all_gpus.size() << " GPUs enumerated); ignoring"
                              << std::endl;
                    continue;
                }
                selected.push_back(all_gpus[id]);
            }
        } else if (gpu_devices_count_ <= 0) {
            // 0 / "auto" → use all available GPUs.
            selected = all_gpus;
        } else if (gpu_devices_count_ == 1) {
            if (!all_gpus.empty()) selected.push_back(all_gpus.front());
        } else {
            const int n = std::min(gpu_devices_count_,
                                   static_cast<int>(all_gpus.size()));
            for (int i = 0; i < n; ++i) selected.push_back(all_gpus[i]);
        }

        if (selected.empty()) {
            std::cerr << "Warning: no GPUs available for ray tracing" << std::endl;
            recordGpuFallback("no GPU available");
            gpu_ray_pool_.reset();
            use_gpu_ray_tracer_ = false;
            return false;
        }

        gpu_ray_pool_ = std::make_unique<gpu::opencl::BVHGPUPool>(
            std::move(selected), gpu_inter_batch_pause_ms_, /*verbose=*/false);
        if (!gpu_ray_pool_->initialize()) {
            std::cerr << "Warning: BVHGPUPool::initialize() failed; "
                         "falling back to CPU" << std::endl;
            recordGpuFallback("GPU pool initialization failed");
            gpu_ray_pool_.reset();
            use_gpu_ray_tracer_ = false;
            return false;
        }

        std::cout << "GPU ray tracer initialized across "
                  << gpu_ray_pool_->numDevices() << " device(s):" << std::endl;
        for (size_t k = 0; k < gpu_ray_pool_->numDevices(); ++k) {
            const auto& info = gpu_ray_pool_->deviceAt(k);
            std::cout << "  [" << k << "] " << info.name << " ("
                      << (info.global_mem_size / (1024 * 1024)) << " MB)"
                      << std::endl;
        }
        if (gpu_inter_batch_pause_ms_ > 0) {
            std::cout << "  Inter-batch pause: " << gpu_inter_batch_pause_ms_
                      << " ms (per device)" << std::endl;
        }

        use_gpu_ray_tracer_ = true;
        gpu_mesh_uploaded_ = false;  // Will upload mesh when needed
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error initializing GPU ray tracer: " << e.what() << std::endl;
        recordGpuFallback(std::string("GPU ray tracer initialization failed: ") + e.what());
        gpu_ray_pool_.reset();
        use_gpu_ray_tracer_ = false;
        return false;
    }
}

void IlluminationModel::configureGPURayTracingDevices(
    int gpu_devices,
    const std::vector<int>& gpu_device_ids,
    int inter_batch_pause_ms)
{
    gpu_devices_count_         = gpu_devices;
    gpu_device_ids_            = gpu_device_ids;
    gpu_inter_batch_pause_ms_  = inter_batch_pause_ms;
}

void IlluminationModel::uploadMeshToGPU() {
    if (!gpu_ray_pool_ || gpu_mesh_uploaded_) return;

    // We need the mesh vertices and indices that were passed to initializeScene
    // These need to be stored or re-extracted. For now, we'll use Embree's scene
    // info to get geometry bounds and assume the mesh data is available.

    // This function should be called after initializeScene() which has the mesh data.
    // The mesh needs to be passed again or stored. For proper integration,
    // we'll modify initializeScene to also handle GPU upload.

    // For now, mark as not uploaded - actual upload happens in initializeScene
    gpu_mesh_uploaded_ = false;
}

IlluminationModel::GPURayTracerStats IlluminationModel::getGPURayTracerStats() const {
    GPURayTracerStats stats;
    if (gpu_ray_pool_) {
        const auto agg = gpu_ray_pool_->getAggregatedStats();
        stats.rays_traced    = agg.rays_traced;
        stats.total_time_ms  = agg.total_time_ms;
        stats.kernel_time_ms = agg.kernel_time_ms;
    }
    return stats;
}

std::vector<uint8_t> IlluminationModel::traceOccludedGPU(
    const std::vector<std::array<double, 3>>& origins,
    const std::vector<std::array<double, 3>>& directions)
{
    const size_t n = origins.size();
    std::vector<uint8_t> blocked(n, 0);

    if (!gpu_ray_pool_ || !gpu_ray_pool_->isReady() || n == 0) {
        // Fall back to CPU
        return traceOccluded(origins, directions, false);
    }

    // Apply scene origin offset if present (same as CPU path)
    std::vector<std::array<double, 3>> local_origins(n);
    for (size_t i = 0; i < n; ++i) {
        local_origins[i] = {
            origins[i][0] - (scene_has_offset_ ? scene_origin_offset_[0] : 0.0),
            origins[i][1] - (scene_has_offset_ ? scene_origin_offset_[1] : 0.0),
            origins[i][2] - (scene_has_offset_ ? scene_origin_offset_[2] : 0.0)
        };
    }

    // Normalize directions (same as CPU path)
    std::vector<std::array<double, 3>> norm_directions(n);
    for (size_t i = 0; i < n; ++i) {
        double dl = std::sqrt(directions[i][0] * directions[i][0] +
                              directions[i][1] * directions[i][1] +
                              directions[i][2] * directions[i][2]);
        double inv_dl = (dl > 0.0) ? (1.0 / dl) : 1.0;
        norm_directions[i] = {
            directions[i][0] * inv_dl,
            directions[i][1] * inv_dl,
            directions[i][2] * inv_dl
        };
    }

    // Same float conversion and the same tnear rule as the CPU Embree path
    // (tnearForLocalOrigin), so a GPU-traced ray tests the same interval.
    std::vector<float> ox(n), oy(n), oz(n), dx(n), dy(n), dz(n), tmin(n);
    for (size_t i = 0; i < n; ++i) {
        ox[i] = static_cast<float>(local_origins[i][0]);
        oy[i] = static_cast<float>(local_origins[i][1]);
        oz[i] = static_cast<float>(local_origins[i][2]);
        dx[i] = static_cast<float>(norm_directions[i][0]);
        dy[i] = static_cast<float>(norm_directions[i][1]);
        dz[i] = static_cast<float>(norm_directions[i][2]);
        tmin[i] = tnearForLocalOrigin(local_origins[i]);
    }
    // The pool serializes per-device internally; no outer mutex needed.
    try {
        gpu_ray_pool_->traceShadowRaysEx(ox, oy, oz, dx, dy, dz, tmin,
                                         std::vector<float>(n, 1.0e30f),
                                         std::vector<int32_t>(n, -1),
                                         std::vector<float>(n, 0.0f),
                                         std::vector<float>(n, -1.0f), blocked);
    } catch (const std::exception& e) {
        std::cerr << "GPU ray trace failed: " << e.what() << ", falling back to CPU" << std::endl;
        ++gpu_call_fallbacks_;
        return traceOccluded(origins, directions, false);
    }

    return blocked;
}

namespace {
// PTM_LOG_GPU_RAYHASH=1 (test only): FNV-1a over the bytes of every per-ray
// input array of a batch and of the occlusion result, one line per batch.
// Equal ray hashes + the same kernel => the same occlusion answers, which is
// a stronger identity gate for host-side ray-preparation refactors than an
// output digest (a changed ray bit reaches the output only at a tie).
bool gpuRayHashOn() {
    static const bool on = [] {
        const char* e = std::getenv("PTM_LOG_GPU_RAYHASH");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    return on;
}
template <class T> uint64_t fnv1a(const std::vector<T>& v, uint64_t h = 1469598103934665603ULL) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
    const size_t nb = v.size() * sizeof(T);
    for (size_t i = 0; i < nb; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}
}  // namespace

void IlluminationModel::traceOccludedBatchedGPU(const GPURayBatch& rays,
                                                std::vector<uint8_t>& occluded)
{
    if (!gpu_ray_pool_ || !gpu_ray_pool_->isReady()) {
        throw std::runtime_error("GPU ray pool not ready");
    }
    struct HashOnExit {
        const GPURayBatch& r; const std::vector<uint8_t>& occ;
        ~HashOnExit() {
            if (!gpuRayHashOn()) return;
            uint64_t h = 1469598103934665603ULL;
            for (const auto* v : {&r.ox, &r.oy, &r.oz, &r.dx, &r.dy, &r.dz, &r.tmin, &r.dn, &r.heps})
                h = fnv1a(*v, h);
            h = fnv1a(r.skip, h);
            char buf[160];
            std::snprintf(buf, sizeof(buf), "path=rayhash rays=%zu in=%016llx occ=%016llx",
                          r.size(), static_cast<unsigned long long>(h),
                          static_cast<unsigned long long>(fnv1a(occ)));
            std::string line(buf);
            const char* nm[] = {"ox", "oy", "oz", "dx", "dy", "dz", "tmin", "dn", "heps"};
            int f = 0;
            for (const auto* v : {&r.ox, &r.oy, &r.oz, &r.dx, &r.dy, &r.dz, &r.tmin, &r.dn, &r.heps}) {
                std::snprintf(buf, sizeof(buf), " %s=%016llx", nm[f++],
                              static_cast<unsigned long long>(fnv1a(*v)));
                line += buf;
            }
            std::snprintf(buf, sizeof(buf), " skip=%016llx", static_cast<unsigned long long>(fnv1a(r.skip)));
            gpu::gpuDispatchLog(line + buf);
        }
    } hash_on_exit{rays, occluded};
    gpu_ray_pool_->traceShadowRaysEx(rays.ox, rays.oy, rays.oz, rays.dx, rays.dy, rays.dz,
                                     rays.tmin, rays.tmax, rays.skip, rays.dn, rays.heps,
                                     occluded);
}

// ---------------------------------------------------------------------------
// Pinned shadow-ray arithmetic of the GPU direct-solar path.
//
// This TU builds with -ffast-math, so the evaluation order of a 3-term sum is
// the vectorizer's choice and depends on the loop around it. The serial ray
// build of 655002b compiled the SAME source differently at its two call sites
// (disassembly of ptm_thermal_sim at 655002b):
//   center pass:  |d|^2 = fma(d0,d0,d1*d1) + d2*d2,  d.n = (d0n0 + d1n1) + d2n2
//   disk pass:    |d|^2 = fma(d2,d2,d0*d0 + d1*d1),  d.n = fma(d2,n2, d0n0 + d1n1)
//                 origin = fma(d, eps_d, ray_o) per component
//   push():       |d|^2 = fma(d0,d0,d1*d1) + d2*d2
// Moving the build into parallel loops changed those forms (MP038: dn's float
// differed in 3 of 72 disk batches; outputs unchanged, but a tie could flip).
// The forms are therefore written out here, in a precise-FP region with
// contraction off and the fused steps spelled as std::fma, so they are the
// same in every calling context. They reproduce 655002b's rays bit for bit
// (PTM_LOG_GPU_RAYHASH). Pinning the CPU and GPU ray construction to ONE
// precise form is the real fix and moves outputs at float ties (BUGS.md).
// ---------------------------------------------------------------------------
namespace {
#pragma float_control(precise, on, push)
inline double invLen(double s) {
    const double dl = std::sqrt(s);
    return (dl > 0.0) ? 1.0 / dl : 1.0;
}
inline double normSqCenter(const std::array<double,3>& d) {
#pragma clang fp contract(off) reassociate(off)
    return std::fma(d[0], d[0], d[1]*d[1]) + d[2]*d[2];
}
inline double normSqDisk(const std::array<double,3>& d) {
#pragma clang fp contract(off) reassociate(off)
    return std::fma(d[2], d[2], d[0]*d[0] + d[1]*d[1]);
}
// Rise-epsilon dir.n of a center-pass ray.
inline double riseDirDotNCenter(const std::array<double,3>& d, const std::array<double,3>& n) {
#pragma clang fp contract(off) reassociate(off)
    return ((d[0]*n[0] + d[1]*n[1]) + d[2]*n[2]) * invLen(normSqCenter(d));
}
// Rise-epsilon dir.n of a disk-pass ray.
inline double riseDirDotNDisk(const std::array<double,3>& d, const std::array<double,3>& n) {
#pragma clang fp contract(off) reassociate(off)
    return std::fma(d[2], n[2], d[0]*n[0] + d[1]*n[1]) * invLen(normSqDisk(d));
}
// Origin of a disk-pass ray: ray_o + eps_d * d.
inline std::array<double,3> diskRayOrigin(const std::array<double,3>& ray_o,
                                          const std::array<double,3>& d, double eps_d) {
    return { std::fma(d[0], eps_d, ray_o[0]), std::fma(d[1], eps_d, ray_o[1]),
             std::fma(d[2], eps_d, ray_o[2]) };
}
#pragma float_control(pop)
}  // namespace

void IlluminationModel::GPURayBatch::set(size_t k,
                                         const std::array<double,3>& origin_world,
                                         const std::array<double,3>& dir,
                                         const std::array<double,3>& offset,
                                         float tmin_override, int32_t skip_prim,
                                         double dir_dot_n, double h_eps) {
    // Identical arithmetic to traceOccluded / traceOccludedRiseEps: recenter
    // in double, re-normalize the direction in double, then cast to float.
    const std::array<double,3> o = { origin_world[0] - offset[0],
                                     origin_world[1] - offset[1],
                                     origin_world[2] - offset[2] };
    const double inv = invLen(normSqCenter(dir));   // push()'s form (see above)
    ox[k] = static_cast<float>(o[0]);
    oy[k] = static_cast<float>(o[1]);
    oz[k] = static_cast<float>(o[2]);
    dx[k] = static_cast<float>(dir[0] * inv);
    dy[k] = static_cast<float>(dir[1] * inv);
    dz[k] = static_cast<float>(dir[2] * inv);
    tmin[k] = tmin_override >= 0.0f ? tmin_override : tnearForLocalOrigin(o);
    skip[k] = skip_prim;
    dn[k] = static_cast<float>(dir_dot_n);
    heps[k] = static_cast<float>(h_eps);
}

void IlluminationModel::releaseGpuDirectScratch() {
    gpu_direct_scratch_ = GpuDirectScratch();
    if (gpu_ray_pool_) gpu_ray_pool_->releaseHostScratch();
}

// GPU mirror of calculateDirectSolarBatchWithFiniteDisk (the CPU batch path).
// Every decision is made with the CPU path's arithmetic, in the CPU path's
// order; only the occlusion queries go to the GPU, in two batched passes:
//   pass A: the center ray of every face eligible for the fast path;
//   pass B: the finite-disk samples of every face whose center ray was blocked
//           or which was never eligible (below the horizon at center, eclipse).
// Rise-epsilon (PTM_ILLUM_RISE_EPS, any h_eps) is mirrored in the kernel as a
// per-hit filter: skip the source facet, skip hits rising less than h_eps out
// of the source plane. Topological self-skip and RISE_EPS2 are NOT mirrored;
// the dispatcher routes such runs to the CPU path (and says so).
void IlluminationModel::calculateDirectSolarBatchWithFiniteDiskGPU(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<std::array<double, 3>>& face_normals,
    const std::array<double, 3>& sun_position,
    const std::array<double, 3>& primary_position,
    std::vector<double>& direct_solar_values,
    int num_samples)
{
    const size_t n = face_centers.size();
    direct_solar_values.assign(n, 0.0);
    if (n == 0) return;

    const std::array<double,3> sun_pos_m = kmToMeters(sun_position);
    const double km_to_native = kmToNativeScale(face_centers[0]);
    const std::array<double,3> primary_pos_n = {
        primary_position[0] * km_to_native,
        primary_position[1] * km_to_native,
        primary_position[2] * km_to_native
    };
    const double primary_radius_n = primary_radius_ * km_to_native;
    const std::array<double,3> offset = {
        scene_has_offset_ ? scene_origin_offset_[0] : 0.0,
        scene_has_offset_ ? scene_origin_offset_[1] : 0.0,
        scene_has_offset_ ? scene_origin_offset_[2] : 0.0
    };

    auto hash32 = [](uint32_t x) -> uint32_t {
        x ^= x >> 17; x *= 0xed5ad4bbU; x ^= x >> 11; x *= 0xac4c1b51U; x ^= x >> 15; x *= 0x31848babU; x ^= x >> 14;
        return x;
    };
    auto u01 = [&](uint32_t s) -> double { return (hash32(s) & 0xFFFFFFU) / double(0x1000000U); };

    const bool rise = use_rise_eps_;
    const bool at_face = use_topo_selfskip_ || use_rise_eps_;

    enum : uint8_t { DONE = 0, CENTER = 1, DISK = 2 };
    using Prep = GpuDirectPrep;
    using phase_clock = std::chrono::steady_clock;
    const auto ph_t0 = phase_clock::now();
    GpuDirectScratch& S = gpu_direct_scratch_;
    S.prep.resize(n);
    S.state.resize(n);
    S.heavy.resize(n);
    std::vector<Prep>& P = S.prep;
    uint8_t* const state = S.state.data();

    // ---- per-face preparation: the CPU path up to its first ray query ----
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const auto& fc = face_centers[i];
        const auto& fn = face_normals[i];
        Prep& p = P[i];
        state[i] = DONE;

        std::array<double, 3> sun_rel = { sun_pos_m[0] - fc[0], sun_pos_m[1] - fc[1], sun_pos_m[2] - fc[2] };
        const double sun_dist_m = vectorLength(sun_rel);
        if (sun_dist_m <= constants::EPSILON) { direct_solar_values[i] = 0.0; continue; }
        p.sun_dir = { sun_rel[0]/sun_dist_m, sun_rel[1]/sun_dist_m, sun_rel[2]/sun_dist_m };
        p.sun_dist_n = sun_dist_m * (km_to_native / 1000.0);
        p.cos_inc0 = dotProduct(fn, p.sun_dir);
        p.sun_dist_km = sun_dist_m / 1000.0;
        double s = constants::SUN_RADIUS / p.sun_dist_km;
        if (s > 1.0) s = 1.0;
        const double disk_ang = std::asin(s);
        p.disk_scale = std::sin(disk_ang);

        if (p.cos_inc0 <= -std::sin(disk_ang)) {
            direct_solar_values[i] = enable_shadow_flux_ ? calculateShadowFlux(fc, fn, sun_pos_m) : 0.0;
            continue;
        }
        if (mesh_is_open_ && body_radius_occ_native_ > 0.0) {
            const double fc_dot_sun = fc[0]*p.sun_dir[0] + fc[1]*p.sun_dir[1] + fc[2]*p.sun_dir[2];
            if (fc_dot_sun < 0.0) {
                const std::array<double,3> body_center = {0.0, 0.0, 0.0};
                double tb1, tb2;
                if (raySphereIntersect(fc, p.sun_dir, body_center, body_radius_occ_native_, tb1, tb2)) {
                    if (tb1 > 0.0 || tb2 > 0.0) {
                        direct_solar_values[i] = enable_shadow_flux_ ? calculateShadowFlux(fc, fn, sun_pos_m) : 0.0;
                        continue;
                    }
                }
            }
        }
        if (use_horizon_cull_ && horizon_direct_.built()) {
            const std::array<double,3> p_local = { fc[0] - offset[0], fc[1] - offset[1], fc[2] - offset[2] };
            if (horizon_direct_.sunBelowLocalHorizon(p_local, p.sun_dir)) {
                direct_solar_values[i] = enable_shadow_flux_ ? calculateShadowFlux(fc, fn, sun_pos_m) : 0.0;
                continue;
            }
        }

        const double eps_base = calculateSafeRayOffset(fc, fn);
        const double eps_n = at_face ? 0.0 : 2.0 * eps_base;
        p.eps_d = at_face ? 0.0 : 1.0 * eps_base;
        p.ray_o = { fc[0] + fn[0] * eps_n + p.sun_dir[0] * p.eps_d,
                    fc[1] + fn[1] * eps_n + p.sun_dir[1] * p.eps_d,
                    fc[2] + fn[2] * eps_n + p.sun_dir[2] * p.eps_d };
        p.eclipse_partial = (!primary_is_sun_) &&
            primaryDiskOverlap(p.ray_o, p.sun_dir, primary_pos_n, primary_radius_n, p.sun_dist_n, disk_ang);

        // Rise-epsilon inputs, exactly as traceOccludedRiseEps derives them.
        p.fn_unit = fn;
        {
            const double nl = std::sqrt(fn[0]*fn[0] + fn[1]*fn[1] + fn[2]*fn[2]);
            if (nl > 0.0) { p.fn_unit[0] /= nl; p.fn_unit[1] /= nl; p.fn_unit[2] /= nl; }
        }
        p.h_eps = (rise_habs_ >= 0.0) ? rise_habs_
                : ((i < face_edge_local_.size()) ? rise_keps_ * static_cast<double>(face_edge_local_[i]) : 0.0);

        S.heavy[i] = p.eclipse_partial ? 1 : 0;
        state[i] = (p.cos_inc0 > 0.0 && !p.eclipse_partial) ? CENTER : DISK;
    }

    // Fill ray k of B with the CPU path's per-mode query semantics.
    auto set_ray = [&](GPURayBatch& B, size_t k, size_t i, const std::array<double,3>& o,
                       const std::array<double,3>& d, bool disk_pass) {
        if (rise) {
            const Prep& p = P[i];
            const double dn = disk_pass ? riseDirDotNDisk(d, p.fn_unit)
                                        : riseDirDotNCenter(d, p.fn_unit);
            B.set(k, o, d, offset, 0.0f, static_cast<int32_t>(i), dn, p.h_eps);
        } else {
            B.set(k, o, d, offset, -1.0f, -1, 0.0, -1.0);
        }
    };

    const auto ph_prep = phase_clock::now();
    phase_clock::time_point ph_a_built = ph_prep, ph_a_traced = ph_prep;
    size_t n_center = 0;
    // ---- pass A: center rays ----
    {
        std::vector<size_t>& idx = S.center_idx;
        idx.clear();
        for (size_t i = 0; i < n; ++i) if (state[i] == CENTER) idx.push_back(i);
        if (!idx.empty()) {
            GPURayBatch& B = S.center;
            B.resize(idx.size());
            #pragma omp parallel for schedule(static)
            for (size_t k = 0; k < idx.size(); ++k)
                set_ray(B, k, idx[k], P[idx[k]].ray_o, P[idx[k]].sun_dir, /*disk_pass=*/false);
            n_center = idx.size();
            ph_a_built = phase_clock::now();
            std::vector<uint8_t>& occ = S.occ_center;
            traceOccludedBatchedGPU(B, occ);
            ph_a_traced = phase_clock::now();
            #pragma omp parallel for schedule(static)
            for (size_t k = 0; k < idx.size(); ++k) {
                const Prep& p = P[idx[k]];
                if (occ[k] == 0) {
                    const double sun_dist_au = p.sun_dist_km / constants::KM_PER_AU;
                    const double solar_irr = constants::SOLAR_CONSTANT / (sun_dist_au * sun_dist_au);
                    direct_solar_values[idx[k]] = solar_irr * p.cos_inc0;
                    state[idx[k]] = DONE;
                } else {
                    state[idx[k]] = DISK;   // blocked center ray -> finite-disk sampling (CPU semantics)
                }
            }
        }
    }

    const auto ph_a_done = phase_clock::now();
    // ---- pass B: finite-disk samples ----
    // Sample directions go to fixed per-face slots (upper bound N_i, known
    // before sampling), then the kept rays are packed at prefix offsets, in
    // the former face-then-sample order, so every ray and every sum is the
    // same as when each face owned its own vector.
    std::vector<size_t>& didx = S.disk_idx;
    didx.clear();
    for (size_t i = 0; i < n; ++i) if (state[i] == DISK) didx.push_back(i);
    const uint32_t baseN = static_cast<uint32_t>(std::max(8, num_samples));
    const uint32_t heavyN = static_cast<uint32_t>(heavySolarSamples(num_samples));
    auto log_phases = [&](phase_clock::time_point b_gen, phase_clock::time_point b_built,
                          phase_clock::time_point b_traced, size_t n_disk_rays) {
        if (!gpu::gpuDispatchLogOn()) return;
        auto ms = [](phase_clock::time_point a, phase_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto end = phase_clock::now();
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "path=illum-direct-gpu faces=%zu center_rays=%zu disk_faces=%zu disk_rays=%zu "
                      "prep_ms=%.3f a_build_ms=%.3f a_trace_ms=%.3f a_assemble_ms=%.3f "
                      "b_gen_ms=%.3f b_build_ms=%.3f b_trace_ms=%.3f b_assemble_ms=%.3f total_ms=%.3f",
                      n, n_center, didx.size(), n_disk_rays,
                      ms(ph_t0, ph_prep), ms(ph_prep, ph_a_built), ms(ph_a_built, ph_a_traced),
                      ms(ph_a_traced, ph_a_done), ms(ph_a_done, b_gen), ms(b_gen, b_built),
                      ms(b_built, b_traced), ms(b_traced, end), ms(ph_t0, end));
        gpu::gpuDispatchLog(buf);
    };
    if (didx.empty()) { log_phases(ph_a_done, ph_a_done, ph_a_done, 0); return; }
    const size_t nd = didx.size();
    S.slot_first.resize(nd + 1);
    {
        size_t total = 0;
        for (size_t k = 0; k < nd; ++k) {
            S.slot_first[k] = total;
            total += S.heavy[didx[k]] ? heavyN : baseN;
        }
        S.slot_first[nd] = total;
        S.dirs.resize(3 * total);
    }
    S.n_kept.resize(nd);
    S.n_attempted.resize(nd);

    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t k = 0; k < nd; ++k) {
        const size_t i = didx[k];
        const Prep& p = P[i];
        double* const slot = S.dirs.data() + 3 * S.slot_first[k];
        uint32_t kept = 0;
        std::array<double, 3> u, v;
        createCoordinateSystem(p.sun_dir, u, v);
        uint32_t seed = 0x9E3779B1u ^ uint32_t(i);   // PTM-779: same (index) seed as the CPU path
        double theta = u01(seed) * 2.0 * M_PI;
        std::array<double,3> ur, vr; rotateBasis(u, v, theta, ur, vr);
        double uoff = u01(seed ^ 0x85EBCA6Bu);
        double voff = u01(seed ^ 0xC2B2AE35u);
        const uint32_t N = p.eclipse_partial ? heavyN : baseN;
        uint32_t attempted = 0;
        for (uint32_t s = 0; s < N; ++s) {
            double su, sv; hammersley(s, N, uoff, voff, su, sv);
            double dx, dy; squareToConcentricDisk(su, sv, dx, dy);
            if (dx*dx + dy*dy > 1.0) continue;
            const double ox = p.disk_scale * dx, oy = p.disk_scale * dy;
            std::array<double, 3> sd = { p.sun_dir[0] + ox * ur[0] + oy * vr[0],
                                         p.sun_dir[1] + ox * ur[1] + oy * vr[1],
                                         p.sun_dir[2] + ox * ur[2] + oy * vr[2] };
            double l = vectorLength(sd);
            if (l <= constants::EPSILON) continue;
            sd[0]/=l; sd[1]/=l; sd[2]/=l;
            bool sskip = false;
            if (!primary_is_sun_) {
                double t1, t2;
                if (raySphereIntersect(p.ray_o, sd, primary_pos_n, primary_radius_n, t1, t2)) {
                    if ((t1 > 0.0 && t1 < p.sun_dist_n) || (t2 > 0.0 && t2 < p.sun_dist_n)) sskip = true;
                }
            }
            ++attempted;
            if (!sskip) {
                slot[3*kept] = sd[0]; slot[3*kept + 1] = sd[1]; slot[3*kept + 2] = sd[2];
                ++kept;
            }
        }
        S.n_kept[k] = kept;
        S.n_attempted[k] = attempted;
    }
    const auto ph_b_gen = phase_clock::now();

    GPURayBatch& B = S.disk;
    S.ray_first.resize(nd + 1);
    {
        size_t total = 0;
        for (size_t k = 0; k < nd; ++k) { S.ray_first[k] = total; total += S.n_kept[k]; }
        S.ray_first[nd] = total;
        B.resize(total);
    }
    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t k = 0; k < nd; ++k) {
        const size_t i = didx[k];
        const Prep& p = P[i];
        const double* const slot = S.dirs.data() + 3 * S.slot_first[k];
        for (uint32_t m = 0; m < S.n_kept[k]; ++m) {
            const std::array<double,3> sd = { slot[3*m], slot[3*m + 1], slot[3*m + 2] };
            set_ray(B, S.ray_first[k] + m, i, diskRayOrigin(p.ray_o, sd, p.eps_d), sd,
                    /*disk_pass=*/true);
        }
    }
    const auto ph_b_built = phase_clock::now();
    std::vector<uint8_t>& occ = S.occ_disk;
    if (B.size() > 0) traceOccludedBatchedGPU(B, occ);
    const auto ph_b_traced = phase_clock::now();

    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t k = 0; k < nd; ++k) {
        const size_t i = didx[k];
        const Prep& p = P[i];
        const auto& fc = face_centers[i];
        const auto& fn = face_normals[i];
        const uint32_t kept = S.n_kept[k];
        if (kept == 0) {
            direct_solar_values[i] = enable_shadow_flux_ ? calculateShadowFlux(fc, fn, sun_pos_m) : 0.0;
            continue;
        }
        const double* const slot = S.dirs.data() + 3 * S.slot_first[k];
        const size_t first = S.ray_first[k];
        double sum_cos = 0.0;
        for (uint32_t m = 0; m < kept; ++m) {
            if (occ[first + m] != 0) continue;
            const std::array<double,3> sd = { slot[3*m], slot[3*m + 1], slot[3*m + 2] };
            const double c = dotProduct(fn, sd);
            if (c > 0.0) sum_cos += c;
        }
        const double sun_dist_au = p.sun_dist_km / constants::KM_PER_AU;
        const double solar_irr = constants::SOLAR_CONSTANT / (sun_dist_au * sun_dist_au);
        double flux = solar_irr * (sum_cos / double(S.n_attempted[k]));
        if (flux <= 0.0 && enable_shadow_flux_) flux = calculateShadowFlux(fc, fn, sun_pos_m);
        direct_solar_values[i] = flux;
    }
    log_phases(ph_b_gen, ph_b_built, ph_b_traced, B.size());
}

#endif  // PTM_GPU_OPENCL

} // namespace ptm
// ---------------------------------------------------------------------------
// Passive-probe access for flux cubes. See the header for why these exist as
// thin wrappers rather than as new physics.
// ---------------------------------------------------------------------------
namespace ptm {

bool IlluminationModel::probeOccluded(const std::array<double, 3>& origin,
                                      const std::array<double, 3>& direction) {
    if (!embree_scene_) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::cerr << "[IlluminationModel] WARNING: probeOccluded called with no Embree "
                         "scene; reporting NOT-occluded. A passive probe reading an unbuilt "
                         "scene as clear sky would fabricate direct flux -- the caller is "
                         "expected to refuse rather than consume this.\n";
        }
        return false;
    }
    std::vector<std::array<double, 3>> o{origin}, d{direction};
    const std::vector<int> hit = intersectsFirst(o, d);
    return !hit.empty() && hit[0] >= 0;
}

bool IlluminationModel::probeBodySphereBlocks(const std::array<double, 3>& origin,
                                              const std::array<double, 3>& direction) const {
    // Same sphere, same criterion as the direct-solar pre-check (calculateDirect*):
    // a forward hit at t > 0 on R_occ, under the same open-mesh gate.
    if (!(mesh_is_open_ && body_radius_occ_native_ > 0.0)) return false;
    if (origin[0]*direction[0] + origin[1]*direction[1] + origin[2]*direction[2] >= 0.0)
        return false;   // a forward hit implies the ray heads toward the center
    const std::array<double, 3> body_center = {0.0, 0.0, 0.0};
    double tb1, tb2;
    if (!raySphereIntersect(origin, direction, body_center, body_radius_occ_native_, tb1, tb2))
        return false;
    return tb1 > 0.0 || tb2 > 0.0;
}

void IlluminationModel::probeOccludedBatch(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions,
        std::vector<uint8_t>& blocked) {
    // ⛔ gpuRayPathReady(), not a hand-written condition. The previous spelling
    // named gpu_mesh_uploaded_ directly, which is declared only under
    // PTM_GPU_OPENCL -- it built green with the GPU on and broke the CPU-only
    // build. It was also WRONG on the GPU build: it omitted gpu_ray_pool_, so a
    // tracer flagged on with no pool passed this check, fell through
    // traceOccluded -> traceOccludedGPU -> the CPU fallback -> no Embree scene,
    // and returned an all-zero (NOT blocked) vector. That is precisely the
    // fabricated clear sky this guard exists to prevent.
    if (!embree_scene_ && !gpuRayPathReady()) {
        // Do NOT return "all clear". A passive probe reading an unbuilt scene as
        // open sky would report a 0.0 m ceiling everywhere -- a perfect-looking,
        // completely wrong field. Return ALL BLOCKED and say so once; the caller
        // is expected to have refused before getting here (the pass requires a
        // scene origin offset, which an unbuilt scene does not have).
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::cerr << "[IlluminationModel] WARNING: probeOccludedBatch called with no "
                         "ray-traced scene; reporting ALL BLOCKED rather than all clear, "
                         "because a clear-sky answer here fabricates an unshadowed "
                         "terrain.\n";
        }
        blocked.assign(origins.size(), 1);
        return;
    }
    blocked = traceOccluded(origins, directions, /*coherent=*/false);
}

double IlluminationModel::shadowRayTnear(const std::array<double, 3>& origin_world) const {
    const std::array<double, 3> org_local = {
        origin_world[0] - (scene_has_offset_ ? scene_origin_offset_[0] : 0.0),
        origin_world[1] - (scene_has_offset_ ? scene_origin_offset_[1] : 0.0),
        origin_world[2] - (scene_has_offset_ ? scene_origin_offset_[2] : 0.0)
    };
    return static_cast<double>(tnearForLocalOrigin(org_local));
}

double IlluminationModel::probePrimaryHeating(double mean_cos, double primary_distance) {
    return calculatePrimaryHeating(mean_cos, primary_distance);
}

double IlluminationModel::probePrimaryReflected(double mean_cos,
                                                const std::array<double, 3>& primary_direction,
                                                const std::array<double, 3>& sun_position,
                                                const std::array<double, 3>& primary_position,
                                                double primary_distance) {
    return calculatePrimaryReflectedLight(mean_cos, primary_direction, sun_position,
                                          primary_position, primary_distance);
}

}  // namespace ptm
