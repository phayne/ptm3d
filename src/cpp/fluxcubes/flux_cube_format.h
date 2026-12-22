/**
 * @file flux_cube_format.h
 * @brief On-disk layout of the flux-cube geometry cache (.fcg) and flux output (.fcb).
 *
 * The .fcg file is written by ptm_flux_cube_geom and read by the engine. The
 * .fcb file is written by the engine and read by the HDF5 packager. Both are
 * versioned and packed with no padding, and are written in host byte order,
 * which is little-endian on x86-64 and arm64. The fields a program
 * needs are in fixed binary records. A trailing JSON block carries provenance
 * text, which the C++ code writes or copies but does not parse.
 *
 * A flux cube is a virtual sensor, not part of the body: it does not occlude,
 * emit or scatter, it is not part of the view-factor matrix, and cubes do not
 * see each other. Every flux is incident irradiance [W m^-2], with no
 * albedo, emissivity or cube material applied.
 */
#ifndef PTM_FLUX_CUBE_FORMAT_H
#define PTM_FLUX_CUBE_FORMAT_H

#include <cstdint>

namespace ptm {
namespace fluxcubes {

/**
 * @brief Cube faces, in file order.
 *
 * Normals are in the site frame (E, N, U) of the cache: 0 zenith +U, 1 nadir -U,
 * 2 north +N, 3 south -N, 4 east +E, 5 west -E. The order is part of both file
 * formats and does not change.
 */
enum FaceIndex : int {
    kFaceZenith = 0, kFaceNadir = 1, kFaceNorth = 2,
    kFaceSouth  = 3, kFaceEast  = 4, kFaceWest  = 5,
    kNumFaces = 6
};

/// Lower-case name of face f, as used in CSV column names, or "invalid".
inline const char* faceName(int f) {
    switch (f) {
        case kFaceZenith: return "zenith";
        case kFaceNadir:  return "nadir";
        case kFaceNorth:  return "north";
        case kFaceSouth:  return "south";
        case kFaceEast:   return "east";
        case kFaceWest:   return "west";
        default:          return "invalid";
    }
}

/// Flux components, in file order. kCompTotal is the sum of the other five.
enum ComponentIndex : int {
    kCompDirect      = 0,   // direct solar beam
    kCompTerrainVis  = 1,   // sunlight scattered by the terrain
    kCompTerrainIR   = 2,   // thermal infrared from the terrain, emitted and reflected
    kCompPrimaryRefl = 3,   // sunlight reflected by the primary body (e.g. Earth)
    kCompPrimaryIR   = 4,   // thermal infrared from the primary body
    kCompTotal       = 5,
    kNumComponents = 6
};

/// Name of component c, as used in CSV column names, or "invalid".
inline const char* componentName(int c) {
    switch (c) {
        case kCompDirect:      return "direct";
        case kCompTerrainVis:  return "terrain_vis";
        case kCompTerrainIR:   return "terrain_ir";
        case kCompPrimaryRefl: return "primary_refl";
        case kCompPrimaryIR:   return "primary_ir";
        case kCompTotal:       return "total";
        default:               return "invalid";
    }
}

/// Ray sampler of a cache, recorded in FcgHeader::sampler_id. The engine does
/// not compare it with anything.
enum SamplerId : uint32_t {
    /// 2-D Hammersley points, Shirley-Chiu disk map, per-patch Cranley-Patterson shift
    kSamplerShirleyChiuCP = 1
};

#pragma pack(push, 1)

/**
 * @brief Header of the .fcg geometry cache.
 *
 * Followed by, in order: CubeRecord cubes[n_cubes], PatchRecord
 * patches[n_cubes * kNumFaces] (cube-major, face-minor), int32 row_cols[total_nnz]
 * (core facet indices), float32 row_vals[total_nnz] (view factors), char
 * json[json_len], and, only when has_names is 1, char names[n_cubes][kNameLen].
 * The names block comes last, so a reader that ignores has_names reads every
 * other part at the same offsets.
 *
 * The engine checks n_faces_core and geomhash_core against the run, and
 * ring_hash when both the cache and the run have a nonzero value. The other
 * fields describe how the cache was built and are not compared.
 */
struct FcgHeader {
    char     magic[4];            // "FCG1"
    uint32_t version;             // 1
    uint32_t n_cubes;
    uint32_t n_faces_per_cube;    // == kNumFaces
    uint64_t total_nnz;           // Number of stored view-factor entries over all patches

    /// sum_i (A_i + (i+1) A_i 1e-9) over the core facet areas A_i, the
    /// mesh-identity hash also used by PTM_HMATRIX_VF_REPLACE
    double   geomhash_core;
    uint64_t n_faces_core;
    /// FNV-1a 64-bit hash of the occluder PLY file bytes, with prime
    /// 1099511628211 and offset basis 1469598103934665603 (not the standard
    /// 14695981039346656037), 0 if there is no ring. An identity check, not a
    /// cryptographic signature.
    uint64_t ring_hash;
    double   center_lat_deg;      // Site center latitude [deg]
    double   center_lon_deg;      // Site center longitude [deg]
    double   spacing_m;           // Lattice spacing [m]
    double   radius_m;            // Lattice radius [m]. < 0 means no lattice.
    double   height_m;            // Cube-center height above the terrain along U [m]
    double   edge_m;              // Cube edge [m]. Sets only the shadow-probe spread.
    uint32_t n_rays;              // Rays per patch
    uint32_t sampler_id;          // SamplerId
    uint64_t seed;                // Seed of the Cranley-Patterson shifts
    double   truncate_rel;        // Drop entries below truncate_rel x row maximum, 0 keeps all

    // How height and edge were chosen
    double   height_factor;       // 0 when an absolute height_m was given
    double   edge_factor;         // 0 when an absolute edge_m was given
    double   local_median_edge_m; // Median equivalent edge of the core facets near the center [m]

    // Site frame, body-fixed
    /// Frame origin: the point on the site vertical at the mean radius of the
    /// core facet centroids [m]
    double   frame_origin[3];
    double   frame_east[3];       // Unit vector E
    double   frame_north[3];      // Unit vector N
    double   frame_up[3];         // Unit vector U, the radial direction at the site center
    /// Largest angle between U and the radial direction of a cube center [deg]
    double   frame_max_tilt_deg;

    uint32_t json_len;            // Length of the JSON block [bytes]
    uint32_t has_names;           // 1 if the names block is present
};

/// Maximum length of a location name, including the terminating NUL.
constexpr int kNameLen = 32;

/// grid_i and grid_j of a cube placed at a named location rather than on the
/// lattice (INT32_MIN).
constexpr int32_t kNamedGridIndex = -2147483647 - 1;

/// One cube: its placement and the core facet below it.
struct CubeRecord {
    /// Lattice indices, with x_m = grid_i spacing and y_m = grid_j spacing.
    /// kNamedGridIndex for a named location, whose x_m and y_m are its offsets
    /// computed from latitude and longitude.
    int32_t  grid_i, grid_j;
    double   x_m, y_m;            // Offsets from the frame origin along E and N [m]
    double   center[3];           // Cube center, body-fixed [m]
    int32_t  face_id;             // Core facet hit by the vertical ray below the cube
    /// Cube edge [m]. It sets the shadow-probe spread. It equals the header
    /// edge_m unless a named location gives its own. 0 in older caches, where
    /// readers use the header value.
    float    edge_m;
    float    slope_deg;           // acos(n . U) of the facet below [deg]
    /// atan2(n . E, n . N), the azimuth the facet faces, clockwise from north, 0-360 [deg]
    float    aspect_deg;
    float    area_m2;             // Area of the facet below [m^2]
    /// (P - frame_origin) . U, height of the terrain point P below the cube [m]
    float    elev_m;
    /// Height of the cube center above P along U [m]. Equals the header
    /// height_m unless a named location gives its own.
    double   height_achieved_m;
};

/// One face of one cube, treated as an oriented differential patch at the cube center.
struct PatchRecord {
    uint64_t row_offset;          // Start of this patch's entries in row_cols and row_vals
    uint32_t row_len;             // Number of core facets this patch sees
    uint32_t n_faces_50pct;       // Fewest facets whose entries sum to half the stored row
    float    f_sky;               // Fraction of rays that escape to space
    float    f_ring;              // Fraction of rays that hit the occluder ring (no radiosity)
    float    f_max;               // Largest view-factor entry of the row
    float    closure_residual;    // |sum_j F_j + f_sky + f_ring - 1|, a bookkeeping check
    /// Split-half total variation 0.5 sum_j |F_a[j] - F_b[j]| between the two
    /// independent half-rows. For radiosities 0 <= B_j <= B_max the half-row
    /// fluxes differ by at most (splithalf_tv + |sum_j F_a[j] - sum_j F_b[j]| / 2)
    /// B_max, which is splithalf_tv B_max when the two half-rows see the same
    /// total terrain fraction.
    float    splithalf_tv;
    float    splithalf_fsky;      // |f_sky_a - f_sky_b|
};

/**
 * @brief Header of the .fcb flux output.
 *
 * Followed by, in order: float64 flux[n_cubes][kNumFaces][kNumComponents][n_steps]
 * [W m^-2], float64 t_face[n_cubes][n_steps] (surface temperature of the facet
 * below each cube [K]), uint8 penumbral[n_cubes][n_steps], float32
 * f_sky, f_ring and f_max, each [n_cubes][kNumFaces], CubeRecord cubes[n_cubes],
 * float64 epoch_et[n_steps] (ephemeris time [s past J2000]), char
 * epoch_utc[n_steps][24], char json[json_len], and, only when has_names is 1,
 * char names[n_cubes][kNameLen]. As in the .fcg, the names block comes last.
 */
struct FcbHeader {
    char     magic[4];            // "FCB1"
    uint32_t version;             // 1
    uint32_t n_cubes;
    uint32_t n_faces_per_cube;    // == kNumFaces
    uint32_t n_components;        // == kNumComponents
    uint32_t n_steps;             // Output steps only, without equilibration
    uint64_t equilibration_steps;
    /// Integrated steps. Can exceed equilibration plus output by a look-ahead step.
    uint64_t total_time_steps;
    double   height_m;            // Cache-level height and edge [m], from the .fcg
    double   edge_m;
    double   spacing_m;
    double   radius_m;
    double   frame_origin[3];     // Site frame, copied from the .fcg
    double   frame_east[3];
    double   frame_north[3];
    double   frame_up[3];
    uint32_t json_len;            // Length of the JSON block [bytes]
    uint32_t has_names;           // 1 if the names block is present
};

#pragma pack(pop)

// closure_residual tests bookkeeping, not sampling accuracy. F_j, f_sky and
// f_ring are ray counts divided by N and sum to 1 up to round-off, so a
// nonzero residual means a ray was dropped or counted twice. splithalf_tv
// measures the sampling error.

}  // namespace fluxcubes
}  // namespace ptm

#endif  // PTM_FLUX_CUBE_FORMAT_H
