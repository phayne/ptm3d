/**
 * @file ice_retention.h
 * @brief Ice retention criterion: the depth of the ice table after an age tau.
 *
 * At the start of the age, ice fills the pore space of every layer of the
 * column (or a stated weight fraction of it). Ice is lost by diffusion of vapor
 * through the dry regolith that forms above it, at the time-mean rate the
 * thermal model gives for each depth, so the ice table retreats downward. The
 * product is the depth of the ice table at tau and the layer that holds it, or
 * "none within the column" when the column is exhausted before tau
 * (right-censored: deeper than the column, or absent).
 *
 * Physics (Schorghofer and Taylor, 2007, Sec. 4.1, Eqs. 11-12, in series with
 * the kinetic resistance of the ice surface). E is the Hertz-Knudsen number
 * flux of bare ice [m^-2 s^-1] (ice_table.h), mu the mass of a water molecule,
 * ell(z) the transport length (Knudsen diffusivity D_K = v ell / 8 with v the
 * mean molecular speed) and Lambda(z) = int_0^z dz'/ell(z'). Then
 *
 *     <J(z)> = mu <E(z)> / (1 + 2 Lambda(z))                            (2)
 *     m(z) dz/dt = <J(z)>               (moving boundary, quasi-steady)  (3)
 *     t(z) = int_0^z m(z') [1 + 2 Lambda(z')] / (mu <E(z')>) dz'         (4)
 *     t(z_tau) = tau                                                     (5)
 *
 * m(z) is the initial ice mass per unit bulk volume. <E(z)> is the time mean
 * of the rate at depth z over the integration window (the accumulator of
 * ice_table.h), not E at the mean temperature.
 *
 * Discretization. Layer j is the control volume of node j: layer 0 is
 * [0, z_1/2], layer j is [(z_{j-1} + z_j)/2, (z_j + z_{j+1})/2] and the last
 * layer ends at z_bot. Between nodes, log <E> is linear in z. Each node
 * interval is split into kRetentionSubsteps equal sub-steps. m and ell are
 * evaluated at the sub-step midpoints, so a material discontinuity on a
 * sub-step boundary is represented without error. The sum for Lambda is exact
 * for piecewise-constant ell, and the integrand of (4), (A + B x) exp(-c x) on a
 * sub-step, is integrated in closed form. The root of (5) is found within its
 * sub-step by Newton iteration inside a shrinking bracket. The integral is
 * exact for a rate whose logarithm is linear between nodes, however steeply
 * the rate falls. The remaining error is that of the log-linear interpolation
 * of <E> between nodes, second order in the node spacing.
 *
 * The material model is confined to makeIceColumn(): the inventory m(z) and
 * the transport length ell(z), both from the regolith density profile of the
 * thermal model. A different porosity or permeability model replaces only
 * that function.
 */

#ifndef ICE_RETENTION_H
#define ICE_RETENTION_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ice {

// Sub-steps per node interval. Even, so that every layer boundary, the
// midpoint between two nodes, is a sub-step boundary.
constexpr int kRetentionSubsteps = 16;

// <E> below this [m^-2 s^-1] is replaced by it inside the logarithm. A
// time mean of 0 means every term of the sum was dropped (T below
// about 56 K throughout the window, see IceStabilityAccumulator). A rate this
// small gives lifetimes of order 1e200 Gyr, so the floor never decides a class.
// Faces whose surface rate is 0 have their own class.
constexpr double kRetentionRateFloor = 1.0e-200;

// Version tag of the criterion, written to every provenance record
constexpr const char* kIceRetentionVersion = "retention-v2 (2026-11-18)";

/// Initial ice inventory: pores filled with ice, or a fixed weight fraction of ice
enum class IceInventory { PoreFilling, WeightFraction };

const char* iceInventoryName(IceInventory inv);           // "pore_filling" or "weight_fraction"
/// Set out from "pore_filling" or "weight_fraction". Returns false for any other string.
bool parseIceInventory(const std::string& s, IceInventory& out);

/// Parameters of the retention criterion. Validated by validateIceRetentionParams().
struct IceRetentionParams {
    double       age_gyr            = 1.0;     // Age tau [Gyr]
    IceInventory inventory          = IceInventory::PoreFilling;
    double       weight_fraction    = 0.056;   // Ice / (ice + dry regolith) by mass, WeightFraction only
    // Grain density rho_g [kg m^-3], giving the porosity phi = 1 - rho/rho_g.
    // No default: it is a property of the body's regolith (resolveRetentionGrainDensity).
    double       grain_density_kgm3 = 0.0;
    std::string  body;                         // Body name, for the record
    std::string  grain_density_source;         // Source of rho_g, for the record
    double       ice_density_kgm3   = 917.0;   // rho_ice [kg m^-3], pore filling and exposed-ice loss
    double       hop_length_m       = 75.0e-6; // Transport length ell [m] (grain_hop_length_um)
    // Regolith bulk density of the thermal model [kg m^-3],
    // rho(z) = rho_deep + (rho_surface - rho_deep) exp(-z/H) (Hayne et al., 2017, Eq. A2).
    // H may be set per face (h_parameter_map or thermal_inertia_map).
    double       rho_surface_kgm3   = -1.0;
    double       rho_deep_kgm3      = -1.0;
    double       density_scale_m    = -1.0;    // H [m]. A per-face map is passed separately.
};

/// Empty string when the parameters are usable, otherwise the reasons they are not
std::string validateIceRetentionParams(const IceRetentionParams& p);

/**
 * @brief Grain density for the retention criterion, or the reason it does not apply.
 *
 * The criterion describes ice in the pores of a regolith of rock grains. A
 * body of material "water_ice" (a regolith of ice grains, such as Europa) is
 * an error whatever the configuration, since a rock grain density would turn
 * most of an ice regolith into pore ice. Otherwise a configured value > 0 is
 * used, then the body's value for material "silicate". A body of unknown
 * material (a generic body) without a configured value is an error.
 *
 * @param body                Body name, for messages
 * @param material            Regolith material of the body
 * @param body_grain_density  Body default grain density [kg m^-3], <= 0 if none
 * @param configured          Configured grain density [kg m^-3], <= 0 if not set
 * @param out_kgm3            Set to the grain density on success [kg m^-3]
 * @param source              Set to a description of where the value came from
 * @return Empty string on success, otherwise the reason.
 */
std::string resolveRetentionGrainDensity(const std::string& body, const std::string& material,
                                         double body_grain_density, double configured,
                                         double& out_kgm3, std::string& source);

/// Material of one column on the solver's quadrature grid
struct IceColumnProfile {
    std::vector<double> zq;      // Quadrature points [m], kRetentionSubsteps per node interval
    std::vector<double> m_cell;  // Initial ice mass per bulk volume per sub-step [kg m^-3]
    std::vector<double> lambda;  // Lambda(z) = int_0^z dz/ell at each zq
};

/// Quadrature grid for node depths z_nodes [m], which start at 0 and increase.
/// Empty for fewer than 2 nodes.
std::vector<double> retentionQuadratureGrid(const std::vector<double>& z_nodes);

/**
 * @brief Column material from the regolith density profile with scale H_face.
 *
 * Pore filling gives m = rho_ice phi(z) and a weight fraction w gives
 * m = w/(1 - w) rho(z), with phi = 1 - rho(z)/rho_g. ell is constant.
 *
 * @param p        Parameters
 * @param z_nodes  Node depths [m]
 * @param H_face   Density e-folding scale of this column [m]
 * @param err      If not null, set to the reason when the profile is empty
 * @return The profile, or an empty one where the inventory is not physical
 *         (porosity outside (0, 1), or more ice than the pore space holds).
 */
IceColumnProfile makeIceColumn(const IceRetentionParams& p,
                               const std::vector<double>& z_nodes,
                               double H_face, std::string* err = nullptr);

/// Column profile with m(z) [kg m^-3] and ell(z) [m] evaluated at the sub-step midpoints.
/// Used by the analytic tests and by makeIceColumn().
IceColumnProfile makeIceColumnFromFunctions(const std::vector<double>& z_nodes,
                                            const std::function<double(double)>& m_of_z,
                                            const std::function<double(double)>& ell_of_z);

/// Porosity 1 - rho(z)/rho_g of the regolith at depth z [m] for density scale H [m]
double regolithPorosity(const IceRetentionParams& p, double z, double H);

/// Class of a face in ice_retention_class.bin
enum RetentionClass : std::uint8_t {
    kRetainedTopLayer     = 0,   // The ice table at tau is in layer 0, the surface layer
    kRetainedAtDepth      = 1,   // In a deeper layer of the column
    kNoneWithinColumn     = 2,   // Column exhausted before tau (right-censored)
    kRetainedUnderflow    = 3,   // Surface <E> is 0 (below about 56 K throughout): in layer 0
    kNotEvaluated         = 255  // A non-finite or negative <E> at some node: no value
};

/// Result for one column
struct IceRetentionFace {
    double       z_tau_m      = 0.0;  // Ice-table depth at tau [m], z_bot when none
    int          layer        = -1;   // Layer holding the ice table, -1 when none
    std::uint8_t cls          = kNotEvaluated;
    double       t_top_s      = 0.0;  // Time to exhaust layer 0 [s]
    double       t_column_s   = 0.0;  // Time to exhaust the whole column [s]
    double       exposed_loss_m = 0.0;// Exposed ice lost in tau, mu <E(0)> tau / rho_ice [m]
};

/**
 * @brief Solve Eqs. (4)-(5) for one column.
 * @param z_nodes  Node depths [m]
 * @param E_mean   Time-mean rate <E> at each node [m^-2 s^-1]
 * @param col      Column material on the quadrature grid of z_nodes
 * @param p        Parameters (age, ice density)
 * @return Depth, layer, class and lifetimes. All NaN with kNotEvaluated when
 *         any <E> is negative or not finite.
 */
IceRetentionFace solveIceRetentionColumn(const std::vector<double>& z_nodes,
                                         const double* E_mean,
                                         const IceColumnProfile& col,
                                         const IceRetentionParams& p);

// Per-face products, each written as uint32 N followed by N float32, the
// format of every file in statistics/
struct IceRetentionResult {
    std::vector<float> depth_m;          // ice_depth.bin [m]
    std::vector<float> layer;            // ice_table_layer.bin (-1 none, NaN no value)
    std::vector<float> cls;              // ice_retention_class.bin
    std::vector<float> toplayer_gyr;     // ice_toplayer_lifetime.bin [Gyr]
    std::vector<float> column_gyr;       // ice_column_lifetime.bin [Gyr]
    std::vector<float> exposed_loss_m;   // ice_exposed_loss_tau.bin [m]
    // Number of faces in each class
    long long n_top = 0, n_depth = 0, n_none = 0, n_underflow = 0, n_not_evaluated = 0;
    long long n_lifetime_beyond_float = 0;   // Lifetimes written as FLT_MAX
    long long n_deep_node_underflow = 0;     // Faces with <E> = 0 at a node below the surface
    std::string error;                       // Nonempty when there is no product
};

/**
 * @brief Retention products for every face from the accumulator sums.
 *
 * <E> = sum_E[layer * n_faces + face] / n_samples. The float overload serves
 * the engine and the double overload the chunk merge, with one implementation.
 *
 * @param sum_E       Sums in the accumulator layout [m^-2 s^-1]
 * @param n_faces     Number of faces
 * @param n_layers    Number of nodes, equal to z_nodes.size()
 * @param n_samples   Samples in each sum, > 0
 * @param z_nodes     Node depths [m], z_nodes[0] = 0, strictly increasing
 * @param p           Parameters
 * @param H_per_face  Optional density scale per face [m], n_faces values.
 *                    A value <= 0 uses p.density_scale_m.
 * @param use_openmp  Parallelize over faces when built with OpenMP
 * @return Products and class counts, or a result whose error field states why there is none.
 */
IceRetentionResult computeIceRetention(const float* sum_E, int n_faces, int n_layers,
                                       long long n_samples, const std::vector<double>& z_nodes,
                                       const IceRetentionParams& p,
                                       const std::vector<double>* H_per_face = nullptr,
                                       bool use_openmp = true);
IceRetentionResult computeIceRetention(const double* sum_E, int n_faces, int n_layers,
                                       long long n_samples, const std::vector<double>& z_nodes,
                                       const IceRetentionParams& p,
                                       const std::vector<double>* H_per_face = nullptr,
                                       bool use_openmp = true);

/// Provenance text, one "key: value" line per item: criterion, age, inventory,
/// density profile, transport length, grid and top-layer thickness, samples and class counts.
std::string iceRetentionProvenance(const IceRetentionParams& p,
                                   const std::vector<double>& z_nodes,
                                   long long n_samples,
                                   const IceRetentionResult& r,
                                   const std::vector<double>* H_per_face = nullptr);

/**
 * @brief Write the six product files and stats_dir/ice_retention.txt.
 *
 * The text file holds the provenance, the file list and one
 * "file_crc32: <name> <8 hex digits>" line per product file. The checksums tie
 * the record to the bytes it describes, so a reader can reject an
 * ice_depth.bin that has no record or a record whose checksum does not match.
 *
 * @param stats_dir        Output directory
 * @param r                Products, with an empty error field
 * @param provenance_text  Text from iceRetentionProvenance()
 * @param err              If not null, set to the reason on failure
 * @return True on success.
 */
bool writeIceRetentionProducts(const std::string& stats_dir,
                               const IceRetentionResult& r,
                               const std::string& provenance_text,
                               std::string* err = nullptr);

/// CRC-32 (IEEE 802.3 polynomial, as in zlib, PNG and Python's zlib.crc32).
/// crc continues a running value.
std::uint32_t crc32(const void* data, std::size_t n, std::uint32_t crc = 0);

// Every writer of ice products first removes all ice products present in the
// directory and reports which, so that files from an earlier run or the other
// criterion are not read as this run's.

/// Product file names in statistics/, for both criteria and earlier names
const std::vector<std::string>& iceProductFileNames();
/// File names of the run's saved ice sums in statistics/_raw/
const std::vector<std::string>& iceRawFileNames();
/// Product files present in stats_dir, and with include_raw the _raw files as "_raw/<name>"
std::vector<std::string> listIceProducts(const std::string& stats_dir, bool include_raw);
/// Remove the files listIceProducts() finds and return their names. err lists any that could not
/// be removed, and the caller must then not write next to them.
std::vector<std::string> removeIceProducts(const std::string& stats_dir, bool include_raw,
                                           std::string* err);

/**
 * @brief Ice settings of a run, kept in statistics/_raw/ice_depth_params.txt.
 *
 * The engine writes it and ptm_merge_chunks reads it, so that the chunk merge
 * and an offline re-evaluation use the settings of the run.
 */
struct IceProductRecord {
    std::string criterion = "retention";   // "retention" or "flux"
    bool   criterion_recorded = true;      // False for a record that has no criterion line
    bool   flux_requested = false;         // Flux-criterion product also written
    double flux_threshold_kgm2s = 3.0e-14; // J0 of the flux criterion [kg m^-2 s^-1]
    double hop_length_m = 75.0e-6;         // Transport length [m]
    bool   has_retention = false;          // The retention keys are present
    IceRetentionParams retention;
    bool   per_face_H = false;             // _raw/ice_column_H.bin holds a per-face H
};
/// Write rec as "key value" lines. Returns false on a write error.
bool writeIceProductRecord(const std::string& path, const IceProductRecord& rec);
/// Read a record. Returns false when the file is missing or has neither the flux pair
/// (flux_threshold_kgm2s, grain_hop_length_m) nor the retention keys. A record with no
/// criterion line gives criterion = "flux" and flux_requested = true.
bool readIceProductRecord(const std::string& path, IceProductRecord& rec);

/// Per-face density scale H [m] as uint32 N followed by N float64, written beside the sums
/// only when a per-face map set it
bool writeFaceH(const std::string& path, const std::vector<double>& H);
/// Read a file written by writeFaceH(). Returns false on a read error.
bool readFaceH(const std::string& path, std::vector<double>& H);

} // namespace ice

#endif // ICE_RETENTION_H
