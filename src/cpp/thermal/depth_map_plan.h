/**
 * @file depth_map_plan.h
 * @brief Requested subsurface depths mapped onto the solved grid, with an error budget.
 *
 * Averaging commutes with linear interpolation in z, but max and min do not:
 * max_t[(1-w) T_j + w T_{j+1}] <= (1-w) max_t T_j + w max_t T_{j+1}, with a
 * gap set by the phase lag between adjacent nodes. The average may therefore
 * be interpolated after reduction, but max and min are accumulated in the
 * engine at the requested depth. At a depth between nodes, the error of the
 * instantaneous temperature and the error of its max or min differ, and both
 * are reported per depth. A depth on a node has neither, so snapping to the
 * nearest node is the default.
 *
 * The header has no mesh, Planet, solver or I/O, so tools/test_depth_map_plan
 * and tools/test_thermal_wave_depth test the same arithmetic the engine uses.
 *
 * buildPlan() refuses, rather than warns about: a depth below the deepest
 * solved node or above the shallowest, a negative or non-finite depth, a
 * repeated depth, two depths that resolve to the same file name, an empty or
 * repeated statistic, a grid with fewer than two nodes or not strictly
 * increasing, and a product larger than the size ceiling.
 */
#ifndef PTM_THERMAL_DEPTH_MAP_PLAN_H
#define PTM_THERMAL_DEPTH_MAP_PLAN_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace thermal {
namespace depthmap {

/// Statistics a depth map can carry, the same three as the surface products
/// statistics/temperature_{avg,max,min}.bin.
enum class Stat { Avg, Max, Min };

/// Name of a statistic as used in configuration and file names.
inline const char* statName(Stat s) {
    switch (s) {
        case Stat::Avg: return "avg";
        case Stat::Max: return "max";
        case Stat::Min: return "min";
    }
    return "?";
}

/// Statistic for "avg", "max" or "min". False for any other name.
inline bool statFromName(const std::string& name, Stat& out) {
    if (name == "avg") { out = Stat::Avg; return true; }
    if (name == "max") { out = Stat::Max; return true; }
    if (name == "min") { out = Stat::Min; return true; }
    return false;
}

/// A depth-map request, as configured.
struct Request {
    std::vector<double> depths_m;             // requested depths [m], >= 0
    bool snap_to_node = true;                 // sample the nearest node instead of interpolating
    std::vector<Stat> stats = { Stat::Avg, Stat::Max, Stat::Min };
    // Ceiling on the statistics product [bytes], 0 for none. For scale, 5
    // depths x 3 statistics on 2.4 million faces is 137 MiB.
    std::uint64_t max_bytes = 8ull << 30;     // 8 GiB
};

/// One requested depth, resolved onto the grid.
struct Entry {
    double requested_m = 0.0;   // [m]
    double resolved_m  = 0.0;   // depth sampled [m]
    double residual_m  = 0.0;   // resolved - requested [m], 0 when not snapping
    int    j           = 0;     // lower bracketing node, 0 <= j <= n_layers - 2
    double w           = 0.0;   // weight on node j+1, 0 means node j itself
    bool   on_node     = false;
    std::string field; // e.g. "temperature_z0p050m"

    // Error budget per harmonic h = 1..kBiasHarmonics (index h - 1), per kelvin
    // of that harmonic's amplitude at the surface (see waveBias()). Empty when
    // no skin depth was supplied.
    //
    // bias_inst_per_A is the error of the interpolated temperature at any
    // instant. Summed over the tabulated harmonics with their surface
    // amplitudes, it bounds the interpolation error carried by those harmonics
    // in a time series at this depth and, since |max f - max g| <= max |f - g|,
    // in its max and min, within the wave model. Harmonics above
    // kBiasHarmonics are not included.
    // bias_max_per_A is the error of the max alone, smaller because pointwise
    // errors partly cancel at the peak. It is a scale, not a bound.
    //
    // The fundamental alone is not enough. Harmonic h has skin depth
    // delta/sqrt(h), so the grid is coarser relative to it. Within about one
    // skin depth of the surface its coefficient is larger than the
    // fundamental's. Deeper, its faster decay makes it smaller. A radiatively
    // forced surface temperature is far from a pure cosine, so near the
    // surface the fundamental alone underestimates the error.
    std::vector<double> bias_max_per_A;
    std::vector<double> bias_inst_per_A;
};

// Harmonics in the per-depth error budget. Higher harmonics are not
// tabulated. Their coefficients exceed the fundamental's only within about
// one skin depth of the surface, so the omission matters most there.
constexpr int kBiasHarmonics = 4;

/// Resolved depth map: one Entry per requested depth, in request order.
struct Plan {
    std::vector<Entry>  entries;
    std::vector<double> z;              // grid the plan was built on [m]
    std::vector<Stat>   stats;
    bool   snap_to_node  = true;
    double skin_depth_m  = 0.0;         // [m], 0 when not supplied (no error budget)

    /// True when no depth is planned.
    bool   empty() const { return entries.empty(); }
    /// Number of planned depths.
    size_t size()  const { return entries.size(); }
};

/// File tag for a depth: "z" + depth in meters to three decimals with '.'
/// replaced by 'p' + "m", e.g. 0.05 m gives "z0p050m". Depths that round to the
/// same millimeter share a tag, so buildPlan() refuses such pairs.
inline std::string depthTag(double z_m) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.3f", z_m);
    std::string s(buf);
    for (char& c : s) if (c == '.') c = 'p';
    return "z" + s + "m";
}

/// Output field name for a depth, e.g. "temperature_z0p050m".
inline std::string fieldName(double z_m) {
    return "temperature_" + depthTag(z_m);
}

/**
 * @brief Interpolation error of one harmonic of a damped thermal wave, per unit surface amplitude.
 *
 * The wave is T(z, t) = A e^(-zeta) cos(omega t - zeta) with zeta = z/delta,
 * or A Re[E(zeta) e^(i omega t)] with E(zeta) = e^(-(1+i) zeta) (Carslaw and
 * Jaeger, 1959), and delta = sqrt(kappa P/pi) is the skin depth for period P
 * (Hayne et al., 2017, Eq. A31). Linear interpolation between nodes 1 and 2 with
 * weight w gives amplitude |(1-w) E(zeta1) + w E(zeta2)| against the true
 * e^(-zeta_q). Harmonic h has skin depth delta/sqrt(h), so every zeta is
 * multiplied by sqrt(h).
 *
 * delta is the surface skin depth for uniform properties. Where the local skin
 * depth is larger, zeta and the node spacing in skin depths are both
 * overstated. The first lowers the computed error and the second raises it,
 * so the budget is an estimate whose sign of error depends on depth.
 *
 * @param zeta1, zeta2      Depths of the bracketing nodes in skin depths
 * @param zeta_q            Depth of the sample in skin depths
 * @param w                 Weight on node 2, 0-1
 * @param harmonic          h >= 1, 1 for the fundamental
 * @param bias_max_per_A    |(1-w) E1 + w E2| - e^(-zeta_q): signed error in the amplitude, so in the max
 * @param bias_inst_per_A   |(1-w) E1 + w E2 - E(zeta_q)|: largest error at any instant
 */
inline void waveBias(double zeta1, double zeta2, double zeta_q, double w,
                     int harmonic,
                     double& bias_max_per_A, double& bias_inst_per_A) {
    const double sh = std::sqrt(static_cast<double>(harmonic));
    const double z1 = zeta1 * sh, z2 = zeta2 * sh, zq = zeta_q * sh;
    const double a1 = std::exp(-z1), a2 = std::exp(-z2), aq = std::exp(-zq);
    const double re = (1.0 - w) * a1 * std::cos(z1) + w * a2 * std::cos(z2);
    const double im = -((1.0 - w) * a1 * std::sin(z1) + w * a2 * std::sin(z2));
    const double interp_amp = std::sqrt(re * re + im * im);
    bias_max_per_A = interp_amp - aq;

    const double dre = re - aq * std::cos(zq);
    const double dim = im + aq * std::sin(zq);
    bias_inst_per_A = std::sqrt(dre * dre + dim * dim);
}

/**
 * @brief Refusal message for a depth below the deepest solved node.
 *
 * Shared by the depth map and the per-location depth series
 * (locations/NAME_depths.csv), so both products apply one rule with one wording.
 * Neither extrapolates below the grid. The message names the YAML key
 * thermal.thermal_b, which config_parser.cpp reads into the C++ field
 * thermal.grid_b. The field name is not a configuration key.
 *
 * @param requested_m  Requested depth [m]
 * @param z_bottom_m   Depth of the deepest node [m]
 * @param product      What is refused, e.g. "a map"
 * @param where        Optional label for the location or file
 * @return Message text.
 */
inline std::string tooDeepRefusal(double requested_m, double z_bottom_m,
                                  const char* product,
                                  const std::string& where = std::string()) {
    std::ostringstream os;
    os << "requested depth " << requested_m << " m is below the deepest solved node ("
       << z_bottom_m << " m)";
    if (!where.empty()) os << " " << where;
    os << ". The deepest depth this run can report is " << z_bottom_m
       << " m. Increase thermal.thermal_b (the number of diurnal skin depths to "
          "the bottom node) so the column reaches that depth, or drop the "
          "request; the engine will not extrapolate " << product << ".";
    return os.str();
}

/**
 * @brief Size of the statistics product the plan will write.
 *
 * Each depth and statistic is one file of a uint32 face count followed by one
 * float32 per face. With raw side files, each depth adds a sum file (uint32
 * count, then float64 per face) and a count file (uint32 count, then uint32
 * per face).
 *
 * @param plan      Resolved plan
 * @param n_faces   Faces in the mesh
 * @param with_raw  Include the raw sum and count files
 * @return Size [bytes].
 */
inline std::uint64_t estimateBytes(const Plan& plan, std::size_t n_faces,
                                   bool with_raw) {
    const std::uint64_t F = static_cast<std::uint64_t>(n_faces);
    const std::uint64_t per_field = 4ull + 4ull * F;
    std::uint64_t total = static_cast<std::uint64_t>(plan.entries.size()) *
                          static_cast<std::uint64_t>(plan.stats.size()) * per_field;
    if (with_raw) {
        const std::uint64_t per_raw = (4ull + 8ull * F) + (4ull + 4ull * F);
        total += static_cast<std::uint64_t>(plan.entries.size()) * per_raw;
    }
    return total;
}

/**
 * @brief Checks on a request that do not need the depth grid.
 *
 * Refuses an empty or repeated statistic and a non-finite, negative or
 * repeated depth. Repeated depths are refused, not merged, because merging
 * would hide a configuration error and change the set of files written. The
 * engine runs this before the illumination phase so such errors stop the run
 * early. buildPlan() calls it first.
 *
 * @param req      Request
 * @param refusal  Reason for a false return
 * @return True, with `refusal` empty, if the request passes or has no depths.
 */
inline bool validateRequest(const Request& req, std::string& refusal) {
    refusal.clear();
    if (req.depths_m.empty()) return true;   // depth map off

    if (req.stats.empty()) {
        refusal = "output.map_depth_stats is empty; a depth map with no statistic "
                  "would write nothing. Use [avg, max, min] or remove "
                  "output.map_depths_m.";
        return false;
    }
    for (std::size_t a = 0; a < req.stats.size(); ++a) {
        for (std::size_t b = a + 1; b < req.stats.size(); ++b) {
            if (req.stats[a] == req.stats[b]) {
                refusal = std::string("output.map_depth_stats lists '") +
                          statName(req.stats[a]) + "' twice.";
                return false;
            }
        }
    }
    for (double d : req.depths_m) {
        if (!std::isfinite(d)) {
            refusal = "output.map_depths_m contains a non-finite depth.";
            return false;
        }
        if (d < 0.0) {
            std::ostringstream os;
            os << "output.map_depths_m contains a negative depth (" << d
               << " m). Depth is measured downward from the surface; 0.0 is the "
                  "surface node.";
            refusal = os.str();
            return false;
        }
    }
    // Repeated requested depths
    for (std::size_t a = 0; a < req.depths_m.size(); ++a) {
        for (std::size_t b = a + 1; b < req.depths_m.size(); ++b) {
            if (req.depths_m[a] == req.depths_m[b]) {
                std::ostringstream os;
                os << "output.map_depths_m lists " << req.depths_m[a]
                   << " m twice (entries " << a << " and " << b
                   << "). Remove the duplicate; this is not deduplicated, because "
                      "a silent dedupe would change the set of files written.";
                refusal = os.str();
                return false;
            }
        }
    }
    return true;
}

/**
 * @brief Resolve a request onto the solved depth grid.
 *
 * Runs validateRequest(), then the grid checks, then places each depth. With
 * snap_to_node the depth moves to the nearest node (ties go to the shallower
 * node). Otherwise it is interpolated linearly between its bracketing nodes.
 *
 * @param req           Request
 * @param z             Solved depth grid [m], strictly increasing
 * @param n_layers      Nodes in z, >= 2
 * @param skin_depth_m  Surface diurnal skin depth [m], or <= 0 if unknown (no error budget)
 * @param n_faces       Faces, for the size ceiling. 0 skips the ceiling.
 * @param with_raw      Include raw side files in the size
 * @param out           Plan. Not to be used after a refusal, when it may be partly filled.
 * @param refusal       Reason for a false return
 * @param warnings      Appended to, never cleared. Warnings do not stop the run.
 * @return True if the request is accepted or has no depths (check out.empty()).
 */
inline bool buildPlan(const Request& req,
                      const double* z, int n_layers,
                      double skin_depth_m,
                      std::size_t n_faces, bool with_raw,
                      Plan& out, std::string& refusal,
                      std::vector<std::string>& warnings) {
    out = Plan{};
    if (!validateRequest(req, refusal)) return false;

    if (req.depths_m.empty()) {
        // No depths requested, the default. The caller checks plan.empty().
        return true;
    }

    if (!z || n_layers < 2) {
        refusal = "output.map_depths_m needs a solved depth grid with at least two "
                  "nodes; this run has " + std::to_string(n_layers) + ".";
        return false;
    }
    for (int i = 1; i < n_layers; ++i) {
        if (!(z[i] > z[i - 1])) {
            refusal = "the solved depth grid is not strictly increasing at node " +
                      std::to_string(i) + " (z[" + std::to_string(i - 1) + "]=" +
                      std::to_string(z[i - 1]) + ", z[" + std::to_string(i) + "]=" +
                      std::to_string(z[i]) + "); a depth map cannot be interpolated "
                      "on it.";
            return false;
        }
    }

    const double z_top = z[0];
    const double z_bot = z[n_layers - 1];

    out.z.assign(z, z + n_layers);
    out.stats = req.stats;
    out.snap_to_node = req.snap_to_node;
    out.skin_depth_m = (skin_depth_m > 0.0) ? skin_depth_m : 0.0;

    for (double d : req.depths_m) {
        if (d < z_top) {
            // Reachable only if z[0] > 0, since d >= 0
            std::ostringstream os;
            os << "requested depth " << d << " m is ABOVE the shallowest solved node ("
               << z_top << " m). Extrapolating above the grid is refused.";
            refusal = os.str();
            return false;
        }
        // Below the deepest node is refused, not extrapolated. A map that is
        // solved over part of its area and extrapolated over the rest cannot be
        // told apart downstream.
        if (d > z_bot) {
            refusal = tooDeepRefusal(d, z_bot, "a map");
            return false;
        }

        Entry e;
        e.requested_m = d;

        // Bracket: largest j with z[j] <= d, capped so that j + 1 is a node
        int j = static_cast<int>(std::upper_bound(z, z + n_layers, d) - z) - 1;
        if (j < 0) j = 0;
        if (j > n_layers - 2) j = n_layers - 2;
        const double h = z[j + 1] - z[j];
        double w = (h > 0.0) ? (d - z[j]) / h : 0.0;
        if (w < 0.0) w = 0.0;
        if (w > 1.0) w = 1.0;

        if (req.snap_to_node) {
            const int jn = (w <= 0.5) ? j : (j + 1);
            e.j = std::min(jn, n_layers - 2);
            e.w = (jn == e.j) ? 0.0 : 1.0;      // the deepest node is j = n_layers - 2 with w = 1
            e.resolved_m = z[jn];
            e.on_node = true;
        } else {
            e.j = j;
            e.w = w;
            e.resolved_m = d;
            e.on_node = (w == 0.0);
        }
        e.residual_m = e.resolved_m - e.requested_m;
        e.field = fieldName(e.resolved_m);

        if (out.skin_depth_m > 0.0) {
            const double inv = 1.0 / out.skin_depth_m;
            e.bias_max_per_A.assign(kBiasHarmonics, 0.0);
            e.bias_inst_per_A.assign(kBiasHarmonics, 0.0);
            for (int h = 1; h <= kBiasHarmonics; ++h) {
                waveBias(z[e.j] * inv, z[e.j + 1] * inv, e.resolved_m * inv, e.w, h,
                         e.bias_max_per_A[h - 1], e.bias_inst_per_A[h - 1]);
            }
        }

        out.entries.push_back(e);
    }

    // Two depths with the same file name would overwrite each other. With
    // snapping this happens whenever two requests share a nearest node.
    for (std::size_t a = 0; a < out.entries.size(); ++a) {
        for (std::size_t b = a + 1; b < out.entries.size(); ++b) {
            if (out.entries[a].field == out.entries[b].field) {
                std::ostringstream os;
                os << "requested depths " << out.entries[a].requested_m << " m and "
                   << out.entries[b].requested_m << " m both resolve to "
                   << out.entries[a].resolved_m << " m (file '"
                   << out.entries[a].field << "_*.bin')";
                if (req.snap_to_node) {
                    os << " after snapping to the nearest grid node. Set "
                          "output.map_depth_snap_to_node: false to sample them "
                          "separately (and read the interpolation bias reported in "
                          "statistics/depth_map_z.json first), or drop one.";
                } else {
                    os << ". Depth file names carry three decimals (1 mm).";
                }
                refusal = os.str();
                out = Plan{};
                return false;
            }
        }
    }

    if (n_faces > 0 && req.max_bytes > 0) {
        const std::uint64_t bytes = estimateBytes(out, n_faces, with_raw);
        if (bytes > req.max_bytes) {
            std::ostringstream os;
            os << "the requested depth product is " << (bytes / (1024.0 * 1024.0))
               << " MiB (" << out.entries.size() << " depths x " << out.stats.size()
               << " statistics x " << n_faces << " faces"
               << (with_raw ? " + merge-friendly raw side files" : "")
               << "), over the " << (req.max_bytes / (1024.0 * 1024.0))
               << " MiB ceiling. Request fewer depths or fewer statistics.";
            refusal = os.str();
            out = Plan{};
            return false;
        }
    }

    if (out.skin_depth_m <= 0.0) {
        warnings.push_back(
            "depth map: no skin depth was available, so the per-depth "
            "interpolation error budget could not be computed and is reported as "
            "null in statistics/depth_map_z.json.");
    }
    if (!req.snap_to_node) {
        warnings.push_back(
            "depth map: output.map_depth_snap_to_node is false, so off-node depths "
            "are linearly interpolated. See the per-depth bias in "
            "statistics/depth_map_z.json -- at lunar-equatorial amplitude the "
            "instantaneous interpolation error alone is ~0.195 K, over the 0.15 K "
            "floor by itself.");
    }
    return true;
}

/**
 * @brief Temperature at a planned depth from one face's column.
 *
 * (1 - w) T[j] + w T[j+1], with node values returned unrounded when w is 0 or 1.
 *
 * @param e       Planned depth
 * @param column  Node temperatures [K] of one face
 * @param stride  Elements between consecutive layers: 1 for a contiguous column,
 *                THERMAL_BATCH_SIZE for the SIMD batch's layer-major arrays
 * @return Temperature [K].
 * @note The OpenCL thermal kernel (gpu/thermal_kernels.cl) implements the same
 *       interpolation. Change both together.
 */
template <typename T>
inline double sampleColumn(const Entry& e, const T* column, std::ptrdiff_t stride) {
    const double a = static_cast<double>(column[static_cast<std::ptrdiff_t>(e.j) * stride]);
    if (e.on_node && e.w == 0.0) return a;   // node value, unrounded
    const double b = static_cast<double>(column[static_cast<std::ptrdiff_t>(e.j + 1) * stride]);
    if (e.w == 1.0) return b;                // node value, unrounded
    return (1.0 - e.w) * a + e.w * b;
}

/**
 * @brief Sum, max and min of the temperature at each planned depth and face over an output window.
 *
 * Each face's entries are written only by the thread or work item that owns
 * the face, so no atomics are needed.
 */
struct Accumulator {
    std::size_t n_depths = 0;
    std::size_t n_faces  = 0;
    std::vector<double> sum;          // [K], n_depths * n_faces, index d * n_faces + f
    std::vector<double> vmax;         // [K], same layout
    std::vector<double> vmin;         // [K], same layout
    // Samples folded in, per face. This is what the raw count files carry and
    // what ptm_merge_chunks divides by. A count of zero, not the sentinel,
    // marks a face never folded in.
    std::vector<std::uint32_t> count;

    /// True when allocated with matching array sizes.
    bool ready() const {
        return n_depths > 0 && n_faces > 0 &&
               sum.size() == n_depths * n_faces &&
               vmax.size() == sum.size() && vmin.size() == sum.size() &&
               count.size() == n_faces;
    }

    /// Size for `depths` x `faces` and reset every entry.
    void allocate(std::size_t depths, std::size_t faces) {
        n_depths = depths;
        n_faces  = faces;
        sum.assign(depths * faces, 0.0);
        // Max and min start at -/+ the largest finite double, not infinity.
        // The OpenCL kernel is built with -cl-fast-relaxed-math, which lets the
        // compiler assume operands are finite. Host and device use finite
        // sentinels of the same kind.
        vmax.assign(depths * faces, -std::numeric_limits<double>::max());
        vmin.assign(depths * faces,  std::numeric_limits<double>::max());
        count.assign(faces, 0u);
    }

    /// Reset one face. Used when radiation coupling integrates a face again, so
    /// the new pass replaces the first iteration's contribution instead of
    /// adding to it.
    void resetFace(std::size_t face) {
        for (std::size_t d = 0; d < n_depths; ++d) {
            const std::size_t idx = d * n_faces + face;
            sum[idx]  = 0.0;
            vmax[idx] = -std::numeric_limits<double>::max();
            vmin[idx] =  std::numeric_limits<double>::max();
        }
        count[face] = 0u;
    }

    /**
     * @brief Fold one face's column at one output time into the sums.
     *
     * @param plan              Planned depths
     * @param face              Face index
     * @param column            Node temperatures [K]
     * @param stride            Elements between consecutive layers (see sampleColumn())
     * @param surface_override  If not null, the surface temperature [K] to use in place of node 0.
     *                          The engine re-solves the surface balance at each output time
     *                          (outputSurfaceTempBatch), so passing that value keeps z = 0 equal
     *                          to statistics/temperature_*.bin.
     * @param frame_out         If not null, each depth's value is also stored as float32 at
     *                          frame_out[d * frame_stride] (output.map_depths_per_step)
     * @param frame_stride      Elements between depths in frame_out
     * @note The override is a pointer and not a NaN sentinel because this header may be
     *       built with -ffast-math, under which std::isnan() can fold to false.
     */
    template <typename T>
    void addColumn(const Plan& plan, std::size_t face,
                   const T* column, std::ptrdiff_t stride,
                   const double* surface_override = nullptr,
                   float* frame_out = nullptr, std::size_t frame_stride = 0) {
        const bool have_override = (surface_override != nullptr);
        for (std::size_t d = 0; d < plan.entries.size(); ++d) {
            const Entry& e = plan.entries[d];
            double v;
            if (have_override && e.j == 0) {
                const double a = *surface_override;
                if (e.on_node && e.w == 0.0) {
                    v = a;
                } else {
                    const double b = static_cast<double>(column[stride]);
                    v = (e.w == 1.0) ? b : (1.0 - e.w) * a + e.w * b;
                }
            } else {
                v = sampleColumn(e, column, stride);
            }
            const std::size_t idx = d * n_faces + face;
            sum[idx] += v;
            if (v > vmax[idx]) vmax[idx] = v;
            if (v < vmin[idx]) vmin[idx] = v;
            if (frame_out) frame_out[d * frame_stride] = static_cast<float>(v);
        }
        ++count[face];
    }
};

/**
 * @brief Full solved column at every output frame for a few faces.
 *
 * Gives the per-location depth series (locations/NAME_depths.csv) the same
 * column as the mesh-wide solution at that face. The native column is stored,
 * not the planned depths. Interpolating a time series after storage gives the
 * same values as before, unlike max and min. Memory is
 * 8 n_slots n_frames n_layers bytes.
 *
 * @note Every (slot, frame) is marked when written. A solver path that never
 *       calls record() leaves zeros that look like data, so callers must check
 *       complete() before using any column.
 */
struct Series {
    std::vector<int>          slot_of_face;   // n_faces, -1 = not recorded
    std::vector<double>       T;              // [K], index (slot * n_frames + frame) * n_layers + l
    std::vector<std::uint8_t> covered;        // n_slots * n_frames, 1 = written
    // Nonzero (kBadLayerCount or kBadNodeZ) when the face was solved on a grid
    // other than the one the recorder was sized for, as happens with a per-face
    // H map and ADAPTIVE_GRID. The slot is then unusable.
    std::vector<std::uint8_t> slot_bad;       // n_slots
    std::vector<int>          face_of_slot;   // n_slots
    std::size_t n_slots  = 0;
    std::size_t n_frames = 0;
    std::size_t n_layers = 0;

    /// True when allocated with matching array sizes.
    bool ready() const {
        return n_slots > 0 && n_frames > 0 && n_layers > 0 &&
               T.size() == n_slots * n_frames * n_layers &&
               covered.size() == n_slots * n_frames;
    }

    /**
     * @brief Size the recorder and assign one slot per distinct face.
     *
     * Several sites can resolve to one face, so faces are merged and the
     * caller maps each site to its slot with slot(). A slot per site would
     * leave the duplicate slots unwritten and complete() would fail.
     *
     * @param n_faces      Faces in the mesh
     * @param faces_in     Global face index of each site. Indices outside [0, n_faces) are skipped.
     * @param n_frames_in  Output frames
     * @param n_layers_in  Layers per column, >= 2
     * @param max_bytes    Memory ceiling [bytes], 0 for none
     * @param refusal      Reason for a false return
     * @return False with no site, no frame, fewer than two layers, no site on
     *         a mesh face, or a size above max_bytes.
     */
    bool allocate(std::size_t n_faces, const std::vector<int>& faces_in,
                  std::size_t n_frames_in, std::size_t n_layers_in,
                  std::uint64_t max_bytes, std::string& refusal) {
        *this = Series{};
        if (faces_in.empty() || n_frames_in == 0 || n_layers_in < 2) {
            refusal = "the per-location column recorder needs at least one site, "
                      "one frame and two depth layers.";
            return false;
        }
        std::vector<int> faces;
        faces.reserve(faces_in.size());
        for (int f : faces_in) {
            if (f < 0 || static_cast<std::size_t>(f) >= n_faces) continue;
            if (std::find(faces.begin(), faces.end(), f) == faces.end())
                faces.push_back(f);
        }
        if (faces.empty()) {
            refusal = "none of the requested sites resolved to a mesh face.";
            return false;
        }
        const std::uint64_t bytes =
            static_cast<std::uint64_t>(faces.size()) * n_frames_in * n_layers_in * 8ull;
        if (max_bytes > 0 && bytes > max_bytes) {
            std::ostringstream os;
            os << "recording the mesh column at " << faces.size() << " site(s) x "
               << n_frames_in << " frame(s) x " << n_layers_in << " layer(s) would "
               << "need " << (bytes / (1024.0 * 1024.0)) << " MiB, over the "
               << (max_bytes / (1024.0 * 1024.0)) << " MiB ceiling.";
            refusal = os.str();
            return false;
        }
        n_slots  = faces.size();
        n_frames = n_frames_in;
        n_layers = n_layers_in;
        face_of_slot = faces;
        slot_of_face.assign(n_faces, -1);
        for (std::size_t s = 0; s < faces.size(); ++s) {
            slot_of_face[static_cast<std::size_t>(faces[s])] = static_cast<int>(s);
        }
        T.assign(n_slots * n_frames * n_layers, 0.0);
        covered.assign(n_slots * n_frames, 0u);
        slot_bad.assign(n_slots, 0u);
        return true;
    }

    /// Slot of a face, or -1 if it is not recorded.
    int slot(std::size_t face) const {
        return (face < slot_of_face.size()) ? slot_of_face[face] : -1;
    }

    // Reasons a slot is unusable. record() sets kBadLayerCount. The CPU scalar
    // path sets kBadNodeZ through markBad() when a face's grid has the right
    // layer count but different node depths. They are kept apart so each check
    // can be tested on its own.
    static constexpr std::uint8_t kBadLayerCount = 1u;
    static constexpr std::uint8_t kBadNodeZ      = 2u;
    /// Mark a slot unusable for `reason`.
    void markBad(int slot_i, std::uint8_t reason = kBadNodeZ) {
        if (slot_i >= 0 && static_cast<std::size_t>(slot_i) < n_slots)
            slot_bad[static_cast<std::size_t>(slot_i)] = reason;
    }

    /// Column [K] of a slot at a frame, n_layers values.
    double* columnAt(std::size_t slot_i, std::size_t frame) {
        return &T[(slot_i * n_frames + frame) * n_layers];
    }
    const double* columnAt(std::size_t slot_i, std::size_t frame) const {
        return &T[(slot_i * n_frames + frame) * n_layers];
    }

    /**
     * @brief Store one face's column at one frame.
     *
     * Overwrites, so a face integrated again after radiation coupling replaces
     * its first-iteration column. Out-of-range slots and frames are ignored. A
     * column with a different layer count marks the slot kBadLayerCount.
     *
     * @param slot_i            Slot from slot()
     * @param frame             Output frame
     * @param column            Node temperatures [K]
     * @param stride            Elements between consecutive layers
     * @param column_layers     Layers in `column`
     * @param surface_override  If not null, the surface temperature [K] for node 0,
     *                          as in Accumulator::addColumn()
     */
    template <typename T2>
    void record(int slot_i, std::size_t frame,
                const T2* column, std::ptrdiff_t stride,
                std::size_t column_layers,
                const double* surface_override = nullptr) {
        if (slot_i < 0 || static_cast<std::size_t>(slot_i) >= n_slots) return;
        if (frame >= n_frames) return;
        if (column_layers != n_layers) {
            slot_bad[static_cast<std::size_t>(slot_i)] = kBadLayerCount;
            return;
        }
        double* dst = columnAt(static_cast<std::size_t>(slot_i), frame);
        for (std::size_t i = 0; i < n_layers; ++i) {
            dst[i] = static_cast<double>(
                column[static_cast<std::ptrdiff_t>(i) * stride]);
        }
        if (surface_override) dst[0] = *surface_override;
        covered[static_cast<std::size_t>(slot_i) * n_frames + frame] = 1u;
    }

    /// True if every slot is usable and every frame was written. Otherwise
    /// false, with the first problem in `why`.
    bool complete(std::string& why) const {
        if (!ready()) { why = "the recorder was never allocated"; return false; }
        for (std::size_t s = 0; s < n_slots; ++s) {
            if (slot_bad[s]) {
                std::ostringstream os;
                os << "site slot " << s << " (face " << face_of_slot[s] << ") was solved on "
                   << (slot_bad[s] == kBadLayerCount
                           ? "a column with a different NUMBER OF LAYERS from"
                           : "a grid whose NODE DEPTHS differ from")
                   << " the reference grid this recorder was sized for";
                why = os.str();
                return false;
            }
            std::size_t missing = 0;
            for (std::size_t f = 0; f < n_frames; ++f)
                if (!covered[s * n_frames + f]) ++missing;
            if (missing) {
                std::ostringstream os;
                os << "site slot " << s << " (face " << face_of_slot[s] << ") is "
                   << "missing " << missing << " of " << n_frames
                   << " frames -- the solver path that ran does not record columns";
                why = os.str();
                return false;
            }
        }
        return true;
    }
};

/**
 * @brief Depth-map manifest (statistics/depth_map_z.json) as JSON text.
 *
 * Records, per depth, the requested and resolved depths, the bracketing node
 * and weight, the output field and the predicted error budget per harmonic,
 * together with the native grid and the run context.
 *
 * @param plan                 Resolved plan
 * @param grid_fingerprint     state_io::gridFingerprint() of the solved grid
 * @param n_faces              Faces in the mesh
 * @param accumulation_window  Description of the window
 * @param solver_path          Solver that produced the map
 * @return JSON text.
 */
inline std::string toJson(const Plan& plan,
                          const std::string& grid_fingerprint,
                          std::size_t n_faces,
                          const std::string& accumulation_window,
                          const std::string& solver_path) {
    auto num = [](double v) {
        if (!std::isfinite(v)) return std::string("null");
        std::ostringstream os;
        os.precision(17);
        os << v;
        return os.str();
    };
    auto arr = [&num](const std::vector<double>& v) {
        if (v.empty()) return std::string("null");
        std::ostringstream os;
        os << "[";
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (i) os << ", ";
            os << num(v[i]);
        }
        os << "]";
        return os.str();
    };
    std::ostringstream os;
    os << "{\n";
    os << "  \"schema\": \"ptm3d-depth-map/1\",\n";
    os << "  \"grid_fingerprint\": \"" << grid_fingerprint << "\",\n";
    os << "  \"solver_path\": \"" << solver_path << "\",\n";
    os << "  \"n_faces\": " << n_faces << ",\n";
    os << "  \"accumulation_window\": \"" << accumulation_window << "\",\n";
    os << "  \"snap_to_node\": " << (plan.snap_to_node ? "true" : "false") << ",\n";
    os << "  \"skin_depth_m\": " << num(plan.skin_depth_m) << ",\n";
    os << "  \"statistics\": [";
    for (std::size_t i = 0; i < plan.stats.size(); ++i) {
        if (i) os << ", ";
        os << "\"" << statName(plan.stats[i]) << "\"";
    }
    os << "],\n";
    os << "  \"native_z_m\": [";
    for (std::size_t i = 0; i < plan.z.size(); ++i) {
        if (i) os << ", ";
        os << num(plan.z[i]);
    }
    os << "],\n";
    os << "  \"bias_harmonics\": [";
    for (int h = 1; h <= kBiasHarmonics; ++h) { if (h > 1) os << ", "; os << h; }
    os << "],\n";
    os << "  \"bias_units\": \"Each array is indexed by bias_harmonics and is in "
          "kelvin per kelvin of THAT harmonic's amplitude in the surface "
          "temperature series. Combine as sum_h A_h * coefficient_h. "
          "'bias_instantaneous_per_A_by_harmonic' is a RIGOROUS upper bound on the "
          "error of a time series at this depth and, since |max f - max g| <= "
          "max|f-g|, on the error of the max/min maps too. "
          "'bias_max_per_A_by_harmonic' is the SMALLER typical error in the max, "
          "where the pointwise errors partly cancel; it is a scale, not a bound. "
          "Do not substitute one for the other, and do not use the fundamental "
          "alone -- harmonic h propagates with skin depth delta/sqrt(h) and its "
          "coefficient is larger, so a fundamental-only figure under-predicts (~20x "
          "on the engine's own radiatively forced series). All zero at an "
          "on-node depth, which is why snap-to-node is the default.\",\n";
    os << "  \"depths\": [\n";
    for (std::size_t i = 0; i < plan.entries.size(); ++i) {
        const Entry& e = plan.entries[i];
        os << "    {\"requested_m\": " << num(e.requested_m)
           << ", \"resolved_m\": " << num(e.resolved_m)
           << ", \"residual_m\": " << num(e.residual_m)
           << ", \"node_j\": " << e.j
           << ", \"weight_on_j_plus_1\": " << num(e.w)
           << ", \"on_node\": " << (e.on_node ? "true" : "false")
           << ", \"field\": \"" << e.field << "\""
           << ", \"bias_max_per_A_by_harmonic\": " << arr(e.bias_max_per_A)
           << ", \"bias_instantaneous_per_A_by_harmonic\": " << arr(e.bias_inst_per_A)
           << "}";
        if (i + 1 < plan.entries.size()) os << ",";
        os << "\n";
    }
    os << "  ]\n";
    os << "}\n";
    return os.str();
}

}  // namespace depthmap
}  // namespace thermal

#endif  // PTM_THERMAL_DEPTH_MAP_PLAN_H
