#pragma once

/**
 * @file nearfield_quadrature.h
 * @brief Near-field view-factor quadrature and the pair rules shared by the
 *        view-factor builders.
 *
 * For a pair of facets close compared with their size, the centroid formula
 * F_ij = A_j cos_i cos_j / (pi r^2) is inaccurate. Such pairs are integrated by
 * a symmetric double-area quadrature over sub-triangle centroids. The sparse
 * builder (view_factor.cpp, the standard method), the H-matrix builder and the
 * Monte Carlo builder all call the functions here: the near/far switch, the
 * occlusion ray, the storage floor and the quadrature. Each builder traces its
 * own occlusion rays.
 *
 * @note bowl_crater_ptm.cpp holds its own copy of the kernels for its probe
 *       mode, so that the probe stays independent of this header. Keep it a
 *       separate copy.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>

#include "radiation_config.h"

namespace radiation {

/**
 * @brief True if a pair is in the near field and takes the quadrature.
 *
 * near if r < w (sqrt(A_i) + sqrt(A_j)), with r the centroid separation and
 * w = nearfield_window_factor (default 4). The length scale is the sum of the
 * two face sizes, so the larger of the two faces decides, and a pair with a
 * large area contrast is still caught. For touching pairs the centroid
 * formula is far off (+59% for two perpendicular unit squares sharing an
 * edge). At the edge of the window, w = 4, its error for an equal-area pair
 * is about 1%, of either sign depending on orientation. A wider window costs
 * time but not accuracy, since the quadrature tends to the centroid value far
 * away.
 *
 * @param r              Centroid separation [m]
 * @param A_i, A_j       Face areas [m^2]
 * @param window_factor  w
 */
inline bool isNearFieldPair(double r, double A_i, double A_j, double window_factor) {
    return r < window_factor * (std::sqrt(A_i) + std::sqrt(A_j));
}

// Occlusion-ray margins. A centroid-to-centroid segment must start clear of
// the source facet and end clear of the target facet, or it reports the pair
// occluded by its own two faces. Each end is trimmed by a margin set by the
// facet size L = sqrt(2 A), not by an absolute length, so the rule holds on
// meshes with facets from millimeters to tens of meters. The margin is
// max(0.02 L, floor), capped at min(0.25 L, 0.4 r). The cap of 0.25 L is close
// to the distance from the centroid to the nearest edge (0.31 L for an
// equilateral triangle, 0.24 L to the hypotenuse of a right isosceles one), so
// the trimmed part of the segment stays over, or just past, the source facet.
// The 0.25 L cap acts only when the float32 floor exceeds 0.25 L. The floor
// of 8 float32 ulps of the largest endpoint coordinate is the smallest step
// that survives the cast of the ray origin to float32 in Embree. If the
// trimmed segment is not longer than the floor, float32 cannot resolve the gap
// and the pair is taken as visible. If the floor exceeds the cap, the scene
// coordinates are too large for the facets and the pair is flagged
// unresolvable. Recentering the scene avoids this. The engine's radiation
// scene is recentered, the scene in vf_dump_sparse is not.
inline constexpr double kRayMarginFaceFrac = 0.02;   // margin as a fraction of sqrt(2A)
inline constexpr double kRayMarginFaceCap  = 0.25;   // cap as a fraction of sqrt(2A)
inline constexpr double kRayMarginDistCap  = 0.40;   // cap as a fraction of r (at least 0.2 r remains)
inline constexpr double kRayMarginUlps     = 8.0;    // floor, in float32 ulps of the largest coordinate

/// One float32 ulp [m] at the largest coordinate magnitude of a and b.
inline double sceneUlp(const std::array<double, 3>& a,
                       const std::array<double, 3>& b) {
    double m = 0.0;
    for (int k = 0; k < 3; ++k) {
        m = std::max(m, std::abs(a[k]));
        m = std::max(m, std::abs(b[k]));
    }
    const float f = static_cast<float>(m);
    const float nx = std::nextafter(f, std::numeric_limits<float>::infinity());
    const double u = static_cast<double>(nx) - static_cast<double>(f);
    return (u > 0.0) ? u : static_cast<double>(std::numeric_limits<float>::denorm_min());
}

/// Occlusion segment for one pair of faces, returned by visibilityRay().
struct VisibilitySegment {
    std::array<double, 3> origin{{0.0, 0.0, 0.0}};  // ray origin in scene coordinates [m]
    std::array<double, 3> dir{{1.0, 0.0, 0.0}};     // unit direction from face a to face b
    double tfar = -1.0;        // length to trace [m], < 0 means do not trace
    bool auto_visible = false; // gap below the float32 floor, pair taken as visible
    bool unresolvable = false; // float32 floor exceeds the margin cap at these coordinates
};

/// True if the environment variable PTM_VF_RAY_LEGACY=1 selects
/// visibilityRayLegacy() (read once, warns when set). For comparison only.
bool visibilityRayLegacyRequested();

/// Occlusion segment with absolute margins: max(0.001 r, 0.5 m), capped at
/// 0.1 r, at each end, and taken as visible when less than 0.1 m remains.
/// On a mesh with sub-meter facets this skips the occlusion test for close
/// pairs. Kept for comparison with visibilityRay() and selected only by
/// PTM_VF_RAY_LEGACY=1.
///
/// @param pa, pb       Centroids of faces a and b in mesh coordinates [m]
/// @param scene_shift  Translation subtracted from the mesh to build the scene [m]
/// @return The segment to trace, or auto_visible with tfar < 0.
inline VisibilitySegment visibilityRayLegacy(const std::array<double, 3>& pa,
                                             const std::array<double, 3>& pb,
                                             const std::array<double, 3>& scene_shift) {
    VisibilitySegment seg;
    const std::array<double, 3> d = {{pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]}};
    const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (!(r > 0.0)) { seg.auto_visible = true; return seg; }
    seg.dir = {{d[0] / r, d[1] / r, d[2] / r}};

    const double absolute_offset = 0.5;
    double offset = std::max(r * 0.001, absolute_offset);
    offset = std::min(offset, r * 0.1);
    double end_margin = std::max(r * 0.001, absolute_offset);
    end_margin = std::min(end_margin, r * 0.1);

    seg.origin = {{pa[0] - scene_shift[0] + offset * seg.dir[0],
                   pa[1] - scene_shift[1] + offset * seg.dir[1],
                   pa[2] - scene_shift[2] + offset * seg.dir[2]}};
    const double tfar = r - offset - end_margin;
    if (tfar < 0.1) { seg.auto_visible = true; seg.tfar = -1.0; return seg; }
    seg.tfar = tfar;
    return seg;
}

/**
 * @brief Occlusion segment between two face centroids, with margins scaled to
 *        the facet size (see kRayMarginFaceFrac).
 *
 * @param pa, pb       Centroids of faces a and b in mesh coordinates [m]
 * @param area_a, area_b  Face areas [m^2]
 * @param scene_shift  Translation subtracted from the mesh to build the scene
 *                     [m], zero for a scene in mesh coordinates
 * @return The segment to trace, or auto_visible with tfar < 0.
 * @note Pass the pair with the lower face index as a, so that both directions
 *       of a pair trace the same float32 ray and get the same answer.
 */
inline VisibilitySegment visibilityRay(const std::array<double, 3>& pa,
                                       const std::array<double, 3>& pb,
                                       double area_a, double area_b,
                                       const std::array<double, 3>& scene_shift) {
    if (visibilityRayLegacyRequested())
        return visibilityRayLegacy(pa, pb, scene_shift);

    VisibilitySegment seg;

    const std::array<double, 3> d = {{pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]}};
    const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (!(r > 0.0)) { seg.auto_visible = true; return seg; }
    seg.dir = {{d[0] / r, d[1] / r, d[2] / r}};

    const std::array<double, 3> sa = {{pa[0] - scene_shift[0], pa[1] - scene_shift[1],
                                       pa[2] - scene_shift[2]}};
    const std::array<double, 3> sb = {{pb[0] - scene_shift[0], pb[1] - scene_shift[1],
                                       pb[2] - scene_shift[2]}};
    const double floor_len = kRayMarginUlps * sceneUlp(sa, sb);

    auto margin = [&](double area) {
        const double L = std::sqrt(2.0 * std::max(area, 0.0));
        const double ceiling = std::min(kRayMarginFaceCap * L, kRayMarginDistCap * r);
        double m = std::max(kRayMarginFaceFrac * L, floor_len);
        if (m > ceiling) {
            if (floor_len > ceiling) seg.unresolvable = true;
            m = ceiling;
        }
        return m;
    };

    const double ma = margin(area_a);
    const double mb = margin(area_b);

    seg.origin = {{sa[0] + ma * seg.dir[0], sa[1] + ma * seg.dir[1],
                   sa[2] + ma * seg.dir[2]}};
    const double tfar = r - ma - mb;
    if (tfar <= floor_len) { seg.auto_visible = true; seg.tfar = -1.0; return seg; }
    seg.tfar = tfar;
    return seg;
}

/// True if the environment variable PTM_VF_DIRECTED_FLOOR=1 selects the
/// directed storage floor g/A_i > tau in keepPairEntry() (read once, warns
/// when set). For comparison only.
bool directedStorageFloorRequested();

/**
 * @brief True if a pair is stored in the view-factor matrix.
 *
 * With g = A_i F_ij = A_j F_ji, the pair is kept if max(F_ij, F_ji) > tau,
 * that is g / min(A_i, A_j) > tau. The decision is the same for both
 * directions, so this floor never stores an area-asymmetric pair one-sided.
 * A per-row neighbor cap can still keep only one direction. A floor on the
 * directed F_ij would keep the larger direction and drop the smaller.
 *
 * @param g               A_i F_ij [m^2]
 * @param area_i, area_j  Face areas [m^2]
 * @param tau             Storage floor on F (visibility_threshold or a multiple)
 */

inline bool keepPairEntry(double g, double area_i, double area_j, double tau) {
    if (directedStorageFloorRequested())
        return (area_i > 0.0) && (g / area_i > tau);
    const double a = std::min(area_i, area_j);
    return (a > 0.0) && (g / a > tau);
}

/// keepPairEntry() for a caller holding F_ij rather than g.
inline bool keepPairEntryF(double F_ij, double area_i, double area_j, double tau) {
    return keepPairEntry(F_ij * area_i, area_i, area_j, tau);
}

/// True if the environment variable PTM_HMATRIX_PRECULL_LEGACY=1 makes the
/// H-matrix builder apply its centroid-estimate pre-cull to near pairs as well
/// (read once, warns when set). For comparison only.
bool legacyPrecullRequested();

/// Quadrature points on one face, at most kMaxNearFieldQuadPoints. The array
/// is left uninitialized: two are built on the stack per near pair (about
/// 12 kB) and only p[0 .. count) is read.
struct SubCentroidSamples {
    int count = 0;
    std::array<std::array<double, 3>, kMaxNearFieldQuadPoints> p;
};

namespace detail {
// Count of pairs whose quadrature exceeded the bound A_i F_ij <= min(A_i, A_j)
// (F_ij <= 1 and F_ji <= 1) and was clamped to it. A finite-order quadrature
// can exceed the bound on a sharp concave crease: the sample pairs nearest the
// shared edge have r -> 0 and cos_a cos_b -> 1, so the estimate grows without
// limit as the crease closes, while the true F_ij approaches 1 from below.
// The H-matrix builder's adaptive order slows this growth but does not bound it.
// Process-wide, printed and reset by reportNearFieldBoundClamps().
inline std::atomic<long long> g_nearfield_bound_clamps{0};
inline std::atomic<int> g_nearfield_bound_worst_ratio_ppm{0};  // (g/g_max - 1) in ppm

// Count of pairs flagged unresolvable by visibilityRay(), printed and reset by
// reportVisibilityUnresolvable()
inline std::atomic<long long> g_visibility_unresolvable{0};
}  // namespace detail

/// Count one pair whose occlusion ray cannot be resolved in float32.
inline void noteVisibilityUnresolvable() {
    detail::g_visibility_unresolvable.fetch_add(1, std::memory_order_relaxed);
}

/// Print a warning that a quadrature order outside 1..kMaxNearFieldQuadOrder
/// was clamped (subCentroidPoints() calls it once per process). Defined in
/// the .cpp so this header does not include <iostream>.
void nearFieldQuadOrderClampWarning(int order);

/**
 * @brief Centroids of the m^2 congruent sub-triangles of a triangle.
 *
 * Each edge is divided into m equal parts. In barycentric coordinates (u, v)
 * on (v0, v1), row a = 0..m-1 holds m - a upward sub-triangles with centroids
 * (a/m + 1/(3m), b/m + 1/(3m)) and m - a - 1 downward ones with centroids
 * (a/m + 2/(3m), b/m + 2/(3m)), m^2 in all, each of weight A/m^2. The rule is
 * the midpoint rule on each sub-triangle, second order, and open: no point
 * lies on an edge or a vertex, so the 1/r^2 kernel of an edge-sharing pair is
 * never evaluated at r = 0.
 *
 * @param v0, v1, v2  Triangle vertices [m]
 * @param order       m, clamped to 1..kMaxNearFieldQuadOrder (the buffer size)
 * @param out         Receives the m^2 points
 * @note ptm_thermal_sim stops at startup on a configured order above
 *       kMaxConfigNearFieldQuadOrder. The clamp here guards callers that build
 *       a RadiationConfig directly, and it prints a warning when it acts.
 */
inline void subCentroidPoints(const std::array<double, 3>& v0,
                              const std::array<double, 3>& v1,
                              const std::array<double, 3>& v2,
                              int order, SubCentroidSamples& out) {
    if (order < 1 || order > kMaxNearFieldQuadOrder) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            nearFieldQuadOrderClampWarning(order);
        }
    }
    const int m = std::min(std::max(order, 1), kMaxNearFieldQuadOrder);
    const double inv_m = 1.0 / static_cast<double>(m);
    const double third = inv_m / 3.0;

    int idx = 0;
    for (int a = 0; a < m; ++a) {
        const double u_row = static_cast<double>(a) * inv_m;
        for (int b = 0; b < m - a; ++b) {
            const double u = u_row + third;
            const double v = static_cast<double>(b) * inv_m + third;
            const double w = 1.0 - u - v;
            out.p[idx++] = {{u * v0[0] + v * v1[0] + w * v2[0],
                             u * v0[1] + v * v1[1] + w * v2[1],
                             u * v0[2] + v * v1[2] + w * v2[2]}};
        }
        for (int b = 0; b < m - a - 1; ++b) {
            const double u = u_row + 2.0 * third;
            const double v = static_cast<double>(b) * inv_m + 2.0 * third;
            const double w = 1.0 - u - v;
            out.p[idx++] = {{u * v0[0] + v * v1[0] + w * v2[0],
                             u * v0[1] + v * v1[1] + w * v2[1],
                             u * v0[2] + v * v1[2] + w * v2[2]}};
        }
    }
    out.count = idx;  // == m * m
}

/**
 * @brief Symmetric double-area quadrature for a near pair of triangles.
 *
 * g = A_a F_ab = A_b F_ba = (1/pi) int_{A_a} int_{A_b} cos_a cos_b / r^2 dA_b dA_a,
 * evaluated on the m^2 sub-triangle centroids of each face (subCentroidPoints):
 * g = A_a A_b sum(cos_a cos_b / r^2) / (pi m^4). The same sum serves both
 * directions, so the estimate is reciprocal for any m. Sample pairs with
 * cos_a or cos_b below kGrazingCosCut contribute zero. The result is clamped
 * to the physical bound min(A_a, A_b), and each clamp is counted for
 * reportNearFieldBoundClamps().
 *
 * The error is large for pairs that share an edge, where the kernel is
 * singular along the edge. For two perpendicular unit squares sharing an edge
 * it is about +18% at m = 3 and falls as 1/m. test_vf_production checks this
 * case.
 *
 * @param a0, a1, a2  Vertices of face a [m]
 * @param b0, b1, b2  Vertices of face b [m]
 * @param n_a, n_b    Outward unit normals
 * @param A_a, A_b    Face areas [m^2]
 * @param order       m
 * @param n_valid_out If not null, receives the number of sample pairs that
 *                    passed the grazing cut (0 means g = 0)
 * @return g [m^2]. Divide by A_a for F_ab.
 * @note Pass the pair with the lower face index as a if both directions must
 *       agree to the last bit. The sum is symmetric but its order is not.
 *       Occlusion is left to the caller and applies to the whole pair, so a
 *       partly occluded pair counts as fully visible or fully occluded.
 */
inline double nearFieldPairIntegral(const std::array<double, 3>& a0,
                                    const std::array<double, 3>& a1,
                                    const std::array<double, 3>& a2,
                                    const std::array<double, 3>& b0,
                                    const std::array<double, 3>& b1,
                                    const std::array<double, 3>& b2,
                                    const std::array<double, 3>& n_a,
                                    const std::array<double, 3>& n_b,
                                    double A_a, double A_b, int order,
                                    int* n_valid_out = nullptr) {
    SubCentroidSamples pts_a, pts_b;
    subCentroidPoints(a0, a1, a2, order, pts_a);
    subCentroidPoints(b0, b1, b2, order, pts_b);

    double kernel_sum = 0.0;
    int n_valid = 0;

    for (int ia = 0; ia < pts_a.count; ++ia) {
        const auto& p_a = pts_a.p[ia];
        for (int ib = 0; ib < pts_b.count; ++ib) {
            const auto& p_b = pts_b.p[ib];

            const double dx = p_b[0] - p_a[0];
            const double dy = p_b[1] - p_a[1];
            const double dz = p_b[2] - p_a[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < 1e-20) continue;

            const double inv_r = 1.0 / std::sqrt(r2);
            // Outward normals: cos_a along +d, cos_b along -d. Swapping the
            // faces flips d and exchanges the two cosines, so the product is
            // unchanged.
            const double cos_a = (n_a[0] * dx + n_a[1] * dy + n_a[2] * dz) * inv_r;
            const double cos_b = -(n_b[0] * dx + n_b[1] * dy + n_b[2] * dz) * inv_r;

            // Grazing and back-facing cut (kGrazingCosCut). A rejected sample
            // pair contributes zero and still counts in the divisor below.
            if (cos_a < kGrazingCosCut || cos_b < kGrazingCosCut) continue;

            kernel_sum += (cos_a * cos_b) / r2;
            ++n_valid;
        }
    }

    if (n_valid_out) *n_valid_out = n_valid;
    if (n_valid == 0) return 0.0;

    // Divide by the total number of sample pairs, m^4, not by the number that
    // passed the cut. Dividing by the survivors would weight the visible part of
    // the domain as if it were the whole and bias g high.
    const double n_pairs = static_cast<double>(pts_a.count) *
                           static_cast<double>(pts_b.count);

    double g = A_a * A_b * kernel_sum / (M_PI * n_pairs);

    // Physical bound: F_ab <= 1 and F_ba <= 1, so g <= min(A_a, A_b). min() is
    // symmetric, so the clamp keeps g reciprocal. Exceeding the bound means the
    // quadrature failed on a sharp concave crease. Each clamp is counted.
    const double g_max = std::min(A_a, A_b);
    if (g > g_max) {
        const double excess_ppm = 1.0e6 * (g / g_max - 1.0);
        const int excess = static_cast<int>(std::min(excess_ppm, 2.0e9));
        int prev = detail::g_nearfield_bound_worst_ratio_ppm.load(std::memory_order_relaxed);
        while (excess > prev &&
               !detail::g_nearfield_bound_worst_ratio_ppm.compare_exchange_weak(prev, excess)) {
        }
        detail::g_nearfield_bound_clamps++;
        g = g_max;
    }

    return g;
}

/**
 * @brief Print and reset the count of near-field values clamped to the
 *        physical bound. Prints nothing if the count is zero.
 *
 * The message goes to stderr at any verbosity, because some callers redirect
 * the builder's stdout (test_vf_production does).
 *
 * @param builder  Name of the builder, for the message (the counters are
 *                 shared by all builders in the process)
 * @param order    Quadrature order, for the message
 */
void reportNearFieldBoundClamps(const char* builder, int order);

/// Print to stderr and reset the count of pairs whose occlusion ray could not be
/// resolved in float32. Prints nothing if the count is zero.
void reportVisibilityUnresolvable(const char* builder);

}  // namespace radiation
