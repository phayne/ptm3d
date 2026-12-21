/**
 * @file solar_disk_visibility.h
 * @brief Unoccluded fraction of the solar disk seen from a point, for the flux-cube and shadow-depth passes.
 *
 * The Sun has an angular radius of about 0.267 deg at 1 AU, so a shadow edge is blurred over
 * d tan(alpha) at distance d from the occluder (0.047 m at 10 m). The flux-cube pass calls
 * solarDiskVisibility(). The shadow-depth pass builds the same probe and refinement directions with
 * DiskFrame for its batched rays. It is header-only so the standalone tests exercise the same arithmetic.
 *
 * The estimate has three levels. With alpha <= 0 the Sun is a point and one ray decides. Otherwise
 * five probe rays (ptm::disk::probeOffset: the center and four rim points) are cast, and a unanimous
 * probe gives 1 or 0. A split probe is refined with N Hammersley directions mapped to the disk
 * (ptm::disk::hammersley, squareToConcentricDisk).
 * @note A probe with all five rays blocked returns 0 without refinement, so a thin clear sliver
 *       between the probe directions is missed. basis_ref lets the caller put two rim probes on the
 *       disk extremes along the axis that matters for its product.
 */
#ifndef PTM_SOLAR_DISK_VISIBILITY_H
#define PTM_SOLAR_DISK_VISIBILITY_H

#include "primary_disk.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

namespace ptm {
namespace disk {

using Vec3 = std::array<double, 3>;

/**
 * @brief Orthonormal basis (t, b) of the plane perpendicular to s_hat.
 *
 * t = normalize(a x s_hat) and b = s_hat x t, where a is basis_ref if it is nonzero and not within
 * about 2.6 deg of s_hat (|cos| < 0.999), and otherwise +Z, or +X when s_hat is within about 26 deg
 * of the Z axis. With basis_ref along the local vertical, b is the projection of the vertical onto the
 * plane of the sky, so probe offsets (0, +1) and (0, -1) fall on the upper and lower solar limb.
 *
 * @param s_hat      Unit vector toward the disk center
 * @param basis_ref  Reference vector, or {0, 0, 0} for the default (+Z or +X), which the flux-cube pass uses
 * @param t, b       Output unit vectors
 */
inline void solarDiskBasis(const Vec3& s_hat, const Vec3& basis_ref,
                           Vec3& t, Vec3& b) {
    auto cross = [](const Vec3& p, const Vec3& q) -> Vec3 {
        return {p[1]*q[2] - p[2]*q[1], p[2]*q[0] - p[0]*q[2], p[0]*q[1] - p[1]*q[0]};
    };
    auto norm = [](const Vec3& p) -> double {
        return std::sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2]);
    };
    auto unit = [&](const Vec3& p) -> Vec3 {
        const double l = norm(p);
        return (l > 0.0) ? Vec3{p[0]/l, p[1]/l, p[2]/l} : Vec3{0.0, 0.0, 0.0};
    };

    Vec3 a{0.0, 0.0, 0.0};
    const double ref_len = norm(basis_ref);
    if (ref_len > 0.0) {
        const Vec3 r = unit(basis_ref);
        // A reference nearly parallel to the Sun direction would give an ill-conditioned
        // cross product, so the default basis is used instead
        const double align = std::fabs(r[0]*s_hat[0] + r[1]*s_hat[1] + r[2]*s_hat[2]);
        if (align < 0.999) a = r;
    }
    if (a[0] == 0.0 && a[1] == 0.0 && a[2] == 0.0) {
        a = (std::fabs(s_hat[2]) < 0.9) ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
    }
    t = unit(cross(a, s_hat));
    b = cross(s_hat, t);
}


/**
 * @brief Disk frame at a point: the basis of solarDiskBasis and the direction of a point on the disk.
 *
 * Callers that cast rays in batches build directions with this struct, and solarDiskVisibility uses
 * it too, so both use the same arithmetic. A disk offset (dx, dy), in units of the angular radius,
 * maps to the direction normalize(s_hat + tan(alpha) (dx t + dy b)).
 */
struct DiskFrame {
    Vec3 s_hat{0.0, 0.0, 0.0};
    Vec3 t{0.0, 0.0, 0.0};
    Vec3 b{0.0, 0.0, 0.0};
    double ta = 0.0;              // tan(alpha), alpha the angular radius [rad]

    void set(const Vec3& sun_dir, double alpha, const Vec3& basis_ref) {
        s_hat = sun_dir;
        solarDiskBasis(s_hat, basis_ref, t, b);
        ta = std::tan(alpha);
    }
    Vec3 dir(double dx, double dy) const {
        Vec3 d{ s_hat[0] + t[0]*dx*ta + b[0]*dy*ta,
                s_hat[1] + t[1]*dx*ta + b[1]*dy*ta,
                s_hat[2] + t[2]*dx*ta + b[2]*dy*ta };
        const double l = std::sqrt(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
        if (l > 0.0) { d[0] /= l; d[1] /= l; d[2] /= l; }
        return d;
    }
    // Probe direction k, k in [0, PRIMARY_DISK_PROBES)
    Vec3 probe(uint32_t k) const {
        double dx, dy;
        ptm::disk::probeOffset(k, dx, dy);
        return dir(dx, dy);
    }
    // Refinement direction i of N (unrotated Hammersley set, concentric mapping)
    Vec3 sample(uint32_t i, uint32_t N) const {
        double u, v, dx, dy;
        ptm::disk::hammersley(i, N, 0.0, 0.0, u, v);
        ptm::disk::squareToConcentricDisk(u, v, dx, dy);
        return dir(dx, dy);
    }
};

/**
 * @brief Unoccluded fraction of the solar disk seen from a point, in [0, 1].
 *
 * Every direction counts equally (no cosine weight and no limb darkening). A split probe is refined
 * with max(8, samples) directions, and the result is the clear fraction of those.
 *
 * @param o          Ray origin, in the mesh frame and units
 * @param s_hat      Unit vector toward the disk center
 * @param alpha      Angular radius of the disk [rad]. alpha <= 0 treats the Sun as a point.
 * @param samples    Number of refinement directions when the probe is split
 * @param basis_ref  See solarDiskBasis. {0, 0, 0} gives the default basis.
 * @param occluded   Ray test (origin, unit direction) -> true if blocked, supplied by the caller
 * @param split      Set true when the probe was split, that is when the disk is partly occluded
 * @return Unoccluded fraction of the disk.
 */
inline double solarDiskVisibility(
        const Vec3& o, const Vec3& s_hat, double alpha, int samples,
        const Vec3& basis_ref,
        const std::function<bool(const Vec3&, const Vec3&)>& occluded,
        bool& split) {
    split = false;
    if (alpha <= 0.0) return occluded(o, s_hat) ? 0.0 : 1.0;

    DiskFrame f;
    f.set(s_hat, alpha, basis_ref);

    int clear = 0;
    for (uint32_t k = 0; k < ptm::disk::PRIMARY_DISK_PROBES; ++k)
        if (!occluded(o, f.probe(k))) ++clear;
    if (clear == 0) return 0.0;
    if (clear == static_cast<int>(ptm::disk::PRIMARY_DISK_PROBES)) return 1.0;
    split = true;
    const uint32_t N = static_cast<uint32_t>(std::max(8, samples));
    int hit = 0;
    for (uint32_t i = 0; i < N; ++i)
        if (!occluded(o, f.sample(i, N))) ++hit;
    return static_cast<double>(hit) / static_cast<double>(N);
}

}  // namespace disk
}  // namespace ptm

#endif  // PTM_SOLAR_DISK_VISIBILITY_H
