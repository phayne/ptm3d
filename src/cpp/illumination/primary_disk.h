/**
 * @file primary_disk.h
 * @brief Finite-disk geometry and photometry of the primary body (Jupiter for Europa, Earth for the Moon).
 *
 * The primary has an angular radius of about 5.98 deg seen from Europa and 0.95 deg seen from the
 * Moon, so a face can see part of its disk. This header holds the quasi-random disk sampler (shared
 * with the solar disk), the analytic clip of the disk by the face's horizon plane, the per-face ray
 * budget for the terrain-visible fraction, and the phase laws of the reflected light. It is
 * header-only so that tools/test_primary_disk.cpp tests the arithmetic the engine runs. Derivation
 * and numerical checks: docs/primary-reflected-flux-derivation.md.
 */

#ifndef PTM_PRIMARY_DISK_H
#define PTM_PRIMARY_DISK_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace ptm {
namespace disk {

// ---------------------------------------------------------------------------
// Quasi-random sampling of the unit disk, shared by the solar-disk and
// primary-disk samplers
// ---------------------------------------------------------------------------

/// Van der Corput radical inverse of n in base 2, in [0, 1).
inline double vanDerCorput(uint32_t n) {
    n = (n << 16) | (n >> 16);
    n = ((n & 0x55555555u) << 1) | ((n & 0xAAAAAAAAu) >> 1);
    n = ((n & 0x33333333u) << 2) | ((n & 0xCCCCCCCCu) >> 2);
    n = ((n & 0x0F0F0F0Fu) << 4) | ((n & 0xF0F0F0F0u) >> 4);
    n = ((n & 0x00FF00FFu) << 8) | ((n & 0xFF00FF00u) >> 8);
    return double(n) * 2.3283064365386963e-10; // /2^32
}

/// Point i of an N-point Hammersley set in [0, 1)^2, (i/N, radical inverse of i), shifted by
/// (uoff, voff) modulo 1 (Cranley-Patterson rotation). The solar-disk samplers rotate the set per
/// facet. The primary-disk sampler and DiskFrame use uoff = voff = 0.
inline void hammersley(uint32_t i, uint32_t N, double uoff, double voff,
                       double& u, double& v) {
    u = std::fmod((double(i) / double(std::max(1u, N))) + uoff, 1.0);
    v = std::fmod(vanDerCorput(i) + voff, 1.0);
}

/// Map (u, v) in [0, 1)^2 to (dx, dy) in the unit disk with the area-preserving concentric
/// mapping of Shirley and Chiu (1997).
inline void squareToConcentricDisk(double u, double v, double& dx, double& dy) {
    double sx = 2.0*u - 1.0;
    double sy = 2.0*v - 1.0;
    if (sx == 0.0 && sy == 0.0) { dx = dy = 0.0; return; }
    double r, phi;
    if (std::abs(sx) > std::abs(sy)) { r = sx; phi = (M_PI/4.0) * (sy/sx); }
    else                             { r = sy; phi = (M_PI/2.0) - (M_PI/4.0) * (sx/sy); }
    dx = r * std::cos(phi);
    dy = r * std::sin(phi);
}

// ---------------------------------------------------------------------------
// Mean cosine over the primary's disk, clipped by the horizon plane
// (docs/primary-reflected-flux-derivation.md, Eq. 9)
// ---------------------------------------------------------------------------

/**
 * @brief Mean of max(t + x, 0) over the unit disk, with x the coordinate along the horizon gradient.
 *
 *     g(t) = [t pi/2 + t^2 sqrt(1 - t^2) + t asin(t) + (2/3)(1 - t^2)^(3/2)] / pi
 *
 * g(-1) = 0, g(0) = 2/(3 pi), g(1) = 1. g'(t) = [pi/2 + asin(t) + t sqrt(1 - t^2)]/pi is the
 * fraction of the disk with x > -t, so g is monotone with g'(-1) = 0 and g'(1) = 1. It joins the
 * zero branch at t = -1 without a kink. At t = 1 its slope of 1 matches the cos_theta0 branch of
 * diskMeanCosAboveHorizon, not the constant 1 returned here for t >= 1.
 *
 * @param t  Altitude of the disk center over the angular radius, h/alpha
 * @return g(t), 0 for t <= -1 and 1 for t >= 1.
 */
inline double horizonMeanG(double t) {
    if (t >= 1.0)  return 1.0;
    if (t <= -1.0) return 0.0;
    const double s = std::sqrt(std::max(0.0, 1.0 - t*t));
    return ( t*(M_PI*0.5) + t*t*s + t*std::asin(t) + (2.0/3.0)*s*s*s ) / M_PI;
}

/**
 * @brief Mean of max(cos theta, 0) over the primary's disk, with the part below the face's horizon plane removed.
 *
 * h = asin(cos_theta0) is the altitude of the disk center above the face's horizon plane. For
 * h >= alpha the whole disk is above it and the result is cos_theta0. For h <= -alpha the result is 0.
 * In between it is sin(alpha g(h/alpha)) (horizonMeanG): g comes from a linearization of the
 * altitude across the disk, and the sin() makes both branches join without a step (at h = alpha it
 * gives sin(alpha) = cos_theta0). The error is O(alpha^2) of the partial-disk value, below 1% at
 * alpha = 5.98 deg and below 0.03% at 0.95 deg.
 *
 * @param cos_theta0  Cosine of the angle between the face normal and the direction to the disk center
 * @param alpha       Angular radius of the disk [rad]. alpha <= 0 treats the primary as a point.
 * @return Mean cosine over the visible part of the disk, in [0, 1].
 */
inline double diskMeanCosAboveHorizon(double cos_theta0, double alpha) {
    if (alpha <= 0.0) return std::max(0.0, cos_theta0);
    const double c = std::max(-1.0, std::min(1.0, cos_theta0));
    const double h = std::asin(c);
    if (h >=  alpha) return c;
    if (h <= -alpha) return 0.0;
    return std::sin(alpha * horizonMeanG(h / alpha));
}

// ---------------------------------------------------------------------------
// Sample counts and the per-face ray budget
// ---------------------------------------------------------------------------

// Number of disk samples for a face whose probe is split, used when the per-face budget below is
// off or cannot be met. tools/test_primary_disk.cpp (section 4) sweeps a half-plane occluder across
// the disk in steps of 1/500 of its radius. The worst error of the sampled visible fraction falls
// about as 0.49 N^(-0.65), not as 1/N, because a straight edge crosses low-discrepancy points in
// clumps. At N = 128 the worst error is 0.0175 for an edge along x and 0.0613 for an edge at any
// orientation (see PRIMARY_DISK_TIERS). 128 is a cost and accuracy budget: on a large polar mesh the
// escalation can dominate the cost of the illumination phase, and the primary flux it resolves is
// below 0.1 W m^-2 on cold lunar polar faces.
constexpr uint32_t PRIMARY_DISK_SAMPLES = 128;

// Worst visible-fraction error for PRIMARY_DISK_SAMPLES from the fit 0.49 N^(-0.65) to the sweep with
// an edge along x. tools/test_primary_disk.cpp fails if that sweep exceeds it, so this constant and
// PRIMARY_DISK_SAMPLES change together. For an edge at any orientation the error at N = 128 is 0.0613.
constexpr double PRIMARY_DISK_WORST_VISIBILITY_ERROR = 0.021;

/**
 * @brief Largest temperature error [K] that the sampled visible fraction of the primary's disk may cause on a face.
 *
 * A visibility error dV moves dV F_full of absorbed flux, where F_full is the flux the face would
 * receive from the fully visible disk after the horizon clip. The face radiates
 * eps sigma T^4 = Q_floor + V F_full + (other terms >= 0), so its temperature is at least
 * T_floor = (Q_floor/(eps sigma))^(1/4), with Q_floor the interior heat flow. A given flux error is
 * worth the most kelvin on the coldest face, so the budget takes V = 0:
 *
 *     dV_allowed = eps sigma [(T_floor + budget)^4 - T_floor^4] / F_full
 *
 * The temperature is not taken from the thermal state because the illumination of a whole window is
 * computed before the first thermal step. Q_floor depends on the body alone, so a chunked run and a
 * single run choose the same sample count at every epoch. The instantaneous radiative equilibrium
 * temperature is not used either: a face warming at sunrise is colder than it.
 *
 * 0.163 K is the temperature change that a visibility error of 0.021 causes on the coldest lunar polar
 * face with the full Earth disk visible (Q_floor + F_full = 0.018 + 0.087 W m^-2, about 37.4 K). With
 * V = 0 the Moon (eps = 0.95, T_floor = 24.04 K) gives dV_allowed = 0.0057 at F_full = 0.087 W m^-2,
 * stricter than any tier, so such a face keeps PRIMARY_DISK_SAMPLES. The budget lowers the sample
 * count only on faces whose primary flux is well below that. A face whose budget no tier meets keeps
 * PRIMARY_DISK_SAMPLES and is counted in the census.
 */
constexpr double PRIMARY_DISK_TEMPERATURE_BUDGET_K = 0.163;

/**
 * @brief One rung of the per-face sample ladder.
 *
 * worst_visibility_error is the worst error of the visible fraction for a half-plane occluder swept
 * across the disk in steps of 1/500 of its radius at every orientation (tools/test_primary_disk.cpp,
 * section 4c, which fails if any rung exceeds its tabulated value). Edges along a diagonal of the
 * Shirley-Chiu mapping give the worst case at every N, so these values are two to four times the
 * errors of an edge along x. Every face uses the same unrotated point set (uoff = voff = 0), so this
 * error does not average out across faces, and a larger N reduces it slowly.
 * @note At N = 128 the orientation-worst error 0.0613 is about three times
 *       PRIMARY_DISK_WORST_VISIBILITY_ERROR. On the coldest lunar face it is worth about 0.5 K, not 0.163 K.
 */
struct PrimaryDiskTier {
    uint32_t samples;                 // disk samples, or one of the two values below
    double   worst_visibility_error;  // worst |V_est - V_true| in the test, with headroom
};

// Two sample counts add no ray to those every escalating face already casts. samples == 0 takes
// V = 1 with no ray at all, not even the probe, and is chosen only for a face that can absorb dV = 1.
// samples == PRIMARY_DISK_PROBES stops at the five-ray probe and uses its cosine-weighted clear
// fraction. The selector takes the first rung that fits, so the table is sorted by increasing
// sample count and decreasing error (checked in section 4c of the test).
constexpr int PRIMARY_DISK_NUM_TIERS = 6;
constexpr PrimaryDiskTier PRIMARY_DISK_TIERS[PRIMARY_DISK_NUM_TIERS] = {
    {   0, 1.0000 },   // V = 1 without rays: the error can be the full range
    {   5, 0.3120 },   // probe cosine-weighted fraction, test worst 0.3082
    {  16, 0.1880 },   // test worst 0.1860
    {  32, 0.1265 },   // test worst 0.1251
    {  64, 0.0790 },   // test worst 0.0778
    { 128, 0.0620 },   // test worst 0.0613
};
// Each tabulated value is about 1.2% above the test's worst error. The worst is a maximum over a
// staircase and can change in its last digits with -ffast-math code generation. The headroom errs
// toward more rays.

/**
 * @brief Largest error of the visible fraction this face can absorb within PRIMARY_DISK_TEMPERATURE_BUDGET_K.
 *
 * @param full_disk_flux_w_m2  F_full, flux from the fully visible disk after the horizon clip [W m^-2]
 * @param floor_flux_w_m2      Q_floor, interior heat flow [W m^-2]. Negative values are taken as 0.
 * @param eps_sigma            Emissivity times the Stefan-Boltzmann constant [W m^-2 K^-4]
 * @return dV_allowed in [0, 1]. 1 if F_full <= 0, 0 if eps_sigma <= 0.
 */
inline double primaryDiskAllowedVisibilityError(double full_disk_flux_w_m2,
                                                double floor_flux_w_m2,
                                                double eps_sigma) {
    if (!(full_disk_flux_w_m2 > 0.0)) return 1.0;
    if (!(eps_sigma > 0.0))           return 0.0;   // degenerate input: use the most rays
    const double q_floor = (floor_flux_w_m2 > 0.0) ? floor_flux_w_m2 : 0.0;
    const double t_floor = std::pow(q_floor / eps_sigma, 0.25);
    const double t_hi    = t_floor + PRIMARY_DISK_TEMPERATURE_BUDGET_K;
    const double dq      = eps_sigma * (t_hi*t_hi*t_hi*t_hi - q_floor / eps_sigma);
    const double dv      = dq / full_disk_flux_w_m2;
    return (dv > 1.0) ? 1.0 : dv;
}

/// Sample count of the first rung whose error is within allowed_dv, or PRIMARY_DISK_SAMPLES if none is.
inline uint32_t primaryDiskSamplesForAllowedError(double allowed_dv) {
    for (int t = 0; t < PRIMARY_DISK_NUM_TIERS; ++t) {
        if (PRIMARY_DISK_TIERS[t].worst_visibility_error <= allowed_dv) {
            return PRIMARY_DISK_TIERS[t].samples;
        }
    }
    return PRIMARY_DISK_SAMPLES;   // no rung meets the budget
}

// ---------------------------------------------------------------------------
// Temporal reuse of the terrain-visible fraction
// ---------------------------------------------------------------------------

// Lattice spacing for reuse of the terrain-visible fraction V, as a fraction of the primary's
// radius. V depends on the mesh and the primary's position, and the primary moves slowly in the
// body-fixed frame of a synchronous satellite. Its body-fixed position is snapped to a cubic lattice
// of spacing f R_primary [km], V is computed at the lattice point and reused while the snapped
// position does not change. A step of f R_primary is a step of about f alpha in apparent angle at
// any distance, so one value serves Earth and Jupiter. The cached V depends only on the lattice cell,
// so chunked, warm-started and single runs agree. The horizon clip is always evaluated at the true
// position. Reuse changes results. 0 disables it (the default). The environment variable
// PTM_PRIMARY_DISK_REUSE_FRACTION overrides the value.
constexpr double PRIMARY_DISK_REUSE_CELL_FRACTION = 0.0;

// Number of probe rays: the disk center and four rim points. A unanimous probe decides the face
// without sampling (IlluminationModel::updatePrimaryDiskVisibility).
constexpr uint32_t PRIMARY_DISK_PROBES = 5;

/// Offset (dx, dy) of probe k, in units of the disk's angular radius: the center (k = 0), then
/// (+1, 0), (-1, 0), (0, +1), (0, -1). Index 0 is the center so a caller can use it as the center ray.
inline void probeOffset(uint32_t k, double& dx, double& dy) {
    switch (k) {
        case 0:  dx =  0.0; dy =  0.0; break;
        case 1:  dx =  1.0; dy =  0.0; break;
        case 2:  dx = -1.0; dy =  0.0; break;
        case 3:  dx =  0.0; dy =  1.0; break;
        default: dx =  0.0; dy = -1.0; break;
    }
}

// ---------------------------------------------------------------------------
// Lambert-sphere photometry
// ---------------------------------------------------------------------------

/**
 * @brief Phase function of a Lambert sphere, normalized to Phi(0) = 1.
 *
 *     Phi(a) = [sin a + (pi - a) cos a] / pi
 *
 * The phase integral is q = 2 Int_0^pi Phi(a) sin a da = 3/2, so the geometric albedo of a Lambert
 * sphere is p = A_bond/q = (2/3) A_bond.
 *
 * @param phase_angle_rad  Sun-primary-observer phase angle [rad], clamped to [0, pi]
 * @return Phi(a), in [0, 1].
 */
inline double lambertSpherePhase(double phase_angle_rad) {
    const double a = std::max(0.0, std::min(M_PI, phase_angle_rad));
    return (std::sin(a) + (M_PI - a) * std::cos(a)) / M_PI;
}

/// Geometric albedo p = (2/3) A_bond of a Lambert sphere with Bond albedo A_bond.
inline double lambertSphereGeometricAlbedo(double bond_albedo) {
    return (2.0/3.0) * bond_albedo;
}

/**
 * @brief Reflected irradiance on a face from a Lambert-sphere primary [W m^-2].
 *
 *     E = p F sin^2(alpha) Phi(a) <cos theta>
 *
 * with p = (2/3) A_bond, sin(alpha) = R_primary/d, and <cos theta> from diskMeanCosAboveHorizon times
 * any terrain-visible fraction.
 *
 * @param solar_flux_at_primary  Solar irradiance at the primary [W m^-2]
 * @param bond_albedo            Bond albedo of the primary
 * @param sin_angular_radius     sin(alpha), with alpha the angular radius of the primary seen from the face
 * @param phase_angle_rad        Phase angle at the primary [rad]
 * @param mean_cos               Mean cosine over the disk. Values <= 0 return 0.
 * @return Irradiance on the face [W m^-2].
 */
inline double lambertSphereIrradiance(double solar_flux_at_primary,
                                      double bond_albedo,
                                      double sin_angular_radius,
                                      double phase_angle_rad,
                                      double mean_cos) {
    if (mean_cos <= 0.0) return 0.0;
    const double s2 = sin_angular_radius * sin_angular_radius;
    return solar_flux_at_primary
         * lambertSphereGeometricAlbedo(bond_albedo)
         * s2
         * lambertSpherePhase(phase_angle_rad)
         * mean_cos;
}

// ---------------------------------------------------------------------------
// Primary phase laws (illumination.primary_phase_function)
// ---------------------------------------------------------------------------
//
// A phase law is a Lambert sphere with a phase-dependent apparent albedo, as defined in the
// earthshine literature (Qiu et al., 2003, Palle et al., 2016):
//
//     A*(a) = c0 + c1 cos a + c2 cos^2 a
//     E     = F sin^2(alpha) (2/3) A*(a) Phi_L(a) <cos theta>
//
// With Int_0^pi cos a Phi_L sin a da = 1/3 and Int_0^pi cos^2 a Phi_L sin a da = 9/32,
//
//     Bond albedo       A_B = c0 + (4/9) c1 + (3/8) c2
//     geometric albedo  p   = (2/3) (c0 + c1 + c2)
//
// c1 = c2 = 0 is the Lambert sphere with A_B = c0, since the quadratic law calls
// lambertSphereIrradiance with A*(a) as the Bond albedo. Derivation and sources:
// docs/primary-reflected-flux-derivation.md, the section on the phase curve of Earth.

enum class PrimaryPhaseLaw {
    Lambert,          // Lambert sphere with the body's *_BOND_ALBEDO constant
    EarthEmpirical,   // quadratic law with EARTH_EMPIRICAL_PHASE_COEFFS (Earth only unless forced)
};

// Apparent-albedo coefficients {c0, c1, c2} for Earth: a least-squares fit to the 1998-2014 earthshine
// apparent-albedo curve (Palle et al., 2016), DSCOVR/EPIC near full phase (Jiang et al., 2018) and
// EPOXI (Cowan et al., 2009), scaled to a bolometric Bond albedo of 0.294 (CERES 0.291, EPIC 0.295,
// earthshine 0.297). Implied p = 0.2205 and q = 1.333. Data constrain the fit at phase 8-140 deg.
// Phases of 0-8 and 140-180 deg are extrapolation. They carry about 3% of the energy Earth reflects,
// and about 13% of the earthshine a lunar face receives over a lunation, nearly all of it near full
// Earth (0-8 deg).
constexpr double EARTH_EMPIRICAL_PHASE_COEFFS[3] = {
    0.31023921659870246, -0.3445299470848181, 0.36502721154102225 };

/// Photometry of one primary. For Lambert, bond_albedo is used and c[] is not. For a quadratic law,
/// c[] defines everything (A_B and p follow from it).
struct PrimaryPhotometry {
    PrimaryPhaseLaw law = PrimaryPhaseLaw::Lambert;
    double bond_albedo  = 0.0;
    double c[3]         = {0.0, 0.0, 0.0};
};

/// Apparent albedo A*(a) = c0 + c1 cos a + c2 cos^2 a, with a [rad] clamped to [0, pi].
inline double quadraticApparentAlbedo(const double c[3], double phase_angle_rad) {
    const double a  = std::max(0.0, std::min(M_PI, phase_angle_rad));
    const double ca = std::cos(a);
    return c[0] + c[1] * ca + c[2] * ca * ca;
}

/// Bond albedo A_B = c0 + (4/9) c1 + (3/8) c2 of the quadratic law.
inline double quadraticBondAlbedo(const double c[3]) {
    return c[0] + (4.0 / 9.0) * c[1] + (3.0 / 8.0) * c[2];
}

/// Geometric albedo p = (2/3)(c0 + c1 + c2) of the quadratic law.
inline double quadraticGeometricAlbedo(const double c[3]) {
    return (2.0 / 3.0) * (c[0] + c[1] + c[2]);
}

/// Reflected irradiance [W m^-2] under the quadratic apparent-albedo law (arguments as lambertSphereIrradiance).
inline double quadraticPhaseIrradiance(const double c[3],
                                       double solar_flux_at_primary,
                                       double sin_angular_radius,
                                       double phase_angle_rad,
                                       double mean_cos) {
    if (mean_cos <= 0.0) return 0.0;
    return lambertSphereIrradiance(solar_flux_at_primary,
                                   quadraticApparentAlbedo(c, phase_angle_rad),
                                   sin_angular_radius, phase_angle_rad, mean_cos);
}

/**
 * @brief Reflected irradiance [W m^-2] from a primary with the given photometry.
 *
 * The engine calls this function only for a law other than Lambert
 * (IlluminationModel::calculatePrimaryReflectedLightPhaseLaw). Its Lambert path calls
 * lambertSphereIrradiance directly.
 *
 * @param ph  Photometry of the primary (law, Bond albedo, coefficients)
 * @param solar_flux_at_primary, sin_angular_radius, phase_angle_rad, mean_cos  As lambertSphereIrradiance()
 * @return Irradiance on the face [W m^-2].
 */
inline double primaryReflectedIrradiance(const PrimaryPhotometry& ph,
                                         double solar_flux_at_primary,
                                         double sin_angular_radius,
                                         double phase_angle_rad,
                                         double mean_cos) {
    if (ph.law == PrimaryPhaseLaw::Lambert) {
        return lambertSphereIrradiance(solar_flux_at_primary, ph.bond_albedo,
                                       sin_angular_radius, phase_angle_rad, mean_cos);
    }
    return quadraticPhaseIrradiance(ph.c, solar_flux_at_primary,
                                    sin_angular_radius, phase_angle_rad, mean_cos);
}

} // namespace disk
} // namespace ptm

#endif // PTM_PRIMARY_DISK_H
