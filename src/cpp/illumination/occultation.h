/**
 * @file occultation.h
 * @brief Occultation of the Sun by the primary body, resolved between output frames (illumination.resolve_occultations).
 *
 * Header-only geometry and quadrature, with no rays, no SPICE and no engine state. The caller supplies
 * body-fixed positions [km]. For face i with center r_i (docs/thermal-model.md, section 6.4):
 *
 *     theta_i = angle between (r_sun - r_i) and (r_occ - r_i), as 2 asin(|u - v|/2) of the unit vectors
 *     a_s = asin(R_sun/|r_sun - r_i|),  a_j = asin(R_eff/|r_occ - r_i|)
 *     x = theta_i/a_s,  rho = a_j/a_s   (in solar radii)
 *     E_i = 1 - B(x, rho),  B the fraction of the disk's light hidden by the occulter
 *
 * Inside a flagged interval [t_k, t_k+1], with alpha = (t - t_k)/Delta, D the absorbed direct flux
 * without the eclipse and E the visible fraction at the two frames,
 *
 *     D~(t) = (1 - alpha) D_k + alpha D_k+1,  E~(t) = (1 - alpha) E_k + alpha E_k+1
 *     C(t)  = D~(t) [E(t) - E~(t)]
 *
 * C vanishes at both frames. A thermal substep [a, b] receives (1/(b - a)) Int_a^b C dt in addition
 * to the linear interpolant of the frame forcing at its midpoint.
 *
 * @note occultation_f32.h is a float32 copy of the light curve (hidden fraction, face geometry,
 *       track, contacts, correction integral), checked against this file by tools/test_occultation_f32.
 *       Change both together.
 */
#ifndef PTM_OCCULTATION_H
#define PTM_OCCULTATION_H

#include "solar_disk_chord.h"   // ptm::sdisk::LimbLaw, the solar limb-darkening law

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace ptm {
namespace occ {

using Vec3 = std::array<double, 3>;

inline double dot3(const Vec3& a, const Vec3& b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
inline double norm3(const Vec3& a) { return std::sqrt(dot3(a, a)); }
inline Vec3 sub3(const Vec3& a, const Vec3& b) { return {{a[0]-b[0], a[1]-b[1], a[2]-b[2]}}; }
inline Vec3 scale3(const Vec3& a, double s) { return {{a[0]*s, a[1]*s, a[2]*s}}; }

/// Angle between two vectors [rad], 2 asin(|u_hat - v_hat|/2). Unlike acos of a dot product it keeps
/// full relative precision at small angles, where occultations occur. A zero vector gives 0.
inline double angleBetween(const Vec3& u, const Vec3& v) {
    const double nu = norm3(u), nv = norm3(v);
    if (!(nu > 0.0) || !(nv > 0.0)) return 0.0;
    const Vec3 d = {{u[0]/nu - v[0]/nv, u[1]/nu - v[1]/nv, u[2]/nu - v[2]/nv}};
    const double h = 0.5 * norm3(d);
    return 2.0 * std::asin(std::min(1.0, h));
}

// ---------------------------------------------------------------------------------------------------
// Hidden fraction B(x, rho): the fraction of the solar disk's light hidden by an opaque circle of
// radius rho at center separation x, both in units of the solar radius.
// ---------------------------------------------------------------------------------------------------

/**
 * @brief Hidden fraction of a uniform solar disk: the lens area of the two circles divided by pi.
 *
 * @param x    Center separation in solar radii (sign ignored)
 * @param rho  Occulter radius in solar radii. rho <= 0 gives 0.
 * @return B in [0, 1].
 */
inline double hiddenFractionUniform(double x, double rho) {
    if (!(rho > 0.0)) return 0.0;
    x = std::fabs(x);
    if (x >= 1.0 + rho) return 0.0;
    if (x <= std::fabs(rho - 1.0)) return (rho >= 1.0) ? 1.0 : rho * rho;
    // Lens of the unit circle and the circle of radius rho at distance x, in the band coordinate
    // z = x - rho (|z| < 1 here), so that no step subtracts two numbers of size rho^2:
    //   cos(theta1) = (z (x + rho) + 1) / (2 x)              (half-angle at the Sun's center)
    //   theta2      = 2 asin(sqrt((1 - z^2) / (4 x rho)))     (half-angle at the occulter's center)
    //   k           = (1 - z^2) ((x + rho)^2 - 1)             (16 times the squared triangle area)
    //   area        = theta1 + rho^2 theta2 - sqrt(k)/2
    // This equals the textbook form, which in float32 loses about 1e-2 of B at rho about 117 (Jupiter
    // seen from Europa) through acos near 1. This form keeps about 1e-5.
    const double z = x - rho, s = x + rho;
    const double omz2 = (1.0 - z) * (1.0 + z);
    const double c1 = std::max(-1.0, std::min(1.0, (z * s + 1.0) / (2.0 * x)));
    const double theta2 = 2.0 * std::asin(std::min(1.0, std::sqrt(std::max(0.0, omz2 / (4.0 * x * rho)))));
    const double k = omz2 * (s * s - 1.0);
    const double area = std::acos(c1) + rho * rho * theta2 - 0.5 * std::sqrt(std::max(0.0, k));
    return std::max(0.0, std::min(1.0, area / M_PI));
}

namespace detail {
// 8-point Gauss-Legendre nodes (gl8x) and weights (gl8w) on [-1, 1]
inline const std::array<double, 8>& gl8x() {
    static const std::array<double, 8> x{{
        -0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
         0.1834346424956498,  0.5255324099163290,  0.7966664774136267,  0.9602898564975363}};
    return x;
}
inline const std::array<double, 8>& gl8w() {
    static const std::array<double, 8> w{{
        0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
        0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763}};
    return w;
}
// Smoothstep map s -> 3 s^2 - 2 s^3 of [0, 1] onto itself, with zero slope at both ends, and its
// Jacobian 6 s (1 - s). Used on pieces whose ends may carry a square-root or 3/2-power singularity
// (contacts, the solar limb, the occulter's edge crossing a ring). The Jacobian removes them.
inline double smooth(double s) { return s * s * (3.0 - 2.0 * s); }
inline double smoothJac(double s) { return 6.0 * s * (1.0 - s); }

// Fraction of the ring of radius r about the disk center that lies inside the occulting circle of
// radius rho at distance x (all in solar radii, r > 0): acos(c)/pi with
// c = (r^2 + x^2 - rho^2)/(2 r x).
inline double ringCoveredFraction(double r, double x, double rho) {
    if (x <= 0.0) return (r < rho) ? 1.0 : 0.0;
    const double c = (r * r + x * x - rho * rho) / (2.0 * r * x);
    if (c >= 1.0) return 0.0;
    if (c <= -1.0) return 1.0;
    return std::acos(c) / M_PI;
}
}  // namespace detail

/**
 * @brief Hidden fraction of a limb-darkened (or uniform) solar disk by the ring integral.
 *
 *     B = Int_0^1 I(r) 2 r phi(r) dr / Int_0^1 I(r) 2 r dr,  I(r) = law(mu),  mu = sqrt(1 - r^2)
 *
 * with phi(r) the covered fraction of the ring of radius r. The r range is split at the kinks of phi
 * (r = |x - rho| and r = x + rho), and each piece is integrated with n_panels smoothstep-mapped
 * 8-point Gauss-Legendre panels. This is the reference evaluation, accurate to about 1e-10 at
 * n_panels = 8 but slow (up to 24 n_panels acos per call). HiddenFractionTable and the tests use it.
 *
 * @param x, rho     Center separation and occulter radius in solar radii
 * @param law        Limb-darkening law
 * @param n_panels   Panels per piece
 * @return B in [0, 1].
 */
inline double hiddenFractionRing(double x, double rho, const sdisk::LimbLaw& law, int n_panels = 8) {
    if (!(rho > 0.0)) return 0.0;
    x = std::fabs(x);
    if (x >= 1.0 + rho) return 0.0;
    if (rho >= 1.0 && x <= rho - 1.0) return 1.0;
    double cuts[4] = {0.0, 0.0, 0.0, 1.0};
    int nc = 1;
    const double k1 = std::fabs(x - rho), k2 = x + rho;
    if (k1 > 0.0 && k1 < 1.0) cuts[nc++] = k1;
    if (k2 > 0.0 && k2 < 1.0) cuts[nc++] = k2;
    cuts[nc++] = 1.0;
    std::sort(cuts, cuts + nc);
    const auto& gx = detail::gl8x();
    const auto& gw = detail::gl8w();
    double num = 0.0;
    for (int p = 0; p + 1 < nc; ++p) {
        const double a = cuts[p], b = cuts[p + 1];
        if (!(b > a)) continue;
        for (int q = 0; q < n_panels; ++q) {
            const double s0 = static_cast<double>(q) / n_panels, s1 = static_cast<double>(q + 1) / n_panels;
            for (int g = 0; g < 8; ++g) {
                const double s = 0.5 * (s0 + s1) + 0.5 * (s1 - s0) * gx[g];
                const double r = a + (b - a) * detail::smooth(s);
                const double jac = (b - a) * detail::smoothJac(s) * 0.5 * (s1 - s0) * gw[g];
                const double mu = std::sqrt(std::max(0.0, 1.0 - r * r));
                num += law(mu) * 2.0 * r * detail::ringCoveredFraction(r, x, rho) * jac;
            }
        }
    }
    // Int_0^1 mu^k 2 r dr = 2/(k + 2), so the denominator is law.mean()
    return std::max(0.0, std::min(1.0, num / law.mean()));
}

/**
 * @brief Hidden fraction B(x, rho), tabulated for a limb-darkened law and in closed form for a uniform one.
 *
 * The table has n_rho nodes in rho over [rho_lo, rho_hi] and, at each, n_u nodes over the partial band
 * x in [max(0, rho - 1), rho + 1] in the normalized coordinate u. Lookup is bilinear in (u, rho).
 * Outside its rho range the table falls back to hiddenFractionRing and counts the call, so a table
 * built for the wrong range is slow, not wrong.
 */
class HiddenFractionTable {
public:
    // Build the table for law over rho in [rho_lo, rho_hi]. A null or uniform law tabulates nothing
    // and uses hiddenFractionUniform. A zero-width range is widened by 0.1% on each side.
    void build(const sdisk::LimbLaw* law, double rho_lo, double rho_hi, int n_u = 2049, int n_rho = 33) {
        law_ = (law && !law->uniform) ? *law : sdisk::uniformLaw();
        uniform_ = !(law && !law->uniform);
        table_.clear();
        n_u_ = n_u; n_rho_ = n_rho;
        if (uniform_) return;
        if (!(rho_hi > rho_lo)) { rho_lo *= 0.999; rho_hi = rho_lo / 0.999 * 1.001; }
        rho_lo_ = rho_lo; rho_hi_ = rho_hi;
        table_.assign(static_cast<size_t>(n_u_) * n_rho_, 0.0);
        for (int j = 0; j < n_rho_; ++j) {
            const double rho = rhoNode(j);
            const double xlo = std::max(0.0, rho - 1.0), xhi = rho + 1.0;
            for (int i = 0; i < n_u_; ++i) {
                const double u = static_cast<double>(i) / (n_u_ - 1);
                table_[static_cast<size_t>(j) * n_u_ + i] = hiddenFractionRing(xlo + u * (xhi - xlo), rho, law_);
            }
        }
    }
    bool uniform() const { return uniform_; }
    const sdisk::LimbLaw& law() const { return law_; }
    double rhoLo() const { return rho_lo_; }
    double rhoHi() const { return rho_hi_; }
    size_t outOfRangeCalls() const { return out_of_range_; }
    // Raw table for the float32 copy (occultation_f32.h): n_rho rows of n_u values, empty when uniform
    const std::vector<double>& values() const { return table_; }
    int nU() const { return n_u_; }
    int nRho() const { return n_rho_; }

    double operator()(double x, double rho) const {
        if (uniform_) return hiddenFractionUniform(x, rho);
        x = std::fabs(x);
        if (x >= 1.0 + rho) return 0.0;
        if (rho >= 1.0 && x <= rho - 1.0) return 1.0;
        if (table_.empty() || rho < rho_lo_ || rho > rho_hi_) {
            ++out_of_range_;   // unsynchronized under OpenMP, a diagnostic count only
            return hiddenFractionRing(x, rho, law_);
        }
        const double fj = (rho - rho_lo_) / (rho_hi_ - rho_lo_) * (n_rho_ - 1);
        int j = static_cast<int>(fj);
        if (j >= n_rho_ - 1) j = n_rho_ - 2;
        const double wj = fj - j;
        // u comes from the actual rho, and both rho rows are read at the same u, so the band edges
        // stay exact (B = 1 at u = 0 when rho >= 1, B = 0 at u = 1)
        const double xlo = std::max(0.0, rho - 1.0), xhi = rho + 1.0;
        const double u = std::max(0.0, std::min(1.0, (x - xlo) / (xhi - xlo)));
        return (1.0 - wj) * at(j, u) + wj * at(j + 1, u);
    }

private:
    double rhoNode(int j) const { return rho_lo_ + (rho_hi_ - rho_lo_) * j / (n_rho_ - 1); }
    double at(int j, double u) const {
        if (u >= 1.0) return table_[static_cast<size_t>(j) * n_u_ + (n_u_ - 1)];
        const double fi = u * (n_u_ - 1);
        int i = static_cast<int>(fi);
        if (i >= n_u_ - 1) i = n_u_ - 2;
        const double wi = fi - i;
        const double* row = &table_[static_cast<size_t>(j) * n_u_];
        return (1.0 - wi) * row[i] + wi * row[i + 1];
    }
    sdisk::LimbLaw law_ = sdisk::uniformLaw();
    bool uniform_ = true;
    std::vector<double> table_;
    int n_u_ = 2049, n_rho_ = 33;
    double rho_lo_ = 0.0, rho_hi_ = 0.0;
    mutable size_t out_of_range_ = 0;
};

// ---------------------------------------------------------------------------------------------------
// Occulter figure
// ---------------------------------------------------------------------------------------------------

/**
 * @brief Figure of the occulter: an oblate spheroid (a > c) or a sphere (a == c).
 *
 * The occultation treats the occulter as a sphere of radius R_eff, the radius of its true limb in the
 * direction of the Sun on the sky, such that asin(R_eff/d) is the angular radius of that limb point.
 * Seen from Europa the Sun's angular radius is about 0.05 deg, so over the disk the limb is locally a
 * circle of radius R_eff.
 */
struct OcculterFigure {
    double a_km = 0.0;      // equatorial radius [km]
    double c_km = 0.0;      // polar radius [km]
    Vec3 pole = {{0.0, 0.0, 1.0}};   // unit pole vector in the target's body-fixed frame
    bool oblate() const { return a_km > 0.0 && c_km > 0.0 && std::fabs(a_km - c_km) > 1e-9 * a_km; }
};

/**
 * @brief Limb radius R_eff of the occulter toward the Sun in orthographic projection [km].
 *
 * The projected limb is an ellipse with semi-axes a and b' = sqrt(a^2 sin^2 B + c^2 cos^2 B), B the
 * angle between the line of sight and the occulter's equator. Its radius at angle psi from the major
 * axis is a b' / sqrt(b'^2 cos^2 psi + a^2 sin^2 psi). Perspective is neglected, which moves Jupiter's
 * limb by about 14 km at limb latitude 30 deg seen from Europa (printed by test_occultation). The
 * engine uses effectiveLimbRadius().
 *
 * @param fig      Occulter figure
 * @param occ_rel  Position of the occulter center relative to the observer
 * @param sun_rel  Position of the Sun relative to the observer, in the same unit and frame
 * @return R_eff [km], or a for a sphere.
 */
inline double effectiveLimbRadiusOrtho(const OcculterFigure& fig, const Vec3& occ_rel, const Vec3& sun_rel) {
    if (!fig.oblate()) return fig.a_km;
    const double dn = norm3(occ_rel);
    if (!(dn > 0.0)) return fig.a_km;
    const Vec3 v = scale3(occ_rel, 1.0 / dn);                     // line of sight
    const double pv = dot3(fig.pole, v);
    const double sinB = std::min(1.0, std::fabs(pv));
    const double cosB2 = std::max(0.0, 1.0 - sinB * sinB);
    const double a = fig.a_km, c = fig.c_km;
    const double bp = std::sqrt(a * a * sinB * sinB + c * c * cosB2);   // projected polar semi-axis
    Vec3 pp = sub3(fig.pole, scale3(v, pv));                       // projected pole on the sky
    const double npp = norm3(pp);
    const double ns = norm3(sun_rel);
    if (!(npp > 1e-12) || !(ns > 0.0)) return a;                   // pole on: a circle of radius a
    pp = scale3(pp, 1.0 / npp);
    const Vec3 sh = scale3(sun_rel, 1.0 / ns);
    const Vec3 w = sub3(sh, scale3(v, dot3(sh, v)));               // Sun's offset from the center, on the sky
    const double nw = norm3(w);
    if (!(nw > 1e-15)) return std::sqrt(a * bp);                   // Sun behind the center: radius irrelevant
    const double sinpsi = std::min(1.0, std::fabs(dot3(w, pp)) / nw);  // psi from the major (equatorial) axis
    const double cospsi2 = std::max(0.0, 1.0 - sinpsi * sinpsi);
    return a * bp / std::sqrt(bp * bp * cospsi2 + a * a * sinpsi * sinpsi);
}

/**
 * @brief Limb radius R_eff of the occulter toward the Sun, from the tangent cone seen by the observer [km].
 *
 * The angle g of the limb in the plane of the line of sight and the Sun direction is found by 80
 * bisections on whether the ray at angle g meets the spheroid, and R_eff = d sin(g). The engine
 * evaluates it once per ephemeris node, at the body center.
 *
 * @param fig      Occulter figure
 * @param occ_rel  Position of the occulter center relative to the observer [km]
 * @param sun_rel  Position of the Sun relative to the observer, same frame [km]
 * @return R_eff [km], or a for a sphere.
 */
inline double effectiveLimbRadius(const OcculterFigure& fig, const Vec3& occ_rel, const Vec3& sun_rel) {
    if (!fig.oblate()) return fig.a_km;
    const double d = norm3(occ_rel);
    if (!(d > fig.a_km)) return fig.a_km;
    const Vec3 n = scale3(occ_rel, 1.0 / d);                       // toward the occulter's center
    const double ns = norm3(sun_rel);
    if (!(ns > 0.0)) return fig.a_km;
    const Vec3 sh = scale3(sun_rel, 1.0 / ns);
    Vec3 w = sub3(sh, scale3(n, dot3(sh, n)));
    double nw = norm3(w);
    if (!(nw > 1e-15)) {                                           // Sun behind the center: any sky direction
        w = sub3(fig.pole, scale3(n, dot3(fig.pole, n)));
        nw = norm3(w);
        if (!(nw > 1e-12)) return fig.a_km;
    }
    w = scale3(w, 1.0 / nw);
    // Scale space: x' = diag(1/a, 1/a, 1/c) x in the basis (e1, e2, pole) turns the spheroid into the
    // unit sphere, and a line meets it if its distance from the origin, |o' x d'|/|d'|, is <= 1. This
    // cross-product form stays well conditioned at any distance. The quadratic discriminant loses
    // precision as the square of the distance and has no correct digit beyond about 1e3 radii in
    // float32 (about 1e7 in double).
    Vec3 e1 = (std::fabs(fig.pole[0]) < 0.9) ? Vec3{{1.0, 0.0, 0.0}} : Vec3{{0.0, 1.0, 0.0}};
    e1 = sub3(e1, scale3(fig.pole, dot3(e1, fig.pole)));
    e1 = scale3(e1, 1.0 / norm3(e1));
    const Vec3 e2 = {{fig.pole[1]*e1[2] - fig.pole[2]*e1[1], fig.pole[2]*e1[0] - fig.pole[0]*e1[2],
                      fig.pole[0]*e1[1] - fig.pole[1]*e1[0]}};
    auto scaled = [&](const Vec3& u) {
        return Vec3{{dot3(u, e1) / fig.a_km, dot3(u, e2) / fig.a_km, dot3(u, fig.pole) / fig.c_km}};
    };
    const Vec3 op = scaled(scale3(occ_rel, -1.0));                 // observer, scale space
    auto hits = [&](double g) {                                    // ray from the observer at angle g toward w
        const Vec3 dir = {{std::cos(g) * n[0] + std::sin(g) * w[0], std::cos(g) * n[1] + std::sin(g) * w[1],
                           std::cos(g) * n[2] + std::sin(g) * w[2]}};
        const Vec3 dp = scaled(dir);
        const Vec3 cr = {{op[1]*dp[2] - op[2]*dp[1], op[2]*dp[0] - op[0]*dp[2], op[0]*dp[1] - op[1]*dp[0]}};
        return dot3(cr, cr) <= dot3(dp, dp);
    };
    const double rmin = std::min(fig.a_km, fig.c_km), rmax = std::max(fig.a_km, fig.c_km);
    double lo = std::asin(std::min(1.0, rmin / d)) * 0.999, hi = std::asin(std::min(1.0, rmax / d)) * 1.001 + 1e-12;
    for (int it = 0; it < 80; ++it) { const double m = 0.5 * (lo + hi); (hits(m) ? lo : hi) = m; }
    return d * std::sin(0.5 * (lo + hi));
}

// ---------------------------------------------------------------------------------------------------
// Per-face geometry
// ---------------------------------------------------------------------------------------------------

/// Sun and occulter as seen from one face, in units of the Sun's angular radius.
struct FaceGeom {
    double x = 0.0;     // Sun-occulter center separation [solar radii]
    double rho = 0.0;   // apparent radius of the occulter [solar radii]
    bool valid = false; // false: no occultation is possible (see faceGeometry)
};

/**
 * @brief Geometry of the Sun and occulter seen from one face.
 *
 * The result is invalid (no occultation) if the face is inside either body, the occulter is not
 * nearer than the Sun, or the occulter lies in the hemisphere away from the Sun.
 *
 * @param face_km, sun_km, occ_km  Face center, Sun and occulter positions, one body-fixed frame [km]
 * @param r_sun_km                 Solar radius used by the engine's frames [km]
 * @param r_occ_km                 Effective limb radius of the occulter [km]
 * @return The geometry. valid is false when no occultation is possible.
 */
inline FaceGeom faceGeometry(const Vec3& face_km, const Vec3& sun_km, const Vec3& occ_km,
                             double r_sun_km, double r_occ_km) {
    FaceGeom g;
    const Vec3 u = sub3(sun_km, face_km);
    const Vec3 v = sub3(occ_km, face_km);
    const double du = norm3(u), dv = norm3(v);
    if (!(du > r_sun_km) || !(dv > r_occ_km) || dv >= du) return g;   // inside a body, or occulter beyond the Sun
    if (dot3(u, v) <= 0.0) return g;                                    // occulter behind the face
    const double a_s = std::asin(r_sun_km / du);
    const double a_j = std::asin(r_occ_km / dv);
    g.x = angleBetween(u, v) / a_s;
    g.rho = a_j / a_s;
    g.valid = true;
    return g;
}

/// Visible fraction E = 1 - B of the solar disk's light. 1 for invalid geometry.
inline double visibleFraction(const FaceGeom& g, const HiddenFractionTable& tab) {
    if (!g.valid) return 1.0;
    return 1.0 - tab(g.x, g.rho);
}

// Phase of the occultation from s = x - rho. Clear for s >= 1. Total for rho >= 1 and s <= -1.
// Partial otherwise, which for rho < 1 includes the annular phase with the occulter inside the disk.
enum class Phase { Clear = 0, Partial = 1, Total = 2 };
inline Phase phaseOf(const FaceGeom& g) {
    if (!g.valid) return Phase::Clear;
    const double s = g.x - g.rho;
    if (s >= 1.0) return Phase::Clear;
    if (g.rho >= 1.0 && s <= -1.0) return Phase::Total;
    return Phase::Partial;
}

// ---------------------------------------------------------------------------------------------------
// Ephemeris inside one interval
// ---------------------------------------------------------------------------------------------------

/**
 * @brief Positions of the Sun and occulter inside one output interval, interpolated between ephemeris nodes.
 *
 * K + 1 uniform nodes from the engine's ephemeris (same frame and aberration correction as the
 * frames), with cubic Lagrange interpolation between them. Nodes 0 and K are the two frame epochs,
 * so E at a frame comes from the frame's own positions. With nodes at most 300 s apart the
 * interpolation error is far below the 1e-6 rad the light curve needs (about 1e-10 rad over a lunar
 * interval of 23.6 h). Tracks with fewer than four nodes are interpolated linearly.
 */
struct PositionTrack {
    double t0 = 0.0, t1 = 0.0;         // ephemeris times of the interval's frames [s past J2000]
    std::vector<Vec3> sun, occ;        // positions at the K + 1 nodes, target body-fixed [km]
    std::vector<double> r_occ;         // effective limb radius at each node, seen from the body center [km]
    int nodes() const { return static_cast<int>(sun.size()); }

    // Sun position s, occulter position o and limb radius r at time t, held at the end values outside [t0, t1]
    void at(double t, Vec3& s, Vec3& o, double& r) const {
        const int n = nodes();
        if (n == 1) { s = sun[0]; o = occ[0]; r = r_occ[0]; return; }
        const double h = (t1 - t0) / (n - 1);
        double f = (t - t0) / h;
        if (f <= 0.0) { s = sun[0]; o = occ[0]; r = r_occ[0]; return; }
        if (f >= n - 1) { s = sun[n - 1]; o = occ[n - 1]; r = r_occ[n - 1]; return; }
        if (n < 4) {   // linear, for short tracks only (the engine builds at least 17 nodes)
            int j = std::min(static_cast<int>(f), n - 2);
            const double w = f - j;
            for (int c = 0; c < 3; ++c) {
                s[c] = (1 - w) * sun[j][c] + w * sun[j + 1][c];
                o[c] = (1 - w) * occ[j][c] + w * occ[j + 1][c];
            }
            r = (1 - w) * r_occ[j] + w * r_occ[j + 1];
            return;
        }
        int j0 = static_cast<int>(f) - 1;              // 4-point stencil j0..j0+3 around f
        j0 = std::max(0, std::min(j0, n - 4));
        const double u = f - j0;                       // in [0, 3]
        double L[4];
        for (int a = 0; a < 4; ++a) {
            double l = 1.0;
            for (int b = 0; b < 4; ++b) if (b != a) l *= (u - b) / static_cast<double>(a - b);
            L[a] = l;
        }
        s = {{0, 0, 0}}; o = {{0, 0, 0}}; r = 0.0;
        for (int a = 0; a < 4; ++a) {
            for (int c = 0; c < 3; ++c) { s[c] += L[a] * sun[j0 + a][c]; o[c] += L[a] * occ[j0 + a][c]; }
            r += L[a] * r_occ[j0 + a];
        }
    }
};

// ---------------------------------------------------------------------------------------------------
// Trigger: which intervals need refinement, from the body-center geometry alone
// ---------------------------------------------------------------------------------------------------

/// Angle between the Sun's center and the occulter's center seen from the body center [rad].
inline double bodyCenterSeparation(const Vec3& sun_km, const Vec3& occ_km) { return angleBetween(sun_km, occ_km); }

/**
 * @brief Bound on how far any face's (theta - a_j) can differ from the body center's value [rad].
 *
 * Sum of the parallax of the occulter direction, the parallax of the Sun direction and the change in
 * the occulter's angular radius for a face at r_max_km from the body center.
 *
 * @param r_max_km  Largest face-center distance from the body center, topography included [km]
 * @param d_occ_km, d_sun_km  Distances of the occulter and the Sun from the body center [km]
 * @param r_occ_km  Occulter radius [km]
 * @return Margin [rad], or pi (every interval flagged) if r_max_km >= d_occ_km.
 */
inline double parallaxMargin(double r_max_km, double d_occ_km, double d_sun_km, double r_occ_km) {
    if (!(d_occ_km > r_max_km)) return M_PI;      // degenerate: flag everything
    const double alpha_j = std::asin(std::min(1.0, r_occ_km / d_occ_km));
    return std::asin(std::min(1.0, r_max_km / (d_occ_km - r_max_km))) +
           std::asin(std::min(1.0, r_max_km / d_sun_km)) +
           alpha_j * r_max_km / (d_occ_km - r_max_km);
}

/// Band of body-center separations [rad] in which some face may see a partial or annular phase.
/// hi = alpha_occ + alpha_sun + margin. lo = alpha_occ - alpha_sun - margin, or -1 (no lower limit)
/// when the occulter is smaller than the Sun.
struct TriggerBand {
    double lo = 0.0, hi = 0.0;   // radians
    bool contains(double s) const { return s > lo && s < hi; }
};
inline TriggerBand triggerBand(double alpha_occ, double alpha_sun, double margin) {
    TriggerBand b;
    b.hi = alpha_occ + alpha_sun + margin;
    b.lo = (alpha_occ >= alpha_sun) ? (alpha_occ - alpha_sun - margin) : -1.0;   // annular: down to 0
    return b;
}

// ---------------------------------------------------------------------------------------------------
// Contacts of one face inside an interval, and the substep integral of the correction
// ---------------------------------------------------------------------------------------------------

/// faceGeometry() at time t on the track.
inline FaceGeom faceGeometryAt(const PositionTrack& tr, const Vec3& face_km, double r_sun_km, double t) {
    Vec3 s, o; double r;
    tr.at(t, s, o, r);
    return faceGeometry(face_km, s, o, r_sun_km, r);
}

namespace detail {
// (x - rho) - level [solar radii]: positive is clear at level +1, negative is total at level -1.
// Invalid geometry reads as clear. Has no caller.
inline double bandResidual(const FaceGeom& g, double level) {
    if (!g.valid) return 1e9;
    return (g.x - g.rho) - level;
}
}  // namespace detail

/**
 * @brief Times in (t0, t1) at which the face enters or leaves the partial band, sorted.
 *
 * The levels are x - rho = +1, and also x - rho = -1 if rho >= 1 at any node. A sign change between
 * nodes is bisected to about 1e-9 of the node spacing. A local extremum of x - rho at a node is
 * refined by golden-section search, and if the extremum crosses the level although its neighbors do
 * not (a grazing contact that starts and ends between nodes), both crossings are bisected. Times
 * closer than 1e-6 of the node spacing are merged.
 *
 * @param tr        Positions over the interval
 * @param face_km   Face center, target body-fixed [km]
 * @param r_sun_km  Solar radius [km]
 * @return Contact times [s past J2000], sorted.
 */
inline std::vector<double> faceContacts(const PositionTrack& tr, const Vec3& face_km, double r_sun_km) {
    std::vector<double> out;
    const int n = tr.nodes();
    if (n < 2) return out;
    const double t0 = tr.t0, t1 = tr.t1;
    const double h = (t1 - t0) / (n - 1);
    std::vector<double> tt(n), ss(n);
    std::vector<char> rge(n);
    for (int j = 0; j < n; ++j) {
        tt[j] = (j == n - 1) ? t1 : t0 + j * h;
        const FaceGeom g = faceGeometryAt(tr, face_km, r_sun_km, tt[j]);
        ss[j] = g.valid ? (g.x - g.rho) : 1e9;
        rge[j] = g.valid && g.rho >= 1.0;
    }
    auto sAt = [&](double t) {
        const FaceGeom g = faceGeometryAt(tr, face_km, r_sun_km, t);
        return g.valid ? (g.x - g.rho) : 1e9;
    };
    auto bisect = [&](double a, double b, double level) {
        double fa = sAt(a) - level;
        for (int it = 0; it < 60 && (b - a) > 1e-9 * h; ++it) {
            const double m = 0.5 * (a + b);
            const double fm = sAt(m) - level;
            if ((fa > 0.0) == (fm > 0.0)) { a = m; fa = fm; } else { b = m; }
        }
        return 0.5 * (a + b);
    };
    const bool any_ge1 = std::any_of(rge.begin(), rge.end(), [](char c) { return c != 0; });
    const double levels[2] = {1.0, -1.0};
    for (int li = 0; li < (any_ge1 ? 2 : 1); ++li) {
        const double L = levels[li];
        for (int j = 0; j + 1 < n; ++j) {
            const double fa = ss[j] - L, fb = ss[j + 1] - L;
            if ((fa > 0.0) != (fb > 0.0)) out.push_back(bisect(tt[j], tt[j + 1], L));
        }
        // Grazing: x - rho has a local extremum near L between nodes without a sign change at nodes.
        for (int j = 0; j < n; ++j) {
            const int ja = std::max(0, j - 1), jb = std::min(n - 1, j + 1);
            if (ja == jb) continue;
            const bool is_min = ss[j] <= ss[ja] && ss[j] <= ss[jb];
            const bool is_max = ss[j] >= ss[ja] && ss[j] >= ss[jb];
            if (!is_min && !is_max) continue;
            // Golden-section search for the extremum of s on [tt[ja], tt[jb]]
            double a = tt[ja], b = tt[jb];
            const double gr = 0.6180339887498949;
            double c = b - gr * (b - a), d = a + gr * (b - a);
            const double sg = is_min ? 1.0 : -1.0;
            double fc = sg * sAt(c), fd = sg * sAt(d);
            for (int it = 0; it < 60 && (b - a) > 1e-9 * h; ++it) {
                if (fc < fd) { b = d; d = c; fd = fc; c = b - gr * (b - a); fc = sg * sAt(c); }
                else         { a = c; c = d; fc = fd; d = a + gr * (b - a); fd = sg * sAt(d); }
            }
            const double te = 0.5 * (a + b);
            const double se = sAt(te) - L;
            const double sa = ss[ja] - L, sb = ss[jb] - L;
            // The extremum crosses L, but the neighboring nodes are on the same side of it
            if ((se > 0.0) != (sa > 0.0) && (sa > 0.0) == (sb > 0.0)) {
                out.push_back(bisect(tt[ja], te, L));
                out.push_back(bisect(te, tt[jb], L));
            }
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end(),
                          [h](double p, double q) { return std::fabs(p - q) < 1e-6 * h; }),
              out.end());
    return out;
}

/**
 * @brief Integral over [a, b] of the correction C(t) = D~(t) [E(t) - E~(t)].
 *
 * D~ and E~ are linear between (D0, D1) and (E0, E1) at the interval's frames t0 and t1. [a, b] is
 * cut at the contacts. On a clear or total piece E is constant and 2-point Gauss-Legendre is exact
 * for the product of two linear functions. A partial piece is integrated with n_panels
 * smoothstep-mapped 8-point Gauss-Legendre panels, since its ends carry 3/2-power singularities.
 *
 * @param tr, face_km, r_sun_km  As faceContacts()
 * @param tab       Hidden-fraction table of the limb-darkening law
 * @param contacts  faceContacts() of this face, sorted
 * @param D0, D1    Absorbed direct flux without the eclipse at the two frames [W m^-2]
 * @param E0, E1    Visible fraction at the two frames
 * @param a, b      Substep limits, ephemeris time [s]
 * @param n_panels  Panels per partial piece
 * @return Integral [J m^-2]. Divide by (b - a) for the mean correction flux.
 */
inline double correctionIntegral(const PositionTrack& tr, const Vec3& face_km, double r_sun_km,
                                 const HiddenFractionTable& tab, const std::vector<double>& contacts,
                                 double D0, double D1, double E0, double E1, double a, double b,
                                 int n_panels = 2) {
    if (!(b > a)) return 0.0;
    const double t0 = tr.t0, inv = 1.0 / (tr.t1 - tr.t0);
    auto lin = [&](double v0, double v1, double t) { const double al = (t - t0) * inv; return (1.0 - al) * v0 + al * v1; };
    auto Eat = [&](double t) { return visibleFraction(faceGeometryAt(tr, face_km, r_sun_km, t), tab); };
    double acc = 0.0;
    double lo = a;
    size_t k = std::lower_bound(contacts.begin(), contacts.end(), a) - contacts.begin();
    while (lo < b) {
        double hi = b;
        if (k < contacts.size() && contacts[k] < b) hi = std::max(lo, contacts[k]);
        if (hi > lo) {
            const double mid = 0.5 * (lo + hi);
            const Phase ph = phaseOf(faceGeometryAt(tr, face_km, r_sun_km, mid));
            if (ph == Phase::Partial) {
                const auto& gx = detail::gl8x();
                const auto& gw = detail::gl8w();
                for (int q = 0; q < n_panels; ++q) {
                    const double s0 = static_cast<double>(q) / n_panels, s1 = static_cast<double>(q + 1) / n_panels;
                    for (int g = 0; g < 8; ++g) {
                        const double s = 0.5 * (s0 + s1) + 0.5 * (s1 - s0) * gx[g];
                        const double t = lo + (hi - lo) * detail::smooth(s);
                        const double w = (hi - lo) * detail::smoothJac(s) * 0.5 * (s1 - s0) * gw[g];
                        acc += w * lin(D0, D1, t) * (Eat(t) - lin(E0, E1, t));
                    }
                }
            } else {
                const double Ec = (ph == Phase::Total) ? 0.0 : 1.0;
                const double g1 = 0.5773502691896258;
                const double c = 0.5 * (lo + hi), r = 0.5 * (hi - lo);
                const double ta = c - r * g1, tb = c + r * g1;
                acc += r * (lin(D0, D1, ta) * (Ec - lin(E0, E1, ta)) + lin(D0, D1, tb) * (Ec - lin(E0, E1, tb)));
            }
        }
        if (k < contacts.size() && contacts[k] < b) { lo = hi; ++k; } else break;
    }
    return acc;
}

}  // namespace occ
}  // namespace ptm

#endif  // PTM_OCCULTATION_H
