// occultation.h -- occultation of the Sun by the primary body, resolved between frames.
//
// Header-only geometry and quadrature for `illumination.resolve_occultations`. No rays, no SPICE,
// no engine state: the engine supplies body-fixed positions (km) and face centers, this file supplies
//   * the fraction of the solar disk's light hidden by an occulting disk, uniform or limb-darkened
//     (hiddenFractionUniform, hiddenFractionRing, HiddenFractionTable);
//   * the apparent radius of an oblate occulter's limb in the direction of the Sun
//     (effectiveLimbRadius);
//   * the visible fraction E_i(t) of the solar disk for one face (faceVisibleFraction);
//   * a smooth interpolant of the ephemeris inside one output interval (PositionTrack);
//   * the trigger band with its parallax margin (TriggerBand, bodyCenterSeparation);
//   * the face's own contact times inside an interval (faceContacts) and the exact integral of the
//     forcing correction over a thermal substep (correctionIntegral).
//
// Definitions (docs/thermal-model.md section 6.4). For face i with center r_i:
//   theta_i = angle between (r_sun - r_i) and (r_occ - r_i), formed as 2 asin(|u - v| / 2) from the
//             unit vectors (well conditioned at small angles, and the form a float32 port must use);
//   a_s = asin(R_sun / |r_sun - r_i|), a_j = asin(R_eff / |r_occ - r_i|);
//   x = theta_i / a_s, rho = a_j / a_s   (both in solar radii);
//   E_i = 1 - B(x, rho), B = the hidden fraction of the disk's light.
// Inside a flagged interval [t_k, t_k+1] with alpha = (t - t_k)/Delta, D the eclipse-free absorbed
// direct flux and E the visible fraction at the two frames,
//   D~(t) = (1 - alpha) D_k + alpha D_k+1,  E~(t) = (1 - alpha) E_k + alpha E_k+1,
//   correction C(t) = D~(t) [E(t) - E~(t)],
// which vanishes at both frames. A substep [a, b] receives (1/(b - a)) Int_a^b C dt in addition to the
// linear interpolant of the frame forcing at its midpoint.
//
// Specification: ~/projects/ptm3d_eclipse_refinement_2026-12/SPEC_occlusion_step_refinement.md
// (section 3); the formulas are the same, the notation follows it.
#ifndef PTM_OCCULTATION_H
#define PTM_OCCULTATION_H

#include "solar_disk_chord.h"   // ptm::sdisk::LimbLaw (the run's solar limb-darkening law)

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

// Angle between two directions, 2 asin(|u_hat - v_hat| / 2). Exact to rounding at every angle up to
// pi/2 and far better conditioned than acos of a dot product near 0 (where eclipses live).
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

// Uniform disk: the circle-circle lens area divided by pi. Closed form.
inline double hiddenFractionUniform(double x, double rho) {
    if (!(rho > 0.0)) return 0.0;
    x = std::fabs(x);
    if (x >= 1.0 + rho) return 0.0;
    if (x <= std::fabs(rho - 1.0)) return (rho >= 1.0) ? 1.0 : rho * rho;
    // Lens of the unit circle and the circle of radius rho at distance x, written in the band
    // coordinate z = x - rho (|z| < 1 here) so that no step subtracts two numbers of size rho^2:
    //   cos(theta1) = (z (x + rho) + 1) / (2 x)                       (half-angle at the Sun's center)
    //   theta2      = 2 asin(sqrt((1 - z^2) / (4 x rho)))              (half-angle at the occulter's center)
    //   k           = (1 - z^2) ((x + rho)^2 - 1)                      (16 x the squared triangle area)
    // Algebraically identical to the textbook form; in float32 (the GPU mirror) the textbook form loses
    // ~1e-2 of B at rho ~ 117 (Europa) through acos near 1, this one keeps ~1e-5.
    const double z = x - rho, s = x + rho;
    const double omz2 = (1.0 - z) * (1.0 + z);
    const double c1 = std::max(-1.0, std::min(1.0, (z * s + 1.0) / (2.0 * x)));
    const double theta2 = 2.0 * std::asin(std::min(1.0, std::sqrt(std::max(0.0, omz2 / (4.0 * x * rho)))));
    const double k = omz2 * (s * s - 1.0);
    const double area = std::acos(c1) + rho * rho * theta2 - 0.5 * std::sqrt(std::max(0.0, k));
    return std::max(0.0, std::min(1.0, area / M_PI));
}

namespace detail {
// 8-point Gauss-Legendre on [-1, 1].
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
// Smoothstep map of [0, 1] onto itself with zero slope at both ends: s -> 3 s^2 - 2 s^3. Used on
// every piece whose ends may carry a square-root or 3/2-power singularity (contacts, the solar limb,
// the occulter's edge crossing a ring). The Jacobian 6 s (1 - s) removes them.
inline double smooth(double s) { return s * s * (3.0 - 2.0 * s); }
inline double smoothJac(double s) { return 6.0 * s * (1.0 - s); }

// Fraction of the ring of radius r (solar radii, 0 < r) about the disk center that lies inside the
// occulting circle of radius rho at distance x.
inline double ringCoveredFraction(double r, double x, double rho) {
    if (x <= 0.0) return (r < rho) ? 1.0 : 0.0;
    const double c = (r * r + x * x - rho * rho) / (2.0 * r * x);
    if (c >= 1.0) return 0.0;
    if (c <= -1.0) return 1.0;
    return std::acos(c) / M_PI;
}
}  // namespace detail

// Limb-darkened (or uniform) hidden fraction by the ring integral
//   B = Int_0^1 I(r) 2 r phi(r) dr / Int_0^1 I(r) 2 r dr,   I(r) = law(mu), mu = sqrt(1 - r^2),
// split at the kinks of phi (r = |x - rho|, r = x + rho) and integrated with n_panels smoothstep-mapped
// 8-point Gauss-Legendre panels per piece. The reference implementation: slow (about 24 n_panels
// acos per call), exact to about 1e-10 at n_panels = 8. Tables and tests use it.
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
    // Int_0^1 mu^k 2 r dr = 2/(k + 2); law.mean() is exactly that sum.
    return std::max(0.0, std::min(1.0, num / law.mean()));
}

// Tabulated hidden fraction for a limb-darkened law; the uniform law is evaluated in closed form and
// never tabulated. The table spans rho in [rho_lo, rho_hi] (n_rho nodes) and, at each rho node, the
// partial band x in [max(0, rho - 1), rho + 1] (n_u nodes in the normalized coordinate u); bilinear in
// (u, rho). Outside its rho range it falls back to the ring integral and counts the call, so a stale
// table is slow, never wrong.
class HiddenFractionTable {
public:
    // law == nullptr or law->uniform: closed form, nothing tabulated.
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
    // Raw table for a device mirror (occultation_f32.h): n_rho rows of n_u values; empty when uniform.
    const std::vector<double>& values() const { return table_; }
    int nU() const { return n_u_; }
    int nRho() const { return n_rho_; }

    double operator()(double x, double rho) const {
        if (uniform_) return hiddenFractionUniform(x, rho);
        x = std::fabs(x);
        if (x >= 1.0 + rho) return 0.0;
        if (rho >= 1.0 && x <= rho - 1.0) return 1.0;
        if (table_.empty() || rho < rho_lo_ || rho > rho_hi_) {
            ++out_of_range_;   // benign race under OpenMP: a diagnostic count, not a result
            return hiddenFractionRing(x, rho, law_);
        }
        const double fj = (rho - rho_lo_) / (rho_hi_ - rho_lo_) * (n_rho_ - 1);
        int j = static_cast<int>(fj);
        if (j >= n_rho_ - 1) j = n_rho_ - 2;
        const double wj = fj - j;
        // The band coordinate u comes from the ACTUAL rho, and both rho nodes are read at that same u:
        // the band edges then line up exactly (B = 1 at u = 0 when rho >= 1, B = 0 at u = 1).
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
// Occulter figure: an oblate spheroid (equatorial radius a, polar radius c, unit pole in the target's
// body-fixed frame) or a sphere (a == c). The radius used for the occultation is the occulter's limb
// in the direction of the Sun on the sky, as an equivalent sphere: R_eff such that asin(R_eff / d) is
// the angular radius of the true limb in that direction. The solar disk spans 0.05 deg seen from
// Europa, so the limb is locally a circle of that radius to better than 1e-6 of it.
//   effectiveLimbRadiusOrtho(): orthographic projection, the closed form (projected ellipse with
//     semi-axes a and b' = sqrt(a^2 sin^2 B + c^2 cos^2 B), B = angle between the line of sight and the
//     occulter's equator). Neglects perspective: 13.8 km of Jupiter's limb at 30 deg limb latitude
//     seen from Europa (about 1 s at a contact; test_occultation section 4).
//   effectiveLimbRadius(): exact, the tangent cone from the observer (bisection on the ray-spheroid
//     discriminant). The engine uses this one, evaluated per ephemeris node (not per face).
// ---------------------------------------------------------------------------------------------------
struct OcculterFigure {
    double a_km = 0.0;      // equatorial radius
    double c_km = 0.0;      // polar radius
    Vec3 pole = {{0.0, 0.0, 1.0}};   // unit, target body-fixed frame
    bool oblate() const { return a_km > 0.0 && c_km > 0.0 && std::fabs(a_km - c_km) > 1e-9 * a_km; }
};

// occ_rel, sun_rel: positions of the occulter and the Sun relative to the observer (any common unit).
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
    // Scale space: x' = diag(1/a, 1/a, 1/c) x in a basis (e1, e2, pole) turns the spheroid into the unit
    // sphere, and a ray meets it iff the line's distance from the origin, |o' x d'| / |d'|, is <= 1.
    // The cross-product form stays well conditioned at any distance (the discriminant form loses every
    // digit beyond about 1e3 radii).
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
// Per-face geometry.
// ---------------------------------------------------------------------------------------------------
struct FaceGeom {
    double x = 0.0;     // Sun-occulter center separation, solar radii
    double rho = 0.0;   // occulter apparent radius, solar radii
    bool valid = false; // false: the occulter is not between the face and the Sun (no occultation)
};

// face_km, sun_km, occ_km in one body-fixed frame (km). r_sun_km: the Sun's radius as the engine's
// frames use it; r_occ_km: the occulter's effective limb radius.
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

inline double visibleFraction(const FaceGeom& g, const HiddenFractionTable& tab) {
    if (!g.valid) return 1.0;
    return 1.0 - tab(g.x, g.rho);
}

// Partial-band coordinate: the occultation is partial (0 < E < 1 possible) exactly when
//   rho >= 1: |x - rho| < 1;   rho < 1 (annular geometry): x < rho + 1.
// bandLevel() returns s = x - rho; status() classifies it.
enum class Phase { Clear = 0, Partial = 1, Total = 2 };
inline Phase phaseOf(const FaceGeom& g) {
    if (!g.valid) return Phase::Clear;
    const double s = g.x - g.rho;
    if (s >= 1.0) return Phase::Clear;
    if (g.rho >= 1.0 && s <= -1.0) return Phase::Total;
    return Phase::Partial;
}

// ---------------------------------------------------------------------------------------------------
// Ephemeris inside one interval: positions at K + 1 uniform nodes from the engine's own ephemeris
// (SPICE, the same frame and aberration correction as the frames), cubic Lagrange in between. Node 0
// and node K are the two frame epochs, so E at a frame is computed from the frame's own positions.
// With nodes at most 300 s apart the interpolation error is far below the 1e-6 rad the light curve
// needs (the Moon's 23.6 h spin-up intervals: about 1e-10 rad).
// ---------------------------------------------------------------------------------------------------
struct PositionTrack {
    double t0 = 0.0, t1 = 0.0;         // ET of the interval's frames
    std::vector<Vec3> sun, occ;        // km, target body-fixed, K + 1 nodes
    std::vector<double> r_occ;         // effective limb radius at each node (body center), km
    int nodes() const { return static_cast<int>(sun.size()); }

    void at(double t, Vec3& s, Vec3& o, double& r) const {
        const int n = nodes();
        if (n == 1) { s = sun[0]; o = occ[0]; r = r_occ[0]; return; }
        const double h = (t1 - t0) / (n - 1);
        double f = (t - t0) / h;
        if (f <= 0.0) { s = sun[0]; o = occ[0]; r = r_occ[0]; return; }
        if (f >= n - 1) { s = sun[n - 1]; o = occ[n - 1]; r = r_occ[n - 1]; return; }
        if (n < 4) {   // linear (only for degenerate tracks; the engine builds >= 17 nodes)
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
// Trigger (body-center geometry only, no rays).
// ---------------------------------------------------------------------------------------------------
// Angle between the Sun's center and the occulter's center seen from the body center.
inline double bodyCenterSeparation(const Vec3& sun_km, const Vec3& occ_km) { return angleBetween(sun_km, occ_km); }

// Bound on how far any face's (theta - a_j) can sit from the body center's, in radians:
// occulter-direction parallax + Sun-direction parallax + growth of the occulter's angular radius.
// r_max_km: the largest face-center radius (topography included).
inline double parallaxMargin(double r_max_km, double d_occ_km, double d_sun_km, double r_occ_km) {
    if (!(d_occ_km > r_max_km)) return M_PI;      // degenerate: flag everything
    const double alpha_j = std::asin(std::min(1.0, r_occ_km / d_occ_km));
    return std::asin(std::min(1.0, r_max_km / (d_occ_km - r_max_km))) +
           std::asin(std::min(1.0, r_max_km / d_sun_km)) +
           alpha_j * r_max_km / (d_occ_km - r_max_km);
}

// The band of body-center separations s_c in which some face may see a partial (or annular) phase.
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
// Contacts of one face inside an interval, and the substep integral of the correction.
// ---------------------------------------------------------------------------------------------------
inline FaceGeom faceGeometryAt(const PositionTrack& tr, const Vec3& face_km, double r_sun_km, double t) {
    Vec3 s, o; double r;
    tr.at(t, s, o, r);
    return faceGeometry(face_km, s, o, r_sun_km, r);
}

namespace detail {
// Signed distance from the band edges, in solar radii, as a continuous function of t:
//   level(+1): s - 1 (> 0 clear), level(-1): s + 1 (< 0 total). Invalid geometry reads as clear.
inline double bandResidual(const FaceGeom& g, double level) {
    if (!g.valid) return 1e9;
    return (g.x - g.rho) - level;
}
}  // namespace detail

// Sorted times in (t0, t1) at which the face enters or leaves the partial band (x - rho = +1 always;
// x - rho = -1 when rho >= 1). Sign changes between the track's nodes are bisected to ~1e-9 of the
// node spacing; a local minimum of x - rho between nodes (grazing contacts that start and end between
// two nodes) is located by golden-section search and bisected on both sides.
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
            // golden-section for the extremum of s on [tt[ja], tt[jb]]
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
            // A dip through L that the node samples straddle on neither side.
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

// Integral over [a, b] of D~(t) [E(t) - E~(t)], D~ and E~ the linear interpolants of (D0, D1) and
// (E0, E1) between the interval's frames t0 and t1. `contacts` = faceContacts() of this face (sorted).
// Pieces between contacts where the face is clear or total have constant E: closed form (2-point
// Gauss-Legendre is exact for the product of two linear functions). Partial pieces: smoothstep-mapped
// 8-point Gauss-Legendre in n_panels panels (the contact ends carry 3/2-power singularities).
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
