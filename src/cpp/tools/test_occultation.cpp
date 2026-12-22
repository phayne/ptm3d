/**
 * @file test_occultation.cpp
 * @brief Tests of the occultation of the Sun by the primary between frames.
 *
 * The model is in illumination/occultation.h and is the one behind
 * illumination.resolve_occultations. Closed forms and synthetic geometry are checked against
 * independent numerical references, with no SPICE, mesh or Embree. B is the hidden fraction of the
 * solar disk's light, x the center separation and rho the occulter radius, both in solar radii.
 * Pass criteria, as the code applies them:
 *   1. Uniform B in closed form (lens area / pi) against the ring integral: max difference < 1e-8 over
 *      4000 geometries with rho 0.2-150, B = rho^2 at x = 0 for rho = 0.5 within 1e-15, and B = 0 and
 *      B = 1 at the edges of the partial band.
 *   2. Ring integral against a 3000 x 3000 midpoint polar grid: max difference < 2e-4 over 24 geometries,
 *      uniform and Neckel and Labs laws.
 *   3. Limb-darkened table against the ring integral: max difference < 3e-6 over 10^4 geometries for
 *      rho 110-126 (Jupiter from Europa) and for rho 3.45-3.75 (Earth from the Moon). Outside its rho
 *      range the table returns the ring integral within 1e-12 and counts the call. A uniform law is
 *      never tabulated.
 *   4. Oblate limb radius: orthographic formula against a bisection silhouette search, < 1e-6 km over
 *      2000 random poles and views. Equatorial and polar limbs give a and c, a sphere its radius. The
 *      tangent-cone radius matches an independent cone search within 1e-3 km at 671,000 km and tends
 *      to the orthographic value (within 1e-3 km) at 10^4 times that distance. The difference between
 *      the perspective and orthographic limbs is printed.
 *   5. Visible fraction of one face against 2000 x 2000 ray samples of the uniform disk against the
 *      occulting sphere, through an ingress: max difference < 2e-3.
 *   6. Cubic Lagrange track with nodes 299 s apart against a circular orbit: Sun direction error
 *      < 1e-12 rad over 85,000 s.
 *   7. Contacts of a straight passage against the exact times: within 1 ms (1e-3 s) for a central
 *      ingress and a grazing passage, and none for a near miss.
 *   8. Correction integral over a 1600 s interval against a 2e6-step midpoint sum, difference < 1e-6 of
 *      the eclipse deficit, and the sum over 8 substeps equal to the whole within 1e-9 of the deficit.
 *   9. Trigger: over 8001 epochs, no face of a 2000-point sphere has a partial phase while the
 *      body-center separation lies outside the trigger band widened by the parallax margin, and at
 *      least one epoch has a partial face (Europa-like and Moon-like geometry).
 *
 * Build: cmake --build build --target test_occultation
 * Run:   ./build/bin/test_occultation
 * Exit:  0 when every check passes, 1 otherwise.
 */

#include "illumination/occultation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace ptm::occ;
namespace sd = ptm::sdisk;

static int g_failures = 0;

static Vec3 add_sun(const Vec3& occ, const Vec3& w);   // a Sun far beyond the occulter, offset on the sky along w

/// Print one result with its value and tolerance, and count a failure.
static void check(bool ok, const std::string& what, double got, double tol) {
    if (!ok) ++g_failures;
    std::printf("  [%s] %-66s %-12.4g (tol %.3g)\n", ok ? "PASS" : "FAIL", what.c_str(), got, tol);
}

// Deterministic uniform [0, 1) (splitmix64), so every run tests the same geometries.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    double next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        return (z >> 11) * (1.0 / 9007199254740992.0);
    }
};

/// Reference B: midpoint polar grid (nr x nphi) over the unit disk, each cell weighted by law(mu)
/// r, counted when its center lies inside the occulting circle.
static double hiddenGrid(double x, double rho, const sd::LimbLaw& law, int nr, int nphi) {
    double num = 0.0, den = 0.0;
    for (int i = 0; i < nr; ++i) {
        const double r = (i + 0.5) / nr;
        const double mu = std::sqrt(std::max(0.0, 1.0 - r * r));
        const double w = law(mu) * r;
        int inside = 0;
        for (int j = 0; j < nphi; ++j) {
            const double ph = (j + 0.5) * 2.0 * M_PI / nphi;
            const double dx = r * std::cos(ph) - x, dy = r * std::sin(ph);
            if (dx * dx + dy * dy < rho * rho) ++inside;
        }
        num += w * inside;
        den += w * nphi;
    }
    return num / den;
}

/// 1. Closed-form uniform B against the ring integral, and its limits.
static void test1_uniform_closed_form() {
    std::printf("1. Uniform hidden fraction: closed form vs ring integral\n");
    double maxd = 0.0;
    Rng rng(1);
    for (int k = 0; k < 4000; ++k) {
        const double rho = (k % 4 == 0) ? 0.2 + 0.7 * rng.next() : 0.3 + 150.0 * rng.next() * rng.next();
        const double x = std::max(0.0, rho + (2.4 * rng.next() - 1.2));
        const double a = hiddenFractionUniform(x, rho);
        const double b = hiddenFractionRing(x, rho, sd::uniformLaw(), 12);
        maxd = std::max(maxd, std::fabs(a - b));
    }
    check(maxd < 1e-8, "max |B_closed - B_ring| over 4000 geometries (rho 0.2-150)", maxd, 1e-8);
    check(std::fabs(hiddenFractionUniform(0.0, 0.5) - 0.25) < 1e-15, "annular center: B = rho^2", hiddenFractionUniform(0.0, 0.5), 1e-15);
    check(hiddenFractionUniform(3.0, 2.0) == 0.0 && hiddenFractionUniform(1.0, 2.0) == 1.0,
          "outside the band: B = 0 (first contact) and 1 (second contact)", 0.0, 0.0);
}

/// 2. Ring integral against the polar grid, uniform and Neckel and Labs laws.
static void test2_grid_truth() {
    std::printf("2. Hidden fraction vs a polar-grid integration (independent), uniform and Neckel-Labs\n");
    const sd::LimbLaw* laws[2] = {&sd::uniformLaw(), &sd::neckelLabs1994Bolometric()};
    const char* names[2] = {"uniform", "neckel_labs"};
    Rng rng(2);
    for (int l = 0; l < 2; ++l) {
        double maxd = 0.0;
        for (int k = 0; k < 24; ++k) {
            const double rho = (k < 4) ? 0.3 + 0.6 * rng.next() : (k < 12 ? 3.4 + 0.4 * rng.next() : 110.0 + 16.0 * rng.next());
            const double x = std::max(0.0, rho + (2.0 * rng.next() - 1.0));
            const double a = hiddenFractionRing(x, rho, *laws[l]);
            const double g = hiddenGrid(x, rho, *laws[l], 3000, 3000);
            maxd = std::max(maxd, std::fabs(a - g));
        }
        check(maxd < 2e-4, std::string("max |B_ring - B_grid|, 24 geometries, ") + names[l] + " (grid 3000^2)", maxd, 2e-4);
    }
}

/// 3. Limb-darkened table against the ring integral, its out-of-range fallback and the uniform case.
static void test3_table() {
    std::printf("3. Limb-darkened table vs ring integral\n");
    HiddenFractionTable t;
    t.build(&sd::neckelLabs1994Bolometric(), 110.0, 126.0);
    Rng rng(3);
    double maxd = 0.0;
    for (int k = 0; k < 10000; ++k) {
        const double rho = 110.0 + 16.0 * rng.next();
        const double x = std::max(0.0, rho + (2.2 * rng.next() - 1.1));
        maxd = std::max(maxd, std::fabs(t(x, rho) - hiddenFractionRing(x, rho, sd::neckelLabs1994Bolometric())));
    }
    // The bilinear lookup error is largest near the band edges, where B varies as a 3/2 power.
    check(maxd < 3e-6, "max |B_table - B_ring|, 10^4 geometries, rho 110-126 (Europa)", maxd, 3e-6);
    HiddenFractionTable tm;
    tm.build(&sd::neckelLabs1994Bolometric(), 3.45, 3.75);
    maxd = 0.0;
    for (int k = 0; k < 10000; ++k) {
        const double rho = 3.45 + 0.3 * rng.next();
        const double x = std::max(0.0, rho + (2.2 * rng.next() - 1.1));
        maxd = std::max(maxd, std::fabs(tm(x, rho) - hiddenFractionRing(x, rho, sd::neckelLabs1994Bolometric())));
    }
    check(maxd < 3e-6, "max |B_table - B_ring|, 10^4 geometries, rho 3.45-3.75 (Moon)", maxd, 3e-6);
    const size_t before = tm.outOfRangeCalls();
    const double v = tm(5.0, 5.0);
    check(tm.outOfRangeCalls() == before + 1 &&
              std::fabs(v - hiddenFractionRing(5.0, 5.0, sd::neckelLabs1994Bolometric())) < 1e-12,
          "out-of-range rho falls back to the ring integral and is counted", v, 0.0);
    HiddenFractionTable tu;
    tu.build(nullptr, 1.0, 2.0);
    check(tu.uniform() && tu(1.3, 1.5) == hiddenFractionUniform(1.3, 1.5), "uniform law: closed form, never tabulated", 0.0, 0.0);
}

/// Silhouette radius of the spheroid along sky direction w (unit, perpendicular to the line of
/// sight v): largest s such that the line {s w + t v} meets the spheroid. Bisection on s.
static double silhouetteRadius(const OcculterFigure& f, const Vec3& v, const Vec3& w) {
    auto meets = [&](double s) {
        // quadratic in t for (p + t v)^T A (p + t v) = 1, A = diag in the pole frame
        const Vec3 p = scale3(w, s);
        auto q = [&](const Vec3& a, const Vec3& b) {
            const double ap = dot3(a, f.pole), bp = dot3(b, f.pole);
            return (dot3(a, b) - ap * bp) / (f.a_km * f.a_km) + ap * bp / (f.c_km * f.c_km);
        };
        const double A = q(v, v), B = 2.0 * q(p, v), C = q(p, p) - 1.0;
        return B * B - 4.0 * A * C >= 0.0;
    };
    double lo = 0.0, hi = 2.0 * f.a_km;
    for (int it = 0; it < 200; ++it) { const double m = 0.5 * (lo + hi); (meets(m) ? lo : hi) = m; }
    return lo;
}

/// 4. Oblate limb radius of Jupiter (a = 71492 km, c = 66854 km), orthographic and tangent cone.
static void test4_oblate_limb() {
    std::printf("4. Oblate limb radius vs brute-force silhouette (Jupiter radii 71492/66854 km)\n");
    OcculterFigure J; J.a_km = 71492.0; J.c_km = 66854.0;
    Rng rng(4);
    double maxd = 0.0;
    for (int k = 0; k < 2000; ++k) {
        // random pole, random line of sight, random Sun offset direction on the sky
        Vec3 p = {{rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5}};
        p = scale3(p, 1.0 / norm3(p));
        J.pole = p;
        Vec3 v = {{rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5}};
        v = scale3(v, 1.0 / norm3(v));
        Vec3 w = {{rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5}};
        w = sub3(w, scale3(v, dot3(w, v)));
        w = scale3(w, 1.0 / norm3(w));
        const Vec3 occ = scale3(v, 671000.0);
        const Vec3 sun = add_sun(occ, w);
        const double r_formula = effectiveLimbRadiusOrtho(J, occ, sun);
        const double r_brute = silhouetteRadius(J, v, w);
        maxd = std::max(maxd, std::fabs(r_formula - r_brute));
    }
    check(maxd < 1e-6, "orthographic: max |R_ortho - R_silhouette| (km), 2000 random poles, views", maxd, 1e-6);
    J.pole = {{0.0, 0.0, 1.0}};
    const Vec3 occ = {{671000.0, 0.0, 0.0}};
    check(std::fabs(effectiveLimbRadius(J, occ, {{7.8e8, 1.0e6, 0.0}}) - 71492.0) < 1e-6, "Sun beyond the equatorial limb: R = a (tangent cone)", 71492.0, 1e-6);
    check(std::fabs(effectiveLimbRadiusOrtho(J, occ, {{7.8e8, 0.0, 1.0e6}}) - 66854.0) < 1e-6, "Sun beyond the polar limb, equatorial view: R = c (orthographic)", 66854.0, 1e-6);
    OcculterFigure S; S.a_km = S.c_km = 69911.0;
    check(effectiveLimbRadius(S, occ, {{7.8e8, 1.0e6, 5.0e5}}) == 69911.0, "sphere: R = radius", 69911.0, 0.0);
    // Perspective (finite distance) vs orthographic at Europa's distance: tangent-cone radius found by
    // bisection on the angle, converted to a radius at the occulter's distance.
    {
        const Vec3 o = {{671000.0, 0.0, 0.0}};
        const double psi = 30.0 * M_PI / 180.0;
        const Vec3 wdir = {{0.0, std::cos(psi), std::sin(psi)}};
        auto rayHits = [&](double ang) {
            const Vec3 d = {{std::cos(ang), std::sin(ang) * wdir[1], std::sin(ang) * wdir[2]}};
            // ray from origin: (t d - o)^T A (t d - o) = 1
            auto q = [&](const Vec3& a, const Vec3& b) {
                return (a[0]*b[0] + a[1]*b[1]) / (J.a_km * J.a_km) + a[2]*b[2] / (J.c_km * J.c_km);
            };
            const Vec3 mo = scale3(o, -1.0);
            const double A = q(d, d), B = 2.0 * q(mo, d), C = q(mo, mo) - 1.0;
            return B * B - 4.0 * A * C >= 0.0;
        };
        double lo = 0.0, hi = 0.2;
        for (int it = 0; it < 200; ++it) { const double m = 0.5 * (lo + hi); (rayHits(m) ? lo : hi) = m; }
        const double r_persp = 671000.0 * std::sin(lo);   // what asin(R_eff/d) must reproduce
        const double r_ortho = effectiveLimbRadiusOrtho(J, o, add_sun(o, wdir));
        const double r_eng = effectiveLimbRadius(J, o, add_sun(o, wdir));
        std::printf("     perspective vs orthographic limb at 671,000 km, position angle 30 deg from the equator: %.3f km\n",
                    std::fabs(r_persp - r_ortho));
        check(std::fabs(r_persp - r_eng) < 1e-3, "engine limb (tangent cone) vs independent cone search (km)",
              std::fabs(r_persp - r_eng), 1e-3);
        // Far away the tangent cone tends to the orthographic ellipse.
        const Vec3 ofar = scale3(o, 1e4);
        const double dfar = std::fabs(effectiveLimbRadius(J, ofar, add_sun(ofar, wdir)) - effectiveLimbRadiusOrtho(J, ofar, add_sun(ofar, wdir)));
        check(dfar < 1e-3, "tangent cone -> orthographic ellipse at 1e4 x the distance (km)", dfar, 1e-3);
    }
}

/// Sun position 7.8e8 km along the line of sight to the occulter, offset 4e6 km along the sky
/// direction w [km].
static Vec3 add_sun(const Vec3& occ, const Vec3& w) {
    const double d = norm3(occ);
    const Vec3 v = scale3(occ, 1.0 / d);
    return {{v[0] * 7.8e8 + w[0] * 4.0e6, v[1] * 7.8e8 + w[1] * 4.0e6, v[2] * 7.8e8 + w[2] * 4.0e6}};
}

/// Reference visible fraction: share of a uniform grid of sqrt(n) x sqrt(n) solar-disk directions,
/// seen from `face`, that miss the occulting sphere of radius Ro [km]. A ray is blocked when the
/// sphere center lies ahead of the face (b > 0) and the ray passes within Ro of it.
static double visibleBySampling(const Vec3& face, const Vec3& sun, const Vec3& occ, double Rs, double Ro, int n) {
    const Vec3 u = sub3(sun, face);
    const double du = norm3(u);
    const Vec3 s = scale3(u, 1.0 / du);
    Vec3 e1 = (std::fabs(s[0]) < 0.9) ? Vec3{{1, 0, 0}} : Vec3{{0, 1, 0}};
    e1 = sub3(e1, scale3(s, dot3(e1, s))); e1 = scale3(e1, 1.0 / norm3(e1));
    const Vec3 e2 = {{s[1]*e1[2] - s[2]*e1[1], s[2]*e1[0] - s[0]*e1[2], s[0]*e1[1] - s[1]*e1[0]}};
    const double ta = std::tan(std::asin(Rs / du));
    int vis = 0, tot = 0;
    const int m = static_cast<int>(std::sqrt(static_cast<double>(n)));
    for (int i = 0; i < m; ++i) for (int j = 0; j < m; ++j) {
        const double px = -1.0 + (i + 0.5) * 2.0 / m, py = -1.0 + (j + 0.5) * 2.0 / m;
        if (px * px + py * py >= 1.0) continue;
        // Grid on the tangent-plane disk, direction s + tan(a_s) (px e1 + py e2), equal area on the
        // sky to first order in the solar angular radius a_s
        Vec3 d = {{s[0] + ta * (px * e1[0] + py * e2[0]), s[1] + ta * (px * e1[1] + py * e2[1]),
                   s[2] + ta * (px * e1[2] + py * e2[2])}};
        d = scale3(d, 1.0 / norm3(d));
        ++tot;
        const Vec3 oc = sub3(occ, face);
        const double b = dot3(oc, d);
        const double c2 = dot3(oc, oc) - b * b;
        const bool hit = (b > 0.0) && (c2 < Ro * Ro);
        if (!hit) ++vis;
    }
    return static_cast<double>(vis) / tot;
}

/// 5. Visible fraction of a face on Europa's sub-Jovian side against ray sampling, uniform law.
static void test5_face_vs_sampling() {
    std::printf("5. Per-face visible fraction vs ray sampling of the disk against the sphere\n");
    HiddenFractionTable uni; uni.build(nullptr, 0, 0);
    const double Rs = 695700.0, Ro = 69911.0, dSun = 7.78e8, dOcc = 671100.0;
    const Vec3 face = {{1560.8, 0.0, 0.0}};
    double maxd = 0.0;
    for (int k = 0; k < 9; ++k) {
        // Sun direction offset from the occulter's direction by an angle stepping through the ingress
        const double alpha_s = std::asin(Rs / dSun), alpha_j = std::asin(Ro / (dOcc - 1560.8));
        const double sep = alpha_j - alpha_s + (k / 8.0) * 2.0 * alpha_s;
        const Vec3 occ = {{dOcc, 0.0, 0.0}};
        const Vec3 sun = {{dSun * std::cos(sep), dSun * std::sin(sep), 0.0}};
        const double e = visibleFraction(faceGeometry(face, sun, occ, Rs, Ro), uni);
        const double b = visibleBySampling(face, sun, occ, Rs, Ro, 4000000);
        maxd = std::max(maxd, std::fabs(e - b));
    }
    check(maxd < 2e-3, "max |E - E_sampled| through the ingress (2000^2 samples, Europa)", maxd, 2e-3);
}

/// Track of K + 1 nodes over [t0, t1]: Sun on a circle of radius 1.5e8 km at rate w [rad s^-1] with
/// phase `phase`, occulter on a circle of radius d at 0.3 w, occulter radius 6371 km.
static PositionTrack circleTrack(double t0, double t1, int K, double w, double d, double phase) {
    PositionTrack tr; tr.t0 = t0; tr.t1 = t1;
    for (int j = 0; j <= K; ++j) {
        const double t = t0 + (t1 - t0) * j / K;
        tr.sun.push_back({{1.5e8 * std::cos(w * t + phase), 1.5e8 * std::sin(w * t + phase), 2.0e6}});
        tr.occ.push_back({{d * std::cos(0.3 * w * t), d * std::sin(0.3 * w * t), 0.0}});
        tr.r_occ.push_back(6371.0);
    }
    return tr;
}

/// 6. Interpolated Sun direction against the exact circular motion (lunar synodic month).
static void test6_track() {
    std::printf("6. Position track: cubic Lagrange vs exact circular motion\n");
    const double w = 2.0 * M_PI / (29.53 * 86400.0);
    const PositionTrack tr = circleTrack(0.0, 85000.0, 284, w, 384400.0, 0.1);
    double maxang = 0.0;
    for (int k = 0; k <= 1000; ++k) {
        const double t = 85000.0 * k / 1000.0;
        Vec3 s, o; double r;
        tr.at(t, s, o, r);
        const Vec3 se = {{1.5e8 * std::cos(w * t + 0.1), 1.5e8 * std::sin(w * t + 0.1), 2.0e6}};
        maxang = std::max(maxang, angleBetween(s, se));
    }
    check(maxang < 1e-12, "max angular error of the interpolated Sun direction (rad), 23.6 h interval", maxang, 1e-12);
}

/// Passage seen from the body center: the occulter is fixed at distance dOcc on +x, and the Sun is
/// at longitude v t and latitude b on a sphere of radius dSun. The Sun-occulter separation is then
/// acos(cos(v t) cos b) exactly, the reference used in test7_contacts.
static PositionTrack passageTrack(double t0, double t1, int K, double v, double b, double dSun, double dOcc, double Ro) {
    PositionTrack tr; tr.t0 = t0; tr.t1 = t1;
    for (int j = 0; j <= K; ++j) {
        const double t = t0 + (t1 - t0) * j / K;
        const double ax = v * t, ay = b;
        tr.sun.push_back({{dSun * std::cos(ax) * std::cos(ay), dSun * std::sin(ax) * std::cos(ay), dSun * std::sin(ay)}});
        tr.occ.push_back({{dOcc, 0.0, 0.0}});
        tr.r_occ.push_back(Ro);
    }
    return tr;
}

/// 7. Contact times of a central, a grazing and a missing passage against the exact times.
static void test7_contacts() {
    std::printf("7. Face contacts vs exact contact times\n");
    const double Rs = 695700.0, Ro = 69911.0, dSun = 7.78e8, dOcc = 671100.0;
    const double as = std::asin(Rs / dSun), aj = std::asin(Ro / dOcc);
    const double v = 4.2205 * M_PI / 180.0 / 3600.0;       // synodic rate of Europa, 4.2205 deg/h [rad s^-1]
    const Vec3 face = {{0.0, 0.0, 0.0}};
    // Exact contact times: separation(t) = acos(cos(v t) cos b) (great circle on the unit sphere)
    auto contactsExact = [&](double b, double sep) -> double {   // t > 0 with separation == sep
        const double c = std::cos(sep) / std::cos(b);
        return (c >= 1.0) ? -1.0 : std::acos(c) / v;
    };
    {
        // central passage, interval covering ingress: contacts at separation aj + as and aj - as
        const PositionTrack tr = passageTrack(-6000.0, -4000.0, 16, v, 0.0, dSun, dOcc, Ro);
        const auto c = faceContacts(tr, face, Rs);
        const double c1 = -contactsExact(0.0, aj + as), c2 = -contactsExact(0.0, aj - as);
        const bool ok = c.size() == 2 && std::fabs(c[0] - c1) < 1e-3 && std::fabs(c[1] - c2) < 1e-3;
        check(ok, "central ingress: 2 contacts within 1 ms of the exact C1, C2 (s)",
              c.size() == 2 ? std::max(std::fabs(c[0] - c1), std::fabs(c[1] - c2)) : 1e9, 1e-3);
    }
    {
        // Grazing: impact b = aj + as - 2e-5 rad, so the partial phase lasts about 200 s, centered on the
        // node at t = 0, with each contact between that node and its neighbor
        const double b = aj + as - 2.0e-5;
        const PositionTrack tr = passageTrack(-1000.0, 1000.0, 4, v, b, dSun, dOcc, Ro);   // nodes 500 s apart
        const auto c = faceContacts(tr, face, Rs);
        const double te = contactsExact(b, aj + as);
        const bool ok = c.size() == 2 && std::fabs(c[0] + te) < 1e-3 && std::fabs(c[1] - te) < 1e-3;
        std::printf("     grazing passage: partial phase %.1f s between nodes 500 s apart\n", 2.0 * te);
        check(ok, "grazing: both contacts found between two nodes, within 1 ms (s)",
              c.size() == 2 ? std::max(std::fabs(c[0] + te), std::fabs(c[1] - te)) : 1e9, 1e-3);
    }
    {
        const PositionTrack tr = passageTrack(-1000.0, 1000.0, 4, v, aj + as + 1e-4, dSun, dOcc, Ro);
        check(faceContacts(tr, face, Rs).empty(), "near miss: no contacts", 0.0, 0.0);
    }
}

/// 8. Correction integral against a fine midpoint sum, and its additivity over substeps.
static void test8_integral() {
    std::printf("8. Substep integral of the correction vs fine quadrature\n");
    const double Rs = 695700.0, Ro = 69911.0, dSun = 7.78e8, dOcc = 671100.0;
    const double v = 4.2205 * M_PI / 180.0 / 3600.0;
    const double as = std::asin(Rs / dSun), aj = std::asin(Ro / dOcc);
    const double t_c1 = -std::acos(std::cos(aj + as)) / v;
    const Vec3 face = {{0.0, 0.0, 0.0}};
    const sd::LimbLaw* laws[2] = {nullptr, &sd::neckelLabs1994Bolometric()};
    for (int l = 0; l < 2; ++l) {
        HiddenFractionTable tab; tab.build(laws[l], 0.97 * aj / as, 1.03 * aj / as);
        // A 1600 s (26.7 min) interval starting 700 s before the first contact, 18 track nodes
        const double t0 = t_c1 - 700.0, t1 = t0 + 1600.0;
        const PositionTrack tr = passageTrack(t0, t1, 17, v, 0.0, dSun, dOcc, Ro);
        const auto con = faceContacts(tr, face, Rs);
        // Direct flux at the two frames [W m^-2]. Integrals are in [J m^-2].
        const double D0 = 23.0, D1 = 22.4;
        const double E0 = visibleFraction(faceGeometryAt(tr, face, Rs, t0), tab);
        const double E1 = visibleFraction(faceGeometryAt(tr, face, Rs, t1), tab);
        const double whole = correctionIntegral(tr, face, Rs, tab, con, D0, D1, E0, E1, t0, t1);
        const int N = 2000000;
        double ref = 0.0, deficit = 0.0;
        for (int i = 0; i < N; ++i) {
            const double t = t0 + (i + 0.5) * (t1 - t0) / N;
            const double al = (t - t0) / (t1 - t0);
            const double Dl = (1 - al) * D0 + al * D1;
            const double E = visibleFraction(faceGeometryAt(tr, face, Rs, t), tab);
            ref += Dl * (E - ((1 - al) * E0 + al * E1));
            deficit += Dl * (1.0 - E);
        }
        ref *= (t1 - t0) / N; deficit *= (t1 - t0) / N;
        double sum = 0.0;
        const int n_sub = 8;
        for (int s = 0; s < n_sub; ++s)
            sum += correctionIntegral(tr, face, Rs, tab, con, D0, D1, E0, E1,
                                      t0 + s * (t1 - t0) / n_sub, t0 + (s + 1) * (t1 - t0) / n_sub);
        const std::string tag = l ? "neckel_labs" : "uniform";
        std::printf("     %s: contacts %zu, deficit %.6g J m-2, correction %.9g (ref %.9g), substep sum %.9g\n",
                    tag.c_str(), con.size(), deficit, whole, ref, sum);
        check(std::fabs(whole - ref) / deficit < 1e-6, "interval integral vs 2e6-step quadrature / eclipse deficit, " + tag,
              std::fabs(whole - ref) / deficit, 1e-6);
        check(std::fabs(sum - whole) / deficit < 1e-9, "sum over 8 substeps == interval integral / deficit, " + tag,
              std::fabs(sum - whole) / deficit, 1e-9);
    }
}

/// 9. No partial phase on any face while the body-center separation is outside the trigger band.
static void test9_trigger() {
    std::printf("9. Trigger completeness: partial phases only inside the widened band\n");
    struct Case { const char* name; double Rb, dOcc, Ro, dSun, v; } cases[2] = {
        {"Europa-like", 1565.0, 671100.0, 71492.0, 7.78e8, 4.2205 * M_PI / 180.0 / 3600.0},
        {"Moon-like", 1740.0, 384400.0, 6378.0, 1.496e8, 0.5079 * M_PI / 180.0 / 3600.0}};
    const double Rs = 695700.0;
    for (const auto& c : cases) {
        HiddenFractionTable uni; uni.build(nullptr, 0, 0);
        // Faces: 2000 points of a Fibonacci sphere of radius Rb [km]
        std::vector<Vec3> faces;
        const int NF = 2000;
        for (int i = 0; i < NF; ++i) {
            const double z = 1.0 - 2.0 * (i + 0.5) / NF, r = std::sqrt(1.0 - z * z), ph = i * 2.399963229728653;
            faces.push_back({{c.Rb * r * std::cos(ph), c.Rb * r * std::sin(ph), c.Rb * z}});
        }
        int violations = 0, partial_epochs = 0;
        // Impact parameter 0.3 a_j. Epoch spacing 120 s for the Europa-like case, scaled by the
        // body and occulter radii for the Moon-like case.
        const double b = 0.3 * std::asin(c.Ro / c.dOcc);
        for (int k = -4000; k <= 4000; ++k) {
            const double t = k * 6.0 * (c.Rb / 1565.0) * (c.Ro / 71492.0) * 20.0;
            const double ax = c.v * t;
            const Vec3 sun = {{c.dSun * std::cos(ax) * std::cos(b), c.dSun * std::sin(ax) * std::cos(b), c.dSun * std::sin(b)}};
            const Vec3 occ = {{c.dOcc, 0.0, 0.0}};
            const double sc = bodyCenterSeparation(sun, occ);
            const double margin = parallaxMargin(c.Rb, c.dOcc, c.dSun, c.Ro);
            const TriggerBand band = triggerBand(std::asin(c.Ro / c.dOcc), std::asin(Rs / c.dSun), margin);
            bool any_partial = false;
            for (const auto& f : faces) {
                if (phaseOf(faceGeometry(f, sun, occ, Rs, c.Ro)) == Phase::Partial) { any_partial = true; break; }
            }
            if (any_partial) { ++partial_epochs; if (!band.contains(sc)) ++violations; }
        }
        check(violations == 0 && partial_epochs > 0,
              std::string(c.name) + ": epochs with a partial face outside the band (of " + std::to_string(partial_epochs) + ")",
              violations, 0.0);
    }
}

int main() {
    std::printf("test_occultation: occultation.h (resolve_occultations)\n");
    test1_uniform_closed_form();
    test2_grid_truth();
    test3_table();
    test4_oblate_limb();
    test5_face_vs_sampling();
    test6_track();
    test7_contacts();
    test8_integral();
    test9_trigger();
    std::printf("test_occultation: %s (%d failures)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
