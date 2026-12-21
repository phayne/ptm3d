/**
 * @file test_shadow_depth.cpp
 * @brief Test of the shadow-depth pass against closed-form umbral ceilings on synthetic geometry.
 *
 * The pass takes its ray casting as a callback, so this test needs no mesh file, Embree, SPICE,
 * GPU or engine. It supplies a Moller-Trumbore caster over triangles it builds itself.
 *
 * The umbral ceiling h* is the height above a facet below which no part of the solar disk is
 * visible. The ray that decides it goes to the upper limb, at elevation eps + theta_sun, where
 * theta_sun = asin(R_sun / distance) is the solar angular radius (0.2666 deg at 1 AU for the
 * 696,000 km radius used here).
 * Step wall of height Z, Sun at elevation eps, facet on the low side at downrange distance d:
 *     h* = max(0, Z - d tan(eps + theta_sun))
 * Cylindrical pit of radius R and depth D, floor facet at distance s from the sunward rim along
 * the Sun's azimuth:
 *     h* = max(0, D - s tan(eps + theta_sun))
 * The same forms with eps alone (a point Sun) differ by about d sec^2(eps) theta_sun, 0.19 m at
 * d = 20 m and eps = 45 deg, about ten times the search resolution.
 *
 * Cases:
 * A. Step wall, four elevations by six distances. Tests the search, the vertical convention, the
 *    theta_sun term and the sign of the tangent. A point-Sun implementation fails where
 *    d theta_sun exceeds the resolution, and the point-Sun value is printed beside each result.
 * B. Step wall higher than the search ceiling h_max: h* must be +inf (bit pattern 0x7F800000),
 *    not h_max.
 * C. Cylindrical pit, four elevations by four azimuths. A step wall does not depend on azimuth,
 *    so an implementation that ignores the Sun's azimuth passes A and fails C. A pit deeper than
 *    h_max must also give +inf.
 * D. Clear sky: no occluder, every facet exactly 0.0f at every elevation.
 * In A and C each value must lie within half the final search bracket of the closed form
 * (plus 1 mm).
 * Controls: the pass must stop with an error for no ray caster, no scene origin offset, a tnear
 * too coarse for the search, an unreported tnear, a point Sun (solar_radius_km = 0), output
 * epochs beyond total_time_steps, a caster that returns a short result, and a facet at the body
 * center. It must accept one step of chunk lookahead (total_time_steps = equilibration +
 * output + 1).
 *
 * Writes frames under output/shadow_depth/unit. Pass: exit 0. The exit code is the number of
 * failures.
 */

#include "../fileio/frame_naming.h"
#include "../illumination/shadow_depth_pass.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace ptm::shadowdepth;

namespace {

using V3 = std::array<double, 3>;

constexpr double kPi = 3.14159265358979323846;
// Solar radius and 1 AU [km]. The test passes this solar radius to the pass and places the
// Sun at 1 AU, so theta_sun follows from the same two numbers here and in the pass. The engine
// passes constants::SUN_RADIUS, 695,700 km.
constexpr double kSunRadiusKm = 696000.0;
constexpr double kAuKm        = 149597870.7;
// Lunar radius [m]. The patch sits this far from the body center, so the radial direction the
// pass takes as vertical is defined at every facet.
constexpr double kBodyRadiusM = 1737400.0;

V3 sub(const V3& a, const V3& b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
double dot(const V3& a, const V3& b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
V3 cross(const V3& a, const V3& b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
double len(const V3& a) { return std::sqrt(dot(a, a)); }
V3 unit(const V3& a) { const double l = len(a); return {a[0]/l, a[1]/l, a[2]/l}; }

/// Triangle in mesh coordinates [m].
struct Tri { V3 a, b, c; };

/// Mesh coordinates of the local point (u, e, n) [m]: u up (the body radial, since the patch
/// sits at x = R on the +X axis), e east (+Y), n north (+Z). Within 20 m of the origin the
/// radial tilts by at most 1.2e-5 rad, which moves a ceiling by under 0.5 mm, well below the
/// resolution. The pass takes this curvature into account, and the closed forms do not.
V3 world(double u, double e, double n) { return {kBodyRadiusM + u, e, n}; }

/// Horizontal quad at height u spanning [e0,e1] x [n0,n1] [m].
void addQuad(std::vector<Tri>& T, double u, double e0, double e1,
             double n0, double n1) {
    T.push_back({world(u, e0, n0), world(u, e1, n0), world(u, e1, n1)});
    T.push_back({world(u, e0, n0), world(u, e1, n1), world(u, e0, n1)});
}

/// Vertical quad in the plane e = e_const, spanning [u0,u1] x [n0,n1] [m].
void addWallE(std::vector<Tri>& T, double e_const, double u0, double u1,
              double n0, double n1) {
    T.push_back({world(u0, e_const, n0), world(u1, e_const, n0), world(u1, e_const, n1)});
    T.push_back({world(u0, e_const, n0), world(u1, e_const, n1), world(u0, e_const, n1)});
}

/// Step wall: the high side (u = Z) at e < 0, the low side (u = 0) at e > 0, and the riser,
/// the vertical wall at e = 0 from u = 0 to Z, all spanning +/-half in n [m]. With the Sun
/// toward -e, a facet at e = d on the low side is shadowed by the top of the riser at
/// downrange distance d.
std::vector<Tri> stepWall(double Z, double half) {
    std::vector<Tri> T;
    addQuad (T, Z, -half, 0.0, -half, half);       // high plateau
    addQuad (T, 0.0, 0.0, half, -half, half);      // low plain
    addWallE(T, 0.0, 0.0, Z, -half, half);         // the riser
    return T;
}

/// Cylindrical pit of radius R and depth D [m] in the plane u = 0, as a polygon of nseg sides:
/// the floor is a disk at u = -D, the wall the cylinder e^2 + n^2 = R^2 from u = -D to 0, and
/// the exterior an annulus at u = 0 out to radius half.
std::vector<Tri> cylindricalPit(double R, double D, double half, int nseg = 256) {
    std::vector<Tri> T;
    const V3 floor_c = world(-D, 0.0, 0.0);
    for (int k = 0; k < nseg; ++k) {
        const double a0 = 2.0*kPi*k/nseg, a1 = 2.0*kPi*(k+1)/nseg;
        const double e0 = R*std::cos(a0), n0 = R*std::sin(a0);
        const double e1 = R*std::cos(a1), n1 = R*std::sin(a1);
        // floor fan
        T.push_back({floor_c, world(-D, e0, n0), world(-D, e1, n1)});
        // cylinder wall
        T.push_back({world(-D, e0, n0), world(0.0, e0, n0), world(0.0, e1, n1)});
        T.push_back({world(-D, e0, n0), world(0.0, e1, n1), world(-D, e1, n1)});
        // exterior annulus out to `half`
        const double E0 = half*std::cos(a0), N0 = half*std::sin(a0);
        const double E1 = half*std::cos(a1), N1 = half*std::sin(a1);
        T.push_back({world(0.0, e0, n0), world(0.0, E0, N0), world(0.0, E1, N1)});
        T.push_back({world(0.0, e0, n0), world(0.0, E1, N1), world(0.0, e1, n1)});
    }
    return T;
}

/// Brute-force Moller-Trumbore occlusion caster. As in the engine's batched path, a hit
/// closer than tnear [m] is not a hit, so the control on tnear tests the pass.
///
/// The barycentric tests carry a small epsilon. With strict bounds, two triangles that share
/// an edge can both reject a ray that passes exactly through the edge or a vertex, and the
/// ray escapes through a gap the geometry does not have (seen on the vertices of the pit
/// wall). Embree's default intersector is watertight along shared edges, though not
/// guaranteed to be at shared vertices (Woop et al., 2013), so the engine's ray path is less
/// exposed to such gaps than a strict caster. With the epsilon such a ray hits both triangles,
/// which gives the same occlusion answer.
struct Caster {
    static constexpr double kEdgeEps = 1e-9;

    std::vector<Tri> tris;
    double tnear = 0.01;
    mutable uint64_t rays = 0;

    bool hit(const V3& o, const V3& d) const {
        for (const Tri& t : tris) {
            const V3 e1 = sub(t.b, t.a), e2 = sub(t.c, t.a);
            const V3 p = cross(d, e2);
            const double det = dot(e1, p);
            if (std::fabs(det) < 1e-12) continue;
            const double inv = 1.0 / det;
            const V3 s = sub(o, t.a);
            const double u = dot(s, p) * inv;
            if (u < -kEdgeEps || u > 1.0 + kEdgeEps) continue;
            const V3 q = cross(s, e1);
            const double v = dot(d, q) * inv;
            if (v < -kEdgeEps || u + v > 1.0 + kEdgeEps) continue;
            const double tt = dot(e2, q) * inv;
            if (tt > tnear) return true;
        }
        return false;
    }
    void batch(const std::vector<V3>& o, const std::vector<V3>& d,
               std::vector<uint8_t>& blocked) const {
        blocked.assign(o.size(), 0);
        rays += o.size();
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < static_cast<long long>(o.size()); ++i)
            blocked[static_cast<size_t>(i)] = hit(o[static_cast<size_t>(i)],
                                                  d[static_cast<size_t>(i)]) ? 1 : 0;
    }
};

/// Sun position [km] at 1 AU from the patch origin, at elevation elev_deg above the local
/// horizontal (the (e, n) plane) and azimuth az_deg from east toward north [deg].
V3 sunPositionKm(double elev_deg, double az_deg) {
    const double el = elev_deg * kPi / 180.0;
    const double az = az_deg * kPi / 180.0;
    const V3 dir = {std::sin(el), std::cos(el)*std::cos(az), std::cos(el)*std::sin(az)};
    // The patch origin [km] plus 1 AU along dir
    return {kBodyRadiusM*1e-3 + kAuKm*dir[0], kAuKm*dir[1], kAuKm*dir[2]};
}

/// theta_sun [rad] as the pass computes it, asin(R_sun / |sun - probe|). The probe is within
/// tens of meters of the patch origin, so the distance is 1 AU to about 12 digits.
double thetaSun() { return std::asin(kSunRadiusKm / kAuKm); }

/// Inputs of one pass run: facets, one output epoch, Sun positions and the caster.
/// Search: h_max 5 m, 16 march steps, 4 bisection rounds, 128 disk samples.
struct Harness {
    std::vector<V3> centers, normals;
    std::vector<double> times{0.0};
    std::vector<std::string> tstr{"2028-08-03T22:21:00.000"};
    std::vector<V3> sun;
    Caster caster;

    PassInputs inputs(const std::string& out) {
        PassInputs in;
        in.face_centers = &centers;
        in.face_normals = &normals;
        in.n_faces = centers.size();
        in.times = &times;
        in.time_strings = &tstr;
        in.equilibration_steps = 0;
        in.total_time_steps = static_cast<int>(times.size());
        in.sun_positions = &sun;
        in.mesh_to_km = 1.0e-3;            // the synthetic mesh is in meters
        in.solar_radius_km = kSunRadiusKm;
        in.solar_disk_samples = 128;
        in.h_max_m = 5.0;
        in.march_steps = 16;
        in.bisect_rounds = 4;
        in.surface_offset_m = 0.0;         // the caster has its own tnear
        in.scene_has_offset = true;
        in.resolved_tnear_m = caster.tnear;
        Caster* c = &caster;
        in.occluded_batch = [c](const std::vector<V3>& o, const std::vector<V3>& d,
                                std::vector<uint8_t>& b) { c->batch(o, d, b); };
        in.output_dir = out;
        in.write_frames = true;
        in.monotonicity_faces = 0;
        in.monotonicity_epochs = 0;
        return in;
    }
};

/// Read a frame written by the pass: a uint32 facet count, then float32 values [m].
bool readFrame(const std::string& path, std::vector<float>& v) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0;
    f.read(reinterpret_cast<char*>(&n), sizeof(uint32_t));
    v.resize(n);
    f.read(reinterpret_cast<char*>(v.data()),
           static_cast<std::streamsize>(n * sizeof(float)));
    return static_cast<bool>(f);
}

int g_fails = 0;

/// Check |got - want| <= tol and count a failure.
void checkNear(const char* what, double got, double want, double tol) {
    const double d = std::fabs(got - want);
    const bool ok = (d <= tol);
    std::printf("  %-52s got %9.4f  want %9.4f  |d| %8.2e  tol %7.4f  %s\n",
                what, got, want, d, tol, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fails;
}

/// Check a condition and count a failure.
void checkTrue(const char* what, bool ok) {
    std::printf("  %-52s %s\n", what, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fails;
}

/// Check that the pass returned without running, and print its error message.
void checkRefused(const char* what, bool ran, const std::string& err) {
    std::printf("  %-52s %s\n", what, ran ? "FAIL (accepted!)" : "PASS (refused)");
    if (ran) ++g_fails; else std::printf("      reason: %.150s\n", err.c_str());
}

const double kBracket = 5.0 / (16.0 * 16.0);   // h_max / (march 2^bisect) = 0.0195 m

}  // namespace

int main() {
    std::printf("\n=== shadow depth: falsifier on synthetic geometry with closed-form "
                "umbral ceilings ===\n");
    const double th = thetaSun();
    std::printf("solar angular radius theta_sun = %.6f deg (%.6e rad) from "
                "asin(%.0f km / %.4f km)\n", th*180.0/kPi, th, kSunRadiusKm, kAuKm);
    const std::string base = "output/shadow_depth/unit";

    // A: step wall
    {
        std::printf("\n--- ARM A: step wall, h* = max(0, Z - d*tan(eps + theta_sun)) ---\n");
        const double Z = 4.0, half = 60.0;
        const double elevs[] = {2.0, 6.0, 15.0, 45.0};
        const double dists[] = {0.5, 1.0, 2.0, 5.0, 10.0, 20.0};
        for (double eps_deg : elevs) {
            Harness H;
            H.caster.tnear = 0.001;
            H.caster.tris = stepWall(Z, half);
            for (double d : dists) {
                H.centers.push_back(world(0.0, d, 0.0));
                H.normals.push_back(unit(world(0.0, d, 0.0)));   // the plain is level
            }
            // Sun toward -e (azimuth 180 deg), so the riser at e = 0 shadows the
            // low plain at e > 0
            H.sun.assign(1, sunPositionKm(eps_deg, 180.0));
            char dir[160];
            std::snprintf(dir, sizeof(dir), "%s/armA_e%02.0f", base.c_str(), eps_deg);
            auto in = H.inputs(dir);
            std::string err;
            if (!runShadowDepthPass(in, err)) {
                std::printf("  FAIL: %s\n", err.c_str()); ++g_fails; continue;
            }
            std::vector<float> v;
            if (!readFrame(ptm::resolveFrameFile(std::string(dir) + "/shadow_depth", "shadow_depth", 0), v)) {
                std::printf("  FAIL: no frame written\n"); ++g_fails; continue;
            }
            const double eps = eps_deg * kPi / 180.0;
            std::printf("  eps = %5.1f deg\n", eps_deg);
            for (size_t i = 0; i < v.size(); ++i) {
                const double d = dists[i];
                const double want  = std::max(0.0, Z - d*std::tan(eps + th));
                const double point = std::max(0.0, Z - d*std::tan(eps));   // the point-Sun form
                char lbl[80];
                std::snprintf(lbl, sizeof(lbl), "d = %5.1f m  (point-sun form: %.4f)",
                              d, point);
                checkNear(lbl, v[i], want, 0.5*kBracket + 1e-3);
            }
        }
        // At the largest distance the umbral and point-Sun forms differ by more
        // than twice the bracket, so a point-Sun implementation cannot pass A
        const double eps = 45.0 * kPi / 180.0;
        const double gap = 20.0 * (std::tan(eps + th) - std::tan(eps));
        std::printf("  DISCRIMINATION: at d = 20 m, eps = 45 deg the umbral and point-sun\n"
                    "  ceilings differ by %.4f m = %.1f x the %.4f m bracket.\n",
                    gap, gap / kBracket, kBracket);
        checkTrue("arm A discriminates a point-sun implementation", gap > 2.0 * kBracket);
    }

    // B: step wall above the search ceiling
    {
        std::printf("\n--- ARM B: Z above the search ceiling -> SENTINEL, not a clamp ---\n");
        const double Z = 12.0, half = 60.0;      // 12 m step, h_max is 5 m
        Harness H;
        H.caster.tnear = 0.001;
        H.caster.tris = stepWall(Z, half);
        // d = 0.5 m: h* = 12 - 0.5*tan(6.27 deg) = 11.945 m, far above h_max.
        H.centers.push_back(world(0.0, 0.5, 0.0));
        H.normals.push_back(unit(world(0.0, 0.5, 0.0)));
        H.sun.assign(1, sunPositionKm(6.0, 180.0));
        const std::string dir = base + "/armB";
        auto in = H.inputs(dir);
        std::string err;
        if (!runShadowDepthPass(in, err)) { std::printf("  FAIL: %s\n", err.c_str()); ++g_fails; }
        else {
            std::vector<float> v;
            readFrame(ptm::resolveFrameFile(dir + "/shadow_depth", "shadow_depth", 0), v);
            checkTrue("Z >> h_max reports +inf (not h_max, not a number)",
                      v.size() == 1 && std::isinf(v[0]) && v[0] > 0.0f);
            // The exact bit pattern, since readers of the frames test for it
            uint32_t bits = 0; std::memcpy(&bits, &v[0], 4);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "sentinel bit pattern is 0x7F800000 (got 0x%08X)", bits);
            checkTrue(lbl, bits == 0x7F800000u);
        }
    }

    // C: cylindrical pit
    {
        std::printf("\n--- ARM C: cylindrical pit, h* = max(0, D - s*tan(eps + theta_sun)) ---\n");
        const double R = 8.0, D = 3.0, half = 60.0;
        const double elevs[] = {2.0, 6.0, 15.0, 45.0};
        const double azis[]  = {0.0, 90.0, 200.0, 315.0};
        for (double eps_deg : elevs) {
            for (double az_deg : azis) {
                Harness H;
                H.caster.tnear = 0.001;
                H.caster.tris = cylindricalPit(R, D, half);
                // Floor facets displaced away from the Sun's azimuth, so the
                // shadowing rim is the sunward one
                const double az = az_deg * kPi / 180.0;
                const V3 to_sun_h = {0.0, std::cos(az), std::sin(az)};
                const double offs[] = {0.0, 2.0, 4.0, 6.0};
                std::vector<double> s_list;
                for (double off : offs) {
                    // Facet at -off along the Sun's azimuth, so the sunward rim is
                    // s = R + off away along it
                    H.centers.push_back(world(-D, -off*to_sun_h[1], -off*to_sun_h[2]));
                    H.normals.push_back(unit(world(-D, -off*to_sun_h[1], -off*to_sun_h[2])));
                    s_list.push_back(R + off);
                }
                H.sun.assign(1, sunPositionKm(eps_deg, az_deg));
                char dir[200];
                std::snprintf(dir, sizeof(dir), "%s/armC_e%02.0f_a%03.0f",
                              base.c_str(), eps_deg, az_deg);
                auto in = H.inputs(dir);
                std::string err;
                if (!runShadowDepthPass(in, err)) {
                    std::printf("  FAIL: %s\n", err.c_str()); ++g_fails; continue;
                }
                std::vector<float> v;
                readFrame(ptm::resolveFrameFile(std::string(dir) + "/shadow_depth", "shadow_depth", 0), v);
                const double eps = eps_deg * kPi / 180.0;
                for (size_t i = 0; i < v.size(); ++i) {
                    const double s = s_list[i];
                    const double want = std::max(0.0, D - s*std::tan(eps + th));
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "eps %4.1f  az %5.1f  s = %4.1f m",
                                  eps_deg, az_deg, s);
                    checkNear(lbl, v[i], want, 0.5*kBracket + 1e-3);
                }
            }
        }
    }

    // C, deep pit
    {
        std::printf("\n--- ARM C-deep: pit deeper than the search ceiling -> SENTINEL ---\n");
        const double R = 8.0, D = 9.0, half = 60.0;
        Harness H;
        H.caster.tnear = 0.001;
        H.caster.tris = cylindricalPit(R, D, half);
        H.centers.push_back(world(-D, 0.0, 0.0));
        H.normals.push_back(unit(world(-D, 0.0, 0.0)));
        H.sun.assign(1, sunPositionKm(2.0, 45.0));
        const std::string dir = base + "/armCdeep";
        auto in = H.inputs(dir);
        std::string err;
        if (!runShadowDepthPass(in, err)) { std::printf("  FAIL: %s\n", err.c_str()); ++g_fails; }
        else {
            std::vector<float> v;
            readFrame(ptm::resolveFrameFile(dir + "/shadow_depth", "shadow_depth", 0), v);
            checkTrue("deep pit floor reports the +inf sentinel",
                      v.size() == 1 && std::isinf(v[0]));
        }
    }

    // D: clear sky
    {
        std::printf("\n--- ARM D: clear sky -> exactly 0.0f (the surface offset is not a "
                    "ceiling) ---\n");
        for (double eps_deg : {2.0, 6.0, 15.0, 45.0}) {
            Harness H;
            H.caster.tnear = 0.001;
            H.caster.tris.clear();                     // no occluder
            for (double d : {0.5, 5.0, 20.0}) {
                H.centers.push_back(world(0.0, d, 0.0));
                H.normals.push_back(unit(world(0.0, d, 0.0)));
            }
            H.sun.assign(1, sunPositionKm(eps_deg, 180.0));
            char dir[160];
            std::snprintf(dir, sizeof(dir), "%s/armD_e%02.0f", base.c_str(), eps_deg);
            auto in = H.inputs(dir);
            std::string err;
            if (!runShadowDepthPass(in, err)) { std::printf("  FAIL: %s\n", err.c_str()); ++g_fails; continue; }
            std::vector<float> v;
            readFrame(ptm::resolveFrameFile(std::string(dir) + "/shadow_depth", "shadow_depth", 0), v);
            bool all_zero = !v.empty();
            for (float x : v) all_zero = all_zero && (x == 0.0f);
            char lbl[80];
            std::snprintf(lbl, sizeof(lbl), "eps = %4.1f deg: every face exactly 0.0f", eps_deg);
            checkTrue(lbl, all_zero);
        }
    }

    // Controls: inputs the pass must reject, and one it must accept
    std::printf("\n--- NEGATIVE CONTROLS (each MUST be refused) ---\n");
    {
        Harness H;
        H.caster.tris = stepWall(4.0, 60.0);
        H.centers.push_back(world(0.0, 1.0, 0.0));
        H.normals.push_back(unit(world(0.0, 1.0, 0.0)));
        H.sun.assign(1, sunPositionKm(6.0, 180.0));
        {
            auto in = H.inputs(base + "/negA"); in.occluded_batch = nullptr;
            std::string e; checkRefused("no batched ray caster", runShadowDepthPass(in, e), e);
        }
        {
            auto in = H.inputs(base + "/negB"); in.scene_has_offset = false;
            std::string e; checkRefused("scene origin offset NOT applied (the tnear trap)",
                                        runShadowDepthPass(in, e), e);
        }
        {
            auto in = H.inputs(base + "/negC"); in.resolved_tnear_m = 1.74;  // 1e-6 R, unshifted scene
            std::string e; checkRefused("tnear 1.74 m against a 5 m search",
                                        runShadowDepthPass(in, e), e);
        }
        {
            auto in = H.inputs(base + "/negD"); in.resolved_tnear_m = -1.0;
            std::string e; checkRefused("caller did not report the resolved tnear",
                                        runShadowDepthPass(in, e), e);
        }
        {
            auto in = H.inputs(base + "/negE"); in.solar_radius_km = 0.0;
            std::string e; checkRefused("point sun (solar_radius_km = 0)",
                                        runShadowDepthPass(in, e), e);
        }
        {
            // 0 equilibration + 1 output step > 0 total: the output epochs would
            // index past the end of the ephemeris
            auto in = H.inputs(base + "/negF"); in.total_time_steps = 0;
            std::string e; checkRefused("output epochs exceed total_time_steps",
                                        runShadowDepthPass(in, e), e);
        }
        {
            // Accepted: a chunked run integrates one step past its output window
            // (thermal.checkpoint_lookahead_steps: 1), so total = eq + output + 1.
            // A test for equality would reject every chunked window.
            auto in = H.inputs(base + "/posF");
            in.total_time_steps = 2;               // eq 0 + 1 output + 1 lookahead
            H.sun.push_back(H.sun.front());        // ephemeris covers the extra step
            std::string e;
            const bool ran = runShadowDepthPass(in, e);
            std::printf("  %-52s %s\n", "chunk checkpoint lookahead is ACCEPTED",
                        ran ? "PASS" : "FAIL (refused)");
            if (!ran) { ++g_fails; std::printf("      reason: %.150s\n", e.c_str()); }
            H.sun.pop_back();
        }
        {
            auto in = H.inputs(base + "/negG");
            in.occluded_batch = [](const std::vector<V3>&, const std::vector<V3>&,
                                   std::vector<uint8_t>& b) { b.assign(1, 1); };
            std::string e; checkRefused("caster returns a SHORT result vector",
                                        runShadowDepthPass(in, e), e);
        }
        {
            auto in = H.inputs(base + "/negH");
            std::vector<V3> bad_centers{{0.0, 0.0, 0.0}};   // exactly at the body center
            std::vector<V3> bad_normals{{1.0, 0.0, 0.0}};
            in.face_centers = &bad_centers; in.face_normals = &bad_normals; in.n_faces = 1;
            std::string e; checkRefused("face centroid at the body center (no radial)",
                                        runShadowDepthPass(in, e), e);
        }
    }

    std::printf("\n==== test_shadow_depth: %d failure(s) ====\n\n", g_fails);
    return g_fails;
}
