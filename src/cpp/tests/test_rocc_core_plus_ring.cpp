/**
 * @file test_rocc_core_plus_ring.cpp
 * @brief Test that the body sphere of an open mesh, radius R_occ, is the smallest facet-centroid
 *        radius over the core and the occluder ring together.
 *
 * Geometry, in meters, on a Moon-sized sphere (R = 1737.4 km) at the north pole. The core is a
 * 600 m plateau with its vertices on the sphere R + 2000 m, plus a test facet, a 20 m triangle
 * 5 m above that sphere beyond the +x edge of the plateau, tilted 10 deg toward +x (the
 * Sun's azimuth). The ring is a flat annulus on the sphere R, 2 km below the core, 2-20 km from
 * the pole. The Sun is toward +x at a depression d below the local horizontal, one frame each:
 * t0 d = -5 deg (Sun 5 deg up). Lit control.
 * t1 d = 0.5 deg. The ray's closest approach to the body center is 66 m below the facet, under
 *    the sphere of the core alone (about R + 2000 m) but 1.9 km above the ring. No modeled
 *    terrain blocks it, so with the ring R_occ is that of the ring, the facet is lit, and the
 *    flux ratio t1/t0 is sin(9.5 deg)/sin(15 deg) within 2%. Without the ring R_occ comes from
 *    the core and the facet stays dark.
 * t2 d = 3 deg. The closest approach is 380 m below R, about 91 km out, past the 20 km ring. Only
 *    the body sphere, which stands in for the body beyond the modeled terrain, blocks it, so the
 *    facet is dark with and without the ring.
 * Each case runs on the batch path (calculateIlluminationOptimized) and the single-facet path
 * (calculateIllumination), and checks R_occ and its source ("core" or "ring") where the getters
 * exist.
 *
 * Seam case: the same core with a ring flush with it (on the sphere R + 2000 m) starting 600 m
 * from the pole, which leaves a 300 m gap past the plateau edge. Ring vertices 10 km or more
 * out at azimuths 160-200 deg are 5 km lower, so min(core, ring) is far below the core. With the
 * Sun 2 deg below the horizontal the ray drops into the gap about 140 m out and then runs under the
 * ring without touching a triangle. Its closest approach, about R + 945 m, is above the lowered
 * sphere. The ray is underground, so the facet must be dark. The body sphere alone does not
 * block it. The shadow-only curtain hung from the ring's boundary edges does.
 *
 * No SPICE kernels and no GPU: positions come from files written in the working directory and
 * removed on exit. Pass: exit 0. Exit 1 on any failure.
 */
#include "illumination/illumination_model.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <unistd.h>

using ptm::IlluminationModel;

namespace {

using V3 = std::array<double, 3>;
using F3 = std::array<int, 3>;

constexpr double kR       = 1737400.0;     // body radius (m)
constexpr double kCoreUp  = 2000.0;        // plateau height above R (m)
constexpr double kAU_km   = 1.495978707e8;
constexpr double kDeg     = M_PI / 180.0;
constexpr double kTiltDeg = 10.0;          // test facet tilt toward +x

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

V3 onSphere(double x, double y, double r) {
    return {x, y, std::sqrt(r * r - x * x - y * y)};
}

/// Plateau grid on radius R + kCoreUp plus the tilted test facet. Returns the index of the
/// test facet in F.
int buildCore(std::vector<V3>& V, std::vector<F3>& F) {
    const double rc = kR + kCoreUp;
    const int n = 4;                 // 4 x 4 cells, 150 m each, x,y in [-300, 300]
    const double h = 150.0, x0 = -300.0;
    for (int j = 0; j <= n; ++j)
        for (int i = 0; i <= n; ++i)
            V.push_back(onSphere(x0 + i * h, x0 + j * h, rc));
    auto id = [&](int i, int j) { return j * (n + 1) + i; };
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            F.push_back({id(i, j), id(i + 1, j), id(i + 1, j + 1)});
            F.push_back({id(i, j), id(i + 1, j + 1), id(i, j + 1)});
        }
    // Test facet: a 20 m triangle centered at (330, 0), 5 m above the plateau
    // sphere, with normal (sin t, 0, cos t). The in-plane axes are
    // u = (cos t, 0, -sin t) and v = (0, 1, 0), counterclockwise about n.
    const double t = kTiltDeg * kDeg;
    const V3 c = {330.0, 0.0, std::sqrt(rc * rc - 330.0 * 330.0) + 5.0};
    const V3 u = {std::cos(t), 0.0, -std::sin(t)};
    const V3 v = {0.0, 1.0, 0.0};
    auto P = [&](double a, double b) {
        return V3{c[0] + a * u[0] + b * v[0], c[1] + a * u[1] + b * v[1],
                  c[2] + a * u[2] + b * v[2]};
    };
    const int b0 = static_cast<int>(V.size());
    V.push_back(P(-10.0, -10.0));
    V.push_back(P(10.0, 0.0));
    V.push_back(P(-10.0, 10.0));
    F.push_back({b0, b0 + 1, b0 + 2});
    return static_cast<int>(F.size()) - 1;
}

/// Annulus on the sphere rsph [m], 36 sectors, with vertex rings at the given distances from
/// the pole [m]. If pit_depth > 0, the vertices at azimuths 160-200 deg and 10 km or more out
/// are lowered by pit_depth [m], a distant basin that sets min(core, ring).
void buildRingAt(std::vector<V3>& V, std::vector<F3>& F, const std::vector<double>& radii,
                 double rsph, double pit_depth) {
    const int na = 36;
    for (double rr : radii)
        for (int k = 0; k < na; ++k) {
            const double a = 2.0 * M_PI * k / na;
            const bool pit = pit_depth > 0.0 && rr >= 10e3 && (k >= 16 && k <= 20);
            V.push_back(onSphere(rr * std::cos(a), rr * std::sin(a), rsph - (pit ? pit_depth : 0.0)));
        }
    auto id = [&](int ir, int k) { return ir * na + (k % na); };
    for (int ir = 0; ir + 1 < static_cast<int>(radii.size()); ++ir)
        for (int k = 0; k < na; ++k) {
            F.push_back({id(ir, k), id(ir + 1, k), id(ir + 1, k + 1)});
            F.push_back({id(ir, k), id(ir + 1, k + 1), id(ir, k + 1)});
        }
}

/// Flat annulus on radius R, 2-20 km from the pole (2 km below the core).
void buildRing(std::vector<V3>& V, std::vector<F3>& F) {
    buildRingAt(V, F, {2e3, 4e3, 7e3, 10e3, 14e3, 20e3}, kR, 0.0);
}

/// Annulus flush with the core sphere, 0.6-20 km (a 300 m gap past the plateau edge), with a
/// basin 5 km deep beyond 10 km.
void buildSeamRing(std::vector<V3>& V, std::vector<F3>& F) {
    buildRingAt(V, F, {600.0, 1e3, 2e3, 4e3, 7e3, 10e3, 14e3, 20e3}, kR + kCoreUp, 5000.0);
}

/// Smallest facet-centroid distance from the body center [m], the expected R_occ.
double minCentroidRadius(const std::vector<V3>& V, const std::vector<F3>& F) {
    double m = 1e300;
    for (const auto& f : F) {
        double c[3];
        for (int k = 0; k < 3; ++k) c[k] = (V[f[0]][k] + V[f[1]][k] + V[f[2]][k]) / 3.0;
        m = std::min(m, std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]));
    }
    return m;
}

// Sun directions: depression d below the horizontal toward +x.
const std::vector<double> kDepressionDeg = {-5.0, 0.5, 3.0};

// Seam case: t0 lit control (Sun 5 deg up), t1 the underground ray (2 deg down)
const std::vector<double> kSeamDepressionDeg = {-5.0, 2.0};

/// Write Sun positions for the given depressions [deg] to a CSV file and return its path.
std::string writePositions(const std::vector<double>& dep, const char* tag) {
    const std::string path = std::string("test_rocc_core_plus_ring_positions_") + tag + "_" +
                             std::to_string(static_cast<long>(getpid())) + ".csv";
    std::ofstream o(path);
    o << "# idx,et,sun_x,sun_y,sun_z,primary_x,primary_y,primary_z (km)\n";
    o.precision(17);
    for (size_t t = 0; t < dep.size(); ++t) {
        const double d = dep[t] * kDeg;
        // Primary placed off to +y, nowhere near any Sun line of sight.
        o << t << "," << 1.0e9 + 3600.0 * t << "," << kAU_km * std::cos(d) << ",0,"
          << -kAU_km * std::sin(d) << ",0,384400,0\n";
    }
    return path;
}

/// True if IlluminationModel has the R_occ getters. Without them the getter checks are
/// skipped and the flux checks still run.
template <typename T, typename = void>
struct HasRoccGetter : std::false_type {};
template <typename T>
struct HasRoccGetter<T, std::void_t<decltype(std::declval<const T&>().bodyOcclusionRadius()),
                                    decltype(std::declval<const T&>().bodyOcclusionRadiusSource())>>
    : std::true_type {};

/// Check R_occ [m] to 1e-6 m and its source against the expected values.
template <typename M>
void checkRoccGetter(const M& m, double expect, const char* expect_src, const std::string& arm) {
    if constexpr (HasRoccGetter<M>::value) {
        const double got = m.bodyOcclusionRadius();
        check(std::fabs(got - expect) < 1e-6,
              arm + ": R_occ = " + std::to_string(got) + " m, expected " + std::to_string(expect));
        check(m.bodyOcclusionRadiusSource() == expect_src,
              arm + ": R_occ source = '" + m.bodyOcclusionRadiusSource() + "', expected '" +
                  expect_src + "'");
    } else {
        std::printf("  [INFO] %s: no R_occ getter in this build (pre-fix engine)\n", arm.c_str());
    }
}

struct ArmResult { std::vector<double> flux; bool ok = false; };

/// Run the illumination model on the core, with or without the ring, on the batch or the
/// single-facet path, and return the test facet's direct flux per frame [W m^-2].
ArmResult runArm(bool with_ring, bool batch, const std::string& pos_file, size_t nt,
                 const std::vector<V3>& coreV, const std::vector<F3>& coreF, int test_face,
                 const std::vector<V3>& ringV, const std::vector<F3>& ringF,
                 double expect_rocc, const char* expect_src, const std::string& arm) {
    IlluminationModel m(false);
    m.setShowProgress(false);
    m.setIncludePrimaryReflection(false);
    m.setTimeSteps(static_cast<int>(nt));
    if (with_ring) m.setOccluderGeometry(ringV, ringF);
    ArmResult r;
    if (!m.loadPositionsFromFile(pos_file)) return r;
    const bool ok = batch ? m.calculateIlluminationOptimized(coreV, coreF, "", 1.0)
                          : m.calculateIllumination(coreV, coreF, "", 1.0);
    if (!ok) return r;
    r.ok = true;
    for (size_t t = 0; t < nt; ++t)
        r.flux.push_back(batch ? m.getDirectSolarValue(test_face, t)
                               : m.getIlluminationValue(test_face, t));
    checkRoccGetter(m, expect_rocc, expect_src, arm);
    return r;
}

}  // namespace

int main() {
    std::vector<V3> coreV, ringV;
    std::vector<F3> coreF, ringF;
    const int test_face = buildCore(coreV, coreF);
    buildRing(ringV, ringF);
    const double rmin_core = minCentroidRadius(coreV, coreF);
    const double rmin_ring = minCentroidRadius(ringV, ringF);
    std::printf("test_rocc_core_plus_ring: core %zu faces (min centroid r = R%+.2f m), "
                "ring %zu faces (min centroid r = R%+.2f m)\n",
                coreF.size(), rmin_core - kR, ringF.size(), rmin_ring - kR);

    const std::string pos = writePositions(kDepressionDeg, "base");
    // Expected flux ratio t1/t0 when lit: mu1/mu0 = sin(10-0.5)/sin(10+5).
    const double ratio_lit = std::sin((kTiltDeg - 0.5) * kDeg) / std::sin((kTiltDeg + 5.0) * kDeg);

    for (int batch = 1; batch >= 0; --batch) {
        const std::string path = batch ? "batch path" : "single-face path";
        for (int ring = 1; ring >= 0; --ring) {
            const std::string arm = path + (ring ? ", core + ring" : ", core only");
            std::printf("%s\n", arm.c_str());
            ArmResult r = runArm(ring, batch, pos, kDepressionDeg.size(), coreV, coreF, test_face, ringV, ringF,
                                 ring ? rmin_ring : rmin_core, ring ? "ring" : "core", arm);
            check(r.ok, arm + ": illumination ran");
            if (!r.ok) continue;
            std::printf("    flux t0 (Sun 5 deg up)   = %.4f W/m^2\n", r.flux[0]);
            std::printf("    flux t1 (0.5 deg down)   = %.4f W/m^2\n", r.flux[1]);
            std::printf("    flux t2 (3 deg down)     = %.4f W/m^2\n", r.flux[2]);
            check(r.flux[0] > 100.0, arm + ": t0 lit control is lit");
            if (ring) {
                const double ratio = r.flux[1] / r.flux[0];
                check(std::fabs(ratio / ratio_lit - 1.0) < 0.02,
                      arm + ": t1 clears all modeled terrain -> lit, flux ratio " +
                          std::to_string(ratio) + " vs mu ratio " + std::to_string(ratio_lit) +
                          " (PTM-780: pre-fix engine gives 0)");
            } else {
                check(r.flux[1] == 0.0,
                      arm + ": t1 without a ring stays dark (sphere from the core, unchanged)");
            }
            check(r.flux[2] == 0.0,
                  arm + ": t2 passes below R beyond the ring -> the sphere still culls it");
        }
    }
    std::remove(pos.c_str());

    // Seam case
    std::vector<V3> seamV;
    std::vector<F3> seamF;
    buildSeamRing(seamV, seamF);
    const double rmin_seam = std::min(rmin_core, minCentroidRadius(seamV, seamF));
    std::printf("seam case: flush ring %zu faces from 600 m (300 m gap past the 300 m plateau edge), "
                "min centroid r over core + ring = R%+.2f m\n", seamF.size(), rmin_seam - kR);
    const std::string pos_seam = writePositions(kSeamDepressionDeg, "seam");
    for (int batch = 1; batch >= 0; --batch) {
        const std::string arm = std::string(batch ? "batch path" : "single-face path") +
                                ", seam (flush ring + gap)";
        std::printf("%s\n", arm.c_str());
        ArmResult r = runArm(true, batch, pos_seam, kSeamDepressionDeg.size(), coreV, coreF,
                             test_face, seamV, seamF, rmin_seam, "ring", arm);
        check(r.ok, arm + ": illumination ran");
        if (!r.ok) continue;
        std::printf("    flux t0 (Sun 5 deg up)   = %.4f W/m^2\n", r.flux[0]);
        std::printf("    flux t1 (2 deg down)     = %.4f W/m^2\n", r.flux[1]);
        check(r.flux[0] > 100.0, arm + ": t0 lit control is lit");
        check(r.flux[1] == 0.0,
              arm + ": t1 dips into the seam gap and runs under the ring -> dark "
                    "(R_occ fix without the seam curtain lights it)");
    }
    std::remove(pos_seam.c_str());

    std::printf("test_rocc_core_plus_ring: %s (%d failure%s)\n", g_fail ? "FAILED" : "PASSED",
                g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
