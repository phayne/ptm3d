/**
 * @file test_eclipse_subset_face_ids.cpp
 * @brief Test that facets in eclipse are computed with their own facet ids on the legacy disk path.
 *
 * Under illumination.solar_disk_scheme = chord or reference, facets whose solar disk the primary
 * overlaps (an eclipse) are passed by facet id to the legacy sampler,
 * calculateDirectSolarBatchLegacy. The id is the source triangle for self-skip and rise epsilon and
 * the seed of the sample rotation, so a position in a compacted copy in its place would let a
 * facet's shadow ray hit its own triangle.
 *
 * Geometry, in meters, on a Moon-sized sphere (R = 1737.4 km), an open patch at the north pole
 * with local up near +z. First in the facet list are 400 small facets tilted 60 deg away from the
 * Sun, so the whole solar disk is below their plane and they are culled before the eclipse test.
 * The eclipse facets are then a proper subset whose list positions differ from their ids. Next is
 * a wall 30 m high facing away from the Sun, which shadows part of the plateau. Last is a
 * 600 m x 600 m plateau of 7200 facets. The Sun is 10 deg above the horizon toward +y. Earth, at
 * 384,400 km with an angular radius of about 0.95 deg, is on the same azimuth at elevation
 * 10 deg + sep: t0 sep = 40 deg (no eclipse, control), t1 sep = 1.0 deg (partial eclipse),
 * t2 sep = 0.8 deg (deeper partial eclipse).
 *
 * Checks, for each shadow-ray configuration (offset origin, rise epsilon with the edge floor,
 * rise epsilon with PTM_ILLUM_RISE_HABS=0, topological self-skip):
 * A. On eclipse frames the chord-scheme run gives every facet the same direct flux, bit for bit,
 *    as the legacy-scheme run, and the plateau is partly lit. On the control frame the wall
 *    shadows part of the plateau and the rest is lit.
 * B. The legacy sampler on a subset of facet ids (every third, a random 20%, reversed, a single
 *    facet) returns the full call's value for every facet in the subset, bit for bit, and leaves
 *    the others unchanged, on every frame.
 * C. The sampler throws std::invalid_argument for compacted arrays (a 100-facet subset copy with
 *    ids 0..99), whose size differs from the scene's facet count.
 * B and C report SKIP if the public face-id interface is absent. No SPICE kernels and no GPU:
 * positions come from a file written here and removed on exit. Pass: exit 0.
 */
#include "illumination/illumination_model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <unistd.h>

using ptm::IlluminationModel;

namespace {

using V3 = std::array<double, 3>;
using F3 = std::array<int, 3>;

constexpr double kR      = 1737400.0;      // body radius (m)
constexpr double kAU_km  = 1.495978707e8;
constexpr double kEarthD = 384400.0;       // km
constexpr double kDeg    = M_PI / 180.0;
constexpr double kSunEl  = 10.0;           // deg
const std::vector<double> kSepDeg = {40.0, 1.0, 0.8};

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

/// Height of the sphere surface above (x, y) [m]
double zOn(double x, double y) { return std::sqrt(kR * kR - x * x - y * y); }

/// Back facets, then the wall, then the plateau, each triangle with its own vertices except on
/// the plateau grid.
void buildMesh(std::vector<V3>& V, std::vector<F3>& F) {
    auto tri = [&](const V3& a, const V3& b, const V3& c) {
        const int b0 = static_cast<int>(V.size());
        V.push_back(a); V.push_back(b); V.push_back(c);
        F.push_back({b0, b0 + 1, b0 + 2});
    };
    // Back facets: 400 small facets at y = -600 m, behind the plateau and never between it and
    // the Sun, with normals tilted 60 deg from up toward -y. The Sun is then 140 deg from the
    // normal, so the whole disk is below the facet plane.
    for (int k = 0; k < 400; ++k) {
        const double x = -390.0 + 2.0 * k, y = -600.0, z = zOn(x, y) + 2.0;
        const double t = 60.0 * kDeg;
        const V3 u = {1.0, 0.0, 0.0}, v = {0.0, std::cos(t), std::sin(t)};   // n = u x v ~ (0,-sin t, cos t)
        auto P = [&](double a, double b) { return V3{x + a * u[0] + b * v[0], y + a * u[1] + b * v[1], z + a * u[2] + b * v[2]}; };
        tri(P(-0.8, -0.8), P(0.8, -0.8), P(0.0, 0.8));
    }
    // Wall: x in [-300, 0], at y = +150, 30 m high, two triangles facing -y (away from the Sun).
    {
        const double y = 150.0, x0 = -300.0, x1 = 0.0;
        const V3 a = {x0, y, zOn(x0, y) - 1.0}, b = {x1, y, zOn(x1, y) - 1.0};
        const V3 c = {x1, y, zOn(x1, y) + 30.0}, d = {x0, y, zOn(x0, y) + 30.0};
        tri(a, b, c);   // (b - a) x (c - a) ~ -y
        tri(a, c, d);
    }
    // Plateau: 60 x 60 cells of 10 m on the sphere.
    const int n = 60;
    const double h = 10.0, o = -300.0;
    const int base = static_cast<int>(V.size());
    for (int j = 0; j <= n; ++j)
        for (int i = 0; i <= n; ++i) V.push_back({o + i * h, o + j * h, zOn(o + i * h, o + j * h)});
    auto id = [&](int i, int j) { return base + j * (n + 1) + i; };
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            F.push_back({id(i, j), id(i + 1, j), id(i + 1, j + 1)});
            F.push_back({id(i, j), id(i + 1, j + 1), id(i, j + 1)});
        }
}

/// Write the Sun and Earth positions of the three frames, body-fixed [km], to a CSV file named
/// with the process id, and return its path.
std::string writePositions() {
    const V3 site_km = {0.0, 0.0, kR / 1000.0};
    const std::string path = "test_eclipse_subset_face_ids_positions_" +
                             std::to_string(static_cast<long>(getpid())) + ".csv";
    std::ofstream o(path);
    o << "# idx,et,sun_x,sun_y,sun_z,primary_x,primary_y,primary_z (km)\n";
    o.precision(17);
    const double se = kSunEl * kDeg;
    for (size_t t = 0; t < kSepDeg.size(); ++t) {
        const double ee = (kSunEl + kSepDeg[t]) * kDeg;
        const V3 s = {0.0, kAU_km * std::cos(se), kAU_km * std::sin(se)};
        const V3 e = {site_km[0], site_km[1] + kEarthD * std::cos(ee), site_km[2] + kEarthD * std::sin(ee)};
        o << t << "," << 1.0e9 + 3600.0 * t << "," << s[0] << "," << s[1] << "," << s[2] << "," << e[0] << ","
          << e[1] << "," << e[2] << "\n";
    }
    return path;
}

/// One shadow-ray configuration: a label and the environment switches that select it.
struct EnvArm { const char* name; std::vector<std::pair<const char*, const char*>> env; };

/// Clear every shadow-ray switch, then set those of configuration a. IlluminationModel reads
/// them when it builds its scene.
void setArmEnv(const EnvArm& a) {
    for (const char* k : {"PTM_ILLUM_RISE_EPS", "PTM_ILLUM_RISE_HABS", "PTM_ILLUM_RISE_KEPS",
                          "PTM_ILLUM_TOPO_SELFSKIP", "PTM_ILLUM_RISE_EPS2"})
        unsetenv(k);
    for (const auto& kv : a.env) setenv(kv.first, kv.second, 1);
}

/// True if IlluminationModel has the public calculateDirectSolarBatchLegacy overload that takes
/// facet ids. Without it checks B and C report SKIP.
template <typename T, typename = void>
struct HasIdLegacy : std::false_type {};
template <typename T>
struct HasIdLegacy<T, std::void_t<decltype(std::declval<T&>().calculateDirectSolarBatchLegacy(
                          std::declval<const std::vector<V3>&>(), std::declval<const std::vector<V3>&>(),
                          std::declval<const std::vector<size_t>&>(), std::declval<const V3&>(),
                          std::declval<const V3&>(), std::declval<std::vector<double>&>(), 9))>>
    : std::true_type {};

struct Run {
    bool ok = false;
    std::vector<std::vector<double>> F;   // [t][face]
    int subset_mismatch = -1;             // check B: -1 = not run
    size_t subset_calls = 0;
    int compact_refused = -1;             // check C: 1 = a compacted call throws, 0 = accepted, -1 = not run
};

V3 centroid(const std::vector<V3>& V, const F3& f) {
    V3 c{};
    for (int k = 0; k < 3; ++k) c[k] = (V[f[0]][k] + V[f[1]][k] + V[f[2]][k]) / 3.0;
    return c;
}
V3 unitNormal(const std::vector<V3>& V, const F3& f) {
    const V3 a = V[f[0]], b = V[f[1]], c = V[f[2]];
    const V3 u = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    V3 n = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
    const double l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    for (auto& x : n) x /= l;
    return n;
}

/// Checks B and C on model m (built with the legacy scheme), with 9 disk samples.
template <typename M>
void subsetProperty(M& m, const std::vector<V3>& V, const std::vector<F3>& F, Run& r) {
    if constexpr (HasIdLegacy<M>::value) {
        const size_t n = F.size();
        std::vector<V3> fc(n), fn(n);
        for (size_t f = 0; f < n; ++f) { fc[f] = centroid(V, F[f]); fn[f] = unitNormal(V, F[f]); }
        std::vector<size_t> all(n);
        for (size_t f = 0; f < n; ++f) all[f] = f;
        std::vector<std::vector<size_t>> subsets;
        { std::vector<size_t> s; for (size_t f = 0; f < n; f += 3) s.push_back(f); subsets.push_back(s); }
        { std::mt19937 g(12345); std::vector<size_t> s; for (size_t f = 0; f < n; ++f) if (g() % 5 == 0) s.push_back(f); subsets.push_back(s); }
        { std::vector<size_t> s(all.rbegin(), all.rend()); subsets.push_back(s); }
        subsets.push_back({n - 1});
        // C: compacted arrays with ids 0..m-1 must throw
        {
            std::vector<V3> cfc(fc.begin(), fc.begin() + 100), cfn(fn.begin(), fn.begin() + 100);
            std::vector<size_t> cid(100);
            for (size_t f = 0; f < 100; ++f) cid[f] = f;
            std::vector<double> out;
            try {
                m.calculateDirectSolarBatchLegacy(cfc, cfn, cid, V3{0.0, 1.0e8, 1.0e7}, V3{0.0, 3.8e5, 0.0}, out, 9);
                r.compact_refused = 0;
            } catch (const std::invalid_argument&) {
                r.compact_refused = 1;
            }
        }
        const V3 site_km = {0.0, 0.0, kR / 1000.0};
        r.subset_mismatch = 0;
        for (size_t t = 0; t < kSepDeg.size(); ++t) {
            const double se = kSunEl * kDeg, ee = (kSunEl + kSepDeg[t]) * kDeg;
            const V3 s = {0.0, kAU_km * std::cos(se), kAU_km * std::sin(se)};
            const V3 e = {site_km[0], site_km[1] + kEarthD * std::cos(ee), site_km[2] + kEarthD * std::sin(ee)};
            std::vector<double> full(n, 0.0);
            m.calculateDirectSolarBatchLegacy(fc, fn, all, s, e, full, 9);
            for (const auto& sub : subsets) {
                std::vector<double> out(n, -1.0);   // sentinel: faces outside the subset must stay untouched
                m.calculateDirectSolarBatchLegacy(fc, fn, sub, s, e, out, 9);
                ++r.subset_calls;
                std::vector<uint8_t> in(n, 0);
                for (size_t f : sub) in[f] = 1;
                for (size_t f = 0; f < n; ++f)
                    if (in[f] ? (out[f] != full[f]) : (out[f] != -1.0)) ++r.subset_mismatch;
            }
        }
    } else {
        (void)m; (void)V; (void)F; (void)r;
    }
}

/// Run the illumination model for all frames with one shadow-ray configuration and one solar
/// disk scheme, and return the direct flux per frame and facet [W m^-2].
Run runArm(const EnvArm& arm, const char* scheme, const std::string& pos, const std::vector<V3>& V,
           const std::vector<F3>& F, bool property) {
    setArmEnv(arm);
    IlluminationModel m(false);
    m.setShowProgress(false);
    m.setPrimaryBody("EARTH");
    Run r;
    if (!m.setSolarDiskScheme(scheme)) return r;
    m.setTimeSteps(static_cast<int>(kSepDeg.size()));
    if (!m.loadPositionsFromFile(pos)) return r;
    if (!m.calculateIlluminationOptimized(V, F, "", 1.0)) return r;
    r.ok = true;
    r.F.assign(kSepDeg.size(), std::vector<double>(F.size(), 0.0));
    for (size_t t = 0; t < kSepDeg.size(); ++t)
        for (size_t f = 0; f < F.size(); ++f) r.F[t][f] = m.getDirectSolarValue(f, t);
    if (property) subsetProperty(m, V, F, r);
    return r;
}

}  // namespace

int main() {
    std::vector<V3> V;
    std::vector<F3> F;
    buildMesh(V, F);
    const size_t plateau0 = 402;   // 400 back faces + 2 wall faces precede the plateau
    const std::string pos = writePositions();
    std::printf("test_eclipse_subset_face_ids: %zu faces (open patch; %zu plateau), Sun el %.0f deg, "
                "Earth-Sun separation 40 / 1.0 / 0.8 deg\n", F.size(), F.size() - plateau0, kSunEl);
    std::printf("  face-id interface present: %s\n", HasIdLegacy<IlluminationModel>::value ? "yes" : "NO (pre-fix engine)");

    const std::vector<EnvArm> arms = {
        {"offset origin (default)", {}},
        {"rise-epsilon, edge floor", {{"PTM_ILLUM_RISE_EPS", "1"}}},
        {"rise-epsilon, PTM_ILLUM_RISE_HABS=0", {{"PTM_ILLUM_RISE_EPS", "1"}, {"PTM_ILLUM_RISE_HABS", "0"}}},
        {"topological self-skip", {{"PTM_ILLUM_TOPO_SELFSKIP", "1"}}},
    };
    for (const auto& arm : arms) {
        std::printf("arm: %s\n", arm.name);
        const Run leg = runArm(arm, "legacy", pos, V, F, true);
        const Run chd = runArm(arm, "chord", pos, V, F, false);
        check(leg.ok && chd.ok, "legacy and chord runs completed");
        if (!(leg.ok && chd.ok)) continue;
        for (size_t t = 0; t < kSepDeg.size(); ++t) {
            size_t lit_l = 0, lit_c = 0, diff = 0;
            double e_l = 0.0, e_c = 0.0;
            for (size_t f = plateau0; f < F.size(); ++f) {
                lit_l += leg.F[t][f] > 0.0; lit_c += chd.F[t][f] > 0.0;
                e_l += leg.F[t][f]; e_c += chd.F[t][f];
            }
            for (size_t f = 0; f < F.size(); ++f) diff += (leg.F[t][f] != chd.F[t][f]);
            const double np = static_cast<double>(F.size() - plateau0);
            std::printf("    t%zu sep %4.1f deg: plateau lit legacy %.4f chord %.4f | mean F legacy %.3f chord %.3f "
                        "W/m^2 | faces differing %zu\n", t, kSepDeg[t], lit_l / np, lit_c / np, e_l / np, e_c / np, diff);
            if (t == 0) {
                check(lit_l > 0 && lit_l < F.size() - plateau0,
                      "t0 control: the wall shadows part of the plateau, the rest is lit");
            } else {
                check(e_l > 0.0, "t" + std::to_string(t) + ": eclipse frame is partial (legacy plateau flux > 0)");
                check(lit_c == lit_l, "t" + std::to_string(t) + ": eclipse frame, chord lit fraction == legacy");
                check(diff == 0, "t" + std::to_string(t) + ": eclipse frame, chord == legacy bit for bit on every face");
            }
        }
        if (leg.subset_mismatch < 0)
            std::printf("  [SKIP] B, C: subset property (pre-fix engine has no face-id interface)\n");
        else {
            check(leg.compact_refused == 1, "C: compacted face arrays (ids 0..m-1 of a subset copy) are refused");
            check(leg.subset_mismatch == 0,
                  "B: " + std::to_string(leg.subset_calls) + " subset calls == full call per face, bit for bit "
                  "(mismatches " + std::to_string(leg.subset_mismatch) + ")");
        }
    }
    std::remove(pos.c_str());
    std::printf("test_eclipse_subset_face_ids: %s (%d failure%s)\n", g_fail ? "FAILED" : "PASSED", g_fail,
                g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
