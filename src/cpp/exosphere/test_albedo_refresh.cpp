/**
 * @file test_albedo_refresh.cpp
 * @brief Unit tests for the albedo-coupling temperature refresh and thermal-run albedo reference.
 *
 * The code under test is AlbedoRefreshTracker (--albedo-coupling) and PTMExosphereIntegration.
 * Temperatures follow an albedo change by the radiative-equilibrium factor
 * T_new = T_ref ((1 - A_new)/(1 - A_ref))^(1/4), with A_ref the albedo the current
 * temperatures correspond to. Self-contained. The program exits with 0 when every
 * check passes and with 1 otherwise.
 *  (a) Drift below the threshold per pass fires a refresh once the change since the
 *      last refresh exceeds the threshold.
 *  (b) No drift is lost across refreshes: the final temperature equals the rescale
 *      from the thermal-run albedo to the final albedo, to 1e-6.
 *  (c) The t = 0 warning for a mismatch between the thermal-run and the composition
 *      albedo appears above a difference of 1e-3 and not below it. Coupling is not
 *      enabled without a thermal-run albedo, or with an invalid one on a facet that
 *      uses it.
 *  (d) hapke-intimate uses a fixed non-ice endmember (--nonice-albedo) on a uniform map.
 *  (e) Optional, given <mesh.ply> <albedo .bin> (with the FITS file beside the .bin):
 *      map-fill facets are seeded from the map value the thermal run used, so on every
 *      in-range fill facet the t = 0 composition albedo, the temperature reference
 *      and the thermal-run albedo agree. The uniform seed (--fill-ice-fraction=uniform)
 *      disagrees there (control).
 *
 * LegacyRefresh emulates the per-pass rule as a control: compare with the previous
 * pass and rescale only facets whose change reaches the threshold. Each check that
 * the tracker passes, that rule fails.
 */

#include "albedo_refresh.h"
#include "composition_albedo.h"
#include "ptm_exosphere_integration.h"
#include "../mesh/mesh_utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

namespace exo = ptm::exosphere;

static int g_fail = 0, g_total = 0;  // failed and total checks
/// Count one check and print PASS or FAIL with its value and limit.
static void check(bool ok, const std::string& name, double value = 0.0, double limit = 0.0) {
    ++g_total;
    if (!ok) ++g_fail;
    std::printf("[%s] %-78s value=%.3e limit=%.1e\n", ok ? "PASS" : "FAIL", name.c_str(), value, limit);
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------
// Synthetic drift: 4 faces, 3 timesteps.
// ---------------------------------------------------------------------------
static const std::vector<double> kThermal = {0.50, 0.60, 0.40, 0.55};  // thermal-run albedo per facet
static const std::vector<double> kT0 = {100.0, 110.0, 120.0};          // thermal-run temperatures [K]

/// Albedo at pass p. Facet 0 darkens by |d0| per pass (default 0.004, below the 0.01
/// threshold), facet 1 by 0.001 per pass, facet 2 is fixed, and facet 3 alternates
/// between A and A + 0.003.
static std::vector<double> albedoAtPass(int p, double d0 = -0.004) {
    return {kThermal[0] + d0 * p, kThermal[1] - 0.001 * p, kThermal[2],
            kThermal[3] + ((p % 2) ? 0.003 : 0.0)};
}
/// Thermal-run temperatures kT0 on every facet.
static std::vector<std::vector<double>> freshTemperatures() {
    return std::vector<std::vector<double>>(kThermal.size(), kT0);
}

/// Per-pass refresh rule (control): the reference is the previous pass, the trigger
/// is the largest change in one pass, and only facets that changed by at least the
/// threshold are rescaled.
struct LegacyRefresh {
    std::vector<double> previous, current;
    int fired = 0;
    void seed(const std::vector<double>& a) { previous = a; current = a; }
    void pass(const std::vector<double>& a, std::vector<std::vector<double>>& T, double thr) {
        previous = current;
        current = a;
        const double m = exo::CompositionAlbedoMapper::maxAlbedoChange(previous, current);
        if (!(m > thr)) return;
        ++fired;
        for (size_t f = 0; f < current.size(); ++f) {
            if (std::abs(current[f] - previous[f]) < thr) continue;
            const double s = std::pow((1.0 - current[f]) / (1.0 - previous[f]), 0.25);
            for (double& t : T[f]) t *= s;
        }
    }
};

/// Largest relative error of T against kT0 rescaled from the thermal-run albedo to A_target.
static double maxRelErrVsThermalRescale(const std::vector<std::vector<double>>& T,
                                        const std::vector<double>& A_target) {
    double e = 0.0;
    for (size_t f = 0; f < T.size(); ++f) {
        const double s = exo::AlbedoRefreshTracker::scaleFactor(kThermal[f], A_target[f]);
        for (size_t t = 0; t < kT0.size(); ++t) {
            e = std::max(e, std::abs(T[f][t] / (kT0[t] * s) - 1.0));
        }
    }
    return e;
}

/// (a), (b): AlbedoRefreshTracker on the synthetic drift, with the per-pass rule as control.
static void test_tracker() {
    const double thr = 0.01;

    // (a) The first refresh fires at pass 3 (cumulative 0.012 > 0.01, after 0.004 and 0.008).
    {
        exo::AlbedoRefreshTracker tr;
        tr.seed(kThermal);
        auto T = freshTemperatures();
        int first = -1, n_fired = 0;
        for (int p = 1; p <= 30; ++p) {
            const auto r = tr.update(albedoAtPass(p), T, thr);
            if (r.fired) { ++n_fired; if (first < 0) first = p; }
        }
        check(first == 3, "(a) 0.004/pass drift: first refresh fires at pass 3 (cum 0.012 > 0.01)", first, 3);
        check(n_fired == 10, "(a) 30 passes of 0.004/pass: 10 refreshes (passes 3, 6, ..., 30)", n_fired, 10);

        LegacyRefresh lg;
        lg.seed(kThermal);
        auto TL = freshTemperatures();
        for (int p = 1; p <= 30; ++p) lg.pass(albedoAtPass(p), TL, thr);
        check(lg.fired == 0, "(a) discriminator: legacy per-pass rule never fires on the same drift",
              lg.fired, 0);

        // (b) pass 30 fired: T equals the rescale from the thermal albedo to A(30), every face.
        const double e = maxRelErrVsThermalRescale(T, albedoAtPass(30));
        check(e < 1e-6, "(b) final T == T_thermal * ((1-A_final)/(1-A_thermal))^1/4, all faces", e, 1e-6);
        double eb = 0.0;
        for (size_t f = 0; f < kThermal.size(); ++f) eb = std::max(eb, std::abs(tr.baseline()[f] - albedoAtPass(30)[f]));
        check(eb == 0.0, "(b) baseline == A_final on every face after the refresh", eb, 0.0);
        const double eL = maxRelErrVsThermalRescale(TL, albedoAtPass(30));
        check(eL > 1e-3, "(b) discriminator: legacy final T misses the thermal rescale (face 0 drift 0.12)",
              eL, 1e-3);
    }

    // (b) Facets below the threshold are rescaled with the others: facet 0 fires every
    // pass (0.012 per pass) while facet 1 drifts 0.001 per pass. The per-pass rule
    // never applies facet 1's drift.
    {
        exo::AlbedoRefreshTracker tr;
        tr.seed(kThermal);
        auto T = freshTemperatures();
        LegacyRefresh lg;
        lg.seed(kThermal);
        auto TL = freshTemperatures();
        for (int p = 1; p <= 20; ++p) {
            tr.update(albedoAtPass(p, -0.012), T, thr);
            lg.pass(albedoAtPass(p, -0.012), TL, thr);
        }
        const double e = maxRelErrVsThermalRescale(T, albedoAtPass(20, -0.012));
        check(e < 1e-6, "(b) every face corrected at each refresh (face 1 at 0.001/pass included)", e, 1e-6);
        const double eL = maxRelErrVsThermalRescale(TL, albedoAtPass(20, -0.012));
        check(eL > 1e-3, "(b) discriminator: legacy discards face 1's sub-threshold drift", eL, 1e-3);
    }

    // (b) between refreshes: T matches the baseline, and the pending drift is bounded.
    {
        exo::AlbedoRefreshTracker tr;
        tr.seed(kThermal);
        auto T = freshTemperatures();
        for (int p = 1; p <= 31; ++p) tr.update(albedoAtPass(p), T, thr);
        const double e = maxRelErrVsThermalRescale(T, tr.baseline());
        check(e < 1e-6, "(b) after a non-firing pass, T == thermal rescale to the last-refresh albedo", e, 1e-6);
        const double pending = tr.maxDeviation(albedoAtPass(31));
        check(pending <= thr, "(b) pending drift is kept (bounded by the threshold), not discarded", pending, thr);
        // A forced refresh (threshold 0) then reaches the thermal rescale to A_final.
        const auto r = tr.update(albedoAtPass(31), T, 0.0);
        const double e2 = maxRelErrVsThermalRescale(T, albedoAtPass(31));
        check(r.fired && e2 < 1e-6, "(b) forcing a refresh then reaches the thermal rescale to A_final", e2, 1e-6);
    }

    // A facet with A_ref = 1 cannot be rescaled. It is skipped and counted, and its
    // baseline is kept.
    {
        exo::AlbedoRefreshTracker tr;
        tr.seed({1.0, 0.5});
        std::vector<std::vector<double>> T = {{100.0}, {100.0}};
        const auto r = tr.update({0.9, 0.4}, T, 0.01);
        check(r.fired && r.faces_singular == 1 && r.faces_rescaled == 1 && T[0][0] == 100.0 &&
                  tr.baseline()[0] == 1.0,
              "singular baseline (A_ref = 1): face skipped, counted, baseline kept", double(r.faces_singular), 1);
    }
}

// ---------------------------------------------------------------------------
// Checks of PTMExosphereIntegration on an ico4 mesh in km (5120 facets).
// ---------------------------------------------------------------------------
/**
 * @brief Icosphere with the given number of subdivision levels (20 x 4^levels facets).
 * @param levels Subdivision levels
 * @param radius Sphere radius, in the caller's length unit
 * @return Icosphere mesh with its vertices on the sphere.
 */
static ptm::Mesh make_icosphere(int levels, double radius) {
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    std::vector<std::array<double, 3>> v = {
        {-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
        {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    std::vector<std::array<int, 3>> f = {
        {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
        {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8},
        {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
    auto norm = [](std::array<double, 3> a) {
        const double r = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        return std::array<double, 3>{a[0] / r, a[1] / r, a[2] / r};
    };
    for (auto& p : v) p = norm(p);
    for (int l = 0; l < levels; ++l) {
        std::map<std::pair<int, int>, int> cache;
        auto mid = [&](int a, int b) {
            const auto key = std::make_pair(std::min(a, b), std::max(a, b));
            auto it = cache.find(key);
            if (it != cache.end()) return it->second;
            v.push_back(norm({v[a][0] + v[b][0], v[a][1] + v[b][1], v[a][2] + v[b][2]}));
            return cache[key] = static_cast<int>(v.size()) - 1;
        };
        std::vector<std::array<int, 3>> nf;
        for (const auto& tri : f) {
            const int ab = mid(tri[0], tri[1]), bc = mid(tri[1], tri[2]), ca = mid(tri[2], tri[0]);
            nf.push_back({tri[0], ab, ca});
            nf.push_back({tri[1], bc, ab});
            nf.push_back({tri[2], ca, bc});
            nf.push_back({ab, bc, ca});
        }
        f = std::move(nf);
    }
    ptm::Mesh m;
    for (auto& p : v) m.vertices.push_back({p[0] * radius, p[1] * radius, p[2] * radius});
    m.faces = f;
    return m;
}

/// Run fn with std::cout captured, and return the captured text.
template <class F>
static std::string captureCout(F&& fn) {
    std::ostringstream buf;
    std::streambuf* old = std::cout.rdbuf(buf.rdbuf());
    fn();
    std::cout.rdbuf(old);
    return buf.str();
}

/// Write a per-facet map: uint64 count, then float64 values.
static void writeBin(const std::string& path, const std::vector<double>& a) {
    std::ofstream o(path, std::ios::binary);
    const uint64_t n = a.size();
    o.write(reinterpret_cast<const char*>(&n), sizeof(n));
    o.write(reinterpret_cast<const char*>(a.data()), static_cast<std::streamsize>(a.size() * sizeof(double)));
}

/// (c), (d): thermal-run albedo reference, mismatch warning, and the hapke-intimate endmember.
static void test_integration(const std::filesystem::path& root) {
    const ptm::Mesh mesh = make_icosphere(4, 1560.8);
    const size_t n = mesh.faces.size();

    auto make = [&](const std::string& tag) {
        auto integ = std::make_unique<exo::PTMExosphereIntegration>((root / tag).string());
        integ->setShowProgress(false);
        integ->setMesh(std::make_shared<ptm::Mesh>(mesh));
        integ->enableIceLayerModel(0.05);
        return integ;
    };

    // (c) No coupling without a thermal-run albedo. Invalid albedos and short maps are rejected.
    {
        auto integ = make("refuse");
        bool ok = true;
        const std::string out = captureCout([&] { ok = integ->enableAlbedoCoupling(exo::CompositionAlbedoConfig()); });
        check(!ok && !integ->isAlbedoCouplingEnabled(),
              "(c) enableAlbedoCoupling refuses when no thermal-run albedo was declared");
        bool bad1 = integ->setThermalAlbedoUniform(1.0, "test");
        bool bad2 = integ->setThermalAlbedoUniform(std::numeric_limits<double>::quiet_NaN(), "test");
        check(!bad1 && !bad2, "(c) thermal albedo 1.0 and NaN are refused");
        writeBin((root / "short.bin").string(), std::vector<double>(n - 1, 0.5));
        check(!integ->loadThermalAlbedoMap((root / "short.bin").string()),
              "(c) thermal albedo map with the wrong face count is refused");
    }

    // (c) Mismatch warning: thermal 0.5 against the linear-law composition albedo
    // A = A_ice (1 - c) + A_nonice c = 0.65 x 0.95 + 0.10 x 0.05 = 0.6225 at c = 0.05.
    {
        auto integ = make("mismatch");
        check(integ->setThermalAlbedoUniform(0.5, "uniform 0.5 (test)"), "(c) set thermal albedo 0.5");
        bool ok = false;
        const std::string out = captureCout([&] { ok = integ->enableAlbedoCoupling(exo::CompositionAlbedoConfig()); });
        const bool warned = out.find("WARNING: t = 0 albedo MISMATCH (thermal vs composition)") != std::string::npos;
        check(ok && warned, "(c) thermal 0.5 vs composition 0.6225: t = 0 mismatch WARNING printed");
        check(out.find(std::to_string(n) + " of " + std::to_string(n) + " faces") != std::string::npos,
              "(c) warning counts every face as mismatched", double(n), double(n));
        double eb = 0.0, ec = 0.0;
        for (size_t i = 0; i < n; ++i) {
            eb = std::max(eb, std::abs(integ->getAlbedoAtLastRefresh()[i] - 0.5));
            ec = std::max(ec, std::abs(integ->getFaceAlbedo(static_cast<int>(i)) - 0.6225));
        }
        check(eb == 0.0, "(c) temperature reference seeded from the THERMAL albedo (0.5), not composition", eb, 0.0);
        check(ec < 1e-12, "(c) composition albedo at t = 0 is 0.6225", ec, 1e-12);
    }
    {
        auto integ = make("match");
        integ->setThermalAlbedoUniform(0.6225, "uniform 0.6225 (test)");
        bool ok = false;
        const std::string out = captureCout([&] { ok = integ->enableAlbedoCoupling(exo::CompositionAlbedoConfig()); });
        check(ok && out.find("WARNING") == std::string::npos &&
                  out.find("t = 0 check: composition albedo matches") != std::string::npos,
              "(c) thermal 0.6225 == composition: no warning, match reported");
    }
    {
        // Just inside / outside the 1e-3 tolerance.
        auto a = make("tol_in");
        a->setThermalAlbedoUniform(0.6225 - 0.9e-3, "t");
        const std::string oa = captureCout([&] { a->enableAlbedoCoupling(exo::CompositionAlbedoConfig()); });
        auto b = make("tol_out");
        b->setThermalAlbedoUniform(0.6225 - 1.1e-3, "t");
        const std::string ob = captureCout([&] { b->enableAlbedoCoupling(exo::CompositionAlbedoConfig()); });
        check(oa.find("WARNING") == std::string::npos && ob.find("WARNING") != std::string::npos,
              "(c) warning tolerance is 1e-3 (0.9e-3 silent, 1.1e-3 warns)");
    }

    // A thermal map with an invalid value stops the coupling where that value is the
    // temperature reference.
    {
        auto integ = make("badmap_linear");
        std::vector<double> m(n, 0.5);
        m[7] = -1.0;
        writeBin((root / "bad.bin").string(), m);
        bool ok = true;
        captureCout([&] {
            integ->loadThermalAlbedoMap((root / "bad.bin").string());
            ok = integ->enableAlbedoCoupling(exo::CompositionAlbedoConfig());
        });
        check(!ok, "(c) thermal map value -1 on a referenced face: coupling refused");
    }
    // It is accepted on a hapke-intimate fill facet, which is anchored at its composition
    // albedo and does not use the thermal value.
    {
        auto integ = make("badmap_hapke");
        std::vector<double> m(n, 0.6225);
        m[7] = -1.0;
        m[8] = std::numeric_limits<double>::quiet_NaN();
        const std::string map = (root / "fill.bin").string();
        writeBin(map, m);
        exo::HapkeIceFractionConfig cfg;
        cfg.albedo_map_path = map;
        cfg.fill_fits_path = "none";
        cfg.nonice_albedo = 0.3814;
        exo::CompositionAlbedoConfig acfg;
        bool ok1 = false, ok2 = false, ok3 = false;
        const std::string out = captureCout([&] {
            ok1 = integ->initializeConcentrationsFromHapkeIntimate(cfg, acfg);
            ok2 = integ->loadThermalAlbedoMap(map);
            ok3 = integ->enableAlbedoCoupling(acfg);
        });
        const auto& base = integ->getAlbedoAtLastRefresh();
        const bool anchored_ok = base.size() == n && std::isfinite(base[7]) && std::isfinite(base[8]) &&
                                 std::abs(base[7] - integ->getFaceAlbedo(7)) == 0.0;
        check(ok1 && ok2 && ok3 && anchored_ok &&
                  out.find("Anchored hapke-intimate faces (fill or clamped): 2 of") != std::string::npos,
              "(c) hapke fill faces with -1/NaN: accepted, anchored at composition albedo");
    }

    // (d) hapke-intimate, uniform map 0.6225, pinned non-ice endmember 0.3814.
    {
        auto integ = make("hapke_pinned");
        const std::string map = (root / "uniform_0.6225.bin").string();
        writeBin(map, std::vector<double>(n, 0.6225));
        exo::HapkeIceFractionConfig cfg;
        cfg.albedo_map_path = map;
        cfg.fill_fits_path = "none";
        cfg.nonice_albedo = 0.3814;
        exo::CompositionAlbedoConfig acfg;
        bool ok = false;
        const std::string out = captureCout([&] { ok = integ->initializeConcentrationsFromHapkeIntimate(cfg, acfg); });
        check(ok, "(d) hapke-intimate init on a uniform map with --nonice-albedo 0.3814");
        const double e_non = std::abs(acfg.hapke_mixture.bond(0.0) - 0.3814);
        check(e_non < 1e-9, "(d) pinned non-ice endmember used: A_B(f = 0) == 0.3814", e_non, 1e-9);
        check(out.find("(explicit --nonice-albedo)") != std::string::npos,
              "(d) banner reports the explicit endmember, not a map percentile");
        integ->loadThermalAlbedoMap(map);
        const std::string out2 = captureCout([&] { ok = integ->enableAlbedoCoupling(acfg); });
        double ec = 0.0;
        for (size_t i = 0; i < n; ++i) ec = std::max(ec, std::abs(integ->getFaceAlbedo(static_cast<int>(i)) - 0.6225));
        check(ok && ec < 1e-6, "(d) forward model reproduces the uniform map at t = 0", ec, 1e-6);
        check(out2.find("WARNING") == std::string::npos && out2.find("Anchored") == std::string::npos,
              "(d) no mismatch and no anchored faces (every face inverted)");

        // Without --nonice-albedo the non-ice endmember is the map's 10th percentile,
        // which on a uniform map is the map value 0.6225 itself.
        auto integ2 = make("hapke_p10");
        exo::HapkeIceFractionConfig cfg2 = cfg;
        cfg2.nonice_albedo = -1.0;
        exo::CompositionAlbedoConfig acfg2;
        bool ok2 = false;
        captureCout([&] { ok2 = integ2->initializeConcentrationsFromHapkeIntimate(cfg2, acfg2); });
        const double a_non2 = ok2 ? acfg2.hapke_mixture.bond(0.0) : 0.6225;
        check(ok2 && std::abs(a_non2 - 0.6225) < 1e-9,
              "(d) contrast: unpinned, a uniform map's P10 endmember is the map value (degenerate)",
              std::abs(a_non2 - 0.6225), 1e-9);
    }
}

/**
 * @brief (e) On a real map, fill facets follow the albedo the thermal run used.
 * @param root      Scratch directory, one subdirectory per run
 * @param mesh_path Mesh of the thermal run
 * @param map_path  Per-facet Bond albedo map (.bin) of the thermal run
 */
static void test_real_map_fill(const std::filesystem::path& root, const std::string& mesh_path,
                               const std::string& map_path) {
    ptm::MeshUtils mu;
    std::shared_ptr<ptm::Mesh> mesh;
    captureCout([&] {
        if (mu.loadMeshFromFile(mesh_path)) {
            auto pm = mu.getMesh();
            if (pm && !pm->faces.empty()) mesh = std::make_shared<ptm::Mesh>(*pm);
        }
    });
    check(mesh != nullptr, "(e) load the thermal-run mesh " + mesh_path);
    if (!mesh) return;
    const size_t n = mesh->faces.size();
    std::vector<double> map;
    {
        std::ifstream in(map_path, std::ios::binary);
        uint64_t c = 0;
        in.read(reinterpret_cast<char*>(&c), sizeof(c));
        map.resize(c);
        in.read(reinterpret_cast<char*>(map.data()), static_cast<std::streamsize>(c * sizeof(double)));
    }
    check(map.size() == n, "(e) map face count matches the mesh", double(map.size()), double(n));
    if (map.size() != n) return;

    struct Result { bool ok = false; std::vector<double> cls, comp, base, thermal; std::string out; };
    auto runMode = [&](bool from_value, const std::string& tag) {
        Result r;
        auto integ = std::make_unique<exo::PTMExosphereIntegration>((root / tag).string());
        integ->setShowProgress(false);
        r.out = captureCout([&] {
            integ->setMesh(mesh);
            integ->enableIceLayerModel(0.05);
            exo::HapkeIceFractionConfig cfg;
            cfg.albedo_map_path = map_path;
            cfg.fill_from_map_value = from_value;
            exo::CompositionAlbedoConfig acfg;
            r.ok = integ->initializeConcentrationsFromHapkeIntimate(cfg, acfg) &&
                   integ->loadThermalAlbedoMap(map_path) && integ->enableAlbedoCoupling(acfg);
        });
        if (!r.ok) return r;
        r.cls = integ->getIceFractionInitClass();
        r.base = integ->getAlbedoAtLastRefresh();
        r.thermal = integ->getThermalFaceAlbedos();
        r.comp.resize(n);
        for (size_t i = 0; i < n; ++i) r.comp[i] = integ->getFaceAlbedo(static_cast<int>(i));
        return r;
    };
    const Result fix = runMode(true, "real_map_value");
    const Result old = runMode(false, "real_uniform");
    check(fix.ok && old.ok, "(e) hapke-intimate init + coupling on the real map (both fill modes)");
    if (!fix.ok || !old.ok) return;

    // Albedo range of the inverted (class 0) facets, the range the forward model covers.
    double a_lo = 1.0, a_hi = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (fix.cls[i] == 0.0) { a_lo = std::min(a_lo, map[i]); a_hi = std::max(a_hi, map[i]); }
    }
    size_t n_fill = 0, n_in = 0;
    double e_fix = 0.0, e_base = 0.0, e_old = 0.0, e_old_base = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (fix.cls[i] != 1.0) continue;
        ++n_fill;
        if (!(map[i] > a_lo + 1e-9 && map[i] < a_hi - 1e-9)) continue;   // clamped fill faces
        ++n_in;
        e_fix = std::max(e_fix, std::abs(fix.comp[i] - map[i]));
        e_base = std::max(e_base, std::abs(fix.base[i] - fix.thermal[i]));
        e_old = std::max(e_old, std::abs(old.comp[i] - map[i]));
        e_old_base = std::max(e_old_base, std::abs(old.base[i] - old.thermal[i]));
    }
    std::printf("       fill faces %zu, in the endmember range %zu (A in (%.4f, %.4f))\n", n_fill, n_in, a_lo, a_hi);
    check(n_fill > 0 && n_in > 0, "(e) the real map has in-range fill faces (test is live)", double(n_in), 1.0);
    check(e_fix < 1e-6, "(e) map-value: t = 0 composition albedo == thermal-run map value on fill faces", e_fix, 1e-6);
    check(e_base < 1e-6, "(e) map-value: temperature reference == thermal albedo on fill faces", e_base, 1e-6);
    check(e_old > 0.1 && e_old_base > 0.1,
          "(e) contrast: the uniform seed disagrees with the thermal albedo on fill faces", e_old, 0.1);
    check(fix.out.find("seeded from the map value the thermal run used") != std::string::npos &&
              old.out.find("WARNING: " + std::to_string(n_fill) + " fill faces have a composition that does NOT") !=
                  std::string::npos,
          "(e) banners: map-value seeding reported; uniform seeding WARNS with the count");
}

/// Run (a)-(d), and (e) when a mesh and a map are given. Exit code 0 when all checks pass.
int main(int argc, char** argv) {
    std::printf("=== test_albedo_refresh ===\n");
    test_tracker();
    char tmpl[] = "/tmp/test_albedo_refresh_XXXXXX";
    const char* d = mkdtemp(tmpl);
    if (!d) { std::printf("mkdtemp failed\n"); return 2; }
    const std::filesystem::path root(d);
    test_integration(root);
    if (argc >= 3) {
        test_real_map_fill(root, argv[1], argv[2]);
    } else {
        std::printf("[SKIP] (e) real-map fill-face checks: pass <mesh.ply> <albedo .bin> to run them\n");
    }
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::printf("\n%d / %d checks passed\n", g_total - g_fail, g_total);
    return g_fail == 0 ? 0 : 1;
}
