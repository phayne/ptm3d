/**
 * @file test_depth_map_plan.cpp
 * @brief Tests of the depth-map plan (thermal/depth_map_plan.h): depth resolution, interpolation
 *        weights, the interpolation error budget, the accumulator and every refusal, with no mesh,
 *        solver or GPU.
 *
 * Every refusal the header lists is triggered here, and its message must name the setting to
 * change. The interpolation is checked against hand-computed weights on a known grid and against
 * the damped-wave closed form, the form test_thermal_wave_depth uses to score the engine's
 * solution, so a disagreement about the value at a depth shows in one check and not the other. The
 * program exits 0 only if every check passes. Values are compared with == or to the stated
 * tolerance: 1e-15 m for residuals, 1e-15 for weights, 1e-12 K for an interpolated temperature,
 * 1e-13 K for an average, 1e-14 for a bias coefficient (1e-15 on a node), 0.5 MiB for the size
 * estimate.
 */

#include "../thermal/depth_map_plan.h"

#include <cmath>
#include <complex>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace thermal::depthmap;

namespace {

int g_checks = 0;   // checks run
int g_failed = 0;   // checks failed

/// Print and count one check.
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::cout << "  FAIL  " << what << "\n";
    } else {
        std::cout << "  ok    " << what << "\n";
    }
}

/// Check |got - want| <= tol.
void checkNear(double got, double want, double tol, const std::string& what) {
    const bool ok = std::fabs(got - want) <= tol;
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::printf("  FAIL  %s (got %.17g, want %.17g, tol %.3g)\n",
                    what.c_str(), got, want, tol);
    } else {
        std::printf("  ok    %s (%.6g)\n", what.c_str(), got);
    }
}

/// The request must be refused, with a message that contains must_contain.
void checkRefused(const Request& req, const std::vector<double>& z,
                  const std::string& must_contain, const std::string& what) {
    Plan p;
    std::string refusal;
    std::vector<std::string> warn;
    const bool ok = buildPlan(req, z.data(), static_cast<int>(z.size()), 0.0,
                              0, false, p, refusal, warn);
    ++g_checks;
    if (ok) {
        ++g_failed;
        std::cout << "  FAIL  " << what << " -- was ACCEPTED, expected a refusal\n";
        return;
    }
    if (refusal.find(must_contain) == std::string::npos) {
        ++g_failed;
        std::cout << "  FAIL  " << what << " -- refused, but the message does not "
                     "name '" << must_contain << "': " << refusal << "\n";
        return;
    }
    std::cout << "  ok    " << what << "\n        -> " << refusal << "\n";
}

/// The request must be refused, with a message that does not contain must_not_contain. A
/// message can name the right setting and a wrong one together, which checkRefused() cannot see.
void checkRefusalLacks(const Request& req, const std::vector<double>& z,
                       const std::string& must_not_contain,
                       const std::string& what) {
    Plan p;
    std::string refusal;
    std::vector<std::string> warn;
    const bool ok = buildPlan(req, z.data(), static_cast<int>(z.size()), 0.0,
                              0, false, p, refusal, warn);
    ++g_checks;
    if (ok) {
        ++g_failed;
        std::cout << "  FAIL  " << what << " -- was ACCEPTED, expected a refusal\n";
        return;
    }
    if (refusal.find(must_not_contain) != std::string::npos) {
        ++g_failed;
        std::cout << "  FAIL  " << what << " -- the message still contains '"
                  << must_not_contain << "': " << refusal << "\n";
        return;
    }
    std::cout << "  ok    " << what << "\n";
}

/// Small grid with non-uniform spacing [m]. On a uniform grid several checks would pass even
/// with the wrong spacing in a formula.
std::vector<double> demoGrid() {
    return {0.0, 0.01, 0.025, 0.05, 0.09, 0.15, 0.25, 0.40, 0.65, 1.00};
}

/// Request for the given depths [m] with the default statistics.
Request baseRequest(std::vector<double> depths, bool snap) {
    Request r;
    r.depths_m = std::move(depths);
    r.snap_to_node = snap;
    return r;
}

}  // namespace

/// Run all checks. Exit 0 if every check passes, 1 otherwise.
int main() {
    std::cout << "=== test_depth_map_plan ===\n";
    const std::vector<double> z = demoGrid();

    // No depths requested: accepted, empty plan, no output
    {
        std::cout << "\n[A] no depths requested is not a refusal (byte-neutral default)\n";
        Request r;
        Plan p;
        std::string refusal;
        std::vector<std::string> warn;
        const bool ok = buildPlan(r, z.data(), (int)z.size(), 0.0, 0, false, p,
                                  refusal, warn);
        check(ok, "empty request accepted");
        check(p.empty(), "empty request yields an empty plan");
        check(refusal.empty(), "empty request produces no refusal text");
    }

    // Depths on nodes resolve to the node with zero residual
    {
        std::cout << "\n[B] on-node depths resolve exactly, with zero residual\n";
        Plan p;
        std::string refusal;
        std::vector<std::string> warn;
        auto r = baseRequest({0.0, 0.05, 1.0}, /*snap=*/true);
        const bool ok = buildPlan(r, z.data(), (int)z.size(), 0.0, 0, false, p,
                                  refusal, warn);
        check(ok, std::string("built: ") + refusal);
        check(p.size() == 3, "three entries");
        checkNear(p.entries[0].resolved_m, 0.0, 0.0, "z=0 resolves to 0");
        check(p.entries[0].j == 0 && p.entries[0].w == 0.0, "z=0 -> (j=0, w=0)");
        check(p.entries[0].on_node, "z=0 is on-node");
        checkNear(p.entries[1].resolved_m, 0.05, 0.0, "z=0.05 resolves to 0.05");
        check(p.entries[1].j == 3 && p.entries[1].w == 0.0, "z=0.05 -> (j=3, w=0)");
        // The deepest node is the special case: j is capped at n - 2 and w = 1
        check(p.entries[2].j == (int)z.size() - 2 && p.entries[2].w == 1.0,
              "deepest node -> (j=n-2, w=1)");
        checkNear(p.entries[2].resolved_m, 1.0, 0.0, "deepest node resolves to 1.0");
        check(p.entries[0].field == "temperature_z0p000m", "z=0 field name");
        check(p.entries[1].field == "temperature_z0p050m", "z=0.05 field name");
        check(p.entries[2].field == "temperature_z1p000m", "z=1.0 field name");
        for (const auto& e : p.entries) {
            checkNear(e.residual_m, 0.0, 0.0,
                      "residual is exactly zero for " + e.field);
        }
    }

    // Snapping to the nearest node reports the snapped depth and the residual
    {
        std::cout << "\n[C] snap-to-node reports the snapped depth AND the residual\n";
        Plan p;
        std::string refusal;
        std::vector<std::string> warn;
        // 0.031 lies between nodes 0.025 (j = 2) and 0.05 (j = 3) with w = 0.24, so it snaps down
        // to 0.025. 0.20 is the midpoint of 0.15 and 0.25, but in binary floating point
        // (0.20 - 0.15)/(0.25 - 0.15) evaluates to 0.5000000000000001, so it snaps up. Near a
        // midpoint neither node is meaningfully nearer, which is why the file name carries the
        // snapped depth and the residual is reported.
        auto r = baseRequest({0.031, 0.20}, /*snap=*/true);
        const bool ok = buildPlan(r, z.data(), (int)z.size(), 0.0, 0, false, p,
                                  refusal, warn);
        check(ok, std::string("built: ") + refusal);
        checkNear(p.entries[0].resolved_m, 0.025, 0.0, "0.031 snaps to 0.025");
        checkNear(p.entries[0].residual_m, -0.006, 1e-15, "residual -6 mm reported");
        check(p.entries[0].on_node, "snapped entry is marked on-node");
        checkNear(p.entries[1].resolved_m, 0.25, 0.0,
                  "a near-tie snaps to whichever node the fp weight names (0.25 here)");
        checkNear(p.entries[1].residual_m, 0.05, 1e-15,
                  "and reports the +50 mm residual, so the snap cannot pass unnoticed");
        check(p.entries[0].field == "temperature_z0p025m",
              "the file name carries the SNAPPED depth, not the requested one");

        // An exact tie (all values representable in binary) goes to the shallower node: w <= 0.5
        // snaps down.
        const std::vector<double> zt = {0.0, 0.25, 0.5};
        Plan pt;
        std::string ref_t;
        std::vector<std::string> warn_t;
        auto rt = baseRequest({0.125}, /*snap=*/true);
        check(buildPlan(rt, zt.data(), (int)zt.size(), 0.0, 0, false, pt, ref_t,
                        warn_t),
              "exact-tie grid builds");
        checkNear(pt.entries[0].w, 0.0, 0.0, "exact w=0.5 tie snaps DOWN (w -> 0)");
        checkNear(pt.entries[0].resolved_m, 0.0, 0.0, "exact tie resolves to 0.0");
    }

    // Without snapping the weights are linear in z and the sampler reproduces them
    {
        std::cout << "\n[D] snap off: weights are the plain linear ones, and the "
                     "sampler reproduces them\n";
        Plan p;
        std::string refusal;
        std::vector<std::string> warn;
        auto r = baseRequest({0.031}, /*snap=*/false);
        const bool ok = buildPlan(r, z.data(), (int)z.size(), 0.0, 0, false, p,
                                  refusal, warn);
        check(ok, std::string("built: ") + refusal);
        const Entry& e = p.entries[0];
        check(e.j == 2, "0.031 brackets on j=2");
        checkNear(e.w, (0.031 - 0.025) / (0.05 - 0.025), 1e-15, "w = 0.24");
        check(!e.on_node, "off-node entry is not marked on-node");
        // A column linear in z must be reproduced to round-off
        std::vector<double> col(z.size());
        for (size_t i = 0; i < z.size(); ++i) col[i] = 100.0 + 37.0 * z[i];
        checkNear(sampleColumn(e, col.data(), 1), 100.0 + 37.0 * 0.031, 1e-12,
                  "linear column is interpolated exactly");
        // Strided (structure-of-arrays) access must give the same value as contiguous access
        const std::ptrdiff_t S = 8;
        std::vector<double> soa(z.size() * S, -1.0);
        for (size_t i = 0; i < z.size(); ++i) soa[i * S + 3] = col[i];
        checkNear(sampleColumn(e, soa.data() + 3, S),
                  sampleColumn(e, col.data(), 1), 0.0,
                  "SoA stride gives the identical value");
        check(!warn.empty(), "snap-off emits the interpolation-bias warning");
    }

    // Error budget against the damped-wave closed form, and zero on a node
    {
        std::cout << "\n[E] the reported bias matches the damped-wave closed form, "
                     "and is exactly zero on a node\n";
        const double delta = 0.06;   // a lunar diurnal skin depth [m]
        Plan p;
        std::string refusal;
        std::vector<std::string> warn;
        auto r = baseRequest({0.031, 0.05}, /*snap=*/false);
        const bool ok = buildPlan(r, z.data(), (int)z.size(), delta, 0, false, p,
                                  refusal, warn);
        check(ok, std::string("built: ") + refusal);

        // Independent evaluation with std::complex, a different code path from the header's
        // separate real and imaginary parts. E(z) = exp(-(1 + i) z / delta_h), with
        // delta_h = delta / sqrt(h) for harmonic h.
        const Entry& e = p.entries[0];
        check(e.bias_max_per_A.size() == (size_t)kBiasHarmonics &&
              e.bias_inst_per_A.size() == (size_t)kBiasHarmonics,
              "the budget is tabulated per harmonic, not once");
        const std::complex<double> I(0.0, 1.0);
        for (int h = 1; h <= kBiasHarmonics; ++h) {
            const double dh = delta / std::sqrt((double)h);
            auto E = [&](double zz) { return std::exp(-(1.0 + I) * (zz / dh)); };
            const std::complex<double> interp =
                (1.0 - e.w) * E(z[e.j]) + e.w * E(z[e.j + 1]);
            const double want_max  = std::abs(interp) - std::exp(-e.resolved_m / dh);
            const double want_inst = std::abs(interp - E(e.resolved_m));
            checkNear(e.bias_max_per_A[h - 1], want_max, 1e-14,
                      "h=" + std::to_string(h) +
                      " bias_max matches std::complex re-derivation");
            checkNear(e.bias_inst_per_A[h - 1], want_inst, 1e-14,
                      "h=" + std::to_string(h) +
                      " bias_instantaneous matches std::complex re-derivation");
            // The manifest describes the instantaneous coefficient as a bound on the error of the
            // max, so it must be >= |bias_max| at every harmonic (reverse triangle inequality)
            check(e.bias_inst_per_A[h - 1] >= std::fabs(e.bias_max_per_A[h - 1]),
                  "h=" + std::to_string(h) +
                  ": the instantaneous coefficient bounds the max coefficient");
        }

        // The coefficient grows with harmonic number, so a budget for the fundamental alone
        // would understate the error
        check(e.bias_inst_per_A[kBiasHarmonics - 1] > e.bias_inst_per_A[0],
              "the bias coefficient grows with harmonic number (h=4 > h=1), which "
              "is why a fundamental-only figure would under-predict");

        // On a node every coefficient is zero at every harmonic
        const Entry& en = p.entries[1];
        check(en.on_node, "0.05 is on a node");
        for (int h = 0; h < kBiasHarmonics; ++h) {
            checkNear(en.bias_max_per_A[h], 0.0, 1e-15,
                      "on-node bias_max is exactly 0 at h=" + std::to_string(h + 1));
            checkNear(en.bias_inst_per_A[h], 0.0, 1e-15,
                      "on-node bias_inst is exactly 0 at h=" + std::to_string(h + 1));
        }
    }

    // The accumulator reduces average, max and min over a window. The surface override
    // replaces z = 0 only.
    {
        std::cout << "\n[F] the accumulator reduces avg/max/min over a window, and "
                     "the surface override reaches z=0 only\n";
        Plan p;
        std::string refusal;
        std::vector<std::string> warn;
        auto r = baseRequest({0.0, 0.05}, /*snap=*/true);
        buildPlan(r, z.data(), (int)z.size(), 0.0, 0, false, p, refusal, warn);

        Accumulator acc;
        acc.allocate(p.size(), /*faces=*/2);
        // Face 0: node 0 takes 100, 200, 300 K while the override gives 111, 222, 333 K.
        // Node 3 (z = 0.05 m) takes 50, 60, 70 K.
        const double node0[3] = {100.0, 200.0, 300.0};
        const double ovr[3]   = {111.0, 222.0, 333.0};
        const double node3[3] = { 50.0,  60.0,  70.0};
        for (int t = 0; t < 3; ++t) {
            std::vector<double> col(z.size(), 0.0);
            col[0] = node0[t];
            col[3] = node3[t];
            acc.addColumn(p, 0, col.data(), 1, &ovr[t]);
            acc.addColumn(p, 1, col.data(), 1);   // no override
        }
        check(acc.ready(), "accumulator is allocated and consistent");
        check(acc.count[0] == 3 && acc.count[1] == 3,
              "the per-face sample count is what the raw merge files carry");
        checkNear(acc.vmax[0 * 2 + 0], 333.0, 0.0,
                  "z=0 max on face 0 uses the OVERRIDE, not the column's node 0");
        checkNear(acc.vmin[0 * 2 + 0], 111.0, 0.0, "z=0 min uses the override");
        checkNear(acc.sum[0 * 2 + 0] / 3.0, 222.0, 1e-13, "z=0 avg uses the override");
        checkNear(acc.vmax[0 * 2 + 1], 300.0, 0.0,
                  "with no override, z=0 reads the column's node 0");
        checkNear(acc.vmax[1 * 2 + 0], 70.0, 0.0,
                  "z=0.05 is untouched by the surface override");
        checkNear(acc.vmin[1 * 2 + 1], 50.0, 0.0, "z=0.05 min on face 1");
        checkNear(acc.sum[1 * 2 + 1] / 3.0, 60.0, 1e-13, "z=0.05 avg on face 1");

        // resetFace clears one face so that a face integrated again under radiation coupling
        // replaces its first contribution instead of adding to it. The other face is unchanged.
        acc.resetFace(0);
        check(acc.count[0] == 0u, "resetFace zeroes that face's sample count");
        check(acc.sum[0 * 2 + 0] == 0.0, "resetFace zeroes that face's sum");
        check(acc.vmax[0 * 2 + 0] == -std::numeric_limits<double>::max(),
              "resetFace restores the max sentinel");
        check(acc.vmin[1 * 2 + 0] == std::numeric_limits<double>::max(),
              "resetFace covers every depth of that face");
        // The max and min sentinels must be finite. The OpenCL kernel is built with
        // -cl-fast-relaxed-math, which implies -cl-finite-math-only, so the device compiler may
        // assume no operand of fmax or fmin is infinite. An infinite seed could then produce a max
        // map of -inf with a correct sample count.
        Accumulator fresh;
        fresh.allocate(1, 1);
        check(std::isfinite(fresh.vmax[0]) && std::isfinite(fresh.vmin[0]),
              "the freshly allocated max/min sentinels are FINITE (the OpenCL "
              "mirror is built -cl-fast-relaxed-math; an infinity would be "
              "assumed away)");
        checkNear(acc.vmax[0 * 2 + 1], 300.0, 0.0,
                  "resetFace leaves the OTHER face alone");
        check(acc.count[1] == 3u, "resetFace leaves the other face's count alone");
    }

    // The size ceiling refuses a product that is too large
    {
        std::cout << "\n[G] the size guard refuses a product that is a disk event\n";
        Plan p;
        std::string refusal;
        std::vector<std::string> warn;
        auto r = baseRequest({0.0, 0.05, 0.15, 0.25, 1.0}, true);
        const bool ok = buildPlan(r, z.data(), (int)z.size(), 0.0,
                                  2397890, /*with_raw=*/false, p, refusal, warn);
        check(ok, "5 depths x 3 stats at 2.4M faces is accepted");
        const double mib = estimateBytes(p, 2397890, false) / (1024.0 * 1024.0);
        checkNear(mib, 137.2, 0.5, "projected size (MiB) matches the plan's table");

        Request tight = r;
        tight.max_bytes = 1ull << 20;   // 1 MiB [bytes]
        Plan p2;
        std::string ref2;
        std::vector<std::string> w2;
        const bool ok2 = buildPlan(tight, z.data(), (int)z.size(), 0.0,
                                   2397890, false, p2, ref2, w2);
        check(!ok2, "a 1 MiB ceiling refuses the same request");
        check(ref2.find("ceiling") != std::string::npos,
              "the refusal names the ceiling");
        check(p2.empty(), "a refused plan is left empty, not half-built");
    }

    // Every refusal in the header is triggered and names the fix
    {
        std::cout << "\n[H] every refusal in the header fires, and names the fix\n";
        checkRefused(baseRequest({-0.1}, true), z, "negative",
                     "negative depth");
        checkRefused(baseRequest({std::nan("")}, true), z, "non-finite",
                     "non-finite depth");
        // A depth below the deepest node must name the YAML key thermal.thermal_b, which the parser
        // reads into the C++ field config.thermal.grid_b. thermal.grid_b is not a configuration key,
        // and the second check fails if the message names it as well.
        checkRefused(baseRequest({1.5}, true), z, "thermal.thermal_b",
                     "depth below the deepest node names the YAML key "
                     "thermal.thermal_b (D9)");
        checkRefusalLacks(baseRequest({1.5}, true), z, "thermal.grid_b",
                          "that refusal does NOT name the C++ field "
                          "thermal.grid_b, which is not a config key");
        checkRefused(baseRequest({0.05, 0.05}, true), z, "twice",
                     "duplicate requested depths are refused, not deduped");
        checkRefused(baseRequest({0.051, 0.052}, true), z, "resolve to",
                     "two requests snapping to one node collide on the file name");
        {
            Request r = baseRequest({0.05}, true);
            r.stats.clear();
            checkRefused(r, z, "output.map_depth_stats", "empty statistic list");
        }
        {
            Request r = baseRequest({0.05}, true);
            r.stats = {Stat::Avg, Stat::Avg};
            checkRefused(r, z, "twice", "duplicate statistic");
        }
        {
            const std::vector<double> bad = {0.0, 0.05, 0.04, 0.10};
            checkRefused(baseRequest({0.05}, true), bad, "strictly increasing",
                         "a non-monotone grid is refused");
        }
        {
            const std::vector<double> one = {0.0};
            checkRefused(baseRequest({0.0}, true), one, "at least two",
                         "a one-node grid is refused");
        }
        {
            Stat s;
            check(!statFromName("mean", s), "'mean' is not a recognized statistic");
            check(statFromName("avg", s) && s == Stat::Avg, "'avg' parses");
            check(statFromName("max", s) && s == Stat::Max, "'max' parses");
            check(statFromName("min", s) && s == Stat::Min, "'min' parses");
        }
    }

    // The depth manifest carries the requested and resolved depths, the weights and the budget
    {
        std::cout << "\n[I] the z-manifest carries the snapped depth, the weights "
                     "and the budget\n";
        Plan p;
        std::string refusal;
        std::vector<std::string> warn;
        auto r = baseRequest({0.031}, /*snap=*/false);
        buildPlan(r, z.data(), (int)z.size(), 0.06, 0, false, p, refusal, warn);
        const std::string js = toJson(p, "grid-fingerprint-here", 1234,
                                      "[0,720)", "gpu_persistent");
        check(js.find("\"requested_m\": 0.031") != std::string::npos,
              "manifest states the REQUESTED depth");
        check(js.find("\"node_j\": 2") != std::string::npos,
              "manifest states the node index actually used");
        check(js.find("bias_instantaneous_per_A_by_harmonic") != std::string::npos,
              "manifest carries the time-series bias separately from the max bias");
        check(js.find("\"bias_harmonics\": [1, 2, 3, 4]") != std::string::npos,
              "manifest states which harmonics the coefficients are indexed by");
        check(js.find("\"solver_path\": \"gpu_persistent\"") != std::string::npos,
              "manifest records which solver path produced it");
        check(js.find("\"accumulation_window\": \"[0,720)\"") != std::string::npos,
              "manifest records the accumulation window");

        // With no skin depth the budget is written as null, and a warning is issued
        Plan q;
        std::vector<std::string> w2;
        buildPlan(r, z.data(), (int)z.size(), 0.0, 0, false, q, refusal, w2);
        const std::string js2 = toJson(q, "fp", 1, "[0,1)", "cpu_simd_batch");
        check(js2.find("\"bias_max_per_A_by_harmonic\": null") != std::string::npos,
              "an unavailable budget is null, never a made-up value");
        check(!w2.empty(), "an unavailable budget also warns");
    }

    std::cout << "\n=== " << (g_checks - g_failed) << "/" << g_checks
              << " checks passed ===\n";
    if (g_failed) {
        std::cout << "FAILED: " << g_failed << " check(s)\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
