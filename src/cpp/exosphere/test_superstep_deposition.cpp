/**
 * @file test_superstep_deposition.cpp
 * @brief Tests of super-step mass conservation, the albedo step limit and the face-local refresh.
 *
 * Over a super-step each facet's emission follows its ice availability while
 * deposition is held fixed. In the consistent mode
 * (superstep_consistent_deposition, the default, called "new" in the output)
 * the deposition of each source group (sublimation, transported sputter) is
 * scaled so that it equals what the kernel retains from the step-mean emission
 * of the same step. A Newton solve with a finite-difference Jacobian finds the
 * scales of both groups together. The legacy mode holds deposition at its
 * start-of-step value, so a step in which availability falls deposits more than
 * it retains, and in linear availability mode it takes the trapezoid mean of
 * the availability. Checks:
 * (1) The exact step-mean availability (linear mode) of stepFace() equals
 * Simpson quadrature to 1e-9, including a facet that fills to pure ice
 * mid-step.
 * (2) In a synthetic depleting system without sputtering, in linear and
 * exposed-area modes, the legacy step deposits more than it retains (step
 * residual above 1e-4 of the emission), while the consistent step passes the
 * conservation audit at <= 1e-6 per step and closes
 * emitted - deposited = not redeposited - residual to 1e-12.
 * (3) The same with sputter transport (two source groups).
 * (4) The audit throws when deposition and the kernel's retention disagree by 1%.
 * (5) With constant availability (exact equilibrium, and zero flux) both modes
 * give identical bytes.
 * (6) For super-steps of 200 down to 12 epochs, the consistent totals converge
 * (each difference between successive step sizes below 0.75 of the previous)
 * and conserve at every size, while the legacy residual shrinks with the step,
 * so it is a step-size error.
 * (7) The ice inventory change equals the booked fluxes to 1e-9 (the legacy
 * trapezoid mean violates this in linear mode), deposition beyond pure ice
 * overflows the layer, and a cached kernel that deposits more than its source
 * throws.
 * (8) End to end on a km-unit ico3 body, without and with sputtering,
 * evolution_summary.txt reports a maximum step residual <= 1e-6 for the
 * consistent mode and > 1e-6 for the legacy mode.
 * (9) With albedo coupling and the albedo step limit, every albedo refresh
 * fires within 1.5 times the threshold, and the result depends much less on the
 * super-step cap.
 * (10) Masked raw transport updates reproduce a full transport call to 1e-12,
 * and the face-local albedo refresh reproduces the global refresh.
 * Exit code 0 when every check passes, 1 otherwise.
 */

#include "exosphere_physics.h"
#include "multitimescale_evolution.h"
#include "ice_layer_model.h"
#include "composition_albedo.h"
#include "ptm_exosphere_integration.h"
#include "sputtering_model.h"
#include "../mesh/mesh_utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

namespace exo = ptm::exosphere;
namespace fs = std::filesystem;

static int g_fail = 0, g_total = 0;
/// Print one PASS or FAIL line with the value and its limit, and count failures.
static void check(bool ok, const std::string& name, double value = 0.0, double limit = 0.0) {
    ++g_total;
    if (!ok) ++g_fail;
    std::printf("[%s] %-84s value=%.3e limit=%.1e\n", ok ? "PASS" : "FAIL", name.c_str(), value, limit);
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------
/// Synthetic system of 64 facets: 16 hot facets that deplete and 48 cold facets
/// that receive.
struct Sys {
    size_t n = 64;
    exo::IceLayerConfig cfg;
    std::unique_ptr<exo::IceLayerModel> model;
    std::unique_ptr<exo::IceLayerState> state;
    std::unique_ptr<exo::MultiTimescaleEvolution> mte;
    std::vector<double> areas;
};

/// One epoch, 100 Europa diurnal periods of 3.5512 d (about 355 d) [s].
static constexpr double kEpoch = 100.0 * exo::timescale_constants::EUROPA_DIURNAL_PERIOD;

/**
 * @brief Build the synthetic depleting system with its cached fluxes.
 *
 * @param consistent  superstep_consistent_deposition
 * @param area_ratio  > 0: exposed-area availability with this grain ratio. 0: linear.
 * @param two         Sputter transport as a second source group
 * @param max_step    Maximum super-step in epochs (0 = none)
 * @return The system with its evolution, state and cached diurnal averages.
 */
static Sys makeSys(bool consistent, double area_ratio, bool two, int max_step = 0) {
    Sys s;
    s.cfg.thermal_skin_depth = 0.05;
    s.model = std::make_unique<exo::IceLayerModel>(s.n, s.cfg);
    if (area_ratio > 0.0) s.model->setExposedAreaGrainRatio(area_ratio);
    s.state = std::make_unique<exo::IceLayerState>(s.n);
    std::vector<double> conc(s.n), sub(s.n), sput(s.n);
    s.areas.resize(s.n);
    const double M = s.model->getMaxIceMassPerArea();
    for (size_t i = 0; i < s.n; ++i) {
        s.areas[i] = 1.0e6 * (1.0 + 0.01 * static_cast<double>(i));
        const bool hot = i < 16;
        conc[i] = hot ? 0.10 + 0.01 * static_cast<double>(i) : 0.30;
        // Hot facets: depletion time M/E = 4.6e9 (1 + 0.1 i) s, 146 yr for
        // facet 0. Cold facets: negligible emission.
        sub[i] = hot ? M / (4.6e9 * (1.0 + 0.1 * static_cast<double>(i))) : 1e-15;
        sput[i] = two ? 0.2 * sub[i] + 1e-14 : 0.0;
    }
    s.model->initializeFromConcentrations(*s.state, conc);
    exo::MultiTimescaleConfig mc;
    mc.superstep_consistent_deposition = consistent;
    mc.max_superstep_epochs = max_step;
    s.mte = std::make_unique<exo::MultiTimescaleEvolution>(s.n, mc);
    // Sputtered H2O: 0.765 transported, 0.2208 escapes, the rest to the reservoir
    const double share = 0.765;
    if (two) s.mte->setSputterPartition(share, 0.2208, 1.0 - share - 0.2208);

    // Emission at cache time (scaled by availability) and a kernel that
    // redeposits 90% of what it retains on the cold facets and 10% on the hot
    // ones, retaining rho = 1 - 1e-3 of the sublimation (the rest is Jeans
    // escape) and the transported share of the sputtering
    auto& d = s.mte->getMutableDiurnalAverages();
    double S = 0.0, P = 0.0, w_hot = 0.0, w_cold = 0.0;
    for (size_t i = 0; i < s.n; ++i) {
        const double f = s.model->getIceAvailabilityFactor(*s.state, i);
        S += sub[i] * f * s.areas[i];
        P += sput[i] * f * s.areas[i];
        (i < 16 ? w_hot : w_cold) += s.areas[i];
    }
    const double rho = 1.0 - 1e-3;
    for (size_t i = 0; i < s.n; ++i) {
        const double share_i = (i < 16) ? 0.1 / w_hot : 0.9 / w_cold;  // per m^2
        const double ds = rho * S * share_i, dp = share * P * share_i;
        d.avg_sublimation_flux[i] = sub[i] * s.model->getIceAvailabilityFactor(*s.state, i);
        d.avg_sputtering_flux[i] = sput[i] * s.model->getIceAvailabilityFactor(*s.state, i);
        if (two) {
            d.avg_deposition_sublimation_flux[i] = ds;
            d.avg_deposition_sputter_flux[i] = dp;
            d.avg_deposition_flux[i] = ds + dp;
        } else {
            d.avg_deposition_flux[i] = ds;
        }
    }
    s.mte->cacheBaseFluxesUnscaled(*s.model, *s.state, sub, sput, s.areas, 0);
    return s;
}

/// Advance total_epochs as runMultiTimescaleSimulation does: rescale the cached
/// fluxes, one epoch, then a super-step of up to superstep - 1 epochs.
static void runSys(Sys& s, int total_epochs, int superstep) {
    int e = 0;
    while (e < total_epochs) {
        s.mte->applyScaledFluxes(*s.model, *s.state, s.areas);
        s.mte->evolveEpoch(*s.model, *s.state, s.areas, kEpoch);
        int extra = std::min(superstep - 1, total_epochs - e - 1);
        if (extra > 0) s.mte->evolveEpoch(*s.model, *s.state, s.areas, kEpoch * extra);
        e += 1 + std::max(0, extra);
    }
}

// ---------------------------------------------------------------------------
/// (1) Step-mean availability of stepFace() against Simpson quadrature of
/// f(t) = min(1, f_eq + (f0 - f_eq) exp(-A t)), the solution of df/dt = B - A f
/// with f_eq = B/A, for a depleting, a recovering and a filling facet. The
/// legacy trapezoid mean must be off by more than 1e-3 (control), and both
/// modes must reach the same end state to 1e-13.
static void test_exact_linear_mean() {
    std::printf("\n(1) exact step-mean availability (linear mode) vs quadrature\n");
    exo::IceLayerConfig cfg;
    exo::IceLayerModel m(1, cfg);
    exo::MultiTimescaleEvolution mte(1);
    struct Case { double c0, A, B, dt; const char* tag; };
    const Case cases[] = {
        {0.20, 1e-9, 2e-10, 3e9, "depleting toward f_eq = 0.2"},
        {0.60, 1e-9, 8e-10, 3e9, "recovering toward f_eq = 0.8"},
        {0.30, 1e-9, 1.6e-9, 3e9, "fills to pure ice mid-step (f_eq = 1.6)"},
    };
    for (const auto& c : cases) {
        const auto st = mte.stepFace(m, c.c0, c.A, c.B, c.dt, true);
        const auto tr = mte.stepFace(m, c.c0, c.A, c.B, c.dt, false);
        // Composite Simpson on f(t) = min(1, f_eq + (f0 - f_eq) exp(-A t)).
        const int K = 200000;
        const double f0 = 1.0 - c.c0, feq = c.B / c.A, h = c.dt / K;
        auto f = [&](double t) { return std::min(1.0, feq + (f0 - feq) * std::exp(-c.A * t)); };
        double q = f(0.0) + f(c.dt);
        for (int k = 1; k < K; ++k) q += (k % 2 ? 4.0 : 2.0) * f(k * h);
        q *= h / 3.0 / c.dt;
        check(std::abs(st.mean_avail - q) < 1e-9, std::string("exact mean = quadrature: ") + c.tag,
              std::abs(st.mean_avail - q), 1e-9);
        check(std::abs(tr.mean_avail - q) > 1e-3, std::string("legacy trapezoid is off (control): ") + c.tag,
              std::abs(tr.mean_avail - q), 1e-3);
        check(std::abs(std::max(0.0, st.nonice_new) - std::max(0.0, tr.nonice_new)) < 1e-13,
              std::string("end state agrees with the legacy closed form: ") + c.tag,
              std::abs(std::max(0.0, st.nonice_new) - std::max(0.0, tr.nonice_new)), 1e-13);
    }
}

/// (2) and (3) The depleting system over 400 epochs in super-steps of 50, legacy
/// against consistent. area_ratio and two as in makeSys.
static void test_depleting(double area_ratio, bool two) {
    const std::string mode = std::string(area_ratio > 0.0 ? "exposed-area" : "linear") +
                             (two ? ", sputter transport" : ", sputtering OFF");
    std::printf("\n(%d) depleting system (%s): legacy fails, new passes\n", two ? 3 : 2, mode.c_str());
    Sys old = makeSys(false, area_ratio, two), neu = makeSys(true, area_ratio, two);
    runSys(old, 400, 50);
    std::string err;
    try { runSys(neu, 400, 50); } catch (const std::exception& e) { err = e.what(); }
    check(err.empty(), "new: every step passes the audit (it throws otherwise)" + (err.empty() ? "" : ": " + err));
    const auto& so = old.mte->getStatistics();
    const auto& sn = neu.mte->getStatistics();
    const double emit_o = so.total_sublimated_mass + so.total_sputtered_mass;
    const double emit_n = sn.total_sublimated_mass + sn.total_sputtered_mass;
    check(so.max_step_residual_rel > 1e-4, "legacy: a step deposits more than it retains from its emission",
          so.max_step_residual_rel, 1e-4);
    check(so.total_step_residual_mass > 1e-4 * emit_o, "legacy: cumulative deposition EXCEEDS retained emission",
          so.total_step_residual_mass / emit_o, 1e-4);
    check(sn.max_step_residual_rel <= 1e-6, "new: max |step residual| / emitted <= 1e-6",
          sn.max_step_residual_rel, 1e-6);
    check(std::abs(sn.total_step_residual_mass) <= 1e-9 * emit_n, "new: cumulative residual / emitted <= 1e-9",
          std::abs(sn.total_step_residual_mass) / emit_n, 1e-9);
    const double lhs = emit_n - sn.total_deposited_mass;
    const double rhs = sn.total_not_redeposited_mass - sn.total_step_residual_mass;
    check(std::abs(lhs - rhs) <= 1e-12 * emit_n, "new: emitted - deposited = not redeposited - residual",
          std::abs(lhs - rhs) / emit_n, 1e-12);
    check(sn.total_deposited_mass <= emit_n - sn.total_not_redeposited_mass + 1e-6 * emit_n,
          "new: deposited <= emitted - (Jeans + escape + reservoir)",
          (sn.total_deposited_mass - (emit_n - sn.total_not_redeposited_mass)) / emit_n, 1e-6);
    check(sn.step_solver_max_iterations <= 8, "new: Newton converges in <= 8 iterations",
          sn.step_solver_max_iterations, 8);
    if (two) {
        const double fates = sn.total_sputter_redeposited_mass + sn.total_sputter_escaped_mass +
                             sn.total_sputter_reservoir_mass;
        check(std::abs(fates / sn.total_sputtered_mass - 1.0) < 1e-6,
              "new: sputter redeposited + escaped + reservoir = gross (cumulative)",
              std::abs(fates / sn.total_sputtered_mass - 1.0), 1e-6);
    }
}

/// (4) Booked retention lowered by 1% must make the step audit throw.
static void test_audit_throws() {
    std::printf("\n(4) the audit throws when deposition disagrees with the kernel's retention\n");
    Sys s = makeSys(true, 0.0, false);
    // Book 1% less retention than the deposition pattern carries.
    s.mte->getMutableDiurnalAverages().total_base_deposition *= 0.99;
    bool threw = false;
    std::string what;
    try { runSys(s, 10, 5); } catch (const std::runtime_error& e) { threw = true; what = e.what(); }
    check(threw && what.find("step conservation audit failed") != std::string::npos,
          "tampered retention -> std::runtime_error (step conservation audit)");
}

/// True if the composition, ice mass and cumulative fields of a and b have
/// identical bytes.
static bool sameState(const Sys& a, const Sys& b) {
    auto eq = [](const std::vector<double>& x, const std::vector<double>& y) {
        return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(double)) == 0;
    };
    return eq(a.state->nonice_concentration, b.state->nonice_concentration) &&
           eq(a.state->ice_mass, b.state->ice_mass) &&
           eq(a.state->cumulative_sublimated, b.state->cumulative_sublimated) &&
           eq(a.state->cumulative_deposited, b.state->cumulative_deposited) &&
           eq(a.state->cumulative_sputtered, b.state->cumulative_sputtered);
}

/// (5) Uniform 50% non-ice with every facet redepositing what it emits, and a
/// zero-flux case: both modes give identical bytes over 300 epochs, and the
/// consistent solve accepts the start-of-step scale without iterating.
static void test_constant_availability() {
    std::printf("\n(5) constant availability: new step bit-identical to the legacy step\n");
    for (int zero = 0; zero < 2; ++zero) {
        Sys r[2];
        for (int k = 0; k < 2; ++k) {
            Sys& s = r[k];
            s.cfg.thermal_skin_depth = 0.05;
            s.model = std::make_unique<exo::IceLayerModel>(s.n, s.cfg);
            s.state = std::make_unique<exo::IceLayerState>(s.n);
            s.model->initializeFromConcentrations(*s.state, std::vector<double>(s.n, 0.5));
            exo::MultiTimescaleConfig mc;
            mc.superstep_consistent_deposition = (k == 1);
            s.mte = std::make_unique<exo::MultiTimescaleEvolution>(s.n, mc);
            s.areas.assign(s.n, 0.0);
            std::vector<double> sub(s.n), sput(s.n, 0.0);
            auto& d = s.mte->getMutableDiurnalAverages();
            for (size_t i = 0; i < s.n; ++i) {
                s.areas[i] = 1e6 * (1.0 + 0.01 * static_cast<double>(i));
                // Each facet redeposits what it emits, so f0 = 0.5 is the equilibrium
                sub[i] = zero ? 0.0 : 1e-9 * (1.0 + 0.1 * static_cast<double>(i));
                d.avg_sublimation_flux[i] = sub[i] * 0.5;
                d.avg_deposition_flux[i] = sub[i] * 0.5;
            }
            s.mte->cacheBaseFluxesUnscaled(*s.model, *s.state, sub, sput, s.areas, 0);
            runSys(s, 300, 60);
        }
        const std::string tag = zero ? "zero flux" : "exact equilibrium";
        check(sameState(r[0], r[1]), "state + cumulative fields byte-identical: " + tag);
        check(r[1].mte->getStatistics().step_solver_max_iterations == 0,
              "start-of-step scale accepted without iterating: " + tag,
              r[1].mte->getStatistics().step_solver_max_iterations, 0);
    }
}

/// (6) Super-steps of 200, 100, 50, 25 and 12 epochs over 800 epochs
/// (exposed-area mode, sputter transport). The consistent deposited total must
/// converge (successive differences shrink below 0.75 of the previous, last
/// change below 1e-3 relative), and the legacy residual must fall by more than
/// a factor of 2 from the longest to the shortest step.
static void test_refinement() {
    std::printf("\n(6) super-step refinement (exposed-area mode, sputter transport, 800 epochs)\n");
    const int steps[] = {200, 100, 50, 25, 12};
    double dep_new[5], sub_new[5], res_old[5], dep_old[5];
    for (int k = 0; k < 5; ++k) {
        Sys a = makeSys(true, 2.0, true), b = makeSys(false, 2.0, true);
        runSys(a, 800, steps[k]);
        runSys(b, 800, steps[k]);
        const auto& sa = a.mte->getStatistics();
        const auto& sb = b.mte->getStatistics();
        dep_new[k] = sa.total_deposited_mass;
        sub_new[k] = sa.total_sublimated_mass;
        dep_old[k] = sb.total_deposited_mass;
        res_old[k] = sb.total_step_residual_mass / (sb.total_sublimated_mass + sb.total_sputtered_mass);
        std::printf("    step %3d: new deposited %.9e sublimated %.9e max|res| %.1e | legacy deposited %.9e "
                    "residual %.3e\n", steps[k], dep_new[k], sub_new[k], sa.max_step_residual_rel, dep_old[k],
                    res_old[k]);
        check(sa.max_step_residual_rel <= 1e-6, "new conserves at step " + std::to_string(steps[k]),
              sa.max_step_residual_rel, 1e-6);
    }
    for (int k = 1; k < 4; ++k) {
        const double d1 = std::abs(dep_new[k] - dep_new[k - 1]), d2 = std::abs(dep_new[k + 1] - dep_new[k]);
        check(d2 < 0.75 * d1, "new deposited: Cauchy difference shrinks, step " + std::to_string(steps[k + 1]),
              d2 / d1, 0.75);
    }
    check(std::abs(dep_new[4] / dep_new[3] - 1.0) < 1e-3, "new deposited: last halving moves it < 1e-3",
          std::abs(dep_new[4] / dep_new[3] - 1.0), 1e-3);
    check(res_old[0] > 2.0 * res_old[4] && res_old[4] > 0.0,
          "legacy residual shrinks with the step (a step-size artifact)", res_old[0] / res_old[4], 2.0);
}

/// (7) Ice inventory against the booked fluxes, layer overflow on a pure-ice
/// facet, and the check on a cached kernel that deposits more than its source.
static void test_inventory() {
    std::printf("\n(7) ice inventory = booked fluxes\n");
    Sys neu = makeSys(true, 0.0, false), old = makeSys(false, 0.0, false);
    runSys(neu, 400, 50);
    runSys(old, 400, 50);
    check(neu.mte->getStatistics().max_inventory_error_rel < 1e-9, "new (linear): state change = booked fluxes",
          neu.mte->getStatistics().max_inventory_error_rel, 1e-9);
    check(old.mte->getStatistics().max_inventory_error_rel > 1e-4,
          "legacy trapezoid (linear): booked emission disagrees with the state change (control)",
          old.mte->getStatistics().max_inventory_error_rel, 1e-4);
    // A pure-ice facet that receives more than it emits overflows the layer.
    // Facet 0 (half ice) emits, and the kernel puts all of it (rho = 1) on
    // facet 1 (pure ice). Overflow = (step deposition - emission) x area x dt
    // on facet 1, to 1e-12 relative.
    for (double r : {0.0, 2.0}) {
        exo::IceLayerConfig cfg;
        cfg.thermal_skin_depth = 0.05;
        exo::IceLayerModel m(2, cfg);
        if (r > 0.0) m.setExposedAreaGrainRatio(r);
        exo::IceLayerState st(2);
        m.initializeFromConcentrations(st, {0.5, 0.0});
        exo::MultiTimescaleEvolution e(2);
        const double E0 = 1e-8, E1 = 1e-10, dt = 5 * kEpoch;
        std::vector<double> sub = {E0, E1}, sput = {0.0, 0.0}, areas = {2e6, 1e6};
        auto& d = e.getMutableDiurnalAverages();
        double S = 0.0;
        for (int i = 0; i < 2; ++i) {
            d.avg_sublimation_flux[i] = sub[i] * m.getIceAvailabilityFactor(st, i);
            S += d.avg_sublimation_flux[i] * areas[i];
        }
        d.avg_deposition_flux[0] = 0.0;
        d.avg_deposition_flux[1] = S / areas[1];
        e.cacheBaseFluxesUnscaled(m, st, sub, sput, areas, 0);
        e.evolveEpoch(m, st, areas, dt);
        const double want = (e.getStepDepositionFlux()[1] - E1) * areas[1] * dt;
        const double got = e.getStatistics().total_layer_overflow_mass;
        check(want > 0.0 && std::abs(got / want - 1.0) < 1e-12 && st.nonice_concentration[1] == 0.0,
              std::string("pure-ice overflow = (step deposition - emission) x area x dt (") +
              (r > 0 ? "exposed-area" : "linear") + ")", std::abs(got / want - 1.0), 1e-12);
        check(e.getStatistics().max_step_residual_rel <= 1e-6, std::string("... and the step conserves (") +
              (r > 0 ? "exposed-area" : "linear") + ")", e.getStatistics().max_step_residual_rel, 1e-6);
    }
    // A cached kernel that deposits more than its source must throw
    {
        Sys s = makeSys(true, 0.0, false);
        auto& d = s.mte->getMutableDiurnalAverages();
        d.total_base_deposition = 1.01 * d.total_base_emission;
        bool threw = false;
        try { runSys(s, 2, 1); } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("exceeds its source") != std::string::npos;
        }
        check(threw, "cached deposition > its source -> std::runtime_error");
    }
    Sys area = makeSys(true, 2.0, true);
    runSys(area, 400, 50);
    check(area.mte->getStatistics().max_inventory_error_rel < 1e-9, "new (exposed-area): state change = booked",
          area.mte->getStatistics().max_inventory_error_rel, 1e-9);
}

// ---------------------------------------------------------------------------
// End-to-end runs on a synthetic body

/// Icosphere of 20 4^levels facets on a sphere of the given radius, built as in
/// test_sputter_mass_accounting.cpp.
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

static const int kNt = 8;  // temperature frames per diurnal cycle
/// Synthetic thermal output, T = 150 + dT - 70 |sin(lat)| + 8 cos(2 pi t/kNt + 0.37 f)
/// [K] for frame t and facet f.
static void writeThermal(const fs::path& dir, const ptm::Mesh& mesh, double dT = 0.0) {
    fs::create_directories(dir / "temperature");
    const size_t n = mesh.faces.size();
    for (int t = 0; t < kNt; ++t) {
        std::vector<float> T(n);
        for (size_t f = 0; f < n; ++f) {
            const auto& fc = mesh.faces[f];
            double c[3] = {0.0, 0.0, 0.0};
            for (int k = 0; k < 3; ++k)
                for (int j = 0; j < 3; ++j) c[j] += mesh.vertices[fc[k]][j] / 3.0;
            const double mu = std::abs(c[2]) / std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
            T[f] = static_cast<float>(150.0 + dT - 70.0 * mu + 8.0 * std::cos(2.0 * M_PI * t / kNt + 0.37 * f));
        }
        std::ostringstream fn;
        fn << (dir / "temperature").string() << "/temperature_" << std::setfill('0') << std::setw(4) << t << ".bin";
        std::ofstream o(fn.str(), std::ios::binary);
        const uint32_t c = static_cast<uint32_t>(n);
        o.write(reinterpret_cast<const char*>(&c), sizeof(c));
        o.write(reinterpret_cast<const char*>(T.data()), static_cast<std::streamsize>(n * sizeof(float)));
    }
}

/// Number that follows key in text, NaN if key is absent.
static double summaryValue(const std::string& text, const std::string& key) {
    const size_t p = text.find(key);
    if (p == std::string::npos) return std::nan("");
    return std::stod(text.substr(p + key.size()));
}

/// One end-to-end run: completion, error text, cumulative step residual [kg],
/// maximum step residual relative to emission, and emitted mass [kg], all from
/// evolution_summary.txt.
struct E2E { bool ok = false; std::string err; double residual = NAN, max_rel = NAN, emitted = NAN; };
/// 2000 epochs of 100 diurnal cycles on a km-unit ico3 body (export every 500),
/// with sputtering at rate_scale 50 or without, in the given deposition mode.
static E2E runEndToEnd(bool sputtering, bool consistent) {
    E2E r;
    char tmpl[] = "/tmp/test_superstep_deposition_XXXXXX";
    const char* dd = mkdtemp(tmpl);
    if (!dd) { r.err = "mkdtemp"; return r; }
    const fs::path root(dd);
    const ptm::Mesh mesh = make_icosphere(3, 1560.8);
    writeThermal(root / "thermal", mesh);
    auto integ = std::make_unique<exo::PTMExosphereIntegration>((root / "out").string());
    integ->setShowProgress(false);
    integ->setMesh(std::make_shared<ptm::Mesh>(mesh));
    integ->setSuperstepConsistentDeposition(consistent);
    std::streambuf* old = std::cout.rdbuf();
    std::streambuf* olde = std::cerr.rdbuf();
    std::ostringstream sink;
    std::cout.rdbuf(sink.rdbuf());
    std::cerr.rdbuf(sink.rdbuf());
    bool ok = integ->loadTemperatureData((root / "thermal").string(), kNt);
    integ->enableIceLayerModel(0.05);
    try {
        if (sputtering) {
            exo::SputteringConfig sc;
            sc.rate_scale = 50.0;
            integ->enableSputtering(sc);
        }
        if (ok) integ->runMultiTimescaleSimulation(2000, 100, 500);
    } catch (const std::exception& e) {
        r.err = e.what();
    }
    std::cout.rdbuf(old);
    std::cerr.rdbuf(olde);
    r.ok = ok && r.err.empty();
    std::ifstream in(root / "out" / "evolution_summary.txt");
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string s = ss.str();
    r.residual = summaryValue(s, "Step residual (deposited - retained emission): ");
    const size_t p = s.find("; max per step ", s.find("Step residual"));
    if (p != std::string::npos) r.max_rel = std::stod(s.substr(p + 15));
    r.emitted = summaryValue(s, "Total sublimated: ") + summaryValue(s, "Total sputtered: ");
    fs::remove_all(root);
    return r;
}

/// (8) Both modes end to end, without and with sputtering.
static void test_end_to_end() {
    std::printf("\n(8) end to end: --multiscale on a synthetic ico3 body\n");
    for (int sp = 0; sp < 2; ++sp) {
        const std::string tag = sp ? "sputtering ON" : "sputtering OFF";
        const E2E n = runEndToEnd(sp == 1, true);
        const E2E o = runEndToEnd(sp == 1, false);
        check(n.ok, "new run completes (" + tag + ")" + (n.err.empty() ? "" : ": " + n.err));
        check(o.ok, "legacy run completes (" + tag + ")" + (o.err.empty() ? "" : ": " + o.err));
        check(std::isfinite(n.max_rel) && n.max_rel <= 1e-6, "new: summary max step residual <= 1e-6 (" + tag + ")",
              n.max_rel, 1e-6);
        check(std::isfinite(o.max_rel) && o.max_rel > 1e-6, "legacy: summary max step residual > 1e-6 (" + tag + ")",
              o.max_rel, 1e-6);
        check(std::isfinite(o.residual) && o.residual > 0.0, "legacy: cumulative deposition exceeds retained (" + tag + ")",
              o.residual / o.emitted, 0.0);
    }
}

// ---------------------------------------------------------------------------
// (9) With albedo coupling, the albedo step limit ends a super-step when a
// facet's albedo would cross the refresh threshold, so a refresh is late by at
// most one epoch's albedo change and the result depends much less on the
// super-step cap.
static double kLimiterDT = -22.0;  // 22 K cooler: one epoch moves the albedo far below threshold
/// One limiter run: completion, error text, maximum albedo deviation at a
/// refresh, maximum final non-ice concentration, total sublimated [kg], and the
/// final concentration of every facet.
struct LimRun { bool ok = false; std::string err; double max_dev = NAN, max_c = NAN, sub = NAN;
                std::vector<double> conc; };
/**
 * @brief Albedo-coupled multiscale run on the cooler km-unit ico3 body.
 *
 * @param limit       Albedo step limit on or off
 * @param cap         Maximum super-step in epochs (0 = none)
 * @param epochs      Epochs of 100 diurnal cycles, final state exported only
 * @param local_mode  Non-zero: face-local albedo refresh
 * @param tol         Local refresh tolerance
 * @param fraction    Local refresh fraction
 * @return Completion, error text, largest albedo deviation at a refresh, final
 *         concentrations and sublimated total.
 */
static LimRun runLimiter(bool limit, int cap, int epochs, int local_mode = 0, double tol = 1e-3,
                         double fraction = 0.0) {
    LimRun r;
    char tmpl[] = "/tmp/test_superstep_limiter_XXXXXX";
    const char* dd = mkdtemp(tmpl);
    if (!dd) { r.err = "mkdtemp"; return r; }
    const fs::path root(dd);
    const ptm::Mesh mesh = make_icosphere(3, 1560.8);
    writeThermal(root / "thermal", mesh, kLimiterDT);
    auto integ = std::make_unique<exo::PTMExosphereIntegration>((root / "out").string());
    integ->setShowProgress(false);
    integ->setMesh(std::make_shared<ptm::Mesh>(mesh));
    integ->setAlbedoStepLimit(limit);
    if (cap > 0) integ->setMaxSuperstepEpochs(cap);
    integ->setLocalAlbedoRefresh(local_mode != 0, tol, fraction);
    std::streambuf* old = std::cout.rdbuf();
    std::streambuf* olde = std::cerr.rdbuf();
    std::ostringstream sink;
    std::cout.rdbuf(sink.rdbuf());
    std::cerr.rdbuf(sink.rdbuf());
    bool ok = integ->loadTemperatureData((root / "thermal").string(), kNt);
    integ->enableIceLayerModel(0.05);
    try {
        // A = 0.65 (1 - c) + 0.10 c (CompositionAlbedoConfig defaults), so the
        // initial c = 0.05 gives A = 0.6225, the thermal albedo set here
        ok = ok && integ->setThermalAlbedoUniform(0.6225, "uniform 0.6225 (test)") &&
             integ->enableAlbedoCoupling(exo::CompositionAlbedoConfig());
        if (ok) integ->runMultiTimescaleSimulation(epochs, 100, 0);
    } catch (const std::exception& e) {
        r.err = e.what();
    }
    std::cout.rdbuf(old);
    std::cerr.rdbuf(olde);
    r.ok = ok && r.err.empty();
    std::ifstream in(root / "out" / "evolution_summary.txt");
    std::stringstream ss;
    ss << in.rdbuf();
    r.max_dev = summaryValue(ss.str(), "Max albedo deviation at a refresh: ");
    r.sub = summaryValue(ss.str(), "Total sublimated: ");
    double c = 0.0;
    for (size_t i = 0; i < mesh.faces.size(); ++i) {
        const double ci = 1.0 - integ->getIceAvailabilityFactor(static_cast<int>(i));
        r.conc.push_back(ci);
        c = std::max(c, ci);
    }
    r.max_c = c;
    fs::remove_all(root);
    return r;
}

/// (9) 3000 epochs with the limiter on (cap none, 100, 25) and off (cap none,
/// 25). Limiter off (control): a refresh fires beyond the 1.5 times the threshold
/// that the limiter guarantees, and the maximum non-ice concentration moves by
/// more than 1e-3 with the cap.
/// Limiter on: every refresh within 1.5 times the threshold, the cap dependence
/// cut by more than a factor of 4, and sublimated totals within 1% across caps.
static void test_albedo_step_limiter() {
    std::printf("\n(9) albedo step limiter: refresh never late, step-size independent\n");
    const int E = 3000;
    const double thr = exo::CompositionAlbedoConfig().albedo_update_threshold;
    LimRun on0 = runLimiter(true, 0, E), on1 = runLimiter(true, 100, E), on2 = runLimiter(true, 25, E);
    LimRun off0 = runLimiter(false, 0, E), off2 = runLimiter(false, 25, E);
    for (const auto* r : {&on0, &on1, &on2, &off0, &off2}) {
        check(r->ok, "run completes" + (r->err.empty() ? "" : ": " + r->err));
    }
    std::printf("    limiter on:  max step none/100/25: max non-ice %.6f %.6f %.6f, max dev at refresh %.4e %.4e %.4e\n",
                on0.max_c, on1.max_c, on2.max_c, on0.max_dev, on1.max_dev, on2.max_dev);
    std::printf("    limiter off: max step none/25:     max non-ice %.6f %.6f, max dev at refresh %.4e %.4e\n",
                off0.max_c, off2.max_c, off0.max_dev, off2.max_dev);
    check(off0.max_dev > 1.5 * thr, "limiter off (control): a refresh fires past the 1.5 x threshold bound", off0.max_dev / thr, 1.5);
    check(on0.max_dev < 1.5 * thr, "limiter on: every refresh fires within 1.5 x threshold", on0.max_dev / thr, 1.5);
    const double d_on = std::abs(on0.max_c - on2.max_c), d_off = std::abs(off0.max_c - off2.max_c);
    check(d_off > 1e-3, "limiter off (control): max non-ice depends on the super-step cap", d_off, 1e-3);
    check(d_on < 0.25 * d_off, "limiter on: cap dependence of max non-ice cut by > 4x", d_on / d_off, 0.25);
    check(std::abs(on0.sub / on2.sub - 1.0) < 0.01, "limiter on: cumulative sublimated agrees within 1% across caps",
          std::abs(on0.sub / on2.sub - 1.0), 0.01);
}

/// (10) The transport is linear per source up to the row-bias correction and the
/// mass fix, so raw sums updated by the masked difference of two source fields
/// and then finalized reproduce a full call on the new field (to 1e-12 of the
/// peak). The face-local refresh reproduces the global refresh to 1e-9 at
/// tolerance 0 and fraction 0, and to 1e-3 at tolerance 1e-2.
static void test_local_refresh() {
    std::printf("\n(10) face-local refresh\n");
    const double R = exo::constants::EUROPA_RADIUS;
    const ptm::Mesh m = make_icosphere(3, R);
    const size_t n = m.faces.size();
    std::vector<std::array<double, 3>> ctr(n);
    std::vector<double> area(n);
    for (size_t f = 0; f < n; ++f) {
        const auto& a = m.vertices[m.faces[f][0]];
        const auto& b = m.vertices[m.faces[f][1]];
        const auto& c = m.vertices[m.faces[f][2]];
        for (int k = 0; k < 3; ++k) ctr[f][k] = (a[k] + b[k] + c[k]) / 3.0;
        const double e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const double cx = e1[1] * e2[2] - e1[2] * e2[1], cy = e1[2] * e2[0] - e1[0] * e2[2], cz = e1[0] * e2[1] - e1[1] * e2[0];
        area[f] = 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
    }
    std::vector<double> T1(n), e1(n), T2, e2;
    for (size_t f = 0; f < n; ++f) {
        T1[f] = 110.0 + 25.0 * std::cos(0.37 * f);
        e1[f] = (f % 5 == 0) ? 0.0 : area[f] * 1e-12 * (1.0 + std::sin(0.11 * f));
    }
    T2 = T1; e2 = e1;
    std::vector<char> mask(n, 0);
    for (size_t f = 0; f < n; f += 7) { mask[f] = 1; T2[f] *= 1.03; e2[f] = e1[f] * 1.7 + area[f] * 1e-13; }
    std::streambuf* old = std::cout.rdbuf();
    std::ostringstream sink;
    std::cout.rdbuf(sink.rdbuf());
    exo::BallisticTransport bt;
    std::vector<double> d_full2, d_full1, raw1, cal1, r_new, r_old, c_new, c_old, d_loc;
    exo::TransportCallOptions o1;
    o1.raw_out = &raw1;
    o1.calibration_out = &cal1;
    bt.computeTransportProduct(ctr, area, T1, e1, d_full1, 1e-10, o1);
    bt.computeTransportProduct(ctr, area, T2, e2, d_full2, 1e-10);
    exo::TransportCallOptions om;
    om.source_mask = &mask;
    om.raw = true;
    om.calibration_out = &c_new;
    bt.computeTransportProduct(ctr, area, T2, e2, r_new, 1e-10, om);
    om.calibration_out = &c_old;
    bt.computeTransportProduct(ctr, area, T1, e1, r_old, 1e-10, om);
    std::cout.rdbuf(old);
    // Update the raw and calibration sums of field 1 by the masked sources' change
    for (size_t j = 0; j < n; ++j) { raw1[j] += r_new[j] - r_old[j]; cal1[j] += c_new[j] - c_old[j]; }
    exo::BallisticTransport::finalizeTransport(area, raw1, cal1, d_loc);
    double worst = 0.0, dmax = 0.0;
    for (size_t j = 0; j < n; ++j) dmax = std::max(dmax, std::abs(d_full2[j]));
    for (size_t j = 0; j < n; ++j) worst = std::max(worst, std::abs(d_loc[j] - d_full2[j]) / dmax);
    check(worst < 1e-12, "masked raw update + finalize = full transport of the updated field", worst, 1e-12);

    // End to end on the albedo-coupled synthetic body (limiter test body).
    const int E = 3000;
    LimRun g = runLimiter(true, 0, E, 0), l0 = runLimiter(true, 0, E, 1, 0.0, 0.0),
           ld = runLimiter(true, 0, E, 1, 1e-2, 0.0);
    check(g.ok && l0.ok && ld.ok, "global, local exact, local default runs complete" +
          (g.err + l0.err + ld.err).substr(0, 120));
    double d0 = 0.0, dd = 0.0;
    for (size_t i = 0; i < g.conc.size() && i < l0.conc.size() && i < ld.conc.size(); ++i) {
        d0 = std::max(d0, std::abs(l0.conc[i] - g.conc[i]));
        dd = std::max(dd, std::abs(ld.conc[i] - g.conc[i]));
    }
    std::printf("    max |c_local - c_global|: exact (tol 0, fraction 0) %.3e, default (tol 1e-2, fraction 0) "
                "%.3e (max c %.4f / %.4f)\n", d0, dd, g.max_c, ld.max_c);
    check(d0 < 1e-9, "local refresh, tol 0 and fraction 0 = global refresh (final concentrations)", d0, 1e-9);
    check(dd < 1e-3, "local refresh, defaults: final concentrations within 1e-3 of global", dd, 1e-3);
    check(ld.max_dev < 1.5 * exo::CompositionAlbedoConfig().albedo_update_threshold,
          "local refresh, defaults: every refresh within 1.5 x threshold", ld.max_dev / 0.01, 1.5);
}

int main() {
    std::printf("=== test_superstep_deposition ===\n");
    test_exact_linear_mean();
    test_depleting(0.0, false);
    test_depleting(2.0, false);
    test_depleting(0.0, true);
    test_depleting(2.0, true);
    test_audit_throws();
    test_constant_availability();
    test_refinement();
    test_inventory();
    test_end_to_end();
    test_albedo_step_limiter();
    test_local_refresh();
    std::printf("\n%d/%d checks passed\n", g_total - g_fail, g_total);
    return g_fail == 0 ? 0 : 1;
}
