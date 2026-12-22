/**
 * @file test_eq_certify.cpp
 * @brief Test of the equilibration certificate eqCertifyColumn() on columns with known answers.
 *
 * The certificate scores the flux residual r_c = qbar_c - Qb at the cut depth,
 * converted to kelvin (eq_certificate.h). The test builds a Moon column through
 * thermal::Profile (m = 10, n = 15, b = 32) and checks, with Qb read from each
 * state:
 *
 *     Gate 6  eqQbFromState() returns the Qb the column was built with, to a
 *             relative 1e-12.
 *     Gate 1  The zero-forcing steady profile, eps sigma T0^4 = Qb and
 *             T[j+1] = T[j] + Qb dz[j]/k[j], carries q = Qb at every link
 *             above the bottom link to a relative 1e-12, and certifies: Pass
 *             on the diurnal maximum and mean, E_max < 1e-6 K.
 *     Gate 2  An isothermal column at T0 fails, with r_c = -Qb to a relative
 *             1e-14, E_max = Qb/(4 eps sigma T0^3) to a relative 1e-12, and
 *             the Qb of the state equal to the built Qb to a relative 1e-12.
 *     Gate 4  On that column the layers below the cut warm, dTbar/dt > 0,
 *             from C_below dTbar/dt = Qb - qbar_c = -r_c.
 *     Gate 3  A column whose state does not change between two passes passes
 *             an increment test (largest change 0 K) and is not certified.
 *     Gate 5  The cut z_c = min(5 delta_ref, z_max/2) reports the clamp for
 *             the annual skin depth and not for the diurnal one, never lands
 *             on the bottom link n-2, and stays within links 1 to n-3 for
 *             delta_ref = 1e6 m.
 *     Gate 7  On a duty cycle the harmonic mean of h gives E_mean more than
 *             1.5 times the arithmetic one, and the bracket [h_lower, h_upper]
 *             contains the harmonic result.
 *     Gate 8  A single snapshot of a forced column is Indeterminate. With a
 *             flux bound of 1e-6 W m^-2 or a true cycle mean it passes.
 *
 * The program then prints the census summary for 700 dark settled and 300 lit
 * unsettled columns. Runs on the CPU, with no mesh. Exit status 0 and the line
 * "[test_eq_certify] PASS" when every gate holds.
 */
#include "../thermal/eq_certificate.h"
#include "../thermal/thermal_model.h"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

namespace {

const double kSigma = ptm::kStefanBoltzmann;

/// Column under test: grid, state and properties, node 0 at the surface.
/// Built through thermal::Profile, so the test uses the engine's grid and
/// property model rather than a copy of them.
struct Column {
    thermal::Planet planet;
    thermal::Config config;
    std::vector<double> z, T, k, rho, cp;
    int n = 0;
    double Qb = 0.0, eps = 0.0;
};

/// Moon column with m = 10, n = 15, b = 32. T, k and cp are zero until filled.
Column makeProductionLunarColumn() {
    Column c;
    c.planet = thermal::Planet("Moon");
    c.config.m = 10;
    c.config.n = 15;
    c.config.b = 32;
    c.Qb  = c.planet.Qb;
    c.eps = c.planet.emissivity;

    thermal::Profile prof(c.planet, 0.0, c.config, /*verbose=*/false);
    c.n = prof.nlayers;
    c.z.assign(prof.z().begin(), prof.z().begin() + c.n);
    c.rho.assign(prof.rho().begin(), prof.rho().begin() + c.n);
    c.T.assign(c.n, 0.0);
    c.k.assign(c.n, 0.0);
    c.cp.assign(c.n, 0.0);
    return c;
}

/// Fill k and cp from T through the engine's property model.
void refreshProperties(Column& c) {
    thermal::Profile prof(c.planet, 0.0, c.config, /*verbose=*/false);
    for (int i = 0; i < c.n; ++i) prof.T()[i] = c.T[i];
    prof.update_cp();
    prof.update_k();
    for (int i = 0; i < c.n; ++i) { c.k[i] = prof.k()[i]; c.cp[i] = prof.cp()[i]; }
}

/// Set the bottom node by the engine's bottom boundary condition, botTemp():
/// T[n-1] = T[n-2] + Qb dz/k[n-2], with k at the shallower node of the bottom
/// link. k[n-2] does not depend on T[n-1], so the first of the three passes
/// sets the node and the others leave it unchanged.
void settleBottomNode(Column& c);

/// Steady state without forcing, known in closed form: eps sigma T0^4 = Qb at
/// the surface and a conductive profile carrying Qb below it, integrated with k
/// at the shallower node of each link as in the solver's stencil and
/// eqInterfaceFlux().
void fillZeroForcingSteady(Column& c) {
    const double R350 = c.config.getR350();
    thermal::Profile prof(c.planet, 0.0, c.config, /*verbose=*/false);
    const double T0 = std::pow(c.Qb / (c.eps * kSigma), 0.25);
    c.T[0] = T0;
    for (int i = 1; i < c.n; ++i) {
        const double kj = prof.kc()[i - 1] *
                          (1.0 + R350 * c.T[i - 1] * c.T[i - 1] * c.T[i - 1]);
        c.T[i] = c.T[i - 1] + c.Qb * (c.z[i] - c.z[i - 1]) / kj;
    }
    refreshProperties(c);
    settleBottomNode(c);
}

void settleBottomNode(Column& c) {
    for (int it = 0; it < 3; ++it) {
        c.T[c.n - 1] = c.T[c.n - 2] +
                       c.Qb * (c.z[c.n - 1] - c.z[c.n - 2]) / c.k[c.n - 2];   // botTemp()
        refreshProperties(c);
    }
}

/// delta_ref [m] for period P_ref: the grid's skin depth delta_0 = z_max/b
/// scaled by sqrt(P_ref/P_diurnal), as ptm_eq_certify computes it.
double deltaRefFor(const Column& c, double P_diurnal, double P_ref) {
    const double d0 = thermal::eqGridSkinDepth(c.z.data(), c.n, c.config.b);
    return d0 * std::sqrt(P_ref / P_diurnal);
}

/// Certificate input for a column without forcing: Qb from the state, target
/// 0.1 K, T_max and the harmonic h at the surface temperature.
thermal::EqCertifyInput baseInput(const Column& c, double P_diurnal, double P_ref) {
    thermal::EqCertifyInput in;
    in.z = c.z.data(); in.T = c.T.data(); in.k = c.k.data();
    in.rho = c.rho.data(); in.cp = c.cp.data();
    in.n = c.n;
    in.Qb = -1.0;                       // read from the state
    in.eps = c.eps;
    in.sigma = kSigma;
    in.P_ref = P_ref;
    in.delta_ref = deltaRefFor(c, P_diurnal, P_ref);
    in.target_K = 0.1;
    in.T_max = c.T[0];
    in.h_harmonic = 4.0 * c.eps * kSigma * c.T[0] * c.T[0] * c.T[0];
    in.no_periodic_forcing = true;      // no forcing: the snapshot is the mean
    return in;
}

/// True if |a - b| <= rel max(|a|, |b|), or both are zero.
bool near(double a, double b, double rel) {
    const double s = std::max(std::abs(a), std::abs(b));
    return s == 0.0 ? true : std::abs(a - b) / s <= rel;
}

}  // namespace

int main() {
    bool ok = true;
    const double P_lun = 29.530588 * 86400.0;      // synodic month [s]
    const double P_ann = 365.25 * 86400.0;         // [s]

    std::printf("=== test_eq_certify: retrospective equilibration certificate ===\n\n");

    // Gate 6 runs first, because every other gate scores against the Qb read
    // from the state
    Column settled = makeProductionLunarColumn();
    fillZeroForcingSteady(settled);
    {
        const double qb = thermal::eqQbFromState(settled.z.data(), settled.T.data(),
                                                 settled.k.data(), settled.n);
        std::printf("Gate 6  Qb read out of the state's own bottom BC\n");
        std::printf("  built with Qb = %.10g W/m^2   recovered %.10g   rel %.2e\n",
                    settled.Qb, qb, std::abs(qb / settled.Qb - 1.0));
        if (!near(qb, settled.Qb, 1e-12)) { ok = false; std::printf("  -> FAIL\n"); }
        std::printf("\n");
    }

    // Gate 1: a settled column certifies
    {
        std::vector<double> q(settled.n - 1);
        const bool okf = thermal::eqInterfaceFlux(settled.z.data(), settled.T.data(),
                                                  settled.k.data(), settled.n, q.data());
        double worst = 0.0;
        for (int j = 0; j < settled.n - 2; ++j)     // link n-2 carries Qb by the boundary condition
            worst = std::max(worst, std::abs(q[j] / settled.Qb - 1.0));

        thermal::EqCertifyResult r =
            thermal::eqCertifyColumn(baseInput(settled, P_lun, P_ann));

        std::printf("Gate 1  REDUCTION -- a demonstrably SETTLED column\n");
        std::printf("  zero-forcing conductive steady profile, T0 = %.6f K\n",
                    settled.T[0]);
        std::printf("  interface flux vs Qb, worst of %d interfaces: rel %.2e\n",
                    settled.n - 2, worst);
        std::printf("  cut j=%d  z=%.4f m (%.2f skin depths%s)\n",
                    r.cut.j, r.cut.z, r.cut.n_delta, r.cut.clamped ? ", CLAMPED" : "");
        std::printf("  r_c = %.3e W/m^2   E_max = %.3e K   verdict %s\n",
                    r.r_cut, r.E_max_hi, thermal::eqVerdictName(r.v_max));
        if (!okf || !(worst < 1e-12)) { ok = false; std::printf("  -> FAIL: not a steady state\n"); }
        if (!r.valid || r.v_max != thermal::EqVerdict::Pass ||
            r.v_mean != thermal::EqVerdict::Pass ||
            !(r.E_max_hi < 1e-6)) {
            ok = false; std::printf("  -> FAIL: a settled column must certify\n");
        }
        std::printf("\n");
    }

    // Gate 2: an unsettled column fails. Gate 4 checks the sign on the same
    // state, which is colder than the steady profile below the cut.
    Column unsettled = makeProductionLunarColumn();
    {
        for (int i = 0; i < unsettled.n; ++i) unsettled.T[i] = settled.T[0];
        refreshProperties(unsettled);
        // The bottom node follows the bottom boundary condition, so the state
        // still carries Qb
        settleBottomNode(unsettled);

        thermal::EqCertifyResult r =
            thermal::eqCertifyColumn(baseInput(unsettled, P_lun, P_ann));
        const double h = 4.0 * unsettled.eps * kSigma *
                         unsettled.T[0] * unsettled.T[0] * unsettled.T[0];
        // The closed form uses the Qb carried by the state, as the certificate does
        const double E_expected = r.Qb_used / h;

        std::printf("Gate 2  REDUCTION -- a demonstrably UNSETTLED column\n");
        std::printf("  isothermal at %.4f K: no interior gradient has developed\n",
                    unsettled.T[0]);
        std::printf("  Qb in the state %.10g W/m^2 (built with %.10g)\n",
                    r.Qb_used, unsettled.Qb);
        std::printf("  r_c = %.6e W/m^2  (exactly -Qb)\n", r.r_cut);
        std::printf("  E_max = %.4f K   closed form Qb/(4 eps sigma T^3) = %.4f K\n",
                    r.E_max_hi, E_expected);
        std::printf("  verdict %s\n", thermal::eqVerdictName(r.v_max));
        if (!r.valid || r.v_max != thermal::EqVerdict::Fail) {
            ok = false; std::printf("  -> FAIL: an unsettled column must NOT certify\n");
        }
        if (!near(r.r_cut, -r.Qb_used, 1e-14) || !near(r.E_max_hi, E_expected, 1e-12)) {
            ok = false; std::printf("  -> FAIL: kelvin conversion is not the closed form\n");
        }
        if (!near(r.Qb_used, unsettled.Qb, 1e-12)) {
            ok = false; std::printf("  -> FAIL: the state does not carry the Qb it was built with\n");
        }

        std::printf("Gate 4  SIGN -- C dTbar/dt = Qb - qbar = -r\n");
        std::printf("  q_c < Qb, so the sub-column is starved and must be WARMING\n");
        std::printf("  dTdt_below = %+.3e K/s  (%+.3f K per lunation)\n",
                    r.dTdt_below, r.dTdt_below * P_lun);
        if (!(r.dTdt_below > 0.0)) {
            ok = false;
            std::printf("  -> FAIL: sign inverted (this is the NOTE 11.4 defect)\n");
        }
        std::printf("\n");
    }

    // Gate 3: a column that has stopped changing without settling. The
    // increment test and the certificate score the same state and must disagree.
    {
        // Two consecutive passes of a stalled float32 column: the same state twice
        double max_increment = 0.0;
        for (int i = 0; i < unsettled.n; ++i) {
            const float a = static_cast<float>(unsettled.T[i]);
            const float b = static_cast<float>(unsettled.T[i]);   // frozen
            max_increment = std::max(max_increment,
                                     std::abs(static_cast<double>(b - a)));
        }
        const bool increment_test_says_converged = (max_increment == 0.0);

        thermal::EqCertifyResult r =
            thermal::eqCertifyColumn(baseInput(unsettled, P_lun, P_ann));
        const bool certificate_says_converged = (r.v_max == thermal::EqVerdict::Pass);

        std::printf("Gate 3  ARREST IMMUNITY -- the reason for this quantity\n");
        std::printf("  a FROZEN but UNSETTLED column, scored two ways:\n");
        std::printf("    max pass-to-pass increment : %.3e K  -> increment test says %s\n",
                    max_increment,
                    increment_test_says_converged ? "CONVERGED" : "not converged");
        std::printf("    certificate                : E = %.4f K -> says %s\n",
                    r.E_max_hi, thermal::eqVerdictName(r.v_max));
        if (!increment_test_says_converged) {
            ok = false;
            std::printf("  -> FAIL: the discrimination is vacuous unless the "
                        "increment test passes\n");
        }
        if (certificate_says_converged) {
            ok = false;
            std::printf("  -> FAIL: the certificate was fooled by the arrest\n");
        }
        std::printf("\n");
    }

    // Gate 5: the cut rule
    {
        const double z_max = settled.z[settled.n - 1];
        // Skin depths from the grid, delta_0 = z_max/b scaled by sqrt(P/P_diurnal)
        const double d_diu  = deltaRefFor(settled, P_lun, P_lun);
        const double d_ann  = deltaRefFor(settled, P_lun, P_ann);
        // For comparison only, the diurnal skin depth sqrt(kappa P/pi) from the
        // state's surface diffusivity. cp at the 24 K surface is about 9 times
        // lower than at 200 K, so this skin depth is several times larger.
        const double kappa0 = settled.k[0] / (settled.rho[0] * settled.cp[0]);
        std::printf("Gate 5  (for the record) grid delta_diurnal %.6f m vs "
                    "state-surface %.6f m\n", d_diu,
                    std::sqrt(kappa0 * P_lun / M_PI));

        thermal::EqCut ca = thermal::eqChooseCut(settled.z.data(), settled.n, d_ann);
        thermal::EqCut cd = thermal::eqChooseCut(settled.z.data(), settled.n, d_diu);

        std::printf("Gate 5  CUT RULE  z_c = min(5*delta_ref, z_max/2)\n");
        std::printf("  z_max = %.6f m   delta_diurnal = %.6f m   delta_annual = %.6f m\n",
                    z_max, d_diu, d_ann);
        std::printf("  annual : target %.4f m -> j=%d z=%.4f m (%.2f delta)%s\n",
                    ca.z_target, ca.j, ca.z, ca.n_delta, ca.clamped ? "  CLAMPED" : "");
        std::printf("  diurnal: target %.4f m -> j=%d z=%.4f m (%.2f delta)%s\n",
                    cd.z_target, cd.j, cd.z, cd.n_delta, cd.clamped ? "  CLAMPED" : "");
        // delta_annual = (z_max/32) sqrt(365.25/29.53) = 0.11 z_max, so
        // 5 delta_annual = 0.55 z_max exceeds z_max/2 and the clamp applies. The
        // diurnal target 5 z_max/32 is not clamped.
        if (!(ca.clamped && !cd.clamped)) {
            ok = false; std::printf("  -> FAIL: clamp reporting is wrong\n");
        }
        if (!(ca.z_target <= 0.5 * z_max + 1e-12 && ca.z_target <= 5.0 * d_ann + 1e-12)) {
            ok = false; std::printf("  -> FAIL: target is not min(5 delta, z_max/2)\n");
        }
        if (ca.j >= settled.n - 2 || cd.j >= settled.n - 2) {
            ok = false;
            std::printf("  -> FAIL: cut landed on the bottom-BC identity interface\n");
        }
        // A very large delta_ref is clamped and the cut stays on links 1 to n-3
        thermal::EqCut cx = thermal::eqChooseCut(settled.z.data(), settled.n, 1e6);
        if (!(cx.j >= 1 && cx.j < settled.n - 2 && cx.clamped)) {
            ok = false; std::printf("  -> FAIL: cut is not bounded for a huge delta_ref\n");
        }
        std::printf("\n");
    }

    // Gate 7: harmonic and arithmetic cycle means of h
    {
        // Hot (350 K) for a quarter of the cycle and cold (100 K) for the rest.
        // h is small when the surface is cold, so a flux residual displaces it
        // most then, and the harmonic mean weights that part of the cycle.
        const double eps = settled.eps;
        const double T_hot = 350.0, T_cold = 100.0, f_hot = 0.25;
        const double h_hot  = 4.0 * eps * kSigma * T_hot  * T_hot  * T_hot;
        const double h_cold = 4.0 * eps * kSigma * T_cold * T_cold * T_cold;
        const double h_arith = f_hot * h_hot + (1.0 - f_hot) * h_cold;
        const double h_harm  = 1.0 / (f_hot / h_hot + (1.0 - f_hot) / h_cold);

        thermal::EqCertifyInput in = baseInput(unsettled, P_lun, P_ann);
        in.T_max = T_hot;
        in.h_harmonic = h_harm;
        thermal::EqCertifyResult rh = thermal::eqCertifyColumn(in);

        in.h_harmonic = h_arith;                 // arithmetic mean, for comparison
        thermal::EqCertifyResult ra = thermal::eqCertifyColumn(in);

        in.h_harmonic = 0.0;                     // unknown, so bracketed
        in.h_lower = h_cold;                     // min over the cycle
        in.h_upper = h_hot;                      // max over the cycle
        thermal::EqCertifyResult rb = thermal::eqCertifyColumn(in);

        std::printf("Gate 7  HARMONIC vs ARITHMETIC cycle mean of h\n");
        std::printf("  duty cycle %.0f%% at %.0f K, %.0f%% at %.0f K\n",
                    100 * f_hot, T_hot, 100 * (1 - f_hot), T_cold);
        std::printf("  E_mean(harmonic)   = %.4f K\n", rh.E_mean_hi);
        std::printf("  E_mean(arithmetic) = %.4f K   -> optimistic by %.2fx\n",
                    ra.E_mean_hi, rh.E_mean_hi / ra.E_mean_hi);
        std::printf("  bracket when h is unknown: [%.4f, %.4f] K, verdict %s\n",
                    rb.E_mean_lo, rb.E_mean_hi, thermal::eqVerdictName(rb.v_mean));
        if (!(rh.E_mean_hi > ra.E_mean_hi * 1.5)) {
            ok = false;
            std::printf("  -> FAIL: the two means are not being distinguished\n");
        }
        if (!(rb.E_mean_lo <= rh.E_mean_hi && rh.E_mean_hi <= rb.E_mean_hi)) {
            ok = false;
            std::printf("  -> FAIL: the bracket does not contain the harmonic answer\n");
        }
        std::printf("\n");
    }

    // Gate 8: provenance of qbar
    {
        thermal::EqCertifyInput in = baseInput(settled, P_lun, P_ann);
        in.no_periodic_forcing = false;      // a forced facet
        in.q_is_cycle_mean     = false;      // scored from one snapshot
        thermal::EqCertifyResult snap = thermal::eqCertifyColumn(in);

        in.q_phase_bound = 1e-6;             // bound on the periodic flux [W m^-2]
        thermal::EqCertifyResult bounded = thermal::eqCertifyColumn(in);

        in.q_phase_bound = 0.0;
        in.q_is_cycle_mean = true;           // a true cycle mean
        thermal::EqCertifyResult mean = thermal::eqCertifyColumn(in);

        std::printf("Gate 8  PROVENANCE of the cycle mean\n");
        std::printf("  forced face, one snapshot       -> %s\n",
                    thermal::eqVerdictName(snap.v_max));
        std::printf("  forced face, measured bound     -> %s\n",
                    thermal::eqVerdictName(bounded.v_max));
        std::printf("  true cycle mean                 -> %s\n",
                    thermal::eqVerdictName(mean.v_max));
        if (snap.v_max != thermal::EqVerdict::Indeterminate) {
            ok = false;
            std::printf("  -> FAIL: a snapshot of a forced column is not a cycle mean\n");
        }
        if (bounded.v_max != thermal::EqVerdict::Pass ||
            mean.v_max != thermal::EqVerdict::Pass) {
            ok = false;
            std::printf("  -> FAIL: a settled column must certify once the mean is known\n");
        }
        std::printf("\n");
    }

    // Census summary as a run prints it (not checked)
    {
        thermal::EqCertifyCensus census(0.1, P_ann);
        thermal::EqCertifyResult s = thermal::eqCertifyColumn(baseInput(settled, P_lun, P_ann));
        thermal::EqCertifyResult u = thermal::eqCertifyColumn(baseInput(unsettled, P_lun, P_ann));
        for (int i = 0; i < 700; ++i) census.add(s, /*zero_forcing=*/true);
        for (int i = 0; i < 300; ++i) census.add(u, /*zero_forcing=*/false);
        census.report(std::cout, /*cycles_used=*/50.0);
    }

    if (!ok) { std::printf("\n[test_eq_certify] FAIL\n"); return 1; }
    std::printf("\n[test_eq_certify] PASS\n");
    return 0;
}
