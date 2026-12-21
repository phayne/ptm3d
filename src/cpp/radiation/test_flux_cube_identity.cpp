/**
 * @file test_flux_cube_identity.cpp
 * @brief Test that the outgoing radiosity reconstructed on the host from the
 *        solver's published fields equals the solver's own radiosity.
 *
 * The flux-cube pass needs the outgoing radiosity B_ir and B_vis of each
 * terrain face, but the solver publishes only the absorbed indirect fluxes. The
 * functions in radiosity_reconstruction.h invert the solver's closing
 * identities, B_ir = eps sigma T^4 + (1 - eps) q_ir/eps and
 * B_vis = A_src Q_dir + A q_vis/(1 - A), with A the Bond albedo and A_src the
 * source albedo. This test calls those same functions and requires agreement
 * with the B retained by the CPU two-band solver to 1e-12 relative.
 *
 * A uniform enclosure would not discriminate between correct and incorrect
 * formulas, so every face has a distinct emissivity, Bond albedo and source
 * albedo, with A_src != A everywhere. Arm B has row sums of 1.5, so the row
 * normalization vf_row_norm_ acts inside the iteration, and the identity must
 * hold regardless, since the normalization is part of the absorbed flux. Four
 * negative controls use wrong formulas and must miss by more than 1e-12. A
 * control that comes in under the tolerance is a failure.
 *
 * Exit status is the number of failures. Writes
 * output/flux_cubes/stage0_identity.csv when that directory exists.
 */

#include "radiation_exchange.h"
#include "radiosity_reconstruction.h"
#include "view_factor.h"
#include "radiation_config.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#include <cstddef>

using radiation::RadiationConfig;
using radiation::RadiositySolver;
using radiation::ViewFactorMatrix;

namespace {

/// Symmetric, fully coupled N-face enclosure with F_ij = s/(N - 1) for i != j,
/// so every row sums to s.
ViewFactorMatrix buildEnclosure(int N, double s) {
    const double c = s / static_cast<double>(N - 1);
    std::vector<int> rows, cols;
    std::vector<double> vals;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            if (i != j) { rows.push_back(i); cols.push_back(j); vals.push_back(c); }
    ViewFactorMatrix F;
    F.buildFromTriplets(static_cast<size_t>(N), rows, cols, vals);
    return F;
}

struct ArmResult {
    bool   ran = false;
    double rel_ir = 0.0;      // max|B_ir_recon  - B_ir_retained | / max|B_ir |
    double rel_vis = 0.0;     // max|B_vis_recon - B_vis_retained| / max|B_vis|
    double max_b_ir = 0.0;
    double max_b_vis = 0.0;
    // Negative controls, same normalization. Each must exceed the tolerance.
    double ctl_swap_albedo = 0.0;   // A_src <-> A_bond
    double ctl_bond_as_src = 0.0;   // source albedo replaced by the Bond value
    double ctl_drop_refl = 0.0;     // IR: drop the (1-eps) reflected term
    double ctl_eps_weight = 0.0;    // IR: divide by (1-eps) instead of eps
};

/// One arm: assign distinct properties per face, solve two-band on the CPU with
/// B retained, reconstruct B from the published quantities only, and return
/// the relative errors and the negative-control misses.
ArmResult runArm(const char* label, int N, double s, bool shadow_face0) {
    ArmResult r;

    // Distinct properties on every face: eps 0.80-0.98, Bond albedo 0.10-0.45,
    // source albedo 0.12-0.32 above the Bond albedo, T 90-350 K and direct flux
    // 200-1100 W m^-2. Face 0 can be a shadowed floor at 24.5 K.
    std::vector<double> areas(N, 1.0), emiss(N), bond(N), a_src(N), T(N), solar(N);
    for (int i = 0; i < N; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(N - 1);
        emiss[i] = 0.80 + 0.18 * u;                 // 0.80 .. 0.98, all distinct
        bond[i]  = 0.10 + 0.35 * u;                 // 0.10 .. 0.45, all distinct
        a_src[i] = std::min(0.90, bond[i] + 0.12 + 0.20 * (1.0 - u));  // != bond
        T[i]     = 90.0 + 260.0 * u;                // 90 K .. 350 K (PSR .. noon)
        solar[i] = 200.0 + 900.0 * u;               // 200 .. 1100 W/m^2
    }
    if (shadow_face0) { solar[0] = 0.0; T[0] = 24.5; }   // a PSR floor face

    ViewFactorMatrix F = buildEnclosure(N, s);

    // Two-band is enabled as the band_separated configuration key does it:
    // enableTwoBand() after setSolarAlbedo() has installed the per-face Bond
    // albedo. The PTM_RAD_TWO_BAND route is read in the constructor, before a
    // per-face albedo exists, so the environment variables are cleared.
    unsetenv("PTM_RAD_TWO_BAND");
    unsetenv("PTM_SOLAR_ALBEDO");
    unsetenv("PTM_RAD_EMISSIVITY");

    RadiositySolver solver(F, emiss, areas);
    RadiationConfig cfg;
    cfg.max_iterations = 5000;
    cfg.convergence_tolerance = 1e-14;   // drive it to float64 round-off
    cfg.use_acceleration = false;        // CPU fused two-band Jacobi
    cfg.use_gpu = false;
    cfg.verbose = false;
    solver.setConfig(cfg);
    solver.setSolarAlbedo(bond);              // Bond albedo (diffuse reflectance)
    solver.enableTwoBand();                   // band separation, configuration route
    solver.setSolarSourceAlbedo(a_src);       // albedo of the direct-beam source term
    solver.setRetainRadiosityB(true);         // keep B for the comparison (off by default)

    solver.solve(T, solar);

    const std::vector<double>& q_ir  = solver.lastIndirectIR();
    const std::vector<double>& q_vis = solver.lastIndirectVisible();
    const std::vector<double>& b_ir_ref  = solver.retainedBIR();
    const std::vector<double>& b_vis_ref = solver.retainedBVis();
    // operativeEmissivity() is the emissivity the solver used, which
    // PTM_RAD_EMISSIVITY can override. The reconstruction must use it, not the
    // requested value.
    const std::vector<double>& eps_op = solver.operativeEmissivity();

    if (b_ir_ref.size() != static_cast<size_t>(N) ||
        b_vis_ref.size() != static_cast<size_t>(N) ||
        q_ir.size() != static_cast<size_t>(N) ||
        q_vis.size() != static_cast<size_t>(N)) {
        std::printf("  [%s] FAIL: solver did not publish the arrays this test needs "
                    "(B_ir=%zu B_vis=%zu q_ir=%zu q_vis=%zu, want %d each)\n",
                    label, b_ir_ref.size(), b_vis_ref.size(),
                    q_ir.size(), q_vis.size(), N);
        return r;
    }

    std::string reason;
    if (!radiation::checkReconstructible(eps_op, bond, reason)) {
        std::printf("  [%s] FAIL: checkReconstructible refused: %s\n", label, reason.c_str());
        return r;
    }

    double num_ir = 0.0, num_vis = 0.0;
    double n_swap = 0.0, n_bond_src = 0.0, n_drop = 0.0, n_epsw = 0.0;
    for (int i = 0; i < N; ++i) {
        r.max_b_ir  = std::max(r.max_b_ir,  std::abs(b_ir_ref[i]));
        r.max_b_vis = std::max(r.max_b_vis, std::abs(b_vis_ref[i]));

        // The reconstruction under test
        const double b_ir  = radiation::reconstructBIR(eps_op[i], T[i], q_ir[i]);
        const double b_vis = radiation::reconstructBVis(a_src[i], solar[i],
                                                        bond[i], q_vis[i]);
        num_ir  = std::max(num_ir,  std::abs(b_ir  - b_ir_ref[i]));
        num_vis = std::max(num_vis, std::abs(b_vis - b_vis_ref[i]));

        // Negative controls: visible with the two albedos swapped, visible with
        // the Bond albedo as source albedo, IR without the reflected term, and IR
        // with q_ir divided by (1 - eps) instead of eps
        const double c_swap = radiation::reconstructBVis(bond[i], solar[i],
                                                          a_src[i], q_vis[i]);
        n_swap = std::max(n_swap, std::abs(c_swap - b_vis_ref[i]));

        const double c_bond_src = radiation::reconstructBVis(bond[i], solar[i],
                                                              bond[i], q_vis[i]);
        n_bond_src = std::max(n_bond_src, std::abs(c_bond_src - b_vis_ref[i]));

        const double T2 = T[i] * T[i];
        const double emission = eps_op[i] * radiation::kReconSigmaSB * T2 * T2;
        const double c_drop = emission;                       // no reflected IR term
        n_drop = std::max(n_drop, std::abs(c_drop - b_ir_ref[i]));

        const double c_epsw = emission + (1.0 - eps_op[i]) *
                              (q_ir[i] / (1.0 - eps_op[i]));  // wrong denominator
        n_epsw = std::max(n_epsw, std::abs(c_epsw - b_ir_ref[i]));
    }

    const double den_ir  = std::max(r.max_b_ir,  1e-30);
    const double den_vis = std::max(r.max_b_vis, 1e-30);
    r.rel_ir  = num_ir  / den_ir;
    r.rel_vis = num_vis / den_vis;
    r.ctl_swap_albedo = n_swap / den_vis;
    r.ctl_bond_as_src = n_bond_src / den_vis;
    r.ctl_drop_refl   = n_drop / den_ir;
    r.ctl_eps_weight  = n_epsw / den_ir;
    r.ran = true;

    std::printf("  [%s] N=%d  Sigma_j F_ij=%.2f%s\n", label, N, s,
                s > 1.0 ? "  (> 1: vf_row_norm_ ACTIVE)" : "");
    std::printf("      max|B_ir | = %10.4f W/m^2   relative identity error = %.3e\n",
                r.max_b_ir, r.rel_ir);
    std::printf("      max|B_vis| = %10.4f W/m^2   relative identity error = %.3e\n",
                r.max_b_vis, r.rel_vis);
    std::printf("      negative controls (each MUST exceed 1e-12):\n");
    std::printf("        A_src <-> A_bond swapped          : %.3e\n", r.ctl_swap_albedo);
    std::printf("        Bond albedo used as source albedo : %.3e\n", r.ctl_bond_as_src);
    std::printf("        IR reflected term dropped         : %.3e\n", r.ctl_drop_refl);
    std::printf("        IR weighted by (1-eps) not eps    : %.3e\n", r.ctl_eps_weight);
    return r;
}

}  // namespace

int main() {
    std::printf("\n=== STAGE 0: host reconstruction of B_vis / B_ir == the solver's own B ===\n");
    std::printf("Decision under test: D3 (reconstruct on the host; no GPU readback).\n");
    std::printf("Bar: max|B_recon - B_retained| / max|B| < 1e-12 on the CPU two-band route.\n\n");

    const double TOL = 1e-12;
    int fail = 0;

    // Arm A: open scene (row sums 0.70, the rest escapes to the sky), face 0 a
    // shadowed floor
    ArmResult a = runArm("A open, Sigma F = 0.70", 48, 0.70, true);
    std::printf("\n");
    // Arm B: row sums 1.50, so the row normalization acts
    ArmResult b = runArm("B concave, Sigma F = 1.50", 48, 1.50, true);
    std::printf("\n");

    const ArmResult* arms[2] = {&a, &b};
    const char* names[2] = {"A", "B"};
    for (int k = 0; k < 2; ++k) {
        const ArmResult& x = *arms[k];
        if (!x.ran) { ++fail; continue; }
        if (!(x.rel_ir < TOL)) {
            std::printf("  FAIL arm %s: IR identity error %.3e >= %.1e\n", names[k], x.rel_ir, TOL);
            ++fail;
        }
        if (!(x.rel_vis < TOL)) {
            std::printf("  FAIL arm %s: visible identity error %.3e >= %.1e\n", names[k], x.rel_vis, TOL);
            ++fail;
        }
        // A negative control under the tolerance means the arm cannot tell a right
        // reconstruction from a wrong one
        struct Ctl { const char* what; double v; };
        const Ctl ctls[4] = {
            {"A_src<->A_bond swap", x.ctl_swap_albedo},
            {"Bond-as-source",      x.ctl_bond_as_src},
            {"IR reflected dropped", x.ctl_drop_refl},
            {"IR (1-eps) weight",   x.ctl_eps_weight},
        };
        for (const Ctl& c : ctls) {
            if (!(c.v > TOL)) {
                std::printf("  FAIL arm %s: negative control '%s' came in at %.3e, under the "
                            "tolerance -- this arm does not discriminate and its PASS is empty.\n",
                            names[k], c.what, c.v);
                ++fail;
            }
        }
    }

    std::ofstream out("output/flux_cubes/stage0_identity.csv");
    if (out) {
        out << "arm,rel_err_B_ir,rel_err_B_vis,max_B_ir_Wm2,max_B_vis_Wm2,"
               "ctl_swap_albedo,ctl_bond_as_src,ctl_drop_refl,ctl_eps_weight\n";
        for (int k = 0; k < 2; ++k) {
            const ArmResult& x = *arms[k];
            out << names[k] << "," << x.rel_ir << "," << x.rel_vis << ","
                << x.max_b_ir << "," << x.max_b_vis << "," << x.ctl_swap_albedo << ","
                << x.ctl_bond_as_src << "," << x.ctl_drop_refl << "," << x.ctl_eps_weight << "\n";
        }
        out.close();
        std::printf("\n  artifact: output/flux_cubes/stage0_identity.csv\n");
    }

    std::printf("\n  STAGE 0 VERDICT: %s\n", fail == 0
        ? "PASS -- the reconstruction is exact; D3 stands, no GPU readback needed."
        : "FAIL -- D3 is dead; B must be read back from the solver.");
    std::printf("  (%d failure%s)\n\n", fail, fail == 1 ? "" : "s");
    return fail;
}
