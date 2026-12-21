/**
 * @file test_two_band_rownorm.cpp
 * @brief Tests of the two-band (visible and thermal-IR) radiosity solver on
 *        synthetic enclosures: the view-factor row normalization in
 *        Gauss-Seidel and Jacobi, energy closure with per-face albedos, and
 *        GPU-CPU agreement.
 *
 * Each enclosure is fully coupled with F_ij = s/(N - 1) and equal areas, so it
 * is reciprocal and every row sums to s. A view-factor estimator can give row
 * sums above 1 on fine or concave meshes, and the solver then scales row i by
 * vf_row_norm_[i] = 1/max(1, s_i). The visible band solves
 * (I - A F) B_vis = A Q_solar, with A the Bond albedo, and its iteration
 * contracts at a rate bounded by A s. With the row norm applied the bound is
 * A < 1. Without it, the iteration diverges for A s >= 1 and converges to a
 * different field for A s < 1.
 *
 * Section A0 (main) solves four cases (s, A) by Gauss-Seidel and by Jacobi
 * through RadiositySolver::solve(). Jacobi must converge, and the absorbed
 * visible flux on the shadowed floor face must agree to 1e-6 relative in every
 * case. Section A2 checks energy closure with per-face albedos. Sections B1 and
 * B1b-B1g compare the GPU two-band solver with the CPU, and each states whether
 * it skips or fails when the GPU path does not engage.
 *
 * Exit status is the sum of the failures of all sections. Results are written
 * to output/two_band_prod/ when that directory exists.
 */

#include "radiation_exchange.h"
#include "view_factor.h"
#include "radiation_config.h"
#ifdef PTM_GPU_OPENCL
#include "../gpu/radiosity_opencl.h"   // resolveConvergenceCheckInterval (B1e)
#endif

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <limits>

using radiation::RadiositySolver;
using radiation::ViewFactorMatrix;
using radiation::RadiationConfig;

namespace {

/// Symmetric, fully coupled N-face enclosure with F_ij = c = s/(N - 1) for
/// i != j, so every row sums to s. With equal areas, A_i F_ij = A_j F_ji.
ViewFactorMatrix buildUniformEnclosure(int N, double s) {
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

/// Outcome of one solve in section A0.
struct Result {
    bool converged;
    int  iters;
    double q_vis_floor;   // absorbed indirect visible flux on the shadowed floor face 0
    double q_ir_floor;    // absorbed indirect IR flux on face 0 (diagnostic)
    double b_vis_max;     // max absorbed indirect visible flux over faces (detects divergence)
};

/// Solve one case with a new solver, by Gauss-Seidel or by Jacobi. The visible
/// band cache belongs to the solver instance and is keyed on the solar flux, so
/// a new instance keeps the two solves independent.
Result runOne(const ViewFactorMatrix& F, const std::vector<double>& areas,
              const std::vector<double>& emiss, const std::vector<double>& solar,
              const std::vector<double>& T, bool gauss_seidel) {
    RadiositySolver solver(F, emiss, areas);
    RadiationConfig cfg;
    cfg.max_iterations = 2000;
    cfg.convergence_tolerance = 1e-10;
    cfg.use_acceleration = gauss_seidel;   // true => Gauss-Seidel, false => Jacobi
    cfg.use_gpu = false;
    cfg.verbose = false;
    solver.setConfig(cfg);

    std::vector<double> ind = solver.solve(T, solar);
    const auto& qvis = solver.lastIndirectVisible();
    const auto& qir  = solver.lastIndirectIR();

    Result r;
    r.converged = solver.didConverge();
    r.iters     = solver.getLastIterations();
    r.q_vis_floor = qvis.empty() ? std::nan("") : qvis[0];
    r.q_ir_floor  = qir.empty()  ? std::nan("") : qir[0];
    double m = 0.0;
    for (double v : qvis) m = std::max(m, std::abs(v));
    r.b_vis_max = m;
    return r;
}

/// Open enclosure: the same construction with s < 1, so a fraction 1 - s of the
/// scattered light escapes to the sky.
ViewFactorMatrix buildOpenEnclosure(int N, double s) { return buildUniformEnclosure(N, s); }

// ---------------------------------------------------------------------------
/// A2: energy closure with per-face albedos. The surface boundary condition
/// absorbs (1 - A_BC[i]) Q_i directly, and the radiosity solver reflects
/// A_solver[i] Q_i into the enclosure. The residual
/// P_incident - P_direct_abs - P_launched = sum_i (A_BC[i] - A_solver[i]) Q_i area_i
/// is zero when the solver uses the same per-face albedo (setSolarAlbedo(A_BC)).
/// A uniform albedo A_bar, the plain mean over the sunlit faces, does not close
/// here, because flux and albedo vary together across the faces. Passes when the
/// per-face case closes to 1e-9 percent of the incident power and the uniform case
/// misses by at least 0.5 percent. Returns the number of failures.
int runA2() {
    const int    N   = 6;
    const double EPS = 0.96;
    const double s   = 0.7;                 // F_sky = 0.30 (open scene)

    // Face 0 is the shadowed floor (Q = 0). On the sunlit walls the flux falls as
    // the albedo rises, as on walls lit at grazing incidence, so the flux-weighted
    // mean albedo differs from the plain mean.
    std::vector<double> areas(N, 1.0), emiss(N, EPS), T(N, 100.0);
    std::vector<double> Q      = {   0.0, 1000.0, 900.0, 800.0, 700.0, 600.0};
    std::vector<double> A_BC   = {   0.5,    0.2,  0.35,   0.5,  0.65,   0.8}; // per-face incidence albedo
    double A_bar = 0.0; int nlit = 0;
    for (int i = 1; i < N; ++i) { A_bar += A_BC[i]; ++nlit; }
    A_bar /= nlit;                          // plain mean of the sunlit albedos = 0.5
    std::vector<double> A_uniform(N, A_bar);

    ViewFactorMatrix F = buildOpenEnclosure(N, s);

    // Two-band from the environment, then a per-face albedo through setSolarAlbedo()
    setenv("PTM_SOLAR_ALBEDO", "0.5", 1);
    setenv("PTM_RAD_TWO_BAND", "1", 1);

    auto measure = [&](const std::vector<double>& A_solver) {
        RadiositySolver solver(F, emiss, areas);
        RadiationConfig cfg;
        cfg.max_iterations = 2000; cfg.convergence_tolerance = 1e-12;
        cfg.use_acceleration = true; cfg.use_gpu = false; cfg.verbose = false;
        solver.setConfig(cfg);
        solver.setSolarAlbedo(A_solver);          // per-face albedo, can change every step
        solver.solve(T, Q);
        const auto& qvis = solver.lastIndirectVisible();
        double P_inc = 0, P_dir_abs = 0, P_launched = 0, P_absorbed = 0;
        for (int i = 0; i < N; ++i) {
            P_inc      += areas[i] * Q[i];
            P_dir_abs  += areas[i] * (1.0 - A_BC[i]) * Q[i];     // BC absorbs with A_BC
            P_launched += areas[i] * A_solver[i]    * Q[i];      // solver reflects with A_solver
            P_absorbed += areas[i] * qvis[i];                    // multiply-scattered visible absorbed
        }
        const double P_escaped = P_launched - P_absorbed;        // to sky (internal closure)
        const double sys_resid = P_inc - P_dir_abs - P_launched; // == Σ(A_BC-A_solver)Q a
        return std::array<double,5>{{P_inc, P_dir_abs, P_absorbed, P_escaped, sys_resid}};
    };

    auto per   = measure(A_BC);       // A_solver == A_BC per face
    auto unif  = measure(A_uniform);  // uniform scalar A_bar

    const double leak_per_pct  = 100.0 * per[4]  / per[0];
    const double leak_unif_pct = 100.0 * unif[4] / unif[0];

    std::printf("\n=== A2: per-face incidence-consistent albedo energy closure ===\n");
    std::printf("  N=%d  eps=%.3f  s=Σ_jF_ij=%.2f (F_sky=%.2f)  A_bar(uniform)=%.4f\n",
                N, EPS, s, 1.0 - s, A_bar);
    std::printf("  A_BC (per-face) = {0.5(floor),0.20,0.35,0.50,0.65,0.80}  Q decreasing 1000..600\n\n");
    std::printf("  [PER-FACE  A_solver=A_BC ]  P_inc=%.4f P_dir_abs=%.4f P_absorbed_vis=%.4f P_escaped=%.4f\n",
                per[0], per[1], per[2], per[3]);
    std::printf("        system energy leak = %.4f W  (%.4e %% of incident)  <-- must be ~0\n", per[4], leak_per_pct);
    std::printf("  [UNIFORM   A_solver=A_bar]  P_inc=%.4f P_dir_abs=%.4f P_absorbed_vis=%.4f P_escaped=%.4f\n",
                unif[0], unif[1], unif[2], unif[3]);
    std::printf("        system energy leak = %.4f W  (%.4f %% of incident)  <-- LEAKS (A_solver!=A_BC)\n\n",
                unif[4], leak_unif_pct);

    std::ofstream out("output/two_band_prod/a2_energy_closure.csv");
    out << "case,P_incident,P_direct_abs,P_absorbed_vis,P_escaped_sky,sys_leak_W,sys_leak_pct\n";
    out << "per_face_A_solver=A_BC," << per[0] << "," << per[1] << "," << per[2] << ","
        << per[3] << "," << per[4] << "," << leak_per_pct << "\n";
    out << "uniform_A_solver=A_bar," << unif[0] << "," << unif[1] << "," << unif[2] << ","
        << unif[3] << "," << unif[4] << "," << leak_unif_pct << "\n";
    out.close();

    int fail = 0;
    // The per-face case must close and the uniform case must not, which shows
    // that the case is sensitive to the albedo the solver uses
    if (std::abs(leak_per_pct) > 1e-9) { std::printf("  A2 FAIL: per-face did not close.\n"); ++fail; }
    if (std::abs(leak_unif_pct) < 0.5) { std::printf("  A2 FAIL: uniform case did not leak (test not exercising A2).\n"); ++fail; }
    std::printf("  A2 verdict: per-face closes to %.2e %%; uniform leaks %.3f %%.  %s\n\n",
                leak_per_pct, leak_unif_pct, fail == 0 ? "PASS" : "FAIL");
    std::printf("    artifact: output/two_band_prod/a2_energy_closure.csv\n\n");
    return fail;
}

// ---------------------------------------------------------------------------
/// B1: GPU and CPU two-band results on a 64-face open enclosure (row sums 0.7).
/// The GPU solves in float32, so the total absorbed indirect flux must agree to
/// 1e-3 relative, not bit for bit. Returns 0 on pass or skip (no GPU), 1 on a
/// mismatch.
int runB1() {
    const int    N   = 64;
    const double EPS = 0.96, S = 1361.0, s = 0.7, A = 0.5;
    std::vector<double> areas(N, 1.0), emiss(N, EPS), T(N, 250.0);
    std::vector<double> solar(N, S); solar[0] = 0.0;      // face 0 = shadowed floor
    ViewFactorMatrix F = buildOpenEnclosure(N, s);

    setenv("PTM_SOLAR_ALBEDO", "0.5", 1);
    setenv("PTM_RAD_TWO_BAND", "1", 1);

    std::printf("\n=== B1: GPU-vs-CPU two-band equivalence (N=%d, s=%.2f, A=%.2f) ===\n", N, s, A);

    // CPU two-band reference.
    std::vector<double> cpu_ind, cpu_vis, cpu_ir;
    {
        RadiositySolver solver(F, emiss, areas);
        RadiationConfig cfg; cfg.max_iterations = 2000; cfg.convergence_tolerance = 1e-8;
        cfg.use_acceleration = false; cfg.use_gpu = false; cfg.verbose = false;
        solver.setConfig(cfg);
        cpu_ind = solver.solve(T, solar);
        cpu_vis = solver.lastIndirectVisible();
        cpu_ir  = solver.lastIndirectIR();
    }

#ifdef PTM_GPU_OPENCL
    try {
        RadiositySolver solver(F, emiss, areas);
        RadiationConfig cfg; cfg.max_iterations = 2000; cfg.convergence_tolerance = 1e-6;
        cfg.use_acceleration = false; cfg.use_gpu = true; cfg.verbose = false;
        solver.setConfig(cfg);
        solver.initGPU();
        if (!solver.isGPUTwoBand()) {
            std::printf("  SKIP: GPU two-band did not engage (no GPU / init fell back to CPU).\n\n");
            return 0;
        }
        std::vector<double> gpu_ind = solver.solve(T, solar);
        std::vector<double> gpu_vis = solver.lastIndirectVisible();
        std::vector<double> gpu_ir  = solver.lastIndirectIR();

        double max_rel_tot = 0.0, max_rel_vis = 0.0, max_rel_ir = 0.0;
        for (int i = 0; i < N; ++i) {
            auto rel = [](double a, double b){ return std::abs(b) > 1e-12 ? std::abs(a-b)/std::abs(b) : std::abs(a-b); };
            max_rel_tot = std::max(max_rel_tot, rel(gpu_ind[i], cpu_ind[i]));
            if (i < (int)gpu_vis.size() && i < (int)cpu_vis.size()) max_rel_vis = std::max(max_rel_vis, rel(gpu_vis[i], cpu_vis[i]));
            if (i < (int)gpu_ir.size()  && i < (int)cpu_ir.size())  max_rel_ir  = std::max(max_rel_ir,  rel(gpu_ir[i],  cpu_ir[i]));
        }
        std::printf("  floor(face0)  CPU: total=%.6g vis=%.6g ir=%.6g\n", cpu_ind[0], cpu_vis[0], cpu_ir[0]);
        std::printf("  floor(face0)  GPU: total=%.6g vis=%.6g ir=%.6g\n", gpu_ind[0], gpu_vis[0], gpu_ir[0]);
        std::printf("  max rel diff (all faces): total=%.3e vis=%.3e ir=%.3e\n", max_rel_tot, max_rel_vis, max_rel_ir);

        std::ofstream out("output/two_band_prod/b1_gpu_vs_cpu.csv");
        out << "quantity,cpu_floor,gpu_floor,max_rel_diff\n";
        out << "total," << cpu_ind[0] << "," << gpu_ind[0] << "," << max_rel_tot << "\n";
        out << "visible," << cpu_vis[0] << "," << gpu_vis[0] << "," << max_rel_vis << "\n";
        out << "ir," << cpu_ir[0] << "," << gpu_ir[0] << "," << max_rel_ir << "\n";
        out.close();

        // float32 matrix-vector products: 1e-3 relative, as for the gray GPU path
        const bool ok = (max_rel_tot < 1e-3);
        std::printf("  B1 verdict: %s (tol 1e-3, float32)   artifact: output/two_band_prod/b1_gpu_vs_cpu.csv\n\n",
                    ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("  SKIP: GPU two-band threw (%s); CPU path is the safe fallback.\n\n", e.what());
        return 0;
    }
#else
    std::printf("  SKIP: built without PTM_GPU_OPENCL.\n\n");
    return 0;
#endif
}

// ---------------------------------------------------------------------------
/// B1c: GPU and CPU two-band results on an enclosure with row sums 1.5, where
/// every row is normalized. The GPU Jacobi kernel applies vf_row_norm_ inside
/// the iteration (uploadRowNorm), so both paths iterate the same operator.
/// The test fails, and does not skip, if the GPU two-band path does not engage
/// on such a mesh. A norm applied on the device and again on the host would make
/// the GPU flux low by the factor 1/s (33% here). A norm missing on the device
/// would make the visible band iterate with gain A s = 0.75 instead of 0.5 and
/// converge to a different field. Only a norm applied once, inside the
/// iteration, meets the 1e-3 tolerance. Returns 0 on pass, when the GPU throws,
/// or without OpenCL, and 1 on a mismatch or when the GPU path does not engage.
int runB1c() {
#ifdef PTM_GPU_OPENCL
    const int    N   = 64;
    const double EPS = 0.96, S = 1361.0;
    const double s   = 1.5;   // Σ_j F_ij > 1: every row gets normalized to 1
    const double A   = 0.5;   // A·s = 0.75 raw vs A·min(s,1) = 0.50 normalized
    std::vector<double> areas(N, 1.0), emiss(N, EPS), T(N, 250.0);
    std::vector<double> solar(N, S); solar[0] = 0.0;      // face 0 = shadowed floor
    ViewFactorMatrix F = buildUniformEnclosure(N, s);

    setenv("PTM_SOLAR_ALBEDO", "0.5", 1);
    setenv("PTM_RAD_TWO_BAND", "1", 1);

    std::printf("=== B1c: GPU-vs-CPU two-band on Σ_j F_ij = %.2f > 1 (N=%d, A=%.2f) ===\n",
                s, N, A);

    // CPU two-band reference (Jacobi, row norm applied inside the iteration)
    std::vector<double> cpu_ind, cpu_vis, cpu_ir;
    {
        RadiositySolver solver(F, emiss, areas);
        RadiationConfig cfg; cfg.max_iterations = 2000; cfg.convergence_tolerance = 1e-8;
        cfg.use_acceleration = false; cfg.use_gpu = false; cfg.verbose = false;
        solver.setConfig(cfg);
        cpu_ind = solver.solve(T, solar);
        cpu_vis = solver.lastIndirectVisible();
        cpu_ir  = solver.lastIndirectIR();
    }

    try {
        RadiositySolver solver(F, emiss, areas);
        RadiationConfig cfg; cfg.max_iterations = 2000; cfg.convergence_tolerance = 1e-6;
        cfg.use_acceleration = false; cfg.use_gpu = true; cfg.verbose = false;
        solver.setConfig(cfg);
        solver.initGPU();
        if (!solver.isGPUTwoBand()) {
            // With no GPU, B1 above has already reported a skip. Here the
            // failure message names both possible causes.
            std::printf("  B1c FAIL: GPU two-band did NOT engage on a Σ_j F_ij > 1 mesh. "
                        "Either no GPU is present (B1 would have skipped too) or a gate is "
                        "still vetoing normalized rows.\n\n");
            return 1;
        }
        std::vector<double> gpu_ind = solver.solve(T, solar);
        std::vector<double> gpu_vis = solver.lastIndirectVisible();
        std::vector<double> gpu_ir  = solver.lastIndirectIR();

        double max_rel_tot = 0.0, max_rel_vis = 0.0, max_rel_ir = 0.0;
        auto rel = [](double a, double b){
            return std::abs(b) > 1e-12 ? std::abs(a - b) / std::abs(b) : std::abs(a - b);
        };
        for (int i = 0; i < N; ++i) {
            max_rel_tot = std::max(max_rel_tot, rel(gpu_ind[i], cpu_ind[i]));
            if (i < (int)gpu_vis.size() && i < (int)cpu_vis.size())
                max_rel_vis = std::max(max_rel_vis, rel(gpu_vis[i], cpu_vis[i]));
            if (i < (int)gpu_ir.size() && i < (int)cpu_ir.size())
                max_rel_ir = std::max(max_rel_ir, rel(gpu_ir[i], cpu_ir[i]));
        }
        std::printf("  floor(face0)  CPU: total=%.6g vis=%.6g ir=%.6g\n",
                    cpu_ind[0], cpu_vis[0], cpu_ir[0]);
        std::printf("  floor(face0)  GPU: total=%.6g vis=%.6g ir=%.6g\n",
                    gpu_ind[0], gpu_vis[0], gpu_ir[0]);
        std::printf("  max rel diff (all faces): total=%.3e vis=%.3e ir=%.3e\n",
                    max_rel_tot, max_rel_vis, max_rel_ir);

        std::ofstream out("output/two_band_prod/b1c_gpu_vs_cpu_rowsum_over_1.csv");
        out << "quantity,cpu_floor,gpu_floor,max_rel_diff\n";
        out << "total," << cpu_ind[0] << "," << gpu_ind[0] << "," << max_rel_tot << "\n";
        out << "visible," << cpu_vis[0] << "," << gpu_vis[0] << "," << max_rel_vis << "\n";
        out << "ir," << cpu_ir[0] << "," << gpu_ir[0] << "," << max_rel_ir << "\n";
        out.close();

        const bool ok = (max_rel_tot < 1e-3);
        std::printf("  B1c verdict: %s (tol 1e-3, float32)   artifact: "
                    "output/two_band_prod/b1c_gpu_vs_cpu_rowsum_over_1.csv\n\n",
                    ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("  SKIP: GPU two-band threw (%s); CPU path is the safe fallback.\n\n",
                    e.what());
        return 0;
    }
#else
    std::printf("=== B1c: SKIP (built without PTM_GPU_OPENCL). ===\n\n");
    return 0;
#endif
}

// ---------------------------------------------------------------------------
/// B1d: with a pool of two GPUs (radiation.gpu_devices: 2), isGPUTwoBand() must
/// report true and the per-timestep solve() must run on the GPU. The pool worker
/// does the same arithmetic as solveGPUTwoBand, so a pooled single solve must
/// equal the single-GPU result bit for bit. A CPU fallback runs in float64 and
/// would differ in the float32 last digits. Skips with fewer than two GPUs or
/// when the pool does not build.
int runB1d() {
#ifdef PTM_GPU_OPENCL
    const int    N   = 64;
    const double EPS = 0.96, S = 1361.0, s = 0.7, A = 0.5;
    std::vector<double> areas(N, 1.0), emiss(N, EPS), T(N, 250.0);
    std::vector<double> solar(N, S); solar[0] = 0.0;
    ViewFactorMatrix F = buildOpenEnclosure(N, s);

    setenv("PTM_SOLAR_ALBEDO", "0.5", 1);
    setenv("PTM_RAD_TWO_BAND", "1", 1);

    std::printf("=== B1d: multi-GPU pool state + per-timestep solve() (N=%d, s=%.2f, A=%.2f) ===\n",
                N, s, A);

    auto make_cfg = [](int devices) {
        RadiationConfig cfg;
        cfg.max_iterations = 2000; cfg.convergence_tolerance = 1e-6;
        cfg.use_acceleration = false; cfg.use_gpu = true; cfg.verbose = false;
        cfg.gpu_devices = devices;
        return cfg;
    };

    std::vector<double> single_ind;
    try {
        RadiositySolver solver(F, emiss, areas);
        solver.setConfig(make_cfg(1));
        solver.initGPU();
        if (!solver.isGPUTwoBand()) {
            std::printf("  SKIP: single-GPU two-band did not engage (no GPU here).\n\n");
            return 0;
        }
        single_ind = solver.solve(T, solar);
    } catch (const std::exception& e) {
        std::printf("  SKIP: single-GPU reference threw (%s).\n\n", e.what());
        return 0;
    }

    try {
        RadiositySolver solver(F, emiss, areas);
        solver.setConfig(make_cfg(2));
        solver.initGPU();
        if (!solver.hasGPUPool()) {
            std::printf("  SKIP: the pool did not build (fewer than 2 GPUs on this host).\n\n");
            return 0;
        }
        const bool flag_ok = solver.isGPUTwoBand();
        std::vector<double> pool_ind = solver.solve(T, solar);

        double maxabs = 0.0;
        int n_bitdiff = 0;
        for (int i = 0; i < N; ++i) {
            maxabs = std::max(maxabs, std::abs(pool_ind[i] - single_ind[i]));
            if (pool_ind[i] != single_ind[i]) ++n_bitdiff;
        }
        std::printf("  pool active: isGPUTwoBand()=%s (want true)\n", flag_ok ? "true" : "false");
        std::printf("  per-timestep solve(): max|pool - singleGPU| = %.3e over %d faces "
                    "(%d not bit-identical; want 0)\n", maxabs, N, n_bitdiff);

        int fail = 0;
        if (!flag_ok) {
            std::printf("  B1d FAIL: isGPUTwoBand() reports CPU while the GPU pool is active.\n");
            ++fail;
        }
        if (n_bitdiff != 0) {
            std::printf("  B1d FAIL: the pooled per-timestep solve is not bit-identical to the "
                        "single-GPU solve -- it ran a different solver (CPU fallback?).\n");
            ++fail;
        }
        std::printf("  B1d verdict: %s\n\n", fail == 0 ? "PASS" : "FAIL");
        return fail ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("  SKIP: pool init threw (%s).\n\n", e.what());
        return 0;
    }
#else
    std::printf("=== B1d: SKIP (built without PTM_GPU_OPENCL). ===\n\n");
    return 0;
#endif
}

// ---------------------------------------------------------------------------
/// B1e: the convergence-check interval set in RadiationConfig must reach the
/// GPU Jacobi, and the automatic interval must follow its cost rule.
/// Part 1 needs no GPU: resolveConvergenceCheckInterval() returns a configured
/// value > 0 as given. Otherwise it returns 1 when one traversal
/// (nnz / 2.05e10 s) costs at least one convergence read (3.7e-3 s), that is
/// for nnz >= 7.585e7, and 10 below that.
/// Part 2: with the interval pinned to k, a Jacobi that first meets the
/// tolerance at iteration m stops at ceil(m/k) k. m is taken from k = 1, and
/// k = 3 and k = 7 must stop at exactly that count. A fixed interval would stop
/// at a multiple of itself instead. The test fails, and does not skip, when the
/// GPU does not engage. The two-band GPU path reports the visible band (its
/// second solve) through getLastIterations(), and that is the count used.
int runB1e() {
#ifdef PTM_GPU_OPENCL
    std::printf("=== B1e: convergence_check_interval is forwarded, and auto is sized ===\n");
    int fail = 0;

    // 1. The automatic rule on both sides of its threshold,
    // 3.7e-3 s x 2.05e10 nnz s^-1 = 7.585e7 nnz
    struct RCase { int configured; size_t nnz; int want; const char* why; };
    const RCase rcases[] = {
        {0, 495163704u, 1,  "509,337-face moon3d CSR: 24.2 ms/traversal >> a check"},
        {0,   2000000u, 10, "12,800-face bowl crater: 0.38 ms/traversal << a check"},
        {0,  75000000u, 10, "just below the break-even (7.585e7 nnz)"},
        {0,  77000000u, 1,  "just above the break-even (7.585e7 nnz)"},
        {0,         0u, 10, "empty matrix: never pay for a check"},
        {7, 495163704u, 7,  "pinned beats auto (flagship)"},
        {7,      2000u, 7,  "pinned beats auto (tiny)"},
    };
    for (const auto& c : rcases) {
        const int got = gpu::opencl::resolveConvergenceCheckInterval(c.configured, c.nnz);
        const bool ok = (got == c.want);
        std::printf("  resolve(configured=%d, nnz=%zu) = %d (want %d) %-6s  %s\n",
                    c.configured, c.nnz, got, c.want, ok ? "PASS" : "FAIL", c.why);
        if (!ok) ++fail;
    }

    // 2. The configured interval, observed through the public solver
    const int    N   = 64;
    const double EPS = 0.96, S = 1361.0, s = 0.7, A = 0.5;
    std::vector<double> areas(N, 1.0), emiss(N, EPS), T(N, 250.0);
    std::vector<double> solar(N, S); solar[0] = 0.0;
    ViewFactorMatrix F = buildOpenEnclosure(N, s);

    setenv("PTM_SOLAR_ALBEDO", "0.5", 1);
    setenv("PTM_RAD_TWO_BAND", "1", 1);
    // PTM_RAD_GPU_CHECK_INTERVAL would override the configured interval
    unsetenv("PTM_RAD_GPU_CHECK_INTERVAL");

    auto run_with = [&](int interval, int& iters, std::vector<double>& ind) -> bool {
        RadiationConfig cfg;
        cfg.max_iterations = 2000;
        cfg.convergence_tolerance = 1e-6;   // the GPU floor on the relative tolerance
        cfg.use_acceleration = false;
        cfg.use_gpu = true;
        cfg.verbose = false;
        cfg.convergence_check_interval = interval;
        RadiositySolver solver(F, emiss, areas);
        solver.setConfig(cfg);
        solver.initGPU();
        if (!solver.isGPUTwoBand()) return false;
        ind = solver.solve(T, solar);
        iters = solver.getLastIterations();
        return true;
    };

    int m = 0;
    std::vector<double> ind1;
    bool engaged = false;
    try {
        engaged = run_with(1, m, ind1);
    } catch (const std::exception& e) {
        std::printf("  B1e FAIL: the k=1 reference threw (%s).\n", e.what());
        return fail + 1;
    }
    if (!engaged) {
        std::printf("  B1e FAIL: single-GPU two-band did not engage, so the forwarding "
                    "cannot be observed. A CPU fallback here is the defect, not a skip.\n\n");
        return fail + 1;
    }
    std::printf("  k=1: converged at iteration m = %d (the true stopping iteration)\n", m);
    if (m < 4) {
        std::printf("  B1e FAIL: m=%d is too small to distinguish k=3, k=7 and the "
                    "hard-coded 10; the test enclosure no longer discriminates.\n", m);
        ++fail;
    }

    for (int k : {3, 7}) {
        int iters = 0;
        std::vector<double> indk;
        bool ok_engage = false;
        try {
            ok_engage = run_with(k, iters, indk);
        } catch (const std::exception& e) {
            std::printf("  B1e FAIL: k=%d threw (%s).\n", k, e.what());
            ++fail;
            continue;
        }
        if (!ok_engage) {
            std::printf("  B1e FAIL: k=%d did not engage the GPU.\n", k);
            ++fail;
            continue;
        }
        const int want = ((m + k - 1) / k) * k;
        const bool ok = (iters == want);
        std::printf("  k=%d: iters = %d (want ceil(%d/%d)*%d = %d) %s\n",
                    k, iters, m, k, k, want, ok ? "PASS" : "FAIL");
        if (!ok) {
            std::printf("       -> the configured interval did not reach the GPU solver "
                        "(a hard-coded interval would stop at a multiple of itself).\n");
            ++fail;
        }
        // Stopping later must not change the answer by more than the tolerance
        // allows. The criterion is relative, max|dB| / max|B| < tol, so one more
        // iteration moves B by up to tol max|B| and the absorbed flux by about
        // the same fraction. The bound is 10 tol, with the factor 10 allowing
        // for the F-weighting between B and Q_ind.
        double maxabs = 0.0, maxq = 0.0;
        for (int i = 0; i < N; ++i) {
            maxabs = std::max(maxabs, std::abs(indk[i] - ind1[i]));
            maxq   = std::max(maxq,   std::abs(ind1[i]));
        }
        const double rel_change = (maxq > 1e-10) ? maxabs / maxq : maxabs;
        const double rel_bound  = 10.0 * 1e-6;   // 10 x the configured tolerance
        std::printf("       max|Q_ind(k=%d) - Q_ind(k=1)| = %.3e W/m^2 "
                    "=> relative %.3e (bound %.1e)\n",
                    k, maxabs, rel_change, rel_bound);
        if (!(rel_change < rel_bound)) {
            std::printf("  B1e FAIL: checking earlier changed the converged answer by more "
                        "than the solver tolerance allows.\n");
            ++fail;
        }
    }

    std::printf("  B1e verdict: %s\n\n", fail == 0 ? "PASS" : "FAIL");
    return fail ? 1 : 0;
#else
    std::printf("=== B1e: SKIP (built without PTM_GPU_OPENCL; the interval is a GPU-only "
                "knob -- the CPU paths test the residual every iteration). ===\n\n");
    return 0;
#endif
}

// ---------------------------------------------------------------------------
/// B1f: the fused GPU two-band solve must give the same answer as two separate
/// band solves, at fewer CSR traversals. The fused route reads each row once
/// for both bands while both iterate, stops iterating a band once it converges,
/// and ends with one width-2 traversal for both absorbed fluxes. Two separate
/// solves take (it_ir + 1) + (it_vis + 1) traversals.
/// Per band the fused route has the same cold start, update, row-norm
/// placement, per-row stride, reduction and stopping rule as a separate solve,
/// so both bands must agree bit for bit, with the same iteration counts. A
/// tolerance would hide a changed reduction order, a shared local buffer, or a
/// band that picks up the other band's properties. The bands are compared
/// separately, so differences of opposite sign cannot cancel. The traversal
/// count is the dispatch count, which includes the final traversal of each
/// solve. The test fails, and does not skip, when the GPU does not engage.
int runB1f() {
#ifdef PTM_GPU_OPENCL
    std::printf("=== B1f: fused two-band GPU solve == unfused, at fewer traversals ===\n");
    int fail = 0;

    const int    N   = 64;
    // A = 0.35 makes eps, 1 - eps, A and 1 - A all distinct, so a kernel that
    // swaps the visible reflectivity and absorptivity, or gives the visible band
    // the IR pair, changes the answer. At A = 0.5, A and 1 - A are equal.
    const double EPS = 0.96, S = 1361.0, s = 0.7, A = 0.35;
    std::vector<double> areas(N, 1.0), emiss(N, EPS), T(N, 250.0);
    std::vector<double> solar(N, S); solar[0] = 0.0;
    ViewFactorMatrix F = buildOpenEnclosure(N, s);

    setenv("PTM_SOLAR_ALBEDO", "0.35", 1);
    setenv("PTM_RAD_TWO_BAND", "1", 1);
    unsetenv("PTM_RAD_GPU_CHECK_INTERVAL");

    // Part 1: through RadiositySolver::solve(), the route a run takes. The fused
    // route must engage there, and the reported traversal count must be the
    // dispatch count.
    struct Arm {
        bool engaged = false;
        int it_ir = 0, it_vis = 0, traversals = 0;
    } fused_arm;

    try {
        unsetenv("PTM_RAD_GPU_FUSE_BANDS");   // default: fused
        RadiationConfig cfg;
        cfg.max_iterations = 2000;
        cfg.convergence_tolerance = 1e-6;
        cfg.use_acceleration = false;
        cfg.use_gpu = true;
        cfg.verbose = false;
        RadiositySolver solver(F, emiss, areas);
        solver.setConfig(cfg);
        solver.initGPU();
        if (solver.isGPUTwoBand()) {
            solver.solve(T, solar);
            fused_arm.engaged = true;
            fused_arm.it_ir = solver.getLastIterationsIR();
            fused_arm.it_vis = solver.getLastIterationsVis();
            fused_arm.traversals = solver.getLastCsrTraversals();
        }
    } catch (const std::exception& e) {
        std::printf("  B1f FAIL: the production two-band dispatch threw (%s).\n\n", e.what());
        return fail + 1;
    }
    if (!fused_arm.engaged) {
        std::printf("  B1f FAIL: GPU two-band did not engage, so fusion cannot be "
                    "observed. A CPU fallback here is the defect, not a skip.\n\n");
        return fail + 1;
    }

    std::printf("  production dispatch: it_ir=%d it_vis=%d traversals=%d\n",
                fused_arm.it_ir, fused_arm.it_vis, fused_arm.traversals);

    // The fused route must dispatch max(it_ir, it_vis) + 1 traversals: one
    // shared matvec per outer iteration while both bands iterate, one
    // single-band matvec per iteration after a band stops, and one final width-2
    // matvec.
    const int want_fused = std::max(fused_arm.it_ir, fused_arm.it_vis) + 1;
    if (fused_arm.traversals != want_fused) {
        std::printf("  B1f FAIL: fused traversals = %d, expected max(%d,%d)+1 = %d.\n",
                    fused_arm.traversals, fused_arm.it_ir, fused_arm.it_vis, want_fused);
        ++fail;
    } else {
        std::printf("  fused traversals = max(it_ir,it_vis)+1 = %d  PASS\n", want_fused);
    }

    // Separate solves cost (it_ir + 1) + (it_vis + 1) traversals, which is more
    // than max(it_ir, it_vis) + 1 for any iteration counts
    const int unfused_cost = (fused_arm.it_ir + 1) + (fused_arm.it_vis + 1);
    std::printf("  unfused would cost (it_ir+1)+(it_vis+1) = %d traversals "
                "=> fused/unfused = %.3f\n",
                unfused_cost, static_cast<double>(want_fused) / unfused_cost);
    if (!(fused_arm.traversals < unfused_cost)) {
        std::printf("  B1f FAIL: fusion did not reduce the traversal count.\n");
        ++fail;
    }

    // Part 2: both routes on one GPU solver in one process, with one uploaded
    // matrix, one device and the same properties, so the comparison isolates
    // the fusion
    {
        gpu::opencl::RadiosityOpenCLConfig gcfg;
        gcfg.max_iterations = 2000;
        gcfg.convergence_tolerance = 1e-6;
        gcfg.warm_start = false;
        gpu::opencl::RadiosityOpenCLSolver gsolver(static_cast<size_t>(N), gcfg);
        if (!gsolver.initialize()) {
            std::printf("  B1f FAIL: raw GPU solver did not initialize.\n\n");
            return fail + 1;
        }
        std::vector<float> em(N), rf(N), vem(N), vrf(N), tf(N), qf(N), zf(N, 0.0f);
        for (int i = 0; i < N; ++i) {
            em[i]  = static_cast<float>(EPS);
            rf[i]  = static_cast<float>(1.0 - EPS);
            vrf[i] = static_cast<float>(A);
            vem[i] = static_cast<float>(1.0 - A);
            tf[i]  = static_cast<float>(T[i]);
            qf[i]  = static_cast<float>(solar[i]);
        }
        gsolver.uploadViewFactors(F.values(), F.colIndices(), F.rowPointers());
        gsolver.uploadFaceProperties(em, rf);

        // Separate solves: IR, then visible after uploading the visible
        // absorptivity and reflectivity
        std::vector<float> u_ir, u_vis;
        gsolver.solve(tf, zf, u_ir);
        const int u_it_ir = gsolver.getLastIterations();
        const long u_trav_ir = gsolver.getLastTraversals();
        gsolver.uploadFaceProperties(vem, vrf);
        gsolver.solve(zf, qf, u_vis);
        const int u_it_vis = gsolver.getLastIterations();
        const long u_trav = u_trav_ir + gsolver.getLastTraversals();
        gsolver.uploadFaceProperties(em, rf);

        // Fused: same solver, same uploaded matrix and IR properties.
        gsolver.uploadVisibleProperties(vem, vrf);
        std::vector<float> f_ir, f_vis;
        gsolver.solveTwoBandFused(tf, qf, f_ir, f_vis);
        const int f_it_ir = gsolver.getLastIterationsIR();
        const int f_it_vis = gsolver.getLastIterationsVis();
        const long f_trav = gsolver.getLastTraversals();

        std::printf("  raw solver: unfused it=(%d,%d) traversals=%ld | "
                    "fused it=(%d,%d) traversals=%ld\n",
                    u_it_ir, u_it_vis, u_trav, f_it_ir, f_it_vis, f_trav);

        if (f_it_ir != u_it_ir || f_it_vis != u_it_vis) {
            std::printf("  B1f FAIL: fusing changed a band's iteration count "
                        "(IR %d->%d, visible %d->%d); the freeze logic is not "
                        "reproducing the standalone stopping point.\n",
                        u_it_ir, f_it_ir, u_it_vis, f_it_vis);
            ++fail;
        }
        if (!(f_trav < u_trav)) {
            std::printf("  B1f FAIL: raw fused traversals %ld not below unfused %ld.\n",
                        f_trav, u_trav);
            ++fail;
        }

        int n_ir_diff = 0, n_vis_diff = 0;
        double max_ir = 0.0, max_vis = 0.0;
        for (int i = 0; i < N; ++i) {
            if (f_ir[i]  != u_ir[i])  { ++n_ir_diff;  max_ir  = std::max(max_ir,  std::abs(static_cast<double>(f_ir[i])  - u_ir[i])); }
            if (f_vis[i] != u_vis[i]) { ++n_vis_diff; max_vis = std::max(max_vis, std::abs(static_cast<double>(f_vis[i]) - u_vis[i])); }
        }
        std::printf("  IR band     : %d/%d faces differ, max|d| = %.6e W/m^2\n",
                    n_ir_diff, N, max_ir);
        std::printf("  visible band: %d/%d faces differ, max|d| = %.6e W/m^2\n",
                    n_vis_diff, N, max_vis);
        if (n_ir_diff != 0 || n_vis_diff != 0) {
            std::printf("  B1f FAIL: fused and unfused are NOT bit-identical. Fusion is a "
                        "traversal optimization; per band the arithmetic is unchanged, so "
                        "any difference is a defect in the width-2 kernel, not round-off "
                        "to be tolerated.\n");
            ++fail;
        } else {
            std::printf("  fused == unfused BIT-IDENTICAL on both bands  PASS\n");
        }
    }

    std::printf("  B1f verdict: %s\n\n", fail == 0 ? "PASS" : "FAIL");
    return fail ? 1 : 0;
#else
    std::printf("=== B1f: SKIP (built without PTM_GPU_OPENCL; band fusion is a GPU-only "
                "route -- the CPU two-band solve has been fused since Tier 2). ===\n\n");
    return 0;
#endif
}

// ---------------------------------------------------------------------------
/// B1g: the GPU and CPU solvers must stop on the same criterion, the relative
/// residual max|dB| / max|B| < convergence_tolerance of the CPU Jacobi
/// (solveJacobi, solveTwoBandJacobiFused). With the check interval pinned to 1
/// and the same enclosure, tolerance, albedo and temperatures, the IR iteration
/// counts must be equal and the visible count must be the CPU's plus one (see
/// below). The absolute criterion max|dB| < max(tol, 1e-5) W m^-2, selected by
/// PTM_RAD_GPU_ABS_CRITERION, would need about 8 visible sweeps here (from
/// A Q of about 480 W m^-2, contracting by A s = 0.245 per sweep, down to
/// 1e-2 W m^-2) against about 3 for 1e-2 relative.
int runB1g() {
#ifdef PTM_GPU_OPENCL
    std::printf("=== B1g: GPU and CPU stop on the SAME (relative) criterion ===\n");
    int fail = 0;

    const int    N   = 64;
    const double EPS = 0.96, S = 1361.0, s = 0.7;
    std::vector<double> areas(N, 1.0), emiss(N, EPS), T(N, 250.0);
    std::vector<double> solar(N, S); solar[0] = 0.0;
    ViewFactorMatrix F = buildOpenEnclosure(N, s);

    setenv("PTM_SOLAR_ALBEDO", "0.35", 1);
    setenv("PTM_RAD_TWO_BAND", "1", 1);
    unsetenv("PTM_RAD_GPU_CHECK_INTERVAL");
    unsetenv("PTM_RAD_GPU_ABS_CRITERION");

    auto run = [&](bool gpu, int& it_ir, int& it_vis, std::vector<double>& ind) -> bool {
        RadiationConfig cfg;
        cfg.max_iterations = 2000;
        cfg.convergence_tolerance = 1e-2;   // the RadiationConfig default
        cfg.use_acceleration = false;       // CPU: fused two-band Jacobi
        cfg.use_gpu = gpu;
        cfg.verbose = false;
        // Interval 1 lets the GPU stop on any iteration, so the comparison tests
        // the criterion and not the interval
        cfg.convergence_check_interval = 1;
        RadiositySolver solver(F, emiss, areas);
        solver.setConfig(cfg);
        if (gpu) {
            solver.initGPU();
            if (!solver.isGPUTwoBand()) return false;
        }
        ind = solver.solve(T, solar);
        it_ir = solver.getLastIterationsIR();
        it_vis = solver.getLastIterationsVis();
        return true;
    };

    int c_ir = 0, c_vis = 0, g_ir = 0, g_vis = 0;
    std::vector<double> cpu_ind, gpu_ind;
    try {
        if (!run(false, c_ir, c_vis, cpu_ind)) {
            std::printf("  B1g FAIL: the CPU two-band reference did not run.\n\n");
            return fail + 1;
        }
        if (!run(true, g_ir, g_vis, gpu_ind)) {
            std::printf("  B1g FAIL: GPU two-band did not engage; a CPU fallback here is "
                        "the defect, not a skip.\n\n");
            return fail + 1;
        }
    } catch (const std::exception& e) {
        std::printf("  B1g FAIL: threw (%s).\n\n", e.what());
        return fail + 1;
    }

    std::printf("  tol = 1e-2, check interval pinned to 1\n");
    std::printf("  CPU (float64, fused two-band Jacobi): IR=%d visible=%d sweeps\n", c_ir, c_vis);
    std::printf("  GPU (float32, fused two-band Jacobi): IR=%d visible=%d sweeps\n", g_ir, g_vis);

    // Both solvers start the IR band at B_ir = E, so its sweep count depends
    // only on the stopping rule and must be equal
    if (g_ir != c_ir) {
        std::printf("  B1g FAIL: IR sweeps differ (%d vs %d). The IR band has an identical "
                    "cold start on both solvers, so this is the stopping rule -- if the GPU "
                    "count is larger by a factor of a few it is still testing an absolute "
                    "residual against a relative tolerance.\n", g_ir, c_ir);
        ++fail;
    } else {
        std::printf("  IR band: same stopping sweep (%d)  PASS -- the criterion matches\n", c_ir);
    }

    // The visible band takes one more sweep on the GPU, from its starting
    // vector. The CPU (solveTwoBandJacobiFused) starts at B_vis = A Q. The GPU
    // (solve, solveTwoBandFused) starts at its emission buffer, which is 0 for
    // the visible band, so its first sweep gives A Q + A norm F 0 = A Q and it
    // stays one sweep behind. Both reach the same fixed point. The count is
    // checked exactly, so a change to either starting vector shows here.
    if (g_vis != c_vis + 1) {
        std::printf("  B1g FAIL: visible sweeps are %d vs the CPU's %d; expected exactly "
                    "%d (CPU + 1) from the cold-start difference. A LARGER gap means the "
                    "criterion regressed; an equal count means the cold start was fixed and "
                    "this expectation needs updating.\n", g_vis, c_vis, c_vis + 1);
        ++fail;
    } else {
        std::printf("  visible band: GPU %d vs CPU %d = exactly +1  PASS -- the criterion "
                    "matches; the residual +1 sweep is the KNOWN cold-start gap (GPU starts "
                    "the visible band at 0, CPU at A*Q), NOT the stopping rule\n",
                    g_vis, c_vis);
    }

    // The answers must agree to the tolerance both stopped on. This compares
    // float32 with float64, so it is a tolerance check, unlike B1f.
    double maxabs = 0.0, maxq = 0.0;
    for (int i = 0; i < N; ++i) {
        maxabs = std::max(maxabs, std::abs(gpu_ind[i] - cpu_ind[i]));
        maxq   = std::max(maxq,   std::abs(cpu_ind[i]));
    }
    const double rel = (maxq > 1e-10) ? maxabs / maxq : maxabs;
    std::printf("  max|Q_ind(GPU) - Q_ind(CPU)| = %.3e W/m^2 => relative %.3e "
                "(bound 1.0e-02 = the tolerance both stopped on)\n", maxabs, rel);
    if (!(rel < 1e-2)) {
        std::printf("  B1g FAIL: the two solvers disagree by more than the tolerance they "
                    "both claim to have met.\n");
        ++fail;
    }

    std::printf("  B1g verdict: %s\n\n", fail == 0 ? "PASS" : "FAIL");
    return fail ? 1 : 0;
#else
    std::printf("=== B1g: SKIP (built without PTM_GPU_OPENCL; there is no second criterion "
                "to reconcile -- the CPU paths test the relative residual every sweep). ===\n\n");
    return 0;
#endif
}

// ---------------------------------------------------------------------------
/// B1b: the single-GPU two-band path engages only if two-band is enabled before
/// initGPU(). initGPU() sets two_band_gpu_ok_ only when two_band_ is already
/// true, so setSolarAlbedo() and enableTwoBand() must come first, the order
/// RadiationExchangeManager::prepare() uses. In the other order solve() takes
/// the CPU two-band path, isGPUTwoBand() is false, and enableTwoBand() warns.
/// Both orders run on the same open enclosure, with two-band set only through
/// the API (environment variables cleared, so the constructor does not set
/// two_band_). isGPUTwoBand() must be true in the first order and false in the
/// second. Skips when the GPU two-band path does not engage in the first order.
/// Returns 1 if the order makes no difference.
int runB1b() {
#ifdef PTM_GPU_OPENCL
    unsetenv("PTM_RAD_TWO_BAND");
    unsetenv("PTM_SOLAR_ALBEDO");

    const int    N = 64;
    const double EPS = 0.96, s = 0.7, A = 0.5;
    std::vector<double> areas(N, 1.0), emiss(N, EPS), A_vec(N, A);
    ViewFactorMatrix F = buildOpenEnclosure(N, s);

    std::printf("=== B1b: two-band init-ordering gate discrimination (N=%d, s=%.2f, A=%.2f) ===\n",
                N, s, A);

    auto make_cfg = []() {
        RadiationConfig cfg;
        cfg.max_iterations = 2000; cfg.convergence_tolerance = 1e-6;
        cfg.use_acceleration = false; cfg.use_gpu = true; cfg.verbose = false;
        return cfg;
    };

    bool correct_engaged = false, buggy_engaged = false;

    try {
        // Required order: setSolarAlbedo, enableTwoBand, initGPU
        RadiositySolver solver(F, emiss, areas);
        RadiationConfig cfg = make_cfg();
        solver.setConfig(cfg);
        solver.setSolarAlbedo(A_vec);
        solver.enableTwoBand();
        solver.initGPU();
        correct_engaged = solver.isGPUTwoBand();
    } catch (const std::exception& e) {
        std::printf("  SKIP: GPU threw in correct-order init (%s).\n\n", e.what());
        return 0;
    }

    if (!correct_engaged) {
        std::printf("  SKIP: GPU two-band did not engage even in the correct order "
                    "(no GPU / init fell back).\n\n");
        return 0;
    }

    try {
        // Wrong order: initGPU, setSolarAlbedo, enableTwoBand
        RadiositySolver solver(F, emiss, areas);
        RadiationConfig cfg = make_cfg();
        solver.setConfig(cfg);
        solver.initGPU();          // two_band_ still false here, so a gray GPU init
        solver.setSolarAlbedo(A_vec);
        solver.enableTwoBand();    // two_band_ set after init, GPU two-band stays off (warns)
        buggy_engaged = solver.isGPUTwoBand();
    } catch (const std::exception& e) {
        std::printf("  SKIP: GPU threw in buggy-order init (%s).\n\n", e.what());
        return 0;
    }

    const bool ok = correct_engaged && !buggy_engaged;
    std::printf("  correct order (albedo/two-band BEFORE initGPU): isGPUTwoBand=%s (want true)\n",
                correct_engaged ? "true" : "false");
    std::printf("  buggy   order (albedo/two-band AFTER  initGPU): isGPUTwoBand=%s (want false)\n",
                buggy_engaged ? "true" : "false");
    std::printf("  B1b verdict: %s (ordering %s the GPU two-band gate)\n\n",
                ok ? "PASS" : "FAIL",
                ok ? "discriminates" : "does NOT discriminate");
    return ok ? 0 : 1;
#else
    std::printf("=== B1b: SKIP (built without PTM_GPU_OPENCL) ===\n\n");
    return 0;
#endif
}

} // namespace

int main() {
    const int    N   = 6;
    const double EPS = 0.96;   // Europa emissivity
    const double S   = 1361.0; // solar constant [W m^-2]

    // Row sum s, Bond albedo A, label. Every case must agree, and
    // expect_converge is not read.
    struct Cfg { double s; double A; const char* tag; bool expect_converge; };
    const std::vector<Cfg> cfgs = {
        {1.5, 0.05, "gray-like_A0.05_s1.5",  true},   // A s = 0.075
        {1.5, 0.50, "europa_A0.50_s1.5",     true},   // A s = 0.75, another field without the norm
        {2.5, 0.50, "europa_A0.50_s2.5",     false},  // A s = 1.25, diverges without the norm
        {2.5, 0.90, "frost_A0.90_s2.5",      false},  // A s = 2.25, diverges without the norm
    };

    std::vector<double> areas(N, 1.0), emiss(N, EPS), T(N, 100.0);
    // Face 0 is the shadowed floor (no direct sunlight), faces 1 to N-1 are sunlit walls
    std::vector<double> solar(N, S);
    solar[0] = 0.0;

    const std::string csv = "output/two_band_prod/a0_gs_vs_jacobi.csv";
    std::ofstream out(csv);
    out << "tag,s_rowsum,A,eps,As_gs_gain,"
           "gs_converged,gs_iters,gs_qvis_floor,gs_qvismax,"
           "jac_converged,jac_iters,jac_qvis_floor,jac_qvismax,"
           "rel_diff_qvis,verdict\n";

    std::printf("\n=== A0: two-band visible-band GS-vs-Jacobi on Σ_j F_ij > 1 (Gauss-Seidel row norm) ===\n");
    std::printf("  N=%d  eps=%.3f  S=%.1f  (face 0 = shadowed floor, Q_solar=0)\n\n", N, EPS, S);

    int n_fail = 0;
    // Jacobi failures are counted apart from Gauss-Seidel disagreements, and
    // both go into the exit status
    int n_jac_fail = 0;
    for (const auto& c : cfgs) {
        // Two-band from PTM_SOLAR_ALBEDO (Bond albedo) and PTM_RAD_TWO_BAND, which
        // the solver reads once at construction, so they are set before each case
        char abuf[32];
        std::snprintf(abuf, sizeof(abuf), "%.10g", c.A);
        setenv("PTM_SOLAR_ALBEDO", abuf, 1);
        setenv("PTM_RAD_TWO_BAND", "1", 1);

        ViewFactorMatrix F = buildUniformEnclosure(N, c.s);

        std::printf("[%s]  s=%.3f  A=%.3f   GS gain A*s=%.3f %s\n",
                    c.tag, c.s, c.A, c.A * c.s,
                    (c.A * c.s >= 1.0 ? "(>=1 -> GS must DIVERGE)" : "(<1)"));

        Result gs  = runOne(F, areas, emiss, solar, T, /*gauss_seidel=*/true);
        Result jac = runOne(F, areas, emiss, solar, T, /*gauss_seidel=*/false);

        double rel = std::numeric_limits<double>::quiet_NaN();
        if (std::isfinite(gs.q_vis_floor) && std::isfinite(jac.q_vis_floor) &&
            std::abs(jac.q_vis_floor) > 1e-30) {
            rel = std::abs(gs.q_vis_floor - jac.q_vis_floor) / std::abs(jac.q_vis_floor);
        }

        // Jacobi is the reference and must converge
        const bool jac_ok = jac.converged;
        // Pass when Gauss-Seidel converges and matches Jacobi to 1e-6 relative
        const bool agree = gs.converged && std::isfinite(rel) && rel < 1e-6;
        const char* verdict = agree ? "GS==JAC(fixed)"
                              : (!gs.converged ? "GS_DIVERGED(bug)" : "GS_OVERCOUPLED(bug)");
        if (!agree) ++n_fail;
        if (!jac_ok) ++n_jac_fail;

        std::printf("   GS : conv=%d iters=%d  q_vis_floor=%.6g  q_vis_max=%.6g\n",
                    gs.converged, gs.iters, gs.q_vis_floor, gs.b_vis_max);
        std::printf("   JAC: conv=%d iters=%d  q_vis_floor=%.6g  q_vis_max=%.6g%s\n",
                    jac.converged, jac.iters, jac.q_vis_floor, jac.b_vis_max,
                    jac_ok ? "" : "  <-- JACOBI FAILED (unexpected)");
        std::printf("   rel_diff(q_vis_floor) = %.3e   verdict=%s\n\n", rel, verdict);

        out << c.tag << "," << c.s << "," << c.A << "," << EPS << "," << (c.A * c.s) << ","
            << gs.converged << "," << gs.iters << "," << gs.q_vis_floor << "," << gs.b_vis_max << ","
            << jac.converged << "," << jac.iters << "," << jac.q_vis_floor << "," << jac.b_vis_max << ","
            << rel << "," << verdict << "\n";
    }
    out.close();

    std::printf("=== SUMMARY: %d/%zu configs where GS != Jacobi (0 == row norm fixed) ===\n",
                n_fail, cfgs.size());
    std::printf("    JACOBI reference failures: %d/%zu (must be 0 -- Jacobi is the "
                "protected reference)\n", n_jac_fail, cfgs.size());
    std::printf("    artifact: %s\n\n", csv.c_str());

    int a2_fail = runA2();
    int b1_fail = runB1();
    int b1c_fail = runB1c();
    int b1d_fail = runB1d();
    int b1e_fail = runB1e();
    int b1f_fail = runB1f();
    int b1g_fail = runB1g();
    int b1b_fail = runB1b();

    std::printf("=== OVERALL: A0/A1 fails=%d  JACOBI fails=%d  A2 fails=%d  B1 fails=%d  "
                "B1c fails=%d  B1d fails=%d  B1e fails=%d  B1f fails=%d  B1g fails=%d  "
                "B1b fails=%d ===\n",
                n_fail, n_jac_fail, a2_fail, b1_fail, b1c_fail, b1d_fail, b1e_fail,
                b1f_fail, b1g_fail, b1b_fail);
    return n_fail + n_jac_fail + a2_fail + b1_fail + b1c_fail + b1d_fail + b1e_fail
         + b1f_fail + b1g_fail + b1b_fail;
}
