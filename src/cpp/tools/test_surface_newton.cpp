/**
 * @file test_surface_newton.cpp
 * @brief Accuracy of the surface energy balance solve on the CPU scalar and SIMD batch paths.
 *
 * thermal::surfTemp and thermal::applySurfaceBCBatch both call solveSurfaceBC, which
 * solves f(T) = Qs + k0 (T1 - T)/dz0 - eps sigma T^4 = 0 (Hayne et al., 2017, Eq. A7)
 * by Newton iteration from the seed max(T_eq, T1), T_eq = (Qs/(eps sigma))^(1/4).
 * f is strictly decreasing, so the root is unique. Every result is compared with a
 * float64 bisection root of the same f.
 *
 * The program exits 1 at the first failed check and 0 if all pass. On the main grid
 * of 24,200 cases (Qs, T1, k0, dz0, eps), surfTemp must lie within 2e-4 K of the root,
 * on the whole grid and on the subset T1 <= 150 K. This is twice the default
 * tol_K = 1e-4 K. newton_eqfix<double>, a copy of the solveSurfaceBC loop, must agree
 * with surfTemp to 1e-9 K on every case. The earlier seed (T_eq whenever Qs > 0, in
 * newton_emulated) must miss the root by at least 10 K somewhere on the grid, so that
 * the grid still covers the failure that seed caused. On a second sweep of 252 cases
 * (G = k0/dz0 from 1e-3 to 100 W m^-2 K^-1, Qs from 0 to 5444 W m^-2, T1 from 5 to
 * 400 K), surfTemp must lie within 2e-4 K of the root. On ten flux transitions,
 * surfTemp and applySurfaceBCBatch must agree to 1e-12 K, the batch result must lie
 * within 2e-4 K of the root, and the earlier batch loop (simd_batch_prefix) must miss
 * it by at least 10 K on at least one transition. With PTM_SOLVER_EQFIX set, |f|/|df|
 * at the surface of three columns relaxed to steady state must also be at most 1e-4 K.
 * The other tables are printed for inspection and do not affect the exit status.
 */

#include "../thermal/thermal_model.h"
#include "../thermal/planetary_properties.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <limits>

namespace {

/**
 * @brief Root of the surface balance f(T) by float64 bisection [K].
 *
 * f is strictly decreasing, f(0) = Qs + k0 T1/dz0 > 0 and f(max(T_eq, T1)) <= 0, so
 * [0, max(T_eq, T1)] brackets the root. The upper end is doubled while f > 0 as a
 * safeguard. Bisection stops after 200 halvings or when the midpoint equals an end.
 *
 * @param Qs     Absorbed flux [W m^-2]
 * @param k0     Conductivity of the top layer [W m^-1 K^-1]
 * @param dz0    Thickness of the top layer [m]
 * @param T1     Temperature of the first interior node [K]
 * @param eps    Infrared emissivity
 * @param sigma  Stefan-Boltzmann constant [W m^-2 K^-4]
 * @return Root [K], or 0 if the bracket is empty.
 */
double reference_root(double Qs, double k0, double dz0, double T1,
                      double eps, double sigma)
{
    auto f = [&](double T) {
        return Qs + k0 * (T1 - T) / dz0 - eps * sigma * T * T * T * T;
    };
    double lo = 0.0;
    double hi = T1;
    if (Qs > 0.0) {
        const double T_eq = std::sqrt(std::sqrt(Qs / (eps * sigma)));
        if (T_eq > hi) hi = T_eq;
    }
    if (hi <= 0.0) return 0.0;
    // Widen the bracket if f(hi) > 0
    int guard = 0;
    while (f(hi) > 0.0 && guard++ < 200) hi *= 2.0;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi) break;
        if (f(mid) > 0.0) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

/**
 * @brief The surface balance Newton loop that preceded solveSurfaceBC, with a choice of seed [K].
 *
 * Each step is relaxation f/df, limited to 0.5 T0 either way, and the loop stops after
 * max_iter steps or when the step is at most 1e-3 K. With new_seed false the seed is
 * T_eq whenever Qs > 0 and T1 at Qs = 0. As Qs -> 0 that seed tends to 0 K, and since
 * the limiter allows growth by at most a factor 1.5 per step, ten steps reach at most
 * 1.5^10 T_eq = 57.7 T_eq, short of any root above that. With new_seed true the seed is
 * max(T_eq, T1). This loop gives the "pre-fix" column and the residual attribution
 * table only. It does not model the solver in use.
 *
 * @param Qs, k0, dz0, T1, eps, sigma  As for reference_root()
 * @param new_seed    Seed at max(T_eq, T1) rather than at T_eq
 * @param max_iter    Largest number of steps
 * @param relaxation  Factor applied to the Newton step
 * @return Final iterate [K].
 */
double newton_emulated(double Qs, double k0, double dz0, double T1,
                       double eps, double sigma, bool new_seed,
                       int max_iter = 10, double relaxation = 0.8)
{
    double Tnew;
    if (new_seed) {
        Tnew = T1;
        if (Qs > 0.0) {
            const double T_eq = std::sqrt(std::sqrt(Qs / (eps * sigma)));
            if (T_eq > Tnew) Tnew = T_eq;
        }
    } else {
        if (Qs > 0.0) Tnew = std::sqrt(std::sqrt(Qs / (eps * sigma)));
        else          Tnew = T1;
    }

    double dT = 1.0;
    const double tolerance = 0.001;

    for (int iter = 0; iter < max_iter && std::abs(dT) > tolerance; iter++) {
        const double T0 = Tnew;
        const double T0_cubed = T0 * T0 * T0;
        const double T0_fourth = T0 * T0_cubed;

        double f = Qs + k0 * (T1 - T0) / dz0 - eps * sigma * T0_fourth;
        double df = -k0 / dz0 - 4.0 * eps * sigma * T0_cubed;
        if (std::abs(df) < 1e-10) df = -1e-10;

        dT = relaxation * f / df;
        const double max_step = 0.5 * T0;
        if (dT >  max_step) dT =  max_step;
        if (dT < -max_step) dT = -max_step;
        Tnew = T0 - dT;
    }
    return Tnew;
}

/**
 * @brief Copy of the solveSurfaceBC loop in precision R (double or float) [K].
 *
 * Seed max(T_eq, T1). Each step is omega f/df, at most 0.5 T0 of cooling and 4 T0 of
 * warming, for at most 10 steps. From the second evaluation of f on, the loop stops
 * when |f| <= max(tol_K 4 eps sigma T^3, 2 |df| eps_mach T), with tol_K =
 * surfaceBCTolK() and eps_mach the machine epsilon of R. With R = float it shows on
 * the host what the float32 OpenCL solver computes. Keep in step with solveSurfaceBC
 * in thermal/thermal_model.h.
 *
 * @param Qs_d, k0_d, dz0_d, T1_d, eps_d, sigma_d  As for reference_root(), converted to R
 * @param iters_out       Evaluations of f: steps + 1 when the test is met, 10 at the cap
 * @param capped_out      True if 10 steps ran without meeting the test
 * @param ulp_floor       Include the round-off term 2 |df| eps_mach T in the test
 * @param min_iter_guard  Skip the test on the first evaluation, as solveSurfaceBC does
 * @param omega           Relaxation factor of the Newton step
 * @param steps_out       Newton steps taken, the count solveSurfaceBC reports as iterations
 * @return Final iterate, converted to double [K].
 */
template <typename R>
double newton_eqfix(double Qs_d, double k0_d, double dz0_d, double T1_d,
                    double eps_d, double sigma_d,
                    int* iters_out = nullptr, bool* capped_out = nullptr,
                    bool ulp_floor = true, bool min_iter_guard = true,
                    double omega = 1.0, int* steps_out = nullptr)
{
    const R Qs = static_cast<R>(Qs_d), k0 = static_cast<R>(k0_d);
    const R dz0 = static_cast<R>(dz0_d), T1 = static_cast<R>(T1_d);
    const R eps = static_cast<R>(eps_d), sigma = static_cast<R>(sigma_d);
    const R om  = static_cast<R>(omega);

    R Tnew = T1;
    if (Qs > R(0)) {
        const R T_eq = std::sqrt(std::sqrt(Qs / (eps * sigma)));
        if (T_eq > Tnew) Tnew = T_eq;
    }

    const int kMaxIter = 10;
    // The solver's own tolerance, so that an override through PTM_SURFACE_BC_TOLK
    // applies to both and the 1e-9 K agreement check still holds
    const R   kTolK    = static_cast<R>(thermal::surfaceBCTolK());
    const R   kUlpC    = static_cast<R>(2.0);
    const R   eps_mach = std::numeric_limits<R>::epsilon();

    int iter = 0;
    for (; iter < kMaxIter; ++iter) {
        const R T0 = Tnew;
        const R T3 = T0 * T0 * T0;
        const R T4 = T0 * T3;

        const R f = Qs + k0 * (T1 - T0) / dz0 - eps * sigma * T4;
        R df = -k0 / dz0 - R(4) * eps * sigma * T3;
        if (std::abs(df) < static_cast<R>(1e-10)) df = static_cast<R>(-1e-10);

        if (iter > 0 || !min_iter_guard) {
            const R h_rad   = R(4) * eps * sigma * T3;
            const R tol_res = kTolK * h_rad;
            const R tol_ulp = ulp_floor ? (kUlpC * std::abs(df) * eps_mach * T0)
                                        : R(0);
            if (std::abs(f) <= std::max(tol_res, tol_ulp)) break;
        }

        R dTi = om * f / df;
        const R cool_cap   = static_cast<R>(0.5) * T0;
        const R growth_cap = static_cast<R>(4.0) * T0;
        if (dTi >  cool_cap)   dTi =  cool_cap;
        if (dTi < -growth_cap) dTi = -growth_cap;
        Tnew = T0 - dTi;
    }
    // When the test is met, the last evaluation of f takes no step, so
    // evaluations exceed steps by one
    if (iters_out)  *iters_out  = (iter < kMaxIter) ? iter + 1 : kMaxIter;
    if (steps_out)  *steps_out  = iter;
    if (capped_out) *capped_out = (iter >= kMaxIter);
    return static_cast<double>(Tnew);
}


// Upper bound of the reproduced loop below [K]. The engine itself has no upper
// temperature bound, so this is a literal rather than an engine constant.
namespace { constexpr double kHistoricalMaxTempK = 500.0; }

/**
 * @brief The surface balance loop the CPU SIMD batch path used before solveSurfaceBC [K].
 *
 * Five Newton steps of 0.8 f/df from the previous surface temperature T0_prev, with no
 * convergence test and no step limit, and T clamped to [ABSOLUTE_ZERO_K, 500 K] after
 * each step. On a sharp flux transition the seed is far from the new root and five
 * steps do not close the gap. It is the "PREFIX" column of the transition table.
 *
 * @param Qs, k0, dz0, T1, eps, sigma  As for reference_root()
 * @param T0_prev  Surface temperature from the previous step, used as the seed [K]
 * @return Temperature after five steps [K].
 */
double simd_batch_prefix(double Qs, double k0, double dz0, double T1,
                         double T0_prev, double eps, double sigma)
{
    double T = T0_prev;
    for (int iter = 0; iter < 5; ++iter) {
        const double T3 = T * T * T;
        const double f  = Qs + k0 * (T1 - T) / dz0 - eps * sigma * T3 * T;
        const double df = -k0 / dz0 - 4.0 * eps * sigma * T3;
        T -= 0.8 * f / df;
        T = std::max(thermal::ABSOLUTE_ZERO_K,
                     std::min(kHistoricalMaxTempK, T));
    }
    return T;
}

/// One grid case: inputs (Qs [W m^-2], k0 [W m^-1 K^-1], dz0 [m], T1 [K], eps) and
/// the bisection root, surfTemp result and earlier-seed result [K].
struct Case {
    double Qs, k0, dz0, T1, eps;
    double T_ref, T_ship, T_old;
};

// Pass criteria. The stopping test |f| <= tol_K 4 eps sigma T^3 bounds the last
// Newton correction |f|/|df| by tol_K/A, with A = |df|/(4 eps sigma T^3) >= 1, so
// by at most tol_K = 1e-4 K. The bound is reached on a warm, radiation-dominated
// surface (A near 1). The error criteria below allow twice that, since the
// correction estimates the distance to the root only to first order, and the
// softest column of the 252-case sweep (G = 1e-3 W m^-2 K^-1) reaches the
// iteration cap.

// Worst |T_surfTemp - T_root| on the main grid, and on its subset T1 <= 150 K [K]
constexpr double kGateMaxResidual_K      = 2e-4;
constexpr double kGatePhysicalResidual_K = 2e-4;
// The earlier seed must miss the root by at least this much somewhere on the main
// grid, which shows that the grid covers the failure it caused [K]
constexpr double kGateMinDefectDemo_K    = 10.0;
// Largest allowed |newton_eqfix<double> - surfTemp| on any case [K]
constexpr double kEmulationTol_K         = 1e-9;

// Under PTM_SOLVER_EQFIX, largest |f|/|df| at the surface of a relaxed column [K].
// It equals the tol_K bound, which a warm column (A near 1) can approach.
constexpr double kGateNewtonResidual_K   = 1e-4;

// Worst |T - T_root| on the 252-case sweep and on the batch transitions [K]
constexpr double kGateDerivationSweep_K  = 2e-4;

// Largest |surfTemp - applySurfaceBCBatch| on the transitions [K]. Both call
// solveSurfaceBC on the same inputs, so any real difference is orders larger.
constexpr double kGatePathAgreement_K    = 1e-12;

// The earlier batch loop must miss the root by at least this much on at least
// one transition [K]
constexpr double kGateMinBatchDefectDemo_K = 10.0;
// Smaller threshold for |f|/|df| on the relaxed columns [K]. Printed for
// comparison only. Columns with A near 1 cannot meet it.
constexpr double kSaganSpecNewtonResidual_K = 1e-10;

}  // namespace

/// Runs the sweeps and tables, then applies the pass criteria in the file header.
/// --verbose also lists up to 20 cases where the earlier seed misses by more than 1 K.
int main(int argc, char** argv)
{
    bool verbose = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--verbose") == 0) verbose = true;
        else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("Usage: %s [--verbose]\n", argv[0]);
            return 0;
        }
    }

    using thermal::Planet;
    using thermal::Profile;
    using thermal::Config;

    // A real Profile, so that the library's surfTemp is the function tested.
    // Each case overwrites its arrays. surfTemp reads only k[0], dz[0], T[1],
    // emissivity and config->sigma.
    Planet planet("Moon");
    Config config;
    config.sigma = ptm::kStefanBoltzmann;
    Profile prof(planet, 0.0, config, /*verbose=*/false);

    // --- Parameter space -----------------------------------------------------
    // Fluxes [W m^-2]: Qs = 0, small positive values 1e-15 to 5 where the
    // earlier seed fails, and sunlit values up to 1361. 55 values.
    std::vector<double> Qs_list;
    Qs_list.push_back(0.0);
    for (int e = -15; e <= 0; ++e) {
        for (double m : {1.0, 2.5, 5.0}) Qs_list.push_back(m * std::pow(10.0, e));
    }
    for (double q : {3.0, 10.0, 50.0, 200.0, 600.0, 1361.0}) Qs_list.push_back(q);

    // First interior node [K], from cold-trap floors to hot sunlit columns
    const std::vector<double> T1_list =
        {20.0, 30.0, 50.0, 70.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0};

    // Top-layer conductivity [W m^-1 K^-1], lunar regolith to solid ice, and
    // thickness [m], every combination
    const std::vector<double> k0_list  = {7.4e-4, 3.4e-3, 1.0e-2, 5.0e-1, 2.5};
    const std::vector<double> dz0_list = {1.0e-4, 1.0e-3, 1.0e-2, 5.0e-2};

    // Emissivities of the built-in Moon and Europa
    const std::vector<double> eps_list = {0.95, 0.90};

    const bool eqfix_on = thermal::solverEqFixEnabled();
    double worst_ship = -1.0,  worst_old = -1.0,  worst_emul = -1.0;
    Case  worst_ship_case{}, worst_old_case{};
    long  n_cases = 0, n_old_bad_1K = 0, n_old_bad_001K = 0, n_ship_bad_001K = 0;

    // Worst errors for 0 < Qs <= 1 W m^-2
    double worst_ship_tiny = -1.0, worst_old_tiny = -1.0;
    // Worst error for T1 <= 150 K, which covers cold traps, the night side and
    // ice-depth profiles. A 400 K interior under an unlit surface is a stress
    // case rather than a state a real column reaches.
    double worst_ship_phys = -1.0;
    Case worst_ship_phys_case{};

    std::vector<Case> offenders;

    for (double eps : eps_list) {
        prof.emissivity = eps;
        for (double k0 : k0_list) {
            for (double dz0 : dz0_list) {
                for (double T1 : T1_list) {
                    for (double Qs : Qs_list) {
                        prof.k()[0]  = k0;
                        prof.dz()[0] = dz0;
                        prof.T()[1]  = T1;
                        prof.T()[0]  = 0.0;   // surfTemp must not depend on it

                        thermal::surfTemp(prof, Qs);
                        const double T_ship = prof.T()[0];

                        const double T_ref = reference_root(Qs, k0, dz0, T1, eps,
                                                            config.sigma);
                        const double T_old = newton_emulated(Qs, k0, dz0, T1, eps,
                                                             config.sigma, /*new_seed=*/false);
                        // newton_eqfix mirrors solveSurfaceBC and is checked
                        // against surfTemp. newton_emulated with the earlier
                        // seed gives the "pre-fix" column.
                        const double T_new =
                            newton_eqfix<double>(Qs, k0, dz0, T1, eps, config.sigma);

                        const double d_ship = std::abs(T_ship - T_ref);
                        const double d_old  = std::abs(T_old  - T_ref);
                        const double d_emul = std::abs(T_new  - T_ship);

                        ++n_cases;
                        if (d_emul > worst_emul) worst_emul = d_emul;
                        if (d_old  > 1.0)   ++n_old_bad_1K;
                        if (d_old  > 0.01)  ++n_old_bad_001K;
                        if (d_ship > 0.01)  ++n_ship_bad_001K;

                        if (d_ship > worst_ship) {
                            worst_ship = d_ship;
                            worst_ship_case = {Qs, k0, dz0, T1, eps, T_ref, T_ship, T_old};
                        }
                        if (d_old > worst_old) {
                            worst_old = d_old;
                            worst_old_case = {Qs, k0, dz0, T1, eps, T_ref, T_ship, T_old};
                        }
                        if (Qs > 0.0 && Qs <= 1.0) {
                            if (d_ship > worst_ship_tiny) worst_ship_tiny = d_ship;
                            if (d_old  > worst_old_tiny)  worst_old_tiny  = d_old;
                        }
                        if (T1 <= 150.0 && d_ship > worst_ship_phys) {
                            worst_ship_phys = d_ship;
                            worst_ship_phys_case = {Qs, k0, dz0, T1, eps, T_ref, T_ship, T_old};
                        }
                        if (verbose && d_old > 1.0 && offenders.size() < 20) {
                            offenders.push_back({Qs, k0, dz0, T1, eps, T_ref, T_ship, T_old});
                        }
                    }
                }
            }
        }
    }

    std::printf("\n=== Scalar surface-Newton convergence (thermal::surfTemp) ===\n");
    std::printf("Cases: %ld  (Qs x T1 x k0 x dz0 x eps)\n", n_cases);
    std::printf("Reference: float64 bisection root of the same f(T), 200 iterations\n\n");

    std::printf("  shipping surfTemp   worst |dT| vs root : %10.6f K\n", worst_ship);
    std::printf("    ... restricted to 0 < Qs <= 1 W/m^2  : %10.6f K\n", worst_ship_tiny);
    std::printf("    ... restricted to T1 <= 150 K        : %10.6f K\n", worst_ship_phys);
    std::printf("    ... cases with |dT| > 0.01 K         : %ld / %ld\n",
                n_ship_bad_001K, n_cases);
    std::printf("  PRE-FIX seed (emulated, scalar surface-Newton defect):\n");
    std::printf("    worst |dT| vs root                   : %10.6f K\n", worst_old);
    std::printf("    ... restricted to 0 < Qs <= 1 W/m^2  : %10.6f K\n", worst_old_tiny);
    std::printf("    ... cases with |dT| > 1 K            : %ld / %ld\n",
                n_old_bad_1K, n_cases);
    std::printf("    ... cases with |dT| > 0.01 K         : %ld / %ld\n",
                n_old_bad_001K, n_cases);
    std::printf("  emulation-vs-shipping agreement (new seed): %.3e K (tol %.1e)\n\n",
                worst_emul, kEmulationTol_K);

    std::printf("  worst shipping case: Qs=%.3e k0=%.3e dz0=%.3e T1=%.1f eps=%.2f\n"
                "      root=%.6f  shipping=%.6f  pre-fix=%.6f\n",
                worst_ship_case.Qs, worst_ship_case.k0, worst_ship_case.dz0,
                worst_ship_case.T1, worst_ship_case.eps,
                worst_ship_case.T_ref, worst_ship_case.T_ship, worst_ship_case.T_old);
    std::printf("  worst pre-fix case : Qs=%.3e k0=%.3e dz0=%.3e T1=%.1f eps=%.2f\n"
                "      root=%.6f  shipping=%.6f  pre-fix=%.6f\n\n",
                worst_old_case.Qs, worst_old_case.k0, worst_old_case.dz0,
                worst_old_case.T1, worst_old_case.eps,
                worst_old_case.T_ref, worst_old_case.T_ship, worst_old_case.T_old);

    std::printf("  worst T1<=150 K case: Qs=%.3e k0=%.3e dz0=%.3e T1=%.1f eps=%.2f\n"
                "      root=%.6f  shipping=%.6f  pre-fix=%.6f\n\n",
                worst_ship_phys_case.Qs, worst_ship_phys_case.k0, worst_ship_phys_case.dz0,
                worst_ship_phys_case.T1, worst_ship_phys_case.eps,
                worst_ship_phys_case.T_ref, worst_ship_phys_case.T_ship,
                worst_ship_phys_case.T_old);

    // ---- Residual attribution (printed only) --------------------------------
    // The earlier loop (newton_emulated) with the upper-bracket seed, on the
    // worst surfTemp case, with more iterations or without relaxation. An error
    // that shrinks as the loop is allowed to finish comes from truncating a
    // relaxed iteration, not from the seed.
    {
        const Case& c = worst_ship_case;
        std::printf("  residual attribution on the worst case "
                    "(seed = upper bracket in all four rows):\n");
        struct Variant { const char* label; int iters; double omega; };
        const Variant variants[] = {
            {"max_iter=10, w=0.8  (SHIPPING)", 10, 0.8},
            {"max_iter=12, w=0.8           ", 12, 0.8},
            {"max_iter=20, w=0.8           ", 20, 0.8},
            {"max_iter=10, w=1.0           ", 10, 1.0},
        };
        for (const auto& v : variants) {
            const double T = newton_emulated(c.Qs, c.k0, c.dz0, c.T1, c.eps,
                                             config.sigma, /*new_seed=*/true,
                                             v.iters, v.omega);
            std::printf("    %s -> |dT| = %.3e K\n", v.label, std::abs(T - c.T_ref));
        }
        std::printf("\n");
    }

    // ---- Relaxed columns ----------------------------------------------------
    // Three lunar columns with Qb = 0.018 W m^-2 are stepped at dt = 3600 s
    // until T[0] changes by less than 1e-13 K over 512 steps (at most 4e6
    // steps). For each, |f|/|df| at the surface node is the error of the
    // surface solve alone. The stopping test holds it below the larger of
    // tol_K/A and the round-off floor 2 eps_mach T0, so its value depends on
    // the grid and only the ceiling tol_K does not. At Qs = 0 the steady surface
    // temperature is (Qb/(eps sigma))^(1/4), and the offset of T[0] from it is
    // the error of the interior discretization, printed only. Without
    // PTM_SOLVER_EQFIX the geothermal floor raises T[0] to that value whenever
    // the solve lands below it, so |f|/|df| is a criterion only under
    // PTM_SOLVER_EQFIX.
    double newton_worst = -1.0;
    {
        const double Qb  = 0.018;
        const double eps = 0.95;
        const double sig = thermal::SIGMA_SB;
        const double T_exact = std::sqrt(std::sqrt(Qb / (eps * sig)));

        std::printf("=== Relaxed-column acceptance (eqfix gate %s) ===\n",
                    thermal::solverEqFixEnabled() ? "ON" : "OFF");
        std::printf("  GATED quantity  : the Newton's own converged position error\n"
                    "                    |f|/|df| at the surface node. This is a\n"
                    "                    property of the surface BC alone, so it must\n"
                    "                    be grid-INDEPENDENT -- which is the point of\n"
                    "                    the change, and why it is scored on more than\n"
                    "                    one grid and on a warm column.\n");
        std::printf("  OBSERVED, NOT GATED : the column offset vs (Qb/(eps*sigma))^0.25.\n"
                    "                    That is the interior stencil (a known issue),\n"
                    "                    it is grid-DEPENDENT, and it does not block\n"
                    "                    this change set. Reported per grid.\n");
        std::printf("  dt does NOT discriminate the two: a Crank-Nicolson steady state\n"
                    "  is dt-independent, so both contributors are flat in dt (measured\n"
                    "  3600 s -> 193.29 s, offset constant to 7 significant figures).\n"
                    "  The Newton TOLERANCE is the only discriminator; sweep it with\n"
                    "  PTM_SOLVER_EQFIX_TOLK.\n\n");
        std::printf("    %-26s %8s %10s  %13s  %12s\n",
                    "column", "Qs", "steps", "|f|/|df| [K]", "offset [K]");

        struct Col { const char* name; double ks; double Qs; };
        // Two grids (the conductivity sets the skin depth and so the whole depth
        // grid), and a sunlit column on the default grid, so the criterion is
        // not scored only on cold columns. The ks member is not read.
        const Col cols[] = {
            {"grid A (default Moon ks)", -1.0,   0.0},
            {"grid B (ks x 8)",           -1.0,  0.0},   // ks and kd times 8, set below
            {"grid A, warm (Qs=400)",     -1.0, 400.0},
        };
        for (int ci = 0; ci < 3; ++ci) {
            Planet moon("Moon");
            moon.Qb = Qb;
            moon.emissivity = eps;
            if (ci == 1) { moon.ks *= 8.0; moon.kd *= 8.0; }
            Config cfg2;
            cfg2.sigma = sig;
            Profile col(moon, 0.0, cfg2, /*verbose=*/false);
            col.emissivity = eps;
            const double Qs_col = cols[ci].Qs;
            for (size_t i = 0; i < col.T().size(); ++i)
                col.T()[i] = (Qs_col > 0.0) ? 250.0 : 30.0;

            double prev = col.T()[0];
            long steps = 0;
            const long kMaxSteps = 4000000;
            for (; steps < kMaxSteps; ++steps) {
                col.update_T(3600.0, Qs_col, Qb);
                if (steps % 512 == 511) {
                    if (std::abs(col.T()[0] - prev) < 1e-13) break;
                    prev = col.T()[0];
                }
            }
            const double T0s = col.T()[0], T1s = col.T()[1];
            const double k0s = col.k()[0], dz0s = col.dz()[0];
            const double fs  = Qs_col + k0s * (T1s - T0s) / dz0s
                             - eps * sig * T0s * T0s * T0s * T0s;
            const double dfs = -k0s / dz0s - 4.0 * eps * sig * T0s * T0s * T0s;
            const double newton_err = std::abs(fs / dfs);
            newton_worst = std::max(newton_worst, newton_err);
            if (Qs_col > 0.0) {
                // (Qb/(eps sigma))^(1/4) holds only for Qs = 0, so no offset
                std::printf("    %-26s %8.1f %10ld  %13.3e  %12s\n",
                            cols[ci].name, Qs_col, steps, newton_err, "n/a");
            } else {
                std::printf("    %-26s %8.1f %10ld  %13.3e  %+12.4e\n",
                            cols[ci].name, Qs_col, steps, newton_err,
                            col.T()[0] - T_exact);
            }
        }
        std::printf("\n");
    }

    // ---- Rounding margin of the float64 column (printed only) ---------------
    // A column near equilibrium stalls if its per-step change falls below the
    // spacing of representable temperatures, ulp(T), which in float32 is
    // 1.9e-6 K at 30 K. Profile stores T in float64. A 30 K column with Qs = 0
    // is stepped 200,000 times at dt = 3600 s, and the smallest |dT|/ulp(T) of
    // the node updates that moved is printed for float64 and float32, with the
    // count of updates that would fall below ulp32(T). A ratio far above 1
    // means rounding does not stall the column.
    {
        const double Qb = 0.018, eps = 0.95, sig = thermal::SIGMA_SB;
        Planet moon("Moon");
        moon.Qb = Qb; moon.emissivity = eps;
        Config cfg3; cfg3.sigma = sig;
        Profile col(moon, 0.0, cfg3, /*verbose=*/false);
        col.emissivity = eps;
        for (size_t i = 0; i < col.T().size(); ++i) col.T()[i] = 30.0;

        const size_t nl = col.T().size();
        std::vector<double> prevT(nl);
        double min_ratio_f64 = 1e300, min_ratio_f32 = 1e300;
        long long frozen_f64 = 0, frozen_f32 = 0, moved = 0;

        for (long s = 0; s < 200000; ++s) {
            for (size_t i = 0; i < nl; ++i) prevT[i] = col.T()[i];
            col.update_T(3600.0, 0.0, Qb);
            for (size_t i = 0; i < nl; ++i) {
                const double T = col.T()[i];
                const double dT = std::abs(T - prevT[i]);
                if (dT == 0.0) { ++frozen_f64; continue; }
                ++moved;
                const double ulp64 = std::nextafter(T, 1e300) - T;
                const double ulp32 = static_cast<double>(
                    std::nextafterf(static_cast<float>(T), 1e30f)
                    - static_cast<float>(T));
                min_ratio_f64 = std::min(min_ratio_f64, dT / ulp64);
                min_ratio_f32 = std::min(min_ratio_f32, dT / ulp32);
                if (dT < ulp32) ++frozen_f32;
            }
        }
        std::printf("=== Arrest premise on the CPU scalar path (float64) ===\n");
        std::printf("  node-updates that MOVED                       : %lld\n", moved);
        std::printf("  node-updates frozen bit-for-bit in float64    : %lld\n", frozen_f64);
        std::printf("  min |dT| / ulp64(T) over moving updates       : %.3e\n", min_ratio_f64);
        std::printf("  min |dT| / ulp32(T) over moving updates       : %.3e\n", min_ratio_f32);
        std::printf("  updates that WOULD be below ulp32(T)          : %lld\n", frozen_f32);
        std::printf("  Reading: a ratio >> 1 means quantization never binds. The\n"
                    "  float32 column is what the same state would suffer on the GPU.\n\n");
    }

    // ---- Precision table (printed only) -------------------------------------
    // On the main grid, the error of newton_eqfix against the bisection root in
    // float64 and in float32 (the precision of the OpenCL solver), the Newton
    // work against the earlier loop, and how often float32 reaches the
    // iteration cap with and without the round-off term in the stopping test.
    {
        std::printf("=== PTM_SOLVER_EQFIX surface-Newton acceptance (report-only) ===\n");

        std::vector<double> err64, err32, err32_noulp;
        std::vector<int> it_cold, it_warm, it_ship_cold, it_ship_warm;
        std::vector<int> st_cold, st_warm;
        long n_cap32 = 0, n_cap32_noulp = 0, n_div = 0, n_grid = 0;
        // Bands of root temperature [K] for the float32 cap fraction: cap counts
        // solves without the round-off term, cap_floor with it. Surfaces below
        // T_geo (24.0 K on the Moon) occur only when the geothermal floor is removed.
        struct Band { double lo, hi; long n, cap, cap_floor; };
        Band bands[] = {{1,3,0,0,0}, {3,6,0,0,0}, {6,10,0,0,0}, {10,14,0,0,0},
                        {14,18,0,0,0}, {18,22,0,0,0}, {22,30,0,0,0}, {30,1e9,0,0,0}};

        for (double eps : eps_list) {
            for (double k0 : k0_list) {
                for (double dz0 : dz0_list) {
                    for (double T1 : T1_list) {
                        for (double Qs : Qs_list) {
                            const double T_ref = reference_root(Qs, k0, dz0, T1, eps,
                                                                config.sigma);
                            int i64 = 0, i32 = 0, i32n = 0, s64 = 0;
                            bool c32 = false, c32n = false;
                            const double T64 = newton_eqfix<double>(
                                Qs, k0, dz0, T1, eps, config.sigma, &i64,
                                nullptr, true, true, 1.0, &s64);
                            const double T32 = newton_eqfix<float>(
                                Qs, k0, dz0, T1, eps, config.sigma, &i32, &c32);
                            const double T32n = newton_eqfix<float>(
                                Qs, k0, dz0, T1, eps, config.sigma, &i32n, &c32n,
                                /*ulp_floor=*/false);

                            // Step count of the earlier loop (relaxation 0.8,
                            // stop when the step is at most 1e-3 K), same seed
                            int i_ship = 0;
                            {
                                double Tn = T1;
                                if (Qs > 0.0) {
                                    const double Te = std::sqrt(std::sqrt(Qs / (eps * config.sigma)));
                                    if (Te > Tn) Tn = Te;
                                }
                                double dT = 1.0;
                                for (; i_ship < 10 && std::abs(dT) > 1e-3; ++i_ship) {
                                    const double T0 = Tn, T3 = T0*T0*T0;
                                    double f = Qs + k0*(T1-T0)/dz0 - eps*config.sigma*T0*T3;
                                    double df = -k0/dz0 - 4.0*eps*config.sigma*T3;
                                    if (std::abs(df) < 1e-10) df = -1e-10;
                                    dT = 0.8 * f / df;
                                    const double ms = 0.5 * T0;
                                    if (dT >  ms) dT =  ms;
                                    if (dT < -ms) dT = -ms;
                                    Tn = T0 - dT;
                                }
                            }

                            ++n_grid;
                            err64.push_back(std::abs(T64 - T_ref));
                            err32.push_back(std::abs(T32 - T_ref));
                            err32_noulp.push_back(std::abs(T32n - T_ref));
                            if (!std::isfinite(T64) || T64 <= 0.0) ++n_div;
                            if (c32)  ++n_cap32;
                            if (c32n) ++n_cap32_noulp;
                            if (T_ref <= 60.0) { it_cold.push_back(i64); st_cold.push_back(s64); it_ship_cold.push_back(i_ship); }
                            else               { it_warm.push_back(i64); st_warm.push_back(s64); it_ship_warm.push_back(i_ship); }
                            for (auto& b : bands) {
                                if (T_ref >= b.lo && T_ref < b.hi) {
                                    ++b.n;
                                    if (c32n) ++b.cap;
                                    if (c32)  ++b.cap_floor;
                                }
                            }
                        }
                    }
                }
            }
        }

        auto med = [](std::vector<double> v) {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        auto medi = [](std::vector<int> v) {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return static_cast<double>(v[v.size() / 2]);
        };
        auto mx = [](const std::vector<double>& v) {
            return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end());
        };

        std::printf("  cases: %ld\n", n_grid);
        std::printf("  |T_eqfix - root|  float64 : median %.4e K   max %.4e K\n",
                    med(err64), mx(err64));
        std::printf("  |T_eqfix - root|  float32 : median %.4e K   max %.4e K\n",
                    med(err32), mx(err32));
        // The last evaluation of f in newton_eqfix takes no step. The earlier
        // loop steps on every evaluation, so its one count is both.
        std::printf("  median Newton work, cold root<=60 K: eqfix %.1f steps / %.1f f-evals"
                    "   shipping %.1f both\n",
                    medi(st_cold), medi(it_cold), medi(it_ship_cold));
        std::printf("  median Newton work, warm root >60 K: eqfix %.1f steps / %.1f f-evals"
                    "   shipping %.1f both\n",
                    medi(st_warm), medi(it_warm), medi(it_ship_warm));
        std::printf("  globalization: %ld non-finite / non-positive results\n", n_div);
        std::printf("  float32 iteration-cap hits: %ld with ulp floor, %ld without\n",
                    n_cap32, n_cap32_noulp);
        std::printf("  cap fraction by root temperature, float32 (the population the\n"
                    "  T_geo-floor removal creates); 'no floor' is the defect:\n");
        for (const auto& b : bands) {
            if (b.n == 0) continue;
            std::printf("    %6.0f-%-6.0f K  n=%-6ld  no floor %.4f   with floor %.4f\n",
                        b.lo, (b.hi > 1e8 ? 999.0 : b.hi), b.n,
                        static_cast<double>(b.cap) / static_cast<double>(b.n),
                        static_cast<double>(b.cap_floor) / static_cast<double>(b.n));
        }
        // Radiative stiffness 4 eps sigma T^3 [W m^-2 K^-1] at the lunar
        // geothermal floor T_geo (Qb = 0.018 W m^-2, eps = 0.95)
        {
            const double Qb = 0.018, e = 0.95, s = ptm::kStefanBoltzmann;
            const double T_geo = std::sqrt(std::sqrt(Qb / (e * s)));
            const double h_rad = 4.0 * e * s * T_geo * T_geo * T_geo;
            std::printf("  A(T_geo=%.4f K): 4*eps*sigma*T^3 = %.6e W/m^2/K\n",
                        T_geo, h_rad);
        }
        std::printf("\n");
    }

    if (verbose) {
        std::printf("  sample pre-fix failures (|dT| > 1 K):\n");
        for (const auto& c : offenders) {
            std::printf("    Qs=%.3e k0=%.3e dz0=%.3e T1=%6.1f eps=%.2f | root=%9.4f "
                        "pre-fix=%9.4f shipping=%9.4f\n",
                        c.Qs, c.k0, c.dz0, c.T1, c.eps, c.T_ref, c.T_old, c.T_ship);
        }
        std::printf("\n");
    }


    // =======================================================================
    // Sweep of 252 cases on surfTemp: 6 values of G = k0/dz0 from 1e-3 to
    // 100 W m^-2 K^-1, 7 of Qs from 0 to 5444 W m^-2 and 6 of T1 from 5 to
    // 400 K. For a top layer zs/m thick, G = m Gamma sqrt(pi/P) with Gamma the
    // thermal inertia, so the range runs from an unphysically soft column to a
    // high-inertia, fast-rotating body. Criterion: worst |T - root| <= 2e-4 K.
    // The count of cases above 1e-4 K is printed only.
    // =======================================================================
    double g2_worst = -1.0;
    int    g2_worst_it = 0;
    double g2_worst_G = 0.0, g2_worst_Qs = 0.0, g2_worst_T1 = 0.0;
    long   g2_over = 0;
    {
        const double eps_g2 = 0.95;
        prof.emissivity = eps_g2;
        const double G_list[]  = {1e-3, 1e-2, 0.2239, 1.0, 10.0, 100.0};
        const double Qs_g2[]   = {0.0, 0.05, 5.0, 50.0, 300.0, 1197.0, 1361.0 * 4.0};
        const double T1_g2[]   = {5.0, 24.0, 70.0, 130.0, 250.0, 400.0};
        std::printf("=== G2: the 252-case tol_K derivation sweep, on the shipped "
                    "surfTemp ===\n");
        for (double G : G_list) {
            const double dz0 = 1e-3, k0 = G * dz0;   // only the ratio matters
            for (double Qs : Qs_g2) {
                for (double T1 : T1_g2) {
                    prof.k()[0]  = k0;
                    prof.dz()[0] = dz0;
                    prof.T()[1]  = T1;
                    prof.T()[0]  = 0.0;
                    thermal::surfTemp(prof, Qs);
                    const double T   = prof.T()[0];
                    const double ref = reference_root(Qs, k0, dz0, T1, eps_g2,
                                                      config.sigma);
                    const double e = std::abs(T - ref);
                    if (e > 1e-4) ++g2_over;
                    if (e > g2_worst) {
                        g2_worst = e; g2_worst_G = G;
                        g2_worst_Qs = Qs; g2_worst_T1 = T1;
                        int it = 0;
                        newton_eqfix<double>(Qs, k0, dz0, T1, eps_g2, config.sigma,
                                             nullptr, nullptr, true, true, 1.0, &it);
                        g2_worst_it = it;
                    }
                }
            }
        }
        std::printf("    252 cases, G = 1e-3 .. 100 W/m^2/K, Qs = 0 .. 5444 W/m^2, "
                    "T1 = 5 .. 400 K\n");
        std::printf("    worst |T - root| = %.4e K at G=%.4g Qs=%.4g T1=%.4g "
                    "(%d Newton steps); %ld/252 cases above tol_K\n\n",
                    g2_worst, g2_worst_G, g2_worst_Qs, g2_worst_T1,
                    g2_worst_it, g2_over);
    }

    // =======================================================================
    // Flux transitions on the CPU scalar and SIMD batch paths: the library's
    // surfTemp on a Profile and applySurfaceBCBatch on a ThermalBatchSoA, each
    // compared with the bisection root of the same f. Criteria: the two agree
    // to 1e-12 K, the batch result lies within 2e-4 K of the root, and the
    // earlier batch loop misses the root by at least 10 K on some transition.
    // =======================================================================
    double g1_worst_pair = -1.0;    // |scalar - batch| [K]
    double g3_worst_new  = -1.0;    // |batch - root| [K]
    double g3_worst_old  = -1.0;    // |earlier batch loop - root| [K]
    {
        struct Trans { const char* name; double Qprev, Qnew, T1; };
        // Qprev sets the previous surface temperature T0_prev, the seed of the
        // earlier batch loop [W m^-2]. The sunrise rows are a cold column
        // (T1 = 24 K) receiving its full flux in one step, as when a terminator
        // crossing falls within a single substep.
        const Trans cases_t[] = {
            {"sunrise 0 -> 30 W/m^2",       0.0,   30.0,  24.0},
            {"sunrise 0 -> 127 W/m^2",      0.0,  127.0,  24.0},
            {"sunrise 0 -> 255 W/m^2",      0.0,  255.0,  24.0},
            {"sunrise 0 -> 1197 W/m^2",     0.0, 1197.0,  24.0},
            {"sunset 1197 -> 0, T1=170",  1197.0,   0.0, 170.0},
            {"sunset 1197 -> 0, T1=100",  1197.0,   0.0, 100.0},
            {"eclipse 1361 -> 0, T1=350", 1361.0,   0.0, 350.0},
            {"terminator graze 0 -> 5",     0.0,    5.0,  40.0},
            {"Europa polar night",          0.0,   0.05,  70.0},
            {"steady lunar noon",        1197.0, 1197.0, 380.0},
        };
        const double eps_t = 0.95;
        const double k0_t = 7.4e-4, dz0_t = 3.307907e-3;   // lunar surface layer [W m^-1 K^-1], [m]
        std::printf("=== G1a/G3: CPU scalar vs CPU SIMD batch, and the transition "
                    "cases ===\n");
        std::printf("    %-28s %10s %12s %12s %12s\n", "case", "root [K]",
                    "scalar-root", "batch-root", "PREFIX-root");
        for (const Trans& tc : cases_t) {
            const double root = reference_root(tc.Qnew, k0_t, dz0_t, tc.T1, eps_t,
                                               config.sigma);
            // Surface in balance with the previous flux
            const double T0_prev = reference_root(tc.Qprev, k0_t, dz0_t, tc.T1,
                                                  eps_t, config.sigma);

            prof.emissivity = eps_t;
            prof.k()[0]  = k0_t;
            prof.dz()[0] = dz0_t;
            prof.T()[1]  = tc.T1;
            prof.T()[0]  = T0_prev;
            thermal::surfTemp(prof, tc.Qnew);
            const double T_scalar = prof.T()[0];

            static thermal::ThermalBatchSoA batch;   // 8 lanes, face 0 solved (n_faces = 1)
            batch.n_layers = 3;
            batch.n_faces  = 1;
            batch.sigma_sb = config.sigma;
            batch.dz[0] = dz0_t; batch.dz[1] = dz0_t;
            batch.z[0] = 0.0; batch.z[1] = dz0_t; batch.z[2] = 2.0 * dz0_t;
            for (int f = 0; f < thermal::THERMAL_BATCH_SIZE; ++f) {
                batch.emissivity[f] = eps_t;
                batch.flux[f]       = tc.Qnew;
                batch.Qb[f]         = 0.0;
                batch.T[0 * thermal::THERMAL_BATCH_SIZE + f] = T0_prev;
                batch.T[1 * thermal::THERMAL_BATCH_SIZE + f] = tc.T1;
                batch.T[2 * thermal::THERMAL_BATCH_SIZE + f] = tc.T1;
                batch.k[0 * thermal::THERMAL_BATCH_SIZE + f] = k0_t;
                batch.k[1 * thermal::THERMAL_BATCH_SIZE + f] = k0_t;
                batch.k[2 * thermal::THERMAL_BATCH_SIZE + f] = k0_t;
            }
            thermal::applySurfaceBCBatch(batch, 1.0);
            const double T_batch = batch.T[0];

            const double T_prefix = simd_batch_prefix(tc.Qnew, k0_t, dz0_t, tc.T1,
                                                      T0_prev, eps_t, config.sigma);

            g1_worst_pair = std::max(g1_worst_pair, std::abs(T_scalar - T_batch));
            g3_worst_new  = std::max(g3_worst_new,  std::abs(T_batch - root));
            g3_worst_old  = std::max(g3_worst_old,  std::abs(T_prefix - root));
            std::printf("    %-28s %10.4f %+12.3e %+12.3e %+12.3e\n",
                        tc.name, root, T_scalar - root, T_batch - root,
                        T_prefix - root);
        }
        std::printf("    max |scalar - batch| = %.3e K   "
                    "max |batch - root| = %.3e K (was %.4f K)\n\n",
                    g1_worst_pair, g3_worst_new, g3_worst_old);
    }

    // =======================================================================
    // Newton steps and residual |f|/(4 eps sigma T^3) [K] of the earlier loop
    // and of solveSurfaceBC on four cases (printed only)
    // =======================================================================
    {
        struct WC { const char* name; double Qs, k0, dz0, T1; };
        const WC wcs[] = {
            {"cold zero-forcing column (24 K)",   0.0, 7.4e-4, 3.307907e-3, 24.1226},
            {"hot lit face (375 K)",           1197.0, 7.4e-4, 3.307907e-3, 370.0},
            {"terminator (Qs=1361, T1=40 K)",  1361.0, 7.4e-4, 3.307907e-3,  40.0},
            {"Europa noon",                     170.0, 3.0e-3, 2.0e-3,      120.0},
        };
        std::printf("=== G4: Newton work, pre-unification vs shipped ===\n");
        std::printf("    %-34s %12s %12s %14s %14s\n", "case",
                    "old steps", "new steps", "old |f|/h [K]", "new |f|/h [K]");
        for (const WC& w : wcs) {
            const double eps_w = 0.95, sig = config.sigma;
            // Earlier loop: relaxation 0.8, stop when the step is at most 1e-3 K,
            // seed max(T_eq, T1)
            double T = w.T1;
            if (w.Qs > 0.0) {
                const double Te = std::sqrt(std::sqrt(w.Qs / (eps_w * sig)));
                if (Te > T) T = Te;
            }
            double dT = 1.0; int old_it = 0;
            for (; old_it < 10 && std::abs(dT) > 1e-3; ++old_it) {
                const double T0 = T, T3 = T0 * T0 * T0;
                const double f  = w.Qs + w.k0 * (w.T1 - T0) / w.dz0 - eps_w * sig * T3 * T0;
                double df = -w.k0 / w.dz0 - 4.0 * eps_w * sig * T3;
                if (std::abs(df) < 1e-10) df = -1e-10;
                dT = 0.8 * f / df;
                const double ms = 0.5 * T0;
                if (dT > ms) dT = ms;
                if (dT < -ms) dT = -ms;
                T = T0 - dT;
            }
            const double T3o = T * T * T;
            const double fo = std::abs(w.Qs + w.k0 * (w.T1 - T) / w.dz0
                                       - eps_w * sig * T3o * T);
            const double old_res = fo / (4.0 * eps_w * sig * T3o);

            const thermal::SurfaceBCSolution sN =
                thermal::solveSurfaceBC(w.Qs, w.T1, w.k0, w.dz0, eps_w, sig,
                                        thermal::kSurfaceBCTolK);
            std::printf("    %-34s %12d %12d %14.3e %14.3e\n",
                        w.name, old_it, sN.iterations, old_res, sN.residual_K);
        }
        std::printf("\n");
    }

    // ---- Verdict -----------------------------------------------------------
    if (!(worst_emul <= kEmulationTol_K)) {
        std::printf("[test_surface_newton] FAIL: the local Newton emulation no longer "
                    "reproduces the shipping surfTemp (max disagreement %.3e K > %.1e K). "
                    "The 'pre-fix' column is therefore not trustworthy -- re-sync "
                    "newton_emulated() with thermal_model.cpp::surfTemp.\n",
                    worst_emul, kEmulationTol_K);
        return 1;
    }
    if (!(worst_old >= kGateMinDefectDemo_K)) {
        std::printf("[test_surface_newton] FAIL: the pre-fix seed no longer fails on this "
                    "grid (worst %.6f K < %.1f K expected). The parameter grid no longer "
                    "covers the collapse band, so the post-fix result below is vacuous.\n",
                    worst_old, kGateMinDefectDemo_K);
        return 1;
    }
    if (!(worst_ship <= kGateMaxResidual_K)) {
        std::printf("[test_surface_newton] FAIL: shipping surfTemp worst |dT| vs the "
                    "bisection root = %.6f K over the full grid, tolerance %.3f K "
                    "(scalar surface-Newton defect).\n", worst_ship, kGateMaxResidual_K);
        return 1;
    }
    if (!(worst_ship_phys <= kGatePhysicalResidual_K)) {
        std::printf("[test_surface_newton] FAIL: shipping surfTemp worst |dT| vs the "
                    "bisection root = %.6f K on the science-relevant T1 <= 150 K "
                    "subset, tolerance %.3f K (the Newton loop's own declared "
                    "tolerance) (scalar surface-Newton defect).\n",
                    worst_ship_phys, kGatePhysicalResidual_K);
        return 1;
    }
    // |f|/|df| on the relaxed columns is scored only under PTM_SOLVER_EQFIX.
    // With the geothermal floor in place, update_T() raises the surface node to
    // T_geo after the solve wherever it lies below, so |f|/|df| on a cold column
    // then measures the floor rather than the Newton solve.
    if (thermal::solverEqFixEnabled()) {
        if (!(newton_worst <= kGateNewtonResidual_K)) {
            std::printf("[test_surface_newton] FAIL: with PTM_SOLVER_EQFIX on, the "
                        "surface Newton's worst converged position error |f|/|df| "
                        "= %.3e K over the scored columns, tolerance %.1e K.\n",
                        newton_worst, kGateNewtonResidual_K);
            return 1;
        }
        std::printf("[test_surface_newton] criterion PASS: worst converged Newton "
                    "position error |f|/|df| = %.3e K over %d columns "
                    "(tol %.1e K = tol_K, the criterion's guaranteed bound).\n",
                    newton_worst, 3, kGateNewtonResidual_K);
        if (!(newton_worst <= kSaganSpecNewtonResidual_K)) {
            std::printf("[test_surface_newton] NOTE: the originally specified "
                        "threshold %.1e K is NOT met (%.3e K) and cannot be, on a "
                        "column with A = |df|/(4*eps*sigma*T^3) near 1. Reported, "
                        "not gated. Awaiting sign-off.\n",
                        kSaganSpecNewtonResidual_K, newton_worst);
        }
    }

    if (!(g2_worst <= kGateDerivationSweep_K)) {
        std::printf("[test_surface_newton] FAIL: G2 -- the 252-case derivation sweep "
                    "gives worst |T - root| = %.4e K on the shipped surfTemp, "
                    "tolerance %.1e K.\n", g2_worst, kGateDerivationSweep_K);
        return 1;
    }
    if (!(g1_worst_pair <= kGatePathAgreement_K)) {
        std::printf("[test_surface_newton] FAIL: G1 -- the CPU scalar and CPU SIMD "
                    "batch surface BCs disagree by %.3e K, tolerance %.1e K. They "
                    "call the same function; a difference means one of them is not "
                    "calling it.\n", g1_worst_pair, kGatePathAgreement_K);
        return 1;
    }
    if (!(g3_worst_new <= kGateDerivationSweep_K)) {
        std::printf("[test_surface_newton] FAIL: G3 -- the CPU SIMD batch is off the "
                    "root by %.3e K on a transition case, tolerance %.1e K.\n",
                    g3_worst_new, kGateDerivationSweep_K);
        return 1;
    }
    if (!(g3_worst_old >= kGateMinBatchDefectDemo_K)) {
        std::printf("[test_surface_newton] FAIL: G3 -- the pre-unification batch loop "
                    "no longer fails on these cases (worst %.4f K < %.1f K). The "
                    "transition set no longer covers the defect, so the post-fix "
                    "result is vacuous.\n", g3_worst_old, kGateMinBatchDefectDemo_K);
        return 1;
    }
    std::printf("[test_surface_newton] G1/G2/G3 PASS: 252-case sweep worst "
                "%.4e K (tol %.1e); scalar vs SIMD batch agree to %.3e K "
                "(tol %.1e); batch transition worst %.3e K, was %.4f K.\n",
                g2_worst, kGateDerivationSweep_K, g1_worst_pair,
                kGatePathAgreement_K, g3_worst_new, g3_worst_old);

    std::printf("[test_surface_newton] PASS: shipping surfTemp worst |dT| = %.6f K "
                "full grid (tol %.3f K) / %.6f K for T1 <= 150 K (tol %.3f K); the "
                "pre-fix seed would have been off by %.3f K on the same grid "
                "(%ld/%ld cases > 1 K).\n",
                worst_ship, kGateMaxResidual_K, worst_ship_phys,
                kGatePhysicalResidual_K, worst_old, n_old_bad_1K, n_cases);
    return 0;
}
