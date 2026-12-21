/**
 * @file test_grid_convergence.cpp
 * @brief Convergence of the diurnal surface temperature under depth-grid refinement.
 *
 * A homogeneous asteroid column (TI = 100 J m^-2 K^-1 s^-1/2, 5 h rotation, 2.7 AU)
 * is driven by equatorial insolation S (1 - A) max(0, cos h) for 40 rotations at
 * m = 5, 10, 20, 40 and 80 layers per skin depth. The steps per rotation N scale as
 * m^2, so that the top-cell Fourier number Fo0 = kappa dt/dz0^2 = pi m^2/N stays at
 * 0.40. Two arms run from one binary: layer thicknesses equal to the grid spacing (as
 * the engine builds them), and the same grid with every layer thickness raised to at
 * least 1 mm while z is left unchanged (applyLegacyFloor).
 *
 * The program exits 0 and prints "[test_grid_convergence] PASS" if three criteria
 * hold. 1: on the unfloored arm each change in the last-rotation Tmax is no larger
 * than the one before, each ratio of successive changes lies in [1.7, 2.3] (first
 * order), and the last change is below 0.05 K. 2: the floored arm's finest Tmax
 * differs from the unfloored Richardson limit (order 1) by more than 0.30 K, and its
 * changes do not contract. A stalled sequence has small successive changes, so the
 * floored arm is compared with the unfloored limit rather than with itself.
 * 3: seven stability probes, some far beyond Fo0 = 1, keep the surface temperature
 * finite and positive. Oscillation after sunrise above Fo0 = 1 is printed, not
 * failed. The surface-solver convergence summary is printed and is not a criterion.
 *
 * Usage: test_grid_convergence [--quiet]
 */
#include "../thermal/thermal_model.h"
#include "../thermal/planetary_properties.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

/// The column of examples/quickstart_asteroid_diurnal.yaml (generic_body.surface):
/// TI = sqrt(k rho cp) = 100 J m^-2 K^-1 s^-1/2, constant in depth and temperature.
struct Column {
    double ks = 0.008333333, kd = 0.008333333;
    double rhos = 1500.0, rhod = 1500.0;
    double cp0 = 800.0;
    double H = 0.02;
    double period_s = 18000.0;   // rotation period [s], 5 h
    double emissivity = 0.95;
    double albedo = 0.05;
    double Qb = 0.018;
    double S = 1361.0 / (2.7 * 2.7);  // solar flux at 2.7 AU [W m^-2]
};

/// A Planet with the column's properties and no incidence-angle albedo law.
thermal::Planet makePlanet(const Column& c) {
    thermal::Planet p("Moon");     // the fields used are overwritten below
    p.ks = c.ks; p.kd = c.kd;
    p.rhos = c.rhos; p.rhod = c.rhod;
    p.cp0 = c.cp0; p.cpCoeff.clear();
    p.H = c.H;
    p.day = c.period_s;
    p.emissivity = c.emissivity;
    p.albedo = c.albedo;
    p.Qb = c.Qb;
    p.S = c.S;
    p.albedoCoef.clear();          // no incidence-angle albedo law
    p.use_hapke_albedo = false;
    return p;
}

/// Raise every layer thickness dz to at least floor_m [m] without changing z, then
/// rebuild d3z, g1 and g2 from the new dz, as the Profile constructor builds them.
/// The stencil then integrates thicknesses that differ from the grid that sets
/// the material properties. floor_m <= 0 leaves the profile unchanged.
void applyLegacyFloor(thermal::Profile& p, double floor_m) {
    if (!(floor_m > 0.0)) return;
    for (size_t i = 0; i < p.dz().size(); ++i) {
        if (p.dz()[i] < floor_m) p.dz()[i] = floor_m;
    }
    for (size_t i = 0; i + 1 < p.dz().size(); ++i) {
        const double d3 = p.dz()[i+1] * p.dz()[i] * (p.dz()[i+1] + p.dz()[i]);
        p.d3z()[i] = d3;
        p.g1()[i]  = 2.0 * p.dz()[i+1] / d3;
        p.g2()[i]  = 2.0 * p.dz()[i]   / d3;
    }
}

/// Last-rotation surface extrema [K], top-cell Fourier number and thickness [m].
struct Result {
    double Tmax = 0.0, Tmin = 0.0;
    double Fo0 = 0.0, dz0 = 0.0;
    int    nlayers = 0;
};

/// Run one column (m layers per skin depth, b = 15, chi = 0) for n_rot rotations of
/// equatorial insolation S (1 - A) max(0, cos h) and return the extrema of T[0] over
/// the last rotation. The kink at sunrise and sunset is the forcing that stresses a
/// thin top cell most.
Result runColumn(const Column& col, int m, int steps_per_rot, int n_rot,
                 double floor_m) {
    thermal::Planet planet = makePlanet(col);
    thermal::Config config;
    config.m = m;
    config.b = 15;
    config.chi = 0.0;

    thermal::Profile prof(planet, 0.0, config, /*verbose=*/false);
    applyLegacyFloor(prof, floor_m);

    Result r;
    r.nlayers = prof.nlayers;
    r.dz0     = prof.dz()[0];
    const double dt = col.period_s / static_cast<double>(steps_per_rot);
    r.Fo0     = thermal::topCellFourierNumber(prof, dt);

    const double one_minus_A = 1.0 - col.albedo;
    r.Tmax = -1e30;
    r.Tmin =  1e30;

    const long long total = static_cast<long long>(steps_per_rot) * n_rot;
    for (long long s = 0; s < total; ++s) {
        const double phase = 2.0 * M_PI *
            (static_cast<double>(s) / static_cast<double>(steps_per_rot));
        const double mu = std::cos(phase);
        const double Qs = col.S * one_minus_A * (mu > 0.0 ? mu : 0.0);
        prof.update_T(dt, Qs, col.Qb);

        if (s >= total - steps_per_rot) {          // last rotation only
            const double T0 = prof.T()[0];
            if (T0 > r.Tmax) r.Tmax = T0;
            if (T0 < r.Tmin) r.Tmin = T0;
        }
    }
    return r;
}

/// Result of a stability probe: whether T[0] stayed finite and positive, and how
/// much it oscillated in the eighth of a rotation after the last sunrise.
struct Probe {
    double Fo0 = 0.0, dz0 = 0.0;
    double Tmax = 0.0, Tmin = 0.0;
    int    sign_flips = 0;     // successive-dT sign changes after sunrise
    double max_step_dT = 0.0;  // largest |T0(n) - T0(n-1)| after sunrise
    bool   finite = true;
    bool   positive = true;
};

/// Run a column as runColumn() does and record the Probe quantities. Cases with
/// Fo0 > 1 are expected to oscillate after sunrise, and must stay bounded.
Probe probeColumn(const Column& col, int m, int steps_per_rot, int n_rot,
                  double floor_m) {
    thermal::Planet planet = makePlanet(col);
    thermal::Config config;
    config.m = m;
    config.b = 15;
    config.chi = 0.0;

    thermal::Profile prof(planet, 0.0, config, /*verbose=*/false);
    applyLegacyFloor(prof, floor_m);

    Probe p;
    p.dz0 = prof.dz()[0];
    const double dt = col.period_s / static_cast<double>(steps_per_rot);
    p.Fo0 = thermal::topCellFourierNumber(prof, dt);

    const double one_minus_A = 1.0 - col.albedo;
    p.Tmax = -1e30; p.Tmin = 1e30;

    const long long total = static_cast<long long>(steps_per_rot) * n_rot;
    // The eighth of a rotation after sunrise (phase 3 pi/2) in the last rotation
    const long long watch_lo = total - steps_per_rot + (3 * steps_per_rot) / 4;
    const long long watch_hi = watch_lo + steps_per_rot / 8;

    double prev_T = 0.0, prev_dT = 0.0;
    for (long long s = 0; s < total; ++s) {
        const double phase = 2.0 * M_PI *
            (static_cast<double>(s) / static_cast<double>(steps_per_rot));
        const double mu = std::cos(phase);
        const double Qs = col.S * one_minus_A * (mu > 0.0 ? mu : 0.0);
        prof.update_T(dt, Qs, col.Qb);

        const double T0 = prof.T()[0];
        if (!std::isfinite(T0)) p.finite = false;
        if (T0 <= 0.0) p.positive = false;
        if (s >= total - steps_per_rot) {
            if (T0 > p.Tmax) p.Tmax = T0;
            if (T0 < p.Tmin) p.Tmin = T0;
        }
        if (s >= watch_lo && s < watch_hi) {
            const double dT = T0 - prev_T;
            if (s > watch_lo) {
                if (dT * prev_dT < 0.0) p.sign_flips++;
                if (std::fabs(dT) > p.max_step_dT) p.max_step_dT = std::fabs(dT);
            }
            prev_dT = dT;
        }
        prev_T = T0;
    }
    return p;
}

/// Label of an arm in the printed tables.
const char* arm_name(double floor_m) {
    return (floor_m > 0.0) ? "FLOORED (legacy 1 mm dz clamp)"
                           : "UNFLOORED (dz == grid spacing)";
}

/// One refinement sequence: Tmax at each m [K] and the changes between them.
struct Arm {
    std::vector<double> tmax;
    std::vector<double> deltas;
    bool   contracting  = true;   // no change larger than the one before
    bool   first_order  = true;   // every ratio of successive changes in [1.7, 2.3]
    double last_delta   = 0.0;
    double richardson   = 0.0;    // limit from the finest pair, order 1 [K]
};

/// Run one refinement sequence. Steps per rotation N = ceil(pi m^2/fo_target) keep
/// Fo0 = pi m^2/N constant, so that refinement does not change the time step error
/// along with the spatial error.
Arm runArm(const Column& col, double floor_m, const std::vector<int>& m_list,
           double fo_target, int n_rot, bool quiet) {
    std::printf("\n=== %s ===\n", arm_name(floor_m));
    std::printf("  %4s %8s %12s %8s %11s %11s %10s %7s\n",
                "m", "layers", "dz0 [m]", "Fo0", "Tmax [K]", "Tmin [K]",
                "d(Tmax)", "ratio");

    Arm a;
    for (size_t i = 0; i < m_list.size(); ++i) {
        const int m = m_list[i];
        const int steps = static_cast<int>(
            std::ceil(M_PI * static_cast<double>(m) * m / fo_target));
        const Result r = runColumn(col, m, steps, n_rot, floor_m);
        a.tmax.push_back(r.Tmax);

        char dbuf[32], rbuf[32];
        std::snprintf(dbuf, sizeof dbuf, "%10s", "-");
        std::snprintf(rbuf, sizeof rbuf, "%7s", "-");
        if (i > 0) {
            const double d = std::fabs(a.tmax[i] - a.tmax[i-1]);
            std::snprintf(dbuf, sizeof dbuf, "%10.4f", d);
            if (!a.deltas.empty()) {
                const double prev = a.deltas.back();
                const double ratio = (d > 0.0) ? prev / d : 1e30;
                std::snprintf(rbuf, sizeof rbuf, "%7.2f", ratio);
                if (d > prev) a.contracting = false;
                if (ratio < 1.7 || ratio > 2.3) a.first_order = false;
            }
            a.deltas.push_back(d);
        }
        if (!quiet) {
            std::printf("  %4d %8d %12.3e %8.3f %11.4f %11.4f %s %s\n",
                        m, r.nlayers, r.dz0, r.Fo0, r.Tmax, r.Tmin, dbuf, rbuf);
        }
    }

    if (!a.deltas.empty()) {
        a.last_delta = a.deltas.back();
        // Richardson extrapolation with order p = 1:
        // T_inf = T_fine + (T_fine - T_coarse)/(2^p - 1)
        const size_t n = a.tmax.size();
        a.richardson = a.tmax[n-1] + (a.tmax[n-1] - a.tmax[n-2]);
    }
    std::printf("  final |dTmax| = %.5f K, contracting = %s, "
                "first-order ratios = %s\n",
                a.last_delta, a.contracting ? "yes" : "NO",
                a.first_order ? "yes" : "NO");
    return a;
}

}  // namespace

/// Runs both arms and the stability probes and applies the criteria in the file header.
int main(int argc, char** argv) {
    bool quiet = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quiet") == 0) quiet = true;
    }

    const Column col;
    const std::vector<int> m_list = {5, 10, 20, 40, 80};
    const double fo_target = 0.40;   // top-cell Fourier number held across the sweep
    const int    n_rot     = 40;     // rotations, so that the surface cycle repeats
    const double tol_K     = 0.05;   // largest last change of Tmax, unfloored arm [K]
    const double stall_K   = 0.30;   // smallest offset of the floored limit [K]

    std::printf("Grid-convergence gate: shipped asteroid quickstart column\n");
    std::printf("  TI = %.1f SI, P = %.0f s, S = %.1f W/m^2, A = %.2f, eps = %.2f\n",
                std::sqrt(col.ks * col.rhos * col.cp0), col.period_s, col.S,
                col.albedo, col.emissivity);
    std::printf("  substeps scaled as m^2 to hold Fo0 = %.2f constant; "
                "%d rotations\n", fo_target, n_rot);

    const Arm unfloored = runArm(col, 0.0,  m_list, fo_target, n_rot, quiet);
    const Arm floored   = runArm(col, 1e-3, m_list, fo_target, n_rot, quiet);

    // ---- Criterion 1: the unfloored arm converges at first order ----------
    const bool g1 = unfloored.contracting && unfloored.first_order &&
                    (unfloored.last_delta < tol_K);

    // ---- Criterion 2: the floored arm stalls away from the unfloored limit -
    const double truth  = unfloored.richardson;
    const double stall  = std::fabs(floored.tmax.back() - truth);
    const bool   g2     = (stall > stall_K) && !floored.contracting;

    std::printf("\n=== verdict ===\n");
    std::printf("  grid-converged Tmax (Richardson, p=1) = %.4f K\n", truth);
    std::printf("  floored arm's finest Tmax             = %.4f K"
                "  -> stalls %+.4f K away\n",
                floored.tmax.back(), floored.tmax.back() - truth);
    std::printf("  error at the SHIPPED m=10: unfloored %+.4f K, "
                "floored %+.4f K (floor costs %.4f K)\n",
                unfloored.tmax[1] - truth, floored.tmax[1] - truth,
                std::fabs(floored.tmax[1] - unfloored.tmax[1]));
    std::printf("  gate 1 (unfloored converges, first order, <%.2f K): %s\n",
                tol_K, g1 ? "PASS" : "FAIL");
    std::printf("  gate 2 (floored stalls >%.2f K off, non-contracting): %s\n",
                stall_K, g2 ? "PASS" : "FAIL");

    // ---- Criterion 3: stability probes --------------------------------------
    // Thin top cells under the sunrise kink, 20 rotations each, including Fo0 of
    // about 13 and 52 and a 10-minute rotator. Every case must keep T[0] finite
    // and positive. Oscillation above Fo0 = 1 is printed only.
    std::printf("\n=== stability probe: thin cell vs. hard sunrise corner ===\n");
    std::printf("  %-26s %5s %7s %11s %8s %7s %11s %6s\n",
                "case", "m", "N/rot", "dz0 [m]", "Fo0", "flips",
                "max dT [K]", "finite");
    struct ProbeCase { const char* name; Column col; int m; int steps; };
    Column fast = col;  fast.period_s = 600.0;                 // 10 min rotation
    Column loti = col;  loti.ks = loti.kd = 0.00085333331;     // TI = 32 J m^-2 K^-1 s^-1/2
    const std::vector<ProbeCase> cases = {
        {"shipped m=10",             col,  10,   768},
        {"refined m=40, Fo<1",       col,  40,  12567},
        {"refined m=80, Fo<1",       col,  80,  50266},
        {"m=40, Fo0~13 (past bound)",col,  40,    384},
        {"m=80, Fo0~52 (far past)",  col,  80,    384},
        {"TI=32, m=40 (dz0~50 um)",  loti, 40,  12567},
        {"10-min rotator, m=40",     fast, 40,  12567},
    };
    bool probe_ok = true;
    for (const auto& c : cases) {
        const Probe p = probeColumn(c.col, c.m, c.steps, 20, /*floor=*/0.0);
        std::printf("  %-26s %5d %7d %11.3e %8.2f %7d %11.4f %6s\n",
                    c.name, c.m, c.steps, p.dz0, p.Fo0, p.sign_flips,
                    p.max_step_dT, (p.finite && p.positive) ? "yes" : "NO");
        if (!p.finite || !p.positive) probe_ok = false;
    }
    std::printf("  'flips' = post-sunrise successive-dT sign changes; nonzero "
                "above Fo0=1 is the predicted CN ringing, bounded and damped.\n");
    std::printf("  gate 3 (all cases finite and positive): %s\n",
                probe_ok ? "PASS" : "FAIL");

    std::printf("\n=== surface-Newton health (all arms and probes) ===\n");
    thermal::reportSurfaceNewtonStats();
    std::printf("  (no WARNING lines above = no iteration-cap or growth-cap hits)\n");

    const bool pass = g1 && g2 && probe_ok;
    std::printf("\n[test_grid_convergence] %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
