/**
 * @file test_eq_seed.cpp
 * @brief Test of the spin-up seed eqSeedColumn() shared by all solver paths (eq_seed.h).
 *
 * Every solver path seeds with eqSeedColumn(), so its properties are checked
 * once here, on a 40-node Moon-like column to 1.2 m with Qb = 0.018 W m^-2,
 * eps = 0.95 and chi = 2.7 (T_w anchor unless stated):
 *
 *     1  A dark column seeds at T_geo = (Qb/(eps sigma))^(1/4) to 1e-12 K,
 *        and T_deep > T_surface.
 *     2  The conducted flux k (T[i] - T[i-1])/dz, with k at the shallower node,
 *        equals Qb at every link to a relative 1e-9.
 *     3  F = 1e-12 W m^-2 seeds within 1e-9 K of F = 0, and for F = 0 and
 *        1e-6 to 1400 W m^-2 the surface equals ((F + Qb)/(eps sigma))^(1/4)
 *        to 1e-12 K.
 *     4  Qb = 0 gives an isothermal column (spread 0 K), and Qb = 0 with F = 0
 *        gives ABSOLUTE_ZERO_K at the surface with clamped_low set.
 *     5  No upper bound: 2557 W m^-2 seeds above 400 K, and 6000 W m^-2 above
 *        500 K and within 1e-6 K of the closed form.
 *     6  The same inputs in separate storage give the same bits.
 *     7  The Martinez and Siegler (2021) law gives a finite, non-decreasing column whose
 *        T_deep differs from the Hayne one by more than 1e-6 K.
 *     8  analyticSeedCycles() is 0 in physical mode and 24 in legacy mode for
 *        the Moon (nyearseq = 2), an explicit count is used as given, and an
 *        unknown seed name is rejected.
 *     9  Kirchhoff depth profile with the lumped anchor (see below).
 *
 * The last block checks which seed Model::Model applies: the shared seed for a
 * finite forcing series, and Profile::init_T(), which does not depend on
 * latitude, for an empty or all-NaN series. Exit status 0 when all pass.
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../thermal/eq_seed.h"
#include "../thermal/thermal_model.h"

namespace {

int g_fail = 0;

/// Print one check result and count a failure.
void check(bool ok, const std::string& what, const std::string& detail = "") {
    std::printf("  [%s] %s%s%s\n", ok ? "PASS" : "FAIL", what.c_str(),
                detail.empty() ? "" : " -- ", detail.c_str());
    if (!ok) ++g_fail;
}

/// Moon-like column. The spacing grows by the factor (z_max/1 mm)^(1/(n-2)) per
/// layer and is then rescaled so that the deepest node lies at z_max, which makes
/// the first layer about 0.17 mm for the defaults. kc and rho are graded as
/// kd + (ks - kd) exp(-z/H) (Hayne et al., 2017, Eqs. A2 and A5).
struct Column {
    std::vector<double> z, kc, rho;
    double ks = 7.4e-4, kd = 3.4e-3, rhos = 1100.0, rhod = 1800.0, H = 0.06;
    explicit Column(int n = 40, double z_max = 1.2) {
        z.resize(n); kc.resize(n); rho.resize(n);
        // Geometric spacing, z[0] = 0 at the surface node
        const double r = std::pow(z_max / 1e-3, 1.0 / (n - 2));
        double dz = 1e-3;
        z[0] = 0.0;
        for (int i = 1; i < n; ++i) { z[i] = z[i - 1] + dz; dz *= r; }
        const double scale = z_max / z[n - 1];
        for (int i = 0; i < n; ++i) z[i] *= scale;
        for (int i = 0; i < n; ++i) {
            const double df = std::exp(-z[i] / H);
            kc[i]  = kd   + (ks   - kd  ) * df;
            rho[i] = rhod + (rhos - rhod) * df;
        }
    }
};

/// Seed input for mean absorbed flux F and interior heat flow Qb [W m^-2],
/// eps = 0.95, chi = 2.7, no forcing series.
thermal::EqSeedInput moonInput(const Column& c, double F, double Qb = 0.018) {
    thermal::EqSeedInput in;
    in.mean_absorbed_flux = F;
    in.Qb                 = Qb;
    in.emissivity         = 0.95;
    in.sigma              = thermal::SIGMA_SB;
    in.z    = c.z.data();
    in.kc   = c.kc.data();
    in.rho  = c.rho.data();
    in.n    = static_cast<int>(c.z.size());
    in.R350 = thermal::R350(2.7);
    return in;
}

}  // namespace

int main() {
    std::printf("=== shared equilibration seed (thermal/eq_seed.h) ===\n");
    const Column col;
    const int n = static_cast<int>(col.z.size());
    std::vector<double> T(n);

    // 1. A dark column seeds at the geothermal floor the solver applies,
    //    T_geo = (Qb/(eps sigma))^(1/4) = 24.04 K for the Moon
    {
        auto in = moonInput(col, 0.0);
        const auto r = thermal::eqSeedColumn(in, T.data());
        const double T_geo = std::pow(in.Qb / (in.emissivity * in.sigma), 0.25);
        check(std::fabs(r.T_surface - T_geo) <= 1e-12,
              "dark column seeds at T_geo",
              "T_surf = " + std::to_string(r.T_surface) +
              " K, T_geo = " + std::to_string(T_geo) + " K");
        check(r.T_deep > r.T_surface,
              "dark column carries the geothermal gradient",
              "T_deep - T_surf = " + std::to_string(r.T_deep - r.T_surface) + " K");
    }

    // 2. The conducted flux equals Qb at every link, the steady-state
    //    condition below the surface
    {
        auto in = moonInput(col, 0.0);
        thermal::eqSeedColumn(in, T.data());
        double worst = 0.0;
        int worst_i = -1;
        for (int i = 1; i < n; ++i) {
            const double k = thermal::hayneK(T[i - 1], col.kc[i - 1], in.R350);
            const double q = k * (T[i] - T[i - 1]) / (col.z[i] - col.z[i - 1]);
            const double e = std::fabs(q - in.Qb) / in.Qb;
            if (e > worst) { worst = e; worst_i = i; }
        }
        // The flux is a difference of two close temperatures, so its error is
        // set by round-off in T, about ulp(T)/dT per link. 1e-9 is well above
        // that.
        char buf[160];
        std::snprintf(buf, sizeof buf,
                      "worst |q - Qb|/Qb = %.3e at node %d", worst, worst_i);
        check(worst <= 1e-9, "interface conducted flux == Qb everywhere", buf);
    }

    // 3. The seed is continuous as F -> 0 and has no flux threshold. A facet
    //    with 1e-12 W m^-2 seeds next to one with 0.
    {
        const auto a = thermal::eqSeedColumn(moonInput(col, 0.0), nullptr);
        const auto b = thermal::eqSeedColumn(moonInput(col, 1e-12), nullptr);
        check(std::fabs(b.T_surface - a.T_surface) < 1e-9,
              "seed is continuous at F -> 0+",
              "|dT| = " + std::to_string(std::fabs(b.T_surface - a.T_surface)) + " K");

        // Sweep F from 1e-6 to 1400 W m^-2 in steps of 1.5x and require the
        // closed form at every flux, so any threshold or clamp shows up
        double worst = 0.0, worst_F = 0.0;
        for (double F = 0.0; F <= 1400.0; F = (F == 0.0 ? 1e-6 : F * 1.5)) {
            const auto r = thermal::eqSeedColumn(moonInput(col, F), nullptr);
            const double want = std::pow((F + 0.018) / (0.95 * thermal::SIGMA_SB), 0.25);
            const double e = std::fabs(r.T_surface - want);
            if (e > worst) { worst = e; worst_F = F; }
        }
        char buf[160];
        std::snprintf(buf, sizeof buf,
                      "worst |T - ((F+Qb)/(eps*sigma))^0.25| = %.3e K at F = %.3g W/m^2",
                      worst, worst_F);
        check(worst <= 1e-12,
              "surface anchor is the closed form at every flux, no thresholds", buf);
    }

    // 4. Qb = 0, an insulated base, gives an isothermal column. With F = 0 as
    //    well the surface is raised to ABSOLUTE_ZERO_K (2.7 K) and clamped_low
    //    is set, since cp(T) is negative near 0 K.
    {
        auto in = moonInput(col, 40.0, 0.0);
        const auto r = thermal::eqSeedColumn(in, T.data());
        double spread = 0.0;
        for (int i = 0; i < n; ++i) spread = std::max(spread, std::fabs(T[i] - T[0]));
        check(spread == 0.0, "Qb = 0 gives an isothermal column",
              "spread = " + std::to_string(spread) + " K");

        const auto z = thermal::eqSeedColumn(moonInput(col, 0.0, 0.0), nullptr);
        check(z.T_surface == thermal::ABSOLUTE_ZERO_K && z.clamped_low,
              "Qb = 0 AND F = 0 lands on the CMB floor and SAYS so",
              "T = " + std::to_string(z.T_surface) +
              " K, clamped_low = " + std::to_string(int(z.clamped_low)));
    }

    // 5. The seed has no upper bound. 2557 W m^-2, a cycle-mean flux at the
    //    Mercury subsolar point, gives about 467 K.
    {
        const auto m = thermal::eqSeedColumn(moonInput(col, 2557.0), nullptr);
        check(m.T_surface > 400.0,
              "Mercury-scale mean flux is not clamped to 400 K",
              "T_surf = " + std::to_string(m.T_surface) + " K");
        const auto h = thermal::eqSeedColumn(moonInput(col, 6000.0), nullptr);
        // eps sigma T^4 = F + Qb with eps = 0.95 and F = 6000 W m^-2 gives T = 577.7 K
        const double expect =
            std::pow((6000.0 + 0.018) / (0.95 * thermal::SIGMA_SB), 0.25);
        check(h.T_surface > 500.0 && std::fabs(h.T_surface - expect) < 1e-6,
              "a seed above the retired 500 K ceiling is returned unclamped",
              "T_surf = " + std::to_string(h.T_surface) + " K, expected "
              + std::to_string(expect) + " K");
    }

    // 6. Each call site assembles its own arrays. Identical values in separate
    //    storage must give the same bits.
    {
        std::vector<double> A(n), B(n);
        auto in = moonInput(col, 137.0);
        thermal::eqSeedColumn(in, A.data());
        // The same values copied to new storage, as another call site would
        std::vector<double> z2(col.z), kc2(col.kc), rho2(col.rho);
        auto in2 = in;
        in2.z = z2.data(); in2.kc = kc2.data(); in2.rho = rho2.data();
        thermal::eqSeedColumn(in2, B.data());
        bool same = true;
        for (int i = 0; i < n; ++i) if (A[i] != B[i]) same = false;
        check(same, "identical inputs give a BIT-identical column");
    }

    // 7. With the Martinez and Siegler (2021) conductivity the seed integrates
    //    that law, not the Hayne one, and stays finite and non-decreasing
    {
        auto in = moonInput(col, 0.0);
        in.cond = thermal::ConductivityModel::Martinez2021;
        const auto r = thermal::eqSeedColumn(in, T.data());
        bool finite = true, monotone = true;
        for (int i = 0; i < n; ++i) if (!std::isfinite(T[i])) finite = false;
        for (int i = 1; i < n; ++i) if (T[i] < T[i - 1]) monotone = false;
        check(finite && monotone, "Martinez column is finite and monotone",
              "T_deep = " + std::to_string(r.T_deep) + " K");
        const auto hay = thermal::eqSeedColumn(moonInput(col, 0.0), nullptr);
        check(std::fabs(r.T_deep - hay.T_deep) > 1e-6,
              "Martinez actually changes the profile (the law is not ignored)",
              "Martinez T_deep - Hayne T_deep = " +
              std::to_string(r.T_deep - hay.T_deep) + " K");
    }

    // 8. The analytic clear-sky pre-conditioner is off with the physical seed
    //    and runs nyearseq round(year/day) = 24 cycles with the legacy seed.
    //    It changes the forcing, so it must not run unless requested.
    {
        const double day = 29.53 * 86400.0, year = 365.25 * 86400.0;
        check(thermal::analyticSeedCycles(thermal::EqSeedMode::Physical, -1.0,
                                          day, year, 2) == 0.0,
              "physical mode: pre-conditioner OFF");
        check(thermal::analyticSeedCycles(thermal::EqSeedMode::Legacy, -1.0,
                                          day, year, 2) == 24.0,
              "legacy mode: pre-conditioner runs 24 lunar cycles");
        check(thermal::analyticSeedCycles(thermal::EqSeedMode::Physical, 3.0,
                                          day, year, 2) == 3.0,
              "an explicit request wins over the mode");
        thermal::EqSeedMode m;
        check(!thermal::parseEqSeedMode("perfaceflux", m),
              "an unknown seed name is REFUSED, not defaulted");
    }

    // 9. Kirchhoff depth profile. With the lumped anchor the profile is
    //    integrated in the potential G(T) = T + R4 T^4, R4 = R350/4, which adds
    //    R4 W(0) with W(0) = T_w^4 - T_anchor^4. For chi = 0 (G is the identity)
    //    and for zero swing (the anchor is T_w, W(0) = 0) eqSeedColumn() takes
    //    the plain integration instead, so those two cases are compared bit
    //    for bit with it.
    {
        std::printf("\n-- Kirchhoff depth profile --\n");
        const double kMoonDay = 29.530588 * 86400.0;
        const double kMoonCp0 = -3.6125;
        static const double kMoonCp[4] = {2.7431, 2.3616e-3, -1.2340e-5, 8.9093e-9};

        // G and its inverse: the identity at R4 = 0, and a round trip to a
        // relative 1e-14 over 5 to 700 K otherwise
        check(thermal::eqSeedKirchhoffG(237.125, 0.0) == 237.125 &&
              thermal::eqSeedKirchhoffGInv(237.125, 0.0) == 237.125,
              "G and G^-1 are the EXACT identity at chi == 0 (bitwise)");
        {
            const double R4 = thermal::R350(2.7) * 0.25;
            double worst = 0.0;
            for (double t = 5.0; t < 700.0; t += 3.7) {
                const double back =
                    thermal::eqSeedKirchhoffGInv(thermal::eqSeedKirchhoffG(t, R4), R4);
                worst = std::max(worst, std::fabs(back - t) / t);
            }
            check(worst < 1e-14, "G^-1(G(T)) == T over 5-700 K",
                  "worst relative " + std::to_string(worst));
        }

        // 96 samples of 1361 * 0.88 max(0, cos) [W m^-2], so the anchor runs
        const int ns = 96;
        std::vector<double> Fs(ns);
        for (int i = 0; i < ns; ++i) {
            const double mu = std::cos(2.0 * M_PI * i / ns);
            Fs[i] = (mu > 0.0) ? 1361.0 * 0.88 * mu : 0.0;
        }
        double sF = 0.0;
        for (double v : Fs) sF += v;

        thermal::EqSeedForcing fc;
        fc.flux       = Fs.data();
        fc.n_samples  = ns;
        fc.span_s     = kMoonDay;
        fc.cycle_s    = kMoonDay;
        fc.cp0        = kMoonCp0;
        fc.cp_coeff   = kMoonCp;
        fc.n_cp_coeff = 4;

        thermal::EqSeedInput in = moonInput(col, sF / ns);
        in.forcing = &fc;
        std::vector<double> Tk(n);
        const thermal::EqSeedResult rk = thermal::eqSeedColumn(in, Tk.data());

        check(rk.kirchhoff_profile && thermal::eqSeedAnchorRan(rk.anchor_status),
              "a swinging lit face gets the Kirchhoff profile",
              "offset R4*W(0) = " + std::to_string(rk.kirchhoff_surface_offset) + " K");
        check(rk.kirchhoff_surface_offset > 0.0,
              "R4*W(0) is POSITIVE once the anchor is below the warm bracket");
        check(Tk[0] == rk.T_anchor,
              "the surface node is the anchor, bitwise -- the profile does not "
              "re-litigate it");

        // At the deepest node the wave has decayed, so
        // G(T) - G(T_anchor) - R4 W(0) = Qb sum dz/k_c, to a relative 1e-9
        {
            double Rk = 0.0;
            for (int i = 1; i < n; ++i) Rk += (col.z[i] - col.z[i - 1]) / col.kc[i - 1];
            const double R4 = in.R350 * 0.25;
            const double lhs = thermal::eqSeedKirchhoffG(Tk[n - 1], R4) -
                               thermal::eqSeedKirchhoffG(rk.T_anchor, R4) -
                               rk.kirchhoff_surface_offset;
            const double rhs = in.Qb * Rk;
            check(std::fabs(lhs - rhs) < 1e-9 * std::fabs(rhs),
                  "the deep node satisfies d<G>/dz = Qb/k_c exactly",
                  "lhs " + std::to_string(lhs) + " rhs " + std::to_string(rhs));
        }

        // W(0) >= 0, so the fourth-moment term warms the deep column relative to
        // a plain integration from the same anchor. The T_w seed is warmer at
        // every depth for another reason, so it is not the comparison.
        {
            double T = rk.T_anchor;
            for (int i = 1; i < n; ++i) {
                const double k = thermal::hayneK(T, col.kc[i - 1], in.R350);
                if (k > 0.0) T += in.Qb * (col.z[i] - col.z[i - 1]) / k;
            }
            check(Tk[n - 1] > T,
                  "at a FIXED anchor the fourth-moment term warms the deep column",
                  "kirchhoff " + std::to_string(Tk[n - 1]) + " K vs plain " +
                      std::to_string(T) + " K");
        }

        // chi = 0: the same bits as the plain integration
        {
            thermal::EqSeedInput i0 = in;
            i0.R350 = 0.0;
            std::vector<double> T0(n);
            const thermal::EqSeedResult r0 = thermal::eqSeedColumn(i0, T0.data());
            double T = r0.T_anchor;
            bool bitwise = (T0[0] == T);
            for (int i = 1; i < n; ++i) {
                const double k = thermal::hayneK(T, col.kc[i - 1], 0.0);
                if (k > 0.0) T += i0.Qb * (col.z[i] - col.z[i - 1]) / k;
                if (T0[i] != T) bitwise = false;
            }
            check(!r0.kirchhoff_profile && bitwise,
                  "REDUCTION chi == 0: BITWISE identical to the plain profile");
        }

        // Zero swing: a flat series makes the cold and warm brackets equal, so
        // W(0) = 0 and the profile has the same bits as the plain integration
        {
            std::vector<double> Ff(ns, 220.0);
            thermal::EqSeedForcing ff = fc;
            ff.flux = Ff.data();
            thermal::EqSeedInput iz = moonInput(col, 220.0);
            iz.forcing = &ff;
            std::vector<double> Tz(n);
            const thermal::EqSeedResult rz = thermal::eqSeedColumn(iz, Tz.data());
            double T = rz.T_anchor;
            bool bitwise = (Tz[0] == T);
            for (int i = 1; i < n; ++i) {
                const double k = thermal::hayneK(T, col.kc[i - 1], iz.R350);
                if (k > 0.0) T += iz.Qb * (col.z[i] - col.z[i - 1]) / k;
                if (Tz[i] != T) bitwise = false;
            }
            check(rz.anchor_status == thermal::EqSeedAnchorStatus::ZeroSwing &&
                  !rz.kirchhoff_profile && bitwise,
                  "REDUCTION zero swing: BITWISE identical to the plain profile");
        }

        // With chi > 0 and a diurnal swing, Qb = 0 does not give an isothermal
        // column. d<G>/dz = 0 holds <G> fixed, so as the wave decays <T^4>
        // falls toward <T>^4 and <T> rises with depth.
        {
            thermal::EqSeedInput iq = in;
            iq.Qb = 0.0;
            iq.mean_absorbed_flux = in.mean_absorbed_flux;
            std::vector<double> Tq(n);
            const thermal::EqSeedResult rq = thermal::eqSeedColumn(iq, Tq.data());
            const double R4 = iq.R350 * 0.25;
            // <G> is constant down the column, G(T(z)) - R4 W(z) = G(T_0). At
            // depth W -> 0, so G(T_deep) - G(T_anchor) = R4 W(0) to a relative 1e-9.
            const double lhs = thermal::eqSeedKirchhoffG(Tq[n - 1], R4) -
                               thermal::eqSeedKirchhoffG(rq.T_anchor, R4);
            check(rq.kirchhoff_profile && Tq[n - 1] > Tq[0] &&
                      std::fabs(lhs - rq.kirchhoff_surface_offset) <
                          1e-9 * rq.kirchhoff_surface_offset,
                  "Qb == 0 rectifies rather than staying isothermal",
                  "T_deep - T_surf = " + std::to_string(Tq[n - 1] - Tq[0]) + " K");
        }

        // The Martinez law does not factor as k_c(z) g(T), so it has no
        // Kirchhoff potential, and kirchhoff_profile reports that
        {
            thermal::EqSeedInput im = in;
            im.cond = thermal::ConductivityModel::Martinez2021;
            std::vector<double> Tm(n);
            const thermal::EqSeedResult rm = thermal::eqSeedColumn(im, Tm.data());
            check(!rm.kirchhoff_profile,
                  "Martinez2021 does NOT get the Kirchhoff profile, and says so");
        }

        // An anchor fallback uses T_w, where the correction is zero, so the
        // profile is the plain one
        {
            thermal::EqSeedForcing fr = fc;
            fr.radiation_coupled = true;
            thermal::EqSeedInput ir = in;
            ir.forcing = &fr;
            std::vector<double> Tr(n);
            const thermal::EqSeedResult rr = thermal::eqSeedColumn(ir, Tr.data());
            check(rr.anchor_status ==
                      thermal::EqSeedAnchorStatus::FallbackRadiationCoupled &&
                  !rr.kirchhoff_profile,
                  "an anchor FALLBACK also disables the correction it zeroes");
        }
    }

    // Which seed Model::Model applies. The shared seed needs a usable forcing
    // series. Without one the column keeps Profile::init_T(), which does not
    // depend on flux or latitude. Model::seed_applied records which was used.
    std::printf("\n[Model::Model -- which seed was actually applied]\n");
    {
        thermal::Planet moon("Moon");
        thermal::Config cfg;                 // spinup_seed defaults to Physical
        std::vector<double> times;
        for (int i = 0; i < 16; ++i) times.push_back(i * moon.day / 16.0);

        Eigen::MatrixXd good(2, static_cast<int>(times.size()));
        for (int i = 0; i < static_cast<int>(times.size()); ++i) {
            good(0, i) = times[i];
            good(1, i) = 200.0;
        }
        thermal::Model m_ok(moon, 0.0, times, good, cfg, false);
        check(m_ok.seed_applied,
              "a finite 2xN forcing series gets the SHARED per-face seed");

        // No forcing matrix: the shared seed cannot run
        Eigen::MatrixXd none;
        thermal::Model m_none(moon, 0.0, times, none, cfg, false);
        check(!m_none.seed_applied,
              "an EMPTY forcing matrix falls back to Profile::init_T "
              "(warned, not silent)");

        // All forcing values NaN: the same fallback. A run reaches this case
        // through non-finite illumination values.
        Eigen::MatrixXd nans(2, static_cast<int>(times.size()));
        for (int i = 0; i < static_cast<int>(times.size()); ++i) {
            nans(0, i) = times[i];
            nans(1, i) = std::nan("");
        }
        thermal::Model m_nan(moon, 0.0, times, nans, cfg, false);
        check(!m_nan.seed_applied,
              "an all-non-finite forcing series falls back to Profile::init_T "
              "(warned, not silent)");

        // init_T() ignores its latitude argument, so latitudes 0 and 1.2 rad
        // give the same column
        thermal::Model m_eq(moon, 1.2, times, none, cfg, false);
        bool same = (m_eq.N_z == m_none.N_z);
        for (int i = 0; same && i < m_none.N_z; ++i)
            same = (m_eq.profile.T()[i] == m_none.profile.T()[i]);
        check(same,
              "Profile::init_T is latitude-blind: lat=0.0 and lat=1.2 rad give "
              "a bit-identical column");
    }

    std::printf("=== %s (%d failure%s) ===\n", g_fail ? "FAILED" : "OK",
                g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
