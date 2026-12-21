/**
 * @file test_beam_chi.cpp
 * @brief Standalone test of the directional thermal-emission factor chi of a
 *        rough surface with Smith (1967) shadowing (smith_beaming.h).
 *
 * No mesh, Embree or SPICE is needed. The checks are: (1) the cos_e-weighted
 * hemispherical mean of chi is 1 at every Sun elevation, so chi only
 * redistributes emission in angle. (2) chi tends to 1 as the RMS slope w tends
 * to 0. (3) chi > 1 toward the Sun and chi < 1 away from it. (4) With the Sun
 * grazing a wall, emission toward the floor grows with w. Exit status 0 when
 * every check passes.
 */

#include "smith_beaming.h"

#include <cstdio>
#include <cmath>
#include <vector>

using namespace radiation;

static int g_fail = 0;

/// Print one check result and count a failure.
static void check(bool ok, const char* msg) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", msg);
    if (!ok) ++g_fail;
}

/// (1/pi) Int chi cos_e dOmega over the emission hemisphere by the midpoint
/// rule on 64 x 128 (theta, phi) cells, for the Sun at (sin_sun, 0, cos_sun) in
/// the facet frame. Equals 1 for an energy-normalized table.
static double hemisphericalMean(const std::vector<float>& tbl, int ns, int ne, int np,
                                double cos_sun) {
    double sin_sun = std::sqrt(std::max(0.0, 1.0 - cos_sun * cos_sun));
    const int Nt = 64, Nphi = 128;
    const double dtheta = (M_PI / 2.0) / Nt, dphi = (2.0 * M_PI) / Nphi;
    double acc = 0.0;
    for (int it = 0; it < Nt; ++it) {
        double te = (it + 0.5) * dtheta;
        double cos_e = std::cos(te), sin_e = std::sin(te);
        for (int ip = 0; ip < Nphi; ++ip) {
            double phi = (ip + 0.5) * dphi;
            // Emission direction d, and cos_psi = d . s_hat
            double dx = sin_e * std::cos(phi), dy = sin_e * std::sin(phi), dz = cos_e;
            double cos_psi = dx * sin_sun + dz * cos_sun;
            double chi = smith::evalChi(tbl, ns, ne, np, cos_sun, cos_e, cos_psi);
            acc += chi * cos_e * sin_e * dtheta * dphi;
        }
    }
    return acc / M_PI;   // int cos_e dOmega over hemisphere = pi
}

int main() {
    const int ns = 24, ne = 24, np = 33;

    std::printf("Smith beamed-emission chi validation\n");
    std::printf("====================================\n\n");

    // (2) w -> 0 limit, at w = 0.5 deg. The third table axis is the azimuth
    // cosine cos_phi (smith_beaming.h), printed below under the label cos_psi.
    {
        std::printf("(2) w -> 0 limit (chi -> 1 everywhere):\n");
        auto tbl = smith::buildChiTable(0.5 * M_PI / 180.0, ns, ne, np);  // 0.5 deg
        double maxdev = 0.0; int ais=0, aie=0, aip=0;
        for (int is = 0; is < ns; ++is) {
            for (int ie = 0; ie < ne; ++ie) {
                for (int ip = 0; ip < np; ++ip) {
                    double v = tbl[(size_t(is)*ne + ie)*np + ip];
                    double dev = std::fabs(v - 1.0);
                    if (dev > maxdev) { maxdev = dev; ais=is; aie=ie; aip=ip; }
                }
            }
        }
        std::printf("    max|chi-1| at w=0.5deg = %.4f at cos_sun=%.3f cos_e=%.3f cos_psi=%.3f\n",
                    maxdev, (ais+0.5)/ns, (aie+0.5)/ne, -1.0 + 2.0*(aip+0.5)/np);
        // Cells at grazing emission (cos_e near 0) can depart from 1 even at
        // small w, so the check is on the fraction of cells within 0.05 of 1
        size_t near1 = 0;
        for (float v : tbl) if (std::fabs((double)v - 1.0) < 0.05) ++near1;
        double frac = (double)near1 / tbl.size();
        std::printf("    fraction of cells within 0.05 of 1 = %.3f\n", frac);
        check(frac > 0.95, "chi ~ 1 in the bulk at tiny RMS slope");
    }

    // (1) Energy conservation: the hemispherical mean must be within 10% of 1
    // at five Sun elevations, for w = 10-25 deg
    std::printf("\n(1) Energy conservation (cos_e-weighted hemispherical mean == 1):\n");
    for (double wdeg : {10.0, 15.0, 20.0, 25.0}) {
        auto tbl = smith::buildChiTable(wdeg * M_PI / 180.0, ns, ne, np);
        double worst = 0.0;
        for (double cos_sun : {0.95, 0.7, 0.4, 0.15, 0.05}) {
            double m = hemisphericalMean(tbl, ns, ne, np, cos_sun);
            worst = std::max(worst, std::fabs(m - 1.0));
        }
        std::printf("    w=%4.1f deg : worst |mean-1| over Sun elevations = %.3f\n", wdeg, worst);
        char buf[96];
        std::snprintf(buf, sizeof buf, "energy-conserving at w=%.0f deg (mean within 10%% of 1)", wdeg);
        check(worst < 0.10, buf);
    }

    // (3) Directionality, Sun 80 deg from the normal, w = 20 deg, cos_e = 0.5
    std::printf("\n(3) Directionality (grazing Sun, cos_sun=0.17 ~ 80 deg):\n");
    {
        auto tbl = smith::buildChiTable(20.0 * M_PI / 180.0, ns, ne, np);
        double cos_sun = 0.17, cos_e = 0.5;
        double sin_sun = std::sqrt(1 - cos_sun*cos_sun), sin_e = std::sqrt(1 - cos_e*cos_e);
        // cos_psi = cos_sun cos_e + sin_sun sin_e cos_phi. Its extremes are at
        // phi = 0 (toward the Sun) and phi = pi (away from it).
        double toward = smith::evalChi(tbl, ns, ne, np, cos_sun, cos_e,
                                       cos_sun*cos_e + sin_sun*sin_e);
        double away   = smith::evalChi(tbl, ns, ne, np, cos_sun, cos_e,
                                       cos_sun*cos_e - sin_sun*sin_e);
        std::printf("    chi(toward Sun) = %.3f, chi(away) = %.3f\n", toward, away);
        check(toward > 1.0, "chi > 1 toward the Sun");
        check(away   < 1.0, "chi < 1 away from the Sun");
        check(toward > away, "chi larger toward the Sun than away");
    }

    // (4) Wall-to-floor emission versus RMS slope. Wall frame: normal +z, Sun
    // 80 deg from the normal at azimuth 0. The floor is the emission direction
    // cos_e = 0.4 in the Sun's azimuth (small psi). chi must exceed 1.05 at
    // w = 25 deg and must not decrease by more than 1e-3 from one w to the next.
    std::printf("\n(4) Wall->floor enhancement vs RMS slope (grazing Sun, shared azimuth):\n");
    {
        double cos_sun = 0.17;               // Sun ~80 deg off the wall normal
        double cos_e = 0.4;                  // emission toward floor
        double sin_sun = std::sqrt(1 - cos_sun*cos_sun), sin_e = std::sqrt(1 - cos_e*cos_e);
        double cos_psi = cos_sun*cos_e + sin_sun*sin_e;  // same azimuth (phi=0)
        double prev = 1.0;
        bool monotone = true;
        for (double wdeg : {2.0, 8.0, 15.0, 25.0}) {
            auto tbl = smith::buildChiTable(wdeg * M_PI / 180.0, ns, ne, np);
            double chi = smith::evalChi(tbl, ns, ne, np, cos_sun, cos_e, cos_psi);
            std::printf("    w=%4.1f deg : chi(wall->floor) = %.3f\n", wdeg, chi);
            if (wdeg > 2.0 && chi < prev - 1e-3) monotone = false;
            prev = chi;
        }
        check(prev > 1.05, "wall->floor beaming enhanced at physical RMS slope (chi>1.05 at 25 deg)");
        check(monotone, "enhancement grows monotonically with RMS slope");
    }

    std::printf("\n%s (%d failure%s)\n", g_fail == 0 ? "ALL PASS" : "FAILURES",
                g_fail, g_fail == 1 ? "" : "s");
    return g_fail == 0 ? 0 : 1;
}
