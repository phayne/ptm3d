/**
 * @file test_beam_chi_reference.cpp
 * @brief Standalone test of the beamed-emission factor chi of smith_beaming.h
 *        against reference values and the isothermal limit.
 *
 * No mesh, Embree or SPICE is needed. The checks are: (1) chi at six Sun and
 * emission geometries for an RMS slope of 32.5 deg matches reference values
 * computed independently in Python, with the slope integral on [-8, 8] at
 * 3201 x 3201 nodes and the normalization by adaptive quadrature with the
 * azimuth integral in closed form. The same reference script also evaluates
 * the 33-node algorithm of buildChiTable(), and chi here must match that to
 * 2e-4 and the converged value to 6e-3. (2) A rough surface at one temperature
 * emits as a Lambertian surface (Heitz, 2014, Eq. 14), so chi formed with
 * projectedArea() in place of integral() is 1 at every cos_e cell center of
 * the engine's table, to 2e-3 with a converged slope quadrature and to 5e-3
 * with the engine's own. (3) The engine's 48 x 48 x 65 table
 * reproduces the direct value at two interior geometries. Exit status 0 when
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

/// Sun direction (sin_sun, 0, cos_sun) in the facet frame.
static void sunVector(double cos_sun, double s[3]) {
    s[0] = std::sqrt(std::max(0.0, 1.0 - cos_sun * cos_sun));
    s[1] = 0.0;
    s[2] = cos_sun;
}

/// Emission direction at cos_e and azimuth cosine cos_phi from the Sun's azimuth.
static void emissionVector(double cos_e, double cos_phi, double d[3]) {
    const double sin_e = std::sqrt(std::max(0.0, 1.0 - cos_e * cos_e));
    const double sin_phi = std::sqrt(std::max(0.0, 1.0 - cos_phi * cos_phi));
    d[0] = sin_e * cos_phi;
    d[1] = sin_e * sin_phi;
    d[2] = cos_e;
}

int main() {
    const double w = 32.5 * M_PI / 180.0;
    std::vector<double> nodes, gw;
    smith::slopeQuadrature(nodes, gw);

    std::printf("Smith beamed-emission chi: reference values and isothermal limit\n");
    std::printf("=================================================================\n\n");

    // (1) Reference geometries. R3 is a flux-weighted wall-to-floor geometry
    // of a polar crater (incidence 68.2, emission 79.8, phase 31.6 deg).
    // Columns: cos_sun, cos_e, cos_phi, chi of the 33-node algorithm,
    // converged chi.
    struct Ref { const char* id; double cs, ce, cphi, replica, exact; };
    const Ref refs[] = {
        { "R1", 0.1000, 0.5000, +1.0000, 1.8646, 1.8672 },
        { "R2", 0.3000, 0.5000, +1.0000, 1.7132, 1.7146 },
        { "R3", 0.3714, 0.1771, +0.8601, 1.7918, 1.7929 },
        { "R4", 0.1000, 0.5000, -1.0000, 0.2085, 0.2095 },
        { "R5", 0.5000, 0.9000, +0.0000, 1.0038, 1.0045 },
        { "R6", 0.1000, 0.1000, +1.0000, 2.4712, 2.4758 },
    };
    const double tol_replica = 2e-4, tol_exact = 6e-3;
    std::printf("(1) chi at w = 32.5 deg against reference values:\n");
    std::printf("    id  cos_sun cos_e  cos_phi   chi     33-node  converged\n");
    double chi_direct[6];
    for (int k = 0; k < 6; ++k) {
        const Ref& r = refs[k];
        double s[3], d[3];
        sunVector(r.cs, s);
        emissionVector(r.ce, r.cphi, d);
        const double Z = smith::chiNormalization(s, w, nodes, gw);
        const double chi = M_PI * smith::G1(r.ce, w) * smith::integral(s, d, w, nodes, gw)
                         / (r.ce * Z);
        chi_direct[k] = chi;
        std::printf("    %s  %.4f  %.4f %+.4f  %.4f  %.4f   %.4f\n",
                    r.id, r.cs, r.ce, r.cphi, chi, r.replica, r.exact);
        char buf[128];
        std::snprintf(buf, sizeof buf, "%s within %.0e of the 33-node value and %.0e of the converged value",
                      r.id, tol_replica, tol_exact);
        check(std::fabs(chi - r.replica) <= tol_replica && std::fabs(chi - r.exact) <= tol_exact, buf);
    }

    // (2) Isothermal limit. With every micro-facet at one temperature the
    // insolation factor drops out of integral(), leaving projectedArea().
    // G_1 A / cos_e = 1 is the identity itself, and chi_iso is the same ratio
    // normalized as buildChiTable() normalizes chi. The limit is checked to
    // 2e-3 with a converged slope quadrature (257 nodes on [-8, 8]). With the
    // engine's 33 nodes on [-4, 4] the truncated tails leave an error of about
    // 4e-3 at the most grazing cell, so that quadrature is checked to 5e-3.
    // Without the area weight G_1 A / cos_e is 0.75 to 0.81.
    std::printf("\n(2) Isothermal limit (chi = 1 in every direction):\n");
    std::vector<double> fine_nodes(257), fine_gw(257);
    {
        double wsum = 0.0;
        for (int k = 0; k < 257; ++k) {
            fine_nodes[k] = -8.0 + k * 16.0 / 256;
            fine_gw[k] = std::exp(-0.5 * fine_nodes[k] * fine_nodes[k]);
            wsum += fine_gw[k];
        }
        for (double& g : fine_gw) g /= wsum;
    }
    struct Quad { const char* name; const std::vector<double>* u; const std::vector<double>* g; double tol; };
    const Quad quads[] = {
        { "257 nodes on [-8, 8]", &fine_nodes, &fine_gw, 2e-3 },
        { "engine, 33 nodes on [-4, 4]", &nodes, &gw, 5e-3 },
    };
    for (const Quad& qd : quads) {
        const int Nt = 24, Np = 48;
        const double dtheta = (M_PI / 2.0) / Nt, dphi = (2.0 * M_PI) / Np;
        double Z_iso = 0.0;
        for (int it = 0; it < Nt; ++it) {
            const double te = (it + 0.5) * dtheta;
            const double cos_e = std::cos(te), sin_e = std::sin(te);
            const double g1 = smith::G1(cos_e, w);
            for (int ip = 0; ip < Np; ++ip) {
                const double phi = (ip + 0.5) * dphi;
                const double d[3] = { sin_e * std::cos(phi), sin_e * std::sin(phi), cos_e };
                Z_iso += g1 * smith::projectedArea(d, w, *qd.u, *qd.g) * sin_e * dtheta * dphi;
            }
        }
        const int ne = 48;
        double worst_identity = 0.0, worst_chi = 0.0, at_identity = 0.0, at_chi = 0.0;
        std::printf("    slope quadrature: %s\n", qd.name);
        for (int ie = 0; ie < ne; ++ie) {
            const double cos_e = (ie + 0.5) / ne;
            double d[3];
            emissionVector(cos_e, 1.0, d);
            const double ga = smith::G1(cos_e, w) * smith::projectedArea(d, w, *qd.u, *qd.g);
            const double identity = ga / cos_e;
            const double chi_iso = M_PI * ga / (cos_e * Z_iso);
            if (std::fabs(identity - 1.0) > worst_identity) {
                worst_identity = std::fabs(identity - 1.0); at_identity = cos_e;
            }
            if (std::fabs(chi_iso - 1.0) > worst_chi) {
                worst_chi = std::fabs(chi_iso - 1.0); at_chi = cos_e;
            }
            if (ie == 0 || ie == 2 || ie == 8 || ie == 24 || ie == 43)
                std::printf("      cos_e %.4f : G1 A / cos_e = %.5f, chi_iso = %.5f\n",
                            cos_e, identity, chi_iso);
        }
        std::printf("      Z_iso / pi = %.5f\n", Z_iso / M_PI);
        std::printf("      worst |G1 A / cos_e - 1| = %.2e at cos_e %.4f\n", worst_identity, at_identity);
        std::printf("      worst |chi_iso - 1|      = %.2e at cos_e %.4f\n", worst_chi, at_chi);
        char buf[128];
        std::snprintf(buf, sizeof buf, "G1 A = cos_e within %.0e at all 48 cos_e cell centers (%s)",
                      qd.tol, qd.name);
        check(worst_identity <= qd.tol, buf);
        std::snprintf(buf, sizeof buf, "isothermal chi within %.0e of 1 at all 48 cos_e cell centers (%s)",
                      qd.tol, qd.name);
        check(worst_chi <= qd.tol, buf);
    }

    // (3) The engine's table at two geometries away from the table edges.
    // Trilinear interpolation error there is below 1e-3.
    std::printf("\n(3) Engine table (48 x 48 x 65) against the direct value:\n");
    {
        const int ns = 48, ne = 48, np = 65;
        auto tbl = smith::buildChiTable(w, ns, ne, np);
        for (int k : { 2, 4 }) {
            const Ref& r = refs[k];
            const double sin_sun = std::sqrt(1.0 - r.cs * r.cs);
            const double sin_e = std::sqrt(1.0 - r.ce * r.ce);
            const double cos_psi = r.cs * r.ce + sin_sun * sin_e * r.cphi;
            const double chi = smith::evalChi(tbl, ns, ne, np, r.cs, r.ce, cos_psi);
            std::printf("    %s : table %.4f, direct %.4f\n", r.id, chi, chi_direct[k]);
            char buf[96];
            std::snprintf(buf, sizeof buf, "%s table lookup within 2e-3 of the direct value", r.id);
            check(std::fabs(chi - chi_direct[k]) <= 2e-3, buf);
        }
    }

    std::printf("\n%s (%d failure%s)\n", g_fail == 0 ? "ALL PASS" : "FAILURES",
                g_fail, g_fail == 1 ? "" : "s");
    return g_fail == 0 ? 0 : 1;
}
