/**
 * @file smith_beaming.h
 * @brief Directional thermal emission of a rough surface (thermal beaming).
 *
 * The statistical roughness model of Smith (1967). A surface with a Gaussian
 * distribution of micro-slopes does not emit isotropically. Its Sun-facing
 * micro-facets are the warmest, so thermal radiation is beamed toward the Sun.
 * At a crater wall under a grazing Sun this sends more of the wall's emission
 * toward the floor than a Lambertian emitter would. The factor
 *
 *     chi(cos_sun, cos_e, cos_psi, w) = (rough-surface radiance toward d) /
 *                                       (Lambertian radiance toward d)
 *
 * is normalized so that (1/pi) times the integral of chi cos_e over the emission
 * hemisphere is 1. The facet's total emission eps sigma T^4 is unchanged and
 * only its angular distribution changes. Here cos_sun = n . s_hat in [0, 1],
 * cos_e = n . d in [0, 1] and cos_psi = d . s_hat in [-1, 1], with n the mean
 * surface normal, s_hat the Sun direction and d the emission direction.
 * chi is above 1 toward the Sun, below 1 away from it, and tends to 1 as w
 * tends to 0. See docs/radiation-exchange.md, section 8.
 *
 * @note radiation_exchange.cpp and the tests test_beam_chi and
 *       test_beam_chi_reference share these functions, so the engine and the
 *       tests evaluate the same model.
 */
#pragma once

#include <vector>
#include <cmath>
#include <algorithm>

namespace radiation {
namespace smith {

/**
 * @brief Smith (1967) Lambda function for a Gaussian slope distribution.
 *
 * Lambda(a) = (1/2) [exp(-a^2)/(a sqrt(pi)) - erfc(a)], with
 * a = cot(theta)/(sqrt(2) w) for a direction at polar angle theta and slope
 * standard deviation w. Lambda is taken as 0 for a > 8, where it is below
 * 1e-28, and a is held at 1e-6 or above near grazing.
 *
 * @param a  cot(theta)/(sqrt(2) w), >= 0
 * @return Lambda(a), dimensionless.
 */
inline double lambda(double a) {
    if (a > 8.0) return 0.0;          // near-normal incidence: no masking
    if (a < 1e-6) a = 1e-6;           // grazing guard
    return 0.5 * (std::exp(-a * a) / (a * std::sqrt(M_PI)) - std::erfc(a));
}

/**
 * @brief Smith (1967) masking function G_1 = 1/(1 + Lambda) for one direction.
 *
 * @param cos_t  Cosine of the angle between the direction and the mean normal,
 *               0 or below gives 0, 1 or above gives 1
 * @param w      Slope standard deviation, > 0
 * @return Fraction of the rough surface visible from the direction, 0-1.
 */
inline double G1(double cos_t, double w) {
    if (cos_t <= 0.0) return 0.0;
    if (cos_t >= 1.0) return 1.0;
    double sin_t = std::sqrt(std::max(0.0, 1.0 - cos_t * cos_t));
    double cot = cos_t / std::max(1e-9, sin_t);
    double a = cot / (std::sqrt(2.0) * w);
    return 1.0 / (1.0 + lambda(a));
}

/**
 * @brief Slope-distribution integral of insolation times projection toward d.
 *
 * I(d) = Int P(p,q) sqrt(1 + p^2 + q^2) max(0, m . s_hat) max(0, m . d) dp dq,
 * with P the Gaussian slope density, slopes p = w u and q = w v, and
 * micro-facet normal m = (-p, -q, 1)/sqrt(1 + p^2 + q^2). P dp dq is a
 * fraction of horizontal area, and the micro-facet above a horizontal area dA
 * has the true area sqrt(1 + p^2 + q^2) dA = dA/m_z. The factor 1/m_z turns the
 * slope density into the distribution of micro-facet area (Heitz, 2014,
 * Eq. 64). Each micro-facet then absorbs max(0, m . s_hat) per unit true area
 * and projects that area by max(0, m . d) toward d. The tensor-product
 * quadrature runs over the unit Gaussian variables u and v.
 *
 * @param s      Sun direction in the frame of the mean normal (z up), unit vector
 * @param d      Emission direction in the same frame, unit vector
 * @param w      Slope standard deviation
 * @param nodes  Quadrature nodes in u (and v)
 * @param gw     Quadrature weights, normalized to sum 1
 * @return I(d), dimensionless.
 * @note projectedArea() carries the same area weight. Change both together.
 */
inline double integral(const double s[3], const double d[3], double w,
                       const std::vector<double>& nodes,
                       const std::vector<double>& gw) {
    double acc = 0.0;
    const int N = static_cast<int>(nodes.size());
    for (int iu = 0; iu < N; ++iu) {
        double p = w * nodes[iu];
        for (int iv = 0; iv < N; ++iv) {
            double q = w * nodes[iv];
            double inv = 1.0 / std::sqrt(1.0 + p * p + q * q);
            double mx = -p * inv, my = -q * inv, mz = inv;
            double ms = mx * s[0] + my * s[1] + mz * s[2];
            if (ms <= 0.0) continue;
            double md = mx * d[0] + my * d[1] + mz * d[2];
            if (md <= 0.0) continue;
            acc += gw[iu] * gw[iv] * ms * md / mz;
        }
    }
    return acc;
}

/**
 * @brief Projected area of the micro-surface toward d, per unit horizontal area.
 *
 * A(d) = Int P(p,q) sqrt(1 + p^2 + q^2) max(0, m . d) dp dq, on the quadrature
 * of integral(). With Smith masking, G_1(theta_d) A(d) = cos(theta_d) for every
 * direction (Heitz, 2014, Eq. 14), so the visible micro-surface projects to the
 * area of the mean surface. A rough surface at one temperature therefore emits
 * as a Lambertian surface, and chi formed with A in place of I is 1 in every
 * direction.
 *
 * @param d      Direction in the frame of the mean normal (z up), unit vector
 * @param w      Slope standard deviation
 * @param nodes  Quadrature nodes in u (and v)
 * @param gw     Quadrature weights, normalized to sum 1
 * @return A(d), dimensionless.
 * @note integral() carries the same area weight. Change both together.
 */
inline double projectedArea(const double d[3], double w,
                            const std::vector<double>& nodes,
                            const std::vector<double>& gw) {
    double acc = 0.0;
    const int N = static_cast<int>(nodes.size());
    for (int iu = 0; iu < N; ++iu) {
        double p = w * nodes[iu];
        for (int iv = 0; iv < N; ++iv) {
            double q = w * nodes[iv];
            double inv = 1.0 / std::sqrt(1.0 + p * p + q * q);
            double mx = -p * inv, my = -q * inv, mz = inv;
            double md = mx * d[0] + my * d[1] + mz * d[2];
            if (md <= 0.0) continue;
            acc += gw[iu] * gw[iv] * md / mz;
        }
    }
    return acc;
}

/**
 * @brief Slope quadrature of buildChiTable().
 *
 * 33 equally spaced nodes in u = p/w on [-4, 4], with unit Gaussian weights
 * normalized to sum 1.
 *
 * @param nodes  Set to the quadrature nodes in u (and v)
 * @param gw     Set to the quadrature weights
 */
inline void slopeQuadrature(std::vector<double>& nodes, std::vector<double>& gw) {
    const int Nq = 33;
    nodes.assign(Nq, 0.0);
    gw.assign(Nq, 0.0);
    const double umin = -4.0, umax = 4.0, du = (umax - umin) / (Nq - 1);
    double wsum = 0.0;
    for (int k = 0; k < Nq; ++k) {
        double u = umin + k * du;
        nodes[k] = u;
        gw[k] = std::exp(-0.5 * u * u);
        wsum += gw[k];
    }
    for (int k = 0; k < Nq; ++k) gw[k] /= wsum;
}

/**
 * @brief Normalization Z of chi for one Sun direction.
 *
 * Z = Int G_1(theta') I(d') dOmega' over the emission hemisphere, by the
 * midpoint rule on 24 x 48 cells in polar and azimuth angle. Z is held at
 * 1e-12 or above.
 *
 * @param s      Sun direction in the frame of the mean normal (z up), unit vector
 * @param w      Slope standard deviation
 * @param nodes  Quadrature nodes from slopeQuadrature()
 * @param gw     Quadrature weights from slopeQuadrature()
 * @return Z [sr].
 */
inline double chiNormalization(const double s[3], double w,
                               const std::vector<double>& nodes,
                               const std::vector<double>& gw) {
    const int Nt = 24, Np = 48;
    const double dtheta = (M_PI / 2.0) / Nt;
    const double dphi = (2.0 * M_PI) / Np;
    double Z = 0.0;
    for (int it = 0; it < Nt; ++it) {
        double te = (it + 0.5) * dtheta;
        double cos_e = std::cos(te), sin_e = std::sin(te);
        double g1 = G1(cos_e, w);
        for (int ip = 0; ip < Np; ++ip) {
            double phi = (ip + 0.5) * dphi;
            double d[3] = { sin_e * std::cos(phi), sin_e * std::sin(phi), cos_e };
            double I = integral(s, d, w, nodes, gw);
            Z += g1 * I * sin_e * dtheta * dphi;
        }
    }
    if (Z < 1e-12) Z = 1e-12;
    return Z;
}

/**
 * @brief Tabulate chi on a regular (cos_sun, cos_e, cos_phi) grid.
 *
 * chi = pi G_1(cos_e) I(d) / (cos_e Z), with Z the integral of G_1 I over the
 * emission hemisphere for the same Sun direction, so that each cos_sun slab is
 * normalized separately. Cell centers are (is + 0.5)/ns for cos_sun,
 * (ie + 0.5)/ne for cos_e and -1 + 2 (iphi + 0.5)/nphi for cos_phi, and the
 * flat index is (is ne + ie) nphi + iphi. Values are limited to [0, 4], and a
 * non-finite value is stored as 1.
 *
 * The third axis is the cosine of the emission azimuth phi, counted from the
 * Sun's azimuth, not cos_psi = cos_sun cos_e + sin_sun sin_e cos_phi. On a
 * regular cos_psi grid many cells are geometrically unreachable, and the
 * interpolation is biased low next to cos_phi = 1, where chi is largest and the
 * wall-to-floor exchange under a grazing Sun is concentrated.
 * scripts/chi_table_resolution.py compares table resolutions.
 *
 * @param w_rad  RMS slope [rad], used as the standard deviation w of each
 *               slope component, > 0
 * @param ns     Number of cos_sun cells
 * @param ne     Number of cos_e cells
 * @param nphi   Number of cos_phi cells
 * @return Table of ns ne nphi values, for evalChi() or evalChiAxis().
 */
inline std::vector<float> buildChiTable(double w_rad, int ns, int ne, int nphi) {
    std::vector<float> table(static_cast<size_t>(ns) * ne * nphi, 1.0f);
    const double w = w_rad;
    std::vector<double> nodes, gw;
    slopeQuadrature(nodes, gw);

    #pragma omp parallel for schedule(dynamic)
    for (int is = 0; is < ns; ++is) {
        double cos_sun = (is + 0.5) / ns;
        double sin_sun = std::sqrt(std::max(0.0, 1.0 - cos_sun * cos_sun));
        double s[3] = { sin_sun, 0.0, cos_sun };
        const double Z = chiNormalization(s, w, nodes, gw);

        for (int ie = 0; ie < ne; ++ie) {
            double cos_e = (ie + 0.5) / ne;
            double sin_e = std::sqrt(std::max(0.0, 1.0 - cos_e * cos_e));
            double g1 = G1(cos_e, w);
            for (int iphi = 0; iphi < nphi; ++iphi) {
                // Every cell is reachable, since cos_phi covers [-1, 1]
                double cphi = -1.0 + 2.0 * (iphi + 0.5) / nphi;
                double sphi = std::sqrt(std::max(0.0, 1.0 - cphi * cphi));
                double d[3] = { sin_e * cphi, sin_e * sphi, cos_e };
                double I = integral(s, d, w, nodes, gw);
                double chi = M_PI * g1 * I / (cos_e * Z);
                if (!std::isfinite(chi)) chi = 1.0;
                chi = std::min(4.0, std::max(0.0, chi));
                size_t idx = (static_cast<size_t>(is) * ne + ie) * nphi + iphi;
                table[idx] = static_cast<float>(chi);
            }
        }
    }
    return table;
}

/**
 * @brief The cos_sun axis of a chi lookup, resolved once per emitter.
 *
 * cos_sun depends only on the emitter and the Sun direction, not on the
 * receiver, so the caller resolves it once per emitter and time step and reuses
 * it for every pair of that emitter. evalChi() builds the same record with
 * resolveSunAxis(), so both lookups give the same result.
 */
struct SunAxis {
    double sin_sun;   // sqrt(max(0, 1 - cos_sun^2))
    double ds;        // trilinear weight on the cos_sun axis
    int    is0, is1;  // bracketing chi-table slabs
    bool   active;    // cos_sun > 0. If false, chi is 1
};

/**
 * @brief Interpolation slabs and weight on the cos_sun axis.
 *
 * @param cos_sun  Cosine of the solar incidence angle on the mean normal
 * @param ns       Number of cos_sun cells in the table
 * @return The resolved axis. active is false for cos_sun <= 0.
 */
inline SunAxis resolveSunAxis(double cos_sun, int ns) {
    SunAxis ax{};
    ax.active = (cos_sun > 0.0);
    if (!ax.active) { ax.sin_sun = 0.0; ax.ds = 0.0; ax.is0 = ax.is1 = 0; return ax; }
    ax.sin_sun = std::sqrt(std::max(0.0, 1.0 - cos_sun * cos_sun));
    double fs = cos_sun * ns - 0.5;
    fs = std::min(static_cast<double>(ns - 1), std::max(0.0, fs));
    ax.is0 = static_cast<int>(fs);
    ax.is1 = std::min(ax.is0 + 1, ns - 1);
    ax.ds  = fs - ax.is0;
    return ax;
}

/**
 * @brief Trilinear lookup of chi with the cos_sun axis already resolved.
 *
 * The azimuth cosine is recovered from
 * cos_phi = (cos_psi - cos_sun cos_e)/(sin_sun sin_e). When sin_sun sin_e is
 * 1e-9 or less, chi does not depend on azimuth and cos_phi = 0 is used.
 * A cos_phi within 1e-6 outside [-1, 1] is clamped to the boundary. Rounding
 * puts the principal plane, which carries most of the wall-to-floor exchange
 * under a grazing Sun, a few ulp outside the range, so rejecting there would
 * turn beaming off where it matters most.
 *
 * @param table    Table from buildChiTable()
 * @param ns, ne, nphi  Table dimensions
 * @param ax       cos_sun axis from resolveSunAxis()
 * @param cos_sun  n . s_hat
 * @param cos_e    n . d
 * @param cos_psi  d . s_hat
 * @return chi. 1 if the table is empty, cos_sun <= 0, cos_e <= 0, or
 *         |cos_phi| > 1 + 1e-6 (an unreachable triple).
 * @note evalChi() calls this function, so the two lookups cannot differ.
 */
inline float evalChiAxis(const std::vector<float>& table, int ns, int ne, int nphi,
                         const SunAxis& ax, double cos_sun, double cos_e,
                         double cos_psi) {
    if (table.empty()) return 1.0f;
    if (!ax.active || cos_e <= 0.0) return 1.0f;
    const double sin_e   = std::sqrt(std::max(0.0, 1.0 - cos_e * cos_e));
    const double denom = ax.sin_sun * sin_e;
    double cphi = 0.0;
    if (denom > 1e-9) {
        cphi = (cos_psi - cos_sun * cos_e) / denom;
        // Clamp at the boundary and reject only unreachable triples. A test of
        // cphi > 1 alone would return chi = 1 for the principal plane, which
        // rounding places at 1 plus a few ulp depending on compiler options.
        constexpr double kReach = 1e-6;
        if (cphi < -1.0 - kReach || cphi > 1.0 + kReach) return 1.0f;
        cphi = std::min(1.0, std::max(-1.0, cphi));
    }
    double fe = cos_e * ne - 0.5;
    double fp = (cphi + 1.0) * 0.5 * nphi - 0.5;
    auto clampf = [](double f, int n) {
        return std::min(static_cast<double>(n - 1), std::max(0.0, f));
    };
    fe = clampf(fe, ne); fp = clampf(fp, nphi);
    int ie0 = static_cast<int>(fe), ip0 = static_cast<int>(fp);
    int ie1 = std::min(ie0 + 1, ne - 1);
    int ip1 = std::min(ip0 + 1, nphi - 1);
    double de = fe - ie0, dp = fp - ip0;
    auto at = [&](int a, int b, int c) -> double {
        return table[(static_cast<size_t>(a) * ne + b) * nphi + c];
    };
    double c00 = at(ax.is0, ie0, ip0) * (1 - dp) + at(ax.is0, ie0, ip1) * dp;
    double c01 = at(ax.is0, ie1, ip0) * (1 - dp) + at(ax.is0, ie1, ip1) * dp;
    double c10 = at(ax.is1, ie0, ip0) * (1 - dp) + at(ax.is1, ie0, ip1) * dp;
    double c11 = at(ax.is1, ie1, ip0) * (1 - dp) + at(ax.is1, ie1, ip1) * dp;
    double c0 = c00 * (1 - de) + c01 * de;
    double c1 = c10 * (1 - de) + c11 * de;
    return static_cast<float>(c0 * (1 - ax.ds) + c1 * ax.ds);
}

/**
 * @brief Trilinear lookup of chi in a table from buildChiTable().
 *
 * Resolves the cos_sun axis and calls evalChiAxis(). Arguments and result as
 * for evalChiAxis().
 */
inline float evalChi(const std::vector<float>& table, int ns, int ne, int nphi,
                     double cos_sun, double cos_e, double cos_psi) {
    if (table.empty()) return 1.0f;
    if (cos_sun <= 0.0 || cos_e <= 0.0) return 1.0f;
    return evalChiAxis(table, ns, ne, nphi, resolveSunAxis(cos_sun, ns),
                       cos_sun, cos_e, cos_psi);
}

} // namespace smith
} // namespace radiation
