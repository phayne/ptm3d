/**
 * @file multitimescale_evolution.h
 * @brief Evolution of the surface ice layer over geological time by splitting diurnal and slow processes.
 *
 * Fluxes are averaged over one full diurnal cycle, with the transport kernel and the
 * temperatures of that cycle. The averages are then held fixed while the ice layer
 * advances over an epoch of many diurnal cycles, or over a super-step of many epochs
 * while the state changes slowly (computeSafeEpochCount()). Without the lag barrier the
 * state of a facet is its non-ice volume fraction c, which follows
 * dc/dt = A (1 - c) - B, with A the pure-ice loss rate and B the deposition rate,
 * both divided by the pure-ice layer mass [s^-1]. Loss slows as a facet depletes, and
 * dc/dt vanishes at c = 1 - B/A. Each step is solved in closed form for constant A and
 * B, as are the exposed-area mode (--ice-fraction-from-albedo=hapke-intimate,
 * solveExposedAreaStep()) and the lag barrier (solveLagFaceStep(),
 * solveGardenFaceStep()). Deposition over a step is the cached transport output times
 * a global scale per source group, solved so that the step deposits what the kernel
 * retains of the step's own emission (MultiTimescaleEvolution::evolveEpoch()). The
 * transport kernel stays fixed between full diurnal computations, which run on the first
 * epoch, when the albedo coupling changes temperatures, and with the lag barrier when
 * the emission pattern drifts (MultiTimescaleEvolution::lagSourcePatternDrift()). The
 * split is sequential (first order). Strang (1968) and LeVeque (2002) give the
 * background on operator splitting.
 */

#ifndef MULTITIMESCALE_EVOLUTION_H
#define MULTITIMESCALE_EVOLUTION_H

#include <vector>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include "ice_layer_model.h"

namespace ptm {
namespace exosphere {

/// Time scales and convergence defaults of the multi-timescale evolution.
namespace timescale_constants {
    // Europa's rotation period, equal to its orbital period, 3.5512 d [s]
    constexpr double EUROPA_DIURNAL_PERIOD = 3.5512 * 24.0 * 3600.0;

    // Julian year [s]
    constexpr double SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0;

    // Default diurnal cycles per epoch, about 0.97 yr
    constexpr int DEFAULT_CYCLES_PER_EPOCH = 100;

    // Epochs between progress reports. Not used.
    constexpr int PROGRESS_INTERVAL = 1;

    // Convergence when the largest change of c in a step is below this
    constexpr double CONVERGENCE_THRESHOLD = 1e-6;

    // Convergence threshold on |emission - deposition| / emission (see evolveEpoch())
    constexpr double FLUX_CONVERGENCE_THRESHOLD = 0.01;
}

/// End state and step-mean exposed fraction from solveExposedAreaStep().
struct ExposedAreaStep {
    double phi_end = 0.0;   // ice volume fraction at the end of the step
    double mean_f = 0.0;    // time-mean exposed ice area fraction over the step
};

/**
 * @brief Closed-form step of the ice volume fraction in the exposed-area mode.
 *
 * With ice volume fraction phi = 1 - c and exposed ice area fraction
 * f(phi) = phi / (phi + r (1 - phi)), r = D_ice / D_nonice,
 *
 *     dphi/dt = B - A f(phi).
 *
 * The equation separates as dt = (r - (r - 1) phi) dphi / (E - D phi), with
 * D = B (r - 1) + A and E = B r, and t(phi) is integrated in closed form for either
 * sign of D (see t_of), so r < 1 is covered. An interior equilibrium phi_eq = E/D,
 * where A f(phi_eq) = B, exists when D > E. Otherwise phi rises to 1. phi_end is
 * found by bisection on the monotone t(phi). For r = 1 the step is the exponential
 * solution of the linear mode. phi is capped at 1, and deposition beyond a pure-ice
 * layer is not kept, as in the linear mode.
 *
 * mean_f is the time-mean exposed fraction, so that the base emission times mean_f is
 * the mean emission over the step. It is int f dt / dt, taken from the balance
 * (B t - dphi)/A or from the closed form int phi/(E - D phi) dphi, whichever is better
 * conditioned, or from the trapezoid rule when phi moves by less than 1e-8.
 *
 * @param phi0 Ice volume fraction at the start, clamped to [0, 1]
 * @param A    Pure-ice emission divided by the pure-ice layer mass [s^-1]
 * @param B    Deposition divided by the pure-ice layer mass [s^-1]
 * @param r    Grain-size ratio D_ice / D_nonice, > 0
 * @param dt   Step length [s]
 * @return phi at the end of the step and the step-mean exposed fraction.
 */
inline ExposedAreaStep solveExposedAreaStep(double phi0, double A, double B,
                                            double r, double dt) {
    ExposedAreaStep out;
    phi0 = std::clamp(phi0, 0.0, 1.0);
    auto f_of = [r](double p) {
        const double den = p + r * (1.0 - p);
        return (den > 0.0) ? p / den : 0.0;
    };
    const double f0 = f_of(phi0);
    if (dt <= 0.0) { out.phi_end = phi0; out.mean_f = f0; return out; }
    if (A <= 1e-30) {
        // No emission: phi grows linearly with deposition, as in the linear mode
        out.phi_end = std::min(1.0, phi0 + B * dt);
        out.mean_f = 0.5 * (f0 + f_of(out.phi_end));
        return out;
    }

    const double rate0 = B - A * f0;           // dphi/dt at phi0
    if (rate0 == 0.0) { out.phi_end = phi0; out.mean_f = f0; return out; }

    // t(phi) = int_{phi0}^{phi} (r - (r-1)p) / (E - D p) dp,  D = B (r-1) + A,  E = B r.
    // Written with s = p - phi0, eps = D / g0 (g0 = E - D phi0, same sign as rate0) as
    //   t = [n0 L(s) - (r-1) M(s)] / g0,   n0 = r - (r-1) phi0,
    //   L = int ds/(1 - eps s),  M = int s ds/(1 - eps s),
    // which stays finite and accurate for any sign of D, including D -> 0 (r < 1).
    const double D = B * (r - 1.0) + A;
    const double E = B * r;
    const double g0 = E - D * phi0;
    const double n0 = r - (r - 1.0) * phi0;
    const double eps = D / g0;
    // L(s) = int_0^s du/(1 - eps u), M(s) = int_0^s u du/(1 - eps u).
    auto LM = [&](double sd, double& L, double& M) {
        const double y = eps * sd;             // < 1 along the trajectory
        if (std::abs(y) < 1e-3) {
            L = sd * (1.0 + y / 2.0 + y * y / 3.0 + y * y * y / 4.0);
            M = sd * sd * (0.5 + y / 3.0 + y * y / 4.0 + y * y * y / 5.0);
        } else {
            L = -std::log1p(-y) / eps;
            M = (L - sd) / eps;
        }
    };
    auto t_of = [&](double p) {
        double L, M;
        LM(p - phi0, L, M);
        return (n0 * L - (r - 1.0) * M) / g0;
    };
    // Exposure integral: f dt = f (dt/dphi) dphi = phi / (E - D phi) dphi, so
    //   int_0^t f dt' = (phi0 L(s) + M(s)) / g0.
    auto f_integral = [&](double p) {
        double L, M;
        LM(p - phi0, L, M);
        return (phi0 * L + M) / g0;
    };
    // Interior equilibrium phi_eq = E / D (A f(phi_eq) = B) exists only for D > E.
    const bool interior_eq = (D > 0.0) && (E < D);

    double lo, hi;
    bool clamped_at_one = false;
    double t_one = 0.0;
    if (rate0 > 0.0) {
        // phi increases toward phi_eq, or toward 1 when there is no interior equilibrium.
        lo = phi0;
        if (interior_eq) {
            hi = E / D;
        } else {
            hi = 1.0;
            if (E - D > 0.0) {                 // dphi/dt > 0 at phi = 1: reached in finite time
                t_one = t_of(1.0);
                if (dt >= t_one) clamped_at_one = true;
            }
        }
    } else {
        // phi decreases toward phi_eq (rate0 < 0 implies D > E / phi0 > 0).
        lo = std::max(0.0, E / D); hi = phi0;
    }

    // int f dt over [0, t], in two exact forms. The balance (B t - (phi - phi0)) / A
    // cancels when A f << B (growth by deposition far from equilibrium). The direct form
    // f_integral(phi) has a logarithmic singularity at phi_eq. The balance is used unless
    // it loses more than 3 digits to cancellation, and then phi is far from phi_eq,
    // where the direct form is well conditioned.
    auto exposure = [&](double p, double t) {
        const double dphi = p - phi0;
        const double bal = B * t - dphi;
        if (std::abs(bal) > 1e-3 * std::max(std::abs(B * t), std::abs(dphi))) return bal / A;
        return f_integral(p);
    };

    if (clamped_at_one) {
        out.phi_end = 1.0;
        // Interior segment [0, t_one], then f = 1 for the rest of the step.
        out.mean_f = std::clamp((exposure(1.0, t_one) + (dt - t_one)) / dt, f0, 1.0);
        return out;
    }

    for (int it = 0; it < 200 && hi - lo > 1e-16; ++it) {
        const double m = 0.5 * (lo + hi);
        const bool before = t_of(m) < dt;      // m is reached before dt
        if (rate0 > 0.0) { if (before) lo = m; else hi = m; }
        else             { if (before) hi = m; else lo = m; }
    }
    out.phi_end = 0.5 * (lo + hi);

    const double f1 = f_of(out.phi_end);
    const double f_lo = std::min(f0, f1), f_hi = std::max(f0, f1);
    // When phi moves by less than 1e-8, its change from the bisection (resolved to
    // about 1e-16) cannot carry the integral. f then changes by less than
    // max(r, 1/r) 1e-8, and the trapezoid rule is accurate to that order.
    if (std::abs(out.phi_end - phi0) < 1e-8) {
        out.mean_f = 0.5 * (f0 + f1);
    } else {
        out.mean_f = std::clamp(exposure(out.phi_end, dt) / dt, f_lo, f_hi);
    }
    return out;
}

/// End state, emitted masses and final regime from solveLagFaceStep().
struct LagFaceStep {
    double d_end = 0.0, mf_end = 0.0, M_end = 0.0;   // lag [m], veneer and substrate ice [kg m^-2]
    double sub_int = 0.0, sput_int = 0.0;   // sublimated and sputtered mass over the step [kg m^-2]
    int regime_end = 0;                     // 0 = substrate, 1 = recycling, 2 = veneer, 3 = no ice and no deposition
};

/// L(s) = int_0^s dx/(1 + eps x) = ln(1 + eps s)/eps and M(s) = int_0^s x dx/(1 + eps x)
/// = (s - L)/eps, with a four-term series where |eps s| < 1e-4.
inline void lagLM(double eps, double s, double& L, double& M) {
    const double y = eps * s;
    if (std::abs(y) < 1e-4) {
        L = s * (1.0 - y / 2.0 + y * y / 3.0 - y * y * y / 4.0);
        M = s * s * (0.5 - y / 3.0 + y * y / 4.0 - y * y * y / 5.0);
    } else {
        L = std::log1p(y) / eps;
        M = (s - L) / eps;
    }
}

/**
 * @brief Closed-form step of one facet with the lag barrier, deposition B held constant.
 *
 * The deposition solve of MultiTimescaleEvolution::evolveEpoch() sets B. With
 * a = Js f, p = Jp f, u = 1 + d/l and the substrate emission E_S = a/u + p, the facet
 * is in one of three regimes.
 *
 * Veneer (m_f > 0): emission Js + Jp over the whole facet, not slowed by the lag, and
 * dm_f/dt = B - Js - Jp. The regime also applies at m_f = 0 when B >= Js + Jp, and the
 * veneer then grows.
 *
 * Substrate (m_f = 0, B <= E_S): sublimation a/u and sputtering p. The net loss
 * E_S - B comes out of the substrate and thickens the lag, dd/dt = beta (a/u + p - B).
 * With q = p - B, g0 = a + q u0, eps = q/g0 and s = u - u0 this separates to
 *
 *     t(s) = l / (beta g0) [u0 L(s) + M(s)],
 *
 * with L and M from lagLM(), and the sublimated mass is int a/u dt = l a / (beta g0) L(s).
 * For B = p = 0 and d0 = 0 this gives d + d^2/(2 l) = beta a t. The equilibrium
 * u* = a/(B - p), for p = 0 d* = l (Js f / B - 1), is approached but not crossed.
 *
 * Recycling (m_f = 0, E_S < B < Js + Jp): frost that lands sublimates again as fast as it
 * arrives. As a Filippov sliding mode the facet is frost-free a fraction
 * lambda = (Jv - B)/(Jv - E_S) of the time, Jv = Js + Jp, so the emission equals B, and
 * d, m_f and the substrate stay constant.
 *
 * The step follows the regime changes within it, veneer to substrate or recycling, and
 * substrate to depleted and then recycling or veneer, with d in closed form throughout.
 * The substrate change is booked from the emitted masses, so the facet inventory
 * closes to round-off.
 *
 * @param Js   Pure-ice sublimation flux [kg m^-2 s^-1]
 * @param Jp   Pure-ice gross sputter flux [kg m^-2 s^-1]
 * @param B    Deposition flux [kg m^-2 s^-1]
 * @param d0   Lag thickness at the start [m]
 * @param mf0  Frost veneer at the start [kg m^-2]
 * @param M0   Substrate ice at the start [kg m^-2]
 * @param f    Exposed ice area fraction of the mixture
 * @param beta Lag growth per net ice loss [m^3 kg^-1]
 * @param ell  Barrier length l [m]
 * @param dt   Step length [s]
 * @return End state, emitted masses and the final regime.
 */
inline LagFaceStep solveLagFaceStep(double Js, double Jp, double B, double d0, double mf0,
                                    double M0, double f, double beta, double ell, double dt) {
    LagFaceStep out;
    double d = d0, mf = std::max(0.0, mf0), M = std::max(0.0, M0), t_left = std::max(0.0, dt);
    const double Jv = Js + Jp;
    double sub = 0.0, sput = 0.0;
    int regime = 0;
    // Veneer phase, until the veneer is gone or the step ends
    if (mf > 0.0 && t_left > 0.0) {
        const double rate = B - Jv;
        const double tv = (rate < 0.0) ? mf / (-rate) : std::numeric_limits<double>::infinity();
        const double tau = std::min(tv, t_left);
        sub += Js * tau;
        sput += Jp * tau;
        mf = (tau == tv) ? 0.0 : std::max(0.0, mf + rate * tau);
        t_left -= tau;
        regime = 2;
    }
    for (int phase = 0; phase < 3 && t_left > 0.0; ++phase) {
        const bool has = M > 0.0;
        const double a = has ? Js * f : 0.0, p = has ? Jp * f : 0.0;
        const double u0 = 1.0 + d / ell;
        const double ES = a / u0 + p;
        if (has && ES > 0.0 && B <= ES) {
            regime = 0;
            const double net = ES - B;                 // >= 0
            const double g0 = u0 * net;                // a + (p - B) u0
            if (!(beta > 0.0) || !(g0 > 0.0)) {
                // No lag can form (x_n = 0), or exact equilibrium: constant rates
                const double t_dep = (net > 0.0) ? M / net : std::numeric_limits<double>::infinity();
                const double tau = std::min(t_dep, t_left);
                sub += (a / u0) * tau;
                sput += p * tau;
                M = (tau == t_dep) ? 0.0 : std::max(0.0, M - net * tau);
                if (beta > 0.0) d += beta * net * tau;
                t_left -= tau;
                continue;
            }
            const double q = p - B;
            const double eps = q / g0;
            const double k = ell / (beta * g0);        // t = k [u0 L + M]
            auto t_of = [&](double sv) { double L, Mm; lagLM(eps, sv, L, Mm); return k * (u0 * L + Mm); };
            // Substrate exhausted at s_dep (net loss l s / beta = M).
            const double s_dep = beta * M / ell;
            const double t_dep = t_of(s_dep);
            double s_end;
            double tau;
            if (t_dep <= t_left) {
                s_end = s_dep;
                tau = t_dep;
            } else {
                // Root of t(s) = t_left on (0, s_dep) by Newton iteration kept inside a
                // bisection bracket. t increases with s.
                double lo = 0.0, hi = s_dep;
                if (eps < 0.0) hi = std::min(hi, -1.0 / eps);   // equilibrium, t -> infinity
                const double rate0 = beta * net / ell;          // ds/dt at s = 0
                double sv = std::min(0.5 * (lo + hi), rate0 * t_left);
                for (int it = 0; it < 200; ++it) {
                    const double tv = t_of(sv);
                    if (tv < t_left) lo = sv; else hi = sv;
                    const double dtds = k * (u0 + sv) / (1.0 + eps * sv);
                    double sn = sv - (tv - t_left) / dtds;
                    if (!(sn > lo && sn < hi)) sn = 0.5 * (lo + hi);
                    if (std::abs(sn - sv) <= 1e-15 * std::max(sv, 1e-300) || hi - lo <= 1e-15 * hi) { sv = sn; break; }
                    sv = sn;
                }
                s_end = sv;
                tau = t_left;
            }
            // Sublimated mass over the segment, in two exact forms. The balance is
            // l s / beta - (p - B) tau, since the lag grew by beta times the net loss. The
            // direct form l a / (beta g0) L(s) has a logarithmic singularity at u*. The balance is used
            // unless it loses more than 3 digits to cancellation, and then the facet is far
            // from u*, where the direct form is well conditioned.
            const double grown = ell * s_end / beta, other = (B - p) * tau;
            double sub_seg = grown + other;
            if (!(std::abs(sub_seg) > 1e-3 * std::max(std::abs(grown), std::abs(other)))) {
                double L, Mm;
                lagLM(eps, s_end, L, Mm);
                sub_seg = ell * a / (beta * g0) * L;
            }
            sub += sub_seg;
            sput += p * tau;
            const double loss = sub_seg + p * tau - B * tau;   // booked net loss, >= 0
            M = (tau == t_dep) ? 0.0 : std::max(0.0, M - loss);
            d += ell * s_end;
            t_left -= tau;
            continue;
        }
        if (B < Jv) {
            // Recycling (or no ice and B < Jv): emission = B, split by the frost-free fraction
            const double lam = (Jv - B) / (Jv - ES);
            sub += (lam * (a / u0) + (1.0 - lam) * Js) * t_left;
            sput += (lam * p + (1.0 - lam) * Jp) * t_left;
            regime = (B > 0.0 || ES > 0.0) ? 1 : 3;
            t_left = 0.0;
        } else {
            // Deposition at or above the loss of free frost: the veneer grows
            sub += Js * t_left;
            sput += Jp * t_left;
            mf += (B - Jv) * t_left;
            regime = (B > 0.0) ? 2 : 3;
            t_left = 0.0;
        }
    }
    out.d_end = d;
    out.mf_end = mf;
    out.M_end = M;
    out.sub_int = sub;
    out.sput_int = sput;
    out.regime_end = regime;
    return out;
}

/// Garden-mode audit residual, inventory change + net loss - entrained ice [kg]. Not
/// inlined, so that -ffast-math cannot merge it into the residual of the lag barrier
/// alone in EvolutionStatistics::print() and change that result.
__attribute__((noinline)) inline double gardenAuditResidual(double inv, double inv0, double net, double entrained) {
    return (inv - inv0) + net - entrained;
}

/// End state, emitted masses and final regime from solveGardenFaceStep().
struct GardenFaceStep {
    double d_end = 0.0, mf_end = 0.0, M_end = 0.0;   // lag [m], veneer and box ice [kg m^-2]
    double sub_int = 0.0, sputw_int = 0.0, sputr_int = 0.0;   // sublimated, H2O-ejected and radiolytic mass [kg m^-2]
    double box_gain = 0.0;                                     // gardened veneer frost into the box [kg m^-2]
    int regime_end = 0;   // 0 substrate (lag or absorbing), 1 recycling, 2 veneer, 3 none
    bool absorbing = false;  // ended in the absorbing d = 0 state (Spencer criterion)
};

/**
 * @brief Closed-form step of one facet in the garden mode, deposition B held constant.
 *
 * The garden mode adds the sputter split and micrometeoroid gardening to
 * solveLagFaceStep(). With a = Js f, pw = Jw f, pr = Jr f, u = 1 + d/l and the
 * substrate emission E_S = (a + pw)/u + pr (pw counts with pr when shield is false),
 * the facet is in one of three regimes. Jv = Js + Jw + Jr.
 *
 * Veneer (m_f > 0): emission Jv, dm_f/dt = B - Jv - gv. The gardened frost gv goes
 * into the box ice, and the lag under the veneer does not change. The regime also
 * applies at m_f = 0 when B >= Jv + gv, and the veneer then grows.
 *
 * Substrate (m_f = 0, B <= E_S): dd/dt = beta [(a + pw)/u + pr - B] - v_m, the v_m term
 * only while d > 0, and the box loses E_S - B. This is the closed form of
 * solveLagFaceStep() with a -> a + pw and p -> pr - v_m/beta. d = 0 is absorbing when
 * beta (a + pw + pr - B) <= v_m (the Spencer criterion). The box then loses ice
 * without forming a lag, and its c rises.
 *
 * Recycling (m_f = 0, E_S < B < Jv + gv): the facet is frost-free a fraction
 * lambda = (Jv + gv - B)/(Jv + gv - E_S) of the time (Filippov sliding mode), with
 * emission lambda E_S + (1 - lambda) Jv. The box gains (1 - lambda) gv, and the lag is
 * gardened at lambda v_m. lambda is held at its value at the start of the segment,
 * since under the super-step bound the lag moves by less than 10% of l + d per step.
 * Mass is conserved for any lambda.
 *
 * The caller moves (1 - phi)(d_end - d0) of non-ice volume from the box to the lag
 * (a negative amount when the lag is gardened back). This holds c fixed while d > 0
 * and leaves the freed non-ice grains in the box while d = 0.
 *
 * @param Js     Pure-ice sublimation flux [kg m^-2 s^-1]
 * @param Jw     Pure-ice H2O ejection by sputtering [kg m^-2 s^-1]
 * @param Jr     Pure-ice radiolytic O2 + H2 loss, 36/32 of the O2 mass [kg m^-2 s^-1]
 * @param B      Deposition flux [kg m^-2 s^-1]
 * @param d0     Lag thickness at the start [m]
 * @param mf0    Frost veneer at the start [kg m^-2]
 * @param M0     Box ice at the start [kg m^-2]
 * @param f      Exposed ice area fraction of the box
 * @param beta   Lag growth per net ice loss at the current box composition [m^3 kg^-1]
 * @param ell    Barrier length l [m]
 * @param vm     Gardening rate v_m [m s^-1]
 * @param gv     Veneer gardening rate rho_ice (1 - phi_lag) v_m [kg m^-2 s^-1]
 * @param dt     Step length [s]
 * @param shield True if the lag slows the H2O ejection as it slows sublimation
 * @return End state, emitted masses by kind, the box gain and the final regime.
 * @note Throws std::logic_error after 16 regime changes in one step.
 */
inline GardenFaceStep solveGardenFaceStep(double Js, double Jw, double Jr, double B, double d0, double mf0,
                                          double M0, double f, double beta, double ell, double vm, double gv,
                                          double dt, bool shield = true) {
    GardenFaceStep out;
    double d = std::max(0.0, d0), mf = std::max(0.0, mf0), M = std::max(0.0, M0), t_left = std::max(0.0, dt);
    const double Jv = Js + Jw + Jr, Vt = Jv + gv;
    const double inf = std::numeric_limits<double>::infinity();
    // Set when a recycling segment ends where E_S = B. The next segment is then the
    // substrate regime with L = 0, so that rounding cannot send it back to recycling.
    bool force_S = false;
    // Once the box runs dry within a step it stays dry for the rest of the step, and
    // frost gardened into it meanwhile waits for the next step. Otherwise the step would
    // alternate between sublimating each small amount of gardened frost and recycling.
    bool dry = false;
    for (int phase = 0; phase < 16 && t_left > 0.0; ++phase) {
        if (mf > 0.0) {
            const double rate = B - Vt;
            const double tv = (rate < 0.0) ? mf / (-rate) : inf;
            const double tau = std::min(tv, t_left);
            out.sub_int += Js * tau; out.sputw_int += Jw * tau; out.sputr_int += Jr * tau;
            out.box_gain += gv * tau; M += gv * tau;
            mf = (tau == tv) ? 0.0 : std::max(0.0, mf + rate * tau);
            t_left -= tau;
            out.regime_end = 2;
            continue;
        }
        const bool has = !dry && M > 0.0;
        const double a = has ? Js * f : 0.0, pw_all = has ? Jw * f : 0.0;
        // H2O ejection: barriered when shielded, else with the radiolytic part.
        const double pw = shield ? pw_all : 0.0, pwu = shield ? 0.0 : pw_all;
        const double pr_rad = has ? Jr * f : 0.0;   // the radiolytic part alone (output split)
        const double pr = pr_rad + pwu;
        const double ap = a + pw;
        const double u0 = 1.0 + d / ell;
        const double ES = ap / u0 + pr;
        const double L = force_S ? std::max(0.0, ES - B) : ES - B;
        const bool into_S = force_S;
        force_S = false;
        if (has && ES > 0.0 && (L >= 0.0 || into_S)) {
            out.regime_end = 0;
            out.absorbing = false;
            // Spencer criterion: at d = 0 a lag forms only if beta L exceeds the gardening rate.
            const double dd0 = beta * L - vm;
            if (!(beta > 0.0) || (d <= 0.0 && dd0 <= 0.0) || dd0 == 0.0) {
                // Constant rates: no lag can form (beta = 0: pure ice), the Spencer-absorbing
                // d = 0 state, or an exact balance. With beta = 0 a lag left over is gardened.
                const double t_dep = (L > 0.0) ? M / L : inf;
                const double t_zero = (d > 0.0 && !(beta > 0.0) && vm > 0.0) ? d / vm : inf;
                const double tau = std::min(t_left, std::min(t_dep, t_zero));
                out.sub_int += (a / u0) * tau; out.sputw_int += (pw / u0 + pwu) * tau; out.sputr_int += pr_rad * tau;
                M = (tau == t_dep) ? 0.0 : std::max(0.0, M - L * tau);
                if (tau == t_dep) dry = true;
                if (d > 0.0 && !(beta > 0.0)) d = (tau == t_zero) ? 0.0 : std::max(0.0, d - vm * tau);
                out.absorbing = (d <= 0.0 && beta > 0.0);
                t_left -= tau;
                continue;
            }
            const double q = pr - B - vm / beta;
            const double g0 = ap + q * u0;
            const double eps = q / g0;
            const double k = ell / (beta * g0);
            auto t_of = [&](double sv) { double Ll, Mm; lagLM(eps, sv, Ll, Mm); return k * (u0 * Ll + Mm); };
            // Bracket of reachable s: growth toward u* (eps < 0), shrink toward d = 0 or u* > 1.
            double s_lim;           // the attractor or the d = 0 boundary
            double t_zero = inf;    // time to reach d = 0 (shrinking only)
            if (g0 > 0.0) {
                s_lim = (eps < 0.0) ? -1.0 / eps : inf;
            } else {
                const double s_star = -1.0 / eps;           // eps > 0 when shrinking
                const double s_zero = 1.0 - u0;
                if (s_star > s_zero) s_lim = s_star;         // u* > 1: approached, never d = 0
                else { s_lim = s_zero; t_zero = t_of(s_zero); }
            }
            auto s_at = [&](double tt) {
                // Root of t(s) = tt between 0 and s_lim by bisection. t is monotone in |s|.
                double lo = 0.0, hi = std::isfinite(s_lim) ? s_lim : (beta * std::max(L, 0.0) / ell + 1.0) * tt;
                if (!std::isfinite(s_lim)) { while (t_of(hi) < tt) hi *= 2.0; }
                for (int it = 0; it < 200; ++it) {
                    const double m = 0.5 * (lo + hi);
                    if (t_of(m) < tt) lo = m; else hi = m;
                    if (std::abs(hi - lo) <= 1e-15 * std::max(std::abs(hi), 1e-300)) break;
                }
                return 0.5 * (lo + hi);
            };
            double tau = std::min(t_left, t_zero);
            double s_end = (tau == t_zero) ? 1.0 - u0 : s_at(tau);
            // Ice lost over tau is (l s + v_m tau)/beta. The box may run out first.
            auto lost = [&](double sv, double tt) { return (ell * sv + vm * tt) / beta; };
            bool depleted = false;
            if (lost(s_end, tau) >= M) {
                double lo = 0.0, hi = tau;
                for (int it = 0; it < 100; ++it) {
                    const double m = 0.5 * (lo + hi);
                    if (lost(s_at(m), m) < M) lo = m; else hi = m;
                }
                tau = hi; s_end = s_at(tau); depleted = true;
            }
            // Barriered emission int (a + pw)/u dt: balance or direct form (conditioning).
            const double grown = lost(s_end, tau), other = (B - pr) * tau;
            double I = grown + other;
            if (!(std::abs(I) > 1e-3 * std::max(std::abs(grown), std::abs(other)))) {
                double Ll, Mm;
                lagLM(eps, s_end, Ll, Mm);
                I = ell * ap / (beta * g0) * Ll;
            }
            I = std::max(0.0, I);
            out.sub_int += (ap > 0.0 ? a / ap : 0.0) * I;
            out.sputw_int += (ap > 0.0 ? pw / ap : 0.0) * I + pwu * tau;
            out.sputr_int += pr_rad * tau;
            const double loss = I + pr * tau - B * tau;
            M = depleted ? 0.0 : std::max(0.0, M - loss);
            if (depleted) dry = true;
            d = (tau == t_zero) ? 0.0 : std::max(0.0, d + ell * s_end);
            t_left -= tau;
            continue;
        }
        if (B < Vt) {
            // Recycling: emission split by the frost-free fraction lambda. The lag is
            // gardened at lambda v_m, and the segment ends where E_S reaches B (d = dc),
            // which hands over to the substrate regime.
            const double lam = (Vt - B) / (Vt - ES);
            double tau = t_left, d_next = d;
            if (d > 0.0 && vm > 0.0 && lam > 0.0) {
                const double er = lam * vm;
                double t_ev = d / er, d_ev = 0.0;
                bool crosses = false;
                if (has && ap > 0.0 && B > pr) {
                    const double dc = ell * (ap / (B - pr) - 1.0);   // E_S(dc) = B
                    if (dc > 0.0 && dc < d) {
                        if (dc >= d * (1.0 - 1e-12)) { force_S = true; continue; }   // already there
                        t_ev = (d - dc) / er; d_ev = dc; crosses = true;
                    }
                }
                if (t_ev < t_left) { tau = t_ev; d_next = d_ev; force_S = crosses; }
                else d_next = std::max(0.0, d - er * tau);
            }
            out.sub_int += (lam * a / u0 + (1.0 - lam) * Js) * tau;
            out.sputw_int += (lam * (pw / u0 + pwu) + (1.0 - lam) * Jw) * tau;
            out.sputr_int += (lam * pr_rad + (1.0 - lam) * Jr) * tau;
            const double g = (1.0 - lam) * gv * tau;
            out.box_gain += g; M += g;
            d = d_next;
            out.regime_end = (B > 0.0 || ES > 0.0) ? 1 : 3;
            t_left -= tau;
            continue;
        }
        // Deposition at or above Jv + gv: the veneer grows
        out.sub_int += Js * t_left; out.sputw_int += Jw * t_left; out.sputr_int += Jr * t_left;
        mf += (B - Vt) * t_left;
        out.box_gain += gv * t_left; M += gv * t_left;
        out.regime_end = (B > 0.0) ? 2 : 3;
        t_left = 0.0;
    }
    if (t_left > 0.0) {
        std::ostringstream m;
        m << std::scientific << std::setprecision(17) << "solveGardenFaceStep: too many regime changes in one step"
          << " (Js " << Js << ", Jw " << Jw << ", Jr " << Jr << ", B " << B << ", d0 " << d0 << ", mf0 " << mf0
          << ", M0 " << M0 << ", f " << f << ", beta " << beta << ", l " << ell << ", vm " << vm << ", gv " << gv
          << ", dt " << dt << ", shield " << shield << "; left " << t_left << " s at d " << d << ", mf " << mf
          << ", M " << M << ")";
        throw std::logic_error(m.str());
    }
    out.d_end = d; out.mf_end = mf; out.M_end = M;
    return out;
}

/**
 * @brief Garden-mode step of one facet over dt in nsub substeps.
 *
 * Each substep is one solveGardenFaceStep() call. Between substeps the entrainment of
 * the growing box, (1 - c0) rho_ice dh of ice and c0 dh of non-ice volume, is added
 * and the box composition (c, f, beta) is recomputed, so a facet whose box turns over
 * within the step follows its own time scale (MultiTimescaleConfig::garden_subcycle_kappa).
 * The emitted masses are summed. Unlike a single solveGardenFaceStep() call, whose
 * caller adds the entrainment, N_end and M_end include it.
 *
 * @param m     Ice layer model (lag and gardening parameters)
 * @param Js, Jw, Jr, B, d0, mf0, M0 As in solveGardenFaceStep()
 * @param N0    Box non-ice volume at the start [m^3 m^-2]
 * @param f0    Exposed ice area fraction of the box at the start
 * @param beta0 Lag growth per net ice loss at the start [m^3 kg^-1]
 * @param c0    Composition of the entrained column (c at t = 0)
 * @param t0    Model time at the start, which sets the box depth [s]
 * @param dt    Step length [s]
 * @param nsub  Number of substeps, at least 1
 * @param N_end Box non-ice volume at the end [m^3 m^-2] (output)
 * @param M_end Box ice at the end [kg m^-2] (output)
 * @return Summed emitted masses and the end state.
 */
inline GardenFaceStep solveGardenFaceSubcycled(const IceLayerModel& m, double Js, double Jw, double Jr, double B,
                                               double d0, double mf0, double M0, double N0, double f0, double beta0,
                                               double c0, double t0, double dt, int nsub,
                                               double& N_end, double& M_end) {
    const auto& lc = m.getLagConfig();
    const double phi = lc.lag_porosity, rho = layer_constants::ICE_DENSITY, ell = m.getLagBarrierLength();
    const double vm = lc.gardening ? lc.gardening_rate : 0.0;
    const double gv = lc.gardening ? rho * (1.0 - lc.lag_porosity) * lc.gardening_rate : 0.0;
    double d = d0, mf = mf0, M = M0, N = N0, f = f0, beta = beta0, t = t0;
    const int n = std::max(1, nsub);
    const double h = dt / n;
    GardenFaceStep out;
    for (int k = 0; k < n; ++k) {
        const GardenFaceStep s = solveGardenFaceStep(Js, Jw, Jr, B, d, mf, M, f, beta, ell, vm, gv, h, lc.sputter_shield);
        out.sub_int += s.sub_int; out.sputw_int += s.sputw_int; out.sputr_int += s.sputr_int;
        out.box_gain += s.box_gain;
        out.regime_end = s.regime_end; out.absorbing = s.absorbing;
        const double dh = lc.gardening ? lc.gardenBoxDepth(t + h) - lc.gardenBoxDepth(t) : 0.0;
        N = std::max(0.0, N - (1.0 - phi) * (s.d_end - d)) + c0 * dh;
        M = s.M_end + (1.0 - c0) * rho * dh;
        d = s.d_end; mf = s.mf_end; t += h;
        double c;
        m.boxCompositionOf(N, M, c, f, beta);
    }
    out.d_end = d; out.mf_end = mf; out.M_end = M;
    N_end = N; M_end = M;
    return out;
}

/**
 * @brief Number of substeps a frost-free facet with box ice M needs over dt.
 *
 * Subcycling applies only where the single call depends on the step length: the box
 * gardening entrains more than kappa M of ice within the step (S dt > kappa M, with S
 * the entrainment rate), which the single call adds after the step while the loss runs
 * through it. Such a facet gets substeps of at most kappa times its turnover time
 * M / max(|E_S - B|, S). A facet that only drains within the step keeps the single
 * call, whose closed form handles the depletion with the exposed fraction held over
 * the step.
 *
 * @param kappa  Largest entrained fraction of the box ice per substep (0 = off)
 * @param cap    Largest number of substeps
 * @param M      Box ice [kg m^-2]
 * @param mf     Frost veneer [kg m^-2]. A facet with a veneer is not subcycled.
 * @param ES     Substrate emission [kg m^-2 s^-1]
 * @param B      Deposition [kg m^-2 s^-1]
 * @param S      Entrainment rate of ice [kg m^-2 s^-1]
 * @param dt     Step length [s]
 * @param capped Set to true when the cap limits the count (optional)
 * @return Number of substeps, 1 for the single call.
 */
inline int gardenSubcycleSubsteps(double kappa, int cap, double M, double mf, double ES, double B, double S,
                                  double dt, bool* capped = nullptr) {
    if (capped) *capped = false;
    if (!(kappa > 0.0) || !(dt > 0.0) || !(M > 0.0) || mf > 0.0) return 1;
    if (!(S * dt > kappa * M)) return 1;
    const double rate = std::max(std::abs(ES - B), S);
    if (!(rate > 0.0)) return 1;
    const double n = std::ceil(dt * rate / (kappa * M));
    if (!(n > 1.0)) return 1;
    const double c = static_cast<double>(std::max(1, cap));
    if (capped) *capped = n > c;   // the substeps are then longer than kappa tau
    return static_cast<int>(std::min<double>(n, c));
}

/**
 * @brief Garden mode: availabilities at the first instant of solveGardenFaceStep().
 *
 * Each availability is the current emission divided by its pure-ice potential: as for
 * sublimation, apw and apr for the H2O-ejection and radiolytic parts, and ap for the
 * gross sputter, w apw + (1 - w) apr with w the H2O share of the gross potential.
 * Without a deposition value (have_B false) the recycling regime cannot be identified
 * and the substrate rule is used (veneer: 1, no box ice: 0, else f/(1 + d/l) for
 * shielded parts and f for the others).
 *
 * @param Js, B, ell, gv, shield As in solveGardenFaceStep()
 * @param Jp      Pure-ice gross sputter potential [kg m^-2 s^-1]
 * @param w       H2O-ejection share of the gross sputter potential
 * @param have_B  True once a deposition value is known
 * @param d, mf, M, f Current lag [m], veneer [kg m^-2], box ice [kg m^-2] and exposed ice fraction
 * @param as, apw, apr, ap Output availabilities: sublimation, H2O ejection, radiolytic, gross sputter
 */
inline void gardenInstantAvailability(double Js, double Jp, double w, double B, bool have_B, double d,
                                      double mf, double M, double f, double ell, double gv, bool shield,
                                      double& as, double& apw, double& apr, double& ap) {
    if (mf > 0.0) { as = apw = apr = ap = 1.0; return; }
    const bool has = M > 0.0;
    const double fb = has ? ((d > 0.0) ? f / (1.0 + d / ell) : f) : 0.0;
    const double fu = has ? f : 0.0;
    double fs = fb, fw = shield ? fb : fu, fr = fu;
    auto gross = [&](double x, double y) { return (x == y) ? x : w * x + (1.0 - w) * y; };
    as = fs; apw = fw; apr = fr; ap = gross(fw, fr);
    if (!have_B) return;
    const double ES = Js * fs + Jp * ap, Vt = Js + Jp + gv;
    if (has && ES > 0.0 && B <= ES) return;
    if (B < Vt) {
        const double lam = (Vt - B) / (Vt - ES);
        as = lam * fs + (1.0 - lam); apw = lam * fw + (1.0 - lam); apr = lam * fr + (1.0 - lam);
        ap = gross(apw, apr);
        return;
    }
    as = apw = apr = ap = (B > 0.0) ? 1.0 : 0.0;
}

/**
 * @brief Lag barrier: availabilities at the first instant of solveLagFaceStep().
 *
 * as and ap are the current sublimation and sputter emission divided by their pure-ice
 * potentials. Without a deposition value (have_B false, before the first step) the
 * recycling regime cannot be identified and the substrate rule is used (veneer: 1, 1,
 * no substrate ice: 0, 0, else f/(1 + d/l), f), which equals
 * IceLayerModel::getSublimationAvailability() and getSputterAvailability().
 *
 * @param Js, Jp  Pure-ice sublimation and gross sputter potentials [kg m^-2 s^-1]
 * @param B       Deposition [kg m^-2 s^-1]
 * @param have_B  True once a deposition value is known
 * @param d, mf, M, f Current lag [m], veneer [kg m^-2], substrate ice [kg m^-2] and exposed ice fraction
 * @param ell     Barrier length l [m]
 * @param as, ap  Output sublimation and sputter availabilities
 */
inline void lagInstantAvailability(double Js, double Jp, double B, bool have_B, double d, double mf,
                                   double M, double f, double ell, double& as, double& ap) {
    if (mf > 0.0) { as = ap = 1.0; return; }
    const bool has = M > 0.0;
    const double fs = has ? ((d > 0.0) ? f / (1.0 + d / ell) : f) : 0.0;
    const double fp = has ? f : 0.0;
    if (!have_B) { as = fs; ap = fp; return; }
    const double ES = Js * fs + Jp * fp, Jv = Js + Jp;
    if (has && ES > 0.0 && B <= ES) { as = fs; ap = fp; return; }
    if (B < Jv) {
        const double lam = (Jv - B) / (Jv - ES);
        as = lam * fs + (1.0 - lam);
        ap = lam * fp + (1.0 - lam);
        return;
    }
    as = ap = (B > 0.0) ? 1.0 : 0.0;
}

/// Settings of the multi-timescale evolution.
struct MultiTimescaleConfig {
    // Diurnal cycles per epoch
    int cycles_per_epoch = timescale_constants::DEFAULT_CYCLES_PER_EPOCH;

    // Number of epochs, about 970 yr with the default cycles_per_epoch
    int num_epochs = 1000;

    // Epochs between VTU exports (0 = final only)
    int export_interval = 100;

    bool show_progress = true;

    // Convergence when the largest change of c in a step is below this
    double convergence_threshold = timescale_constants::CONVERGENCE_THRESHOLD;

    // Flux-balance threshold: convergence also when
    // |sublimation + sputtering - deposition| / (sublimation + sputtering) is below it
    // and the largest change of c is below 1e-4 (see evolveEpoch())
    double flux_convergence_threshold = timescale_constants::FLUX_CONVERGENCE_THRESHOLD;

    // true: deposition over a step follows the emission of that step
    // (MultiTimescaleEvolution::evolveEpoch()). false: deposition is held at its
    // start-of-step value while the sources follow the ice availability, and the linear
    // mode uses the trapezoid mean of the availability. That mode does not conserve mass
    // over a step, and it cannot be combined with the lag barrier.
    bool superstep_consistent_deposition = true;

    // Upper bound on one super-step in epochs (0 = none), for step-size refinement
    // checks. Otherwise computeSafeEpochCount() sets the step.
    int max_superstep_epochs = 0;

    // Garden-step subcycling. A frost-free facet whose box gardening entrains more than
    // kappa of its box ice within the step is integrated in substeps of at most kappa
    // times its turnover time M / max(|E_S - B|, entrainment rate), with the entrainment
    // and the box composition (c, f, beta) updated between substeps. Without it the
    // equilibrium of such a facet depends on the super-step length, since the single
    // call adds the entrainment after the step while the loss runs through it.
    // 0 = off (single call). cap is the largest number of substeps.
    double garden_subcycle_kappa = 0.1;
    int garden_subcycle_cap = 1024;

    MultiTimescaleConfig() = default;

    /// Simulated time num_epochs x cycles_per_epoch x the Europa day [yr].
    double totalTimeYears() const {
        double epoch_duration = cycles_per_epoch * timescale_constants::EUROPA_DIURNAL_PERIOD;
        return num_epochs * epoch_duration / timescale_constants::SECONDS_PER_YEAR;
    }

    /// Print the settings to standard output.
    void print() const {
        std::cout << "\n=== Multi-Timescale Evolution Configuration ===" << std::endl;
        std::cout << "  Cycles per epoch: " << cycles_per_epoch << std::endl;
        std::cout << "  Number of epochs: " << num_epochs << std::endl;
        std::cout << "  Total simulation time: " << std::scientific << std::setprecision(2)
                  << totalTimeYears() << " years" << std::endl;
        std::cout << "  Export interval: " << export_interval << " epochs" << std::endl;
        std::cout << "  Convergence threshold: " << convergence_threshold << std::endl;
        std::cout << "  Flux convergence threshold: " << (flux_convergence_threshold * 100.0) << "%" << std::endl;
        std::cout << "  Step deposition: "
                  << (superstep_consistent_deposition
                      ? "consistent with the step's emission"
                      : "LEGACY start-of-step value (not applied; not mass-conserving)")
                  << std::endl;
        if (max_superstep_epochs > 0) {
            std::cout << "  Max super-step: " << max_superstep_epochs << " epochs" << std::endl;
        }
        std::cout << std::fixed;
    }
};

/**
 * @brief Diurnal means of the per-facet fluxes and the cached pure-ice potentials.
 *
 * The means are accumulated over one diurnal cycle. The cached potentials, with the
 * current availabilities and deposition scales, drive the slow evolution between full
 * diurnal computations.
 */
struct DiurnalAverages {
    // Diurnal means per facet, scaled by the availability
    std::vector<double> avg_sublimation_flux;   // emission [kg m^-2 s^-1]
    std::vector<double> avg_deposition_flux;    // deposition [kg m^-2 s^-1]
    std::vector<double> avg_sputtering_flux;    // sputtering [kg m^-2 s^-1]
    std::vector<double> avg_net_flux;           // deposition - emission - sputtering [kg m^-2 s^-1]
    std::vector<double> avg_escape_flux;        // escape [kg m^-2 s^-1]
    std::vector<double> avg_temperature;        // temperature [K]

    // Diurnal mean of the crystallization rate, <k_cryst(T(t))> [s^-1]. k_cryst is
    // exponential in T, so k_cryst(<T>) would differ from it by orders of magnitude
    // near the crystallization temperature (about 125 K) (Jensen's inequality). Filled
    // only when the crystallization model is active, zero otherwise.
    std::vector<double> avg_crystallization_rate;

    // Emission-weighted temperature T_w,i = sum_t Phi_i(t) T_i(t) / sum_t Phi_i(t) [K],
    // the temperature the transport uses. The ballistic hop length scales with the
    // temperature of the launched molecules (d_char = 2 k T / (m g)), and sublimation is
    // exponential in T, so the launch temperature lies well above the diurnal mean.
    // Facets with no emission over the cycle launch nothing. They take the diurnal mean
    // and are counted in emission_weighted_fallback_count.
    std::vector<double> emission_weighted_temperature;
    std::vector<double> emission_weight_sum;        // accumulator sum_t Phi_i(t)
    size_t emission_weighted_fallback_count = 0;

    // Pure-ice potential fluxes at cache time, not scaled by the availability.
    // evolveEpoch() multiplies them by the availability over the step.
    std::vector<double> base_sublimation_flux;  // sublimation [kg m^-2 s^-1]
    std::vector<double> base_sputtering_flux;   // sputtering [kg m^-2 s^-1]
    std::vector<double> base_deposition_flux;   // deposition at cache time [kg m^-2 s^-1]

    // Availability of each facet at cache time
    std::vector<double> cached_ice_availability;

    // Diurnal extremes [K]
    std::vector<double> max_temperature;
    std::vector<double> min_temperature;

    bool cache_valid = false;
    int cache_epoch = -1;

    // Area-weighted emission at cache time, the source of base_deposition_flux [kg s^-1]
    double total_base_emission = 0.0;

    // Sputter accounting (MultiTimescaleEvolution::setSputterPartition()). When
    // sputter_transport is set, avg_sputtering_flux and base_sputtering_flux are the
    // gross sputter removal, the share sputter_transport_share of it (the non-escaping
    // H2O) enters the ballistic transport, and deposition is kept in two parts, each
    // scaled by the ratio of its own source (sublimation or sputter) to its value at
    // cache time. When it is clear (sputtering off, or --sputter-legacy-escape-only),
    // one scale follows sublimation + sputtering.
    bool sputter_transport = false;
    double sputter_transport_share = 0.0;   // share of the gross: non-escaping H2O, transported
    double sputter_escape_share = 0.0;      // share of the gross: escaping, all products
    double sputter_reservoir_share = 0.0;   // share of the gross: non-escaping O2 + H2
    std::vector<double> avg_deposition_sublimation_flux;  // deposition from sublimation [kg m^-2 s^-1]
    std::vector<double> avg_deposition_sputter_flux;      // deposition from sputtered H2O [kg m^-2 s^-1]
    std::vector<double> base_deposition_sublimation_flux;
    std::vector<double> base_deposition_sputter_flux;
    double total_base_sublimation = 0.0;  // sublimation source at cache time [kg s^-1]
    double total_base_sputter = 0.0;      // gross sputter removal at cache time [kg s^-1]

    // Per-facet fate fractions of the gross sputter flux (diurnal means), set when the
    // composition varies with temperature (the current sputter parameter set has a
    // temperature-dependent tau(T) on the radiolytic part). Empty means the global
    // shares above apply.
    std::vector<double> sputter_face_transport_frac;
    std::vector<double> sputter_face_escape_frac;
    std::vector<double> sputter_face_reservoir_frac;
    double total_base_sputter_transport = 0.0;  // sputter transport source at cache time [kg s^-1]
    /// True when per-facet sputter fractions are set.
    bool perFaceSputter() const { return !sputter_face_transport_frac.empty(); }
    /// Transported share of the gross sputter flux of facet i.
    double sputterTransportFrac(size_t i) const {
        return perFaceSputter() ? sputter_face_transport_frac[i] : sputter_transport_share;
    }
    /// Escaping share of the gross sputter flux of facet i.
    double sputterEscapeFrac(size_t i) const {
        return perFaceSputter() ? sputter_face_escape_frac[i] : sputter_escape_share;
    }
    /// Reservoir (non-escaping O2 + H2) share of the gross sputter flux of facet i.
    double sputterReservoirFrac(size_t i) const {
        return perFaceSputter() ? sputter_face_reservoir_frac[i] : sputter_reservoir_share;
    }

    // Deposition scales. Deposition is the base deposition times a global scale per
    // source group: one group (the total emission) without sputter transport, and
    // sublimation and sputter with it. These are the start-of-step values, set to 1 by
    // cacheBaseFluxesUnscaled() and updated by applyScaledFluxes(). Over a step
    // evolveEpoch() uses the scales consistent with the step's emission instead. The
    // base deposition totals (area-weighted, summed in facet order) give the retention of
    // each group, deposited / emitted at cache time (sublimation: 1 minus the Jeans and
    // unscattered fractions, sputter: the non-escaping H2O share).
    double deposition_scale_total = 1.0;
    double deposition_scale_sub = 1.0;
    double deposition_scale_sput = 1.0;
    double total_base_deposition = 0.0;      // [kg s^-1]
    double total_base_deposition_sub = 0.0;  // [kg s^-1]
    double total_base_deposition_sput = 0.0; // [kg s^-1]

    /// Size the per-facet fields to num_faces.
    explicit DiurnalAverages(size_t num_faces) {
        avg_sublimation_flux.resize(num_faces, 0.0);
        avg_deposition_flux.resize(num_faces, 0.0);
        avg_sputtering_flux.resize(num_faces, 0.0);
        avg_net_flux.resize(num_faces, 0.0);
        avg_escape_flux.resize(num_faces, 0.0);
        avg_temperature.resize(num_faces, 0.0);
        avg_crystallization_rate.resize(num_faces, 0.0);
        emission_weighted_temperature.resize(num_faces, 0.0);
        emission_weight_sum.resize(num_faces, 0.0);

        base_sublimation_flux.resize(num_faces, 0.0);
        base_sputtering_flux.resize(num_faces, 0.0);
        base_deposition_flux.resize(num_faces, 0.0);

        cached_ice_availability.resize(num_faces, 1.0);

        avg_deposition_sublimation_flux.resize(num_faces, 0.0);
        avg_deposition_sputter_flux.resize(num_faces, 0.0);
        base_deposition_sublimation_flux.resize(num_faces, 0.0);
        base_deposition_sputter_flux.resize(num_faces, 0.0);

        max_temperature.resize(num_faces, 0.0);
        min_temperature.resize(num_faces, 1000.0);
    }

    /// Zero the diurnal accumulators. The cached potentials and availabilities persist.
    void reset() {
        std::fill(avg_sublimation_flux.begin(), avg_sublimation_flux.end(), 0.0);
        std::fill(avg_deposition_flux.begin(), avg_deposition_flux.end(), 0.0);
        std::fill(avg_sputtering_flux.begin(), avg_sputtering_flux.end(), 0.0);
        std::fill(avg_net_flux.begin(), avg_net_flux.end(), 0.0);
        std::fill(avg_escape_flux.begin(), avg_escape_flux.end(), 0.0);
        std::fill(avg_temperature.begin(), avg_temperature.end(), 0.0);
        std::fill(avg_crystallization_rate.begin(), avg_crystallization_rate.end(), 0.0);
        std::fill(emission_weighted_temperature.begin(), emission_weighted_temperature.end(), 0.0);
        std::fill(emission_weight_sum.begin(), emission_weight_sum.end(), 0.0);
        emission_weighted_fallback_count = 0;
        std::fill(max_temperature.begin(), max_temperature.end(), 0.0);
        std::fill(min_temperature.begin(), min_temperature.end(), 1000.0);
        // base_* and cached_* persist across epochs
    }

    /// Divide the accumulated sums by the number of timesteps and form the
    /// emission-weighted temperature.
    void finalize(int num_timesteps) {
        double inv_n = 1.0 / static_cast<double>(num_timesteps);
        for (size_t i = 0; i < avg_sublimation_flux.size(); ++i) {
            avg_sublimation_flux[i] *= inv_n;
            avg_deposition_flux[i] *= inv_n;
            avg_sputtering_flux[i] *= inv_n;
            avg_net_flux[i] *= inv_n;
            avg_escape_flux[i] *= inv_n;
            avg_temperature[i] *= inv_n;
            avg_crystallization_rate[i] *= inv_n;
        }
        // Emission-weighted temperature, a ratio of sums, needs no 1/n
        size_t fallback = 0;
        for (size_t i = 0; i < emission_weighted_temperature.size(); ++i) {
            if (emission_weight_sum[i] > 0.0) {
                emission_weighted_temperature[i] /= emission_weight_sum[i];
            } else {
                emission_weighted_temperature[i] = avg_temperature[i];
                ++fallback;
            }
        }
        emission_weighted_fallback_count = fallback;
    }

    /**
     * @brief Cache the pure-ice potential fluxes and the deposition they produced.
     *
     * On entry the avg_* fields are already scaled by the per-facet availability, and
     * avg_deposition_flux comes from that scaled emission. The pure-ice potentials are
     * stored as base_* with no availability floor, so a facet with no ice now resumes
     * sublimating once deposition gives it ice. total_base_emission is the emission
     * that produced base_deposition_flux, so the deposition scale is 1 at cache time.
     * The pure-ice potentials must not be divided by the availability, since they are
     * not scaled by it.
     *
     * @param unscaled_sublimation Pure-ice sublimation per facet [kg m^-2 s^-1]
     * @param unscaled_sputtering  Pure-ice sputtering per facet [kg m^-2 s^-1], may be empty
     * @param ice_availability     Availability per facet at cache time
     * @param face_areas           Facet areas [m^2]
     */
    void cacheBaseFluxesUnscaled(const std::vector<double>& unscaled_sublimation,
                                 const std::vector<double>& unscaled_sputtering,
                                 const std::vector<double>& ice_availability,
                                 const std::vector<double>& face_areas) {
        total_base_emission = 0.0;
        total_base_sublimation = 0.0;
        total_base_sputter = 0.0;
        for (size_t i = 0; i < avg_sublimation_flux.size(); ++i) {
            base_sublimation_flux[i] = unscaled_sublimation[i];
            base_sputtering_flux[i] = unscaled_sputtering.empty() ? 0.0 : unscaled_sputtering[i];
            base_deposition_flux[i] = avg_deposition_flux[i];
            total_base_emission += (base_sublimation_flux[i] + base_sputtering_flux[i])
                                   * ice_availability[i] * face_areas[i];
            cached_ice_availability[i] = ice_availability[i];
            if (sputter_transport) {
                base_deposition_sublimation_flux[i] = avg_deposition_sublimation_flux[i];
                base_deposition_sputter_flux[i] = avg_deposition_sputter_flux[i];
                total_base_sublimation += base_sublimation_flux[i] * ice_availability[i] * face_areas[i];
                total_base_sputter += base_sputtering_flux[i] * ice_availability[i] * face_areas[i];
            }
        }
        total_base_sputter_transport = 0.0;
        if (sputter_transport && perFaceSputter()) {
            for (size_t i = 0; i < avg_sublimation_flux.size(); ++i) {
                total_base_sputter_transport += base_sputtering_flux[i] * sputter_face_transport_frac[i]
                                                * ice_availability[i] * face_areas[i];
            }
        }
        deposition_scale_total = deposition_scale_sub = deposition_scale_sput = 1.0;
        total_base_deposition = total_base_deposition_sub = total_base_deposition_sput = 0.0;
        for (size_t i = 0; i < avg_sublimation_flux.size(); ++i) {
            total_base_deposition += base_deposition_flux[i] * face_areas[i];
            total_base_deposition_sub += base_deposition_sublimation_flux[i] * face_areas[i];
            total_base_deposition_sput += base_deposition_sputter_flux[i] * face_areas[i];
        }
        cache_valid = true;
    }

    /**
     * @brief Scale the cached potentials by the current availability and the deposition by the emission.
     *
     * Sets the avg_* fields for diagnostics and export, and the start-of-step
     * deposition scales. evolveEpoch() advances the state from base_* and its own
     * deposition solve.
     *
     * @param ice_availability Availability per facet
     * @param face_areas       Facet areas [m^2]
     */
    void applyScaledFluxes(const std::vector<double>& ice_availability,
                           const std::vector<double>& face_areas) {
        size_t n = avg_sublimation_flux.size();

        if (sputter_transport) {
            // Each deposition part follows the source that produced it. A single
            // (sublimation + sputtering) ratio lets deposition exceed sublimation when the
            // two sources lose availability at different rates (sublimation is equatorial,
            // sputtering trailing). The sums run in facet order, since an OpenMP reduction
            // would make the deposition scale, and so every facet's state, vary by an ulp
            // with the thread count.
            #pragma omp parallel for
            for (size_t i = 0; i < n; ++i) {
                avg_sublimation_flux[i] = base_sublimation_flux[i] * ice_availability[i];
                avg_sputtering_flux[i] = base_sputtering_flux[i] * ice_availability[i];
            }
            double s_now = 0.0, p_now = 0.0;
            for (size_t i = 0; i < n; ++i) {
                s_now += avg_sublimation_flux[i] * face_areas[i];
                p_now += avg_sputtering_flux[i] * face_areas[i];
            }
            const double scale_s = (total_base_sublimation > 1e-30) ? s_now / total_base_sublimation : 1.0;
            double scale_p = (total_base_sputter > 1e-30) ? p_now / total_base_sputter : 1.0;
            if (perFaceSputter()) {
                // The sputter deposition follows its own source, the per-facet transported share
                double c_now = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    c_now += avg_sputtering_flux[i] * sputter_face_transport_frac[i] * face_areas[i];
                }
                scale_p = (total_base_sputter_transport > 1e-30) ? c_now / total_base_sputter_transport : 1.0;
            }
            deposition_scale_sub = scale_s;
            deposition_scale_sput = scale_p;
            #pragma omp parallel for
            for (size_t i = 0; i < n; ++i) {
                avg_deposition_sublimation_flux[i] = base_deposition_sublimation_flux[i] * scale_s;
                avg_deposition_sputter_flux[i] = base_deposition_sputter_flux[i] * scale_p;
                avg_deposition_flux[i] = avg_deposition_sublimation_flux[i] + avg_deposition_sputter_flux[i];
                avg_net_flux[i] = avg_deposition_flux[i] - avg_sublimation_flux[i] - avg_sputtering_flux[i];
            }
            return;
        }

        // Scaled emission per facet, then the area-weighted total in facet order
        double total_current_emission = 0.0;

        #pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            avg_sublimation_flux[i] = base_sublimation_flux[i] * ice_availability[i];
            avg_sputtering_flux[i] = base_sputtering_flux[i] * ice_availability[i];
        }
        for (size_t i = 0; i < n; ++i) {  // face order: deterministic
            total_current_emission += (avg_sublimation_flux[i] + avg_sputtering_flux[i]) * face_areas[i];
        }

        // Deposition scales with the total emission (both area-weighted [kg s^-1])
        double deposition_scale = (total_base_emission > 1e-30)
                                ? total_current_emission / total_base_emission
                                : 1.0;
        deposition_scale_total = deposition_scale;

        // Scaled deposition and net flux per facet
        #pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            avg_deposition_flux[i] = base_deposition_flux[i] * deposition_scale;
            avg_net_flux[i] = avg_deposition_flux[i] - avg_sublimation_flux[i] - avg_sputtering_flux[i];
        }
    }

    // Lag barrier: sublimation and sputter have separate availabilities, since the
    // barrier slows sublimation (and in the garden mode the shielded H2O ejection). The
    // bookkeeping is that of cacheBaseFluxesUnscaled() and applyScaledFluxes(), kept as
    // separate functions because routing the path without the lag through shared code
    // changes its rounding under -ffast-math.
    std::vector<double> cached_sub_availability;   // lag only: availabilities at cache time
    std::vector<double> cached_sput_availability;

    // Garden mode: per-facet composition of the gross sputter potential. w is the
    // H2O-ejection share, tw and ew the transported and escaping shares of the H2O part,
    // and er the escaping share of the radiolytic part (the rest goes to the atmospheric
    // reservoir). Set by the integration from the diurnal fate accumulation, empty
    // otherwise.
    std::vector<double> sput_w, sput_tw, sput_ew, sput_er;
    /// True when the garden-mode sputter composition is set.
    bool hasSputterSplit() const { return !sput_w.empty(); }

    /// cacheBaseFluxesUnscaled() with separate sublimation and sputter availabilities (lag barrier).
    void cacheBaseFluxesUnscaledLag(const std::vector<double>& unscaled_sublimation,
                                    const std::vector<double>& unscaled_sputtering,
                                    const std::vector<double>& avail_sub,
                                    const std::vector<double>& avail_sput,
                                    const std::vector<double>& face_areas) {
        const size_t n = avg_sublimation_flux.size();
        total_base_emission = total_base_sublimation = total_base_sputter = 0.0;
        cached_sub_availability = avail_sub;
        cached_sput_availability = avail_sput;
        for (size_t i = 0; i < n; ++i) {
            base_sublimation_flux[i] = unscaled_sublimation[i];
            base_sputtering_flux[i] = unscaled_sputtering.empty() ? 0.0 : unscaled_sputtering[i];
            base_deposition_flux[i] = avg_deposition_flux[i];
            const double es = base_sublimation_flux[i] * avail_sub[i] * face_areas[i];
            const double ep = base_sputtering_flux[i] * avail_sput[i] * face_areas[i];
            // Equal availabilities (every facet at t = 0) use the expression of
            // cacheBaseFluxesUnscaled(), so the rounding matches it
            total_base_emission += (avail_sub[i] == avail_sput[i])
                ? (base_sublimation_flux[i] + base_sputtering_flux[i]) * avail_sub[i] * face_areas[i]
                : es + ep;
            cached_ice_availability[i] = avail_sub[i];
            if (sputter_transport) {
                base_deposition_sublimation_flux[i] = avg_deposition_sublimation_flux[i];
                base_deposition_sputter_flux[i] = avg_deposition_sputter_flux[i];
                total_base_sublimation += es;
                total_base_sputter += ep;
            }
        }
        total_base_sputter_transport = 0.0;
        if (sputter_transport && perFaceSputter()) {
            for (size_t i = 0; i < n; ++i) {
                total_base_sputter_transport += base_sputtering_flux[i] * sputter_face_transport_frac[i]
                                                * avail_sput[i] * face_areas[i];
            }
        }
        deposition_scale_total = deposition_scale_sub = deposition_scale_sput = 1.0;
        total_base_deposition = total_base_deposition_sub = total_base_deposition_sput = 0.0;
        for (size_t i = 0; i < n; ++i) {
            total_base_deposition += base_deposition_flux[i] * face_areas[i];
            total_base_deposition_sub += base_deposition_sublimation_flux[i] * face_areas[i];
            total_base_deposition_sput += base_deposition_sputter_flux[i] * face_areas[i];
        }
        cache_valid = true;
    }

    /// applyScaledFluxes() with separate sublimation and sputter availabilities (lag barrier).
    void applyScaledFluxesLag(const std::vector<double>& avail_sub,
                              const std::vector<double>& avail_sput,
                              const std::vector<double>& face_areas) {
        const size_t n = avg_sublimation_flux.size();
        #pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            avg_sublimation_flux[i] = base_sublimation_flux[i] * avail_sub[i];
            avg_sputtering_flux[i] = base_sputtering_flux[i] * avail_sput[i];
        }
        if (sputter_transport) {
            double s_now = 0.0, p_now = 0.0;
            for (size_t i = 0; i < n; ++i) {
                s_now += avg_sublimation_flux[i] * face_areas[i];
                p_now += avg_sputtering_flux[i] * face_areas[i];
            }
            const double scale_s = (total_base_sublimation > 1e-30) ? s_now / total_base_sublimation : 1.0;
            double scale_p = (total_base_sputter > 1e-30) ? p_now / total_base_sputter : 1.0;
            if (perFaceSputter()) {
                double c_now = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    c_now += avg_sputtering_flux[i] * sputter_face_transport_frac[i] * face_areas[i];
                }
                scale_p = (total_base_sputter_transport > 1e-30) ? c_now / total_base_sputter_transport : 1.0;
            }
            deposition_scale_sub = scale_s;
            deposition_scale_sput = scale_p;
            #pragma omp parallel for
            for (size_t i = 0; i < n; ++i) {
                avg_deposition_sublimation_flux[i] = base_deposition_sublimation_flux[i] * scale_s;
                avg_deposition_sputter_flux[i] = base_deposition_sputter_flux[i] * scale_p;
                avg_deposition_flux[i] = avg_deposition_sublimation_flux[i] + avg_deposition_sputter_flux[i];
                avg_net_flux[i] = avg_deposition_flux[i] - avg_sublimation_flux[i] - avg_sputtering_flux[i];
            }
            return;
        }
        double total_current_emission = 0.0;
        for (size_t i = 0; i < n; ++i) {
            total_current_emission += (avg_sublimation_flux[i] + avg_sputtering_flux[i]) * face_areas[i];
        }
        const double deposition_scale = (total_base_emission > 1e-30)
                                      ? total_current_emission / total_base_emission : 1.0;
        deposition_scale_total = deposition_scale;
        #pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            avg_deposition_flux[i] = base_deposition_flux[i] * deposition_scale;
            avg_net_flux[i] = avg_deposition_flux[i] - avg_sublimation_flux[i] - avg_sputtering_flux[i];
        }
    }

    /// True if the cache is invalid, if the emission-weighted mean change of the
    /// availability since cache time exceeds threshold, or if more than 5% of facets
    /// changed by more than 0.01. With the emission weighting a facet that carries 0.1%
    /// of the emission can deplete without a refresh. No caller in the program.
    bool needsRefresh(const std::vector<double>& ice_availability,
                      const std::vector<double>& face_areas,
                      double threshold) const {
        if (!cache_valid) return true;

        double weighted_change = 0.0;
        double total_weight = 0.0;
        int faces_changed = 0;

        for (size_t i = 0; i < ice_availability.size(); ++i) {
            double delta = std::abs(ice_availability[i] - cached_ice_availability[i]);
            // Weight by the pure-ice emission, flux times area
            double weight = (base_sublimation_flux[i] + base_sputtering_flux[i]) * face_areas[i];
            weighted_change += delta * weight;
            total_weight += weight;
            if (delta > 0.01) faces_changed++;
        }

        double mean_change = (total_weight > 1e-30) ? weighted_change / total_weight : 0.0;

        // Refresh on the weighted mean change, or when more than 5% of facets changed
        return (mean_change > threshold) ||
               (faces_changed > static_cast<int>(0.05 * ice_availability.size()));
    }
};

/// Per-step and cumulative diagnostics of the multi-timescale evolution.
struct EvolutionStatistics {
    int current_epoch = 0;
    double elapsed_time_years = 0.0;  // [yr]

    // Global mass balance [kg]
    double total_sublimated_mass = 0.0;
    double total_deposited_mass = 0.0;
    double total_sputtered_mass = 0.0;
    double total_escaped_mass = 0.0;       // cumulative positive net loss (sublimated + sputtered - deposited)

    // Composition over all facets
    double max_nonice_concentration = 0.0;   // largest c
    double mean_nonice_concentration = 0.0;  // unweighted mean c
    size_t faces_with_ice = 0;               // facets with ice (IceLayerModel::hasIce)
    size_t faces_depleted = 0;               // facets without ice

    // Convergence
    double max_concentration_change = 0.0;  // largest |change of c| in the last step (with the lag barrier, of the sublimation availability)
    bool converged = false;

    // Area-weighted rates over the last step [kg s^-1]
    double sublimation_rate = 0.0;
    double deposition_rate = 0.0;
    double sputtering_rate = 0.0;
    double net_mass_loss_rate = 0.0;        // sublimation + sputtering - deposition
    double flux_imbalance_fraction = 0.0;   // |net| / (sublimation + sputtering)

    // Sputter fates, set only with the sputter accounting (setSputterPartition()), when
    // sputtering_rate is the gross removal. Rates are per step [kg s^-1]. In the legacy
    // deposition mode the redeposited rate is the start-of-step deposition the step used,
    // while sputtering_rate is averaged over the step's availability, so the two differ
    // by the splitting lag of a super-step.
    bool sputter_partition_active = false;
    double sputter_redeposited_rate = 0.0;
    double sputter_escaped_rate = 0.0;
    double sputter_reservoir_rate = 0.0;
    double sublimation_deposition_rate = 0.0;
    double total_sputter_redeposited_mass = 0.0;  // [kg]
    double total_sputter_escaped_mass = 0.0;      // [kg]
    double total_sputter_reservoir_mass = 0.0;    // [kg]
    // Decomposition of the cumulative balance with the sputter accounting:
    // sublimated + sputtered - deposited = sputter escaped + reservoir
    //   + sublimation not redeposited (Jeans escape and unscattered loss) - super-step lag.
    // In the legacy deposition mode the lag is deposition in excess of the step-mean
    // sources, since deposition is held at its start-of-step value while the sources
    // follow the step-mean availability. In the consistent mode it is the step audit
    // residual.
    double total_sublimation_jeans_mass = 0.0;    // [kg]
    double total_superstep_lag_mass = 0.0;        // [kg]

    // Step conservation audit, in every multi-timescale mode, throwing only in the
    // consistent mode. Per step, deposited = retained emission, where each source group
    // retains rho_k = kernel deposition / kernel source at cache time. Cumulative
    // identity: sublimated + sputtered - deposited = not_redeposited - step_residual.
    bool superstep_consistent = false;
    double total_step_residual_mass = 0.0;     // [kg] deposited - retained emission
    double total_not_redeposited_mass = 0.0;   // [kg] emitted - retained (Jeans, unscattered, sputter escape + reservoir)
    double max_step_residual_rel = 0.0;        // max |residual| / emitted over steps
    double last_step_residual_rel = 0.0;
    double total_layer_overflow_mass = 0.0;    // [kg] deposition onto pure-ice facets beyond the layer
    double total_external_deposition_mass = 0.0;  // [kg] deposition with no cached source (synthetic setups only)
    double total_inventory_error_mass = 0.0;   // [kg] sum |state change - booked fluxes| (numerical)
    double max_inventory_error_rel = 0.0;      // per step, / emitted mass
    double last_step_scale_sub = 1.0, last_step_scale_sput = 0.0;
    long long step_audit_count = 0;
    long long steps_evolved = 0;
    long long step_solver_evaluations = 0;
    int step_solver_max_iterations = 0;
    // Deposition solve (step_solver_*) and albedo step-limiter predictions, which do not change the state
    long long step_solver_slope_fallbacks = 0;  // finite-difference slope outside [-1, 0), -1 used
    long long step_solver_loose = 0;            // accepted at |residual| <= 1e-8 after stagnation
    long long predictions = 0;
    long long prediction_evaluations = 0;
    long long steps_albedo_limited = 0;

    // Lag-layer diffusion barrier (lag_active only when IceLayerModel::enableLagBarrier()
    // ran). The inventory is sum (substrate ice + frost veneer) x area, and the global
    // audit is inventory_now - inventory_0 = -(sublimated + sputtered - deposited).
    bool lag_active = false;
    double lag_inventory_initial_mass = 0.0;   // [kg]
    double lag_inventory_mass = 0.0;           // [kg]
    double lag_veneer_mass = 0.0;              // [kg] sum m_f x area
    double lag_max_thickness = 0.0;            // [m]
    size_t lag_faces_over_warn = 0;            // faces with d above the warning thickness
    size_t lag_regime_count[4] = {0, 0, 0, 0}; // last step: substrate (with absorbing), recycling, veneer, none
    // Garden mode: ice brought in by the growing box. The audit becomes
    // inventory_now - inventory_0 = entrained - (sublimated + sputtered - deposited).
    double garden_entrained_mass = 0.0;        // [kg]
    size_t garden_absorbing_faces = 0;         // last step: absorbing d = 0 facets (Spencer criterion)
    // Garden-step subcycling, counted on the applied step only (not in the evaluation and prediction passes)
    long long garden_subcycled_face_steps = 0; // facet steps integrated in substeps
    int garden_subcycle_max = 0;               // most substeps in one facet step
    long long garden_subcycle_capped = 0;      // facet steps that hit the substep cap

    // Albedo coupling, set by the caller
    double max_albedo_change = 0.0;       // largest albedo change in the step
    double mean_albedo = 0.0;             // mean albedo over all facets
    int albedo_temp_refreshes = 0;        // temperature refreshes caused by albedo changes

    /// Print the statistics to standard output.
    void print() const {
        std::cout << "\n--- Evolution Statistics (Epoch " << current_epoch << ") ---" << std::endl;
        std::cout << "  Elapsed time: " << std::scientific << std::setprecision(3)
                  << elapsed_time_years << " years" << std::endl;
        std::cout << "  Non-ice concentration:" << std::endl;
        std::cout << "    Max: " << std::fixed << std::setprecision(4)
                  << (max_nonice_concentration * 100) << "%" << std::endl;
        std::cout << "    Mean: " << (mean_nonice_concentration * 100) << "%" << std::endl;
        std::cout << "  Faces with ice: " << faces_with_ice << std::endl;
        std::cout << "  Faces depleted (no ice): " << faces_depleted << std::endl;
        std::cout << "  Max concentration change: " << std::scientific
                  << max_concentration_change << " /epoch" << std::endl;
        if (sublimation_rate > 0.0 || deposition_rate > 0.0) {
            std::cout << "  Mass balance:" << std::endl;
            std::cout << "    Sublimation: " << std::scientific << std::setprecision(3)
                      << sublimation_rate << " kg/s" << std::endl;
            std::cout << "    Deposition:  " << deposition_rate << " kg/s" << std::endl;
            if (sputtering_rate > 0.0) {
                std::cout << "    Sputtering:  " << sputtering_rate << " kg/s"
                          << (sputter_partition_active ? " (gross removal)" : " (escaping share only; legacy)")
                          << std::endl;
            }
            if (sputter_partition_active) {
                std::cout << "      deposition from sublimation: " << sublimation_deposition_rate << " kg/s" << std::endl;
                std::cout << "      sputter redeposited:         " << sputter_redeposited_rate << " kg/s" << std::endl;
                std::cout << "      sputter escaped:             " << sputter_escaped_rate << " kg/s" << std::endl;
                std::cout << "      sputter reservoir (O2+H2):   " << sputter_reservoir_rate << " kg/s" << std::endl;
            }
            std::cout << "    Net loss:    " << net_mass_loss_rate << " kg/s" << std::endl;
            std::cout << "    Flux imbalance: " << std::fixed << std::setprecision(2)
                      << (flux_imbalance_fraction * 100.0) << "%" << std::endl;
            std::cout << "  Cumulative mass balance:" << std::endl;
            std::cout << "    Total sublimated: " << std::scientific << std::setprecision(3)
                      << total_sublimated_mass << " kg" << std::endl;
            std::cout << "    Total deposited:  " << total_deposited_mass << " kg" << std::endl;
            if (total_sputtered_mass > 0.0) {
                std::cout << "    Total sputtered:  " << total_sputtered_mass << " kg" << std::endl;
            }
            if (sputter_partition_active) {
                std::cout << "      sputter redeposited: " << total_sputter_redeposited_mass << " kg" << std::endl;
                std::cout << "      sputter escaped:     " << total_sputter_escaped_mass << " kg" << std::endl;
                std::cout << "      sputter reservoir:   " << total_sputter_reservoir_mass << " kg" << std::endl;
                std::cout << "    Sublimation Jeans escape: " << total_sublimation_jeans_mass << " kg" << std::endl;
                std::cout << "    Super-step lag (deposition in excess of step-mean sources): "
                          << total_superstep_lag_mass << " kg" << std::endl;
                std::cout << "    (sublimated + sputtered - deposited = sputter escaped + reservoir + "
                          << "Jeans - lag)" << std::endl;
            }
            std::cout << "    Total escaped:    " << total_escaped_mass << " kg" << std::endl;
            if (lag_active) {
                const double net = total_sublimated_mass + total_sputtered_mass - total_deposited_mass;
                double resid = (lag_inventory_mass - lag_inventory_initial_mass) + net;
                // Garden mode: the entrained supply enters through a separate non-inlined
                // function, so that -ffast-math cannot fuse it into the expression above and
                // change the result without gardening by an ulp.
                if (garden_entrained_mass > 0.0) {
                    resid = gardenAuditResidual(lag_inventory_mass, lag_inventory_initial_mass, net,
                                                garden_entrained_mass);
                }
                if (garden_entrained_mass > 0.0) {
                    std::cout << "  Gardening: box growth entrained " << garden_entrained_mass << " kg of ice; "
                              << garden_absorbing_faces << " faces Spencer-absorbing at d = 0" << std::endl;
                }
                std::cout << "  Lag barrier: ice inventory (substrate + frost veneer) " << lag_inventory_mass
                          << " kg, change " << (lag_inventory_mass - lag_inventory_initial_mass)
                          << " kg vs -(sublimated + sputtered - deposited) " << -net << " kg; residual "
                          << resid << " kg (" << (lag_inventory_initial_mass > 0.0
                                                  ? resid / lag_inventory_initial_mass : 0.0)
                          << " of the inventory)" << std::endl;
                std::cout << "    frost veneer " << lag_veneer_mass << " kg; max lag thickness "
                          << lag_max_thickness << " m; last step regimes: substrate " << lag_regime_count[0]
                          << ", recycling (frost-free fraction < 1) " << lag_regime_count[1]
                          << ", veneer " << lag_regime_count[2] << ", no ice " << lag_regime_count[3]
                          << std::endl;
            }
            if (step_audit_count > 0) {
                std::cout << "  Step conservation" << (superstep_consistent ? "" : " (LEGACY, not enforced)")
                          << ": not redeposited " << total_not_redeposited_mass << " kg, residual "
                          << total_step_residual_mass << " kg (max step " << max_step_residual_rel
                          << " rel), layer overflow " << total_layer_overflow_mass << " kg" << std::endl;
            }
        }
        if (mean_albedo > 0.0) {
            std::cout << "  Albedo coupling:" << std::endl;
            std::cout << "    Mean albedo: " << std::fixed << std::setprecision(4)
                      << mean_albedo << std::endl;
            std::cout << "    Max albedo change: " << std::scientific
                      << max_albedo_change << " /epoch" << std::endl;
            std::cout << "    Temperature refreshes: " << albedo_temp_refreshes << std::endl;
        }
        std::cout << "  Converged: " << (converged ? "yes" : "no") << std::endl;
        std::cout << std::fixed;
    }
};

/**
 * @brief Operator splitting between the diurnal cycle and the slow evolution of the ice layer.
 *
 * The caller accumulates one diurnal cycle of fluxes (accumulateDiurnalStep(),
 * finalizeDiurnalAverages()), caches them as pure-ice potentials
 * (cacheBaseFluxesUnscaled()), and then advances the ice state by epochs or super-steps
 * (computeSafeEpochCount(), evolveEpoch()) until a full diurnal computation is needed
 * again.
 */
class MultiTimescaleEvolution {
private:
    MultiTimescaleConfig config_;
    size_t num_faces_;

    // Diurnal means and cached potentials, renewed at each full diurnal computation
    std::unique_ptr<DiurnalAverages> diurnal_avg_;

    EvolutionStatistics stats_;

    // dc/dt of each facet at the start of the last step [s^-1], zero with the lag barrier
    std::vector<double> concentration_change_rate_;

    // Reused buffer for the per-facet availability
    mutable std::vector<double> ice_availability_buf_;

    // Per-facet scratch for the facet-order sums of evolveEpoch()
    struct StepBuffers {
        std::vector<double> emit_sub, emit_sput, dep_sub, dep_sput, deposition, overflow, inventory_err;
        std::vector<double> sput_transport, sput_escape, sput_reservoir;
        void resize(size_t n) {
            if (emit_sub.size() == n) return;
            for (auto* v : {&emit_sub, &emit_sput, &dep_sub, &dep_sput, &deposition, &overflow, &inventory_err,
                            &sput_transport, &sput_escape, &sput_reservoir}) {
                v->assign(n, 0.0);
            }
        }
    };
    StepBuffers step_buffers_;
    bool predict_skip_solve_ = false;
    std::vector<int> lag_regime_;      // lag barrier: regime at the end of the last step (see LagFaceStep, 4 = absorbing)
    std::vector<double> lag_change_;   // lag barrier: |change of sublimation availability| over the last step
    std::vector<double> garden_entrained_;  // garden mode: ice entrained by the box growth, last step [kg]

public:
    /**
     * @brief Controller for num_faces facets.
     * @param num_faces Number of mesh facets
     * @param config    Multi-timescale settings
     */
    explicit MultiTimescaleEvolution(size_t num_faces,
                                      const MultiTimescaleConfig& config = MultiTimescaleConfig())
        : config_(config), num_faces_(num_faces) {
        diurnal_avg_ = std::make_unique<DiurnalAverages>(num_faces);
        concentration_change_rate_.resize(num_faces, 0.0);
        ice_availability_buf_.resize(num_faces, 0.0);
    }

    /**
     * @brief Add one diurnal timestep to the accumulators.
     *
     * Call once per timestep of the diurnal cycle. The emission also weights the
     * temperature for emission_weighted_temperature.
     *
     * @param emission_flux   Emission per facet [kg m^-2 s^-1]
     * @param deposition_flux Deposition per facet [kg m^-2 s^-1]
     * @param sputtering_flux Sputtering per facet [kg m^-2 s^-1], may be empty
     * @param escape_flux     Escape per facet [kg m^-2 s^-1]
     * @param temperatures    Surface temperature per facet [K]
     */
    void accumulateDiurnalStep(const std::vector<double>& emission_flux,
                                const std::vector<double>& deposition_flux,
                                const std::vector<double>& sputtering_flux,
                                const std::vector<double>& escape_flux,
                                const std::vector<double>& temperatures) {
        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            diurnal_avg_->avg_sublimation_flux[i] += emission_flux[i];
            diurnal_avg_->avg_deposition_flux[i] += deposition_flux[i];

            if (!sputtering_flux.empty()) {
                diurnal_avg_->avg_sputtering_flux[i] += sputtering_flux[i];
            }

            diurnal_avg_->avg_escape_flux[i] += escape_flux[i];
            double sput = (!sputtering_flux.empty()) ? sputtering_flux[i] : 0.0;
            diurnal_avg_->avg_net_flux[i] += (deposition_flux[i] - emission_flux[i] - sput);
            diurnal_avg_->avg_temperature[i] += temperatures[i];
            diurnal_avg_->emission_weighted_temperature[i] += emission_flux[i] * temperatures[i];
            diurnal_avg_->emission_weight_sum[i] += emission_flux[i];

            diurnal_avg_->max_temperature[i] = std::max(diurnal_avg_->max_temperature[i], temperatures[i]);
            diurnal_avg_->min_temperature[i] = std::min(diurnal_avg_->min_temperature[i], temperatures[i]);
        }
    }

    /**
     * @brief Turn the accumulated sums into diurnal means.
     * @param num_timesteps Number of timesteps accumulated
     */
    void finalizeDiurnalAverages(int num_timesteps) {
        diurnal_avg_->finalize(num_timesteps);
    }

    /**
     * @brief Add the crystallization rate of one diurnal timestep.
     *
     * Call once for every accumulateDiurnalStep() call, so that both share the
     * denominator of finalizeDiurnalAverages(), which gives <k_cryst(T(t))> per facet.
     *
     * @param k_cryst_per_face k_cryst(T(t), porosity) per facet [s^-1]
     */
    void accumulateCrystallizationRate(const std::vector<double>& k_cryst_per_face) {
        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            diurnal_avg_->avg_crystallization_rate[i] += k_cryst_per_face[i];
        }
    }

    /// Zero the diurnal accumulators for the next full diurnal computation.
    void resetDiurnalAccumulator() {
        diurnal_avg_->reset();
    }

    /// True once the pure-ice potentials have been cached.
    bool isCacheValid() const {
        return diurnal_avg_->cache_valid;
    }

    /**
     * @brief Cache the pure-ice potential fluxes (all modes).
     *
     * The diurnal means must already be scaled by the availability. With the lag
     * barrier the sublimation and sputter availabilities are taken separately.
     *
     * @param ice_model            Ice layer model
     * @param ice_state            Ice layer state
     * @param unscaled_sublimation Pure-ice sublimation per facet [kg m^-2 s^-1]
     * @param unscaled_sputtering  Pure-ice sputtering per facet [kg m^-2 s^-1], may be empty
     * @param face_areas           Facet areas [m^2]
     * @param epoch                Epoch of the cache
     */
    void cacheBaseFluxesUnscaled(const IceLayerModel& ice_model,
                                 const IceLayerState& ice_state,
                                 const std::vector<double>& unscaled_sublimation,
                                 const std::vector<double>& unscaled_sputtering,
                                 const std::vector<double>& face_areas,
                                 int epoch) {
        if (lagOn(ice_model, ice_state)) {
            std::vector<double> as, ap;
            lagAvailabilities(ice_model, ice_state, unscaled_sublimation, unscaled_sputtering, as, ap);
            diurnal_avg_->cacheBaseFluxesUnscaledLag(unscaled_sublimation, unscaled_sputtering, as, ap,
                                                     face_areas);
            diurnal_avg_->cache_epoch = epoch;
            return;
        }
        for (size_t i = 0; i < num_faces_; ++i) {
            ice_availability_buf_[i] = ice_model.getIceAvailabilityFactor(ice_state, i);
        }
        diurnal_avg_->cacheBaseFluxesUnscaled(unscaled_sublimation, unscaled_sputtering,
                                              ice_availability_buf_, face_areas);
        diurnal_avg_->cache_epoch = epoch;
    }

    /**
     * @brief Set the diurnal means from the cached potentials and the current availabilities.
     *
     * Replaces a full diurnal computation between transport refreshes.
     *
     * @param ice_model  Ice layer model
     * @param ice_state  Ice layer state
     * @param face_areas Facet areas [m^2]
     */
    void applyScaledFluxes(const IceLayerModel& ice_model,
                           const IceLayerState& ice_state,
                           const std::vector<double>& face_areas) {
        if (lagOn(ice_model, ice_state)) {
            std::vector<double> as, ap;
            lagAvailabilities(ice_model, ice_state, diurnal_avg_->base_sublimation_flux,
                              diurnal_avg_->base_sputtering_flux, as, ap);
            diurnal_avg_->applyScaledFluxesLag(as, ap, face_areas);
            return;
        }
        for (size_t i = 0; i < num_faces_; ++i) {
            ice_availability_buf_[i] = ice_model.getIceAvailabilityFactor(ice_state, i);
        }

        diurnal_avg_->applyScaledFluxes(ice_availability_buf_, face_areas);
    }

    /// Garden mode: veneer gardening rate rho_ice (1 - phi_lag) v_m [kg m^-2 s^-1], 0 without gardening.
    static double gardenVeneerRate(const IceLayerModel& m) {
        const auto& lc = m.getLagConfig();
        return lc.gardening ? layer_constants::ICE_DENSITY * (1.0 - lc.lag_porosity) * lc.gardening_rate : 0.0;
    }

    /**
     * @brief Garden mode: set the per-facet fate fractions of the gross sputter flux for the current shielding.
     *
     * Uses the diurnal fate accumulation and the current availabilities, so that the
     * transport source, the cache totals and the audits see the H2O and radiolytic
     * parts in their current proportion.
     *
     * @param ice_model Ice layer model
     * @param st        Ice layer state
     * @param Js, Jp Pure-ice sublimation and gross sputter potentials per facet [kg m^-2 s^-1]
     */
    void setGardenSputterFractions(const IceLayerModel& ice_model, const IceLayerState& st,
                                   const std::vector<double>& Js, const std::vector<double>& Jp) {
        DiurnalAverages& dv = *diurnal_avg_;
        if (!dv.hasSputterSplit()) return;
        const auto& lc = ice_model.getLagConfig();
        const bool have_B = step_buffers_.deposition.size() == num_faces_ && stats_.steps_evolved > 0;
        const double ell = ice_model.getLagBarrierLength(), gv = gardenVeneerRate(ice_model);
        dv.sputter_face_transport_frac.resize(num_faces_);
        dv.sputter_face_escape_frac.resize(num_faces_);
        dv.sputter_face_reservoir_frac.resize(num_faces_);
        for (size_t i = 0; i < num_faces_; ++i) {
            double as, apw, apr, ap;
            gardenInstantAvailability(Js[i], Jp[i], dv.sput_w[i], have_B ? step_buffers_.deposition[i] : 0.0,
                                      have_B, st.lag_thickness[i], st.frost_veneer[i], st.substrate_ice[i],
                                      st.lag_exposed_fraction[i], ell, gv, lc.sputter_shield, as, apw, apr, ap);
            const double w = dv.sput_w[i];
            // Shares of the current gross: H2O part w apw / ap, radiolytic (1 - w) apr / ap
            const double hw = (ap > 0.0) ? w * apw / ap : w, hr = 1.0 - hw;
            dv.sputter_face_transport_frac[i] = hw * dv.sput_tw[i];
            dv.sputter_face_escape_frac[i] = hw * dv.sput_ew[i] + hr * dv.sput_er[i];
            dv.sputter_face_reservoir_frac[i] = 1.0 - dv.sputter_face_transport_frac[i]
                                                - dv.sputter_face_escape_frac[i];
        }
    }

    /// True if the lag barrier is on. Throws std::logic_error if the model has the lag
    /// barrier but the state was not initialized by enableLagBarrier().
    static bool lagOn(const IceLayerModel& ice_model, const IceLayerState& st) {
        if (!ice_model.usesLagBarrier()) return false;
        if (!st.hasLag()) {
            throw std::logic_error("MultiTimescaleEvolution: the ice model has the lag barrier enabled but "
                                   "the ice state was not initialized by enableLagBarrier()");
        }
        return true;
    }

    /// Lag barrier: per-facet availabilities at the current instant (lagInstantAvailability()
    /// or gardenInstantAvailability()) for the pure-ice potentials Js, Jp, with the last
    /// step's deposition once a step has run.
    void lagAvailabilities(const IceLayerModel& ice_model, const IceLayerState& st,
                           const std::vector<double>& Js, const std::vector<double>& Jp,
                           std::vector<double>& as, std::vector<double>& ap) const {
        lagOn(ice_model, st);
        as.resize(num_faces_);
        ap.resize(num_faces_);
        const bool have_B = step_buffers_.deposition.size() == num_faces_ && stats_.steps_evolved > 0;
        const double ell = ice_model.getLagBarrierLength();
        if (ice_model.usesGardenMode()) {
            const auto& lc = ice_model.getLagConfig();
            const double gv = gardenVeneerRate(ice_model);
            const DiurnalAverages& dv = *diurnal_avg_;
            for (size_t i = 0; i < num_faces_; ++i) {
                double apw, apr;
                const double w = dv.hasSputterSplit() ? dv.sput_w[i] : 1.0;
                gardenInstantAvailability(Js[i], Jp.empty() ? 0.0 : Jp[i], w,
                                          have_B ? step_buffers_.deposition[i] : 0.0, have_B,
                                          st.lag_thickness[i], st.frost_veneer[i], st.substrate_ice[i],
                                          st.lag_exposed_fraction[i], ell, gv, lc.sputter_shield,
                                          as[i], apw, apr, ap[i]);
            }
            return;
        }
        for (size_t i = 0; i < num_faces_; ++i) {
            lagInstantAvailability(Js[i], Jp.empty() ? 0.0 : Jp[i], have_B ? step_buffers_.deposition[i] : 0.0,
                                   have_B, st.lag_thickness[i], st.frost_veneer[i], st.substrate_ice[i],
                                   st.lag_exposed_fraction[i], ell, as[i], ap[i]);
        }
    }

    /**
     * @brief Lag barrier: distance moved by the emission pattern since the transport was cached.
     *
     * The total-variation distance between the normalized current and cached per-facet
     * emission, the larger of the sublimation and sputter values. A uniform decay is not
     * a pattern change, since the deposition scale absorbs it. A pattern change means
     * the cached deposition pattern departs from its sources, and the caller recomputes
     * the transport above LagBarrierConfig::source_refresh_tol.
     *
     * @param ice_model  Ice layer model
     * @param ice_state  Ice layer state
     * @param face_areas Facet areas [m^2]
     * @return Total-variation distance, 0-1 (0 if the cache is empty).
     */
    double lagSourcePatternDrift(const IceLayerModel& ice_model, const IceLayerState& ice_state,
                                 const std::vector<double>& face_areas) const {
        const DiurnalAverages& d = *diurnal_avg_;
        if (!d.cache_valid || d.cached_sub_availability.size() != num_faces_) return 0.0;
        std::vector<double> as, ap;
        lagAvailabilities(ice_model, ice_state, d.base_sublimation_flux, d.base_sputtering_flux, as, ap);
        double worst = 0.0;
        for (int g = 0; g < 2; ++g) {
            const std::vector<double>& base = g == 0 ? d.base_sublimation_flux : d.base_sputtering_flux;
            const std::vector<double>& ref = g == 0 ? d.cached_sub_availability : d.cached_sput_availability;
            const std::vector<double>& now = g == 0 ? as : ap;
            double s_now = 0.0, s_ref = 0.0;
            for (size_t i = 0; i < num_faces_; ++i) {
                s_now += base[i] * now[i] * face_areas[i];
                s_ref += base[i] * ref[i] * face_areas[i];
            }
            if (!(s_now > 0.0) || !(s_ref > 0.0)) continue;
            double tv = 0.0;
            for (size_t i = 0; i < num_faces_; ++i) {
                tv += std::abs(base[i] * now[i] * face_areas[i] / s_now - base[i] * ref[i] * face_areas[i] / s_ref);
            }
            worst = std::max(worst, 0.5 * tv);
        }
        return worst;
    }

    /**
     * @brief True only while the cache is empty.
     *
     * The transport depends on temperature (the kernel shape), not on the
     * availability, which applyScaledFluxes() applies to the cached potentials. The
     * caller forces a full diurnal computation when the albedo coupling changes
     * temperatures, and with the lag barrier when the emission pattern drifts
     * (lagSourcePatternDrift()). There is no periodic or concentration-threshold
     * refresh, and ptm_exosphere_main rejects --cache-refresh and --no-analytical.
     *
     * @param ice_model, ice_state, face_areas, current_epoch Not used
     * @return True if the cache is empty.
     */
    bool needsCacheRefresh(const IceLayerModel& ice_model,
                           const IceLayerState& ice_state,
                           const std::vector<double>& face_areas,
                           int current_epoch) const {
        if (!diurnal_avg_->cache_valid) return true;

        return false;
    }

    /**
     * @brief Number of epochs the state can be super-stepped with the cached fluxes.
     *
     * Each facet gives an event: depletion (c reaches 1) for a facet losing ice, or a
     * drop of c by 0.01 for a facet gaining ice (with c > 0.01), at the rate
     * concentration_change_rate_ of the last step. The event weight is the facet's
     * pure-ice emission times area (deposition for a gaining facet) as a fraction of the
     * total pure-ice emission. Events are taken in time order, and the step ends at the
     * event where the cumulative weight first exceeds 10%. Many low-weight depletions
     * (cold facets with little emission) are passed, and the step stops before a
     * high-weight one.
     *
     * @param ice_state      Ice layer state
     * @param face_areas     Facet areas [m^2]
     * @param epoch_duration Length of one epoch [s]
     * @param max_epochs     Largest step allowed [epochs]
     * @return Number of epochs, in [1, max_epochs].
     */
    int computeSafeEpochCount(const IceLayerState& ice_state,
                              const std::vector<double>& face_areas,
                              double epoch_duration,
                              int max_epochs) const {
        if (max_epochs <= 1 || epoch_duration <= 0.0) return 1;

        // Compute total base emission for weighting
        double total_emission_weight = 0.0;
        for (size_t i = 0; i < num_faces_; ++i) {
            total_emission_weight += (diurnal_avg_->base_sublimation_flux[i] +
                                      diurnal_avg_->base_sputtering_flux[i]) * face_areas[i];
        }

        if (total_emission_weight < 1e-30) {
            // No emission: step to the end
            return max_epochs;
        }

        // (time to event, weight) for each facet with an event inside the window
        struct FaceEvent {
            double time;      // time to the event [s]
            double weight;    // emission (or deposition) times area [kg s^-1]
        };
        std::vector<FaceEvent> events;
        events.reserve(num_faces_);

        double max_time = max_epochs * epoch_duration;

        for (size_t i = 0; i < num_faces_; ++i) {
            double rate = concentration_change_rate_[i];
            double conc = ice_state.nonice_concentration[i];

            if (rate > 0.0) {
                // Facet losing ice: time to depletion
                double room = layer_constants::MAX_NONICE_CONCENTRATION - conc;
                if (room > 1e-10) {
                    double t = room / rate;
                    if (t < max_time) {
                        double w = (diurnal_avg_->base_sublimation_flux[i] +
                                    diurnal_avg_->base_sputtering_flux[i]) * face_areas[i];
                        events.push_back({t, w});
                    }
                }
            } else if (rate < 0.0) {
                // Facet gaining ice: time for c to drop by 0.01
                if (conc > 0.01) {
                    double t = 0.01 / (-rate);
                    if (t > 0.0 && t < max_time) {
                        double w = (diurnal_avg_->base_deposition_flux[i]) * face_areas[i];
                        events.push_back({t, w});
                    }
                }
            }
        }

        if (events.empty()) {
            // No event within the window: step to the end
            return max_epochs;
        }

        std::sort(events.begin(), events.end(),
                  [](const FaceEvent& a, const FaceEvent& b) { return a.time < b.time; });

        // Accumulate the weights in time order up to 10% of the total
        double cumulative_weighted_change = 0.0;
        double threshold = 0.1;
        double safe_time = max_time;

        for (const auto& event : events) {
            cumulative_weighted_change += event.weight / total_emission_weight;

            if (cumulative_weighted_change > threshold) {
                safe_time = event.time;
                break;
            }

        }

        // Whole epochs, rounded down
        int safe_epochs = static_cast<int>(safe_time / epoch_duration);

        safe_epochs = std::max(1, std::min(safe_epochs, max_epochs));

        return safe_epochs;
    }

    /**
     * @brief Lag barrier: number of epochs in the next super-step.
     *
     * The composition does not change, so the events of a facet are (a) the barrier
     * factor 1/(1 + d/l) changing by 10%, when d has grown by 0.1 (l + d) at the
     * current rate, weighted by the facet's sublimation, (b) the substrate running out,
     * weighted by its emission E_S, and (c) a veneer vanishing, weighted by an upper
     * bound on the emission jump. As in computeSafeEpochCount() the step ends when the
     * events passed carry 10% of the current emission. The facet step itself is exact,
     * so this bound limits the change, within the step, of the emission that the
     * deposition solve averages over and of the pattern the cached transport holds. The
     * garden mode goes to computeSafeEpochCountGarden().
     *
     * @param ice_model      Ice layer model
     * @param st             Ice layer state
     * @param face_areas     Facet areas [m^2]
     * @param epoch_duration Length of one epoch [s]
     * @param max_epochs     Largest step allowed [epochs]
     * @return Number of epochs, in [1, max_epochs].
     */
    int computeSafeEpochCountLag(const IceLayerModel& ice_model, const IceLayerState& st,
                                 const std::vector<double>& face_areas, double epoch_duration,
                                 int max_epochs) const {
        if (max_epochs <= 1 || epoch_duration <= 0.0) return 1;
        lagOn(ice_model, st);
        if (ice_model.usesGardenMode()) {
            return computeSafeEpochCountGarden(ice_model, st, face_areas, epoch_duration, max_epochs);
        }
        const DiurnalAverages& dv = *diurnal_avg_;
        const double ell = ice_model.getLagBarrierLength();
        const bool have_step_dep = step_buffers_.deposition.size() == num_faces_;
        struct FaceEvent { double time, weight; };
        std::vector<FaceEvent> events;
        events.reserve(num_faces_);
        const double max_time = max_epochs * epoch_duration;
        std::vector<double> as_now, ap_now;
        lagAvailabilities(ice_model, st, dv.base_sublimation_flux, dv.base_sputtering_flux, as_now, ap_now);
        double total = 0.0;
        for (size_t i = 0; i < num_faces_; ++i) {
            const double Js = dv.base_sublimation_flux[i], Jp = dv.base_sputtering_flux[i];
            total += (Js * as_now[i] + Jp * ap_now[i]) * face_areas[i];
            const double B = have_step_dep ? step_buffers_.deposition[i] : dv.avg_deposition_flux[i];
            const double M = st.substrate_ice[i], f = st.lag_exposed_fraction[i];
            const double u = 1.0 + st.lag_thickness[i] / ell;
            const double a = (M > 0.0) ? Js * f : 0.0, p = (M > 0.0) ? Jp * f : 0.0;
            const double ES = a / u + p;
            if (st.frost_veneer[i] > 0.0) {
                const double Jv = Js + Jp;
                if (B < Jv) {
                    const double t = st.frost_veneer[i] / (Jv - B);
                    // Weight: Jv - min(ES, B) bounds the jump Jv - max(ES, B) from above
                    // (conservative: the step ends no later than the documented criterion).
                    if (t < max_time) events.push_back({t, std::abs(Jv - std::min(ES, B)) * face_areas[i]});
                }
                continue;
            }
            if (!(M > 0.0) || !(ES > B)) continue;       // recycling, veneer growth or no ice: no event
            const double net = ES - B;
            const double t_dep = M / net;
            if (t_dep < max_time) events.push_back({t_dep, ES * face_areas[i]});
            const double beta = st.lag_beta[i];
            if (beta > 0.0 && a > 0.0) {
                const double t10 = 0.1 * u * ell / (beta * net);
                if (t10 < max_time) events.push_back({t10, (a / u) * face_areas[i]});
            }
        }
        if (!(total > 1e-30) || events.empty()) return max_epochs;
        std::sort(events.begin(), events.end(),
                  [](const FaceEvent& x, const FaceEvent& y) { return x.time < y.time; });
        double cum = 0.0, safe_time = max_time;
        for (const auto& e : events) {
            cum += e.weight / total;
            if (cum > 0.1) { safe_time = e.time; break; }
        }
        const int n = static_cast<int>(safe_time / epoch_duration);
        return std::max(1, std::min(n, max_epochs));
    }

    /**
     * @brief Garden mode: number of epochs in the next super-step.
     *
     * The 10%-of-emission rule of computeSafeEpochCountLag() with the rates of the garden
     * step. The events are a 10% change of the barrier factor (lag growing or gardened),
     * the lag gardened away, the box of an absorbing d = 0 facet losing 10% of its ice
     * (its c and albedo move), substrate exhaustion, and a veneer vanishing. Recycling
     * facets give no event, since their emission is B. The box depth grows by at most
     * 10% in one step: K99 t <= 0.21 h^2, since (1.1 h)^2 = 1.21 h^2.
     *
     * @param ice_model, st, face_areas, epoch_duration, max_epochs As in computeSafeEpochCountLag()
     * @return Number of epochs, in [1, max_epochs].
     */
    int computeSafeEpochCountGarden(const IceLayerModel& ice_model, const IceLayerState& st,
                                    const std::vector<double>& face_areas, double epoch_duration,
                                    int max_epochs) const {
        const DiurnalAverages& dv = *diurnal_avg_;
        const auto& lc = ice_model.getLagConfig();
        const double ell = ice_model.getLagBarrierLength();
        const double vm = lc.gardening ? lc.gardening_rate : 0.0, gv = gardenVeneerRate(ice_model);
        const bool have_B = step_buffers_.deposition.size() == num_faces_;
        struct FaceEvent { double time, weight; int kind; };
        std::vector<FaceEvent> events;
        events.reserve(num_faces_);
        double max_time = max_epochs * epoch_duration;
        if (lc.gardening && lc.box_K99 > 0.0) {
            const double h = lc.gardenBoxDepth(st.lag_time);
            max_time = std::min(max_time, std::max(epoch_duration, 0.21 * h * h / lc.box_K99));
        }
        std::vector<double> as_now, ap_now;
        lagAvailabilities(ice_model, st, dv.base_sublimation_flux, dv.base_sputtering_flux, as_now, ap_now);
        double total = 0.0;
        for (size_t i = 0; i < num_faces_; ++i) {
            const double Js = dv.base_sublimation_flux[i], Jp = dv.base_sputtering_flux[i];
            const double A = face_areas[i];
            total += (Js * as_now[i] + Jp * ap_now[i]) * A;
            const double B = have_B ? step_buffers_.deposition[i] : dv.avg_deposition_flux[i];
            const double w = dv.hasSputterSplit() ? dv.sput_w[i] : 1.0;
            const double M = st.substrate_ice[i], f = st.lag_exposed_fraction[i], d = st.lag_thickness[i];
            const double u = 1.0 + d / ell;
            const bool has = M > 0.0;
            const double a = has ? Js * f : 0.0;
            const double pw = has ? w * Jp * f : 0.0, pr = has ? (1.0 - w) * Jp * f : 0.0;
            const double ap = a + (lc.sputter_shield ? pw : 0.0);
            const double pu = pr + (lc.sputter_shield ? 0.0 : pw);
            const double ES = ap / u + pu, Vt = Js + Jp + gv;
            if (st.frost_veneer[i] > 0.0) {
                if (B < Vt) {
                    const double t = st.frost_veneer[i] / (Vt - B);
                    if (t < max_time) events.push_back({t, std::abs(Js + Jp - std::min(ES, B)) * A, 0});
                }
                continue;
            }
            const double beta = st.lag_beta[i];
            if (has && ES > B) {
                const double L = ES - B;
                const double t_dep = M / L;
                if (t_dep < max_time) events.push_back({t_dep, ES * A, 1});
                const double dd = beta * L - (d > 0.0 ? vm : 0.0);
                if (d <= 0.0 && dd <= 0.0) {
                    const double t = 0.1 * M / L;            // absorbing: the box composition moves
                    if (t < max_time) events.push_back({t, ES * A, 2});
                } else if (dd != 0.0 && beta > 0.0) {
                    const double t10 = 0.1 * u * ell / std::abs(dd);
                    if (t10 < max_time) events.push_back({t10, (ap / u) * A, dd > 0.0 ? 3 : 4});
                    if (dd < 0.0) {
                        const double t0 = d / (-dd);
                        if (t0 < max_time) events.push_back({t0, ES * A, 2});
                    }
                }
            }
            // Recycling facets emit B whatever their lag. Gardening their lag changes only
            // the split of the emission, and the hand-over to the substrate regime is
            // continuous (E_S = B there). No event.
        }
        if (!(total > 1e-30) || events.empty()) {
            return std::max(1, std::min(static_cast<int>(max_time / epoch_duration), max_epochs));
        }
        std::sort(events.begin(), events.end(),
                  [](const FaceEvent& x, const FaceEvent& y) { return x.time < y.time; });
        double cum = 0.0, safe_time = max_time;
        for (const auto& e : events) {
            cum += e.weight / total;
            if (cum > 0.1) { safe_time = e.time; break; }
        }
        // Optional diagnostic: the weight of the events passed, by kind
        if (std::getenv("PTM669_DEBUG_STEP")) {
            double wk[5] = {0, 0, 0, 0, 0};
            for (const auto& e : events) if (e.time <= safe_time) wk[e.kind] += e.weight / total;
            std::cerr << "\n[PTM669 step] safe " << safe_time / epoch_duration << " epochs (cap " << max_time / epoch_duration
                      << "); weight by kind veneer/deplete/absorb-or-lag-gone/barrier10-grow/barrier10-shrink: " << wk[0] << " " << wk[1]
                      << " " << wk[2] << " " << wk[3] << " " << wk[4] << std::endl;
        }
        const int n = static_cast<int>(safe_time / epoch_duration);
        return std::max(1, std::min(n, max_epochs));
    }

    /// End state of stepFace().
    struct FaceStep {
        double nonice_new = 0.0;   // c at the end of the step, not clamped
        double mean_avail = 0.0;   // step-mean availability: base emission x mean_avail is the step-mean emission
        double net_rate = 0.0;     // dc/dt at the start [s^-1]
    };
    /**
     * @brief Step of one facet's composition with deposition held at B (no lag barrier).
     *
     * In the exposed-area mode the step is solveExposedAreaStep(). In the linear mode
     * dc/dt = A (1 - c) - B is solved in closed form.
     *
     * @param ice_model         Ice layer model (availability mode)
     * @param conc_before       c at the start
     * @param A                 Pure-ice emission divided by the pure-ice layer mass [s^-1]
     * @param B                 Deposition divided by the pure-ice layer mass [s^-1]
     * @param dt                Step length [s]
     * @param exact_linear_mean Linear mode: true for the exact step-mean availability,
     *                          false for the trapezoid of the end points (legacy deposition mode)
     * @return End state, step-mean availability and the initial rate.
     */
    FaceStep stepFace(const IceLayerModel& ice_model, double conc_before, double A, double B,
                      double dt, bool exact_linear_mean) const {
        FaceStep out;
        if (ice_model.usesExposedAreaFraction()) {
            // Exposed-area mode: d(phi)/dt = B - A f(phi), solved in closed form
            const double phi0 = 1.0 - conc_before;
            const ExposedAreaStep st =
                solveExposedAreaStep(phi0, A, B, ice_model.getExposedAreaGrainRatio(), dt);
            out.nonice_new = 1.0 - st.phi_end;
            out.mean_avail = st.mean_f;
            out.net_rate = A * ice_model.exposedAreaFraction(phi0) - B;
            return out;
        }
        if (exact_linear_mean) {
            // Closed form with f = 1 - c, y = A t and rate0 = B - A f0, the df/dt at the start:
            //   f(t) - f0 = rate0 t phi1(y),               phi1(y) = (1 - e^-y) / y
            //   int_0^t f = t [f0 + rate0 t psi(y)],       psi(y) = (y - 1 + e^-y) / y^2
            // These stay accurate when a facet barely emits (A t << 1 and B/A >> 1, as on
            // cold receiving facets), where c_eq - (c_eq - c0) e^-y carries a round-off of
            // order ulp(B/A). f is capped at 1 (pure ice), and deposition beyond that
            // overflows the layer.
            auto phi1 = [](double y) {
                return (y < 1e-8) ? 1.0 - 0.5 * y : -std::expm1(-y) / y;
            };
            auto psi = [](double y) {
                if (y < 1e-2) return 0.5 - y / 6.0 + y * y / 24.0 - y * y * y / 120.0 + y * y * y * y / 720.0;
                return (y + std::expm1(-y)) / (y * y);
            };
            const double f0 = 1.0 - conc_before;
            const double rate0 = B - A * f0;
            double nonice_new;
            if (A > 1e-30 && B <= 2.0 * A) {
                // |c_eq| <= 1, where c_eq - (c_eq - c0) e^-y is well conditioned. It is used
                // here so that the end state matches the trapezoid mode bit for bit.
                const double nonice_eq = 1.0 - B / A;
                nonice_new = nonice_eq - (nonice_eq - conc_before) * std::exp(-A * dt);
            } else {
                nonice_new = conc_before - rate0 * dt * phi1(A * dt);
            }
            double f_end = 1.0 - std::clamp(nonice_new, 0.0, 1.0);
            out.nonice_new = nonice_new;
            out.net_rate = A * (1.0 - conc_before) - B;
            if (rate0 == 0.0) {
                // Exact equilibrium: f is constant, and the trapezoid of the end points gives
                // the same mean as the trapezoid mode. A threshold on |df| here would make the
                // step mean discontinuous in B on nearly depleted facets and stall the
                // deposition solve.
                out.mean_avail = 0.5 * (f0 + f_end);
                return out;
            }
            double integral;
            if (nonice_new >= 0.0) {
                integral = dt * (f0 + rate0 * dt * psi(A * dt));
            } else {
                // f reaches 1 at t1 (rate0 > 0 and B > A there), then stays at 1.
                const double t1 = (A > 0.0) ? -std::log1p(-A * (1.0 - f0) / rate0) / A
                                            : (1.0 - f0) / rate0;
                integral = t1 * (f0 + rate0 * t1 * psi(A * t1)) + (dt - t1);
            }
            const double lo = std::min(f0, f_end), hi = std::max(f0, f_end);
            out.mean_avail = std::clamp(integral / dt, lo, hi);
            return out;
        }
        if (A > 1e-30) {
            double nonice_eq = 1.0 - B / A;
            double decay = std::exp(-A * dt);
            out.nonice_new = nonice_eq - (nonice_eq - conc_before) * decay;
        } else {
            // No emission: c falls linearly with deposition
            out.nonice_new = conc_before - B * dt;
        }
        double ice_frac_before = 1.0 - conc_before;
        double ice_frac_after = 1.0 - std::clamp(out.nonice_new, 0.0, 1.0);
        out.mean_avail = 0.5 * (ice_frac_before + ice_frac_after);
        out.net_rate = A * (1.0 - conc_before) - B;
        return out;
    }

    /**
     * @brief Advance the ice state over one step with deposition consistent with the step's emission.
     *
     * Without the lag barrier each facet follows dc/dt = A (1 - c) - B, with
     * A = pure-ice emission / (h rho_ice) and B = deposition / (h rho_ice) [s^-1], solved
     * in closed form for constant A and B (stepFace()). dc/dt vanishes at
     * c_eq = 1 - B/A, where the reduced emission balances deposition. With the lag
     * barrier the facet step is solveLagFaceStep() or solveGardenFaceStep().
     *
     * Deposition is the transport kernel output at cache time times a global scale per
     * source group (s_sub and s_sput, or one group without sputter transport), since the
     * kernel is linear in its source and its pattern is fixed until the next full
     * diurnal computation. Over the step B is held at the scale whose deposition equals
     * what the kernel retains from the step's own emission,
     *
     *     s_k S_k,base = sum_i a_i E_k,i <f_i>(B(s))   for each group k,
     *
     * with a_i the facet area, E_k,i the pure-ice potential of group k and <f_i> the
     * exact step-mean availability for that constant B. A scale held at its
     * start-of-step value would deposit more than the step emits whenever the
     * availability falls. Within the step the timing of deposition is replaced by its
     * mean, so the error in the pattern is of the order of the step's change in
     * emission, which computeSafeEpochCount() bounds and step refinement
     * (--max-superstep-epochs) reduces. Temperatures and the albedo-coupling refresh are
     * evaluated only at step boundaries. Every step closes its mass balance,
     * deposited_k = rho_k emitted_k with rho_k = D_k,base / S_k,base (sublimation:
     * 1 minus the Jeans and unscattered fractions, sputter: the non-escaping H2O share).
     *
     * The scales come from Newton iteration with a finite-difference Jacobian (one or
     * two unknowns, affine in s in the linear mode). All sums that feed the solve run in
     * facet order, so the result does not depend on the thread count. The step audit
     * throws above 1e-6 relative. A start-of-step scale that is already consistent
     * (constant availability) is kept unchanged. With superstep_consistent_deposition
     * false the deposition is held at its start-of-step value instead.
     *
     * @param ice_model      Ice layer model
     * @param ice_state      Ice layer state (modified)
     * @param face_areas     Facet areas [m^2]
     * @param epoch_duration Step length [s], one epoch or a super-step of several
     * @note Throws std::runtime_error if the cached deposition exceeds what its source
     *       can supply, or if the deposition solve or the step audit fails, and
     *       std::logic_error for an unsupported combination of modes.
     */
    void evolveEpoch(const IceLayerModel& ice_model,
                     IceLayerState& ice_state,
                     const std::vector<double>& face_areas,
                     double epoch_duration) {
        evolveEpochImpl(ice_model, ice_state, face_areas, epoch_duration, nullptr, nullptr);
    }

    /**
     * @brief Composition that evolveEpoch() would produce over epoch_duration, without changing the state.
     *
     * Same deposition solve and closed forms as evolveEpoch(). The state and the
     * statistics are left unchanged, apart from the prediction counters. With the lag
     * barrier nonice_out is the unchanged composition (in the garden mode the predicted
     * box composition) and lag_thickness_out, if given, the lag thickness at the end.
     *
     * @param ice_model         Ice layer model
     * @param ice_state         Ice layer state, not changed
     * @param face_areas        Facet areas [m^2]
     * @param epoch_duration    Step length [s]
     * @param nonice_out        Receives the predicted c per facet
     * @param solve_deposition  false holds deposition at its start-of-step scale
     * @param lag_thickness_out Receives the lag thickness at the end [m], or null
     */
    void predictConcentrations(const IceLayerModel& ice_model,
                               const IceLayerState& ice_state,
                               const std::vector<double>& face_areas,
                               double epoch_duration,
                               std::vector<double>& nonice_out,
                               bool solve_deposition = true,
                               std::vector<double>* lag_thickness_out = nullptr) {
        // solve_deposition = false holds deposition at its start-of-step scale instead
        // of solving for the consistent one. That is cheaper and enough for the albedo
        // step limiter, which needs only the direction the albedo is moving (the applied
        // step still solves it).
        predict_skip_solve_ = !solve_deposition;
        const EvolutionStatistics saved = stats_;
        nonice_out.resize(num_faces_);
        if (lag_thickness_out) lag_thickness_out->resize(num_faces_);
        evolveEpochImpl(ice_model, const_cast<IceLayerState&>(ice_state), face_areas, epoch_duration,
                        &nonice_out, lag_thickness_out);
        const long long evals = stats_.step_solver_evaluations - saved.step_solver_evaluations;
        stats_ = saved;
        stats_.prediction_evaluations += evals;
        ++stats_.predictions;
        predict_skip_solve_ = false;
    }

private:
    // Garden-mode pieces of evolveEpochImpl(), kept in separate functions (see there)
    /// solveGardenFaceStep() for facet i with deposition B over dt.
    GardenFaceStep gardenStepAt(const IceLayerModel& m, const IceLayerState& st, size_t i, double B,
                                double dt) const {
        const DiurnalAverages& d = *diurnal_avg_;
        const auto& lc = m.getLagConfig();
        const double w = d.hasSputterSplit() ? d.sput_w[i] : 1.0;
        const double Jp = d.base_sputtering_flux[i];
        return solveGardenFaceStep(d.base_sublimation_flux[i], w * Jp, (1.0 - w) * Jp, B,
                                   st.lag_thickness[i], st.frost_veneer[i], st.substrate_ice[i],
                                   st.lag_exposed_fraction[i], st.lag_beta[i], m.getLagBarrierLength(),
                                   lc.gardening ? lc.gardening_rate : 0.0, gardenVeneerRate(m), dt, lc.sputter_shield);
    }
    /// Number of substeps facet i needs over dt (gardenSubcycleSubsteps(), 1 = single call).
    int gardenSubcycleCount(const IceLayerModel& m, const IceLayerState& st, size_t i, double B,
                            double dt, bool* capped = nullptr) const {
        if (capped) *capped = false;
        if (!(config_.garden_subcycle_kappa > 0.0)) return 1;
        const DiurnalAverages& d = *diurnal_avg_;
        const auto& lc = m.getLagConfig();
        const double w = d.hasSputterSplit() ? d.sput_w[i] : 1.0;
        const double Js = d.base_sublimation_flux[i], Jp = d.base_sputtering_flux[i], f = st.lag_exposed_fraction[i];
        const double ap = (Js + (lc.sputter_shield ? w * Jp : 0.0)) * f;
        const double pu = ((1.0 - w) * Jp + (lc.sputter_shield ? 0.0 : w * Jp)) * f;
        const double ES = ap / (1.0 + st.lag_thickness[i] / m.getLagBarrierLength()) + pu;
        double S = 0.0;
        if (lc.gardening && st.box_c0.size() == num_faces_ && dt > 0.0) {
            const double dh = lc.gardenBoxDepth(st.lag_time + dt) - lc.gardenBoxDepth(st.lag_time);
            S = (1.0 - st.box_c0[i]) * layer_constants::ICE_DENSITY * dh / dt;
        }
        return gardenSubcycleSubsteps(config_.garden_subcycle_kappa, config_.garden_subcycle_cap,
                                      st.substrate_ice[i], st.frost_veneer[i], ES, B, S, dt, capped);
    }
    /// solveGardenFaceSubcycled() for facet i.
    GardenFaceStep gardenStepSubcycled(const IceLayerModel& m, const IceLayerState& st, size_t i, double B,
                                       double dt, int nsub, double& N_end, double& M_end) const {
        const DiurnalAverages& dv = *diurnal_avg_;
        const double w = dv.hasSputterSplit() ? dv.sput_w[i] : 1.0;
        const double Jp = dv.base_sputtering_flux[i];
        return solveGardenFaceSubcycled(m, dv.base_sublimation_flux[i], w * Jp, (1.0 - w) * Jp, B,
                                        st.lag_thickness[i], st.frost_veneer[i], st.substrate_ice[i],
                                        st.box_nonice_volume[i], st.lag_exposed_fraction[i], st.lag_beta[i],
                                        st.box_c0[i], st.lag_time, dt, nsub, N_end, M_end);
    }

    /// Deposition on facet i for the scales sc [kg m^-2 s^-1].
    double gardenDepAt(size_t i, const double* sc, bool two) const {
        const DiurnalAverages& d = *diurnal_avg_;
        return two ? d.base_deposition_sublimation_flux[i] * sc[0] + d.base_deposition_sputter_flux[i] * sc[1]
                   : d.base_deposition_flux[i] * sc[0];
    }
    /// Step-mean emission per facet for the scales sc, into the step buffers [kg s^-1].
    __attribute__((noinline)) void gardenEvaluate(const IceLayerModel& ice_model, const IceLayerState& ice_state,
                                                  const std::vector<double>& face_areas, double epoch_duration,
                                                  const double* sc, bool two, bool per_face) {
        const DiurnalAverages& d = *diurnal_avg_;
        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            const double B = gardenDepAt(i, sc, two);
            const int ns = gardenSubcycleCount(ice_model, ice_state, i, B, epoch_duration);
            double Nx, Mx;
            const GardenFaceStep st = (ns > 1)
                ? gardenStepSubcycled(ice_model, ice_state, i, B, epoch_duration, ns, Nx, Mx)
                : gardenStepAt(ice_model, ice_state, i, B, epoch_duration);
            const double g1 = (per_face && d.hasSputterSplit()) ? st.sputw_int * d.sput_tw[i]
                                                                : st.sputw_int + st.sputr_int;
            step_buffers_.emit_sub[i] = st.sub_int / epoch_duration * face_areas[i];
            step_buffers_.emit_sput[i] = g1 / epoch_duration * face_areas[i];
        }
    }
    /// End-of-step box composition and lag thickness for the scales s, state unchanged.
    __attribute__((noinline)) void gardenPredict(const IceLayerModel& ice_model, const IceLayerState& ice_state,
                                                 double epoch_duration, const double* s, bool two,
                                                 std::vector<double>& c_out, std::vector<double>* d_out) const {
        const double phi = ice_model.getLagConfig().lag_porosity;
        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            const double B = gardenDepAt(i, s, two);
            const int ns = gardenSubcycleCount(ice_model, ice_state, i, B, epoch_duration);
            if (ns > 1) {
                // A subcycled facet's prediction includes the step's entrainment, as its
                // applied step does. The single call below leaves it out, which for those
                // facets is less than kappa of their box ice.
                double Nx, Mx;
                const GardenFaceStep sx = gardenStepSubcycled(ice_model, ice_state, i, B, epoch_duration, ns, Nx, Mx);
                double c, fx, bx;
                ice_model.boxCompositionOf(Nx, Mx, c, fx, bx);
                c_out[i] = c;
                if (d_out) (*d_out)[i] = sx.d_end;
                continue;
            }
            const GardenFaceStep st = gardenStepAt(ice_model, ice_state, i, B, epoch_duration);
            const double N = ice_state.box_nonice_volume[i] - (1.0 - phi) * (st.d_end - ice_state.lag_thickness[i]);
            const double V = std::max(0.0, N) + st.M_end / layer_constants::ICE_DENSITY;
            c_out[i] = (V > 0.0) ? std::clamp(std::max(0.0, N) / V, 0.0, 1.0) : 1.0;
            if (d_out) (*d_out)[i] = st.d_end;
        }
    }
    /// Apply the garden step with the scales s to every facet and update the lag statistics.
    __attribute__((noinline)) void gardenApplyStep(const IceLayerModel& ice_model, IceLayerState& ice_state,
                                                   const std::vector<double>& face_areas, double epoch_duration,
                                                   const double* s, bool two, bool per_face, double& max_change) {
        const DiurnalAverages& d = *diurnal_avg_;
        auto dep_at = [&](size_t i, const double* sc) { return gardenDepAt(i, sc, two); };
        auto gStep = [&](size_t i, double B) { return gardenStepAt(ice_model, ice_state, i, B, epoch_duration); };
            if (lag_regime_.size() != num_faces_) lag_regime_.assign(num_faces_, 0);
            if (lag_change_.size() != num_faces_) lag_change_.assign(num_faces_, 0.0);
            if (garden_entrained_.size() != num_faces_) garden_entrained_.assign(num_faces_, 0.0);
            if (!stats_.lag_active) {
                double inv0 = 0.0;
                for (size_t i = 0; i < num_faces_; ++i) {
                    inv0 += (ice_state.substrate_ice[i] + ice_state.frost_veneer[i]) * face_areas[i];
                }
                stats_.lag_inventory_initial_mass = inv0;
                stats_.lag_active = true;
            }
            const auto& lc = ice_model.getLagConfig();
            const double t0 = ice_state.lag_time, t1 = t0 + epoch_duration;
            const double dh = lc.gardenBoxDepth(t1) - lc.gardenBoxDepth(t0);   // entrained column [m]
            const double phi = lc.lag_porosity, rho = layer_constants::ICE_DENSITY;
            long long sub_n = 0, sub_capped = 0;
            int sub_max = 0;
            #pragma omp parallel for reduction(+:sub_n,sub_capped) reduction(max:sub_max)
            for (size_t i = 0; i < num_faces_; ++i) {
                const double deposition = dep_at(i, s);
                const double avail_before = ice_model.getSublimationAvailability(ice_state, i);
                const double inv_before = ice_state.substrate_ice[i] + ice_state.frost_veneer[i];
                const double d_before = ice_state.lag_thickness[i];
                // A facet whose box turns over within the step is integrated in substeps,
                // with the entrainment and box composition updated inside the step. Every
                // other facet takes the single call.
                bool capped = false;
                const int ns = gardenSubcycleCount(ice_model, ice_state, i, deposition, epoch_duration, &capped);
                double N_sub = 0.0, M_sub = 0.0;
                const GardenFaceStep st = (ns > 1)
                    ? gardenStepSubcycled(ice_model, ice_state, i, deposition, epoch_duration, ns, N_sub, M_sub)
                    : gStep(i, deposition);
                if (ns > 1) { ++sub_n; sub_max = std::max(sub_max, ns); if (capped) ++sub_capped; }
                const double sput_int = st.sputw_int + st.sputr_int;
                ice_state.lag_thickness[i] = st.d_end;
                ice_state.frost_veneer[i] = st.mf_end;
                // Box: non-ice moves between box and lag as the lag changes, and gardening entrains
                // column material at the t = 0 composition c_0 (external supply, booked).
                const double c0 = ice_state.box_c0[i];
                const double entrained = (1.0 - c0) * rho * dh;
                if (ns > 1) {
                    ice_state.box_nonice_volume[i] = N_sub;
                    ice_state.substrate_ice[i] = M_sub;
                } else {
                    ice_state.box_nonice_volume[i] = std::max(0.0,
                        ice_state.box_nonice_volume[i] - (1.0 - phi) * (st.d_end - d_before)) + c0 * dh;
                    ice_state.substrate_ice[i] = st.M_end + entrained;
                }
                garden_entrained_[i] = entrained * face_areas[i];
                ice_model.updateBoxComposition(ice_state, i);
                ice_model.updateIceMass(ice_state, i);
                lag_regime_[i] = st.absorbing ? 4 : st.regime_end;
                lag_change_[i] = std::abs(ice_model.getSublimationAvailability(ice_state, i) - avail_before);
                concentration_change_rate_[i] = 0.0;
                ice_state.cumulative_sublimated[i] += st.sub_int;
                ice_state.cumulative_sputtered[i] += sput_int;
                ice_state.cumulative_deposited[i] += deposition * epoch_duration;
                step_buffers_.deposition[i] = deposition;
                step_buffers_.emit_sub[i] = st.sub_int / epoch_duration * face_areas[i];
                step_buffers_.emit_sput[i] = sput_int / epoch_duration * face_areas[i];
                if (per_face) {
                    const double tw = d.sput_tw[i], ew = d.sput_ew[i], er = d.sput_er[i];
                    const double k = face_areas[i] / epoch_duration;
                    step_buffers_.sput_transport[i] = st.sputw_int * tw * k;
                    step_buffers_.sput_escape[i] = (st.sputw_int * ew + st.sputr_int * er) * k;
                    step_buffers_.sput_reservoir[i] = (st.sputw_int * (1.0 - tw - ew) + st.sputr_int * (1.0 - er)) * k;
                }
                step_buffers_.dep_sub[i] = (two ? d.base_deposition_sublimation_flux[i] * s[0] : deposition)
                                           * face_areas[i];
                step_buffers_.dep_sput[i] = two ? deposition * face_areas[i] - step_buffers_.dep_sub[i] : 0.0;
                step_buffers_.overflow[i] = 0.0;
                const double booked = deposition * epoch_duration - st.sub_int - sput_int + entrained;
                const double inv_after = ice_state.substrate_ice[i] + ice_state.frost_veneer[i];
                step_buffers_.inventory_err[i] = std::abs((inv_after - inv_before) - booked) * face_areas[i];
            }
            ice_state.lag_time = t1;
            stats_.garden_subcycled_face_steps += sub_n;
            stats_.garden_subcycle_capped += sub_capped;
            stats_.garden_subcycle_max = std::max(stats_.garden_subcycle_max, sub_max);
            double inv = 0.0, ven = 0.0, dmax = 0.0, ent = 0.0;
            size_t over = 0;
            size_t rc[4] = {0, 0, 0, 0};
            size_t absorbing = 0;
            const double warn = lc.warn_thickness;
            for (size_t i = 0; i < num_faces_; ++i) {
                inv += (ice_state.substrate_ice[i] + ice_state.frost_veneer[i]) * face_areas[i];
                ven += ice_state.frost_veneer[i] * face_areas[i];
                ent += garden_entrained_[i];
                dmax = std::max(dmax, ice_state.lag_thickness[i]);
                if (ice_state.lag_thickness[i] > warn) ++over;
                if (lag_regime_[i] == 4) ++absorbing;
                ++rc[lag_regime_[i] == 4 ? 0 : std::clamp(lag_regime_[i], 0, 3)];
                max_change = std::max(max_change, lag_change_[i]);
            }
            stats_.lag_inventory_mass = inv;
            stats_.lag_veneer_mass = ven;
            stats_.lag_max_thickness = dmax;
            stats_.lag_faces_over_warn = over;
            stats_.garden_entrained_mass += ent;
            stats_.garden_absorbing_faces = absorbing;
            for (int k = 0; k < 4; ++k) stats_.lag_regime_count[k] = rc[k];
    }

    /// Shared body of evolveEpoch() and predictConcentrations(). With predict_only set
    /// the end-of-step composition goes there and the state is not changed.
    void evolveEpochImpl(const IceLayerModel& ice_model,
                         IceLayerState& ice_state,
                         const std::vector<double>& face_areas,
                         double epoch_duration,
                         std::vector<double>* predict_only,
                         std::vector<double>* predict_lag_d) {
        const DiurnalAverages& d = *diurnal_avg_;
        // Lag barrier (IceLayerModel::enableLagBarrier): the per-face step is
        // solveLagFaceStep, with separate sublimation and sputter emission.
        const bool lag = lagOn(ice_model, ice_state);
        const double ell = lag ? ice_model.getLagBarrierLength() : 0.0;
        if (lag && !config_.superstep_consistent_deposition) {
            throw std::logic_error("evolveEpoch: the lag barrier requires the step-consistent deposition");
        }
        // Garden mode: solveGardenFaceStep, the sputter split and the box.
        const bool garden = lag && ice_model.usesGardenMode();
        if (garden && d.sputter_transport && !d.perFaceSputter()) {
            throw std::logic_error("evolveEpoch: garden mode needs the per-face sputter composition "
                                   "(current parameter set); --sputter-legacy-params is not supported");
        }
        auto lagStep = [&](size_t i, double B) {
            return solveLagFaceStep(d.base_sublimation_flux[i], d.base_sputtering_flux[i], B,
                                    ice_state.lag_thickness[i], ice_state.frost_veneer[i],
                                    ice_state.substrate_ice[i], ice_state.lag_exposed_fraction[i],
                                    ice_state.lag_beta[i], ell, epoch_duration);
        };
        double max_ice_mass = ice_model.getMaxIceMassPerArea();
        const bool consistent = config_.superstep_consistent_deposition;
        const bool two = d.sputter_transport;
        double max_change = 0.0;
        double epoch_sublimated = 0.0, epoch_deposited = 0.0, epoch_sputtered = 0.0;
        step_buffers_.resize(num_faces_);

        // Source groups: 0 = sublimation (+ sputtering when it is not transported), 1 = sputter.
        // Group 1 is the sputter transport source: the gross, or (per-face composition,
        // sputtering parameters) the per-face transported share of it.
        const bool per_face = two && d.perFaceSputter();
        const double S_base[2] = {two ? d.total_base_sublimation : d.total_base_emission,
                                  two ? (per_face ? d.total_base_sputter_transport : d.total_base_sputter) : 0.0};
        auto w1 = [&](size_t i) { return per_face ? d.sputter_face_transport_frac[i] : 1.0; };
        const double D_base[2] = {two ? d.total_base_deposition_sub : d.total_base_deposition,
                                  two ? d.total_base_deposition_sput : 0.0};
        const bool active[2] = {S_base[0] > 1e-30, two && S_base[1] > 1e-30};
        double s[2] = {two ? d.deposition_scale_sub : d.deposition_scale_total,
                       two ? d.deposition_scale_sput : 0.0};
        auto dep_at = [&](size_t i, const double* sc) {
            return two ? d.base_deposition_sublimation_flux[i] * sc[0] + d.base_deposition_sputter_flux[i] * sc[1]
                       : d.base_deposition_flux[i] * sc[0];
        };

        // Step-mean emission per group for the deposition scales sc [kg s^-1], summed in facet order
        auto evaluate = [&](const double* sc, double* G) {
            if (garden) {
                gardenEvaluate(ice_model, ice_state, face_areas, epoch_duration, sc, two, per_face);
            } else if (lag) {
                #pragma omp parallel for
                for (size_t i = 0; i < num_faces_; ++i) {
                    const LagFaceStep st = lagStep(i, dep_at(i, sc));
                    step_buffers_.emit_sub[i] = st.sub_int / epoch_duration * face_areas[i];
                    step_buffers_.emit_sput[i] = st.sput_int / epoch_duration * w1(i) * face_areas[i];
                }
            } else {
            #pragma omp parallel for
            for (size_t i = 0; i < num_faces_; ++i) {
                const double bs = d.base_sublimation_flux[i], bp = d.base_sputtering_flux[i];
                const FaceStep st = stepFace(ice_model, ice_state.nonice_concentration[i],
                                             (bs + bp) / max_ice_mass, dep_at(i, sc) / max_ice_mass,
                                             epoch_duration, true);
                step_buffers_.emit_sub[i] = bs * st.mean_avail * face_areas[i];
                step_buffers_.emit_sput[i] = bp * w1(i) * st.mean_avail * face_areas[i];
            }
            }
            G[0] = G[1] = 0.0;
            for (size_t i = 0; i < num_faces_; ++i) G[0] += step_buffers_.emit_sub[i];
            for (size_t i = 0; i < num_faces_; ++i) G[1] += step_buffers_.emit_sput[i];
            if (!two) { G[0] += G[1]; G[1] = 0.0; }
            ++stats_.step_solver_evaluations;
        };
        auto residual = [&](const double* G, const double* sc, double* g) {
            for (int k = 0; k < 2; ++k) g[k] = active[k] ? G[k] / S_base[k] - sc[k] : 0.0;
        };
        auto converged_at = [&](const double* g, const double* sc) {
            for (int k = 0; k < 2; ++k) {
                if (active[k] && !(std::abs(g[k]) <= 1e-12 * std::max(sc[k], 1e-6))) return false;
            }
            return true;
        };
        auto gnorm = [](const double* g) { return std::max(std::abs(g[0]), std::abs(g[1])); };

        // The kernel cannot retain more than its source: rho_sub <= 1 (Jeans and
        // unscattered losses only), rho_sput <= the non-escaping H2O share.
        if (consistent) {
            const double rho_max[2] = {1.0, (two && !per_face) ? d.sputter_transport_share : 1.0};
            for (int k = 0; k < 2; ++k) {
                if (active[k] && D_base[k] > S_base[k] * rho_max[k] * (1.0 + 1e-6)) {
                    std::ostringstream m;
                    m << std::scientific << std::setprecision(6) << "evolveEpoch: cached deposition "
                      << D_base[k] << " kg/s exceeds its source's retainable share " << S_base[k] * rho_max[k]
                      << " kg/s (group " << k << ")";
                    throw std::runtime_error(m.str());
                }
            }
        }

        int iterations = 0;
        if (consistent && (active[0] || active[1]) && !(predict_only && predict_skip_solve_)) {
            double G[2], g[2];
            evaluate(s, G);
            residual(G, s, g);
            while (!converged_at(g, s)) {
                // Stagnation: the scale stops moving (a kink at the root). Accept when the
                // residual is far inside the 1e-6 step audit, and count it.
                if (iterations >= 8 && gnorm(g) <= 1e-8) {
                    ++stats_.step_solver_loose;
                    break;
                }
                if (++iterations > 40) {
                    std::ostringstream m;
                    m << std::scientific << std::setprecision(6)
                      << "evolveEpoch: step deposition scale did not converge in 40 Newton iterations"
                      << " (s = " << s[0] << ", " << s[1] << "; residual " << g[0] << ", " << g[1] << ")";
                    throw std::runtime_error(m.str());
                }
                // Finite-difference Jacobian of g (inactive groups: identity, g = 0).
                double J[2][2] = {{1.0, 0.0}, {0.0, 1.0}};
                for (int k = 0; k < 2; ++k) {
                    if (!active[k]) continue;
                    double sp[2] = {s[0], s[1]}, Gp[2], gp[2];
                    const double h = 1e-6 * std::max(s[k], 1e-3);
                    sp[k] += h;
                    evaluate(sp, Gp);
                    residual(Gp, sp, gp);
                    for (int j = 0; j < 2; ++j) J[j][k] = active[j] ? (gp[j] - g[j]) / h : (j == k ? 1.0 : 0.0);
                }
                // g_k = G_k/S_k - s_k decreases in s_k with slope in [-1, 0) (more
                // deposition, more ice, more emission, but never more than deposited).
                // A finite difference across a kink in the per-facet closed forms can
                // violate that. The group then falls back to the fixed-point slope -1.
                for (int k = 0; k < 2; ++k) {
                    if (active[k] && !(J[k][k] < 0.0 && J[k][k] >= -1.0 - 1e-6)) {
                        J[k][k] = -1.0;
                        J[k][1 - k] = 0.0;
                        ++stats_.step_solver_slope_fallbacks;
                    }
                }
                const double det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
                if (!(std::abs(det) > 0.0) || !std::isfinite(det)) {
                    throw std::runtime_error("evolveEpoch: singular Jacobian in the step deposition solve");
                }
                const double dx0 = (-g[0] * J[1][1] + g[1] * J[0][1]) / det;
                const double dx1 = (-g[1] * J[0][0] + g[0] * J[1][0]) / det;
                // Damped update. g is monotone and nearly affine, so damping only guards the clamps at s = 0.
                double lambda = 1.0, sn[2], Gn[2], gn[2];
                for (int ls = 0; ; ++ls) {
                    sn[0] = active[0] ? std::max(0.0, s[0] + lambda * dx0) : s[0];
                    sn[1] = active[1] ? std::max(0.0, s[1] + lambda * dx1) : s[1];
                    evaluate(sn, Gn);
                    residual(Gn, sn, gn);
                    if (gnorm(gn) < gnorm(g) || converged_at(gn, sn) || ls >= 30) break;
                    lambda *= 0.5;
                }
                s[0] = sn[0]; s[1] = sn[1]; g[0] = gn[0]; g[1] = gn[1];
            }
        }
        if (predict_only && garden) {
            gardenPredict(ice_model, ice_state, epoch_duration, s, two, *predict_only, predict_lag_d);
            return;
        }
        if (predict_only && lag) {
            // Prediction: the end-of-step lag thickness (the concentration is frozen).
            #pragma omp parallel for
            for (size_t i = 0; i < num_faces_; ++i) {
                (*predict_only)[i] = ice_state.nonice_concentration[i];
                if (predict_lag_d) (*predict_lag_d)[i] = lagStep(i, dep_at(i, s)).d_end;
            }
            return;
        }
        if (predict_only) {
            // Prediction: the end-of-step concentrations only (state untouched).
            #pragma omp parallel for
            for (size_t i = 0; i < num_faces_; ++i) {
                const double deposition = consistent ? dep_at(i, s) : d.avg_deposition_flux[i];
                const double A = (d.base_sublimation_flux[i] + d.base_sputtering_flux[i]) / max_ice_mass;
                const FaceStep st = stepFace(ice_model, ice_state.nonice_concentration[i], A,
                                             deposition / max_ice_mass, epoch_duration, consistent);
                (*predict_only)[i] = std::clamp(st.nonice_new, 0.0, layer_constants::MAX_NONICE_CONCENTRATION);
            }
            return;
        }
        stats_.step_solver_max_iterations = std::max(stats_.step_solver_max_iterations, iterations);
        ++stats_.steps_evolved;

        if (garden) {
            // A separate non-inlined function, so that the code generated for the lag
            // branch below, and its -ffast-math rounding, do not depend on the garden step
            gardenApplyStep(ice_model, ice_state, face_areas, epoch_duration, s, two, per_face, max_change);
        } else if (lag) {
            if (lag_regime_.size() != num_faces_) lag_regime_.assign(num_faces_, 0);
            if (lag_change_.size() != num_faces_) lag_change_.assign(num_faces_, 0.0);
            if (!stats_.lag_active) {
                double inv0 = 0.0;
                for (size_t i = 0; i < num_faces_; ++i) {
                    inv0 += (ice_state.substrate_ice[i] + ice_state.frost_veneer[i]) * face_areas[i];
                }
                stats_.lag_inventory_initial_mass = inv0;
                stats_.lag_active = true;
            }
            #pragma omp parallel for
            for (size_t i = 0; i < num_faces_; ++i) {
                const double deposition = dep_at(i, s);
                const double avail_before = ice_model.getSublimationAvailability(ice_state, i);
                const double inv_before = ice_state.substrate_ice[i] + ice_state.frost_veneer[i];
                const LagFaceStep st = lagStep(i, deposition);
                const double eff_sublimation = st.sub_int / epoch_duration;
                const double eff_sputtering = st.sput_int / epoch_duration;
                ice_state.lag_thickness[i] = st.d_end;
                ice_state.frost_veneer[i] = st.mf_end;
                ice_state.substrate_ice[i] = st.M_end;
                ice_model.updateIceMass(ice_state, i);
                lag_regime_[i] = st.regime_end;
                lag_change_[i] = std::abs(ice_model.getSublimationAvailability(ice_state, i) - avail_before);
                concentration_change_rate_[i] = 0.0;   // the concentration is frozen
                ice_state.cumulative_sublimated[i] += st.sub_int;
                ice_state.cumulative_sputtered[i] += st.sput_int;
                ice_state.cumulative_deposited[i] += deposition * epoch_duration;
                step_buffers_.deposition[i] = deposition;
                step_buffers_.emit_sub[i] = eff_sublimation * face_areas[i];
                step_buffers_.emit_sput[i] = eff_sputtering * face_areas[i];
                if (per_face) {
                    step_buffers_.sput_transport[i] = eff_sputtering * d.sputter_face_transport_frac[i] * face_areas[i];
                    step_buffers_.sput_escape[i] = eff_sputtering * d.sputter_face_escape_frac[i] * face_areas[i];
                    step_buffers_.sput_reservoir[i] = eff_sputtering * d.sputter_face_reservoir_frac[i] * face_areas[i];
                }
                step_buffers_.dep_sub[i] = (two ? d.base_deposition_sublimation_flux[i] * s[0] : deposition)
                                           * face_areas[i];
                step_buffers_.dep_sput[i] = two ? deposition * face_areas[i] - step_buffers_.dep_sub[i] : 0.0;
                // Deposition the substrate cannot take goes to the veneer: no overflow.
                step_buffers_.overflow[i] = 0.0;
                const double booked = deposition * epoch_duration - st.sub_int - st.sput_int;
                const double inv_after = ice_state.substrate_ice[i] + ice_state.frost_veneer[i];
                step_buffers_.inventory_err[i] = std::abs((inv_after - inv_before) - booked) * face_areas[i];
            }
            double inv = 0.0, ven = 0.0, dmax = 0.0;
            size_t over = 0;
            size_t rc[4] = {0, 0, 0, 0};
            const double warn = ice_model.getLagConfig().warn_thickness;
            for (size_t i = 0; i < num_faces_; ++i) {
                inv += (ice_state.substrate_ice[i] + ice_state.frost_veneer[i]) * face_areas[i];
                ven += ice_state.frost_veneer[i] * face_areas[i];
                dmax = std::max(dmax, ice_state.lag_thickness[i]);
                if (ice_state.lag_thickness[i] > warn) ++over;
                ++rc[std::clamp(lag_regime_[i], 0, 3)];
                max_change = std::max(max_change, lag_change_[i]);
            }
            stats_.lag_inventory_mass = inv;
            stats_.lag_veneer_mass = ven;
            stats_.lag_max_thickness = dmax;
            stats_.lag_faces_over_warn = over;
            for (int k = 0; k < 4; ++k) stats_.lag_regime_count[k] = rc[k];
        } else {
        #pragma omp parallel for reduction(max:max_change) \
            reduction(+:epoch_sublimated,epoch_deposited,epoch_sputtered)
        for (size_t i = 0; i < num_faces_; ++i) {
            double conc_before = ice_state.nonice_concentration[i];

            // Base (unscaled) emission rates and deposition
            double base_sublim = d.base_sublimation_flux[i];
            double base_sput = d.base_sputtering_flux[i];
            double deposition = consistent ? dep_at(i, s) : d.avg_deposition_flux[i];

            // dc/dt = A (1 - c) - B with A = (base_sublim + base_sput) / (h rho_ice) and
            // B = deposition / (h rho_ice) [s^-1]. For constant A and B
            // c(t) = c_eq - (c_eq - c0) exp(-A t) with c_eq = 1 - B/A. stepFace() also
            // covers the exposed-area mode, d(phi)/dt = B - A f(phi).
            double A = (base_sublim + base_sput) / max_ice_mass;
            double B = deposition / max_ice_mass;

            const FaceStep st = stepFace(ice_model, conc_before, A, B, epoch_duration, consistent);
            const double nonice_new = st.nonice_new;
            const double eff_sublimation = base_sublim * st.mean_avail;
            const double eff_sputtering = base_sput * st.mean_avail;

            // Area-weighted mass balance [kg s^-1]
            epoch_sublimated += eff_sublimation * face_areas[i];
            epoch_deposited += deposition * face_areas[i];
            epoch_sputtered += eff_sputtering * face_areas[i];

            // dc/dt at the start of the step, for computeSafeEpochCount()
            concentration_change_rate_[i] = st.net_rate;

            ice_state.nonice_concentration[i] = std::clamp(nonice_new, 0.0,
                layer_constants::MAX_NONICE_CONCENTRATION);

            ice_model.updateIceMass(ice_state, i);

            // Running totals per facet [kg m^-2]
            ice_state.cumulative_sublimated[i] += eff_sublimation * epoch_duration;
            ice_state.cumulative_sputtered[i] += eff_sputtering * epoch_duration;
            ice_state.cumulative_deposited[i] += deposition * epoch_duration;

            double change = std::abs(ice_state.nonice_concentration[i] - conc_before);
            max_change = std::max(max_change, change);

            // Super-step deposition audit terms, summed in face order below.
            step_buffers_.deposition[i] = deposition;
            step_buffers_.emit_sub[i] = eff_sublimation * face_areas[i];
            step_buffers_.emit_sput[i] = eff_sputtering * face_areas[i];
            if (per_face) {
                step_buffers_.sput_transport[i] = eff_sputtering * d.sputter_face_transport_frac[i] * face_areas[i];
                step_buffers_.sput_escape[i] = eff_sputtering * d.sputter_face_escape_frac[i] * face_areas[i];
                step_buffers_.sput_reservoir[i] = eff_sputtering * d.sputter_face_reservoir_frac[i] * face_areas[i];
            }
            step_buffers_.dep_sub[i] = (two ? (consistent ? d.base_deposition_sublimation_flux[i] * s[0]
                                                          : d.avg_deposition_sublimation_flux[i])
                                            : deposition) * face_areas[i];
            step_buffers_.dep_sput[i] = two ? deposition * face_areas[i] - step_buffers_.dep_sub[i] : 0.0;
            // Ice inventory: the state change must equal (deposition - emission) x dt,
            // except deposition that overflows a pure-ice face.
            const double dphi = conc_before - ice_state.nonice_concentration[i];
            const double booked = (B - A * st.mean_avail) * epoch_duration;
            const bool pure_ice_end = (ice_state.nonice_concentration[i] <= 0.0);
            const double over = (pure_ice_end && booked > dphi) ? booked - dphi : 0.0;
            step_buffers_.overflow[i] = over * max_ice_mass * face_areas[i];
            step_buffers_.inventory_err[i] = std::abs(booked - over - dphi) * max_ice_mass * face_areas[i];
        }
        }

        // Facet-order (reproducible) sums of the step: Gs, Gp, Ds, Dp [kg s^-1], and
        // over, inv_err [kg] over the step
        double Gs = 0.0, Gp = 0.0, Ds = 0.0, Dp = 0.0, over = 0.0, inv_err = 0.0;
        double Gc = 0.0, Ge = 0.0, Gr = 0.0;  // per-facet sputter fates [kg s^-1]
        if (per_face) {
            for (size_t i = 0; i < num_faces_; ++i) {
                Gc += step_buffers_.sput_transport[i];
                Ge += step_buffers_.sput_escape[i];
                Gr += step_buffers_.sput_reservoir[i];
            }
        }
        for (size_t i = 0; i < num_faces_; ++i) {
            Gs += step_buffers_.emit_sub[i];
            Gp += step_buffers_.emit_sput[i];
            Ds += step_buffers_.dep_sub[i];
            Dp += step_buffers_.dep_sput[i];
            over += step_buffers_.overflow[i];
            inv_err += step_buffers_.inventory_err[i];
        }
        if (consistent) {   // always true with the lag barrier (see the top of this function)
            // Statistics from the facet-order sums, since the OpenMP reductions above vary
            // at about 1e-16 from run to run
            epoch_sublimated = Gs;
            epoch_sputtered = Gp;
            epoch_deposited = Ds + Dp;
        }

        // Step conservation audit: deposited = retained share of what
        // the step emitted, per group.
        const double rho0 = active[0] ? D_base[0] / S_base[0] : 0.0;
        const double rho1 = active[1] ? D_base[1] / S_base[1] : 0.0;
        const double emitted = Gs + Gp;
        const double retained = two ? rho0 * Gs + rho1 * (per_face ? Gc : Gp) : rho0 * emitted;
        // A group with deposition but no source at cache time is an external supply. It
        // occurs only in synthetic setups, since the kernel conserves its source. It is
        // reported with a warning and kept out of the audit.
        const double external = ((!active[0] && D_base[0] > 0.0) ? Ds : 0.0) +
                                ((!active[1] && D_base[1] > 0.0) ? Dp : 0.0);
        if (external > 0.0 && stats_.total_external_deposition_mass == 0.0) {
            std::cerr << "WARNING: deposition with no cached source (external supply, "
                      << std::scientific << std::setprecision(3) << external
                      << " kg/s); it is excluded from the step conservation audit and reported as "
                      << "external deposition" << std::fixed << std::endl;
        }
        stats_.total_external_deposition_mass += external * epoch_duration;
        const double deposited = Ds + Dp - external;
        const double step_residual = deposited - retained;
        const double step_rel = (emitted > 0.0) ? step_residual / emitted
                              : (deposited > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
        const double inv_rel = (emitted > 0.0) ? inv_err / (emitted * epoch_duration) : 0.0;
        stats_.superstep_consistent = consistent;
        stats_.last_step_residual_rel = step_rel;
        stats_.max_step_residual_rel = std::max(stats_.max_step_residual_rel, std::abs(step_rel));
        stats_.max_inventory_error_rel = std::max(stats_.max_inventory_error_rel, inv_rel);
        stats_.total_step_residual_mass += step_residual * epoch_duration;
        stats_.total_not_redeposited_mass += (emitted - retained) * epoch_duration;
        stats_.total_layer_overflow_mass += over;      // already [kg] over the step
        stats_.total_inventory_error_mass += inv_err;  // already [kg] over the step
        stats_.last_step_scale_sub = s[0];
        stats_.last_step_scale_sput = s[1];
        stats_.step_audit_count++;
        if (consistent && !(std::abs(step_rel) <= 1e-6)) {
            std::ostringstream m;
            m << std::scientific << std::setprecision(6)
              << "evolveEpoch: step conservation audit failed: deposited " << deposited
              << " kg/s vs retained emission " << retained << " kg/s (emitted " << emitted
              << "), residual " << step_rel << " relative (limit 1e-6)";
            throw std::runtime_error(m.str());
        }

        stats_.max_concentration_change = max_change;
        stats_.total_sublimated_mass += epoch_sublimated * epoch_duration;
        stats_.total_deposited_mass += epoch_deposited * epoch_duration;
        stats_.total_sputtered_mass += epoch_sputtered * epoch_duration;

        // Net surface mass loss = sublimation + sputtering - deposition. With the sputter
        // accounting this is escape + atmospheric reservoir + Jeans, minus the super-step
        // lag. total_escaped_mass accumulates its positive part.
        double epoch_net_loss = epoch_sublimated + epoch_sputtered - epoch_deposited;
        stats_.total_escaped_mass += std::max(0.0, epoch_net_loss) * epoch_duration;

        // Rates of the step, for the convergence test and diagnostics
        stats_.sublimation_rate = epoch_sublimated;
        stats_.deposition_rate = epoch_deposited;
        stats_.sputtering_rate = epoch_sputtered;
        stats_.net_mass_loss_rate = epoch_net_loss;

        double total_emission = epoch_sublimated + epoch_sputtered;
        stats_.flux_imbalance_fraction = (total_emission > 1e-30)
            ? std::abs(total_emission - epoch_deposited) / total_emission
            : 0.0;

        if (d.sputter_transport && consistent) {
            // Deposition is the retained share of the step's own sources, so the term not
            // redeposited from sublimation is (1 - rho_sub) x sublimated and the lag is the
            // audit residual.
            stats_.total_sublimation_jeans_mass += (1.0 - rho0) * Gs * epoch_duration;
            stats_.total_superstep_lag_mass += step_residual * epoch_duration;
            stats_.sputter_redeposited_rate = Dp;
            stats_.sublimation_deposition_rate = Ds;
            stats_.sputter_escaped_rate = per_face ? Ge : d.sputter_escape_share * epoch_sputtered;
            stats_.sputter_reservoir_rate = per_face ? Gr : d.sputter_reservoir_share * epoch_sputtered;
            stats_.total_sputter_redeposited_mass += Dp * epoch_duration;
            stats_.total_sputter_escaped_mass += stats_.sputter_escaped_rate * epoch_duration;
            stats_.total_sputter_reservoir_mass += stats_.sputter_reservoir_rate * epoch_duration;
        } else if (d.sputter_transport) {
            // Legacy deposition mode: the same diagnostics from the start-of-step
            // deposition, in a separate pass that leaves the reductions above unchanged
            double dep_sput = 0.0, dep_sub = 0.0, s0 = 0.0;
            for (size_t i = 0; i < num_faces_; ++i) {
                dep_sput += d.avg_deposition_sputter_flux[i] * face_areas[i];
                dep_sub += d.avg_deposition_sublimation_flux[i] * face_areas[i];
                s0 += d.avg_sublimation_flux[i] * face_areas[i];  // start of step
            }
            // Deposition from sublimation had the step followed the step-mean source.
            const double dep_sub_mean = (s0 > 0.0) ? dep_sub * (epoch_sublimated / s0) : 0.0;
            const double lag_rate = (dep_sub - dep_sub_mean)
                + (dep_sput - d.sputter_transport_share * epoch_sputtered);
            stats_.total_sublimation_jeans_mass += (epoch_sublimated - dep_sub_mean) * epoch_duration;
            stats_.total_superstep_lag_mass += lag_rate * epoch_duration;
            stats_.sputter_redeposited_rate = dep_sput;
            stats_.sublimation_deposition_rate = dep_sub;
            stats_.sputter_escaped_rate = d.sputter_escape_share * epoch_sputtered;
            stats_.sputter_reservoir_rate = d.sputter_reservoir_share * epoch_sputtered;
            stats_.total_sputter_redeposited_mass += dep_sput * epoch_duration;
            stats_.total_sputter_escaped_mass += stats_.sputter_escaped_rate * epoch_duration;
            stats_.total_sputter_reservoir_mass += stats_.sputter_reservoir_rate * epoch_duration;
        }

        // Converged when (a) the largest change of c is below convergence_threshold, or
        // (b) the flux imbalance is below flux_convergence_threshold and the largest change
        // of c is below 1e-4
        stats_.converged = (max_change < config_.convergence_threshold)
            || (stats_.flux_imbalance_fraction < config_.flux_convergence_threshold
                && max_change < 1e-4);
    }

public:
    /// Deposition per facet that the last evolveEpoch() step used [kg m^-2 s^-1]: the
    /// step-consistent value, or the start-of-step value in the legacy mode.
    const std::vector<double>& getStepDepositionFlux() const { return step_buffers_.deposition; }

    /// Lag barrier: regime of each facet at the end of the last step (0 substrate,
    /// 1 recycling, 2 veneer, 3 none, 4 absorbing d = 0 in the garden mode). Empty before the first step.
    const std::vector<int>& getLagRegime() const { return lag_regime_; }

    /**
     * @brief Update the epoch count, elapsed time and composition statistics after a step.
     * @param ice_model      Ice layer model
     * @param ice_state      Ice layer state
     * @param epoch_duration Length of one epoch [s]
     * @param epoch_count    Number of epochs advanced (more than 1 for a super-step)
     */
    void updateStatistics(const IceLayerModel& ice_model,
                          const IceLayerState& ice_state,
                          double epoch_duration,
                          int epoch_count = 1) {
        stats_.current_epoch += epoch_count;
        stats_.elapsed_time_years += (epoch_duration * epoch_count) / timescale_constants::SECONDS_PER_YEAR;

        double max_conc = 0.0, total_conc = 0.0;
        size_t with_ice = 0, depleted = 0;

        for (size_t i = 0; i < num_faces_; ++i) {
            double conc = ice_state.nonice_concentration[i];
            max_conc = std::max(max_conc, conc);
            total_conc += conc;

            if (ice_model.hasIce(ice_state, i)) {
                with_ice++;
            } else {
                depleted++;
            }
        }

        stats_.max_nonice_concentration = max_conc;
        stats_.mean_nonice_concentration = total_conc / num_faces_;
        stats_.faces_with_ice = with_ice;
        stats_.faces_depleted = depleted;
    }

    /// Current statistics.
    const EvolutionStatistics& getStatistics() const { return stats_; }

    /// Diurnal means and cached potentials, for export and analysis.
    const DiurnalAverages& getDiurnalAverages() const { return *diurnal_avg_; }
    DiurnalAverages& getMutableDiurnalAverages() { return *diurnal_avg_; }

    /**
     * @brief Turn on the sputter accounting. Call before the first epoch.
     *
     * The shares are fractions of the gross sputtered mass: transported (non-escaping
     * H2O), escaping, and reservoir (non-escaping O2 + H2).
     *
     * @param transport_share Non-escaping H2O share, transported
     * @param escape_share    Escaping share
     * @param reservoir_share Non-escaping O2 + H2 share
     * @note Throws std::invalid_argument unless all are >= 0 and they sum to 1 within 1e-12.
     */
    void setSputterPartition(double transport_share, double escape_share, double reservoir_share) {
        const double sum = transport_share + escape_share + reservoir_share;
        if (!(std::abs(sum - 1.0) <= 1e-12) || transport_share < 0.0 || escape_share < 0.0 ||
            reservoir_share < 0.0) {
            throw std::invalid_argument("setSputterPartition: shares must be >= 0 and sum to 1 (sum = " +
                                        std::to_string(sum) + ")");
        }
        diurnal_avg_->sputter_transport = true;
        diurnal_avg_->sputter_transport_share = transport_share;
        diurnal_avg_->sputter_escape_share = escape_share;
        diurnal_avg_->sputter_reservoir_share = reservoir_share;
        stats_.sputter_partition_active = true;
    }

    /// Totals [kg s^-1] and relative closures of sputterFluxAudit().
    struct SputterAudit {
        double gross = 0.0, transport_source = 0.0, redeposited = 0.0, escaped = 0.0, reservoir = 0.0;
        double sublimation = 0.0, deposition = 0.0, deposition_from_sublimation = 0.0;
        double closure_rel = 0.0;       // |gross - (redeposited + escaped + reservoir)| / gross
        double transport_rel = 0.0;     // |transport_source - redeposited| / transport_source
        double dep_excess_rel = 0.0;    // (deposition - sublimation - transport_source) / (sublimation + transport_source)
    };
    /**
     * @brief Global sputter mass audit of the current flux state [kg s^-1].
     *
     * gross = redeposited + escaped + reservoir must close within 1e-6 relative (the
     * caller checks and throws). redeposited is taken from the deposition field, the
     * kernel output after rescaling. dep_excess_rel tests that deposition does not
     * exceed sublimation plus the sputter transport source.
     *
     * @param face_areas Facet areas [m^2]
     * @return Audit totals and relative closures.
     */
    SputterAudit sputterFluxAudit(const std::vector<double>& face_areas) const {
        SputterAudit a;
        const auto& d = *diurnal_avg_;
        for (size_t i = 0; i < num_faces_; ++i) {
            a.gross += d.avg_sputtering_flux[i] * face_areas[i];
            a.redeposited += d.avg_deposition_sputter_flux[i] * face_areas[i];
            a.sublimation += d.avg_sublimation_flux[i] * face_areas[i];
            a.deposition += d.avg_deposition_flux[i] * face_areas[i];
            a.deposition_from_sublimation += d.avg_deposition_sublimation_flux[i] * face_areas[i];
        }
        if (d.perFaceSputter()) {
            for (size_t i = 0; i < num_faces_; ++i) {
                const double g = d.avg_sputtering_flux[i] * face_areas[i];
                a.transport_source += d.sputter_face_transport_frac[i] * g;
                a.escaped += d.sputter_face_escape_frac[i] * g;
                a.reservoir += d.sputter_face_reservoir_frac[i] * g;
            }
        } else {
            a.transport_source = d.sputter_transport_share * a.gross;
            a.escaped = d.sputter_escape_share * a.gross;
            a.reservoir = d.sputter_reservoir_share * a.gross;
        }
        if (a.gross > 0.0) {
            a.closure_rel = std::abs(a.gross - (a.redeposited + a.escaped + a.reservoir)) / a.gross;
        }
        if (a.transport_source > 0.0) {
            a.transport_rel = std::abs(a.transport_source - a.redeposited) / a.transport_source;
        }
        const double src = a.sublimation + a.transport_source;
        if (src > 0.0) a.dep_excess_rel = (a.deposition - src) / src;
        return a;
    }

    /// Settings.
    const MultiTimescaleConfig& getConfig() const { return config_; }
    /// Replace the settings.
    void setConfig(const MultiTimescaleConfig& config) { config_ = config; }

    /// dc/dt of a facet at the start of the last step [s^-1], 0 out of range.
    double getConcentrationChangeRate(size_t face_idx) const {
        return (face_idx < concentration_change_rate_.size()) ? concentration_change_rate_[face_idx] : 0.0;
    }

    /// Print a one-line progress bar with the elapsed time, largest c and flux imbalance to standard error.
    void printProgress() const {
        if (!config_.show_progress) return;

        int epoch = stats_.current_epoch;
        int total = config_.num_epochs;
        double pct = 100.0 * epoch / total;
        double years = stats_.elapsed_time_years;

        // Progress bar, 30 characters wide
        const int bar_width = 30;
        int filled = static_cast<int>(bar_width * epoch / total);
        std::string bar(filled, '=');
        if (filled < bar_width) bar += '>';
        bar.resize(bar_width, ' ');

        // Elapsed time in hours, days, years, kyr or Myr
        std::string years_str;
        if (years < 1e-3) {
            years_str = std::to_string(static_cast<int>(years * 365.25 * 24)) + " hr";
        } else if (years < 1.0) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << (years * 365.25) << " days";
            years_str = oss.str();
        } else if (years < 1000.0) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(1) << years << " yr";
            years_str = oss.str();
        } else if (years < 1e6) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << (years / 1000.0) << " kyr";
            years_str = oss.str();
        } else {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << (years / 1e6) << " Myr";
            years_str = oss.str();
        }

        // Format concentration
        std::string conc_str;
        double conc_pct = stats_.max_nonice_concentration * 100.0;
        {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << conc_pct << "%";
            conc_str = oss.str();
        }

        // Format flux imbalance
        std::string flux_str;
        {
            double flux_pct = stats_.flux_imbalance_fraction * 100.0;
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << flux_pct << "%";
            flux_str = oss.str();
        }

        std::cerr << "\r[" << bar << "] "
                  << std::setw(5) << std::fixed << std::setprecision(1) << pct << "% | "
                  << "Epoch " << std::setw(5) << epoch << "/" << total << " | "
                  << std::setw(10) << years_str << " | "
                  << "nonice: " << std::setw(8) << conc_str << " | "
                  << "flux: " << std::setw(7) << flux_str
                  << "   " << std::flush;
    }

    /// Clear the accumulators, rates and statistics for a new run. The cached potentials persist.
    void reset() {
        diurnal_avg_->reset();
        std::fill(concentration_change_rate_.begin(), concentration_change_rate_.end(), 0.0);
        stats_ = EvolutionStatistics();
    }
};

} // namespace exosphere
} // namespace ptm

#endif // MULTITIMESCALE_EVOLUTION_H
