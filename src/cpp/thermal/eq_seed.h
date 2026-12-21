/**
 * @file eq_seed.h
 * @brief Initial temperature profile for spin-up, shared by all solver paths.
 *
 * Each column starts from the cycle-mean steady state of its own forcing:
 * a surface temperature anchored to the facet's mean absorbed flux, and below
 * it the conductive profile that carries the interior heat flow Qb. The
 * diurnal wave is not included. It decays with the relaxation time of the top
 * layers, about one period, so leaving it out costs about one cycle of
 * spin-up, while the deep column needs far longer. In the default Physical
 * mode every solver path (CPU scalar, CPU SIMD batch, GPU) seeds with
 * eqSeedColumn(), so all paths start from the same state.
 */
#ifndef THERMAL_EQ_SEED_H
#define THERMAL_EQ_SEED_H

#include <cstddef>
#include <string>
#include <vector>

#include "conductivity_model.h"
#include "../constants/stefan_boltzmann.h"

namespace thermal {

/// Seed used by a run (thermal.spinup_seed).
enum class EqSeedMode {
    Physical,  ///< eqSeedColumn() on every path, analytic pre-conditioner off (default)
    Legacy     ///< each path's earlier initial profile, analytic pre-conditioner on
};

/// Parse "physical" or "legacy", or the aliases "default", "perface" and
/// "historical". Case, '_', '-' and spaces are ignored, and an empty string
/// gives Physical. Returns false and leaves out unchanged for any other name,
/// so the caller can stop with an error.
bool parseEqSeedMode(const std::string& s, EqSeedMode& out);

/// Name of a seed mode: "physical" or "legacy".
inline const char* eqSeedModeName(EqSeedMode m) {
    return (m == EqSeedMode::Legacy) ? "legacy" : "physical";
}

/**
 * @brief Surface temperature the conductive profile is anchored to (thermal.seed_anchor).
 *
 * In steady state the surface balance fixes the fourth moment,
 * eps sigma <T^4> = <F> + Qb, so T_w = ((<F> + Qb)/(eps sigma))^(1/4) equals
 * <T^4>^(1/4). The conductive profile needs the cycle mean <T>, and
 * <T> <= <T^4>^(1/4) (Jensen's inequality), with equality only when T(t) is
 * constant. T_w is therefore exact on dark facets and too warm on lit ones.
 *
 * The lumped anchor replaces the half-space below the surface by a substrate
 * at T_d = <T(t)> coupled through a conductance G:
 *
 *     eps sigma T(t)^4 + G T(t) = F(t) + Qb + G T_d.
 *
 * Each sample is independent, so T_d is the root of a scalar equation
 * (eqSeedLumpedAnchor()). G -> 0 gives the zero-inertia limit
 * T_c = <((F + Qb)/(eps sigma))^(1/4)> and G -> infinity gives T_w. G is
 * chosen so that the linearized temperature variance of the lumped model
 * equals that of the layered half-space under this facet's forcing spectrum
 * P_n (n >= 1):
 *
 *     (h + G)^2 = sum_n P_n / sum_n [P_n/(h^2 + sqrt(2) h A_n + A_n^2)],
 *     A_n = Gamma_eff sqrt(n omega),  h = 4 eps sigma T_d^3,
 *
 * with omega = 2 pi/span_s, G = max(0, sqrt(...) - h) and Gamma_eff from
 * eqSeedGammaEff() at omega. The
 * denominator is |h + A_n e^(i pi/4)|^2, the half-space response at
 * frequency n omega. h and Gamma_eff depend on T_d, so G and T_d are iterated
 * together to a fixed point. Where the closure does not apply, the seed uses
 * T_w and EqSeedAnchorStatus gives the reason.
 */
enum class EqSeedAnchor {
    Lumped,  ///< lumped-substrate anchor T_d (default)
    Warm     ///< T_w
};

/// Parse "lumped" or "warm", or the aliases "default" and "derived" (Lumped)
/// and "warmbracket", "t4" and "legacy" (Warm). An empty string gives Lumped.
/// Returns false and leaves out unchanged for any other name.
bool parseEqSeedAnchor(const std::string& s, EqSeedAnchor& out);

/// Name of an anchor: "lumped" or "warm".
inline const char* eqSeedAnchorName(EqSeedAnchor a) {
    return (a == EqSeedAnchor::Warm) ? "warm" : "lumped";
}

/// Outcome of the anchor for one facet. The anchor was used when
/// eqSeedAnchorRan() is true. For every other status the seed uses T_w.
enum class EqSeedAnchorStatus {
    WarmRequested = 0,        ///< thermal.seed_anchor: warm
    NoForcingSeries,          ///< no forcing series given (e.g. point mode)
    Lumped,                   ///< the lumped anchor was used
    ZeroSwing,                ///< F(t) constant, or no variance resolved: T_d = T_w, T_w kept
    LumpedInputLimited,       ///< anchor used, on fewer than input_limited_lit_samples lit samples
    LumpedTwoTimescale,       ///< anchor used, but much of the forcing variance is below the diurnal frequency
    FallbackTwoTimescale,     ///< as above, with refuse_two_timescale set
    FallbackRadiationCoupled, ///< F depends on neighbor temperatures
    FallbackLatentHeat,       ///< a phase change is in the surface balance
    FallbackNonUniformSamples,///< samples are not evenly spaced
    FallbackFewLitSamples,    ///< fewer than min_lit_samples samples with F > 0
    FallbackShortSpan,        ///< span_s <= 0, or span_s < 0.9 cycle_s
    FallbackBadProperties,    ///< a non-finite flux sample, or no valid Gamma_eff (cp <= 0, k <= 0)
    FallbackNotConverged      ///< the iteration did not converge, or T_d left [T_c, T_w]
};

/// Text name of an anchor status, as written in the seed dump.
const char* eqSeedAnchorStatusName(EqSeedAnchorStatus s);

/// True when the lumped anchor was used.
inline bool eqSeedAnchorRan(EqSeedAnchorStatus s) {
    return s == EqSeedAnchorStatus::Lumped ||
           s == EqSeedAnchorStatus::LumpedInputLimited ||
           s == EqSeedAnchorStatus::LumpedTwoTimescale;
}

/**
 * @brief Forcing series of one facet, for the lumped anchor.
 *
 * Optional. Without it the anchor is T_w. The samples are all the anchor knows
 * of F(t), so a shadow edge that falls between two samples is not resolved.
 * EqSeedResult::n_samples reports the sample count for that reason.
 */
struct EqSeedForcing {
    /// Absorbed flux samples [W m^-2], evenly spaced in time, sample i at
    /// flux[i*stride]. Must be composed as the solver's own forcing.
    const double* flux   = nullptr;
    std::size_t   stride = 1;
    int           n_samples = 0;
    /// Duration covered by the samples, n_samples dt [s]. The spectrum treats
    /// the series as periodic with this period, so bin n is the angular
    /// frequency 2 pi n/span_s.
    double        span_s  = 0.0;
    /// Diurnal period [s]. Used only to detect two-timescale forcing and a
    /// span shorter than a cycle. 0 disables both tests.
    double        cycle_s = 0.0;

    /// Heat capacity cp(T) = cp0 + sum_j cp_coeff[j] T^(j+1) [J kg^-1 K^-1]
    /// (Hayne et al., 2017, Eq. A6), from Planet::cp0 and Planet::cpCoeff.
    /// Needed for Gamma_eff.
    double        cp0        = 0.0;
    const double* cp_coeff   = nullptr;
    int           n_cp_coeff = 0;

    /// Set by the caller when the closure does not apply.
    bool radiation_coupled = false;  ///< F depends on neighbor temperatures
    bool latent_heat       = false;  ///< a phase change is in the surface balance
    /// The spectrum assumes evenly spaced samples. A caller with an uneven time
    /// base sets this, and the anchor is not used.
    bool nonuniform_samples = false;

    /// Largest fraction of the forcing variance below the diurnal frequency
    /// before the facet is classed two-timescale. The fraction is reported in
    /// EqSeedResult::subdiurnal_variance_fraction.
    double max_subdiurnal_variance_fraction = 0.05;
    /// Use T_w for a two-timescale facet (thermal.seed_anchor_refuse_two_timescale).
    /// Off by default, because T_w is usually further from the cycle mean than
    /// the lumped anchor even then.
    bool   refuse_two_timescale = false;
    /// Fewest samples with F > 0 for the anchor to be used. 0 (the default)
    /// sets no minimum. With 1-3 lit samples the forcing shape is not resolved,
    /// but T_w is much warmer than the cycle mean on such grazing facets, so
    /// they are reported as LumpedInputLimited and the anchor is still used.
    int    min_lit_samples = 0;
    /// Lit-sample count below which the facet is reported as
    /// LumpedInputLimited. The anchor is still used.
    int    input_limited_lit_samples = 4;
};

/// Inputs of eqSeedColumn() for one facet.
struct EqSeedInput {
    /// Time mean of the facet's absorbed flux over the forcing span [W m^-2],
    /// composed as the caller's solver composes it. Including the mean indirect
    /// flux lets a facet warmed only by its neighbors seed above the floor.
    double mean_absorbed_flux = 0.0;
    double Qb                 = 0.0;    ///< interior heat flow of the facet [W m^-2]
    double emissivity         = 0.95;
    /// Stefan-Boltzmann constant [W m^-2 K^-4]. Must equal the value in the
    /// surface boundary condition, or the seed is anchored where the
    /// boundary condition will not hold it.
    double sigma              = ptm::kStefanBoltzmann;

    const double* z   = nullptr;        ///< node depths [m], n values, z[0] = 0
    const double* kc  = nullptr;        ///< contact conductivity k_c(z) [W m^-1 K^-1], n values
    const double* rho = nullptr;        ///< bulk density [kg m^-3], n values. Used by the
                                        ///< Martinez law, Gamma_eff and the depth profile.
    int           n   = 0;

    double            R350 = 0.0;       ///< chi/350^3 [K^-3] (Hayne et al., 2017, Eq. A4), 0 for no T^3 term
    ConductivityModel cond = ConductivityModel::Hayne2017;

    /// Zero-thermal-inertia estimate of the cycle-mean surface temperature
    /// [K], mean_t(((F(t) + Qb)/(eps sigma))^(1/4)) over the same span as
    /// mean_absorbed_flux, supplied by the caller. Only written to the seed
    /// dump. T_w is the infinite-inertia limit. 0 if not supplied.
    double mean_inst_radeq_T = 0.0;

    /// Anchor to use. Read only when forcing is given.
    EqSeedAnchor anchor = EqSeedAnchor::Lumped;
    /// Forcing series of the facet. Null gives the anchor T_w.
    const EqSeedForcing* forcing = nullptr;
};

/// Summary and diagnostics of one seed. The solver uses only the profile.
struct EqSeedResult {
    double T_surface = 0.0;   ///< T(z = 0) [K]
    double T_deep    = 0.0;   ///< T(z = z_max) [K]
    bool   clamped_low  = false;   ///< surface raised to ABSOLUTE_ZERO_K

    // Anchor diagnostics
    EqSeedAnchorStatus anchor_status = EqSeedAnchorStatus::NoForcingSeries;
    /// Anchor temperature [K] before the ABSOLUTE_ZERO_K bound applied to
    /// T_surface. The two differ only below 2.7 K.
    double T_anchor = 0.0;
    double T_warm = 0.0;      ///< T_w = ((<F> + Qb)/(eps sigma))^(1/4), infinite-inertia limit [K]
    double T_cold = 0.0;      ///< T_c = <((F + Qb)/(eps sigma))^(1/4)>, zero-inertia limit [K]
    double G      = 0.0;      ///< matched substrate conductance [W m^-2 K^-1]
    double gamma_eff = 0.0;   ///< Gamma_eff = |Y(omega)|/sqrt(omega) [J m^-2 K^-1 s^-1/2]
    double subdiurnal_variance_fraction = 0.0;  ///< forcing variance below the diurnal frequency, fraction
    int    n_samples     = 0; ///< forcing samples the anchor used
    /// Span and cycle the anchor used [s]. Callers should report these rather
    /// than recompute them. On the CPU scalar path the caller's time vector
    /// is not the per-facet series the anchor received.
    double span_s        = 0.0;
    double cycle_s       = 0.0;
    int    n_lit_samples = 0;
    int    anchor_iterations = 0;  ///< (G, T_d) fixed-point passes

    /// True when the depth profile was integrated in Kirchhoff form with the
    /// fourth-moment term (see eqSeedColumn()). False when the conductive
    /// profile dT/dz = Qb/k(T) was used: with the T_w anchor, with the
    /// Martinez conductivity law, or with chi = 0.
    bool   kirchhoff_profile = false;
    /// R4 W(0), the correction at the surface in Kirchhoff form [K]. 0 when
    /// the correction was not applied.
    double kirchhoff_surface_offset = 0.0;
};

/**
 * @brief Cycle-mean steady temperature profile of one column, for the spin-up seed.
 *
 * The surface temperature is the anchor: T_w = ((<F> + Qb)/(eps sigma))^(1/4),
 * or the lumped anchor T_d when the forcing series is given (EqSeedAnchor).
 * With Qb in the balance, a facet that is never lit seeds at the geothermal
 * floor T_geo = (Qb/(eps sigma))^(1/4) that the solver applies.
 *
 * Below the surface the cycle-mean conducted flux equals Qb. With the T_w
 * anchor, or for the Martinez conductivity law, the profile is integrated as
 * dT/dz = Qb/k(T, z), with k at the shallower node of each layer as in the
 * solver's stencil.
 *
 * When the lumped anchor was used and k = k_c(z) (1 + R350 T^3) (Hayne et al.,
 * 2017, Eq. A4), the profile is integrated in Kirchhoff form instead. With
 * G(T) = T + R4 T^4 and R4 = R350/4, the cycle-mean flux is k_c d<G>/dz, so
 * <G> grows linearly in integral dz/k_c. Writing W(z) = <T^4> - <T>^4,
 *
 *     G(<T(z)>) = G(T_d) + R4 W(0) + Qb integral_0^z dz'/k_c - R4 W(z),
 *     W(0) = T_w^4 - T_d^4,  W(z) = W(0) d(z),
 *     d(z) = sum_n Q_n exp(-2 sqrt(n) zeta(z)) / sum_n Q_n,
 *     Q_n = P_n / |h + Gamma_eff sqrt(n omega) e^(i pi/4)|^2,
 *     zeta(z) = integral_0^z dz'/delta,  delta = sqrt(2 k/(rho cp omega)),
 *
 * and each node is inverted with eqSeedKirchhoffGInv(). Bin n of the forcing
 * has skin depth delta/sqrt(n), so its variance decays as exp(-2 sqrt(n) zeta).
 * With the T_w anchor W(0) = 0, so the plain profile is the same result. With
 * Qb = 0 and chi > 0 the column is not isothermal: <G> is constant, so <T>
 * rises with depth as the wave decays.
 *
 * Negative and NaN values of <F> and Qb are taken as 0. A value of +infinity
 * is not caught. A layer with non-positive k or thickness adds no temperature
 * step. In the Kirchhoff form the profile is held constant from that node down.
 *
 * @param in     Facet forcing, column and anchor settings
 * @param T_out  Profile [K], in.n values (output). May be null for the summary only.
 * @return Surface and bottom temperatures and anchor diagnostics.
 */
EqSeedResult eqSeedColumn(const EqSeedInput& in, double* T_out);

// The functions below are used by eqSeedColumn() and exposed for unit tests of
// their limits.

/**
 * @brief Lumped-substrate anchor T_d [K] for a given conductance G.
 *
 * Solves eps sigma T_i^4 + G T_i = F_i + Qb + G T_d for every sample, with
 * T_d = <T_i>, by Newton iteration on T_d. Each sample quartic is solved for
 * the deviation u_i = T_i - T_d, so the limit G -> infinity stays well
 * conditioned. G = 0 gives T_c = <((F + Qb)/(eps sigma))^(1/4)> and
 * G -> infinity gives T_w = ((<F> + Qb)/(eps sigma))^(1/4).
 *
 * @param F           Absorbed flux samples [W m^-2], sample i at F[i*stride].
 *                    Negative and NaN values are taken as 0.
 * @param stride      Sample stride
 * @param n           Number of samples, > 0
 * @param Qb          Interior heat flow [W m^-2], negative taken as 0
 * @param eps         Infrared emissivity
 * @param sigma       Stefan-Boltzmann constant [W m^-2 K^-4]
 * @param G           Substrate conductance [W m^-2 K^-1], negative taken as 0
 * @param T_warm_out  If not null, receives T_w [K]
 * @param T_cold_out  If not null, receives T_c [K]
 * @param iters_out   If not null, receives the Newton iteration count, or -1
 *                    if the tolerance was not reached
 * @return T_d [K], or a value < 0 if F is null, n <= 0, eps sigma <= 0, or
 *         T_w or T_d is not finite.
 */
double eqSeedLumpedAnchor(const double* F, std::size_t stride, int n,
                          double Qb, double eps, double sigma, double G,
                          double* T_warm_out, double* T_cold_out,
                          int* iters_out);

/// Kirchhoff transform G(T) = integral_0^T g(s) ds = T + R4 T^4 [K] for
/// k = k_c g(T) with g(T) = 1 + 4 R4 T^3 (Hayne et al., 2017, Eq. A4, with
/// R4 = R350/4). Returns T unchanged when R4 <= 0.
inline double eqSeedKirchhoffG(double T, double R4) {
    if (!(R4 > 0.0)) return T;
    return T + R4 * (T * T) * (T * T);
}

/// Inverse of eqSeedKirchhoffG(): the T [K] with T + R4 T^4 = G. The left side
/// is increasing and convex in T and exceeds G at T = G, so Newton iteration
/// from T = G decreases monotonically to the root. Returns G unchanged when
/// R4 <= 0 or G <= 0.
double eqSeedKirchhoffGInv(double G, double R4);

/// One-sided power spectrum P[0..n/2] of the real series x[i*stride],
/// normalized so that sum_{k>=1} P[k] is the variance of x (divided by n).
/// P[0] is set to 0. Any n: radix-2 FFT when n is a power of two, Bluestein's
/// algorithm otherwise.
void eqSeedOneSidedPower(const double* x, std::size_t stride, int n,
                         std::vector<double>& P_out);

/**
 * @brief Equivalent thermal inertia Gamma_eff = |Y(omega)|/sqrt(omega) of the layered column.
 *
 * Y is the surface admittance from the transmission-line recursion, upward from
 * the deepest layer, which is taken as semi-infinite:
 *
 *     Y_j = Yl_j (Y_{j+1} + Yl_j tanh(g_j d_j)) / (Yl_j + Y_{j+1} tanh(g_j d_j)),
 *     Yl_j = k_j g_j,  g_j = sqrt(i omega rho_j cp/k_j),
 *
 * with d_j the layer thickness and k_j, rho_j the means of the two bounding
 * nodes. Every layer is at temperature T_ref. For a uniform column
 * Gamma_eff = sqrt(k rho cp).
 *
 * @param in      Column (z, kc, rho, n, R350, cond)
 * @param fc      Supplies cp(T)
 * @param omega   Angular frequency [rad s^-1], > 0
 * @param T_ref   Temperature for k and cp [K]
 * @return Gamma_eff [J m^-2 K^-1 s^-1/2], or a value < 0 if n < 2, z is null,
 *         omega <= 0, cp(T_ref) <= 0, or no layer has k > 0, rho > 0 and
 *         positive thickness.
 */
double eqSeedGammaEff(const EqSeedInput& in, const EqSeedForcing& fc,
                      double omega, double T_ref);

/**
 * @brief Length of the legacy analytic pre-conditioner, nyearseq round(year/day), in diurnal cycles.
 *
 * With nyearseq = 2 this is 24 on the Moon, 2 on Europa and 2 on Mercury
 * (year/day = 0.5, which rounds to 1). The result is at least one cycle: when
 * the solar day is more than twice the year, round(year/day) is 0, and the
 * function returns 1 with a message instead. The driver's
 * cpuAnalyticSeedCycles() calls this function, so the two cannot differ.
 *
 * @param planet_day_s   Solar day [s]
 * @param planet_year_s  Orbital period [s]
 * @param nyearseq       Multiplier, > 0
 * @return Cycles, or 0 if planet_day_s <= 0 or nyearseq <= 0.
 */
double analyticSeedCyclesFromPeriods(double planet_day_s, double planet_year_s,
                                     int nyearseq);

/**
 * @brief Length of the CPU analytic pre-conditioner, in diurnal cycles.
 *
 * The pre-conditioner integrates clear-sky analytic forcing (no topography,
 * shadowing or indirect flux) before the real forcing. It changes the
 * per-facet seed, so it is off in Physical mode. Legacy mode uses
 * analyticSeedCyclesFromPeriods().
 *
 * @param mode             Seed mode
 * @param explicit_cycles  thermal.analytic_seed_cycles: >= 0 to use this many,
 *                         < 0 to follow the mode
 * @param planet_day_s     Solar day [s]
 * @param planet_year_s    Orbital period [s]
 * @param nyearseq         Multiplier for legacy mode
 * @return Cycles. A caller that receives a nonzero value prints it.
 */
double analyticSeedCycles(EqSeedMode mode, double explicit_cycles,
                          double planet_day_s, double planet_year_s,
                          int nyearseq);

/**
 * @brief Inputs of the seasonal correction of the seed (thermal.seed_seasonal).
 *
 * A seed built from one window of forcing describes the column that window
 * would produce if it repeated. At high latitude the deep column instead holds
 * the seasonal cycle (annual skin depth 0.1-0.2 m), so more spin-up of the
 * window forcing converges to the wrong state. The correction replaces the
 * mean and seasonal part of the profile with the periodic seasonal solution.
 *
 * In Kirchhoff form, G = T + R4 T^4, the conducted flux is k_c dG/dz, so on
 * seasonal time scales the column is a diffusion problem in G. The year is
 * sampled at K phases of NS samples (one diurnal cycle each). For each phase
 * the lumped anchor gives the quasi-static surface potential
 * g_k = T_d + R4 T_w^4 and, from a flux-shifted anchor, the local conductance
 * H_k = dm/dg (m the phase mean flux). The periodic surface potential g_s
 * then solves
 *
 *     g_s,k = g_qs,k(m_k - q_k),  q = C g_s,
 *
 * where q is the heat flux into storage and C is the circulant with
 * eigenvalues Y_n, the admittance in G of this facet's layered column with an
 * insulated bottom (Y_0 = 0). The system is solved linearized with H_k, then
 * by Newton passes on the exact anchor. At depth the state is
 * H(z) = <g_s> + sum_n 2 Re(g_n Phi_n(z) e^(i w_n tau)), with Phi_n the
 * transmission-line depth transfer and g_n the harmonics of g_s. The
 * conductive term Qb integral dz/k_c is already in the base seed. The seed is shifted in G by
 * H(z) - g_base, where g_base = G(T_0) + R4 W(0) is the base seed's own
 * surface potential, so the base anchor is replaced and its diurnal structure
 * kept.
 */
struct EqSeedSeasonal {
    int    K  = 0;              ///< seasonal phases, evenly spaced over period_s, >= 4
    int    NS = 0;              ///< samples per phase, evenly spaced over cycle_s, >= 4
    double period_s = 0.0;      ///< seasonal period [s]
    double cycle_s  = 0.0;      ///< diurnal cycle [s], the span of one phase
    double tau_seed_s = 0.0;    ///< seed epoch minus the center of phase 0 [s]
    /// K*NS absorbed-flux samples [W m^-2], phase-major, without indirect flux
    const float* flux = nullptr;
    /// Optional mean absorbed indirect flux per phase [W m^-2], K values
    const float* q_phase = nullptr;
    int newton = 2;             ///< Newton passes on the exact anchor after the linear solve
};

/// Outcome of the seasonal correction.
struct EqSeedSeasonalResult {
    bool        applied = false;
    const char* why     = "not attempted";  ///< reason when not applied, "" when applied
    /// <g_s> [K]. eqSeedSeasonalApplyState() reports H at the deepest node instead.
    double g_mean = 0.0;
    double g_base = 0.0;        ///< surface potential of the base seed [K]
    double dG_surface = 0.0;    ///< correction in G at z = 0 [K]
    double dG_deep    = 0.0;    ///< correction in G at z_max [K]
};

/**
 * @brief Apply the seasonal correction to a seed profile.
 *
 * T_inout must be the profile eqSeedColumn(in, ...) returned with base.
 * in.forcing supplies cp(T), and in.z, in.kc, in.rho the column.
 *
 * @param in       Column and forcing
 * @param base     Result of eqSeedColumn() for this profile
 * @param s        Seasonal forcing
 * @param T_inout  Profile [K], in.n values, corrected in place
 * @return applied = false, with why set and T_inout unchanged, for the
 *         Martinez conductivity law, missing inputs, K or NS below 4, a
 *         singular system, or a non-finite or sub-floor result.
 */
EqSeedSeasonalResult eqSeedSeasonalApply(const EqSeedInput& in, const EqSeedResult& base,
                                         const EqSeedSeasonal& s, double* T_inout);

/// Seasonal state of a facet in Kirchhoff form at the seed epoch,
/// H(z) = <g_s> + sum_n 2 Re(g_n Phi_n(z) e^(i w_n tau)) [K], in.n values in H_out.
/// It does not depend on the base seed, so it can be computed once and applied
/// to later seeds of the same facet with eqSeedSeasonalApplyState(). Returns
/// applied = false in the same cases as eqSeedSeasonalApply(), with H_out
/// unchanged.
EqSeedSeasonalResult eqSeedSeasonalState(const EqSeedInput& in, const EqSeedSeasonal& s, double* H_out);

/// Apply a state from eqSeedSeasonalState(): shift T_inout in G by
/// H(z) - g_base, with g_base the base seed's surface potential. If the
/// largest change is below min_correction_K [K], T_inout is left unchanged and
/// why = "below min correction". g_mean is reported as H at the deepest node.
EqSeedSeasonalResult eqSeedSeasonalApplyState(const EqSeedInput& in, const EqSeedResult& base,
                                              const double* H, double min_correction_K,
                                              double* T_inout);

/**
 * @brief Per-facet seed dump, for comparing solver paths.
 *
 * Enabled by the environment variable PTM_DUMP_SEED=<path.csv>. Each facet has
 * a preallocated row written once, so no locking is needed. The CSV is written
 * at the end of the run, and two solver paths seed alike when their files
 * agree. With PTM_DUMP_SEED_ALL=1 every seeding pass is kept, as
 * <path>.<tag>.<pass>.
 */
class EqSeedRecorder {
public:
    static EqSeedRecorder& instance();

    bool enabled() const { return enabled_; }
    /// Size the row array. May be called again, and only grows it.
    void reserve(std::size_t n_faces);
    /// Record one facet. Facets beyond the reserved size are not recorded.
    void record(std::size_t face, const EqSeedInput& in, const EqSeedResult& r);
    /// Write the CSV. Does nothing when disabled or empty.
    void write(const std::string& tag) const;

private:
    EqSeedRecorder();
    struct Row {
        double mean_flux = 0.0, Qb = 0.0, T_surf = 0.0, T_deep = 0.0;
        double T_lowinertia = 0.0;
        double T_warm = 0.0, T_cold = 0.0, G = 0.0, gamma_eff = 0.0;
        int    n_samples = 0;
        EqSeedAnchorStatus anchor_status = EqSeedAnchorStatus::NoForcingSeries;
        bool   kirchhoff = false;
        double kirch_offset = 0.0;
        bool   set = false;
    };
    bool             enabled_ = false;
    std::string      path_;
    mutable std::vector<Row> rows_;
};

}  // namespace thermal

#endif  // THERMAL_EQ_SEED_H
