/**
 * @file eq_certificate.h
 * @brief Spin-up estimate before equilibration and convergence certificate after it.
 *
 * The estimate (eqEstimateSpinup) predicts the number of cycles a column needs
 * to reach a target accuracy, from the slowest time constant tau1 of the
 * discrete column. The certificate (eqCertifyColumn) tests at the end of
 * equilibration whether the cycle-mean heat flux below the forced layer equals
 * the interior heat flow. Both are in kelvin and use the same tau1. Neither
 * changes solver state, so output files are the same with them on or off.
 * Results are reported separately for dark and illuminated facets, because a
 * mesh-wide statistic is dominated by dark facets that barely change.
 */
#ifndef THERMAL_EQ_CERTIFICATE_H
#define THERMAL_EQ_CERTIFICATE_H


#include <cstddef>
#include <iosfwd>
#include <mutex>
#include <vector>
#include "../constants/stefan_boltzmann.h"

namespace thermal {

/// True unless the environment sets PTM_EQ_CERTIFICATE=0. Read once per process.
bool eqCertificateEnabled();

/**
 * @brief Slowest relaxation time tau1 of the discrete column [s].
 *
 * tau1 = 1/lambda_min of the generalized symmetric tridiagonal eigenproblem
 * G x = lambda C x. G holds the link conductances k_i/dz_i, with k at the
 * shallower node as in the solver's stencil, plus the linearized radiative
 * loss h_rad = 4 eps sigma T0^3 at the surface node (T0 = max(T[0], 1 K)). The
 * bottom is insulated. C holds the node heat capacities rho cp times half the
 * adjacent layer thicknesses. Three inverse iterations from a uniform vector
 * and a Rayleigh quotient give lambda_min to a relative error of about 1e-5.
 *
 * @param z      Node depths [m], increasing, n values
 * @param T      Node temperatures [K]
 * @param k      Node conductivities [W m^-1 K^-1]
 * @param rho    Node densities [kg m^-3]
 * @param cp     Node heat capacities [J kg^-1 K^-1]
 * @param n      Number of nodes, >= 3
 * @param eps    Infrared emissivity
 * @param sigma  Stefan-Boltzmann constant [W m^-2 K^-4]
 * @return tau1 [s], or a value <= 0 for a degenerate column.
 */
double eqColumnTau1(const double* z, const double* T, const double* k,
                    const double* rho, const double* cp, int n,
                    double eps, double sigma);

/// Column and target for eqEstimateSpinup(). Arrays have n values, node 0 at the surface.
struct EqSpinupInput {
    const double* z = nullptr, *T = nullptr, *k = nullptr;   // [m], seed temperatures [K], [W m^-1 K^-1]
    const double* rho = nullptr, *cp = nullptr;              // [kg m^-3], [J kg^-1 K^-1]
    int    n = 0;
    double Qb = 0.0, eps = 0.95, sigma = ptm::kStefanBoltzmann;  // [W m^-2], -, [W m^-2 K^-4]
    double P  = 0.0;             // diurnal period [s]
    double target_K = 0.1;       // requested accuracy [K]
    // Arithmetic floor of the solver path [K]. No number of cycles reaches a
    // target below it.
    double precision_floor_K = 0.0;
};

/// Spin-up estimate for one column.
struct EqSpinupResult {
    double tau1        = 0.0;    // slowest relaxation time [s]
    double tau1_cycles = 0.0;    // tau1/P
    double E0          = 0.0;    // largest departure of the seed from its own conductive profile [K]
    double n_req       = 0.0;    // cycles needed: (tau1/P) ln(E0/target_K), 0 if E0 <= target_K
    bool   unreachable = false;  // target below the path's arithmetic floor (n_req not set)
    bool   valid       = false;
};

/**
 * @brief Number of cycles a column needs to reach target_K.
 *
 * The seed error is assumed to decay as E0 exp(-t/tau1), so
 * n_req = (tau1/P) ln(E0/target_K). E0 is the largest departure of the seed
 * from the steady conductive profile T(z) = T[0] + Qb integral dz/k, anchored
 * at the seed's own surface temperature. The estimate therefore covers growth
 * of the interior gradient, not change of the surface temperature.
 *
 * @return valid = false if the column is degenerate, n < 3, P <= 0 or
 *         target_K <= 0.
 */
EqSpinupResult eqEstimateSpinup(const EqSpinupInput& in);

/**
 * @brief Collects spin-up estimates by population and prints the run summary.
 *
 * Dark facets (zero forcing) and illuminated facets are reported separately.
 * Columns that could not be scored are counted, not dropped. add() may be
 * called from parallel threads.
 */
class EqSpinupCensus {
public:
    /// @param P                           Diurnal period [s]
    /// @param target_K                    Requested accuracy [K]
    /// @param precision_floor_K           Arithmetic floor of the solver path [K]
    /// @param seconds_per_cycle_estimate  Wall-clock time per cycle [s], <= 0 if unknown
    EqSpinupCensus(double P, double target_K, double precision_floor_K,
                   double seconds_per_cycle_estimate);
    /// Add one column. zero_forcing puts it in the dark population.
    void add(const EqSpinupResult& r, bool zero_forcing);
    /// Print the summary, comparing the estimate with n_configured, the cycles
    /// the run will integrate. A shortfall at the 95th percentile is also
    /// written to stderr as a warning. Returns false if nothing was added.
    bool report(std::ostream& os, double n_configured) const;
private:
    struct Bin {
        long long n = 0, unreachable = 0, invalid = 0;
        std::vector<double> n_req, tau1_cycles, E0;
    };
    Bin zero_, forced_;
    mutable std::mutex m_;   // add() is called from an OpenMP loop
    double P_, target_K_, floor_K_, sec_per_cycle_;
    static void line(std::ostream& os, const char* label, const Bin& b,
                     double sec_per_cycle);
};

// Convergence certificate
//
// The tested quantity is the flux residual at a cut depth z_c,
//
//     r_c = qbar_c - Qb  [W m^-2],
//
// where qbar_c is the cycle-mean upward heat flux across the cut and Qb is the
// interior heat flow. In a periodic steady state the two are equal at every
// depth below the forced layer, because no layer below stores heat over a
// cycle. r_c is computed from the spatial gradient of the state and not from
// changes between cycles, so a column whose float32 temperatures have stopped
// changing before reaching equilibrium still fails it.
//
// The residual is converted to kelvin for each observable:
//
//     diurnal maximum:  E = |r_c|/h with h = 4 eps sigma T_max^3
//     diurnal minimum:  E = |r_c|/h with h = 4 eps sigma T_min^3
//     diurnal mean:     E = |r_c|/h with h the harmonic cycle mean of
//                       4 eps sigma T0(t)^3. The arithmetic mean would
//                       understate E, because the displacement is largest where
//                       h is smallest. Without the harmonic mean the bracket
//                       4 eps sigma T_min^3 <= h <= 4 eps sigma T_max^3 is used.
//     deep layers:      E_deep = |r_c| tau1/C_below, with C_below the heat
//                       capacity per unit area below the cut. This is an
//                       estimate of the deep error, not a bound.
//
// The cut is at z_c = min(5 delta_ref, z_max/2), where delta_ref is the skin
// depth of the longest forcing period. Five skin depths attenuate that period
// by e^-5 (0.7%). The z_max/2 limit keeps the cut away from the bottom node,
// and EqCut::clamped reports when it applies.
//
// The certificate tests self-consistency only. A column driven by the wrong
// Qb, or held at a temperature floor, can pass. eqQbFromState() gives the Qb
// the state carries so that it can be printed next to the configured value.
//
// Sign convention: z increases downward and q is the upward heat flux, so a
// settled column has q = +Qb at every link below the forced layer.

/**
 * @brief Upward heat flux across each link of the column [W m^-2].
 *
 * q[j] = k[j] (T[j+1] - T[j])/(z[j+1] - z[j]), with k at the shallower node as
 * in the solver's Crank-Nicolson stencil (Profile::update_T()).
 *
 * @param z      Node depths [m], increasing
 * @param T      Node temperatures [K]
 * @param k      Node conductivities [W m^-1 K^-1]
 * @param n      Number of nodes, >= 3
 * @param q_out  Upward flux [W m^-2], n - 1 values (output)
 * @return False if n < 3, an input is null or the grid is not increasing.
 */
bool eqInterfaceFlux(const double* z, const double* T, const double* k, int n,
                     double* q_out);

/**
 * @brief Interior heat flow carried by a state [W m^-2], from its bottom boundary condition.
 *
 * Inverts the bottom condition of botTemp(),
 * T[n-1] = T[n-2] + Qb (z[n-1] - z[n-2])/k[n-2], with k of the bottom link
 * taken at its shallower node. The residual is then scored against the heat
 * flow the column was integrated with, which can differ from the configured
 * value.
 *
 * @param z  Node depths [m], increasing
 * @param T  Node temperatures [K]
 * @param k  Node conductivities [W m^-1 K^-1]
 * @param n  Number of nodes
 * @return Qb [W m^-2], or a value <= 0 for a degenerate column.
 * @note States written by versions whose bottom condition used k[n-1] read
 *       back as Qb k[n-2]/k[n-1].
 */
double eqQbFromState(const double* z, const double* T, const double* k, int n);

/**
 * @brief Diurnal skin depth the depth grid was built on, z_max/grid_b [m].
 *
 * The grid generators place the bottom at b skin depths, so the skin depth
 * follows from the grid to within the overshoot of the last layer. Scale by
 * sqrt(P/P_diurnal) for another period. The skin depth from the state's own
 * surface diffusivity is not used: cp falls steeply at low temperature, so on
 * a cold facet it gives a skin depth several times larger and a cut at a
 * different depth on every facet.
 *
 * @param z       Node depths [m]
 * @param n       Number of nodes
 * @param grid_b  Grid depth in skin depths (Config::b)
 * @return delta_0 [m], or a value <= 0 if n < 2, grid_b <= 0 or z_max <= 0.
 */
double eqGridSkinDepth(const double* z, int n, int grid_b);

/// Cut depth chosen by eqChooseCut().
struct EqCut {
    int    j        = -1;     // link index: the cut is between nodes j and j+1, -1 if none
    double z        = 0.0;    // z[j], depth of the cut [m]
    double z_target = 0.0;    // min(5 delta_ref, z_max/2) before moving to a node [m]
    double n_delta  = 0.0;    // z/delta_ref
    bool   clamped  = false;  // z_max/2 was the smaller (fewer than 5 skin depths)
    bool   shallow  = false;  // fewer than 2 skin depths: the residual there is
                              // forcing, not equilibration error
};

/**
 * @brief Cut for the certificate: the first node at or below min(5 delta_ref, z_max/2).
 *
 * The link index is limited to 1..n-3. The bottom link n-2 is excluded,
 * because the bottom boundary condition makes its flux equal Qb in every state.
 *
 * @param z          Node depths [m]
 * @param n          Number of nodes
 * @param delta_ref  Skin depth of the reference forcing period [m]
 * @return The cut, with j = -1 if n < 4, delta_ref <= 0 or z_max <= 0.
 */
EqCut eqChooseCut(const double* z, int n, double delta_ref);

/// Verdict for one observable. Indeterminate means the inputs cannot decide.
enum class EqVerdict { NotScored = 0, Pass, Fail, Indeterminate };
/// "PASS", "FAIL", "INDETERMINATE" or "NOT SCORED".
const char* eqVerdictName(EqVerdict v);

/// Column, observables and flux provenance for eqCertifyColumn(). Arrays have n values.
struct EqCertifyInput {
    // Column as the solver built it, and the state T [K] under test
    const double *z = nullptr, *T = nullptr, *k = nullptr;
    const double *rho = nullptr, *cp = nullptr;
    int    n = 0;

    // Optional cycle-mean link fluxes [W m^-2], n - 1 values. Used instead of
    // the flux computed from T.
    const double* qbar = nullptr;

    double Qb    = -1.0;                    // interior heat flow [W m^-2], < 0 for eqQbFromState()
    double eps   = 0.95;
    double sigma = ptm::kStefanBoltzmann;   // [W m^-2 K^-4]

    double P_ref     = 0.0;   // longest forcing period [s]
    double delta_ref = 0.0;   // skin depth of P_ref [m], required (> 0). See
                              // eqGridSkinDepth() for why there is no default.
    double tau1      = -1.0;  // [s], < 0 for eqColumnTau1()
    double target_K  = 0.1;   // [K]

    // Surface observables. Each is scored only if its input is given.
    double T_max      = 0.0;  // cycle maximum surface temperature [K]
    // Cycle minimum surface temperature [K]. h = 4 eps sigma T^3 is smallest
    // at T_min, so a given flux residual moves T_min the most.
    double T_min      = 0.0;
    double h_harmonic = 0.0;  // harmonic cycle mean of 4 eps sigma T0^3 [W m^-2 K^-1]
    double h_lower    = 0.0;  // lower bound on h, e.g. from T_min [W m^-2 K^-1]
    double h_upper    = 0.0;  // upper bound on h, e.g. from T_max [W m^-2 K^-1]

    // Provenance of the flux. A single state is not a cycle mean. One of these
    // makes the flux exact or bounded:
    //   q_is_cycle_mean      qbar was averaged over whole cycles
    //   no_periodic_forcing  the surface forcing is constant
    //   q_phase_bound > 0    bound on the periodic part of the flux [W m^-2]
    // With none of them the residual is bracketed by [0, inf) and every
    // verdict is Indeterminate.
    bool   q_is_cycle_mean     = false;
    bool   no_periodic_forcing = false;
    double q_phase_bound       = 0.0;

    // T was read from a checkpoint, whose temperatures are float32 on every
    // solver path (thermal_state_io.h). The cut gradient is then quantized, and
    // the result reports the resulting floor (q_quant, E_floor).
    bool   T_is_float32 = false;
};

/// Certificate for one column.
struct EqCertifyResult {
    bool   valid = false;
    EqCut  cut;

    double Qb_used       = 0.0;   // heat flow the residual is scored against [W m^-2]
    double Qb_from_state = 0.0;   // heat flow carried by the state (eqQbFromState()) [W m^-2]
    double q_cut         = 0.0;   // upward flux across the cut [W m^-2]
    double r_cut         = 0.0;   // q_cut - Qb_used, signed [W m^-2]
    // Mean heating rate below the cut. The layers below obey
    // C_below dTbar/dt = Qb - qbar_c = -r_c, so r_c > 0 means they lose heat.
    double dTdt_below    = 0.0;   // [K s^-1]
    double C_below       = 0.0;   // heat capacity per area of the nodes between the cut and the bottom node [J m^-2 K^-1]
    double tau1          = 0.0;   // [s]

    // Error per observable [K]. lo and hi bracket both the periodic part of
    // the flux and an unknown harmonic mean of h. They are equal when both
    // are known.
    double E_max_lo = 0.0,  E_max_hi = 0.0;
    double E_min_lo = 0.0,  E_min_hi = 0.0;
    double E_mean_lo = 0.0, E_mean_hi = 0.0;
    double E_deep_lo = 0.0, E_deep_hi = 0.0;

    // Resolution floor of a float32 checkpoint, zero unless T_is_float32.
    // E_floor is in the units of E_max (converted with h at T_max).
    double q_quant  = 0.0;   // [W m^-2]
    double E_floor  = 0.0;   // [K]

    EqVerdict v_max  = EqVerdict::NotScored;
    EqVerdict v_min  = EqVerdict::NotScored;
    EqVerdict v_mean = EqVerdict::NotScored;
    EqVerdict v_deep = EqVerdict::NotScored;
};

/**
 * @brief Convergence certificate of one column.
 *
 * Computes the flux residual r_c at the cut and converts it to an error in
 * kelvin for each observable whose input is given (see the notes above
 * eqInterfaceFlux()). Each verdict compares the error bracket [lo, hi] with
 * target_K: Pass if hi <= target_K, Fail if lo > target_K, Indeterminate
 * otherwise.
 *
 * @return valid = false, with nothing scored, for a degenerate column, a
 *         missing input, target_K <= 0, P_ref <= 0 or delta_ref <= 0.
 */
EqCertifyResult eqCertifyColumn(const EqCertifyInput& in);

/**
 * @brief Collects certificates by population and prints the run summary.
 *
 * Dark and illuminated facets are reported separately, as in EqSpinupCensus.
 * Columns that could not be scored are counted. add() may be called from
 * parallel threads.
 */
class EqCertifyCensus {
public:
    EqCertifyCensus(double target_K, double P_ref_seconds);
    /// Add one column. zero_forcing puts it in the dark population.
    void add(const EqCertifyResult& r, bool zero_forcing);
    /// Print the summary. cycles_used is the number of cycles integrated, or
    /// -1 if unknown. Returns false if nothing was added.
    bool report(std::ostream& os, double cycles_used) const;

    /// Worst verdict over all facets and all four observables: Fail, then
    /// Indeterminate, then Pass.
    EqVerdict worstVerdict() const;

private:
    struct Obs {
        long long pass = 0, fail = 0, indet = 0, not_scored = 0;
        std::vector<double> E_hi;
        // E_lo of failing facets: the error with the whole periodic flux bound
        // removed, which is what a Fail rests on
        std::vector<double> E_lo_fail;
    };
    struct Bin {
        long long n = 0, invalid = 0, cut_clamped = 0, cut_shallow = 0;
        Obs mx, mn, mean, deep;
        std::vector<double> r_abs, Qb_state, E_floor;
    };
    Bin zero_, forced_;
    mutable std::mutex m_;
    double target_K_, P_ref_;
    static void line(std::ostream& os, const char* label, const Bin& b,
                     double target_K);
    static void obsLine(std::ostream& os, const char* label, const Obs& o,
                        double target_K);
};

}  // namespace thermal

#endif  // THERMAL_EQ_CERTIFICATE_H
