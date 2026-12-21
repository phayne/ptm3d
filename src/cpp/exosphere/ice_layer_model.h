/**
 * @file ice_layer_model.h
 * @brief Ice content of a well-mixed surface layer on each facet, with an optional lag layer.
 *
 * Each facet carries a layer of fixed thickness h (the thermal skin depth) that
 * holds ice and non-ice grains. Its state is the non-ice volume fraction c, so the
 * ice mass per area is M = (1 - c) rho_ice h. Sublimation and sputtering remove ice
 * and raise c, deposition fills the void space and lowers c. Both loss rates scale
 * with the ice availability, (1 - c) or the exposed ice area fraction, so loss slows
 * as the layer depletes and stops at c = 1. The ice is at the surface temperature
 * and the layer has no vertical structure. With the lag barrier
 * (LagBarrierConfig) the composition of the mixed layer is held fixed (except in the
 * garden mode) and lost ice leaves a growing lag of non-ice grains on top of it.
 */

#ifndef ICE_LAYER_MODEL_H
#define ICE_LAYER_MODEL_H

#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace ptm {
namespace exosphere {

/// Material constants and defaults of the surface ice layer.
namespace layer_constants {
    // Density of water ice [kg m^-3]
    constexpr double ICE_DENSITY = 917.0;

    // Density of the non-ice grains [kg m^-3]
    constexpr double DUST_DENSITY = 1500.0;

    // Default layer thickness, the thermal skin depth [m]. Typical Europa values are 1-10 cm.
    constexpr double DEFAULT_THERMAL_SKIN_DEPTH = 0.05;

    // Default initial non-ice volume fraction (0 = pure ice, 1 = no ice)
    constexpr double DEFAULT_INITIAL_NONICE_CONCENTRATION = 0.01;

    // Ice mass changes below this fraction of the full-layer ice mass are not applied
    constexpr double MIN_CONCENTRATION_CHANGE = 1e-12;

    // Non-ice volume fraction of a layer with no ice left
    constexpr double MAX_NONICE_CONCENTRATION = 1.0;
}

/// Layer thickness and initial composition of the ice layer model.
struct IceLayerConfig {
    // Layer thickness, the thermal skin depth [m]
    double thermal_skin_depth = layer_constants::DEFAULT_THERMAL_SKIN_DEPTH;

    // Initial non-ice volume fraction, 0-1. IceLayerModel::initialize() uses it as a lower bound.
    double initial_nonice_concentration = layer_constants::DEFAULT_INITIAL_NONICE_CONCENTRATION;

    IceLayerConfig() = default;
};

/**
 * @brief Impact-gardening depth for the box of the garden mode.
 *
 * Costello et al. (2021, Nat. Astron. 5, 951), Eq. 1, for secondary craters with a
 * size-frequency slope v = -4, gives the depth gardened at probability level lambda as
 * Lambda(t)^2 = u pi c^2 h^2 t / (2 lambda), a diffusive growth Lambda^2 = K t.
 * u is the crater production coefficient [km^-2 yr^-1] with crater diameters in km:
 * Case A 2.02e-12 (Zahnle et al., 2003, Case A), Case B 7.03e-12 (Case B with
 * Levison et al., 2000). lambda = 4.605 = -ln(0.01) is the 99% level. The excavation
 * depth-to-diameter ratio h = 0.04 and the overlap parameter c = 1 do not appear in
 * Costello et al. (2021) and are unverified (h is attributed to the lunar calibration of
 * Costello et al., 2018). test_lag_gardening checks K for both cases.
 */
namespace gardening_constants {
    constexpr double U_CASE_A = 2.02e-12;     // km^-2 yr^-1
    constexpr double U_CASE_B = 7.03e-12;     // km^-2 yr^-1
    constexpr double LAMBDA_SAT = 4.605;      // 99% level, -ln(0.01)
    constexpr double H_EXCAVATION = 0.04;     // excavation depth / diameter (unverified)
    constexpr double C_OVERLAP = 1.0;         // overlap parameter (unverified)
    constexpr double SECONDS_PER_YEAR = 365.25 * 86400.0;
    /// K = u pi c^2 h^2 / (2 lambda) of Lambda^2 = K t [m^2 s^-1]. The factor 1e6
    /// converts km^2 to m^2: K is 3.84e-9 m^2 yr^-1 for Case B and 1.10e-9 for Case A.
    inline double K(double u_km2_yr, double lambda = LAMBDA_SAT, double h = H_EXCAVATION,
                    double c = C_OVERLAP) {
        constexpr double pi = 3.14159265358979323846;
        return u_km2_yr * pi * c * c * h * h / (2.0 * lambda) * 1e6 / SECONDS_PER_YEAR;
    }
}

/**
 * @brief Parameters of the lag-layer diffusion barrier (multi-timescale runs only).
 *
 * ptm_exosphere_main enables the barrier by default (--no-lag-barrier leaves the
 * well-mixed layer alone). The non-ice volume fraction x_n of the mixed layer is held
 * at its t = 0 value (in the garden mode the box composition evolves, see below). Ice
 * lost from the mixture leaves its non-ice grains behind as a lag of porosity phi_lag
 * on top. Removing a net ice mass dM [kg m^-2] frees x_n/(1 - x_n) dM/rho_ice of
 * non-ice volume, so the lag thickness d grows by
 *
 *     dd = beta dM,  beta = x_n / [(1 - x_n) rho_ice (1 - phi_lag)]  [m^3 kg^-1].
 *
 * Vapor from the ice below crosses the lag by Knudsen diffusion with
 * D_K = [pi/(8 + pi)] [phi/(1 - phi)] v r / tau (Schorghofer, 2008, ApJ 682, 697,
 * Eq. 3). In series with the free-surface flux J_0 = rho_sat v/4 this gives
 *
 *     J = J_0 f / (1 + d/l),  l = 4 D_K / v = [4 pi/(8 + pi)] [phi/(1 - phi)] r / tau,
 *
 * with 4 pi/(8 + pi) = 1.128 and f the exposed ice area fraction of the mixture. The
 * defaults r = 5 um, phi_lag = 0.6 and tau = 2 give l = 4.23 um. The lag does not slow
 * sputtering. This is a model assumption: radiolysis by energetic electrons and protons
 * reaches millimeters to centimeters, below any lag the model forms, although the heavy
 * ions that dominate sputtering deposit their energy within a few um (see sputter_shield
 * below). The exception is the H2O ejection in the garden mode with sputter_shield.
 * Deposition at or above the full frost loss Js + Jp builds a frost veneer m_f, which
 * sublimates and sputters at the full rate over the whole facet. Deposition between the
 * substrate emission and Js + Jp is re-emitted as it arrives (recycling, see
 * solveLagFaceStep()). Deposition never removes lag. The albedo moves toward that of
 * the non-ice endmember as the lag grows, A = A_lag + (A_mix - A_lag) exp(-d/delta_opt)
 * (CompositionAlbedoMapper::computeAlbedoWithLag). Thermal inertia does not change.
 */
struct LagBarrierConfig {
    bool enabled = false;             // the struct default is off. ptm_exosphere_main sets it.
    double barrier_length = -1.0;     // l [m]. A value <= 0 means derived from the three below.
    double grain_radius = 5e-6;       // non-ice grain radius r [m]
    double lag_porosity = 0.6;        // phi_lag, 0 <= phi_lag < 1
    double tortuosity = 2.0;          // tau
    double optical_depth = 10e-6;     // delta_opt, e-folding thickness of the albedo change [m]
    double warn_thickness = 5e-3;     // a warning is printed once any d exceeds this [m]
    double source_refresh_tol = 0.02; // transport is recomputed when the emission pattern moves by more (lagSourcePatternDrift)

    // Garden mode (gardenMode()): the sputter split and micrometeoroid gardening.
    //
    // sputter_shield: the H2O ejected by sputtering crosses the lag like sublimated vapor,
    // since H2O ejected below the top grains sticks (Johnson et al., 2004, in Jupiter,
    // ch. 20, pp. 494 and 502. Cassidy and Johnson, 2005). The radiolytic O2 and H2 are
    // not shielded, since O2 does not stick and diffuses out (Johnson et al., 2004,
    // Johnson et al., 2019). Ions deposit their energy within about 0.1 um to a few um
    // (Plainaki et al., 2010, p. 389). The O2 source uses the Teolis thin-layer yields
    // (about 28 angstrom), which read literally would be shielded as well. Leaving O2
    // unshielded rests on the picture of trapped O2 that diffuses out.
    //
    // gardening_rate v_m: micrometeoroid gardening mixes the lag, and a frost veneer, back
    // into the box at v_m, 0.3 um yr^-1 by default and 1.2 um yr^-1 as the alternative
    // (Johnson et al., 2004, Table 20.2, p. 490, and Sec. 20.4.1, p. 491, citing Cooper
    // et al., 2001). The box deepens as h_g(t) = sqrt(h_0^2 + K99 t) (Costello et al.,
    // 2021, Eq. 1 at the 99% level, see gardening_constants), and column material at the
    // t = 0 composition c_0 is entrained at the rate dh_g/dt.
    //
    // With both off (--no-gardening --no-sputter-shield) the model is the lag barrier alone.
    bool sputter_shield = false;
    bool gardening = false;
    double gardening_rate = 0.3e-6 / (365.25 * 86400.0);   // v_m [m s^-1]
    double box_depth0 = 0.01;                               // initial box depth h_0 with gardening [m]
    double box_K99 = gardening_constants::K(gardening_constants::U_CASE_B);  // [m^2 s^-1], Case B (3.84e-9 m^2 yr^-1)
    // Inputs of box_K99, printed in the log and the summary
    char garden_case = 'B';                                  // Costello et al. (2021) secondary-crater case, A or B
    double garden_h = gardening_constants::H_EXCAVATION;     // excavation depth / diameter (unverified)
    double garden_c = gardening_constants::C_OVERLAP;        // overlap parameter (unverified)
    bool garden_K99_explicit = false;                        // --gardening-k99 given, so box_K99 is not recomputed
    /// K99 [m^2 s^-1] from the case, h and c (Costello et al., 2021, Eq. 1 at the 99% level).
    double costelloK99() const {
        return gardening_constants::K(garden_case == 'A' ? gardening_constants::U_CASE_A : gardening_constants::U_CASE_B,
                                      gardening_constants::LAMBDA_SAT, garden_h, garden_c);
    }
    /// True if either the sputter shield or gardening is on.
    bool gardenMode() const { return sputter_shield || gardening; }
    /// Box depth h_g(t) = sqrt(h_0^2 + K99 t) [m] at model time t [s], or h_0 without gardening.
    double gardenBoxDepth(double t_seconds) const {
        return gardening ? std::sqrt(box_depth0 * box_depth0 + box_K99 * t_seconds) : box_depth0;
    }

    /// Knudsen series-resistance factor 4 pi/(8 + pi) = 1.128 (Schorghofer, 2008, Eq. 3).
    static double knudsenFactor() {
        constexpr double pi = 3.14159265358979323846;
        return 4.0 * pi / (8.0 + pi);
    }
    /// Barrier length l = [4 pi/(8 + pi)] [phi/(1 - phi)] r / tau [m] for grain radius r [m].
    static double derivedLength(double phi, double r, double tau) {
        return knudsenFactor() * (phi / (1.0 - phi)) * r / tau;
    }
    /// Barrier length l [m]: barrier_length if positive, else derivedLength().
    double length() const {
        return (barrier_length > 0.0) ? barrier_length
                                      : derivedLength(lag_porosity, grain_radius, tortuosity);
    }
};

/// Per-facet state of the ice layer. Vectors hold one value per facet.
struct IceLayerState {
    // Non-ice volume fraction c of the layer: 0 is pure ice, 1 is no ice left
    std::vector<double> nonice_concentration;

    // Ice mass per area [kg m^-2]: (1 - c) h rho_ice, or substrate_ice + frost_veneer with the lag barrier
    std::vector<double> ice_mass;

    // Running totals per facet [kg m^-2]
    std::vector<double> cumulative_sublimated;  // ice lost to sublimation
    std::vector<double> cumulative_sputtered;   // ice lost to sputtering
    std::vector<double> cumulative_deposited;   // deposition received, including any that does not fit in a pure-ice layer
    std::vector<double> cumulative_escaped;     // sputtered mass that escapes (IceLayerModel::applySputtering)

    // Crystallinity state, set by IceCrystallizationModel
    std::vector<double> crystalline_fraction;    // 0 = fully amorphous, 1 = fully crystalline
    std::vector<double> porosity;                // pore volume fraction, 0-1
    std::vector<double> radiation_dose_rate;     // energy deposition rate [eV molecule^-1 s^-1]
    std::vector<double> cumulative_dose;         // accumulated dose [eV molecule^-1]

    // Lag-layer diffusion barrier, empty unless IceLayerModel::enableLagBarrier() ran.
    // Without the garden mode nonice_concentration then stays at x_n, the composition of
    // the mixture below the lag. ice_mass = substrate_ice + frost_veneer.
    std::vector<double> lag_thickness;           // d [m]
    std::vector<double> frost_veneer;            // m_f, frost on top that the lag does not slow [kg m^-2]
    std::vector<double> substrate_ice;           // ice left in the mixed layer (the box in the garden mode) [kg m^-2]
    std::vector<double> lag_exposed_fraction;    // f, exposed ice area fraction of the mixture
    std::vector<double> lag_beta;                // beta, lag growth per net ice loss [m^3 kg^-1]
    // Garden mode: the box composition evolves, c = N / (N + M/rho_ice)
    std::vector<double> box_nonice_volume;       // N, non-ice grain volume in the box [m^3 m^-2]
    std::vector<double> box_c0;                  // c at t = 0, the composition of the column entrained by gardening
    double lag_time = 0.0;                       // model time of the lag state, which sets the box depth [s]
    /// True once enableLagBarrier() has filled the lag fields.
    bool hasLag() const { return !lag_thickness.empty(); }

    /// Size the per-facet fields to num_faces. The lag fields stay empty.
    explicit IceLayerState(size_t num_faces) {
        nonice_concentration.resize(num_faces, 0.0);
        ice_mass.resize(num_faces, 0.0);

        cumulative_sublimated.resize(num_faces, 0.0);
        cumulative_sputtered.resize(num_faces, 0.0);
        cumulative_deposited.resize(num_faces, 0.0);
        cumulative_escaped.resize(num_faces, 0.0);

        crystalline_fraction.resize(num_faces, 0.0);
        porosity.resize(num_faces, 0.0);
        radiation_dose_rate.resize(num_faces, 0.0);
        cumulative_dose.resize(num_faces, 0.0);
    }

    /// Zero the composition, ice mass, running totals, crystallinity and dose.
    /// porosity and radiation_dose_rate keep their values. The lag fields are not touched.
    void reset() {
        std::fill(nonice_concentration.begin(), nonice_concentration.end(), 0.0);
        std::fill(ice_mass.begin(), ice_mass.end(), 0.0);
        std::fill(cumulative_sublimated.begin(), cumulative_sublimated.end(), 0.0);
        std::fill(cumulative_sputtered.begin(), cumulative_sputtered.end(), 0.0);
        std::fill(cumulative_deposited.begin(), cumulative_deposited.end(), 0.0);
        std::fill(cumulative_escaped.begin(), cumulative_escaped.end(), 0.0);
        std::fill(crystalline_fraction.begin(), crystalline_fraction.end(), 0.0);
        // porosity and radiation_dose_rate are set at initialization and kept
        std::fill(cumulative_dose.begin(), cumulative_dose.end(), 0.0);
    }
};

/**
 * @brief Ice content of the surface layer of every facet.
 *
 * Sublimation and sputtering raise the non-ice volume fraction c of a layer of fixed
 * thickness h, and deposition lowers it. The per-timestep updates (applySublimation(),
 * applySputtering(), applyDeposition()) serve the diurnal model. Multi-timescale runs
 * advance the state through MultiTimescaleEvolution instead, which also handles the
 * lag barrier.
 */
class IceLayerModel {
private:
    IceLayerConfig config_;
    size_t num_faces_;

    // Ice mass per area of a pure-ice layer, h rho_ice [kg m^-2]
    double max_ice_mass_per_area_;

    // Grain-size ratio r = D_ice / D_nonice of the exposed-area availability
    // (--ice-fraction-from-albedo=hapke-intimate). With r = 0 (default) the availability
    // is the ice volume fraction phi = 1 - c. With r > 0 it is the exposed ice area
    // fraction f = phi / (phi + r (1 - phi)).
    double exposed_area_grain_ratio_ = 0.0;

    // Lag-layer diffusion barrier (see LagBarrierConfig)
    bool lag_enabled_ = false;
    LagBarrierConfig lag_config_;
    double lag_length_ = 0.0;   // l [m]

    /// Throw std::logic_error if the lag barrier is on. The per-timestep updates are
    /// not defined for the lag state.
    void refuseWithLag(const char* who) const {
        if (lag_enabled_) {
            throw std::logic_error(std::string("IceLayerModel::") + who + ": the per-timestep ice bookkeeping "
                                   "is not defined with the lag barrier (multiscale only)");
        }
    }

public:
    /**
     * @brief Model for num_faces facets with layer thickness and initial composition from config.
     * @param num_faces Number of mesh facets
     * @param config    Layer thickness and initial composition
     */
    explicit IceLayerModel(size_t num_faces, const IceLayerConfig& config = IceLayerConfig())
        : config_(config), num_faces_(num_faces) {
        max_ice_mass_per_area_ = config_.thermal_skin_depth * layer_constants::ICE_DENSITY;
    }

    /**
     * @brief Set the composition from an ice mass per facet.
     *
     * c = max(1 - min(M/(h rho_ice), 1), initial_nonice_concentration) where M > 0,
     * and c = 1 where M <= 0. On a size mismatch an error is printed and the state is
     * left unchanged.
     *
     * @param state            State to initialize (reset first)
     * @param initial_ice_mass Ice mass per facet [kg m^-2]
     */
    void initialize(IceLayerState& state, const std::vector<double>& initial_ice_mass) {
        if (initial_ice_mass.size() != num_faces_) {
            std::cerr << "IceLayerModel: size mismatch in initialize!" << std::endl;
            return;
        }

        state.reset();

        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            if (initial_ice_mass[i] > 0) {
                // Ice volume fraction of the layer, with at least the initial non-ice content
                double ice_fraction = std::min(initial_ice_mass[i] / max_ice_mass_per_area_, 1.0);
                state.nonice_concentration[i] = std::max(
                    1.0 - ice_fraction,
                    config_.initial_nonice_concentration
                );
            } else {
                state.nonice_concentration[i] = layer_constants::MAX_NONICE_CONCENTRATION;
            }

            updateIceMass(state, i);
        }
    }

    /**
     * @brief Set the same composition on every facet.
     * @param state       State to initialize (reset first)
     * @param nonice_conc Non-ice volume fraction, clamped to [0, 1]
     */
    void initializeUniform(IceLayerState& state, double nonice_conc) {
        state.reset();

        double conc = std::clamp(nonice_conc, 0.0, layer_constants::MAX_NONICE_CONCENTRATION);

        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            state.nonice_concentration[i] = conc;
            updateIceMass(state, i);
        }
    }

    /**
     * @brief Set the composition from a per-facet map.
     *
     * The map is typically inverted from a Bond albedo map by
     * CompositionAlbedoMapper::computeConcentrationsFromAlbedoMap. Each value is
     * clamped to [0, 1] and the ice mass follows from it. On a size mismatch an error
     * is printed and the state is left unchanged.
     *
     * @param state          State to initialize (reset first)
     * @param concentrations Non-ice volume fraction per facet, 0-1
     */
    void initializeFromConcentrations(IceLayerState& state,
                                      const std::vector<double>& concentrations) {
        if (concentrations.size() != num_faces_) {
            std::cerr << "IceLayerModel::initializeFromConcentrations: size mismatch ("
                      << concentrations.size() << " vs " << num_faces_ << ")"
                      << std::endl;
            return;
        }

        state.reset();

        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            state.nonice_concentration[i] = std::clamp(
                concentrations[i], 0.0, layer_constants::MAX_NONICE_CONCENTRATION);
            updateIceMass(state, i);
        }
    }

    /**
     * @brief Set the ice mass of one facet from its state.
     *
     * (1 - c) h rho_ice, or substrate_ice + frost_veneer with the lag barrier.
     *
     * @param state    Ice layer state (modified)
     * @param face_idx Facet index
     */
    void updateIceMass(IceLayerState& state, size_t face_idx) const {
        if (lag_enabled_ && state.hasLag()) {
            state.ice_mass[face_idx] = state.substrate_ice[face_idx] + state.frost_veneer[face_idx];
            return;
        }
        double ice_fraction = 1.0 - state.nonice_concentration[face_idx];
        state.ice_mass[face_idx] = ice_fraction * max_ice_mass_per_area_;
    }

    /// updateIceMass() for every facet.
    void updateAllIceMass(IceLayerState& state) const {
        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            updateIceMass(state, i);
        }
    }

    /**
     * @brief Whether the facet holds ice.
     *
     * c < 1, or substrate_ice + frost_veneer > 0 with the lag barrier.
     *
     * @param state    Ice layer state
     * @param face_idx Facet index
     * @return True if the facet holds ice.
     */
    bool hasIce(const IceLayerState& state, size_t face_idx) const {
        if (lag_enabled_ && state.hasLag()) {
            return state.substrate_ice[face_idx] + state.frost_veneer[face_idx] > 0.0;
        }
        return state.nonice_concentration[face_idx] < layer_constants::MAX_NONICE_CONCENTRATION;
    }

    /**
     * @brief Fraction of the pure-ice loss rate that the facet emits, 0-1.
     *
     * The ice volume fraction phi = 1 - c, or the exposed ice area fraction f(phi) in
     * the exposed-area mode. 0 when c = 1. Sublimation and sputtering are multiplied by
     * it, so loss slows as non-ice material accumulates. The lag barrier is not
     * applied here (see getSublimationAvailability()).
     *
     * @param state    Ice layer state
     * @param face_idx Facet index
     * @return Availability, 0-1.
     */
    double getIceAvailabilityFactor(const IceLayerState& state, size_t face_idx) const {
        double nonice = state.nonice_concentration[face_idx];
        if (nonice >= layer_constants::MAX_NONICE_CONCENTRATION) return 0.0;
        if (exposed_area_grain_ratio_ > 0.0) {
            return exposedAreaFraction(1.0 - nonice);
        }
        return 1.0 - nonice;
    }

    /**
     * @brief Use the exposed ice area fraction as the availability.
     * @param grain_ratio r = D_ice / D_nonice. Values <= 0 select the ice volume fraction.
     */
    void setExposedAreaGrainRatio(double grain_ratio) {
        exposed_area_grain_ratio_ = std::max(0.0, grain_ratio);
    }

    /// True when the availability is the exposed ice area fraction.
    bool usesExposedAreaFraction() const { return exposed_area_grain_ratio_ > 0.0; }

    /// Grain-size ratio r = D_ice / D_nonice of the exposed-area mode (0 = off).
    double getExposedAreaGrainRatio() const { return exposed_area_grain_ratio_; }

    /**
     * @brief Exposed ice area fraction f = phi / (phi + r (1 - phi)) for ice volume fraction phi.
     *
     * Geometric cross section per unit volume scales as 1/D, so with equal extinction
     * efficiencies the ice share of the cross section is (phi/D_ice) / (phi/D_ice +
     * (1 - phi)/D_nonice). Meaningful only in the exposed-area mode (r > 0).
     *
     * @param phi Ice volume fraction, clamped to [0, 1]
     * @return Exposed ice area fraction f, 0-1.
     */
    double exposedAreaFraction(double phi) const {
        const double r = exposed_area_grain_ratio_;
        phi = std::clamp(phi, 0.0, 1.0);
        const double den = phi + r * (1.0 - phi);
        return (den > 0.0) ? phi / den : 0.0;
    }

    /**
     * @brief Turn on the lag-layer diffusion barrier.
     *
     * Holds x_n at the current nonice_concentration and f at the current availability,
     * and starts every facet with d = 0, m_f = 0 and substrate ice equal to its ice
     * mass. At d = 0 the availability equals f(x_n), so the state at t = 0 does not
     * change. In the garden mode the box starts at depth h_0 (box_depth0 with gardening,
     * else the layer thickness) with the current composition.
     *
     * @param state Ice layer state, already initialized
     * @param cfg   Barrier parameters
     * @note Call after the composition is initialized. Throws std::invalid_argument
     *       unless 0 <= phi_lag < 1, delta_opt > 0 and l is finite and positive.
     */
    void enableLagBarrier(IceLayerState& state, const LagBarrierConfig& cfg) {
        if (!(cfg.lag_porosity >= 0.0 && cfg.lag_porosity < 1.0) || !(cfg.optical_depth > 0.0) ||
            !(cfg.length() > 0.0) || !std::isfinite(cfg.length())) {
            throw std::invalid_argument("IceLayerModel::enableLagBarrier: need 0 <= phi_lag < 1, "
                                        "delta_opt > 0 and a finite barrier length l > 0");
        }
        const size_t n = num_faces_;
        state.lag_thickness.assign(n, 0.0);
        state.frost_veneer.assign(n, 0.0);
        state.substrate_ice.assign(n, 0.0);
        state.lag_exposed_fraction.assign(n, 0.0);
        state.lag_beta.assign(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            const double xn = state.nonice_concentration[i];
            state.lag_exposed_fraction[i] = getIceAvailabilityFactor(state, i);
            state.substrate_ice[i] = state.ice_mass[i];
            // x_n = 0 (pure ice) builds no lag, and x_n = 1 holds no ice to lose
            state.lag_beta[i] = (xn > 0.0 && xn < 1.0)
                ? xn / ((1.0 - xn) * layer_constants::ICE_DENSITY * (1.0 - cfg.lag_porosity))
                : 0.0;
        }
        lag_config_ = cfg;
        lag_length_ = cfg.length();
        lag_enabled_ = true;
        if (cfg.gardenMode()) {
            // Box of depth h_g(0): box_depth0 with gardening, else the layer thickness h.
            // The box keeps the t = 0 composition.
            const double h0 = cfg.gardening ? cfg.box_depth0 : config_.thermal_skin_depth;
            lag_config_.box_depth0 = h0;
            state.box_nonice_volume.assign(n, 0.0);
            state.box_c0.assign(n, 0.0);
            for (size_t i = 0; i < n; ++i) {
                const double c = state.nonice_concentration[i];
                state.box_c0[i] = c;
                state.box_nonice_volume[i] = c * h0;
                state.substrate_ice[i] = (1.0 - c) * layer_constants::ICE_DENSITY * h0;
                updateIceMass(state, i);
            }
            state.lag_time = 0.0;
        }
    }

    /// True if the lag barrier is on in the garden mode.
    bool usesGardenMode() const { return lag_enabled_ && lag_config_.gardenMode(); }

    /// Garden mode: set c = N / (N + M/rho_ice), f(c) and beta(c) of facet i from its box contents.
    void updateBoxComposition(IceLayerState& state, size_t i) const {
        const double N = state.box_nonice_volume[i];
        const double V = N + state.substrate_ice[i] / layer_constants::ICE_DENSITY;
        const double c = (V > 0.0) ? std::clamp(N / V, 0.0, 1.0) : 1.0;
        state.nonice_concentration[i] = c;
        state.lag_exposed_fraction[i] = (c >= 1.0) ? 0.0
            : (exposed_area_grain_ratio_ > 0.0 ? exposedAreaFraction(1.0 - c) : 1.0 - c);
        state.lag_beta[i] = (c > 0.0 && c < 1.0)
            ? c / ((1.0 - c) * layer_constants::ICE_DENSITY * (1.0 - lag_config_.lag_porosity))
            : 0.0;
    }

    /**
     * @brief c, f and beta of a box from its contents.
     *
     * The same expressions as updateBoxComposition(), for a box that is not in the
     * state (the garden-step subcycling uses it between substeps).
     *
     * @param N       Non-ice volume [m^3 m^-2]
     * @param M       Ice mass [kg m^-2]
     * @param c, f, beta Output non-ice fraction, exposed ice fraction and lag growth [m^3 kg^-1]
     * @note updateBoxComposition() keeps its own copy of the expressions, since a shared
     *       helper could change its rounding under -ffast-math. Change both together.
     *       test_diurnal_albedo_response checks that they agree.
     */
    void boxCompositionOf(double N, double M, double& c, double& f, double& beta) const {
        const double V = N + M / layer_constants::ICE_DENSITY;
        c = (V > 0.0) ? std::clamp(N / V, 0.0, 1.0) : 1.0;
        f = (c >= 1.0) ? 0.0 : (exposed_area_grain_ratio_ > 0.0 ? exposedAreaFraction(1.0 - c) : 1.0 - c);
        beta = (c > 0.0 && c < 1.0)
            ? c / ((1.0 - c) * layer_constants::ICE_DENSITY * (1.0 - lag_config_.lag_porosity))
            : 0.0;
    }

    /// True once enableLagBarrier() has run.
    bool usesLagBarrier() const { return lag_enabled_; }
    const LagBarrierConfig& getLagConfig() const { return lag_config_; }
    double getLagBarrierLength() const { return lag_length_; }

    /**
     * @brief Sublimation availability: current sublimation / pure-ice sublimation.
     *
     * getIceAvailabilityFactor() without the lag barrier. With it, 1 under a frost
     * veneer, f / (1 + d/l) on the substrate, and 0 once the substrate holds no ice.
     *
     * @param state Ice layer state
     * @param i     Facet index
     * @return Availability, 0-1.
     */
    double getSublimationAvailability(const IceLayerState& state, size_t i) const {
        if (!(lag_enabled_ && state.hasLag())) return getIceAvailabilityFactor(state, i);
        if (state.frost_veneer[i] > 0.0) return 1.0;
        if (!(state.substrate_ice[i] > 0.0)) return 0.0;
        const double d = state.lag_thickness[i];
        return (d > 0.0) ? state.lag_exposed_fraction[i] / (1.0 + d / lag_length_)
                         : state.lag_exposed_fraction[i];
    }

    /// Sputter availability. With the lag barrier, 1 under a veneer, f on the
    /// substrate (the lag does not slow it), and 0 once the substrate holds no ice.
    double getSputterAvailability(const IceLayerState& state, size_t i) const {
        if (!(lag_enabled_ && state.hasLag())) return getIceAvailabilityFactor(state, i);
        if (state.frost_veneer[i] > 0.0) return 1.0;
        if (!(state.substrate_ice[i] > 0.0)) return 0.0;
        return state.lag_exposed_fraction[i];
    }

    /**
     * @brief Remove sublimated ice over one time step.
     *
     * The loss, at most the ice mass, raises c by loss/(h rho_ice). c is capped at 1.
     *
     * @param state            Ice layer state (modified)
     * @param sublimation_flux Sublimation mass flux per facet [kg m^-2 s^-1]
     * @param dt               Time step [s]
     * @note Throws std::logic_error with the lag barrier on.
     */
    void applySublimation(IceLayerState& state,
                          const std::vector<double>& sublimation_flux,
                          double dt) {
        refuseWithLag("applySublimation");
        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            if (!hasIce(state, i)) continue;

            double ice_loss = sublimation_flux[i] * dt;  // [kg m^-2]

            ice_loss = std::min(ice_loss, state.ice_mass[i]);

            if (ice_loss > layer_constants::MIN_CONCENTRATION_CHANGE * max_ice_mass_per_area_) {
                state.cumulative_sublimated[i] += ice_loss;

                // The ice lost leaves void space, which counts as non-ice volume
                double conc_increase = ice_loss / max_ice_mass_per_area_;
                state.nonice_concentration[i] += conc_increase;

                if (state.nonice_concentration[i] >= layer_constants::MAX_NONICE_CONCENTRATION) {
                    state.nonice_concentration[i] = layer_constants::MAX_NONICE_CONCENTRATION;
                }

                updateIceMass(state, i);
            }
        }
    }

    /**
     * @brief Remove sputtered ice over one time step.
     *
     * Same update as applySublimation(). The escaping share of the loss is added to
     * cumulative_escaped.
     *
     * @param state           Ice layer state (modified)
     * @param sputtering_flux Sputtered mass flux per facet [kg m^-2 s^-1]
     * @param escape_fraction Fraction of the sputtered mass that escapes, 0-1
     * @param dt              Time step [s]
     * @note Throws std::logic_error with the lag barrier on.
     */
    void applySputtering(IceLayerState& state,
                         const std::vector<double>& sputtering_flux,
                         double escape_fraction,
                         double dt) {
        refuseWithLag("applySputtering");
        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            if (!hasIce(state, i)) continue;

            double ice_loss = sputtering_flux[i] * dt;  // [kg m^-2]

            ice_loss = std::min(ice_loss, state.ice_mass[i]);

            if (ice_loss > layer_constants::MIN_CONCENTRATION_CHANGE * max_ice_mass_per_area_) {
                state.cumulative_sputtered[i] += ice_loss;
                state.cumulative_escaped[i] += ice_loss * escape_fraction;

                double conc_increase = ice_loss / max_ice_mass_per_area_;
                state.nonice_concentration[i] += conc_increase;

                if (state.nonice_concentration[i] >= layer_constants::MAX_NONICE_CONCENTRATION) {
                    state.nonice_concentration[i] = layer_constants::MAX_NONICE_CONCENTRATION;
                }

                updateIceMass(state, i);
            }
        }
    }

    /**
     * @brief Add deposited ice over one time step.
     *
     * Deposited ice fills void space and lowers c by gain/(h rho_ice), down to c = 0.
     * Deposition beyond a pure-ice layer is discarded, while cumulative_deposited counts
     * the full gain.
     *
     * @param state           Ice layer state (modified)
     * @param deposition_flux Deposition mass flux per facet [kg m^-2 s^-1]
     * @param dt              Time step [s]
     * @note Throws std::logic_error with the lag barrier on.
     */
    void applyDeposition(IceLayerState& state,
                         const std::vector<double>& deposition_flux,
                         double dt) {
        refuseWithLag("applyDeposition");
        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            double ice_gain = deposition_flux[i] * dt;  // [kg m^-2]

            if (ice_gain > layer_constants::MIN_CONCENTRATION_CHANGE * max_ice_mass_per_area_) {
                state.cumulative_deposited[i] += ice_gain;

                // The layer can take at most c h rho_ice before it is pure ice
                double current_void_fraction = state.nonice_concentration[i];

                if (current_void_fraction > 0) {
                    double max_fillable_mass = current_void_fraction * max_ice_mass_per_area_;

                    double ice_filled = std::min(ice_gain, max_fillable_mass);

                    double conc_decrease = ice_filled / max_ice_mass_per_area_;
                    state.nonice_concentration[i] -= conc_decrease;

                    if (state.nonice_concentration[i] < 0) {
                        state.nonice_concentration[i] = 0.0;
                    }

                    updateIceMass(state, i);
                }
                // The rest of the gain overflows the layer and is not kept
            }
        }
    }

    /// Layer configuration.
    const IceLayerConfig& getConfig() const { return config_; }
    /// Replace the configuration. The state is not updated.
    void setConfig(const IceLayerConfig& config) {
        config_ = config;
        max_ice_mass_per_area_ = config_.thermal_skin_depth * layer_constants::ICE_DENSITY;
    }

    /// Set the layer thickness h [m], at least 1 mm. The state is not updated.
    void setThermalSkinDepth(double depth) {
        config_.thermal_skin_depth = std::max(depth, 0.001);
        max_ice_mass_per_area_ = config_.thermal_skin_depth * layer_constants::ICE_DENSITY;
    }

    /// Layer thickness h [m].
    double getThermalSkinDepth() const { return config_.thermal_skin_depth; }

    /// Ice mass per area of a pure-ice layer, h rho_ice [kg m^-2].
    double getMaxIceMassPerArea() const { return max_ice_mass_per_area_; }

    /// Print the layer configuration to standard output.
    void printConfig() const {
        std::cout << "\n=== Thermally Active Layer Ice Model ===" << std::endl;
        std::cout << "  Thermal skin depth: " << (config_.thermal_skin_depth * 100) << " cm" << std::endl;
        std::cout << "  Max ice mass per area: " << max_ice_mass_per_area_ << " kg/m²" << std::endl;
        std::cout << "  Initial non-ice concentration: "
                  << (config_.initial_nonice_concentration * 100) << "%" << std::endl;
        std::cout << "  Ice density: " << layer_constants::ICE_DENSITY << " kg/m³" << std::endl;
    }

    /// Print the total ice mass, the range of c and the number of facets with and without ice.
    void printStatistics(const IceLayerState& state) const {
        double total_ice_mass = 0.0;
        double mean_concentration = 0.0;
        double max_concentration = 0.0;
        double min_concentration = 1.0;
        size_t faces_with_ice = 0;
        size_t faces_depleted = 0;

        for (size_t i = 0; i < num_faces_; ++i) {
            total_ice_mass += state.ice_mass[i];
            mean_concentration += state.nonice_concentration[i];
            max_concentration = std::max(max_concentration, state.nonice_concentration[i]);
            min_concentration = std::min(min_concentration, state.nonice_concentration[i]);

            if (hasIce(state, i)) {
                faces_with_ice++;
            } else {
                faces_depleted++;
            }
        }

        mean_concentration /= num_faces_;

        std::cout << "\n=== Ice Layer Statistics ===" << std::endl;
        std::cout << "  Total ice mass (summed): " << std::scientific << std::setprecision(3)
                  << total_ice_mass << " kg/m²" << std::endl;
        std::cout << "  Non-ice concentration:" << std::endl;
        std::cout << "    Mean: " << std::fixed << std::setprecision(4)
                  << (mean_concentration * 100) << "%" << std::endl;
        std::cout << "    Range: " << (min_concentration * 100) << "% - "
                  << (max_concentration * 100) << "%" << std::endl;
        std::cout << "  Faces with ice: " << faces_with_ice << " / " << num_faces_ << std::endl;
        std::cout << "  Faces depleted: " << faces_depleted << " / " << num_faces_ << std::endl;
        std::cout << std::fixed;
    }
};

} // namespace exosphere
} // namespace ptm

#endif // ICE_LAYER_MODEL_H
