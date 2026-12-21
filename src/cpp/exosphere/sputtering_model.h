/**
 * @file sputtering_model.h
 * @brief Magnetospheric ion sputtering of Europa's surface ice, per facet.
 *
 * The gross sputtered mass (ice removed) per facet, in H2O-equivalent units, is
 *
 *     gross_i(T) = m_H2O Phi_i [f + (1 - f) tau(T_i)]   [kg m^-2 s^-1]
 *
 * Phi_i is the H2O-equivalent molecule flux at T_ref [m^-2 s^-1]. By default it is
 * N_tot w_i / A, where the ion-access weight w_i is renormalized so that
 * sum_i w_i a_i = A (area-weighted mean 1, A the total mesh area). A pure-ice
 * surface at T_ref then sputters N_tot. The magnetosphere sets the ion flux and the
 * surface sets the yield, so the weight is renormalized and the realized gross is
 * not. --sputter-ion-map FILE supplies weights (renormalized the same way), and
 * --sputter-ion-map-absolute FILE supplies Phi_i itself [cm^-2 s^-1].
 *
 * f is the H2O mass fraction of the gross at T_ref (--sputter-h2o-fraction). tau(T)
 * scales the radiolytic (O2 + H2) part only, since the H2O yield is nearly
 * independent of temperature at 80-130 K (Cassidy et al., 2013, p. 71):
 *
 *     tau(T) = [1 + q0 exp(-E_a/kT)] / [1 + q0 exp(-E_a/kT_ref)]
 *
 * with q0 = 1000 and E_a = 0.06 eV, the O2 yield law of Cassidy et al. (2013, p. 71,
 * after Teolis et al., 2010). It is continuous and increasing in T, with no cutoff.
 * With --sputter-o2-map-absolute FILE the radiolytic part comes instead from a
 * per-facet O2 production map [O2 molecules cm^-2 s^-1], with H2 stoichiometric and
 * H2O = gross - O2 - H2. tau(T) is not applied to that map, because the
 * Addison et al. (2022) map already carries the same law (q0 = 1000,
 * E_a = 0.06 eV) evaluated on a diurnal-mean surface temperature profile.
 *
 * Products and fates. Radiolysis is stoichiometric, 2 H2O -> 2 H2 + O2, so the
 * H2 production rate is twice that of O2 (Cassidy et al., 2013, p. 71). Sputtered
 * H2O follows the Sigmund-Thompson distribution f(E) ~ E/(E + U)^3 (Plainaki et al.,
 * 2010, Eq. 2, in the limit of no upper energy cutoff). The surface binding energy U
 * (--sputter-binding-energy) then fixes both the escaping fraction and the launch
 * temperature of the H2O that falls back:
 *
 *     e_H2O    = 1 - [E_esc/(E_esc + U)]^2
 *     T_launch = <E | E < E_esc> / (2k)     (the hop kernel's mean launch energy is 2kT)
 *
 * with E_esc = m_H2O v_esc^2 / 2 = 0.3828 eV for v_esc = 2025 m s^-1. U = 0.054 eV
 * gives e_H2O = 0.2320 and T_launch = 677 K. H2 escapes. O2 is gravitationally bound
 * (Cassidy et al., 2013, p. 71) but does not condense, and is lost from the ice
 * budget by ionization, dissociation and pickup (Teolis et al., 2017, Sec. 2). It is
 * booked as atmospheric loss, not escape.
 *
 * Sources of the defaults. N_tot = 2e27 H2O-equivalent s^-1 and f = 0.90 are from
 * Cassidy et al. (2013), PSS 77, 64, abstract and Table 2 (O2 1e26 s^-1, H2 2e26 s^-1,
 * O2 + H2 about 10% by mass). The trailing/leading contrast of 3 is from the same paper
 * (pp. 64, 69). Their flux is a computed map (Fig. 7) that also rises with latitude on
 * the leading hemisphere, and the cosine in longitude used here approximates it. The
 * linear polar enhancement is not from Cassidy et al. (2013), and Nordheim et al. (2022),
 * PSJ 3:5, who find the largest ion flux at high latitudes, give no such factor. Its
 * default is 1 (none). T_ref = 100 K is the fixed surface temperature of Addison et al.
 * (2022). U = 0.054 eV is from Plainaki et al. (2010), Icarus 210, 385, Table 1 and
 * Sec. 2.2.1.3. With their upper energy cutoff they give e_H2O of about 22%, and Cassidy
 * et al. (2013, p. 69) give about one third. The O2 production printed for comparison,
 * 12 +/- 6 kg s^-1, is the Juno JADE estimate of Szalay et al. (2024), Nat. Astron.
 *
 * The Addison et al. (2022) maps (JGR Space Phys. 127, e2021JA030136, data on Zenodo,
 * 10.5281/zenodo.5708206) differ from the paper in two ways. The H2O map totals
 * 1.98e28 s^-1, the draped-field total of 5.9e27 s^-1 (p. 25) without the factor 0.3 for
 * regolith sticking (p. 12). Its H2O yield carries 1 + 220 exp(-0.06 eV/kT), 1.21 at
 * 100 K, although the paper treats the H2O yield as independent of T below 140 K (p. 11).
 *
 * --sputter-legacy-params selects an older parameter set (f = 0.85, escape fractions
 * 0.10, 0.90, 0.95 for H2O, O2, H2, launch temperature 683 K, a stepped tau on the
 * whole yield with a 50 K cutoff, polar enhancement 1.2, and weights normalized by
 * facet count over a fixed area of 3.09e13 m^2). It reproduces earlier products only.
 * --sputter-legacy-escape-only implies it.
 */

#ifndef SPUTTERING_MODEL_H
#define SPUTTERING_MODEL_H

#include <vector>
#include <array>
#include <cmath>
#include <string>
#include <iostream>

namespace ptm {
namespace exosphere {

/// Physical constants and default parameters of the sputtering model (sources in the file header).
namespace sputtering_constants {
    // Global rates of Cassidy et al. (2013), Table 2
    constexpr double GLOBAL_H2O_RATE = 2.0e27;    // molecules/s (total Europa)
    constexpr double GLOBAL_O2_RATE = 1.0e26;     // molecules/s
    constexpr double GLOBAL_H2_RATE = 2.0e26;     // molecules/s

    // Surface area used by the legacy normalization. 4 pi R^2 is 3.06e13 m^2 for R = 1560.8 km.
    constexpr double EUROPA_SURFACE_AREA = 3.09e13;  // m²

    // Molecular masses
    constexpr double H2O_MASS = 2.99151e-26;  // kg
    constexpr double O2_MASS = 5.3135e-26;    // kg
    constexpr double H2_MASS = 3.3474e-27;    // kg

    // Avogadro constant [mol^-1]
    constexpr double AVOGADRO = 6.02214076e23;

    // Yield law of the legacy parameter set, same q0 and E_a as tau(T)
    constexpr double TEMP_ACTIVATION_ENERGY = 0.06;  // eV
    constexpr double TEMP_PREFACTOR = 1000.0;        // q0 parameter
    constexpr double BOLTZMANN_EV = 8.617333e-5;     // eV/K

    // Reference temperature of the legacy yield law
    constexpr double REFERENCE_TEMP = 100.0;  // K

    // Legacy yield factor is 1 below this temperature
    constexpr double LOW_TEMP_THRESHOLD = 80.0;  // K

    // Current parameter set. tau(T) constants: Cassidy et al. (2013), p. 71.
    constexpr double EUROPA_ESCAPE_VELOCITY = 2025.0;          // m/s (= constants::EUROPA_ESCAPE_VELOCITY)
    constexpr double JOULE_PER_EV = 1.602176634e-19;
    constexpr double BOLTZMANN_J = 1.380649e-23;               // J/K
    constexpr double DEFAULT_BINDING_ENERGY_EV = 0.054;        // U [eV] (Plainaki et al., 2010)
    constexpr double DEFAULT_H2O_FRACTION = 0.90;              // f at T_ref (Cassidy et al., 2013)
    constexpr double RADIOLYSIS_ACTIVATION_EV = 0.06;          // E_a of tau(T) [eV]
    constexpr double RADIOLYSIS_Q0 = 1000.0;                   // q0 of tau(T)
    constexpr double RADIOLYSIS_REFERENCE_T = 100.0;           // K, T_ref of tau(T) and of the maps
    constexpr double CM2_PER_M2 = 1.0e4;
}

/**
 * @brief Fraction of Sigmund-Thompson H2O ejecta with E >= E_esc.
 *
 * For f(E) ~ E/(E + U)^3 the fraction above E_esc is 1 - [E_esc/(E_esc + U)]^2.
 *
 * @param U      Surface binding energy, > 0
 * @param E_esc  Escape energy, in the same unit as U
 * @return Escaping fraction, 0-1.
 */
inline double sigmundThompsonEscapeFraction(double U, double E_esc) {
    const double x = E_esc / (E_esc + U);
    return 1.0 - x * x;
}
/**
 * @brief Mean energy of Sigmund-Thompson H2O ejecta below the escape energy.
 *
 * <E | E < E_esc> = int_0^E_esc E^2/(E + U)^3 dE / int_0^E_esc E/(E + U)^3 dE, in closed
 * form with y = E + U.
 *
 * @param U      Surface binding energy, > 0
 * @param E_esc  Escape energy, in the same unit as U
 * @return Mean bound energy, in the unit of U.
 */
inline double sigmundThompsonMeanBoundEnergy(double U, double E_esc) {
    // Numerator and denominator integrals, both evaluated from y = U to y1 = E_esc + U
    const double y1 = E_esc + U;
    const double num = std::log(y1 / U) + 2.0 * U / y1 - 2.0 - U * U / (2.0 * y1 * y1) + 0.5;
    const double den = (1.0 - sigmundThompsonEscapeFraction(U, E_esc)) / (2.0 * U);
    return num / den;
}
/// Escape energy of an H2O molecule, m_H2O v_esc^2 / 2 = 0.3828 eV for v_esc = 2025 m s^-1 [eV].
inline double h2oEscapeEnergyEV() {
    return 0.5 * sputtering_constants::H2O_MASS * sputtering_constants::EUROPA_ESCAPE_VELOCITY *
           sputtering_constants::EUROPA_ESCAPE_VELOCITY / sputtering_constants::JOULE_PER_EV;
}

/**
 * @brief Parameters of the sputtering model.
 *
 * Mass accounting. The gross sputtered mass (about 60 kg s^-1 H2O-equivalent at
 * rate_scale 1, GLOBAL_H2O_RATE x H2O_MASS) is ice removed from the facet. It leaves as
 * H2O (fraction h2o_fraction) and radiolytic O2 + H2 (the remainder), and each product
 * has an escaping share. The non-escaping H2O is launched on ballistic hops and
 * redeposits through the transport kernel (multiscale path). The non-escaping O2 and H2
 * do not condense at Europa surface temperatures, so they never return as ice. They are
 * booked as an atmospheric reservoir, lost in steady state by ionization, dissociation
 * and pickup at the rate it is supplied. Surface ice loss to sputtering is then
 * escaped + reservoir = gross (1 - h2o_fraction (1 - e_H2O)).
 */
struct SputteringConfig {
    // Sputtering on or off
    bool enabled = true;

    // Multiplier on the global rate
    double rate_scale = 1.0;

    // Trailing/leading apex flux ratio, about 3 (Cassidy et al., 2013), >= 1
    double hemisphere_contrast = 3.0;

    // Flux factor at the poles, linear in |latitude| from 1 at the equator
    // (--sputter-polar-enhancement). Not from Cassidy et al. (2013). Default 1 (none),
    // the legacy parameter set uses 1.2.
    double polar_enhancement = 1.0;

    // Apply the temperature dependence of the yield (tau(T), or the legacy factor)
    bool temperature_dependent = true;

    // Legacy escape-only accounting (--sputter-legacy-escape-only): only the escaping
    // share is removed from the surface, and the non-escaping rest (about 78%) is neither
    // removed nor transported, so mass is not conserved. The species split is the
    // non-stoichiometric 0.85/0.10/0.05, and the multiscale deposition rescale uses the
    // (sublimation + sputtering) ratio. For reproducing earlier products only.
    bool legacy_escape_only = false;

    // Escaping share of each product in the legacy parameter set
    // (--sputter-escape-h2o, -o2, -h2). These are inputs, not traced to a table in
    // Cassidy et al. (2013). They agree qualitatively with Smyth and Marconi (2006,
    // Icarus 181) and Johnson et al. (2009, in "Europa", Univ. Arizona Press): sputtered
    // H2O mostly returns, H2 escapes readily, and O2 is lost from the atmosphere rather
    // than condensing. A Sigmund-Thompson distribution with U = 0.055 eV puts about 24%
    // of sputtered H2O above the escape energy, not 10%.
    double h2o_escape_fraction = 0.1;   // 10% escapes
    double o2_escape_fraction = 0.9;    // 90% escapes
    double h2_escape_fraction = 0.95;   // 95% escapes

    // H2O mass fraction f of the gross sputtered mass (--sputter-h2o-fraction), at T_ref
    // in the current parameter set (away from T_ref the radiolytic part follows tau(T)).
    // The remainder is O2 + H2 in the stoichiometric mass ratio of 2 H2O -> 2 H2 + O2,
    // m_O2 : 2 m_H2 = 7.94 : 1 with the masses above. 0.90 is from Cassidy et al. (2013),
    // the legacy set uses 0.85.
    double h2o_fraction = sputtering_constants::DEFAULT_H2O_FRACTION;

    // Parameter set: false for the current set described in the file header, true for
    // the legacy set (--sputter-legacy-params, implied by legacy_escape_only).
    // applyLegacyParams() sets the legacy values.
    bool legacy_params = false;
    /// True when the legacy parameter set is in use.
    bool legacyParams() const { return legacy_params || legacy_escape_only; }

    // Surface binding energy U [eV] of the Sigmund-Thompson distribution. Sets the H2O
    // escaping fraction and the launch temperature (current set only).
    double binding_energy_eV = sputtering_constants::DEFAULT_BINDING_ENERGY_EV;
    // tau(T) = [1 + q0 exp(-E_a/kT)] / [1 + q0 exp(-E_a/kT_ref)] on the radiolytic part
    // (current set): E_a [eV], T_ref [K], q0
    double radiolysis_activation_eV = sputtering_constants::RADIOLYSIS_ACTIVATION_EV;
    double radiolysis_reference_K = sputtering_constants::RADIOLYSIS_REFERENCE_T;
    double radiolysis_q0 = sputtering_constants::RADIOLYSIS_Q0;

    // Fate parameters, derived from U (current set) or stored (legacy set). Callers use
    // these accessors, because the raw fields hold the legacy values.
    /// Escaping fraction of sputtered H2O: e_H2O from U (current set) or h2o_escape_fraction.
    double h2oEscapeFraction() const {
        return legacyParams() ? h2o_escape_fraction
                              : sigmundThompsonEscapeFraction(binding_energy_eV, h2oEscapeEnergyEV());
    }
    double o2EscapeFraction() const { return legacyParams() ? o2_escape_fraction : 0.0; }  // O2: atmospheric loss
    double h2EscapeFraction() const { return legacyParams() ? h2_escape_fraction : 1.0; }  // H2 escapes
    /// Launch temperature of non-escaping sputtered H2O [K]: <E | E < E_esc>/(2k) (current
    /// set) or launch_temperature_K (legacy set).
    double launchTemperatureK() const {
        if (legacyParams()) return launch_temperature_K;
        return sigmundThompsonMeanBoundEnergy(binding_energy_eV, h2oEscapeEnergyEV()) *
               sputtering_constants::JOULE_PER_EV / (2.0 * sputtering_constants::BOLTZMANN_J);
    }
    /**
     * @brief Radiolytic yield relative to T_ref, tau(T) (current set).
     *
     * tau(T) = [1 + q0 exp(-E_a/kT)] / [1 + q0 exp(-E_a/kT_ref)], continuous and
     * increasing in T. For T <= 0 or NaN the T -> 0 limit 1/[1 + q0 exp(-E_a/kT_ref)] is
     * returned, and 1 when temperature_dependent is false.
     *
     * @param T  Surface temperature [K]
     * @return tau(T), > 0.
     */
    double radiolyticFactor(double T) const {
        if (!temperature_dependent) return 1.0;
        const double k_ev = sputtering_constants::BOLTZMANN_EV;
        if (!(T > 0.0)) return 1.0 / (1.0 + radiolysis_q0 * std::exp(-radiolysis_activation_eV /
                                                                    (k_ev * radiolysis_reference_K)));
        return (1.0 + radiolysis_q0 * std::exp(-radiolysis_activation_eV / (k_ev * T))) /
               (1.0 + radiolysis_q0 * std::exp(-radiolysis_activation_eV / (k_ev * radiolysis_reference_K)));
    }

    /// Set the legacy parameter values. Callers also set legacy_params.
    void applyLegacyParams() {
        h2o_fraction = 0.85;
        h2o_escape_fraction = 0.1;
        o2_escape_fraction = 0.9;
        h2_escape_fraction = 0.95;
        launch_temperature_K = 683.0;
        min_sputtering_temp = 50.0;
        polar_enhancement = 1.2;
    }

    // Legacy non-stoichiometric O2 and H2 mass fractions (O2:H2 = 2:1 by mass, against
    // 7.94:1 from radiolysis). Used only when legacy_escape_only is set.
    double legacy_o2_fraction = 0.10;
    double legacy_h2_fraction = 0.05;

    // Launch temperature [K] of the non-escaping sputtered H2O in the legacy parameter
    // set (--sputter-launch-temperature). The current set derives it from U through
    // launchTemperatureK() and does not read this field. The ballistic kernel is the
    // thermal (Maxwellian-flux) hop kernel, with mean launch energy 2kT. 683 K is the
    // Sigmund-Thompson mean bound energy for U = 0.055 eV, 0.118 eV / 2k. At 683 K the
    // hop scale 2kT/(m g) is about 480 km (0.31 R_Europa), where the kernel's flat,
    // uniform-gravity form underestimates the hop range, so the redistribution pattern
    // is approximate. The global mass accounting does not depend on this value.
    double launch_temperature_K = 683.0;
    bool launch_temperature_given = false;  // set by the CLI, invalid with legacy_escape_only

    // Optional per-facet ion map, current set only, read by
    // PTMExosphereIntegration::enableSputtering. File: uint64 count, then one float64
    // per facet in facet order. ion_map_absolute false: weights (--sputter-ion-map),
    // renormalized to an area-weighted mean of 1 at the N_tot target. true:
    // H2O-equivalent molecules cm^-2 s^-1 at T_ref (--sputter-ion-map-absolute), which
    // set the total as well.
    std::string ion_map_path;
    bool ion_map_absolute = false;
    // Optional per-facet radiolytic O2 production map, current set only
    // (--sputter-o2-map-absolute): O2 molecules cm^-2 s^-1, same file format. O2 then
    // comes from the map without tau(T), H2 is stoichiometric to it, and
    // H2O = gross - O2 - H2.
    std::string o2_map_path;

    // Below this temperature the legacy set sputters nothing. The current set has no
    // cutoff, because sputtering is not thermally activated.
    double min_sputtering_temp = 50.0;  // K

    /// O2 mass fraction of the gross sputtered mass. O2 + H2 + H2O fractions sum to 1.
    double o2Fraction() const {
        if (legacy_escape_only) return legacy_o2_fraction;
        const double m_o2 = sputtering_constants::O2_MASS;
        const double m_2h2 = 2.0 * sputtering_constants::H2_MASS;
        return (1.0 - h2o_fraction) * m_o2 / (m_o2 + m_2h2);
    }
    /// H2 mass fraction of the gross sputtered mass.
    double h2Fraction() const {
        if (legacy_escape_only) return legacy_h2_fraction;
        const double m_o2 = sputtering_constants::O2_MASS;
        const double m_2h2 = 2.0 * sputtering_constants::H2_MASS;
        return (1.0 - h2o_fraction) * m_2h2 / (m_o2 + m_2h2);
    }

    // Shares of the gross sputtered mass by fate. They sum to 1.
    // transport: non-escaping H2O, redeposited through the ballistic kernel.
    // escape:    escaping share of every product, lost to space.
    // reservoir: non-escaping O2 + H2, which do not condense and never return as ice
    //            (in the current set all of the O2, lost by ionization, dissociation
    //            and pickup).
    // In the current set these are the shares at T_ref. Per facet the composition
    // follows tau(T), and the multiscale path uses per-facet shares.
    double transportShare() const { return h2o_fraction * (1.0 - h2oEscapeFraction()); }
    double escapeShare() const {
        return h2o_fraction * h2oEscapeFraction() + o2Fraction() * o2EscapeFraction()
             + h2Fraction() * h2EscapeFraction();
    }
    double reservoirShare() const {
        return o2Fraction() * (1.0 - o2EscapeFraction()) + h2Fraction() * (1.0 - h2EscapeFraction());
    }

    /// Check every parameter's range. Throws std::invalid_argument on the first one out of range.
    void validate() const;

    SputteringConfig() = default;

    /// Configuration with sputtering off.
    static SputteringConfig disabled() {
        SputteringConfig cfg;
        cfg.enabled = false;
        return cfg;
    }
};

/**
 * @brief Per-facet sputtering rates for the current temperatures.
 *
 * Mass fluxes are in kg m^-2 s^-1. Written by SputteringModel::computeSputteringRates().
 */
struct SputteringState {
    // H2O-equivalent molecule flux of the gross, gross / m_H2O [m^-2 s^-1]. In the legacy
    // set, gross / m_H2O times the spatial weight.
    std::vector<double> ion_flux;
    // Dimensionless yield factor: gross / (gross at T_ref) in the current set, the
    // legacy temperature factor in the legacy set
    std::vector<double> sputtering_yield;
    std::vector<double> h2o_sputter_flux;   // H2O sputtered [kg m^-2 s^-1]
    std::vector<double> o2_production_flux; // O2 produced [kg m^-2 s^-1]
    std::vector<double> h2_production_flux; // H2 produced [kg m^-2 s^-1]
    std::vector<double> total_mass_loss;    // escaping share of all products, lost to space [kg m^-2 s^-1]
    // Non-escaping H2O [kg m^-2 s^-1]. The ballistic transport source on the multiscale
    // path. With legacy_escape_only it is a diagnostic, never removed or transported.
    std::vector<double> redeposition_flux;
    std::vector<double> gross_removal_flux; // all sputtered mass, the ice removed [kg m^-2 s^-1]
    std::vector<double> reservoir_flux;     // non-escaping O2 + H2, which do not condense [kg m^-2 s^-1]

    /// Allocate every array for num_faces facets, filled with zero.
    explicit SputteringState(size_t num_faces) {
        ion_flux.resize(num_faces, 0.0);
        sputtering_yield.resize(num_faces, 0.0);
        h2o_sputter_flux.resize(num_faces, 0.0);
        o2_production_flux.resize(num_faces, 0.0);
        h2_production_flux.resize(num_faces, 0.0);
        total_mass_loss.resize(num_faces, 0.0);
        redeposition_flux.resize(num_faces, 0.0);
        gross_removal_flux.resize(num_faces, 0.0);
        reservoir_flux.resize(num_faces, 0.0);
    }

    /// Set every rate to zero.
    void reset() {
        std::fill(ion_flux.begin(), ion_flux.end(), 0.0);
        std::fill(sputtering_yield.begin(), sputtering_yield.end(), 0.0);
        std::fill(h2o_sputter_flux.begin(), h2o_sputter_flux.end(), 0.0);
        std::fill(o2_production_flux.begin(), o2_production_flux.end(), 0.0);
        std::fill(h2_production_flux.begin(), h2_production_flux.end(), 0.0);
        std::fill(total_mass_loss.begin(), total_mass_loss.end(), 0.0);
        std::fill(redeposition_flux.begin(), redeposition_flux.end(), 0.0);
        std::fill(gross_removal_flux.begin(), gross_removal_flux.end(), 0.0);
        std::fill(reservoir_flux.begin(), reservoir_flux.end(), 0.0);
    }

    /// Per-facet mass flux the surface loses to sputtering [kg m^-2 s^-1]: the gross
    /// removal, or the escaping share only with legacy_escape_only.
    const std::vector<double>& surfaceRemovalFlux(bool legacy_escape_only) const {
        return legacy_escape_only ? total_mass_loss : gross_removal_flux;
    }
};

/**
 * @brief Per-facet sputtering rates from the ion-access pattern and the surface temperature.
 *
 * Call initializeSpatialDistribution() once (after setIonMap() and setO2Map(), if used),
 * then computeSputteringRates() each step. The equations are in the file header.
 */
class SputteringModel {
private:
    SputteringConfig config_;
    size_t num_faces_;

    // Spatial weight per facet: area-weighted mean 1 (current set) or count mean 1 (legacy)
    std::vector<double> spatial_weight_;
    bool spatial_initialized_ = false;

    // Current parameter set: H2O-equivalent molecule flux per facet at
    // T_ref [molecules m^-2 s^-1] before rate_scale, and its source.
    std::vector<double> ion_molecule_flux_;
    std::vector<double> ion_map_values_;   // optional per-face map (weights or absolute)
    bool ion_map_absolute_ = false;
    std::string ion_map_label_;
    double mesh_area_ = 0.0;               // [m^2]
    double ion_total_rate_ = 0.0;          // [molecules/s] at T_ref, before rate_scale
    std::vector<double> o2_map_values_;    // optional O2 map [cm^-2 s^-1]
    std::string o2_map_label_;
    double o2_map_total_rate_ = 0.0;       // [O2 molecules/s], before rate_scale

    // Molecule flux at the facet of largest weight [m^-2 s^-1]. Set, not read.
    double reference_ion_flux_ = 0.0;

    // Running totals from applySputteringMassLoss() [kg]
    double total_sputtered_mass_ = 0.0;
    double total_escaped_mass_ = 0.0;
    double total_redeposited_mass_ = 0.0;

public:
    /**
     * @brief Model for num_faces facets with the given parameters.
     *
     * @param num_faces  Number of mesh facets
     * @param config     Sputtering parameters
     */
    explicit SputteringModel(size_t num_faces, const SputteringConfig& config = SputteringConfig())
        : config_(config), num_faces_(num_faces) {
        spatial_weight_.resize(num_faces_, 1.0);
    }

    /**
     * @brief Set the per-facet ion flux pattern and its normalization.
     *
     * Current set: Phi_i = N_tot w_i / A with sum_i w_i a_i = A, from the ion map if one
     * is set, else from the longitude and latitude factors. An absolute map gives Phi_i
     * directly. Legacy set: weights normalized to a mean of 1 over facets. Must be called
     * before computeSputteringRates().
     *
     * @param face_centers     Facet centers [x, y, z] in the body-fixed frame
     * @param face_latitudes   Facet latitudes [deg], computed from the centers if empty
     * @param face_longitudes  Facet east longitudes [deg], computed from the centers if empty
     * @param face_areas       Facet areas [m^2], required by the current set
     * @throws std::invalid_argument on a size mismatch, a negative or non-finite weight
     *         or area, a map with the legacy set, or an O2 map whose radiolytic mass
     *         exceeds the gross on some facet.
     */
    void initializeSpatialDistribution(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<double>& face_latitudes = {},
        const std::vector<double>& face_longitudes = {},
        const std::vector<double>& face_areas = {});

    /**
     * @brief Set an optional per-facet ion map (current parameter set only).
     *
     * Call before initializeSpatialDistribution(). With absolute false the values are
     * weights of any scale, renormalized to an area-weighted mean of 1 with total
     * N_tot = 2e27 s^-1 x rate_scale. With absolute true they are H2O-equivalent
     * molecules cm^-2 s^-1 at T_ref and set both the pattern and the total.
     *
     * @param values    One value per facet
     * @param absolute  Values are fluxes rather than weights
     * @param label     Name used in messages
     */
    void setIonMap(const std::vector<double>& values, bool absolute, const std::string& label) {
        ion_map_values_ = values;
        ion_map_absolute_ = absolute;
        ion_map_label_ = label;
    }
    bool hasIonMap() const { return !ion_map_values_.empty(); }
    /** Set an optional per-facet O2 production map [O2 molecules cm^-2 s^-1] (see o2_map_path). */
    void setO2Map(const std::vector<double>& values, const std::string& label) {
        o2_map_values_ = values;
        o2_map_label_ = label;
    }
    bool hasO2Map() const { return !o2_map_values_.empty(); }
    /** Total O2 production of the map over the mesh [molecules/s], before rate_scale. */
    double o2MapTotalRate() const { return o2_map_total_rate_; }
    bool ionMapAbsolute() const { return ion_map_absolute_; }
    /** Total H2O-equivalent rate at T_ref over the mesh [molecules/s], before rate_scale. */
    double ionTotalRate() const { return ion_total_rate_; }
    double meshArea() const { return mesh_area_; }
    /** Per-facet H2O-equivalent molecule flux at T_ref [m^-2 s^-1], before rate_scale. */
    double ionMoleculeFlux(size_t i) const {
        return (i < ion_molecule_flux_.size()) ? ion_molecule_flux_[i] : 0.0;
    }

    /**
     * @brief Per-facet sputtering rates and product fluxes for the current temperatures.
     *
     * Current set: gross = m_H2O Phi_i rate_scale [f + (1 - f) tau(T_i)], split into H2O,
     * O2 and H2 and then by fate. Legacy set: the gross is the mean flux times the spatial
     * weight times the legacy temperature factor, and is zero below min_sputtering_temp.
     * If sputtering is off, the distribution is not initialized, or a size differs, the
     * state is reset to zero (the last two with a message).
     *
     * @param temperatures  Surface temperature per facet [K]
     * @param face_areas    Facet areas [m^2] (only the size is checked)
     * @param state         Output rates, overwritten
     */
    void computeSputteringRates(
        const std::vector<double>& temperatures,
        const std::vector<double>& face_areas,
        SputteringState& state) const;

    /**
     * @brief Remove sputtered H2O from the accumulated ice (per-timestep path).
     *
     * Each facet loses h2o_sputter_flux dt, capped at the ice available. The radiolytic
     * O2 + H2 share of the gross is not removed. The removed mass is split into escaped
     * and redeposited totals with the H2O escaping fraction, and the escaping shares of
     * O2 and H2 are added to the escaped total. Nothing is transported here.
     *
     * @param state             Rates from computeSputteringRates()
     * @param accumulated_mass  Ice per facet [kg m^-2], updated in place
     * @param face_areas        Facet areas [m^2]
     * @param dt                Time step [s]
     * @return Mass escaped this step [kg].
     */
    double applySputteringMassLoss(
        const SputteringState& state,
        std::vector<double>& accumulated_mass,
        const std::vector<double>& face_areas,
        double dt);

    /// Spatial weight of a facet (mean 1, see spatial_weight_), 0 out of range.
    double getSpatialWeight(size_t face_idx) const {
        return (face_idx < spatial_weight_.size()) ? spatial_weight_[face_idx] : 0.0;
    }

    const SputteringConfig& getConfig() const { return config_; }
    void setConfig(const SputteringConfig& config) { config_ = config; }

    void setEnabled(bool enabled) { config_.enabled = enabled; }
    bool isEnabled() const { return config_.enabled; }

    bool isSpatialInitialized() const { return spatial_initialized_; }

    void setRateScale(double scale) { config_.rate_scale = scale; }
    double getRateScale() const { return config_.rate_scale; }

    // Running totals since the last resetStatistics() [kg]
    double getTotalSputteredMass() const { return total_sputtered_mass_; }
    double getTotalEscapedMass() const { return total_escaped_mass_; }
    double getTotalRedeposited() const { return total_redeposited_mass_; }
    void resetStatistics() {
        total_sputtered_mass_ = 0.0;
        total_escaped_mass_ = 0.0;
        total_redeposited_mass_ = 0.0;
    }

    /// Print the parameters, the expected global rates and the mass accounting shares.
    void printConfig() const;

private:
    /**
     * @brief Longitude factor of the ion flux, peaked at the trailing apex.
     *
     * F = 1/C + (1 - 1/C) (1 + cos(lon - 270 deg))/2, with C = hemisphere_contrast:
     * 1 at the trailing apex (270 W) and 1/C at the leading apex (90 W).
     *
     * @param longitude  West longitude [deg], 0-360
     * @return Flux factor, 1/C to 1 (0.33 to 1 for C = 3).
     */
    double computeLongitudeFluxFactor(double longitude) const;

    /**
     * @brief Latitude factor of the ion flux, 1 + (P - 1) |lat|/90 with P = polar_enhancement.
     *
     * @param latitude  Latitude [deg], -90 to 90
     * @return Flux factor, 1 at the equator to P at the poles (1 everywhere for the default P = 1).
     */
    double computeLatitudeFluxFactor(double latitude) const;

    /**
     * @brief Temperature factor of the whole yield in the legacy parameter set.
     *
     * [1 + q0 exp(-Q/kT)] / [1 + q0 exp(-Q/kT_ref)] with q0 = 1000, Q = 0.06 eV and
     * T_ref = 100 K for T >= 80 K, and 1 below 80 K or when the temperature dependence is
     * off. The factor drops from 1 to 0.599 at 80 K.
     *
     * @param temperature  Surface temperature [K]
     * @return Yield factor, 0.599 to 1 below T_ref and above 1 above it.
     */
    double computeTemperatureYieldFactor(double temperature) const;

    /**
     * @brief West longitude in 0-360 deg from an east longitude.
     *
     * Europa's trailing apex is at 270 W and the leading apex at 90 W.
     *
     * @param lon_deg  East longitude [deg]
     * @return West longitude [deg], 0-360.
     */
    static double toWestLongitude(double lon_deg);
};

// ============================================================================
// Inline definitions
// ============================================================================

inline double SputteringModel::computeLongitudeFluxFactor(double longitude) const {
    // Cosine in longitude, centered on the trailing apex at 270 W

    double lon_rad = longitude * M_PI / 180.0;
    double trailing_apex_rad = 270.0 * M_PI / 180.0;

    double cos_angle = std::cos(lon_rad - trailing_apex_rad);

    // Map cos_angle in [-1, 1] linearly to [1/contrast, 1]
    double min_factor = 1.0 / config_.hemisphere_contrast;
    double factor = min_factor + (1.0 - min_factor) * (cos_angle + 1.0) / 2.0;

    return factor;
}

inline double SputteringModel::computeLatitudeFluxFactor(double latitude) const {
    double abs_lat = std::abs(latitude);

    // Linear from 1 at the equator to polar_enhancement at the poles
    double factor = 1.0 + (config_.polar_enhancement - 1.0) * (abs_lat / 90.0);

    return factor;
}

inline double SputteringModel::computeTemperatureYieldFactor(double temperature) const {
    if (!config_.temperature_dependent || temperature <= 0.0) {
        return 1.0;
    }

    // Legacy step: 1 below 80 K
    if (temperature < sputtering_constants::LOW_TEMP_THRESHOLD) {
        return 1.0;
    }

    // [1 + q0 exp(-Q/kT)], normalized to 1 at T_ref
    double q0 = sputtering_constants::TEMP_PREFACTOR;
    double Q = sputtering_constants::TEMP_ACTIVATION_ENERGY;
    double kT = sputtering_constants::BOLTZMANN_EV * temperature;
    double kT_ref = sputtering_constants::BOLTZMANN_EV * sputtering_constants::REFERENCE_TEMP;

    double yield_T = 1.0 + q0 * std::exp(-Q / kT);
    double yield_ref = 1.0 + q0 * std::exp(-Q / kT_ref);

    return yield_T / yield_ref;
}

inline double SputteringModel::toWestLongitude(double lon_deg) {
    double west_lon = std::fmod(-lon_deg + 360.0, 360.0);
    if (west_lon < 0) west_lon += 360.0;
    return west_lon;
}

} // namespace exosphere
} // namespace ptm

#endif // SPUTTERING_MODEL_H
