/**
 * @file ice_crystallization_model.h
 * @brief Crystalline fraction of surface water ice under thermal crystallization and radiation amorphization.
 *
 * Per facet the crystalline fraction phi obeys
 * dphi/dt = k_cryst (1 - phi) - k_amorph phi, solved exactly over each step.
 * k_cryst is an Arrhenius rate from the Avrami kinetics of Mitchell et al. (2017, Icarus),
 * with an Avrami exponent that falls with porosity. k_amorph is the radiation dose rate
 * divided by the amorphization dose (Famá et al., 2010, Surface Science). The dose rate
 * follows a parametric trailing/leading and polar pattern after Nordheim et al. (2022,
 * PSJ), scaled to the amorphization timescale of about 15 days of Cartwright et al.
 * (2025, PSJ). Newly deposited ice is amorphous and dilutes the crystalline fraction by
 * mass.
 */

#ifndef ICE_CRYSTALLIZATION_MODEL_H
#define ICE_CRYSTALLIZATION_MODEL_H

#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <iomanip>

namespace ptm {
namespace exosphere {

/// Physical constants and default parameters of the crystallization model.
namespace crystallization_constants {
    // Gas constant [J mol^-1 K^-1]
    constexpr double R_GAS = 8.314;

    // Activation energy of crystallization [J mol^-1], the mean of 60-64 kJ/mol
    // (Mitchell et al., 2017, Table 2, stage 2)
    constexpr double DEFAULT_ACTIVATION_ENERGY = 62000.0;  // 62 kJ/mol (mean)

    // Pre-exponential factor K_0^(1/n) [s^-1] (Mitchell et al., 2017, Table 2)
    constexpr double DEFAULT_PRE_EXPONENTIAL = 3.9e19;

    // Avrami exponent, from about 4 for compact ice to about 1.5 for porous ice
    // (Mitchell et al., 2017), interpolated linearly in porosity up to POROSITY_MAX
    constexpr double N_LOW_POROSITY = 4.0;    // Compact ice (porosity ~ 0)
    constexpr double N_HIGH_POROSITY = 1.5;   // Highly porous ice (porosity ~ 0.7)
    constexpr double POROSITY_MAX = 0.7;      // Maximum porosity for interpolation

    // Dose that amorphizes crystalline ice [eV per 16 amu]
    // (Famá et al., 2010, Leto and Baratta, 2003)
    constexpr double DEFAULT_AMORPHIZATION_DOSE = 3.0;

    // Dose rate at the trailing apex on the equator [eV molecule^-1 s^-1], set so that the
    // amorphization time there is about 15 days (Cartwright et al., 2025):
    // 3.0 eV / (15 x 86400 s) = 2.3e-6
    constexpr double DEFAULT_BASE_DOSE_RATE = 2.3e-6;

    // Trailing/leading dose ratio, after the S+ ion flux ratio of about 5 (Nordheim et al., 2022)
    constexpr double DEFAULT_HEMISPHERE_DOSE_CONTRAST = 5.0;

    // Pole/equator dose ratio, after the about 2.5x enhancement of 1 keV O+ and S+
    // (Nordheim et al., 2022)
    constexpr double DEFAULT_POLAR_DOSE_ENHANCEMENT = 2.5;

    // Porosity at the equator and the poles. Cartwright et al. (2025) cite 40-70% for the
    // leading hemisphere from ALMA 3 mm observations. The polar value and the linear
    // latitude dependence have no source.
    constexpr double DEFAULT_EQUATORIAL_POROSITY = 0.50;
    constexpr double DEFAULT_POLAR_POROSITY = 0.20;

    // Below this temperature k_cryst is set to zero [K]. At 80 K the Arrhenius rate gives
    // a timescale near 1e13 yr.
    constexpr double MIN_CRYSTALLIZATION_TEMP = 80.0;

    // Julian year [s]
    constexpr double SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0;
}

/// Parameters of the crystallization model (defaults in crystallization_constants).
struct CrystallizationConfig {
    bool enabled = false;

    // --- Avrami kinetics (Mitchell et al., 2017) ---

    // Activation energy [J/mol]
    double activation_energy = crystallization_constants::DEFAULT_ACTIVATION_ENERGY;

    // Pre-exponential factor K_0^(1/n) [s^-1]
    double pre_exponential = crystallization_constants::DEFAULT_PRE_EXPONENTIAL;

    // Avrami exponent for compact ice (porosity ~ 0)
    double n_low_porosity = crystallization_constants::N_LOW_POROSITY;

    // Avrami exponent for porous ice (porosity ~ 0.7)
    double n_high_porosity = crystallization_constants::N_HIGH_POROSITY;

    // --- Amorphization (Famá et al., 2010, Cartwright et al., 2025) ---

    // Amorphization dose [eV/molecule]
    double amorphization_dose = crystallization_constants::DEFAULT_AMORPHIZATION_DOSE;

    // Dose rate at the trailing apex on the equator [eV/(molecule·s)]
    double base_dose_rate = crystallization_constants::DEFAULT_BASE_DOSE_RATE;

    // Trailing/leading dose ratio, >= 1
    double hemisphere_dose_contrast = crystallization_constants::DEFAULT_HEMISPHERE_DOSE_CONTRAST;

    // Pole/equator dose ratio
    double polar_dose_enhancement = crystallization_constants::DEFAULT_POLAR_DOSE_ENHANCEMENT;

    // --- Porosity parameters ---

    // Porosity at the equator (within the 40-70% cited by Cartwright et al., 2025)
    double equatorial_porosity = crystallization_constants::DEFAULT_EQUATORIAL_POROSITY;

    // Porosity at the poles
    double polar_porosity = crystallization_constants::DEFAULT_POLAR_POROSITY;

    // --- Initial state ---

    // Initial crystalline fraction (0 = fully amorphous, 1 = fully crystalline)
    double initial_crystalline_fraction = 0.0;

    // Below this temperature k_cryst = 0 [K]
    double min_crystallization_temp = crystallization_constants::MIN_CRYSTALLIZATION_TEMP;
};


/**
 * @brief Crystalline fraction of surface ice per facet.
 *
 * Thermal crystallization raises it and radiation amorphization lowers it. Porosity and
 * dose rate are fixed per facet by initializePorosity() and initializeRadiationDoseRate().
 * The crystalline fraction itself is held by the caller.
 */
class IceCrystallizationModel {
private:
    CrystallizationConfig config_;
    size_t num_faces_;

    // Per-facet values set at initialization
    std::vector<double> radiation_dose_rate_;  // [eV/(molecule·s)] per face
    std::vector<double> porosity_;             // [0-1] per face

public:
    /**
     * @brief Model for num_faces facets.
     *
     * Porosity starts at the equatorial value and the dose rate at zero on every facet.
     *
     * @param num_faces  Number of mesh facets
     * @param config     Model parameters
     */
    explicit IceCrystallizationModel(size_t num_faces,
                                      const CrystallizationConfig& config = CrystallizationConfig())
        : config_(config), num_faces_(num_faces) {
        radiation_dose_rate_.resize(num_faces_, 0.0);
        porosity_.resize(num_faces_, config_.equatorial_porosity);
    }

    // --- Initialization ---

    /**
     * @brief Set porosity per facet, linear in |latitude| from the equatorial to the polar value.
     *
     * The result is limited to 0.05-0.70.
     *
     * @param latitudes  Facet center latitudes [deg], one per facet
     */
    void initializePorosity(const std::vector<double>& latitudes) {
        for (size_t i = 0; i < num_faces_; ++i) {
            double abs_lat = std::abs(latitudes[i]);
            double t = abs_lat / 90.0;  // 0 at equator, 1 at pole

            porosity_[i] = config_.equatorial_porosity
                         + (config_.polar_porosity - config_.equatorial_porosity) * t;

            porosity_[i] = std::clamp(porosity_[i], 0.05, 0.70);
        }
    }

    /**
     * @brief Set the radiation dose rate per facet from computeRadiationDoseRate().
     *
     * @param latitudes   Facet center latitudes [deg]
     * @param longitudes  Facet center east longitudes [deg]
     */
    void initializeRadiationDoseRate(const std::vector<double>& latitudes,
                                     const std::vector<double>& longitudes) {
        for (size_t i = 0; i < num_faces_; ++i) {
            radiation_dose_rate_[i] = computeRadiationDoseRate(latitudes[i], longitudes[i]);
        }
    }

    /**
     * @brief Set every facet's crystalline fraction to initial_crystalline_fraction.
     *
     * @param crystalline_fraction  One entry per facet, already sized
     */
    void initializeCrystallineFraction(std::vector<double>& crystalline_fraction) const {
        for (size_t i = 0; i < num_faces_; ++i) {
            crystalline_fraction[i] = config_.initial_crystalline_fraction;
        }
    }

    // --- Core Physics ---

    /**
     * @brief Avrami exponent, n = n_low + (n_high - n_low) min(porosity/0.7, 1).
     *
     * @param porosity  Pore volume fraction, 0-1
     * @return n, from n_low_porosity (4) at zero porosity to n_high_porosity (1.5) at 0.7 and above.
     */
    inline double avramiExponent(double porosity) const {
        double t = std::clamp(porosity / crystallization_constants::POROSITY_MAX, 0.0, 1.0);
        return config_.n_low_porosity
             + (config_.n_high_porosity - config_.n_low_porosity) * t;
    }

    /**
     * @brief Effective first-order crystallization rate [s^-1].
     *
     *     k_cryst = n K_0^(1/n) exp(-E_a/(R T))
     *
     * with K_0^(1/n) = pre_exponential and E_a = activation_energy (Mitchell et al., 2017).
     * The Avrami law X = 1 - exp(-(k t)^n), with k = K_0^(1/n) exp(-E_a/(R T)), gives
     * dX/dt = n k (k t)^(n-1) (1 - X). The model keeps its coefficient at k t = 1, n k, as
     * a constant first-order rate in dphi/dt = k_cryst (1 - phi). This is an approximation:
     * the Avrami rate is slower early and faster late. Zero below min_crystallization_temp.
     *
     * @param temperature_K  Surface temperature [K]
     * @param porosity       Pore volume fraction, 0-1
     * @return k_cryst [s^-1], >= 0.
     */
    inline double crystallizationRate(double temperature_K, double porosity) const {
        if (temperature_K < config_.min_crystallization_temp) return 0.0;

        double n = avramiExponent(porosity);
        double k_inv_n = config_.pre_exponential
                       * std::exp(-config_.activation_energy
                                / (crystallization_constants::R_GAS * temperature_K));

        // First-order rate for dphi/dt = k_eff (1 - phi), k_eff = n k (k_inv_n is k)
        return n * k_inv_n;
    }

    /**
     * @brief Amorphization rate k_amorph = dose_rate / amorphization_dose [s^-1] (Famá et al., 2010).
     *
     * @param dose_rate  Energy deposition rate [eV molecule^-1 s^-1]
     * @return k_amorph [s^-1], 0 if amorphization_dose <= 0.
     */
    inline double amorphizationRate(double dose_rate) const {
        if (config_.amorphization_dose <= 0.0) return 0.0;
        return dose_rate / config_.amorphization_dose;
    }

    /**
     * @brief Radiation dose rate at a location, a parametric pattern after Nordheim et al. (2022).
     *
     *     D = D0 [1/C + (1 - 1/C) (1 + cos(lon_E - 90 deg))/2] [1 + (P - 1) (|lat|/90)^1.5]
     *
     * with D0 = base_dose_rate, C = hemisphere_dose_contrast and P = polar_dose_enhancement.
     * The trailing apex is at 90 E (270 W).
     *
     * @param latitude_deg   Latitude [deg], -90 to 90
     * @param longitude_deg  East longitude [deg]
     * @return Dose rate [eV molecule^-1 s^-1].
     */
    double computeRadiationDoseRate(double latitude_deg, double longitude_deg) const {
        // Longitude factor, largest at the trailing apex. With sub-Jupiter at 0 deg, the
        // trailing apex is 90 deg east of it (270 W), as in Cassidy et al. (2013) and
        // Nordheim et al. (2022). Longitudes here are east-positive, as in the mesh.
        double trailing_angle_rad = (longitude_deg - 90.0) * M_PI / 180.0;
        double cos_trailing = std::cos(trailing_angle_rad);

        // Map cos from [-1, 1] linearly to [1/contrast, 1]
        double min_factor = 1.0 / config_.hemisphere_dose_contrast;
        double lon_factor = min_factor + (1.0 - min_factor) * std::max(0.0, (cos_trailing + 1.0) / 2.0);

        // Latitude factor, from 1 at the equator to polar_dose_enhancement at the poles
        double abs_lat = std::abs(latitude_deg);
        double lat_factor = 1.0 + (config_.polar_dose_enhancement - 1.0)
                          * std::pow(abs_lat / 90.0, 1.5);

        return config_.base_dose_rate * lon_factor * lat_factor;
    }

    /**
     * @brief Advance one facet's crystalline fraction over a step at fixed temperature.
     *
     * Exact solution of dphi/dt = k_cryst (1 - phi) - k_amorph phi with constant rates:
     *
     *     phi(t + dt) = phi_eq + (phi(t) - phi_eq) exp(-(k_cryst + k_amorph) dt),
     *     phi_eq = k_cryst / (k_cryst + k_amorph)
     *
     * Unchanged if k_cryst + k_amorph < 1e-30 s^-1.
     *
     * @param dt                    Time step [s]
     * @param temperature_K         Surface temperature [K]
     * @param face_idx              Facet index (selects porosity and dose rate)
     * @param crystalline_fraction  Crystalline fraction, 0-1, updated in place
     */
    void evolveCrystallinity(double dt, double temperature_K, size_t face_idx,
                             double& crystalline_fraction) const {
        double porosity = porosity_[face_idx];
        double dose_rate = radiation_dose_rate_[face_idx];

        double k_cryst = crystallizationRate(temperature_K, porosity);
        double k_amorph = amorphizationRate(dose_rate);

        double k_total = k_cryst + k_amorph;
        if (k_total < 1e-30) return;  // No change if both rates are negligible

        double phi_eq = k_cryst / k_total;

        double decay = std::exp(-k_total * dt);
        crystalline_fraction = phi_eq + (crystalline_fraction - phi_eq) * decay;

        crystalline_fraction = std::clamp(crystalline_fraction, 0.0, 1.0);
    }

    /**
     * @brief Advance every facet's crystalline fraction with evolveCrystallinity().
     *
     * @param dt                    Time step [s]
     * @param temperatures          Surface temperature per facet [K]
     * @param crystalline_fraction  Crystalline fraction per facet, 0-1, updated in place
     */
    void evolveAllFaces(double dt, const std::vector<double>& temperatures,
                        std::vector<double>& crystalline_fraction) const {
        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            evolveCrystallinity(dt, temperatures[i], i, crystalline_fraction[i]);
        }
    }

    /**
     * @brief Advance every facet's crystalline fraction with a given time-averaged k_cryst.
     *
     * Used over a multi-timescale epoch, where temperature varies much faster than the
     * epoch. The rate passed in is the time average <k_cryst(T(t))>. The rate at the mean
     * temperature, k_cryst(<T>), would be biased low (Jensen's inequality, k_cryst being
     * exponential in 1/T), by orders of magnitude near 125 K, where k_cryst passes the
     * default amorphization rate. The update is the same exact solution as
     * evolveCrystallinity().
     *
     * @param dt                    Time step [s], typically one epoch
     * @param k_cryst_per_face      Time-averaged crystallization rate per facet [s^-1]
     * @param crystalline_fraction  Crystalline fraction per facet, 0-1, updated in place
     */
    void evolveAllFacesWithRate(double dt,
                                const std::vector<double>& k_cryst_per_face,
                                std::vector<double>& crystalline_fraction) const {
        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            double k_cryst = k_cryst_per_face[i];
            double k_amorph = amorphizationRate(radiation_dose_rate_[i]);
            double k_total = k_cryst + k_amorph;
            if (k_total < 1e-30) continue;

            double phi_eq = k_cryst / k_total;
            double decay = std::exp(-k_total * dt);
            double phi = phi_eq + (crystalline_fraction[i] - phi_eq) * decay;
            crystalline_fraction[i] = std::clamp(phi, 0.0, 1.0);
        }
    }

    /**
     * @brief Dilute the crystalline fraction with newly deposited amorphous ice.
     *
     * Vapor deposited at Europa surface temperatures is taken to be amorphous, so
     * phi <- phi m / (m + dm). Unchanged if either mass is <= 0.
     *
     * @param deposited_mass        Newly deposited ice dm [kg m^-2]
     * @param existing_ice_mass     Ice m before deposition [kg m^-2]
     * @param crystalline_fraction  Crystalline fraction, updated in place
     */
    static void applyDepositionalAmorphization(double deposited_mass,
                                               double existing_ice_mass,
                                               double& crystalline_fraction) {
        if (deposited_mass <= 0.0 || existing_ice_mass <= 0.0) return;

        // Mass-weighted mean with the deposit at phi = 0
        double total_mass = existing_ice_mass + deposited_mass;
        crystalline_fraction = crystalline_fraction * existing_ice_mass / total_mass;
    }

    // --- Accessors ---

    const CrystallizationConfig& getConfig() const { return config_; }
    const std::vector<double>& getPorosity() const { return porosity_; }
    const std::vector<double>& getRadiationDoseRate() const { return radiation_dose_rate_; }

    double getPorosity(size_t face_idx) const { return porosity_[face_idx]; }
    double getRadiationDoseRate(size_t face_idx) const { return radiation_dose_rate_[face_idx]; }

    /**
     * @brief Crystallization timescale 1/k_cryst of a facet [yr].
     *
     * @param temperature_K  Surface temperature [K]
     * @param face_idx       Facet index
     * @return 1/k_cryst [yr], or -1 if k_cryst < 1e-30 s^-1.
     */
    double crystallizationTimescale_yr(double temperature_K, size_t face_idx) const {
        double k = crystallizationRate(temperature_K, porosity_[face_idx]);
        if (k < 1e-30) return -1.0;
        return 1.0 / (k * crystallization_constants::SECONDS_PER_YEAR);
    }

    /**
     * @brief Amorphization timescale 1/k_amorph of a facet [yr].
     *
     * @param face_idx  Facet index
     * @return 1/k_amorph [yr], or -1 if k_amorph < 1e-30 s^-1.
     */
    double amorphizationTimescale_yr(size_t face_idx) const {
        double k = amorphizationRate(radiation_dose_rate_[face_idx]);
        if (k < 1e-30) return -1.0;
        return 1.0 / (k * crystallization_constants::SECONDS_PER_YEAR);
    }

    // --- Diagnostics ---

    /// Print the parameters and crystallization timescales at 86-132 K for the polar and equatorial porosity.
    void printConfig() const {
        std::cout << "\n=== Ice Crystallization Model ===" << std::endl;
        std::cout << "  Activation energy: " << config_.activation_energy / 1000.0 << " kJ/mol"
                  << " (Mitchell et al. 2017)" << std::endl;
        std::cout << "  Pre-exponential K0^(1/n): " << std::scientific
                  << config_.pre_exponential << " s^-1" << std::endl;
        std::cout << "  Avrami exponent range: " << std::fixed << std::setprecision(1)
                  << config_.n_high_porosity << " (porous) to "
                  << config_.n_low_porosity << " (compact)" << std::endl;
        std::cout << "  Amorphization dose: " << config_.amorphization_dose
                  << " eV/molecule (Fama et al. 2010)" << std::endl;
        std::cout << "  Base dose rate: " << std::scientific << config_.base_dose_rate
                  << " eV/(molecule s)" << std::endl;
        std::cout << "  Hemisphere dose contrast: " << std::fixed << std::setprecision(1)
                  << config_.hemisphere_dose_contrast << ":1 (Nordheim et al. 2022)" << std::endl;
        std::cout << "  Polar dose enhancement: " << config_.polar_dose_enhancement
                  << "x" << std::endl;
        std::cout << "  Porosity range: " << std::setprecision(0)
                  << (config_.polar_porosity * 100) << "% (poles) to "
                  << (config_.equatorial_porosity * 100) << "% (equator)" << std::endl;
        std::cout << "  Initial crystalline fraction: " << std::setprecision(2)
                  << (config_.initial_crystalline_fraction * 100) << "%" << std::endl;

        // Timescales at sample temperatures
        std::cout << "\n  Crystallization timescales (low porosity / high porosity):" << std::endl;
        double temps[] = {86.0, 100.0, 110.0, 120.0, 132.0};
        for (double T : temps) {
            double k_low = crystallizationRate(T, config_.polar_porosity);
            double k_high = crystallizationRate(T, config_.equatorial_porosity);
            auto format_time = [](double k) -> std::string {
                if (k < 1e-30) return ">> Gyr";
                double tau_s = 1.0 / k;
                double tau_yr = tau_s / (365.25 * 24 * 3600);
                if (tau_yr > 1e9) return "> Gyr";
                if (tau_yr > 1e6) {
                    char buf[32];
                    snprintf(buf, sizeof(buf), "%.1f Myr", tau_yr / 1e6);
                    return buf;
                }
                if (tau_yr > 1) {
                    char buf[32];
                    snprintf(buf, sizeof(buf), "%.1f yr", tau_yr);
                    return buf;
                }
                double tau_days = tau_s / 86400.0;
                if (tau_days > 1) {
                    char buf[32];
                    snprintf(buf, sizeof(buf), "%.1f days", tau_days);
                    return buf;
                }
                double tau_hr = tau_s / 3600.0;
                char buf[32];
                snprintf(buf, sizeof(buf), "%.1f hours", tau_hr);
                return buf;
            };
            std::cout << "    T=" << std::fixed << std::setprecision(0) << T << " K: "
                      << format_time(k_low) << " / " << format_time(k_high) << std::endl;
        }

        // Amorphization timescale at the trailing apex on the equator
        double k_amorph = amorphizationRate(config_.base_dose_rate);
        if (k_amorph > 0) {
            double tau_amorph_days = 1.0 / (k_amorph * 86400.0);
            std::cout << "  Amorphization timescale (trailing equator): "
                      << std::setprecision(1) << tau_amorph_days << " days" << std::endl;
        }

        std::cout << std::fixed;
    }

    /// Print the mean and range of the crystalline fraction and the facet counts above 0.9 and below 0.1.
    void printStatistics(const std::vector<double>& crystalline_fraction) const {
        double sum = 0.0, min_val = 1.0, max_val = 0.0;
        size_t n_crystalline = 0, n_amorphous = 0, n_mixed = 0;

        for (size_t i = 0; i < num_faces_; ++i) {
            double phi = crystalline_fraction[i];
            sum += phi;
            min_val = std::min(min_val, phi);
            max_val = std::max(max_val, phi);

            if (phi > 0.9) n_crystalline++;
            else if (phi < 0.1) n_amorphous++;
            else n_mixed++;
        }

        double mean = sum / num_faces_;

        std::cout << "\n=== Crystallinity Statistics ===" << std::endl;
        std::cout << "  Mean crystalline fraction: " << std::fixed << std::setprecision(2)
                  << (mean * 100) << "%" << std::endl;
        std::cout << "  Range: " << (min_val * 100) << "% - " << (max_val * 100) << "%" << std::endl;
        std::cout << "  Mostly crystalline (>90%): " << n_crystalline << " faces" << std::endl;
        std::cout << "  Mostly amorphous (<10%): " << n_amorphous << " faces" << std::endl;
        std::cout << "  Mixed: " << n_mixed << " faces" << std::endl;
    }
};

} // namespace exosphere
} // namespace ptm

#endif // ICE_CRYSTALLIZATION_MODEL_H
