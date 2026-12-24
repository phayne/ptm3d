/**
 * @file planetary_properties.h
 * @brief Built-in thermophysical properties of the Moon, Europa and Mercury.
 */
#ifndef PLANETARY_PROPERTIES_H
#define PLANETARY_PROPERTIES_H

#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <iostream>

namespace thermal {

/**
 * @brief Planetary bodies that a configuration can name.
 *
 * Only the bodies in implementedBodies() have properties in this file.
 * ENCELADUS, TITAN, MARS and CERES fall to the default case of
 * PlanetaryData::getProperties() and receive Europa's values. They remain
 * because IlluminationModel::setPlanetaryBody handles all seven named bodies,
 * and a configuration that names one is stopped by name (isImplementedBody)
 * rather than mapped to another body.
 */
enum class PlanetaryBody {
    MOON,
    MERCURY,
    EUROPA,
    ENCELADUS,
    TITAN,
    MARS,
    CERES,
    CUSTOM
};

/**
 * @brief Thermophysical, orbital and SPICE properties of one body.
 *
 * Density follows rho(z) = rhod - (rhod - rhos) exp(-z/H) and contact
 * conductivity follows kc(z) = kd - (kd - ks) exp(-z/H)
 * (Hayne et al., 2017, Eqs. A2 and A5).
 */
struct ThermophysicalProperties {
    // day is the solar (synodic) day, sunrise to sunrise, not the sidereal
    // rotation period. It is the period of the solar forcing and sets the hour
    // angle, the diurnal skin depth and depth grid (skinDepth), the time step
    // (getTimeStep), the length of equilibration and the output cadence. On
    // Mercury the two periods differ by a factor of three.
    double day;           // Solar (synodic) day [s]
    double year;          // Orbital period [s]
    double rAU;           // Distance from the Sun [AU]
    double S;             // Solar flux at that distance [W m^-2]

    // Surface properties
    double albedo;        // Bond albedo at normal incidence, A0
    double emissivity;    // Infrared emissivity
    double Qb;            // Interior heat flow [W m^-2]

    // Thermal properties
    double ks;            // Contact conductivity at the surface [W m^-1 K^-1]
    double kd;            // Contact conductivity at depth [W m^-1 K^-1]
    double rhos;          // Density at the surface [kg m^-3]
    double rhod;          // Density at depth [kg m^-3]
    double H;             // e-folding depth of density and conductivity [m]
    double cp0;           // Constant term c0 of the heat capacity polynomial [J kg^-1 K^-1]

    // Heat capacity cp(T) = cp0 + c1 T + c2 T^2 + ... [J kg^-1 K^-1], with
    // cpCoeff = {c1, c2, ...}. An empty cpCoeff gives a constant cp = cp0.
    std::vector<double> cpCoeff;
    // Albedo law A(theta) = A0 + a (theta/(pi/4))^3 + b (theta/(pi/2))^8, with
    // albedoCoef = {a, b} (Hayne et al., 2017, Eq. A8). Empty: A = A0.
    std::vector<double> albedoCoef;

    std::string spice_metakernel;  // SPICE meta-kernel file name

    double body_radius_km = 0.0;  // Mean radius [km]. 0 = use the mesh as given

    // Regolith material, used by the ice retention product (ice/ice_retention.h),
    // which fills the pores of the regolith with ice. "silicate": rock grains of
    // density grain_density, with porosity 1 - rho(z)/grain_density.
    // "water_ice": grains of ice, for which the pore-ice model does not apply and
    // the product is not made. "": not known (a generic body), and the grain
    // density comes from thermal.ice_stability.grain_density_kgm3.
    std::string regolith_material;
    double grain_density = 0.0;   // Grain density [kg m^-3]. 0 = not known
};

/// cp(T) = cp0 + sum_j cpCoeff[j] T^(j+1) [J kg^-1 K^-1] (Hayne et al., 2017, Eq. A6).
/// Values below 100 are replaced by 600 J kg^-1 K^-1. Used by thermal_property_map.cpp and
/// lunar_property_map_generator.
inline double cpAtT(const ThermophysicalProperties& props, double T) {
    double cp = props.cp0;
    double T_pow = T;
    for (size_t j = 0; j < props.cpCoeff.size(); ++j) {
        cp += props.cpCoeff[j] * T_pow;
        T_pow *= T;
    }
    if (cp < 100.0) cp = 600.0;
    return cp;
}

/**
 * @brief Bodies with built-in properties.
 *
 * These are the values of simulation.body that run without a generic_body block.
 * Any other name has no properties here, and ptm_thermal_sim stops with an
 * error at configuration time unless a generic_body block supplies them.
 *
 * @return Canonical body names.
 *
 * @note Adding a body needs a getXxxProperties() function, a row here and a
 *       regenerated src/python/ptm/body_capabilities.py.
 *       src/python/tests/test_body_capabilities.py fails until the three agree.
 */
inline const std::vector<std::string>& implementedBodies() {
    static const std::vector<std::string> kImplementedBodies = {
        "Moon", "Europa", "Mercury"
    };
    return kImplementedBodies;
}

/// True if name is in implementedBodies(), ignoring case. If canonical is not
/// null, it receives the spelling from the list ("Moon" for "moon").
inline bool isImplementedBody(const std::string& name, std::string* canonical = nullptr) {
    std::string lower_name = name;
    std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    for (const auto& body : implementedBodies()) {
        std::string lower_body = body;
        std::transform(lower_body.begin(), lower_body.end(), lower_body.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower_name == lower_body) {
            if (canonical) *canonical = body;
            return true;
        }
    }
    return false;
}

/// The implemented bodies as one phrase ("Moon, Europa or Mercury"), for error messages.
inline std::string implementedBodiesList() {
    const auto& bodies = implementedBodies();
    std::string out;
    for (size_t i = 0; i < bodies.size(); ++i) {
        if (i > 0) out += (i + 1 == bodies.size()) ? " or " : ", ";
        out += bodies[i];
    }
    return out;
}

/// Built-in properties of each implemented body.
class PlanetaryData {
public:
    /// Properties of body. Bodies without properties here receive Europa's as
    /// placeholders (see PlanetaryBody).
    static ThermophysicalProperties getProperties(PlanetaryBody body) {
        switch (body) {
            case PlanetaryBody::EUROPA:
                return getEuropaProperties();
            case PlanetaryBody::MOON:
                return getMoonProperties();
            case PlanetaryBody::MERCURY:
                return getMercuryProperties();
            default:
                return getEuropaProperties();
        }
    }
    
    /// Properties of the body called name, ignoring case. Any other name
    /// receives Europa's properties as placeholders, with a one-time note on
    /// stderr.
    static ThermophysicalProperties getPropertiesByName(const std::string& name) {
        std::string lower_name = name;
        for (auto& c : lower_name) c = std::tolower(c);
        
        if (lower_name == "europa") return getProperties(PlanetaryBody::EUROPA);
        if (lower_name == "moon") return getProperties(PlanetaryBody::MOON);
        if (lower_name == "mercury") return getProperties(PlanetaryBody::MERCURY);

        // Only the generic-body path reaches here. thermal::Planet is built from
        // the body name before the generic_body block is read, so it holds these
        // placeholders until the generic body overwrites them field by field.
        // Every other unknown name is stopped at configuration time
        // (isImplementedBody).
        static bool warned = false;
        if (!warned) {
            std::cerr << "Note: body '" << name << "' is not one of the "
                      << "implemented bodies (" << implementedBodiesList()
                      << "); seeding placeholder properties that the "
                         "generic_body: block must overwrite. If this run has "
                         "no generic_body: block it is already being refused."
                      << std::endl;
            warned = true;
        }
        return getProperties(PlanetaryBody::EUROPA);
    }

private:
    static ThermophysicalProperties getEuropaProperties() {
        ThermophysicalProperties props;
        
        // Synchronous rotation: the solar day is the orbital period about Jupiter
        props.day = 3.55 * 24 * 3600;    // [s]
        props.year = 3.55 * 24 * 3600;   // [s]
        props.rAU = 5.2;                 // [AU]
        props.S = 52.0;                  // [W m^-2]
        
        props.albedo = 0.5;
        props.emissivity = 0.9;
        props.Qb = 0.03;                 // [W m^-2]
        
        // Porous ice regolith. The values give a thermal inertia
        // sqrt(k rho cp) = sqrt(0.0096 * 500 * 750) = 60 J m^-2 K^-1 s^-1/2
        // at the surface at 100 K.
        props.ks = 0.0096;               // [W m^-1 K^-1]
        props.kd = 0.05;                 // [W m^-1 K^-1]
        props.rhos = 500.0;              // [kg m^-3]
        props.rhod = 700.0;              // [kg m^-3]
        props.H = 0.07;                  // [m]
        props.regolith_material = "water_ice";
        props.cp0 = 0.0;                 // [J kg^-1 K^-1]

        // cp = 7.49 T [J kg^-1 K^-1], the slope of the water ice fit cp = 90 + 7.49 T
        // (Klinger, 1981) without its constant term. cp(100 K) = 749 J kg^-1 K^-1, about 11%
        // below that fit, so the thermal inertia is about 5% low.
        props.cpCoeff = {7.49};          // c1 [J kg^-1 K^-2]
        props.albedoCoef = {};           // albedo independent of incidence
        
        props.spice_metakernel = "europa.tm";
        props.body_radius_km = 1560.8;

        return props;
    }

    // Hayne et al. (2017), Global regolith thermophysical properties of the Moon
    // from the Diviner Lunar Radiometer Experiment, JGR Planets, Table A1
    static ThermophysicalProperties getMoonProperties() {
        ThermophysicalProperties props;

        props.day = 29.530588 * 24 * 3600;    // synodic month [s]
        props.year = 365.25 * 24 * 3600;      // Earth's orbital period [s]
        props.rAU = 1.0;                      // [AU]
        props.S = 1361.0;                     // [W m^-2] (Kopp and Lean, 2011)

        props.albedo = 0.12;                  // A0, lunar average (Vasavada et al., 2012)
        props.emissivity = 0.95;
        props.Qb = 0.018;                     // [W m^-2] (Langseth et al., 1976)

        props.ks = 7.4e-4;                    // [W m^-1 K^-1]
        props.kd = 3.4e-3;                    // [W m^-1 K^-1]
        props.rhos = 1100.0;                  // [kg m^-3]
        props.rhod = 1800.0;                  // [kg m^-3]
        props.H = 0.06;                       // global average [m]
        props.regolith_material = "silicate";
        props.grain_density = 3100.0;         // [kg m^-3] (Carrier et al., 1991, Lunar Sourcebook)
        props.cp0 = -3.6125;                  // c0 [J kg^-1 K^-1]

        // cp(T) = c0 + c1 T + c2 T^2 + c3 T^3 + c4 T^4 (Hayne et al., 2017,
        // Eq. A6), with c0 in cp0. Valid from below 90 K to above 400 K, and
        // negative below 1.3 K.
        props.cpCoeff = {2.7431, 2.3616e-3, -1.2340e-5, 8.9093e-9};

        props.albedoCoef = {0.06, 0.25};      // a, b of Eq. A8

        props.spice_metakernel = "moon.tm";
        props.body_radius_km = 1737.4;

        return props;
    }

    static ThermophysicalProperties getMercuryProperties() {
        ThermophysicalProperties props;

        // Mercury is in a 3:2 spin-orbit resonance, so the solar day is
        // P_solar = 1/(1/P_sidereal - 1/P_orbital) = 3 P_sidereal = 175.938 d,
        // two Mercury years. The static_assert keeps the three periods
        // consistent if one is edited.
        constexpr double kMercurySiderealRotationDays = 58.646;
        constexpr double kMercuryOrbitalPeriodDays    = 87.969;
        constexpr double kMercurySolarDayDays         = 3.0 * kMercurySiderealRotationDays;
        static_assert(
            kMercurySolarDayDays * (1.0 / kMercurySiderealRotationDays
                                    - 1.0 / kMercuryOrbitalPeriodDays) > 0.9999 &&
            kMercurySolarDayDays * (1.0 / kMercurySiderealRotationDays
                                    - 1.0 / kMercuryOrbitalPeriodDays) < 1.0001,
            "Mercury's solar day must equal 1/(1/P_sidereal - 1/P_orbital); "
            "one of the three periods was edited without the others");

        props.day = kMercurySolarDayDays * 24 * 3600;   // solar day [s]
        props.year = kMercuryOrbitalPeriodDays * 24 * 3600; // [s]
        props.rAU = 0.387;               // mean distance [AU]
        props.S = 9126.6;                // [W m^-2]
        
        props.albedo = 0.07;
        props.emissivity = 0.93;
        props.Qb = 0.02;                 // [W m^-2]
        
        props.ks = 0.002;                // [W m^-1 K^-1]
        props.kd = 2.0;                  // [W m^-1 K^-1]
        props.rhos = 1800.0;             // [kg m^-3]
        props.rhod = 2200.0;             // [kg m^-3]
        props.H = 0.1;                   // [m]
        props.regolith_material = "silicate";
        props.grain_density = 3100.0;    // lunar value, assumed [kg m^-3]
        props.cp0 = 800.0;               // [J kg^-1 K^-1]
        
        props.cpCoeff = {0.25, 0.0};     // cp = 800 + 0.25 T [J kg^-1 K^-1]
        props.albedoCoef = {0.02, 0.0};  // a, b of the albedo law

        props.spice_metakernel = "mercury.tm";
        props.body_radius_km = 2439.7;

        return props;
    }
};

} // namespace thermal

#endif // PLANETARY_PROPERTIES_H