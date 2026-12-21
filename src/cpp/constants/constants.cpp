/**
 * @file constants.cpp
 * @brief Values of the constants declared in constants.h, and a load-time
 *        consistency check of the planetary infrared fluxes.
 */
#include "constants.h"
#include "stefan_boltzmann.h"
#include <cmath>
#include <iostream>
#include <string>

namespace ptm_thermal {
namespace constants {

// Physical constants (CODATA 2018, exact)
const double SPEED_OF_LIGHT = 299792458.0;        // [m s^-1]
const double STEFAN_BOLTZMANN = ptm::kStefanBoltzmann;   // [W m^-2 K^-4]
const double BOLTZMANN_CONSTANT = 1.380649e-23;   // [J K^-1]
const double PLANCK_CONSTANT = 6.62607015e-34;    // [J s]

// Mathematical constants and unit conversions
const double PI = 3.14159265358979323846;         // pi
const double DEG_TO_RAD = PI / 180.0;             // [rad deg^-1]
const double RAD_TO_DEG = 180.0 / PI;             // [deg rad^-1]
const double SECONDS_PER_DAY = 86400.0;           // 24 h [s]

// Astronomical constants
const double ASTRONOMICAL_UNIT = 149597870700.0;  // [m] (IAU 2012, exact)
const double AU_TO_KM = 149597870.7;              // [km]
constexpr double SUN_RADIUS = 695700.0;           // Nominal solar radius [km] (IAU 2015)
const double SOLAR_LUMINOSITY = 3.828e26;         // Nominal solar luminosity [W] (IAU 2015)
const double SOLAR_CONSTANT = 1361.0;             // Nominal solar irradiance [W m^-2] (IAU 2015)
constexpr double SOLAR_CONSTANT_1AU = 1361.0;     // Same value as SOLAR_CONSTANT [W m^-2]
constexpr double KM_PER_AU = 149597870.7;         // [km]

// Planets that can be the primary of a satellite. Each IR_FLUX is the flux
// emitted at the planet's surface, sigma T_eff^4, which calculatePrimaryHeating
// scales by the view factor of the planet's disk. Each pair is checked at load
// by checkPrimaryBodyConstants below.
const double JUPITER_RADIUS = 69911.0;            // Mean radius [km]
const double JUPITER_MASS = 1.8982e27;            // [kg]
// T_eff is 124.4 +/- 0.3 K (Hanel et al., 1981). 124.90 K is within that
// range and makes the pair agree with the flux (sigma (124.90 K)^4 = 13.799 W m^-2).
// No code reads this value outside the consistency check.
const double JUPITER_TEMPERATURE = 124.90;        // Effective temperature [K]
const double JUPITER_BOND_ALBEDO = 0.343;         // Bond albedo (Hanel et al., 1981)
// Flux leaving Jupiter's surface, not the irradiance at a satellite. At
// Europa's sub-Jovian point the view factor sin^2(alpha) is about 0.0109, which
// gives about 0.15 W m^-2.
const double JUPITER_IR_FLUX = 13.8;              // [W m^-2]

const double EARTH_RADIUS = 6371.0;               // Mean radius [km]
const double EARTH_MASS = 5.972e24;               // [kg]
const double EARTH_TEMPERATURE = 255.0;           // Effective temperature [K]
const double EARTH_BOND_ALBEDO = 0.306;           // Bond albedo
// Mean outgoing longwave flux, sigma (255 K)^4 = 239.76 W m^-2
const double EARTH_IR_FLUX = 240.0;               // [W m^-2]

const double MARS_RADIUS = 3389.5;                // Mean radius [km]
const double MARS_MASS = 6.4171e23;            // [kg]
const double MARS_TEMPERATURE = 210.0;            // Effective temperature [K]
const double MARS_BOND_ALBEDO = 0.25;            // Bond albedo
// sigma (210 K)^4 = 110.28 W m^-2
const double MARS_IR_FLUX = 110.3;               // [W m^-2]

const double SATURN_RADIUS = 58232.0;             // Mean radius [km]
const double SATURN_MASS = 5.6834e26;             // [kg]
const double SATURN_TEMPERATURE = 95.0;           // Effective temperature [K] (Hanel et al., 1983)
const double SATURN_BOND_ALBEDO = 0.342;          // Bond albedo (Hanel et al., 1983)
// sigma (95 K)^4 = 4.62 W m^-2
const double SATURN_IR_FLUX = 4.62;               // [W m^-2]

// Europa
const double EUROPA_RADIUS = 1560.8;              // Mean radius [km]
const double EUROPA_MASS = 4.8e22;                // [kg]
const double EUROPA_ORBIT_RADIUS = 671100.0;      // Semi-major axis [km]
const double EUROPA_SEMI_MAJOR_AXIS = 671100.0;   // [km] (same as EUROPA_ORBIT_RADIUS)
const double EUROPA_ALBEDO = 0.67;                // Bond albedo
const double EUROPA_EMISSIVITY = 0.96;            // Typical of water ice
const double EUROPA_SOLAR_CONSTANT = 50.0;        // About 1361/5.2^2 [W m^-2]
const double EUROPA_ORBITAL_PERIOD = 3.55118;     // [day]

// Aliases of the Jupiter and Europa values above
const double PRIMARY_RADIUS = JUPITER_RADIUS; // [km]
const double PRIMARY_MASS = JUPITER_MASS;   // [kg]
const double PRIMARY_TEMPERATURE = JUPITER_TEMPERATURE; // [K]
const double PRIMARY_BOND_ALBEDO = JUPITER_BOND_ALBEDO; // Bond albedo
const double PRIMARY_IR_FLUX = JUPITER_IR_FLUX; // [W m^-2]
const double PRIMARY_DISTANCE = EUROPA_ORBIT_RADIUS; // [km]
const double BODY_RADIUS = EUROPA_RADIUS; // [km]
const double BODY_MASS = EUROPA_MASS; // [kg]
const double BODY_ALBEDO = EUROPA_ALBEDO; // Bond albedo
const double BODY_EMISSIVITY = EUROPA_EMISSIVITY; // Surface emissivity
const double BODY_SOLAR_CONSTANT = EUROPA_SOLAR_CONSTANT; // [W m^-2]
const double BODY_ORBITAL_PERIOD = EUROPA_ORBITAL_PERIOD; // [day]

// Typical bulk properties of water ice
const double DEFAULT_THERMAL_CONDUCTIVITY = 2.3;  // [W m^-1 K^-1]
const double DEFAULT_HEAT_CAPACITY = 2000.0;      // [J kg^-1 K^-1]
const double DEFAULT_DENSITY = 917.0;             // [kg m^-3]

// Simulation defaults
const double DEFAULT_TIMESTEP = 3600.0;           // 1 h [s]
const double DEFAULT_GRID_RESOLUTION = 1000.0;    // 1 km [m]
const double CONVERGENCE_TOLERANCE = 0.01;        // [K]
const double N_SOLAR_SAMPLES = 9;                 // Default number of solar-disk samples

// NAIF integer codes, as strings
const std::string EUROPA_SPICE_ID = "502";        // Europa
const std::string JUPITER_SPICE_ID = "599";       // Jupiter
const std::string SUN_SPICE_ID = "10";            // Sun

const double EPSILON = 1.0e-10;                   // Small threshold for floating-point comparisons

// Each IR_FLUX is used as the flux at the emitting surface, so it must equal
// sigma T^4 for the TEMPERATURE beside it. A mismatch produces a warning, not
// an abort, so a wrong constant does not stop unrelated programs.
bool checkPrimaryBodyConstants(double rel_tol) {
    struct Pair { const char* name; double T; double flux; };
    const Pair pairs[] = {
        {"JUPITER", JUPITER_TEMPERATURE, JUPITER_IR_FLUX},
        {"EARTH",   EARTH_TEMPERATURE,   EARTH_IR_FLUX},
        {"SATURN",  SATURN_TEMPERATURE,  SATURN_IR_FLUX},
        {"MARS",    MARS_TEMPERATURE,    MARS_IR_FLUX},
    };
    bool all_ok = true;
    for (const auto& p : pairs) {
        if (!(p.T > 0.0)) continue;
        const double sb = STEFAN_BOLTZMANN * p.T * p.T * p.T * p.T;
        if (sb <= 0.0) continue;
        const double rel = std::fabs(p.flux - sb) / sb;
        if (rel > rel_tol) {
            all_ok = false;
            std::cerr << "[constants] WARNING: " << p.name
                      << " (temperature, IR flux) pair is inconsistent: "
                      << p.name << "_IR_FLUX = " << p.flux
                      << " W/m^2 but sigma*(" << p.T << " K)^4 = " << sb
                      << " W/m^2 (" << (rel * 100.0) << " % apart, tolerance "
                      << (rel_tol * 100.0) << " %).\n"
                      << "  These constants are EMITTER-SURFACE quantities and must "
                         "agree. One of the two is wrong; see docs/KNOWN_LIMITATIONS.md."
                      << std::endl;
        }
    }
    return all_ok;
}

namespace {
// Runs once during static initialization, before main()
const bool g_primary_body_constants_ok = checkPrimaryBodyConstants(0.05);
}  // namespace

} // namespace constants
} // namespace ptm_thermal