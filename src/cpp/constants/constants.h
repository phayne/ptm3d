/**
 * @file constants.h
 * @brief Physical, astronomical and planetary constants used by the engine.
 *
 * Defined in constants.cpp. Radii are mean radii in kilometers unless stated.
 */
#ifndef PTM_THERMAL_CONSTANTS_H
#define PTM_THERMAL_CONSTANTS_H

#include <string>

namespace ptm_thermal {
namespace constants {

// Physical constants. All four are exact in the SI (CODATA 2018).
extern const double SPEED_OF_LIGHT;       // Speed of light in vacuum [m s^-1]
extern const double STEFAN_BOLTZMANN;     // Stefan-Boltzmann constant [W m^-2 K^-4]
extern const double BOLTZMANN_CONSTANT;   // Boltzmann constant [J K^-1]
extern const double PLANCK_CONSTANT;      // Planck constant [J s]

// Mathematical constants and unit conversions
extern const double PI;                  // pi
extern const double DEG_TO_RAD;          // [rad deg^-1]
extern const double RAD_TO_DEG;          // [deg rad^-1]
extern const double SECONDS_PER_DAY;     // [s]

// Astronomical constants
extern const double ASTRONOMICAL_UNIT;    // Astronomical unit [m] (IAU 2012, exact)
extern const double AU_TO_KM;            // Astronomical unit [km]
extern const double KM_PER_AU;           // Astronomical unit [km], same value as AU_TO_KM
extern const double SUN_RADIUS;          // Nominal solar radius [km] (IAU 2015)
extern const double SOLAR_LUMINOSITY;     // Nominal solar luminosity [W] (IAU 2015)
extern const double SOLAR_CONSTANT;       // Solar irradiance at 1 AU [W m^-2] (IAU 2015)
extern const double SOLAR_CONSTANT_1AU;   // Same value as SOLAR_CONSTANT [W m^-2]

// Planets that can be the primary of a satellite. Each IR_FLUX is the flux
// emitted at the planet's surface, sigma T^4 with T the TEMPERATURE beside it.
extern const double JUPITER_RADIUS;       // Mean radius [km]
extern const double JUPITER_MASS;         // [kg]
extern const double JUPITER_TEMPERATURE;  // Effective temperature [K]
extern const double JUPITER_BOND_ALBEDO;  // Bond albedo
extern const double JUPITER_IR_FLUX;      // Emitted flux at the surface [W m^-2]

extern const double EARTH_RADIUS;               // Mean radius [km]
extern const double EARTH_MASS;                 // [kg]
extern const double EARTH_TEMPERATURE;          // Effective temperature [K]
extern const double EARTH_BOND_ALBEDO;          // Bond albedo
extern const double EARTH_IR_FLUX;              // Emitted flux at the surface [W m^-2]

extern const double MARS_RADIUS;                // Mean radius [km]
extern const double MARS_MASS;                  // [kg]
extern const double MARS_TEMPERATURE;           // Effective temperature [K]
extern const double MARS_BOND_ALBEDO;           // Bond albedo
extern const double MARS_IR_FLUX;               // Emitted flux at the surface [W m^-2]

extern const double SATURN_RADIUS;             // Mean radius [km]
extern const double SATURN_MASS;               // [kg]
extern const double SATURN_TEMPERATURE;        // Effective temperature [K]
extern const double SATURN_BOND_ALBEDO;        // Bond albedo
extern const double SATURN_IR_FLUX;            // Emitted flux at the surface [W m^-2]


// Europa
extern const double EUROPA_RADIUS;        // Mean radius [km]
extern const double EUROPA_MASS;          // [kg]
extern const double EUROPA_ORBIT_RADIUS;  // Semi-major axis of the orbit about Jupiter [km]
extern const double EUROPA_SEMI_MAJOR_AXIS; // Same value as EUROPA_ORBIT_RADIUS [km]
extern const double EUROPA_ALBEDO;        // Bond albedo
extern const double EUROPA_EMISSIVITY;    // Surface emissivity
extern const double EUROPA_SOLAR_CONSTANT;  // Solar irradiance at Europa, approximate [W m^-2]
extern const double EUROPA_ORBITAL_PERIOD;  // [day]

// Aliases of the Jupiter and Europa values above
extern const double PRIMARY_RADIUS;       // [km]
extern const double PRIMARY_MASS;         // [kg]
extern const double PRIMARY_TEMPERATURE;  // [K]
extern const double PRIMARY_BOND_ALBEDO;  // Bond albedo
extern const double PRIMARY_IR_FLUX;      // [W m^-2]
extern const double PRIMARY_DISTANCE;     // Europa's semi-major axis [km]
extern const double BODY_RADIUS;          // [km]
extern const double BODY_MASS;          // [kg]
extern const double BODY_ALBEDO;         // Bond albedo
extern const double BODY_EMISSIVITY;     // Surface emissivity
extern const double BODY_SOLAR_CONSTANT; // [W m^-2]
extern const double BODY_ORBITAL_PERIOD; // [day]

// Typical bulk properties of water ice
extern const double DEFAULT_THERMAL_CONDUCTIVITY;  // [W m^-1 K^-1]
extern const double DEFAULT_HEAT_CAPACITY;         // [J kg^-1 K^-1]
extern const double DEFAULT_DENSITY;               // [kg m^-3]

// Simulation defaults
extern const double DEFAULT_TIMESTEP;          // [s]
extern const double DEFAULT_GRID_RESOLUTION;   // [m]
extern const double CONVERGENCE_TOLERANCE;     // [K]
extern const double N_SOLAR_SAMPLES;          // Default number of solar-disk samples

// NAIF integer codes, as strings
extern const std::string EUROPA_SPICE_ID;      // Europa
extern const std::string JUPITER_SPICE_ID;     // Jupiter
extern const std::string SUN_SPICE_ID;         // Sun

extern const double EPSILON;              // Small threshold for floating-point comparisons

/**
 * @brief Check each planet's (TEMPERATURE, IR_FLUX) pair against IR_FLUX = sigma T^4.
 *
 * The IR flux constants are fluxes at the emitting surface, so each must equal
 * sigma T^4 for its own temperature. The check runs once when the library is
 * loaded and writes a warning to stderr for each pair that disagrees.
 *
 * @param rel_tol  Fractional tolerance (0.05 = 5%)
 * @return True if every pair agrees within rel_tol.
 */
bool checkPrimaryBodyConstants(double rel_tol = 0.05);

} // namespace constants
} // namespace ptm_thermal

#endif // PTM_THERMAL_CONSTANTS_H