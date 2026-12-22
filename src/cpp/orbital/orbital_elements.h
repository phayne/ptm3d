/**
 * @file orbital_elements.h
 * @brief Keplerian orbital elements and standard gravitational parameters.
 */
#ifndef ORBITAL_ELEMENTS_H
#define ORBITAL_ELEMENTS_H

#include <cmath>

namespace orbital {

// Standard gravitational parameters GM [m^3 s^-2]
namespace gm {
    constexpr double SUN = 1.32712440018e20;     // GM_Sun
    constexpr double JUPITER = 1.26686534e17;    // GM_Jupiter
    constexpr double SATURN = 3.7931187e16;      // GM_Saturn
    constexpr double EARTH = 3.986004418e14;     // GM_Earth
} // namespace gm

/**
 * @brief Osculating Keplerian elements of an orbit about a central body.
 *
 * Angles are referred to the J2000 ecliptic and equinox. With the default
 * gm_central the central body is the Sun.
 */
struct OrbitalElements {
    double semi_major_axis_au = 1.0;              // Semi-major axis a [AU], > 0
    double eccentricity = 0.0;                    // Eccentricity e, 0 <= e < 1
    double inclination_deg = 0.0;                 // Inclination i [deg]
    double lon_ascending_node_deg = 0.0;          // Longitude of the ascending node Omega [deg]
    double arg_perihelion_deg = 0.0;              // Argument of perihelion omega [deg]
    double mean_anomaly_at_epoch_deg = 0.0;       // Mean anomaly M0 at epoch_jd [deg]
    double epoch_jd = 2451545.0;                  // Epoch, Julian date (TDB), default J2000.0
    double gm_central = gm::SUN;                 // GM of the central body [m^3 s^-2]

    /// Semi-major axis [m]
    double semiMajorAxisMeters() const {
        return semi_major_axis_au * AU_TO_M;
    }

    /// Orbital period P = 2 pi sqrt(a^3/GM) (Kepler's third law) [s]
    double orbitalPeriod() const {
        double a_m = semiMajorAxisMeters();
        return 2.0 * M_PI * std::sqrt(a_m * a_m * a_m / gm_central);
    }

    /// Mean motion n = sqrt(GM/a^3) [rad s^-1]
    double meanMotion() const {
        double a_m = semiMajorAxisMeters();
        return std::sqrt(gm_central / (a_m * a_m * a_m));
    }

    // Astronomical unit [m] and [km] (IAU 2012)
    static constexpr double AU_TO_M = 1.495978707e11;
    static constexpr double AU_TO_KM = 1.495978707e8;
};

} // namespace orbital

#endif // ORBITAL_ELEMENTS_H
