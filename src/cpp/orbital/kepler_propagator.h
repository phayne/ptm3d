/**
 * @file kepler_propagator.h
 * @brief Two-body Keplerian orbit propagation from osculating elements.
 */
#ifndef KEPLER_PROPAGATOR_H
#define KEPLER_PROPAGATOR_H

#include "orbital_elements.h"
#include <array>
#include <cmath>

namespace orbital {

/**
 * @brief Two-body orbit propagator.
 *
 * The mean anomaly M = M0 + n t advances at the mean motion n. Kepler's
 * equation M = E - e sin E gives the eccentric anomaly E, from which the radius
 * r = a (1 - e cos E) and the true anomaly f follow. The in-plane position
 * (r cos f, r sin f) is rotated into the J2000 ecliptic frame by Omega, i and
 * omega. Positions are relative to the central body. Time t is in seconds
 * from the element epoch.
 */
class KeplerianPropagator {
public:
    /**
     * @brief Store the elements and precompute the mean motion and rotation.
     * @param elements  Orbital elements, with 0 <= e < 1 and a > 0
     * @throws std::invalid_argument if e or a is out of range.
     */
    explicit KeplerianPropagator(const OrbitalElements& elements);

    /// Position relative to the central body, J2000 ecliptic [km], t_seconds [s] from the epoch
    std::array<double, 3> getPosition(double t_seconds) const;

    /// Distance from the central body [AU] (heliocentric when the Sun is central)
    double getHeliocentricDistanceAU(double t_seconds) const;

    /// True anomaly f [rad], in [0, 2 pi]
    double getTrueAnomaly(double t_seconds) const;

    /// Distance from the central body r = a (1 - e cos E) [km]
    double getOrbitalRadius(double t_seconds) const;

    /// Orbital period [s]
    double getOrbitalPeriod() const { return elements_.orbitalPeriod(); }

    /// Orbital elements
    const OrbitalElements& elements() const { return elements_; }

    /// Seconds from the element epoch at Julian date jd (both on the TDB scale)
    double jdToSecondsFromEpoch(double jd) const {
        return (jd - elements_.epoch_jd) * 86400.0;
    }

    /// Seconds from the element epoch at ephemeris time et [s past J2000 TDB]
    double etToSecondsFromEpoch(double et) const {
        // J2000 is JD 2451545.0 (TDB)
        double jd = 2451545.0 + et / 86400.0;
        return jdToSecondsFromEpoch(jd);
    }

private:
    OrbitalElements elements_;

    // Mean motion n [rad s^-1]
    double mean_motion_;

    // Semi-major axis a [km]
    double a_km_;

    // Rotation from the orbital plane (x toward perihelion) to the J2000
    // ecliptic, R = Rz(Omega) Rx(i) Rz(omega) as rotations of the vector
    std::array<std::array<double, 3>, 3> rotation_matrix_;

    /// Fill rotation_matrix_ from Omega, i and omega
    void precomputeRotationMatrix();

    /**
     * @brief Solve Kepler's equation M = E - e sin E for the eccentric anomaly E.
     *
     * Halley's method from the starting value E = M (e <= 0.1) or
     * E = M + e sin M (1 + e cos M), the expansion of E to second order in e.
     * Iteration stops when the step is below 1e-15 rad, or after 30 steps.
     *
     * @param M  Mean anomaly [rad], any value (reduced to [0, 2 pi))
     * @param e  Eccentricity, 0 <= e < 1
     * @return Eccentric anomaly E [rad].
     */
    double solveKeplerEquation(double M, double e) const;

    /// True anomaly from tan(f/2) = sqrt((1 + e)/(1 - e)) tan(E/2) [rad]
    double eccentricToTrueAnomaly(double E, double e) const;

    /// r = a (1 - e cos E) [km]
    double radiusFromEccentricAnomaly(double E) const;

    /// M = M0 + n t [rad], not reduced to [0, 2 pi)
    double meanAnomalyAtTime(double t_seconds) const;
};

} // namespace orbital

#endif // KEPLER_PROPAGATOR_H
