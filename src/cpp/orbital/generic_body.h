/**
 * @file generic_body.h
 * @brief Definition of a generic body: shape, orbit, spin, thermophysical
 *        properties and ephemeris source.
 */
#ifndef GENERIC_BODY_H
#define GENERIC_BODY_H

#include "orbital_elements.h"
#include "spin_state.h"
#include "body_shape.h"
#include "../thermal/planetary_properties.h"
#include <string>

namespace orbital {

/// Everything that defines a generic body for a thermal simulation
struct GenericBody {
    std::string name = "CustomBody";

    BodyShape shape;

    // Orbit about the Sun by default (see OrbitalElements::gm_central)
    OrbitalElements orbit;

    SpinState spin;

    // Thermophysical properties. day, year, rAU and S are set by updateDerivedProperties().
    thermal::ThermophysicalProperties thermo;

    // Ephemeris from the orbital elements (KEPLERIAN) or from SPICE kernels
    enum EphemerisSource { KEPLERIAN, SPICE };
    EphemerisSource ephemeris_source = KEPLERIAN;
    std::string spice_metakernel;   // Required when ephemeris_source == SPICE
    std::string spice_body_id;      // NAIF ID for SPICE queries (e.g. "2000269")

    /**
     * @brief Set thermo.day, year, rAU and S from the orbit and spin.
     *
     * The solar day is P_syn = 1 / |1/P_sid - 1/P_orb|, or P_sid when the two
     * periods differ by 1 s or less or either is not positive. S = 1361 W m^-2 / a^2, with a the
     * semi-major axis in AU. Copies the SPICE metakernel path when one is used.
     */
    void updateDerivedProperties() {
        double sidereal_day_s = spin.spin_period_s;
        double orbital_period_s = orbit.orbitalPeriod();

        // Solar day for prograde rotation, 1 / |1/P_sid - 1/P_orb|
        if (sidereal_day_s > 0.0 && orbital_period_s > 0.0 &&
            std::abs(sidereal_day_s - orbital_period_s) > 1.0) {
            thermo.day = 1.0 / std::abs(1.0 / sidereal_day_s - 1.0 / orbital_period_s);
        } else {
            thermo.day = sidereal_day_s;  // Synchronous rotation, or a period not set
        }

        thermo.year = orbital_period_s;
        thermo.rAU = orbit.semi_major_axis_au;  // Semi-major axis [AU]

        // Solar irradiance at the semi-major axis
        constexpr double SOLAR_CONSTANT_1AU = 1361.0;  // [W m^-2]
        if (thermo.rAU > 0.0) {
            thermo.S = SOLAR_CONSTANT_1AU / (thermo.rAU * thermo.rAU);
        }

        if (ephemeris_source == SPICE && !spice_metakernel.empty()) {
            thermo.spice_metakernel = spice_metakernel;
        }
    }

    /**
     * @brief Check the name, shape, orbit, spin, albedo, emissivity and SPICE settings.
     * @param error_msg  Set to the first problem found
     * @return True if every check passes.
     */
    bool validate(std::string& error_msg) const {
        if (name.empty()) {
            error_msg = "Body name is empty";
            return false;
        }
        if (!shape.isValid()) {
            error_msg = "Invalid shape parameters for body '" + name + "'";
            return false;
        }
        if (orbit.semi_major_axis_au <= 0.0) {
            error_msg = "Semi-major axis must be positive for body '" + name + "'";
            return false;
        }
        if (orbit.eccentricity < 0.0 || orbit.eccentricity >= 1.0) {
            error_msg = "Eccentricity must be in [0, 1) for body '" + name + "'";
            return false;
        }
        if (spin.spin_period_s <= 0.0) {
            error_msg = "Spin period must be positive for body '" + name + "'";
            return false;
        }
        if (thermo.albedo < 0.0 || thermo.albedo > 1.0) {
            error_msg = "Albedo must be in [0, 1] for body '" + name + "'";
            return false;
        }
        if (thermo.emissivity <= 0.0 || thermo.emissivity > 1.0) {
            error_msg = "Emissivity must be in (0, 1] for body '" + name + "'";
            return false;
        }
        if (ephemeris_source == SPICE && spice_metakernel.empty()) {
            error_msg = "SPICE ephemeris source requires a metakernel for body '" + name + "'";
            return false;
        }
        return true;
    }

    /// Default generic body: a stony asteroid of radius 50 km at a = 2.5 AU with a 6 h spin
    static GenericBody defaultRockyAsteroid() {
        GenericBody body;
        body.name = "RockyAsteroid";
        body.shape.type = BodyShape::SPHERICAL;
        body.shape.radius_km = 50.0;

        body.orbit.semi_major_axis_au = 2.5;
        body.orbit.eccentricity = 0.1;
        body.orbit.inclination_deg = 5.0;

        body.spin.spin_period_s = 6.0 * 3600.0;  // 6 hours
        body.spin.pole_ra_deg = 0.0;
        body.spin.pole_dec_deg = 90.0;  // Pole along the J2000 Earth pole, not the ecliptic pole

        body.thermo.albedo = 0.1;
        body.thermo.emissivity = 0.95;
        body.thermo.Qb = 0.0;
        body.thermo.ks = 0.01;
        body.thermo.kd = 0.5;
        body.thermo.rhos = 1500.0;
        body.thermo.rhod = 2500.0;
        body.thermo.H = 0.05;
        body.thermo.cp0 = 800.0;
        body.thermo.cpCoeff = {};
        body.thermo.albedoCoef = {};

        body.updateDerivedProperties();
        return body;
    }
};

} // namespace orbital

#endif // GENERIC_BODY_H
