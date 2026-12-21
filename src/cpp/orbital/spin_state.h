/**
 * @file spin_state.h
 * @brief Rotation state of a body: pole direction, prime meridian and spin rate.
 */
#ifndef SPIN_STATE_H
#define SPIN_STATE_H

#include <cmath>

namespace orbital {

/**
 * @brief Rotation state of a body.
 *
 * The pole is given as right ascension and declination in the J2000 equatorial
 * frame, as in the IAU rotation models. It is the positive pole, about which
 * the body rotates right-handed at 2 pi / spin_period_s. For a retrograde
 * rotator (Venus, Uranus) this is the IAU south pole, since the IAU north pole
 * of a planet comes with a negative W rate. BodyFixedFrame rotates it to the
 * ecliptic. The prime meridian angle W is counted from a reference axis of
 * BodyFixedFrame's own, not from the IAU node, so an IAU W0 cannot be used
 * here unchanged (see BodyFixedFrame).
 */
struct SpinState {
    double spin_period_s = 86400.0;           // Sidereal rotation period [s], > 0
    double pole_ra_deg = 0.0;                 // Positive (right-hand) pole RA, J2000 [deg]
    double pole_dec_deg = 90.0;               // Positive (right-hand) pole Dec, J2000 [deg]
    double prime_meridian_deg = 0.0;          // Prime meridian angle W0 at epoch_jd [deg]
    double prime_meridian_rate_deg_per_day = 0.0; // dW/dt [deg day^-1]. Read only by rotationRateDegPerDay()
    double epoch_jd = 2451545.0;              // Epoch of W0, Julian date (TDB), default J2000.0

    /// Rotation rate [deg day^-1]: prime_meridian_rate_deg_per_day if nonzero, else 360 per period
    double rotationRateDegPerDay() const {
        if (prime_meridian_rate_deg_per_day != 0.0) {
            return prime_meridian_rate_deg_per_day;
        }
        if (spin_period_s > 0.0) {
            return 360.0 / (spin_period_s / 86400.0);
        }
        return 0.0;
    }

    /// Rotation rate 2 pi / spin_period_s [rad s^-1], the rate BodyFixedFrame uses
    double rotationRateRadPerSec() const {
        if (spin_period_s > 0.0) {
            return 2.0 * M_PI / spin_period_s;
        }
        return 0.0;
    }

    // Obliquity of the ecliptic at J2000, 84381.448 arcsec, the value of SPICE's ECLIPJ2000 [rad]
    static constexpr double OBLIQUITY_J2000_RAD = 23.4392911 * M_PI / 180.0;
};

} // namespace orbital

#endif // SPIN_STATE_H
