/**
 * @file body_fixed_frame.h
 * @brief Rotation between the J2000 ecliptic frame and the frame fixed to a
 *        rotating body, built from a SpinState without SPICE frame kernels.
 */
#ifndef BODY_FIXED_FRAME_H
#define BODY_FIXED_FRAME_H

#include "spin_state.h"
#include <array>

namespace orbital {

/**
 * @brief Body-fixed frame of a uniformly rotating body.
 *
 * z is the spin pole, x points to the prime meridian and y = z cross x.
 * W(t) = W0 + omega t is the angle about the pole from a reference axis e1, the
 * J2000 equinox direction (ecliptic +x) projected onto the body's equator, or
 * ecliptic +y projected when the pole lies within about 26 deg of the x axis
 * (|pole . x| > 0.9). The IAU rotation models count W from the node of the
 * body's equator on the J2000 Earth equator instead, so this frame matches
 * SPICE's IAU_<body> frame only when W0 is converted to this reference axis
 * (and the pole is fixed). omega is 2 pi / spin_period_s and t is in seconds
 * from the spin epoch.
 */
class BodyFixedFrame {
public:
    /// Build the frame axes from the pole, W0 and the spin period of `spin`
    explicit BodyFixedFrame(const SpinState& spin);

    /**
     * @brief Rotate a vector from the J2000 ecliptic frame to the body-fixed frame.
     * @param vec_ecliptic  Vector in the J2000 ecliptic frame (any unit)
     * @param t_seconds     Time from the spin epoch [s]
     * @return The same vector in body-fixed coordinates.
     */
    std::array<double, 3> eclipticToBodyFixed(
        const std::array<double, 3>& vec_ecliptic,
        double t_seconds) const;

    /// Inverse of eclipticToBodyFixed() at t_seconds [s] from the spin epoch
    std::array<double, 3> bodyFixedToEcliptic(
        const std::array<double, 3>& vec_body_fixed,
        double t_seconds) const;

    /**
     * @brief Position of the Sun relative to the body, in the body-fixed frame.
     * @param t_seconds          Time from the spin epoch [s]
     * @param body_pos_ecliptic  Position of the body relative to the Sun, J2000 ecliptic [km]
     * @return Sun position relative to the body, body-fixed [km].
     */
    std::array<double, 3> getSunInBodyFixed(
        double t_seconds,
        const std::array<double, 3>& body_pos_ecliptic) const;

    /// Unit spin pole in the J2000 ecliptic frame
    const std::array<double, 3>& spinPoleEcliptic() const { return spin_pole_ecliptic_; }

    /// Rotation angle omega t since the spin epoch [rad]. W0 is in the reference axes.
    double getRotationAngle(double t_seconds) const;

    /// Spin state the frame was built from
    const SpinState& spinState() const { return spin_; }

private:
    SpinState spin_;

    // Unit spin pole, J2000 ecliptic
    std::array<double, 3> spin_pole_ecliptic_;

    // Body x axis at the spin epoch, J2000 ecliptic: e1 rotated by W0 about the pole
    std::array<double, 3> ref_x_ecliptic_;

    // Body y axis at the spin epoch, pole x ref_x
    std::array<double, 3> ref_y_ecliptic_;

    // Rotation rate omega [rad s^-1]
    double rotation_rate_rad_s_;

    /// Unit pole from RA and Dec, rotated from the J2000 equator to the ecliptic
    void computeSpinPoleEcliptic();

    /// Reference axes e1, e2 = pole x e1, then rotated by W0 about the pole
    void computeReferenceAxes();

    /// a x b
    static std::array<double, 3> cross(
        const std::array<double, 3>& a,
        const std::array<double, 3>& b);

    /// a . b
    static double dot(
        const std::array<double, 3>& a,
        const std::array<double, 3>& b);

    /// Scale v to unit length. A zero vector is left unchanged.
    static void normalize(std::array<double, 3>& v);
};

} // namespace orbital

#endif // BODY_FIXED_FRAME_H
