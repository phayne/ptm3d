/**
 * @file camera_model.h
 * @brief Pinhole frame camera: intrinsics, lens distortion, pointing and pixel rays.
 */
#pragma once

#include <array>
#include <vector>
#include <string>
#include <cmath>

namespace ptm {

/**
 * @brief Camera geometry as configured from the command line or a YAML file.
 *
 * Positions and look-at points are body-fixed [km]. CameraSimulator scales
 * them to mesh units before it calls CameraModel::configure().
 */
struct CameraConfig {
    /// Not read by the camera code
    enum class Mode { GENERIC, SPICE_IK };
    Mode mode = Mode::GENERIC;  ///< Not read by the camera code

    /// Camera position, body-fixed [km]. Replaced by the trajectory when one is loaded.
    std::array<double, 3> position{0.0, 0.0, 2000.0};

    // Position as latitude, longitude and altitude above body_radius_km in configure()
    bool use_latlon = false;
    double latitude_deg = 0.0;   // [deg]
    double longitude_deg = 0.0;  // [deg], east positive
    double altitude_km = 100.0;  // [km]

    // Look-at target. FIXED uses look_at as given. LATLON uses the surface point
    // at (look_at_lat_deg, look_at_lon_deg), recomputed each frame. LIMB_SUN and
    // LIMB_PRIMARY use the point on the visible limb nearest the Sun or the
    // primary body, recomputed each frame from SPICE positions.
    enum class LookAtMode { FIXED, LATLON, LIMB_SUN, LIMB_PRIMARY };
    LookAtMode look_at_mode = LookAtMode::FIXED;

    std::array<double, 3> look_at{0.0, 0.0, 0.0};  // body-fixed [km]
    bool use_direction = false;  // If true, look_at is the viewing direction, not a point

    // Surface point for LATLON mode (altitude 0) [deg]
    double look_at_lat_deg = 0.0;
    double look_at_lon_deg = 0.0;

    // Up direction for LOOK_AT pointing. EXPLICIT uses up_vector as given.
    // The two dynamic modes recompute it each frame from the body's north pole,
    // body-fixed +Z in the IAU and SPICE convention.
    // VELOCITY_POLE: up = normalize(pole - (pole . v_hat) v_hat), with v_hat the
    // spacecraft velocity direction.
    // BORESIGHT_POLE: up = normalize(pole - (pole . b_hat) b_hat), with b_hat the
    // direction from the camera to the look-at point, so north lies in the image
    // plane and points up. With the boresight within 5 deg of the pole axis,
    // body +X (or +Y) projected off the boresight is used instead.
    // See CameraSimulator::renderFrame().
    enum class UpMode { EXPLICIT, VELOCITY_POLE, BORESIGHT_POLE };
    UpMode up_mode = UpMode::EXPLICIT;
    std::array<double, 3> up_vector{0.0, 0.0, 1.0};

    // Pinhole optics
    double focal_length_mm = 50.0;   // [mm]
    double sensor_width_mm = 36.0;   // [mm], 35 mm full frame
    double sensor_height_mm = 24.0;  // [mm]
    int nx = 1024;                   // Image width [pixels]
    int ny = 1024;                   // Image height [pixels]
    // Horizontal field of view [deg]. If > 0, the sensor width is derived from
    // it and the focal length.
    double fov_x_deg = -1.0;

    // Principal point [pixels], counted from the left (top) edge of the image,
    // so the center of pixel px is at px + 0.5. A value < 0 selects the image
    // center (nx/2, ny/2).
    double cx = -1.0;
    double cy = -1.0;

    // Pixel pitch [mm]. If both are > 0 they replace the sensor dimensions and
    // allow non-square pixels.
    double pixel_pitch_x_mm = -1.0;
    double pixel_pitch_y_mm = -1.0;

    // Brown-Conrady lens distortion. All zero gives a pure pinhole. In normalized
    // image coordinates (x, y), with r^2 = x^2 + y^2,
    //   x_d = x (1 + k1 r^2 + k2 r^4 + k3 r^6) + 2 p1 x y + p2 (r^2 + 2 x^2)
    //   y_d = y (1 + k1 r^2 + k2 r^4 + k3 r^6) + p1 (r^2 + 2 y^2) + 2 p2 x y.
    // This is the OpenCV form, but here y points up, where OpenCV's points down,
    // so p1 has the opposite sign of an OpenCV calibration. Ray generation
    // inverts the model by fixed-point iteration.
    double k1 = 0.0, k2 = 0.0, k3 = 0.0;   // radial
    double p1 = 0.0, p2 = 0.0;              // tangential

    // Source of the camera orientation in configure()
    enum class Pointing { LOOK_AT, QUATERNION, ROTATION_MATRIX, SPICE_CK };
    Pointing pointing = Pointing::LOOK_AT;

    // Unit quaternion (w, x, y, z) rotating the camera frame into the body-fixed
    // frame. Used only when pointing == QUATERNION.
    std::array<double, 4> quaternion{1.0, 0.0, 0.0, 0.0};

    // Rotation matrix from the camera frame to the body-fixed frame, row-major.
    // Its columns are the camera right, up and boresight axes.
    // Used only when pointing == ROTATION_MATRIX.
    std::array<std::array<double, 3>, 3> rotation_matrix{{
        {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}
    }};

    // SPICE instrument name for SPICE_CK pointing (configureFromSPICE). The
    // kernels are loaded from CameraSimConfig::ik_kernel and ck_kernel. The other
    // four strings are not read by the camera code.
    std::string instrument_name;
    std::string spacecraft_name;
    std::string ik_kernel;
    std::string spk_kernel;
    std::string ck_kernel;
};

/**
 * @brief Pinhole camera with optional Brown-Conrady distortion.
 *
 * The camera axes are right, up and forward (the boresight). A pixel ray has
 * direction forward + x right + y up, normalized, where (x, y) are the
 * undistorted normalized coordinates of the pixel. Pixel column px grows to the
 * right and pixel row py grows downward, so row 0 is the top of the image.
 */
class CameraModel {
public:
    CameraModel() = default;

    /**
     * @brief Set position, orientation and intrinsics from a configuration.
     *
     * The focal length in pixels is f = focal_length / pitch along each axis.
     * The pitch comes from pixel_pitch_*_mm when both are set, otherwise from
     * the sensor size divided by the pixel count. With fov_x_deg > 0 the sensor
     * width becomes 2 focal_length tan(fov_x/2), and the pixels are square unless
     * pixel_pitch_y_mm is set.
     *
     * @param config          Camera configuration, with position and look_at in mesh units
     * @param body_radius_km  Body radius used when config.use_latlon is set, in the
     *                        same units as config.position
     * @note LOOK_AT pointing builds right = forward x up, which gives an image
     *       that is not mirrored. QUATERNION and SPICE_CK take the axes from a
     *       proper rotation, for which right x up = forward, and so does
     *       ROTATION_MATRIX for a matrix of determinant +1. That is the opposite
     *       handedness, so those images are mirrored relative to a LOOK_AT view
     *       with the same boresight and up direction.
     */
    void configure(const CameraConfig& config, double body_radius_km = 0.0);

    /**
     * @brief Set orientation and field of view from SPICE at one ephemeris time.
     *
     * The field of view comes from the instrument kernel (getfov_c) and the
     * orientation from pxform_c(instrument frame, target_frame, et). The
     * instrument frame's +X and +Y axes become right and up and its boresight
     * becomes forward. Position, resolution, focal length in mm, principal point
     * and distortion are kept from the last configure() call.
     *
     * @param config        Configuration, of which only instrument_name is read
     * @param et            Ephemeris time [s past J2000 TDB]
     * @param target_body   Not used
     * @param target_frame  Body-fixed frame of the scene, e.g. IAU_MOON
     * @return False if the instrument, its field of view or the frame
     *         transformation is not found in the loaded kernels.
     */
    bool configureFromSPICE(const CameraConfig& config, double et,
                            const std::string& target_body,
                            const std::string& target_frame);

    /// Ray from the camera position, with origin in mesh units and a unit direction
    struct Ray {
        std::array<double, 3> origin;
        std::array<double, 3> direction;
    };

    /// Ray through the center of pixel (px, py), 0-indexed
    Ray generateRay(int px, int py) const;

    /**
     * @brief Ray through a point inside pixel (px, py), for supersampling.
     *
     * @param px, py        Pixel column and row, 0-indexed
     * @param subpx, subpy  Offset from the pixel center [pixels], in [-0.5, 0.5]
     *                      for points inside the pixel. subpy > 0 is downward.
     */
    Ray generateRaySubpixel(int px, int py, double subpx, double subpy) const;

    /// Rays through every pixel center, row-major (index py nx + px)
    void generateAllRays(std::vector<std::array<double, 3>>& origins,
                         std::vector<std::array<double, 3>>& directions) const;

    /**
     * @brief Body-fixed position of a point on a sphere.
     *
     * @param lat_deg, lon_deg  Latitude and east longitude [deg]
     * @param alt_km            Height above the sphere
     * @param body_radius_km    Sphere radius, in the same units as alt_km
     * @return (r cos lat cos lon, r cos lat sin lon, r sin lat), r = radius + alt.
     */
    static std::array<double, 3> latlonaltToXYZ(double lat_deg, double lon_deg,
                                                 double alt_km, double body_radius_km);

    int width() const { return nx_; }
    int height() const { return ny_; }
    const std::array<double, 3>& position() const { return position_; }  ///< Mesh units
    const std::array<double, 3>& forward() const { return forward_; }
    double fovXDeg() const { return fov_x_deg_; }
    double fovYDeg() const { return fov_y_deg_; }

    // Principal point [pixels], counted from the left (top) image edge as in
    // CameraConfig::cx. The FITS reference pixel is this value + 0.5.
    // Focal lengths in pixels and the pitch and focal length in mm follow.
    double principalPointX() const { return cx_; }
    double principalPointY() const { return cy_; }
    double focalLengthPxX()  const { return f_x_px_; }
    double focalLengthPxY()  const { return f_y_px_; }
    double pixelPitchXMm()   const { return pixel_pitch_x_mm_; }
    double pixelPitchYMm()   const { return pixel_pitch_y_mm_; }
    double focalLengthMm()   const { return focal_length_mm_; }

    /// True if any distortion coefficient is non-zero
    bool hasDistortion() const {
        return k1_ != 0.0 || k2_ != 0.0 || k3_ != 0.0 || p1_ != 0.0 || p2_ != 0.0;
    }
    double k1() const { return k1_; }
    double k2() const { return k2_; }
    double k3() const { return k3_; }
    double p1() const { return p1_; }
    double p2() const { return p2_; }

    // Instrument frame name and NAIF ID, set by configureFromSPICE() and empty
    // (0) otherwise
    const std::string& instrumentFrame() const { return instrument_frame_; }
    int instrumentId() const { return instrument_naif_id_; }

private:
    std::array<double, 3> position_{0, 0, 0};  // Mesh units
    std::array<double, 3> forward_{0, 0, -1};  // Unit boresight
    std::array<double, 3> right_{1, 0, 0};
    std::array<double, 3> up_{0, 1, 0};
    int nx_ = 1024;
    int ny_ = 1024;
    double fov_x_rad_ = 0.0;
    double fov_y_rad_ = 0.0;
    double fov_x_deg_ = 0.0;
    double fov_y_deg_ = 0.0;
    double half_width_tan_ = 0.0;   // tan(fov_x/2). Set but not read.
    double half_height_tan_ = 0.0;  // tan(fov_y/2). Set but not read.

    // Intrinsics set by configure()
    double focal_length_mm_ = 50.0;
    double pixel_pitch_x_mm_ = 0.0;  // [mm]
    double pixel_pitch_y_mm_ = 0.0;  // [mm]
    double f_x_px_ = 0.0;   // Focal length in pixels along x
    double f_y_px_ = 0.0;   // Focal length in pixels along y
    double cx_ = 0.0;       // Principal point [pixels], from the left image edge
    double cy_ = 0.0;       // Principal point [pixels], from the top image edge
    double k1_ = 0.0, k2_ = 0.0, k3_ = 0.0;
    double p1_ = 0.0, p2_ = 0.0;
    bool has_distortion_ = false;

    // Set by configureFromSPICE()
    std::string instrument_frame_;
    int instrument_naif_id_ = 0;

    /**
     * @brief Invert the Brown-Conrady model, distorted to ideal normalized coordinates.
     *
     * Five fixed-point iterations of x = (x_d - dx_tan(x))/radial(x), the scheme
     * of OpenCV's undistortPoints.
     */
    void undistortNormalized(double x_d, double y_d,
                             double& x_u, double& y_u) const;

    /// Set right_, up_ and forward_ from a quaternion (w, x, y, z), normalized first
    void setAxesFromQuaternion(const std::array<double, 4>& q);
    /// Set right_, up_ and forward_ from the columns of R (camera to body-fixed)
    void setAxesFromRotationMatrix(const std::array<std::array<double, 3>, 3>& R);
};

/// Small helpers for 3-vectors
namespace vec {
    inline double dot(const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
    }
    inline double length(const std::array<double, 3>& v) {
        return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    }
    // Unit vector along v, or +Z for a zero vector
    inline std::array<double, 3> normalize(const std::array<double, 3>& v) {
        double L = length(v);
        if (L <= 0.0) return {0, 0, 1};
        return {v[0]/L, v[1]/L, v[2]/L};
    }
    inline std::array<double, 3> cross(const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return { a[1]*b[2] - a[2]*b[1],
                 a[2]*b[0] - a[0]*b[2],
                 a[0]*b[1] - a[1]*b[0] };
    }
    inline std::array<double, 3> sub(const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return {a[0]-b[0], a[1]-b[1], a[2]-b[2]};
    }
    inline std::array<double, 3> add(const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return {a[0]+b[0], a[1]+b[1], a[2]+b[2]};
    }
    inline std::array<double, 3> scale(const std::array<double, 3>& v, double s) {
        return {v[0]*s, v[1]*s, v[2]*s};
    }
} // namespace vec

} // namespace ptm
