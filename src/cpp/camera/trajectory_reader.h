/**
 * @file trajectory_reader.h
 * @brief Spacecraft positions for the camera simulator from SPICE or text files.
 */
#pragma once

#include <string>
#include <vector>
#include <array>

namespace ptm {

/// One sample of a tabulated trajectory
struct TrajectoryPoint {
    double et;                        // Ephemeris time [s past J2000]
    std::array<double, 3> position;   // Relative to the body center, body-fixed [km]
    std::array<double, 3> velocity;   // [km s^-1], see loadPropMan() for that format
};

/// Spacecraft trajectory relative to the target body, in its body-fixed frame
class TrajectoryReader {
public:
    TrajectoryReader() = default;

    /**
     * @brief Load an SPK file. Positions are then queried from SPICE at each time.
     *
     * @param spk_file       SPK kernel path
     * @param spacecraft_id  NAIF ID or name of the spacecraft, e.g. "-1024"
     * @param target_body    Body the positions are relative to, e.g. "MOON"
     * @param target_frame   Body-fixed frame, e.g. "IAU_MOON"
     * @return False if furnsh_c fails.
     */
    bool loadSPK(const std::string& spk_file,
                 const std::string& spacecraft_id,
                 const std::string& target_body = "MOON",
                 const std::string& target_frame = "IAU_MOON");

    /**
     * @brief Load a vector table with HORIZONS $$SOE and $$EOE markers.
     *
     * Only lines of seven numbers, ET X Y Z VX VY VZ, between the markers are
     * read: ET [s past J2000], position [km] and velocity [km s^-1], already
     * relative to the body center in the body-fixed frame. Lines in the standard
     * HORIZONS layouts (JDTDB, calendar date, or one quantity per line) are
     * skipped, and a file with only such lines fails.
     *
     * @param filename                   Path of the table
     * @param target_body, target_frame  Not used
     * @return False if the file cannot be opened or has no data lines.
     */
    bool loadHORIZONS(const std::string& filename,
                      const std::string& target_body = "MOON",
                      const std::string& target_frame = "IAU_MOON");

    /**
     * @brief Load a NASA PROP_MAN trajectory file.
     *
     * After two header lines (the second starting with the year), each line
     * holds MET [s], X, Y, Z [ft], VX, VY, VZ [ft s^-1] and mass [lbm]. Lines
     * without all eight values are skipped. Vectors are taken as J2000 inertial
     * and rotated into target_frame (IAU_<target_body> if empty). The position
     * is taken as relative to the target body center.
     *
     * @param filename      Path of the PROP_MAN file
     * @param target_body   Body whose IAU_ frame is used when target_frame is empty,
     *                      e.g. "MOON"
     * @param target_frame  Body-fixed frame. Empty selects IAU_<target_body>.
     * @param epoch_utc     Epoch of MET = 0. If empty, 00:00:00 UTC on January 1
     *                      of the header year. The second number of the epoch line
     *                      is read but not used.
     * @return False if the file cannot be opened, the epoch cannot be converted,
     *         or no data point is read.
     * @note The velocity is the inertial velocity rotated into the body-fixed
     *       frame, without the omega x r term of a body-fixed velocity. M50,
     *       the mean equator and equinox of 1950, differs from J2000 by about
     *       0.7 deg of precession, so a file in M50 must be converted first.
     */
    bool loadPropMan(const std::string& filename,
                     const std::string& target_body = "MOON",
                     const std::string& target_frame = "IAU_MOON",
                     const std::string& epoch_utc = "");

    /**
     * @brief Position [km] at ephemeris time et.
     *
     * From SPICE after loadSPK(), otherwise linear interpolation between the
     * tabulated points, which needs closely spaced samples. Outside the table
     * the end point is returned.
     *
     * @param et  Ephemeris time [s past J2000 TDB]
     */
    std::array<double, 3> getPosition(double et) const;

    /**
     * @brief Velocity [km s^-1] at ephemeris time et.
     *
     * After loadSPK(), a central difference of SPICE positions over +-1 s.
     * Otherwise linear interpolation of the tabulated velocities.
     *
     * @param et  Ephemeris time [s past J2000 TDB]
     */
    std::array<double, 3> getVelocity(double et) const;

    /// Tabulated points, empty after loadSPK()
    const std::vector<TrajectoryPoint>& getTrajectory() const { return points_; }

    // Time span of the table [s past J2000], 0 after loadSPK() or with no table
    double startET() const;
    double endET() const;
    bool isLoaded() const { return !points_.empty(); }

    /// True after loadSPK()
    bool usesSPICE() const { return use_spice_; }
    /// Geometric position from spkpos_c (no aberration correction) [km], (0, 0, 0) on error
    std::array<double, 3> getPositionSPICE(double et) const;

private:
    std::vector<TrajectoryPoint> points_;
    bool use_spice_ = false;
    std::string spice_spacecraft_id_;
    std::string spice_target_body_;
    std::string spice_target_frame_;

    // 1 ft = 0.3048 m
    static constexpr double FEET_TO_KM = 0.0003048;
    static constexpr double FPS_TO_KMS = 0.0003048;

    // Indices of the points at or around et, (i, i) outside the table
    std::pair<int, int> findBracketingPoints(double et) const;
};

} // namespace ptm
