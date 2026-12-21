/**
 * @file albedo_registration_check.h
 * @brief Check that a lunar albedo map is registered to the mesh in longitude and
 *        latitude, from the albedo it gives at known dark and bright sites.
 */
#ifndef ALBEDO_REGISTRATION_CHECK_H
#define ALBEDO_REGISTRATION_CHECK_H

#include <string>
#include <vector>

namespace ptm {

/**
 * @brief Result of a per-face albedo map registration check.
 *
 * applicable is false when no verdict was possible: the body has no reference
 * sites, or the mesh resolves too few of them (a regional mesh, for example).
 * The other fields are then not set and nothing is printed.
 */
struct AlbedoRegistrationReport {
    bool applicable = false;   ///< a verdict was reached
    bool suspect = false;      ///< the map appears misregistered
    double dark_mean = 0.0;    ///< mean albedo at the resolved dark (mare) sites
    double bright_mean = 0.0;  ///< mean albedo at the resolved bright (highland) sites
    double contrast = 0.0;     ///< bright_mean - dark_mean, >= kMinAlbedoContrast when registered
    int dark_n = 0;            ///< dark sites resolved by the mesh
    int bright_n = 0;          ///< bright sites resolved by the mesh

    // Latitude axis: the northern mare sites against their reflections across the
    // equator at the same longitude, which lie in highlands. Set when ns_applicable.
    bool ns_applicable = false;
    bool latitude_suspect = false;   ///< ns_contrast < 0, hemispheres appear swapped
    double north_mare_mean = 0.0;    ///< equal to dark_mean
    double south_mirror_mean = 0.0;
    double ns_contrast = 0.0;        ///< south_mirror_mean - north_mare_mean, > 0 when registered
};

/**
 * @brief Detect a lunar albedo map that is misregistered in longitude or latitude.
 *
 * A map rolled by 180 deg in longitude, or flipped in latitude, keeps its
 * distribution of values, so its mean and range look normal. The check is
 * therefore spatial. It takes the albedo of the facet nearest to each of five mare
 * sites and five highland sites and requires the highlands to be brighter by at
 * least kMinAlbedoContrast (maria have Bond albedo about 0.07-0.09, highlands
 * about 0.15-0.17). It also compares the mare sites, all in the northern
 * hemisphere, with their reflections across the equator, which must be brighter.
 *
 * A suspect map is reported on stderr, not changed, and the run continues: the
 * fix belongs in the data, and a correction applied here would damage a map that
 * is already right.
 *
 * Only the Moon is checked (body name in any case). Other bodies return
 * applicable = false with no output. A site counts only if a facet center lies
 * within kMaxAnchorSeparationDeg of it, and at least kMinResolvedAnchors sites of
 * each kind are needed, so a regional mesh gets no verdict rather than a false one.
 * A uniform albedo field is flagged, so callers run the check only when a map was
 * loaded.
 *
 * @param body_name     Body name from the configuration (e.g. "Moon")
 * @param face_lat_deg  Facet latitude, north positive [deg]
 * @param face_lon_deg  Facet east longitude [deg], any range
 * @param face_albedos  Facet Bond albedo, in the order of the latitude array
 * @param source_label  Path or description of the map, quoted in the warning
 * @return The report. A warning goes to stderr when suspect is true, and a one-line
 *         summary to stdout otherwise.
 */
AlbedoRegistrationReport checkAlbedoMapRegistration(
    const std::string& body_name,
    const std::vector<double>& face_lat_deg,
    const std::vector<double>& face_lon_deg,
    const std::vector<double>& face_albedos,
    const std::string& source_label);

/// Smallest bright - dark contrast of a registered map. Registered lunar maps give
/// about +0.08 at icosphere levels 3 to 9, and maps rolled by 180 deg give -0.02 to
/// -0.05.
constexpr double kMinAlbedoContrast = 0.02;

/// A site counts as resolved only if a facet center lies within this angle of it
/// [deg]. On global icospheres the nearest facet center is at most about 5 deg away
/// at level 3 and 0.1 deg at level 9.
constexpr double kMaxAnchorSeparationDeg = 6.0;

/// Resolved sites needed of each kind: dark and bright for a verdict, and the
/// southern reflections for the latitude test.
constexpr int kMinResolvedAnchors = 3;

}  // namespace ptm

#endif  // ALBEDO_REGISTRATION_CHECK_H
