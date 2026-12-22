/**
 * @file albedo_registration_check.cpp
 * @brief Lunar albedo map registration check (see albedo_registration_check.h).
 */
#include "albedo_registration_check.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace ptm {
namespace {

constexpr double kPi = 3.14159265358979323846;

struct ReferenceSite {
    double lat_deg;
    double lon_deg;  // east longitude [deg], IAU_MOON frame
    const char* name;
};

// Lunar reference sites, planetocentric latitude and east longitude [deg]. Bond
// albedo of the maria about 0.07-0.09, of the highlands about 0.15-0.17.
// Aristarchus is not a bright site: the crater (about 40 km across) spans little more than one
// pixel of a 1 deg map (about 30 km), and the map value there mixes in the dark surroundings.
const ReferenceSite kMoonDark[] = {
    {28.0, 17.5, "Mare Serenitatis"},
    {32.8, 344.4, "Mare Imbrium"},
    {17.0, 58.4, "Mare Crisium"},
    {20.0, 302.0, "Oceanus Procellarum"},
    {8.5, 31.4, "Mare Tranquillitatis"},
};
const ReferenceSite kMoonBright[] = {
    {0.0, 180.0, "farside highlands (180E)"},
    {-4.4, 202.6, "Korolev region"},
    {0.0, 160.0, "farside highlands (160E)"},
    {20.0, 150.0, "farside highlands (150E)"},
    {-43.3, 348.8, "Tycho ejecta"},
};

// Latitude test: the bright - dark contrast detects a latitude flip only weakly
// (about +0.014 against the 0.02 threshold). Every kMoonDark site is in the
// northern hemisphere, and its reflection across the equator at the same longitude
// lies in highlands, so the reflections are brighter by about 0.05 on a registered
// map. A latitude flip reverses the sign. The northern mean is the dark mean, so
// only the reflections need their own samples.

// Fixed-point format for the sampled albedos in the messages, independent of the
// stream's current precision
std::string fmt(double v, int digits = 4) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(digits) << v;
    return os.str();
}

void unitVector(double lat_deg, double lon_deg, double v[3]) {
    const double la = lat_deg * kPi / 180.0;
    const double lo = lon_deg * kPi / 180.0;
    v[0] = std::cos(la) * std::cos(lo);
    v[1] = std::cos(la) * std::sin(lo);
    v[2] = std::sin(la);
}

/// Albedo of the facet nearest to one query point.
struct Sample {
    double albedo = 0.0;
    bool resolved = false;  ///< a face center lay within the separation tolerance
};

/// Albedo of the nearest facet (largest cosine of the angular separation) for every
/// query point, in one pass over the facets. A query is resolved if that facet lies
/// within kMaxAnchorSeparationDeg.
std::vector<Sample> sampleQueries(const std::vector<double>& q_lat,
                                  const std::vector<double>& q_lon,
                                  const std::vector<double>& lat,
                                  const std::vector<double>& lon,
                                  const std::vector<double>& albedo) {
    const size_t nq = q_lat.size();
    const double cos_tol = std::cos(kMaxAnchorSeparationDeg * kPi / 180.0);

    std::vector<double> qv(nq * 3);
    std::vector<double> best_dot(nq, -2.0);
    std::vector<size_t> best_face(nq, 0);
    for (size_t s = 0; s < nq; ++s) {
        unitVector(q_lat[s], q_lon[s], &qv[s * 3]);
    }

    for (size_t f = 0; f < albedo.size(); ++f) {
        double p[3];
        unitVector(lat[f], lon[f], p);
        for (size_t s = 0; s < nq; ++s) {
            const double dot =
                p[0] * qv[s * 3] + p[1] * qv[s * 3 + 1] + p[2] * qv[s * 3 + 2];
            if (dot > best_dot[s]) {
                best_dot[s] = dot;
                best_face[s] = f;
            }
        }
    }

    std::vector<Sample> out(nq);
    for (size_t s = 0; s < nq; ++s) {
        out[s].resolved = (best_dot[s] >= cos_tol);
        if (out[s].resolved) out[s].albedo = albedo[best_face[s]];
    }
    return out;
}

/// Mean over the resolved samples with index in [begin, end). n receives their number.
double meanResolved(const std::vector<Sample>& s, size_t begin, size_t end, int& n) {
    double sum = 0.0;
    n = 0;
    for (size_t i = begin; i < end; ++i) {
        if (s[i].resolved) {
            sum += s[i].albedo;
            ++n;
        }
    }
    return (n > 0) ? sum / n : 0.0;
}

}  // namespace

AlbedoRegistrationReport checkAlbedoMapRegistration(
    const std::string& body_name,
    const std::vector<double>& face_lat_deg,
    const std::vector<double>& face_lon_deg,
    const std::vector<double>& face_albedos,
    const std::string& source_label) {
    AlbedoRegistrationReport report;

    // Capitalize the body name here, so that "moon" or "MOON" from a configuration
    // is checked as well
    std::string body = body_name;
    if (!body.empty()) {
        std::transform(body.begin(), body.end(), body.begin(), ::tolower);
        body[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(body[0])));
    }

    // Only the Moon has reference sites. Other bodies return with no output.
    if (body != "Moon") {
        return report;
    }

    const size_t n = face_albedos.size();
    if (n == 0 || face_lat_deg.size() < n || face_lon_deg.size() < n) {
        return report;  // no per-facet coordinates
    }

    const size_t n_dark = sizeof(kMoonDark) / sizeof(kMoonDark[0]);
    const size_t n_bright = sizeof(kMoonBright) / sizeof(kMoonBright[0]);

    // Query layout: [dark | bright | southern mirrors of the dark sites].
    std::vector<double> q_lat, q_lon;
    for (size_t i = 0; i < n_dark; ++i) {
        q_lat.push_back(kMoonDark[i].lat_deg);
        q_lon.push_back(kMoonDark[i].lon_deg);
    }
    for (size_t i = 0; i < n_bright; ++i) {
        q_lat.push_back(kMoonBright[i].lat_deg);
        q_lon.push_back(kMoonBright[i].lon_deg);
    }
    for (size_t i = 0; i < n_dark; ++i) {
        q_lat.push_back(-kMoonDark[i].lat_deg);
        q_lon.push_back(kMoonDark[i].lon_deg);
    }

    const std::vector<Sample> s =
        sampleQueries(q_lat, q_lon, face_lat_deg, face_lon_deg, face_albedos);

    int dark_n = 0, bright_n = 0, south_n = 0;
    const size_t o_bright = n_dark;
    const size_t o_south = n_dark + n_bright;
    const double dark_mean = meanResolved(s, 0, o_bright, dark_n);
    const double bright_mean = meanResolved(s, o_bright, o_south, bright_n);
    const double south_mean = meanResolved(s, o_south, s.size(), south_n);
    // The northern sites of the latitude test are the dark sites
    const double north_mean = dark_mean;
    const int north_n = dark_n;

    // A regional mesh does not cover the sites. No verdict, rather than one from
    // facets far from them.
    if (dark_n < kMinResolvedAnchors || bright_n < kMinResolvedAnchors) {
        return report;
    }

    report.applicable = true;
    report.dark_mean = dark_mean;
    report.bright_mean = bright_mean;
    report.contrast = bright_mean - dark_mean;
    report.dark_n = dark_n;
    report.bright_n = bright_n;

    const bool contrast_bad = (report.contrast < kMinAlbedoContrast);

    // The latitude test needs sites resolved in both hemispheres
    const bool ns_usable = (north_n >= kMinResolvedAnchors && south_n >= kMinResolvedAnchors);
    report.ns_applicable = ns_usable;
    report.north_mare_mean = north_mean;
    report.south_mirror_mean = south_mean;
    report.ns_contrast = south_mean - north_mean;
    const bool lat_bad = ns_usable && (report.ns_contrast < 0.0);

    report.latitude_suspect = lat_bad;
    report.suspect = contrast_bad || lat_bad;

    if (report.suspect) {
        // The message names no axis: a longitude roll also makes the latitude
        // statistic negative (about -0.019), and a latitude flip leaves the contrast
        // slightly below the threshold (about +0.019), so neither statistic identifies
        // the axis alone. scripts/verify_moon_albedo_registration.py compares the
        // map with the source FITS under each candidate transform and does.
        std::cerr
            << "\n*** WARNING: lunar albedo map looks MISREGISTERED ***\n"
            << "    source: " << source_label << "\n"
            << "    Maria sample " << fmt(dark_mean) << ", highlands sample " << fmt(bright_mean)
            << " -> contrast " << fmt(report.contrast) << " (must be positive, normally ~+0.08).\n";
        if (ns_usable) {
            std::cerr << "    Northern maria " << fmt(north_mean) << " vs their southern mirrors "
                      << fmt(south_mean) << " -> " << fmt(report.ns_contrast)
                      << " (must be positive, normally ~+0.05).\n";
        }
        std::cerr
            << "    The maria are the DARK terrain (Bond albedo ~0.07-0.09) and the highlands\n"
            << "    the BRIGHT terrain (~0.15-0.17). Reading that ordering inverted means the\n"
            << "    map is rolled relative to IAU_MOON. Two known defects do this: a\n"
            << "    180-degree longitude roll of the source FITS, and a latitude flip\n"
            << "    baked in by the map generator. These two statistics cannot tell them apart\n"
            << "    on their own -- run the verify script below, which scores the map against\n"
            << "    the source FITS under every candidate transform and names the axis.\n"
            << "    Consequence: the albedo VALUE distribution is unchanged, so the mean albedo\n"
            << "    and the effective absorbed albedo look normal, but the albedo is applied to\n"
            << "    the WRONG TERRAIN. Surface temperatures are misplaced by several K locally\n"
            << "    (measured: +8 K at the maria, -7 K on the farside) with no global signature.\n"
            << "    This run is CONTINUING with the map as given -- it is not corrected here,\n"
            << "    because the fix belongs in the data.\n"
            << "    To repair: python3 scripts/fetch_data.py --dataset albedo-maps (the archive\n"
            << "    ships corrected maps), then confirm with\n"
            << "    scripts/verify_moon_albedo_registration.py.\n\n";
    } else {
        std::cout << "[albedo] Lunar map registration check: maria " << fmt(dark_mean)
                  << " < highlands " << fmt(bright_mean) << " (contrast " << fmt(report.contrast);
        if (ns_usable) {
            std::cout << ", N/S " << fmt(report.ns_contrast);
        }
        std::cout << ", " << dark_n << "/" << bright_n << " reference sites resolved) -- OK"
                  << std::endl;
    }

    return report;
}

}  // namespace ptm
