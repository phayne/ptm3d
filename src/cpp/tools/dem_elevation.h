/**
 * @file dem_elevation.h
 * @brief Conversion of stored DEM raster values to heights in meters.
 *
 * height_m = stored_value * scale + offset. The scale and offset come from the
 * command line, else from the file's metadata, by the rule stated in the
 * docstring of scripts/dem_elevation.py. This header mirrors that module and is
 * used by dtm_to_ply_delaunay and dem_mesh_generator. test_dem_elevation runs it
 * against the case table the Python tests use (scripts/dem_elevation_cases.tsv).
 * The header needs no GDAL. dem_elevation_gdal.h reads the metadata from a file.
 * @note The Python module and this header implement one rule. Change both together.
 */
#pragma once

#include <cctype>
#include <cmath>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ptm {
namespace dem {

constexpr double REF_RADIUS_MIN_M = 100000.0;  ///< An offset above this is a radius, not a height [m]
constexpr double REF_RADIUS_TOL_M = 20000.0;   ///< Largest |reference radius - body radius| accepted [m]
constexpr double FILL_ABS_MIN = 1e37;          ///< Larger magnitudes are fill (near +-FLT_MAX). Unused in C++

/// The file's scale or offset cannot be interpreted without a value from the user.
struct DemElevationError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// Stored value to height conversion, height = stored * scale + offset, with where each term came from.
struct ElevationTransform {
    double scale = 1.0;                 ///< Meters per stored unit
    double offset = 0.0;                ///< Meters added to every height
    std::string scale_source;           ///< Origin of the scale, for the log
    std::string offset_source;          ///< Origin of the offset, for the log
    std::vector<std::string> warnings;  ///< Messages for the caller to print

    /// One-line description of the conversion and its sources, for the log.
    std::string describe() const {
        std::ostringstream s;
        s << "height (m) = stored value * " << scale << " [" << scale_source << "] + "
          << offset << " [" << offset_source << "]";
        return s.str();
    }
};

/// Copy of a string with surrounding white space removed, in upper case.
inline std::string upperTrim(const std::string& in) {
    size_t a = in.find_first_not_of(" \t\r\n");
    size_t b = in.find_last_not_of(" \t\r\n");
    std::string s = (a == std::string::npos) ? std::string() : in.substr(a, b - a + 1);
    for (auto& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

/**
 * @brief Meters per elevation unit named in the file metadata.
 *
 * An empty name and M, METER, METERS give 1. KM, KILOMETER, KILOMETERS give 1000.
 * Case and surrounding white space are ignored.
 * @param unit Unit name from the file metadata
 * @return Meters per stored unit.
 * @throws DemElevationError for any other name.
 */
inline double unitFactor(const std::string& unit) {
    const std::string k = upperTrim(unit);
    if (k.empty() || k == "M" || k == "METER" || k == "METERS")
        return 1.0;
    if (k == "KM" || k == "KILOMETER" || k == "KILOMETERS")
        return 1000.0;
    throw DemElevationError("unknown elevation unit '" + unit + "' in the file metadata; "
                            "pass the scale explicitly (meters per stored unit)");
}

/// UNIT keyword of a PDS label, from GDAL's json:PDS metadata domain ("" if none).
inline std::string pdsUnitFromJson(const char* text) {
    if (!text) return "";
    static const std::regex re("\"UNIT\"\\s*:\\s*\"([^\"]*)\"");
    std::cmatch m;
    return std::regex_search(text, m, re) ? m[1].str() : "";
}

/**
 * @brief A numeric PDS label keyword (SCALING_FACTOR, OFFSET) from GDAL's json:PDS domain.
 *
 * GDAL reports these keywords as the band scale and offset for an uncompressed
 * .IMG, but not for a label that describes a JPEG 2000 file (LOLA *_jp2.lbl).
 * Only a plain number after the key is read.
 * @param text JSON text of the label, may be null
 * @param key  Keyword name
 * @return The value, or std::nullopt if the keyword is absent.
 * @throws DemElevationError if the keyword appears twice with different values.
 */
inline std::optional<double> pdsNumberFromJson(const char* text, const std::string& key) {
    if (!text) return std::nullopt;
    const std::regex re("\"" + key + "\"\\s*:\\s*(-?[0-9][0-9.eE+-]*)");
    std::optional<double> found;
    const std::string s(text);
    for (auto it = std::sregex_iterator(s.begin(), s.end(), re); it != std::sregex_iterator(); ++it) {
        const double v = std::stod((*it)[1].str());
        if (found && *found != v)
            throw DemElevationError("the PDS label gives " + key + " more than once with "
                                    "different values; pass the scale and offset explicitly");
        found = v;
    }
    return found;
}

/// A number in default stream format, for messages.
inline std::string fmt(double v) {
    std::ostringstream s;
    s << v;
    return s.str();
}

/**
 * @brief Scale and offset that convert stored values to heights in meters.
 *
 * Scale: the command line value, else the metadata scale times the unit factor,
 * else the unit factor for a floating-point raster. An integer raster without
 * a scale is an error. Offset: the command line value (with a warning above
 * 100 km), else the metadata offset times the unit factor, else 0. A metadata
 * offset above REF_RADIUS_MIN_M is the radius of the DEM's reference sphere, and
 * the offset becomes that radius minus body_radius_m. It is an error if the two
 * differ by more than REF_RADIUS_TOL_M. A smaller metadata offset that, read as
 * kilometers, lies within REF_RADIUS_TOL_M of the body radius is also an error
 * (heights in kilometers with no unit given). A metadata scale or offset of zero
 * counts as absent. An optional argument equal to std::nullopt was not given.
 *
 * @param meta_scale    Scale from the file metadata, in its unit per stored value
 * @param meta_offset   Offset from the file metadata, in its unit
 * @param meta_unit     Unit name from the metadata ("" if none)
 * @param is_integer    True if the raster stores integers
 * @param user_scale    Scale from the command line [m per stored unit]
 * @param user_offset   Offset from the command line [m]
 * @param body_radius_m Radius of the body [m]
 * @return The conversion with its sources and any warnings.
 * @throws DemElevationError where the file cannot be read without a user value.
 */
inline ElevationTransform resolve(std::optional<double> meta_scale,
                                  std::optional<double> meta_offset,
                                  const std::string& meta_unit, bool is_integer,
                                  std::optional<double> user_scale,
                                  std::optional<double> user_offset,
                                  double body_radius_m) {
    auto u = [&]() { return unitFactor(meta_unit); };  // throws only where the unit is needed
    const std::string unit_up = upperTrim(meta_unit);
    const std::string unit_note = unit_up.empty() ? "" : ", unit " + unit_up;
    if (meta_scale && *meta_scale == 0.0) meta_scale.reset();    // a zero scale is not a scale
    if (meta_offset && *meta_offset == 0.0) meta_offset.reset();
    ElevationTransform t;

    if (user_scale) {
        t.scale = *user_scale;
        t.scale_source = "command line";
    } else if (meta_scale) {
        t.scale = *meta_scale * u();
        t.scale_source = "file metadata" + unit_note;
    } else if (!is_integer) {
        t.scale = 1.0 * u();
        t.scale_source = "default, no scale metadata" + unit_note;
    } else {
        throw DemElevationError(
            "integer raster with no scale metadata: the stored integers may be 0.5 m "
            "steps (LOLA, read without its label) or whole meters. Pass the scale "
            "explicitly (meters per stored unit), or open a PDS product through its .LBL");
    }

    if (user_offset) {
        t.offset = *user_offset;
        t.offset_source = "command line";
        if (std::abs(t.offset) > REF_RADIUS_MIN_M)
            t.warnings.push_back("the offset " + fmt(t.offset) + " m from the command line is "
                                 "added to every height; a value this large is a radius, "
                                 "not a height");
    } else if (meta_offset) {
        const double off_m = *meta_offset * u();
        if (std::abs(off_m) > REF_RADIUS_MIN_M) {
            if (std::abs(off_m - body_radius_m) > REF_RADIUS_TOL_M)
                throw DemElevationError(
                    "the file's offset " + fmt(off_m) + " m is a reference radius, but not "
                    "the body radius " + fmt(body_radius_m) + " m. Pass the offset "
                    "explicitly (meters added to every height), or set the body radius");
            t.offset = off_m - body_radius_m;
            t.offset_source = "file metadata: reference radius " + fmt(off_m) + " m" + unit_note;
        } else if (std::abs(off_m * 1000.0 - body_radius_m) <= REF_RADIUS_TOL_M) {
            throw DemElevationError(
                "the file's offset " + fmt(off_m) + " equals the body radius in kilometers, "
                "so its heights are probably kilometers, but the file does not give a unit. "
                "Pass the scale (1000 for kilometers) and an offset of 0 explicitly");
        } else {
            t.offset = off_m;
            t.offset_source = "file metadata" + unit_note;
        }
    } else {
        t.offset = 0.0;
        t.offset_source = "default, no offset metadata";
    }
    return t;
}

}  // namespace dem
}  // namespace ptm
