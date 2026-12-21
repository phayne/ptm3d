/**
 * @file dem_elevation_gdal.h
 * @brief Elevation scale, offset and unit of a GDAL raster band, for the rule in dem_elevation.h.
 *
 * Mirrors gdal_band_metadata() in scripts/dem_elevation.py.
 */
#pragma once

#include "dem_elevation.h"

#include <gdal_priv.h>

#include <optional>
#include <string>

namespace ptm {
namespace dem {

/// Elevation metadata of a raster band as the file gives it (unconverted).
struct BandElevationMetadata {
    std::optional<double> scale;   ///< Stored-value scale in the file's unit, absent if not given
    std::optional<double> offset;  ///< Offset in the file's unit, absent if not given
    std::string unit;              ///< Unit name ("" if none)
    bool is_integer = false;       ///< True if the band stores an integer type
};

/**
 * @brief Read the elevation scale, offset and unit of a band.
 *
 * The band's own scale, offset and unit come first. Where one is missing, the
 * value is taken from the PDS label in the dataset's json:PDS metadata domain
 * (SCALING_FACTOR, OFFSET, UNIT). GDAL does not apply the scale or offset to
 * RasterIO reads, so the caller converts the stored values itself.
 * @param ds   Open dataset
 * @param band Band holding the heights
 * @return The metadata, unconverted.
 * @throws DemElevationError if the PDS label gives SCALING_FACTOR or OFFSET twice with different values.
 */
inline BandElevationMetadata readBandElevationMetadata(GDALDataset* ds, GDALRasterBand* band) {
    BandElevationMetadata m;
    int has = 0;
    double v = band->GetScale(&has);
    if (has) m.scale = v;
    has = 0;
    v = band->GetOffset(&has);
    if (has) m.offset = v;
    const char* ut = band->GetUnitType();
    m.unit = ut ? ut : "";
    // GetMetadata() returns CSLConstList (const char* const*) from GDAL 3.13 and
    // char** before it. Both convert to this type.
    const char* const* pds = ds->GetMetadata("json:PDS");
    if (pds && pds[0]) {
        if (m.unit.empty()) m.unit = pdsUnitFromJson(pds[0]);
        if (!m.scale) m.scale = pdsNumberFromJson(pds[0], "SCALING_FACTOR");
        if (!m.offset) m.offset = pdsNumberFromJson(pds[0], "OFFSET");
    }
    m.is_integer = GDALDataTypeIsInteger(band->GetRasterDataType()) != 0;
    return m;
}

}  // namespace dem
}  // namespace ptm
