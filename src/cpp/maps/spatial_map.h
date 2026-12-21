/**
 * @file spatial_map.h
 * @brief Gridded longitude-latitude map with bilinear sampling, read from FITS.
 */
#ifndef SPATIAL_MAP_H
#define SPATIAL_MAP_H

#include <vector>
#include <string>
#include <memory>
#include <array>
#include <unordered_map>
#include <mutex>
#include "fits_reader.h"

namespace ptm {

/// Map projection label. Only stored: every map is sampled as equirectangular.
enum class MapProjection {
    EQUIRECTANGULAR,  // regular grid in longitude and latitude
    SINUSOIDAL,       // not implemented
    CUSTOM            // not implemented
};

/**
 * @brief Equirectangular map of one quantity on a regular longitude-latitude grid.
 *
 * Values are stored row by row, row 0 at lat_max (north) and column 0 at lon_min.
 * Coordinates are in degrees, longitude east. A map whose longitude range is
 * within 2 deg of 360 deg, or over 350 deg, is treated as periodic in longitude.
 * Pixels equal to the missing value are treated as having no data.
 */
class SpatialMap {
public:
    /// Empty, invalid map.
    SpatialMap();
    
    /// Map of the given size filled with missing_val.
    SpatialMap(int width, int height, 
              double lon_min, double lon_max, 
              double lat_min, double lat_max,
              MapProjection proj = MapProjection::EQUIRECTANGULAR,
              double missing_val = -9999.0);
              
    /// Map with data, row 0 at lat_max. Throws std::invalid_argument on a size mismatch.
    SpatialMap(int width, int height, 
              double lon_min, double lon_max, 
              double lat_min, double lat_max,
              const std::vector<double>& data,
              MapProjection proj = MapProjection::EQUIRECTANGULAR,
              double missing_val = -9999.0);
    
    /**
     * @brief Set the map from float data, row 0 at lat_max.
     *
     * On a periodic map, a uniform edge column far outside the range of its neighbor
     * column is marked missing, and missing edge columns are then filled by linear
     * interpolation across the longitude seam.
     *
     * @param data  width * height values, row 0 at lat_max
     * @param width, height  Size [pixels]
     * @param lon_min, lon_max, lat_min, lat_max  Bounds [deg]
     * @param proj  Projection label, stored but not used in sampling
     * @param missing_val  Value marking pixels with no data
     * @return Always true.
     */
    bool initializeFromData(
        const float* data,
        int width,
        int height,
        double lon_min,
        double lon_max,
        double lat_min,
        double lat_max,
        MapProjection proj = MapProjection::EQUIRECTANGULAR,
        double missing_val = -9999.0);
    
    /**
     * @brief Load a map from a FITS image with FITSReader.
     *
     * For CDELT2 > 0 the rows are reversed so that row 0 is at lat_max (CDELT2 < 0 is
     * not handled, see the implementation), and the bounds are those of
     * FITSReader::readWCS(). Edge columns of a periodic map are repaired as in
     * initializeFromData().
     *
     * @param filename  Path of the file
     * @return False on a read error. See getLastError().
     */
    bool loadFromFITS(const std::string& filename);
    /// Declared, not defined.
    bool loadFromBinary(const std::string& filename);
    
    /**
     * @brief Write the map as a FITS image with FITSReader::write().
     *
     * Row 0 (lat_max) is written as the first FITS row, which the WCS written with it
     * places at lat_min. The file is therefore upside down for any reader,
     * loadFromFITS() included: it reverses the rows once more, so the northern row of
     * the original map ends up at lat_min.
     *
     * @param filename  Path of the file
     * @return False on an invalid map or a write error. See getLastError().
     */
    bool saveToFITS(const std::string& filename) const;
    /**
     * @brief Write lon, lat, value lines for every pixel.
     *
     * The latitude written for row y is lat_min + (lat_max - lat_min) y / (height - 1),
     * the reverse of the storage order, in which row 0 is at lat_max.
     *
     * @param filename  Path of the file
     * @return False on an invalid map or a write error. See getLastError().
     */
    bool saveToCSV(const std::string& filename) const;
    
    /**
     * @brief Bilinear sample at a longitude and latitude [deg].
     *
     * On a periodic map, x = (lon - lon_min) W / (lon_max - lon_min) with W the width,
     * wrapped into [0, W), so pixel centers are at lon_min + i (lon_max - lon_min) / W.
     * Otherwise x = (lon - lon_min) (W - 1) / (lon_max - lon_min), clamped. In
     * latitude y = (lat_max - lat) (H - 1) / (lat_max - lat_min), clamped, so row 0 is
     * sampled at lat_max and row H - 1 at lat_min.
     *
     * @param lon  Longitude [deg], in the convention of the map bounds
     * @param lat  Latitude [deg]
     * @return The interpolated value, or the missing value for an invalid map.
     */
    double getValue(double lon, double lat) const;
    
    /// Map of a new size sampled with getValue() at evenly spaced points spanning the bounds.
    std::shared_ptr<SpatialMap> resample(int new_width, int new_height) const;
    
    int getWidth() const { return width_; }
    int getHeight() const { return height_; }
    double getLonMin() const { return lon_min_; }
    double getLonMax() const { return lon_max_; }
    double getLatMin() const { return lat_min_; }
    double getLatMax() const { return lat_max_; }
    double getMissingValue() const { return missing_value_; }
    MapProjection getProjection() const { return projection_; }
    
    // Statistics over the pixels not equal to the missing value
    double getMin() const;
    double getMax() const;
    double getMean() const;
    double getStdDev() const;
    
    // Pixel values, row 0 at lat_max
    const std::vector<double>& getData() const { return data_; }
    std::vector<double>& getData() { return data_; }
    
    // Pixel (column x, row y). Out of range: set does nothing, get returns the missing value.
    void setValue(int x, int y, double value);
    double getValue(int x, int y) const;
    
    // fill sets every pixel. The others change only pixels that are not missing.
    void fill(double value);
    void applyOffset(double offset);
    void applyScale(double scale);
    void applyScaleAndOffset(double scale, double offset);
    
    bool isValid() const { return !data_.empty() && width_ > 0 && height_ > 0; }
    
    std::string getLastError() const { return last_error_; }

    /// Replace the longitude and latitude bounds [deg] without touching the data.
    void setCoordinates(double lon_min, double lon_max, double lat_min, double lat_max);

    /**
     * @brief Mean of getValue() at seven points of a triangle given by its corners [deg].
     *
     * The points (centroid, edge midpoints and three interior points) are linear
     * combinations of the corner latitudes and longitudes, with longitudes unwrapped
     * around the first corner. Samples equal to the missing value are left out. If
     * all are missing, the value at the centroid is returned. Not used.
     */
    double getAverageValueInTriangle(
        double lat1, double lon1,
        double lat2, double lon2,
        double lat3, double lon3) const;

    /// True if the projection of p onto the plane of triangle abc lies inside it. Not used.
    bool isPointInTriangle3D(
        const std::array<double, 3>& p,
        const std::array<double, 3>& a,
        const std::array<double, 3>& b,
        const std::array<double, 3>& c) const;

private:
    std::vector<double> data_;
    int width_;
    int height_;
    double lon_min_;
    double lon_max_;
    double lat_min_;
    double lat_max_;
    double missing_value_;
    MapProjection projection_;
    mutable std::string last_error_;
    
    // Not used
    mutable std::unordered_map<size_t, double> triangle_albedo_cache;
    mutable std::mutex cache_mutex_;
    
    // Hash of the corner coordinates quantized to 0.1 deg. Not called.
    size_t hashTriangle(double lat1, double lon1, 
                        double lat2, double lon2, 
                        double lat3, double lon3) const;

    bool isValidCoordinate(double lon, double lat) const;
    // Wrap longitude into the range of a periodic map, else clamp it. Clamp latitude.
    void normalizeCoordinates(double& lon, double& lat) const;
    int getIndex(int x, int y) const;   // y * width + x, -1 outside the map
    bool isValidIndex(int index) const;
    // Bilinear interpolation at fractional pixel coordinates (x column, y row)
    double bilinearInterpolate(double x, double y) const;
};

/**
 * @brief Intended as a point-in-spherical-triangle test. Not used.
 *
 * For each of the triangles ABC, PBC, PCA and PAB it computes the sum of the arc
 * lengths of the three sides minus pi, and returns true when the three subtriangle
 * values add up to the full one within 1e-10. That quantity is not the spherical
 * excess (Girard's theorem uses the interior angles), so the result is not a
 * containment test. Arguments in degrees.
 */
bool isPointInSphericalTriangle(
    double lat, double lon,
    double lat1, double lon1, 
    double lat2, double lon2, 
    double lat3, double lon3);

} // namespace ptm

#endif // SPATIAL_MAP_H