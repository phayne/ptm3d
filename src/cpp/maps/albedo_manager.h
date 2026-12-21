/**
 * @file albedo_manager.h
 * @brief Per-facet Bond albedo of a body from a global map, or a body default.
 */
#ifndef ALBEDO_MANAGER_H
#define ALBEDO_MANAGER_H

#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <array>

namespace ptm {

class Mesh;
class SpatialMap;

/**
 * @brief Bond albedo of every facet, sampled from a global map or set to a body default.
 *
 * A FITS map is read into a SpatialMap and sampled bilinearly at each facet's
 * latitude and longitude. A binary per-facet file (<Body>_Albedo_res<N>.bin) is
 * reduced to its mean, which is then used everywhere. Without a map, or where the
 * map has no value or a value outside [0, 1], the body default is used.
 *
 * @code
 *   AlbedoManager manager;
 *   manager.initialize("Moon", "data/albedo_maps");
 *   std::vector<double> face_albedos = manager.getAlbedosForMesh(mesh);
 * @endcode
 */
class AlbedoManager {
public:
    AlbedoManager();
    ~AlbedoManager();

    /**
     * @brief Set the body default and load the first map found for the body.
     *
     * Looks in albedo_maps_dir for <Body>-0.5deg-BondAlbedo.fits,
     * <Body>-BondAlbedo.fits, <Body>-albedo.fits, <Body>-1deg-BondAlbedo.fits, then
     * <Body>_Albedo_res<N>.bin for N = 8 down to 3, with <Body> capitalized.
     *
     * @param body_name        Body name, any case (e.g. "Moon", "Europa")
     * @param albedo_maps_dir  Directory holding the map files
     * @return Always true. Use hasMap() to learn whether a map was loaded.
     */
    bool initialize(const std::string& body_name, const std::string& albedo_maps_dir = "data/albedo_maps");

    /**
     * @brief Load a map file, chosen by extension: .fits or .fit, or .bin.
     *
     * Call initialize() first: the per-facet and per-location queries return the
     * default while the object is not initialized.
     *
     * @param filepath  Path of the map file, which must have an extension
     * @return True if the map was loaded.
     */
    bool loadFromFile(const std::string& filepath);

    /**
     * @brief Albedo of every facet, sampled at its centroid.
     *
     * Uses the mesh latitudes and longitudes if present, else planetocentric
     * coordinates of the stored centroids, else of centroids computed from the
     * vertices (body center at the origin, z the spin axis).
     *
     * @param mesh  Mesh to sample
     * @return One albedo per facet, empty for a null mesh.
     */
    std::vector<double> getAlbedosForMesh(const std::shared_ptr<Mesh>& mesh) const;

    /**
     * @brief Albedo at one location.
     * @param lat_deg  Latitude [deg]
     * @param lon_deg  East longitude [deg], any range
     * @return Map value, or the body default.
     */
    double getAlbedoAtLocation(double lat_deg, double lon_deg) const;

    /// Bond albedo used where no map value is available.
    double getDefaultAlbedo() const { return default_albedo_; }

    /// True if a map was loaded.
    bool hasMap() const { return has_map_; }

    /// Body name as passed to initialize().
    const std::string& getBodyName() const { return body_name_; }

    // Range of the map values and the map size in pixels (longitude x latitude)
    double getMapMin() const { return map_min_; }
    double getMapMax() const { return map_max_; }
    int getMapWidth() const { return map_width_; }
    int getMapHeight() const { return map_height_; }

    /**
     * @brief Default Bond albedo of a body.
     *
     * Moon 0.12, Europa 0.5 and Mercury 0.07 match planetary_properties.h. Mars
     * 0.25, Enceladus 0.81, Titan 0.22 and Ceres 0.09 are set here only, with no
     * cited source. Ceres 0.09 is close to its geometric albedo. Its Bond albedo is
     * about 0.04 (Li et al., 2019). Any other name gives 0.1.
     *
     * @param body_name  Body name, any case
     */
    static double getCanonicalAlbedo(const std::string& body_name);

private:
    // Binary per-facet file, reduced to its mean on a uniform 360 x 180 grid
    bool loadBinaryMap(const std::string& filepath);
    // FITS map through SpatialMap::loadFromFITS()
    bool loadFITSMap(const std::string& filepath);

    // First existing map in the search order of initialize()
    bool tryLoadBestMap(const std::string& body_name, const std::string& maps_dir);

    // Map value at a location (SpatialMap::getValue() for a FITS map), or the default
    double interpolate(double lat_deg, double lon_deg) const;

    std::string body_name_;
    std::string maps_dir_;
    double default_albedo_;
    bool has_map_;
    bool initialized_;

    std::vector<double> map_data_;      // grid for a binary map, row 0 at lat_min
    std::shared_ptr<SpatialMap> spatial_map_;  // FITS map
    int map_width_;   // number of longitude bins
    int map_height_;  // number of latitude bins
    double lat_min_, lat_max_;  // latitude range [deg]
    double lon_min_, lon_max_;  // longitude range [deg]
    double map_min_, map_max_;  // range of the map values
};

}  // namespace ptm

#endif  // ALBEDO_MANAGER_H
