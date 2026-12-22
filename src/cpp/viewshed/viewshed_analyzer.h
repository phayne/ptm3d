/**
 * @file viewshed_analyzer.h
 * @brief Line-of-sight visibility over a triangle mesh from observer viewpoints.
 * 
 * A face is visible when a straight ray from the observer to its center first
 * hits that face (Embree ray casting). Rays are straight lines in body-fixed
 * coordinates, so the curvature of the body enters through the geometry. The
 * mesh is read from PLY, OBJ or VTK (GeoTIFF input reaches a DEM importer that
 * is not implemented and fails). Mesh coordinates are taken to be in meters.
 * Results are written as VTU/PVD and, when built with HDF5, as HDF5.
 */

#ifndef VIEWSHED_ANALYZER_H
#define VIEWSHED_ANALYZER_H

#include <vector>
#include <array>
#include <string>
#include <memory>
#include <map>
#include <set>
#include <thread>
#include <mutex>

// PTM3D includes
#include "../mesh/mesh_utils.h"
#include "../illumination/illumination_model.h"

// External includes
#include <embree4/rtcore.h>

#ifdef HAS_HDF5
#include <H5Cpp.h>
#endif

namespace ptm {

/**
 * @brief Observer location.
 *
 * For LAT_LON and FACE_INDEX the observer stands at the center of a mesh face,
 * raised by height along the outward normal of that face.
 */
struct ViewLocation {
    enum Type {
        LAT_LON,        // Over the face nearest to (latitude, longitude)
        FACE_INDEX,     // Over face face_index
        CARTESIAN       // At position, in mesh coordinates. height is not used
    };
    
    Type type;
    double latitude;    // Planetocentric latitude [deg]
    double longitude;   // Planetocentric longitude [deg]
    double height;      // Height of the observer above the face, along its normal [m]
    int face_index;     // if type == FACE_INDEX
    std::array<double, 3> position; // if type == CARTESIAN [m]
    std::string label;  // Optional label for this location
    std::string utc_timestamp;  // Optional UTC time, written to HDF5 output only

    ViewLocation() : type(LAT_LON), latitude(0), longitude(0), height(2.0), face_index(-1) {}

    /// LAT_LON location with an observer height h [m]
    ViewLocation(double lat, double lon, double h = 2.0, const std::string& lbl = "")
        : type(LAT_LON), latitude(lat), longitude(lon), height(h), face_index(-1), label(lbl) {}
};

/**
 * @brief Viewshed parameters.
 */
struct ViewshedParams {
    // Faces farther than this are skipped, <= 0 for no limit [km]. The horizon profile
    // traces its rays to this distance, so <= 0 there blocks nothing (-90 at every azimuth).
    double max_range_km = 100.0;
    double angular_resolution = 0.1;    // Azimuth step of the horizon profile [deg]
    double target_elevation = 0.0;      // Not used
    bool compute_horizon = true;        // Compute horizon profile
    int num_threads = 0;                // Threads, 0 for all hardware threads
    
    // Ray tracing parameters
    double ray_offset_factor = 1e-4;   // Not used (see calculateSafeRayOrigin())
    bool use_avx512 = true;            // 16-ray packets if CPU and build support AVX-512F
    int batch_size = 16384;            // Rays per batchRaycast() call
    
    // A visible face whose elevation angle lies outside these limits is marked not visible [deg]
    double min_elevation_angle = -50.0;
    double max_elevation_angle = 50.0;
};

/**
 * @brief Viewshed from one observer, with one value per mesh face.
 *
 * Elevation and azimuth are given in a frame whose up axis is the outward
 * normal of the observer's face, not the local vertical. In a body-centered
 * mesh azimuth runs clockwise from north toward east. In a LOCAL_ENU mesh east
 * is z x up (x x up when up is along z), so for the per-face angles it follows
 * the tilt of the observer's face and for the horizon profile it is -y:
 * azimuths there do not start at geographic north.
 */
struct ViewshedResult {
    ViewLocation location;
    std::vector<float> visibility;      // 1 if visible, 0 if not
    // Observer to face center [km], 0 for the observer's face, -1 if not visible
    std::vector<float> distance;
    std::vector<float> elevation_angle; // Elevation of the face center [deg], 0 if not reached
    std::vector<float> azimuth;        // Azimuth of the face center, 0 to 360 [deg]
    // Angle between the stored face normal (outward in a body-centered mesh) and the
    // direction to the observer [deg], -1 if not visible and at the observer's face
    std::vector<float> emission_angle;
    std::vector<float> incidence_cos;   // cos(emission_angle), 0 where emission_angle is -1
    std::vector<float> face_area_m2;    // Face area for visible faces, 0 elsewhere [m^2]

    // Face under the observer, -1 if none
    int viewpoint_face_index = -1;
    
    // Horizon profile, (azimuth, horizon elevation) [deg], if computed
    std::vector<std::pair<double, double>> horizon_profile;
    
    // Statistics over visible faces. The observer's face counts, at range 0
    int num_visible_faces = 0;
    double visible_area_km2 = 0.0;
    double max_visible_range_km = 0.0;
    double mean_visible_range_km = 0.0;
    // min_lat, max_lat, min_lon, max_lon [deg]. Longitude is not unwrapped across +-180 deg.
    std::array<double, 4> visibility_bounds;
    
    // rays_cast is the number of mesh faces and rays_hit the number of visible faces
    int rays_cast = 0;
    int rays_hit = 0;
    double computation_time_ms = 0.0;
};

/**
 * @brief Viewsheds over one triangle mesh, traced with Embree.
 *
 * The mesh frame is detected at initialization. If the mean vertex distance
 * from the origin lies between 0.5 and 2 body radii the mesh is taken as
 * body-centered and body-fixed (CoordFrame::ECEF). Otherwise it is taken as a
 * local east-north-up frame (CoordFrame::LOCAL_ENU) anchored at the mean face
 * latitude and longitude. Vertices are shifted by the bounding-box center
 * before conversion to float for Embree, and every ray is shifted the same way.
 */
class ViewshedAnalyzer {
public:
    ViewshedAnalyzer();
    ~ViewshedAnalyzer();
    
    /**
     * @brief Load a mesh file and build the Embree scene.
     *
     * In a body-centered mesh whose mean vertex radius differs from body_radius
     * by more than 20%, the mesh radius replaces body_radius, with a warning.
     *
     * @param dem_file     Mesh file: .ply, .obj, .vtk, .vtu or .vtp. A .tif, .tiff or
     *                     .geotiff file is passed to MeshUtils::importDEMData, which is
     *                     not implemented and returns false.
     * @param body_radius  Radius of the reference sphere [m], default lunar
     * @return True on success.
     */
    bool initialize(const std::string& dem_file, double body_radius = 1737400.0);

    /**
     * @brief Use an existing mesh and build the Embree scene.
     *
     * Face centers and normals of the mesh are recomputed in place. The radius
     * replacement of initialize() is applied without a warning.
     * @note Does not create the MeshUtils object that computeStatistics() calls,
     *       so a later computeViewshed() dereferences a null pointer.
     * @return True on success.
     */
    bool initializeFromMesh(std::shared_ptr<Mesh> mesh);
    
    /**
     * @brief Viewshed from one observer.
     *
     * Every face within range whose outward normal faces the observer receives a
     * ray from the observer toward its center. The face is visible if that ray
     * first hits it.
     *
     * @param location  Observer location
     * @param params    Range, elevation limits, horizon option and ray batching
     * @return Per-face visibility, geometry and statistics.
     */
    ViewshedResult computeViewshed(
        const ViewLocation& location,
        const ViewshedParams& params = ViewshedParams());
    
    /**
     * @brief Viewsheds from several observers, computed in parallel over observers.
     *
     * Sets the OpenMP thread count to params.num_threads, or to the hardware
     * thread count when it is 0. The setting persists for later parallel regions
     * in the process.
     *
     * @return One result per location, in input order.
     */
    std::vector<ViewshedResult> computeMultipleViewsheds(
        const std::vector<ViewLocation>& locations,
        const ViewshedParams& params = ViewshedParams());
    
    /**
     * @brief Viewshed from one observer, with a printed summary of how much of a
     *        set of target faces is visible (count and area [km^2]).
     *
     * @return The viewshed from observer.
     */
    ViewshedResult analyzeRegionVisibility(
        const ViewLocation& observer,
        const std::vector<int>& target_faces,
        const ViewshedParams& params = ViewshedParams());
    
    /// Declared but not defined: a call does not link.
    std::vector<ViewLocation> findOptimalViewpoints(
        const std::vector<int>& target_faces,  // Faces to be observed
        int num_viewpoints = 10,
        const ViewshedParams& params = ViewshedParams());
    
    /**
     * @brief Write one viewshed as an ASCII VTU file.
     *
     * The file is always written with a .vtu extension. Cell arrays:
     * visibility, distance_km, elevation_deg, azimuth_deg, emission_angle_deg,
     * incidence_cos, face_area_m2, and viewpoint_face (1 at the observer's face)
     * when mark_viewpoint is true. An array of the wrong length is written as zeros.
     *
     * @return False for an empty mesh or a file that cannot be opened, true otherwise.
     */
    bool exportToVTK(
        const std::string& filename,
        const ViewshedResult& result,
        bool mark_viewpoint = true) const;
    
    /// Declared but not defined: a call does not link.
    bool exportBatchToVTK(
        const std::string& base_filename,
        const std::vector<ViewshedResult>& results,
        bool mark_viewpoints = true) const;
    
    /**
     * @brief Write each viewshed as <stem>_NNNN.vtu next to a ParaView .pvd
     *        collection that lists them.
     *
     * The time value of step i is i, not the UTC time of the location.
     *
     * @return False for an empty mesh or result list or a file that cannot be
     *         opened, true otherwise.
     */
    bool exportToPVD(
        const std::string& pvd_filename,
        const std::vector<ViewshedResult>& results,
        bool mark_viewpoints = true) const;
    
#ifdef HAS_HDF5
    /**
     * @brief Write the mesh and all viewsheds to one HDF5 file.
     *
     * Layout: /mesh (vertices, faces and, where present, face latitudes,
     * longitudes, elevations and normals) and /viewsheds/viewshed_<i> with the
     * per-face arrays of ViewshedResult (distance in km), the observer location,
     * the statistics and the horizon profile.
     *
     * @return False on an HDF5 error, true otherwise.
     */
    bool exportToHDF5(
        const std::string& filename,
        const std::vector<ViewshedResult>& results) const;
#endif
    
    /**
     * @brief Faces whose centers lie within radius_km of a point.
     *
     * The point is on the reference sphere at (center_lat, center_lon) [deg]. The
     * distance is the straight-line distance in 3-D [km].
     *
     * @param center_lat, center_lon  Center of the region [deg]
     * @param radius_km               Radius of the region [km]
     * @return Indices of the faces in the region, empty without a mesh.
     */
    std::vector<int> getFacesInRegion(
        double center_lat, double center_lon, 
        double radius_km) const;
    
    /// Declared but not defined: a call does not link.
    std::vector<int> getFacesBelowTemperature(
        double max_temp_k,
        const std::vector<double>& temperatures) const;
    
    /// Indices of the faces where mask is true
    std::vector<int> getFacesFromMask(
        const std::vector<bool>& mask) const;
    
    /// Declared but not defined: a call does not link.
    bool loadFaceSelectionFromFile(const std::string& filename);
    /// Declared but not defined: a call does not link.
    bool saveFaceSelectionToFile(
        const std::string& filename,
        const std::vector<int>& faces) const;
    
    /**
     * @brief Read LAT_LON locations from CSV rows label,lat,lon[,height].
     *
     * Lines that are empty, start with '#', or contain "label" or "lat" anywhere
     * are skipped. Height defaults to 2 m.
     *
     * @param filename  CSV file
     * @return The locations read, empty if the file cannot be opened.
     */
    std::vector<ViewLocation> loadViewpointsFromFile(
        const std::string& filename) const;
    
    // Getters
    std::shared_ptr<Mesh> getMesh() const { return mesh_; }
    bool isInitialized() const { return initialized_; }
    size_t getNumFaces() const { return mesh_ ? mesh_->faces.size() : 0; }
    
    /**
     * @brief Face nearest to a latitude and longitude [deg].
     *
     * Uses the mesh face latitudes and longitudes when present, otherwise the
     * planetocentric latitude and longitude of each face center. The distance is
     * dlat^2 + (dlon cos(lat))^2 in degrees, with dlon wrapped to [-180, 180].
     *
     * @param lat, lon  Target latitude and longitude [deg]
     * @return Face index, or -1 for an empty mesh.
     */
    int findClosestFace(double lat, double lon) const;
    
private:
    /**
     * @brief Fill result with the visibility of every face from one observer.
     *
     * The local frame has up along the outward normal of the observer's face
     * (the radial direction, or +z in LOCAL_ENU, if there is no face),
     * east = z x up (x x up when up is along z) and north = up x east. Rays
     * start at calculateSafeRayOrigin() above observer_pos. Distances and angles
     * are taken from observer_pos.
     *
     * @param observer_pos       Observer position in mesh coordinates [m]
     * @param observer_face_idx  Face under the observer, -1 if none
     * @param result             Arrays sized to the face count, filled here
     * @param params             Range, elevation limits and ray batching
     */
    void computeSingleViewshed(
        const std::array<double, 3>& observer_pos,
        int observer_face_idx,
        ViewshedResult& result,
        const ViewshedParams& params);
    
    /// Declared but not defined.
    void castRaysToFaces(
        const std::array<double, 3>& observer_pos,
        const std::vector<int>& target_faces,
        std::vector<int>& visible_faces,
        std::vector<float>& distances,
        const ViewshedParams& params);
    
    /**
     * @brief Horizon elevation at each azimuth around the observer.
     *
     * Up is the radial direction (ECEF) or +z (LOCAL_ENU), not the face normal
     * used by computeSingleViewshed(). At azimuth steps of
     * params.angular_resolution, rays at elevations -10 to 45 deg in 0.5 deg steps
     * are traced to params.max_range_km. The horizon is the highest blocked
     * elevation, so the true horizon lies up to 0.5 deg above it. A value of -90
     * means no ray in that range was blocked, and 45 means the horizon is at 45 deg
     * or higher.
     */
    void computeHorizonProfile(
        const std::array<double, 3>& observer_pos,
        ViewshedResult& result,
        const ViewshedParams& params);
    
    /**
     * @brief Ray origin raised above a surface point along a normal.
     *
     * The offset is offset_factor max(1e-6 r, 0.01) with r the distance of the
     * point from the coordinate origin. The illumination ray tnear uses the same
     * expression with r taken from the scene center instead. In a body-centered
     * mesh r is about the body radius, so with offset_factor 2 on the Moon the
     * origin is about 3.5 m above the point.
     *
     * @param surface_point  Point in mesh coordinates [m]
     * @param normal         Unit direction of the offset
     * @param offset_factor  Multiple of the base offset
     * @return Raised point [m].
     */
    std::array<double, 3> calculateSafeRayOrigin(
        const std::array<double, 3>& surface_point,
        const std::array<double, 3>& normal,
        double offset_factor) const;
    
    /**
     * @brief True if a ray from origin along direction hits any face within
     *        max_distance [m].
     */
    bool isRayBlocked(
        const std::array<double, 3>& origin,
        const std::array<double, 3>& direction,
        double max_distance) const;
    
    /// batchRaycast() with no distance limit (tfar = 1e20)
    std::vector<int> batchRaycast(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions,
        bool use_simd = true) const;

    /**
     * @brief First face hit by each ray, -1 for a miss.
     *
     * tnear is max(1e-6 r, 0.01 m) with r the distance of the origin from the
     * scene center. tfar extends past the target so that the target face itself
     * can be reported: 1.01 target_distances in the AVX-512 path and
     * target_distances + 1 m in the scalar path.
     *
     * @param origins           Ray origins in mesh coordinates [m]
     * @param directions        Unit ray directions
     * @param target_distances  Distance to each target [m]
     * @param use_simd          Use 16-ray packets when AVX-512F is available
     */
    std::vector<int> batchRaycast(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions,
        const std::vector<double>& target_distances,
        bool use_simd = true) const;

    /**
     * @brief First face hit and its distance [m] for each ray, (-1, 0) for a miss.
     *
     * Scalar rays with tfar = target_distances + 1 m. use_simd is not used. No
     * caller in the repository.
     */
    std::vector<std::pair<int, double>> batchRaycastWithDistance(
        const std::vector<std::array<double, 3>>& origins,
        const std::vector<std::array<double, 3>>& directions,
        const std::vector<double>& target_distances,
        bool use_simd = true) const;
    
    /**
     * @brief Point at a latitude and longitude [deg] and a height above the
     *        reference sphere [m], in the mesh frame.
     */
    std::array<double, 3> latLonToCartesian(
        double lat, double lon, double elevation = 0.0) const;
    
    /// Planetocentric latitude and longitude [deg] of a point in the mesh frame
    std::pair<double, double> cartesianToLatLon(
        const std::array<double, 3>& position) const;
    
    /// Declared but not defined.
    ViewLocation convertToFaceIndex(const ViewLocation& location) const;
    
    /**
     * @brief Count, area [km^2], range [km] and latitude and longitude bounds of
     *        the visible faces.
     *
     * Reads mesh_->latitudes and mesh_->longitudes, which must have one entry per face.
     */
    void computeStatistics(ViewshedResult& result) const;
    
    /// Declared but not defined.
    void processViewshedBatch(
        const std::vector<ViewLocation>& locations,
        std::vector<ViewshedResult>& results,
        const ViewshedParams& params,
        size_t start_idx,
        size_t end_idx);
    
private:
    std::shared_ptr<Mesh> mesh_;
    std::shared_ptr<MeshUtils> mesh_utils_;
    std::unique_ptr<IlluminationModel> illumination_model_;  // Created by initialize(), not used
    
    RTCDevice embree_device_;
    RTCScene embree_scene_;
    
    bool initialized_;
    double body_radius_;  // Radius of the reference sphere [m]

    // Subtracted from vertices and ray origins before conversion to float (bounding-box center) [m]
    std::array<double, 3> scene_origin_offset_{0.0, 0.0, 0.0};
    
    mutable std::mutex result_mutex_;  // Not used
    int hardware_threads_;
    bool has_avx512_;  // CPU reports AVX-512F
    
    // Not updated after construction
    mutable size_t total_rays_cast_;
    mutable size_t total_rays_hit_;
    mutable double total_computation_time_;
    
    // Mesh frame: body-centered body-fixed (ECEF) or local east-north-up
    enum class CoordFrame { ECEF, LOCAL_ENU };
    CoordFrame coord_frame_ = CoordFrame::ECEF;
    // LOCAL_ENU anchor on the reference sphere and the rotations between frames
    double enu_ref_lat_ = 0.0, enu_ref_lon_ = 0.0;
    std::array<double,3> enu_ref_ecef_{0.0,0.0,0.0};
    std::array<std::array<double,3>,3> R_ecef2enu_{{ {1,0,0},{0,1,0},{0,0,1} }};
    std::array<std::array<double,3>,3> R_enu2ecef_{{ {1,0,0},{0,1,0},{0,0,1} }};

    /// Anchor the LOCAL_ENU frame at a latitude and longitude [deg] on the reference sphere
    void setLocalENUFrame(double ref_lat_deg, double ref_lon_deg);
    /// Body-fixed position of a point at altitude alt_m above a sphere of the given radius [m]
    static std::array<double,3> ecefFromLatLon(double lat_deg, double lon_deg, double alt_m, double radius);
    /// Unit east, north and up vectors at a latitude and longitude on a sphere
    static void enuAxesFromLatLon(double lat_deg, double lon_deg,
                                  std::array<double,3>& e_east,
                                  std::array<double,3>& e_north,
                                  std::array<double,3>& e_up);
    /// Body-fixed position to LOCAL_ENU coordinates relative to the anchor [m]
    std::array<double,3> ecefToEnu(const std::array<double,3>& ecef) const;
    /// LOCAL_ENU coordinates to body-fixed position [m]
    std::array<double,3> enuToEcef(const std::array<double,3>& enu) const;
};

/**
 * @brief Functions over sets of viewsheds. All are declared but not defined: a
 *        call does not link.
 */
namespace ViewshedUtils {
    // Compute viewshed overlap between multiple observation points
    std::vector<float> computeViewshedOverlap(
        const std::vector<ViewshedResult>& results);
    
    // Find minimum set of viewpoints to cover target area
    std::vector<int> findMinimumCoveringSet(
        const std::vector<ViewshedResult>& results,
        const std::vector<int>& target_faces,
        double coverage_threshold = 0.95);
    
    // Rank viewpoints by coverage of target region
    std::vector<std::pair<int, double>> rankByTargetVisibility(
        const std::vector<ViewshedResult>& results,
        const std::vector<int>& target_faces);
    
    // Compute cumulative coverage along traverse (waypoints)
    std::vector<float> computeCumulativeCoverage(
        const std::vector<ViewshedResult>& traverse_results);
    
    // Generate intermediate waypoints between two locations
    std::vector<ViewLocation> interpolateWaypoints(
        const ViewLocation& start,
        const ViewLocation& end,
        int num_points = 10);
}

} // namespace ptm

#endif // VIEWSHED_ANALYZER_H