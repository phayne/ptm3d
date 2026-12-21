/**
 * @file mesh_utils.h
 * @brief Triangle meshes of a body: icosphere and ellipsoid generation, mesh file
 *        input and output, and per-facet centroids, normals and coordinates.
 *
 * Facet latitudes are planetocentric, asin(z/r) of the facet centroid in the
 * body-centered frame with z the spin axis, in degrees. On an ellipsoid they are
 * therefore not planetographic.
 */
#ifndef MESH_UTILS_H
#define MESH_UTILS_H

#include <vector>
#include <array>
#include <map>
#include <memory>
#include <string>
#include "../constants/constants.h"

namespace ptm {

/**
 * @brief Triangle mesh with per-facet geometry.
 *
 * Coordinates are in the units of the source: kilometers for generated
 * icospheres and ellipsoids, the file's units for imported meshes. Longitudes
 * computed by MeshUtils are in [-180, 180]. A PTMTOPO file carries the longitudes
 * it was written with.
 */
struct Mesh {
    std::vector<std::array<double, 3>> vertices;
    std::vector<std::array<int, 3>> faces;           // vertex indices
    std::vector<std::array<double, 3>> face_normals; // unit normals
    std::vector<std::array<double, 3>> face_centers; // centroids, mean of the three vertices
    std::vector<double> latitudes;                   // planetocentric latitude of centroid [deg]
    std::vector<double> longitudes;                  // east longitude of centroid [deg]
    std::vector<double> elevations;                  // not set by MeshUtils

    // True when face_normals hold the radial direction c/|c| in place of the winding
    // normals (MeshUtils::setupMesh on a sphere). Consumers that would recompute the
    // winding normals use this to leave the radial ones in place. Cleared wherever
    // face_normals are recomputed from the vertices.
    bool analytic_radial_normals = false;

    /// Set a string property (e.g. "resolution", "source_file").
    void setProperty(const std::string& key, const std::string& value) {
        properties[key] = value;
    }

    /// Value of a string property, or default_value if it is not set.
    std::string getProperty(const std::string& key, const std::string& default_value = "") const {
        auto it = properties.find(key);
        if (it != properties.end()) {
            return it->second;
        }
        return default_value;
    }

private:
    
    std::map<std::string, std::string> properties;
};

/**
 * @brief Builds, loads and writes the mesh of a body and computes per-facet geometry.
 */
class MeshUtils {
public:

    /// Empty mesh, icosphere resolution 3.
    MeshUtils();
    
    /// Set the icosphere subdivision level and rebuild the mesh with setupMesh().
    void setMeshResolution(int resolution);
    /// The current mesh (shared, not copied).
    std::shared_ptr<Mesh> getMesh() const;
    /**
     * @brief Build the icosphere at the current resolution with radial facet normals.
     *
     * The winding normal of a facet on a subdivided icosahedron differs from the
     * sphere normal, more near the 12 vertices of five-fold symmetry than elsewhere,
     * which leaves a pattern of temperature errors around them. The radial direction
     * of the centroid is the exact sphere normal and replaces it.
     */
    void setupMesh();

    /// Body radius for generated icospheres [km]. 0 selects constants::BODY_RADIUS.
    void setBodyRadius(double radius_km);
    /// Body radius set by setBodyRadius() [km], 0 if none was set.
    double getBodyRadius() const { return body_radius_km_; }

    /**
     * @brief Build a triaxial ellipsoid mesh from an icosphere.
     *
     * Each vertex u of the unit icosphere is mapped to (a u_x, b u_y, c u_z), which lies
     * on x^2/a^2 + y^2/b^2 + z^2/c^2 = 1. Facet centroids, winding normals and
     * latitudes are then recomputed. The normals point outward because the icosahedron
     * is wound outward and the map preserves orientation. They are not radial.
     *
     * @param resolution  Icosphere subdivision level, 20 * 4^resolution facets
     * @param a_km, b_km, c_km  Semi-axes along x, y and z [km]
     */
    void createEllipsoidMesh(int resolution, double a_km, double b_km, double c_km);

    /**
     * @brief Load a precomputed topographic mesh (PTMTOPO binary) into this object.
     *
     * The current mesh is kept if the file cannot be read. Facet normals are then
     * turned outward with ensureOutwardNormals().
     *
     * @param filename  Path of the PTMTOPO file
     * @return False if the file could not be read.
     */
    bool loadTopographicMesh(const std::string& filename);
    /// Reverse every stored facet normal n with c . n < 0, c the centroid, body center at 0.
    void ensureOutwardNormals();
    /**
     * @brief Find and load a precomputed topographic mesh for a body and resolution.
     *
     * Looks in directory (with ~ and ${VAR} expanded, default data/dem, then
     * src/cpp/data/topo if that does not exist) for <body>/topo_<body>_ico<N>.bin,
     * topo_<body>_ico<N>.bin, then <Body>_Topo_res<N>.bin in four capitalizations.
     * Failing those, a directory scan accepts a case-insensitive match of the last
     * name, else the one file containing the body name and _topo_res<N>.bin, else the
     * one file ending in _topo_res<N>.bin.
     *
     * @param directory   Search directory
     * @param resolution  Icosphere level N
     * @param body_name   Body name, any case
     * @return True if a file was found and loaded.
     */
    bool checkForTopographicMesh(const std::string& directory, int resolution, const std::string& body_name);
    /**
     * @brief Compute facet centroids and unit winding normals from the vertices.
     *
     * Nothing is recomputed if both arrays already have one entry per facet (and,
     * with auto_orient_normals, the normals are marked as oriented). A caller that
     * moves vertices without changing the facet count must clear the arrays first.
     *
     * @param auto_orient_normals  Reverse normals with c . n < 0 (body center at the origin)
     */
    void calculateFaceProperties(bool auto_orient_normals = true);
    /**
     * @brief Read a PTMTOPO binary mesh file.
     *
     * Layout, in host byte order: the 7 bytes "PTMTOPO", int resolution, size_t vertex
     * and facet counts, vertices (3 doubles each), facets (3 ints each), vertex
     * elevations (1 double each), facet normals, facet centroids (3 doubles each),
     * then facet latitudes and longitudes (1 double each).
     *
     * @param filename    Path of the file
     * @param elevations  Receives the vertex elevations
     * @return The mesh, or nullptr if the file is missing or short.
     */
    std::shared_ptr<Mesh> importMeshFromFile(
        const std::string& filename,
        std::vector<double>& elevations);
    /// Write a mesh in the PTMTOPO layout read by importMeshFromFile().
    void exportMeshToFile(
        const std::string& filename,
        const std::shared_ptr<Mesh>& mesh,
        const std::vector<double>& elevations);

    /// Write the mesh with facet latitude and longitude as a legacy ASCII VTK unstructured grid.
    bool exportMeshToVTK(const std::string& filename) const;
    /**
     * @brief Load a triangle mesh from an OBJ, PLY (ASCII or binary) or legacy VTK file.
     *
     * The format is chosen by extension. Facets that are not triangles are skipped
     * with a warning. Centroids, outward normals and latitudes are computed after
     * loading. With PTM_USE_VTK_READER, .vtk, .vtu and .vtp files are read through
     * the VTK library first.
     *
     * @param filename  Path of the mesh file
     * @return False if the file cannot be opened or holds no triangles.
     */
    bool loadMeshFromFile(const std::string& filename);
    
    /**
     * @brief Load a mesh file with loadMeshFromFile() and scale its vertices.
     *
     * A second call with the same file name does nothing. The scale is applied after
     * the facet centroids were computed, and they are not recomputed.
     *
     * @param filename      Path of the mesh file
     * @param scale_factor  Factor applied to every vertex coordinate
     * @return False if the file cannot be loaded.
     */
    bool importTriangulatedMesh(const std::string& filename, double scale_factor = 1.0);
    
    /// Area of a facet from its vertices [mesh units^2], 0 for an invalid index.
    double getFaceArea(int face_idx) const;
    /// Declared, not defined.
    std::array<double, 3> getFaceNormal(int face_idx) const;
    /// Declared, not defined.
    std::pair<double, double> getFaceLatLon(int face_idx) const;

    /// Declared, not defined.
    bool isLocationInDEMDomain(double lat, double lon) const;
    
    /// Declared, not defined.
    std::array<double, 4> getDEMBounds() const;

    /**
     * @brief Write per-facet illumination time series as a legacy ASCII VTK file.
     *
     * Each value array holds time_steps values per facet, facet-major
     * (index f * time_steps + t). One scalar field per quantity and time step is
     * written. Missing entries are written as 0.
     *
     * @param filename  Output path
     * @param mesh      Mesh to write
     * @param illumination_values, primary_reflected_values, primary_ir_values  Fluxes
     *        [W m^-2], time_steps values per facet, facet-major
     * @param times         Not used
     * @param time_strings  Not used
     * @param time_steps    Number of time steps
     * @return False if the file cannot be opened or an exception is thrown.
     */
    bool exportIlluminationToVTK(
        const std::string& filename,
        const std::shared_ptr<Mesh>& mesh,
        const std::vector<double>& illumination_values,
        const std::vector<double>& primary_reflected_values,
        const std::vector<double>& primary_ir_values,
        const std::vector<double>& times,
        const std::vector<std::string>& time_strings,
        int time_steps);
        
    /// Declared, not defined.
    bool exportMultipleVTKFiles(
        const std::string& base_filename,
        const std::shared_ptr<Mesh>& mesh,
        const std::vector<double>& illumination_values,
        const std::vector<double>& times,
        const std::vector<std::string>& time_strings,
        int time_steps);

    /// Not implemented: prints an error and returns false. Load a triangulated mesh instead.
    bool importDEMData(
        const std::string& filename,
        bool createMesh = true,
        double radius = 0.0);
        
    /// Declared, not defined.
    bool createMeshFromDEM(
        const std::vector<double>& latitudes,
        const std::vector<double>& longitudes,
        const std::vector<double>& elevations,
        double radius = 0.0);

    /// Declared, not defined.
    std::array<double, 3> latLonElevToCartesian(double lat, double lon, double elev, double radius);
    /// Planetocentric latitude and east longitude [deg] of a point, longitude in [0, 360).
    std::pair<double, double> latLonFromCartesian(
        double x, double y, double z) const;
    /// Declared, not defined.
    std::vector<std::array<int, 3>> delaunayTriangulation(
        const std::vector<std::array<double, 2>>& points);
    /// Declared, not defined.
    bool isInCircumcircle(
        const std::array<double, 2>& point,
        const std::array<double, 2>& v1,
        const std::array<double, 2>& v2,
        const std::array<double, 2>& v3);

private:
    // Icosahedron subdivided resolution times, vertices scaled to the body radius
    void createIcosphereMesh(int resolution, Mesh& mesh);
    std::vector<double> vertex_elevations_;  // vertex elevations read with a topographic mesh
    // Index of the unit-sphere midpoint of edge (a, b), created once per edge
    int getMidpoint(int a, int b, 
                    std::vector<std::array<double, 3>>& vertices, 
                    std::map<std::pair<int, int>, int>& cache);
    // Planetocentric latitude and east longitude in [-180, 180] of every facet centroid [deg]
    void mapFacesToLatLon();
    // True if the mean facet latitude is >= 0. Printed only, not used for orientation.
    bool determineMeshHemisphere();
    
    void normalizeVector(std::array<double, 3>& vec);

    int resolution_;                // icosphere subdivision level
    double body_radius_km_ = 0.0;   // 0 = use constants::BODY_RADIUS [km]
    std::shared_ptr<Mesh> mesh_;
};

} // namespace ptm

#endif // MESH_UTILS_H