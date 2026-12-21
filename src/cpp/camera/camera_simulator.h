/**
 * @file camera_simulator.h
 * @brief Synthetic camera images of a body from PTM3D output.
 *
 * Rays from a pinhole camera are traced against the PTM3D mesh with Embree.
 * Each surface hit gets reflected sunlight from a photometric law, shadowed
 * by the PTM3D direct solar flux where that is saved, light reflected from the
 * primary body, and thermal radiance from the PTM3D surface temperature.
 */
#pragma once

#include "camera_model.h"
#include "photometric_model.h"
#include "ptm_output_reader.h"
#include "trajectory_reader.h"

#include <embree4/rtcore.h>
#include <string>
#include <vector>
#include <array>

namespace ptm {

/// Settings of one camera simulation, from the command line and an optional YAML file
struct CameraSimConfig {
    // Camera geometry and optics
    CameraConfig camera;

    // Photometry
    PhotometricModel::ReflectanceType reflectance_type = PhotometricModel::ReflectanceType::LOMMEL_SEELIGER;
    PhotometricModel::Params photometric_params;

    // Which radiance images are computed
    enum class RenderMode { REFLECTED, THERMAL, BOTH };
    RenderMode render_mode = RenderMode::REFLECTED;

    // PTM3D output directory (mesh.ply, time_steps.txt and per-frame fields)
    std::string ptm_output_dir;

    // Times of the frames to render, as UTC strings readable by str2et_c
    std::vector<std::string> render_times;

    // Spacecraft trajectory. When set, it replaces camera.position.
    std::string trajectory_file;
    std::string trajectory_format = "spk";  // "spk", "horizons", "propman"
    std::string trajectory_spacecraft = "-1024";  // NAIF ID or name, for "spk"
    std::string trajectory_epoch_utc;  // Epoch of the PROP_MAN elapsed times

    // SPICE
    std::string kernels_path;
    std::string meta_kernel;
    std::string target_body = "MOON";
    std::string target_frame = "IAU_MOON";

    // Albedo per facet, binary: uint64 count then count doubles
    std::string albedo_map_file;

    // Bodies drawn in pixels that miss the mesh
    bool render_sun = false;
    bool render_primary = false;   // The planet a moon orbits

    // Primary body. Empty primary_body selects the planet of the target's NAIF
    // system (Earth for the Moon, Jupiter for Europa). Planets and small bodies
    // have none.
    std::string primary_body;
    double primary_radius_km = 0;   // 0: equatorial radius from SPICE (bodvrd_c)
    double primary_bond_albedo = -1; // < 0: from the table in lookupBondAlbedo()

    // Rays per pixel are supersample^2, on a uniform grid inside the pixel, and
    // averaged. This integrates the radiance over the pixel and removes the
    // flicker of facets smaller than a pixel in animations. 1 casts one ray
    // through the pixel center.
    int supersample = 2;

    // Interpolate the normal and albedo across each triangle from vertex values,
    // with the barycentric coordinates of the hit (Phong shading), instead of
    // using the facet values. This removes the brightness steps at facet edges.
    bool smooth_shading = true;

    // Camera YAML file. Its values are applied before the command-line options,
    // which override them.
    std::string camera_yaml_file;

    // SPICE instrument kernel (IK) and C-kernel (CK), loaded with furnsh_c. With
    // SPICE_CK pointing they give the field of view and the orientation at each frame.
    std::string ik_kernel;
    std::string ck_kernel;

    // Output
    std::string output_dir = "camera_output";
    bool output_fits = true;
    bool output_png = false;  // Writes a PGM file
};

/// Values of one image pixel, averaged over its sub-pixel rays
struct PixelData {
    // Reflected radiance including light from the primary body, or in a pixel
    // with no surface sample the radiance of the Sun or primary [W m^-2 sr^-1]
    float radiance = 0.0f;
    float thermal_radiance = 0.0f;  // Thermal spectral radiance [W m^-2 sr^-1 um^-1]
    int32_t face_index = -1;        // First facet hit, or -1 sky, -2 Sun, -3 primary body
    float incidence_angle = 0.0f;  // [deg]
    float emission_angle = 0.0f;   // [deg]
    float phase_angle = 0.0f;      // [deg]
    float temperature = 0.0f;      // [K]
    float distance_km = 0.0f;      // Camera to surface [km]
    float latitude = 0.0f;         // Facet center [deg]
    float longitude = 0.0f;        // Facet center [deg]
};

/// Renders frames of a body from PTM3D output with an Embree ray caster
class CameraSimulator {
public:
    CameraSimulator();
    ~CameraSimulator();

    /**
     * @brief Load kernels, PTM3D output, the mesh scene, trajectory and albedo map.
     * @param config  Simulation settings, copied into the object
     * @return False if SPICE, the PTM3D output, the Embree scene or the trajectory fails.
     *         A missing albedo map gives a warning and a uniform albedo.
     */
    bool initialize(const CameraSimConfig& config);

    /**
     * @brief Render one frame.
     *
     * PTM3D fields are interpolated linearly in time to the frame. Pixels are in
     * row-major order (index py nx + px), with row 0 at the top of the image.
     *
     * @param utc_time  Frame time as a UTC string
     * @return One PixelData per pixel, or empty if the time cannot be converted.
     */
    std::vector<PixelData> renderFrame(const std::string& utc_time);

    /// Render every time in render_times to output_dir/frame_NNNN.fits (and .pgm)
    void renderAllFrames();

    /**
     * @brief Write a FITS file with one image per PixelData field.
     *
     * The primary HDU holds RADIANCE and the camera keywords. Extensions hold
     * THERMAL, FACE_IDX, INC_ANG, EMI_ANG, PHA_ANG, TEMP_K, DIST_KM, LATITUDE and
     * LONGITUDE. Rows are written in pixel order, so FITS row 1 is the top image row.
     * A longitude-latitude WCS is added when the principal point and four
     * neighbors at the stencil distance all hit the surface.
     *
     * @param filename  Output path, overwritten if present
     * @param pixels    Pixel values from renderFrame(), row-major
     * @param nx, ny    Image width and height [pixels]
     * @param utc_time  Frame time, written to the header
     * @param et        Ephemeris time of the frame [s past J2000 TDB]
     * @return False on a CFITSIO error.
     */
    bool writeFITS(const std::string& filename, const std::vector<PixelData>& pixels,
                   int nx, int ny, const std::string& utc_time, double et) const;

    /// Write the radiance as an 8-bit PGM image, scaled to its maximum, gamma 2.2
    bool writePNG(const std::string& filename, const std::vector<PixelData>& pixels,
                  int nx, int ny) const;

private:
    CameraSimConfig config_;
    CameraModel camera_;
    PhotometricModel photometry_;
    PTMOutputReader output_reader_;
    TrajectoryReader trajectory_;

    // Embree. Vertices are stored in float relative to scene_origin_offset_,
    // the center of the mesh bounding box, to keep precision.
    RTCDevice embree_device_ = nullptr;
    RTCScene embree_scene_ = nullptr;
    std::array<double, 3> scene_origin_offset_{0.0, 0.0, 0.0};

    bool spice_initialized_ = false;

    // Primary body, set by resolvePrimaryBody()
    std::string primary_body_name_;
    double primary_radius_km_ = 0;
    double primary_bond_albedo_ = 0;

    /// Build the Embree scene from the PTM3D mesh and set km_to_mesh_
    bool initializeEmbree();
    void cleanupEmbree();
    /// Load the meta-kernel, IK, CK and the standard kernels under kernels_path
    bool initializeSPICE();
    /// Set the primary body's name, radius and Bond albedo (none for a planet)
    void resolvePrimaryBody();
    /// Bond albedo of a planet from the NASA planetary fact sheets, 0.12 for other bodies.
    /// Earth's 0.306 is an earlier value of its sheet, which now gives 0.294.
    static double lookupBondAlbedo(const std::string& body);

    /**
     * @brief Orientation from SPICE for SPICE_CK pointing, nothing otherwise.
     *
     * Call after camera_.configure() for the frame, since it overwrites the
     * orientation and field of view that configure() set.
     *
     * @param et  Ephemeris time [s past J2000 TDB]
     * @return False if the SPICE lookup fails.
     */
    bool updateOrientation(double et);

    // Position relative to the target body center in target_frame [km],
    // corrected for light time and stellar aberration (LT+S). (0, 0, 0) on error.
    std::array<double, 3> getSunPosition(double et) const;
    std::array<double, 3> getBodyPosition(const std::string& body, double et) const;

    // Ephemeris time [s past J2000 TDB] of a UTC string, or 0 on error
    double utcToET(const std::string& utc) const;

    /// A sphere drawn in sky pixels: the Sun or the primary body
    struct CelestialBodyParams {
        std::array<double, 3> pos_km;  // Center, body-fixed [km]
        double radius_km;              // [km]
        double albedo;                 // Bond albedo, used as a Lambert albedo
        bool is_emitter;               // True for the Sun, false for a reflecting body
    };

    /**
     * @brief Radiance of a sphere along a ray, or 0 if the ray misses it.
     *
     * The Sun has the uniform radiance 2.01e7 W m^-2 sr^-1. A reflecting body is
     * a Lambert sphere, L = (A/pi) cos(i) F.
     *
     * @param cam_pos_km         Camera position [km]
     * @param ray_dir            Unit ray direction
     * @param body               The sphere
     * @param sun_dir_from_body  Unit vector from the sphere's center to the Sun
     * @param solar_flux_at_body Solar irradiance at the sphere, F [W m^-2]
     * @return Radiance [W m^-2 sr^-1].
     */
    static double renderCelestialBody(const std::array<double, 3>& cam_pos_km,
                                       const std::array<double, 3>& ray_dir,
                                       const CelestialBodyParams& body,
                                       const std::array<double, 3>& sun_dir_from_body,
                                       double solar_flux_at_body);

    // Mesh units per km: 1000 for a mesh in meters, 1 for a mesh in km. Set by
    // initializeEmbree() from the mean vertex distance to the origin (meters
    // above 10,000).
    double km_to_mesh_ = 1000.0;

    // Albedo per facet, empty for a uniform albedo
    std::vector<double> face_albedos_;
    /// Read face_albedos_ from a file of a uint64 count and count doubles
    bool loadAlbedoMap(const std::string& filepath);

    // Vertex normals and albedos for smooth shading, the area-weighted means of
    // the facets around each vertex. Set at initialization when smooth_shading is on.
    std::vector<std::array<double, 3>> vertex_normals_;   // Unit vectors
    std::vector<double>                vertex_albedos_;
    bool smooth_attrs_ready_ = false;
    /// Fill vertex_normals_ and vertex_albedos_
    void computeSmoothShadingAttributes();
};

} // namespace ptm
