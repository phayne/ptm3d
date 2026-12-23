/**
 * @file camera_simulator.cpp
 * @brief Ray-traced camera frames of a PTM3D body: setup, radiance per pixel and FITS output.
 */
#include "camera_simulator.h"
#include "../illumination/embree_isa_report.h"  // one-time Embree ISA banner

#include <iostream>
#include <fstream>
#include <filesystem>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <sstream>
#include <unordered_map>

// SPICE
extern "C" {
#include "SpiceUsr.h"
}

// CFITSIO
#include <fitsio.h>

// Embree
#include <embree4/rtcore.h>
#include <embree4/rtcore_ray.h>

namespace fs = std::filesystem;

namespace ptm {

CameraSimulator::CameraSimulator() = default;

CameraSimulator::~CameraSimulator() {
    cleanupEmbree();
}

// Initialization

bool CameraSimulator::initialize(const CameraSimConfig& config) {
    config_ = config;

    // Initialize SPICE
    if (!initializeSPICE()) {
        std::cerr << "[CameraSimulator] SPICE initialization failed" << std::endl;
        return false;
    }

    // Primary body (the planet of a moon) from SPICE
    resolvePrimaryBody();

    // Load PTM3D output
    if (!config_.ptm_output_dir.empty()) {
        if (!output_reader_.loadFromDirectory(config_.ptm_output_dir)) {
            std::cerr << "[CameraSimulator] Failed to load PTM output from "
                      << config_.ptm_output_dir << std::endl;
            return false;
        }
    } else {
        std::cerr << "[CameraSimulator] No PTM output directory specified" << std::endl;
        return false;
    }

    // Initialize Embree scene from mesh
    if (!initializeEmbree()) {
        std::cerr << "[CameraSimulator] Embree initialization failed" << std::endl;
        return false;
    }

    // Initialize photometric model
    photometry_ = PhotometricModel(config_.reflectance_type, config_.photometric_params);
    std::cout << "[CameraSimulator] Photometric model: "
              << PhotometricModel::reflectanceTypeName(config_.reflectance_type) << std::endl;

    // Trajectory. An unrecognized trajectory_format loads nothing, and the
    // camera stays at camera.position.
    if (!config_.trajectory_file.empty()) {
        if (config_.trajectory_format == "spk") {
            if (!trajectory_.loadSPK(config_.trajectory_file,
                                     config_.trajectory_spacecraft,
                                     config_.target_body,
                                     config_.target_frame)) {
                std::cerr << "[CameraSimulator] Failed to load SPK trajectory" << std::endl;
                return false;
            }
        } else if (config_.trajectory_format == "horizons") {
            if (!trajectory_.loadHORIZONS(config_.trajectory_file,
                                          config_.target_body,
                                          config_.target_frame)) {
                return false;
            }
        } else if (config_.trajectory_format == "propman") {
            if (!trajectory_.loadPropMan(config_.trajectory_file,
                                         config_.target_body,
                                         config_.target_frame,
                                         config_.trajectory_epoch_utc)) {
                return false;
            }
        }
    }

    // Load albedo map if specified
    if (!config_.albedo_map_file.empty()) {
        if (!loadAlbedoMap(config_.albedo_map_file)) {
            std::cerr << "[CameraSimulator] Warning: failed to load albedo map, using uniform albedo" << std::endl;
        }
    }

    // Vertex normals and albedos for smooth shading. Needs the mesh and the
    // albedo map loaded above.
    if (config_.smooth_shading) {
        computeSmoothShadingAttributes();
    }

    // Create output directory
    fs::create_directories(config_.output_dir);

    return true;
}

bool CameraSimulator::loadAlbedoMap(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[CameraSimulator] Cannot open albedo map: " << filepath << std::endl;
        return false;
    }

    uint64_t count = 0;
    file.read(reinterpret_cast<char*>(&count), sizeof(uint64_t));
    if (!file.good() || count == 0 || count > 100000000) {
        std::cerr << "[CameraSimulator] Invalid albedo map count: " << count << std::endl;
        return false;
    }

    face_albedos_.resize(count);
    file.read(reinterpret_cast<char*>(face_albedos_.data()), count * sizeof(double));
    if (!file.good()) {
        std::cerr << "[CameraSimulator] Error reading albedo map data" << std::endl;
        face_albedos_.clear();
        return false;
    }

    // Summary for the log
    double min_a = *std::min_element(face_albedos_.begin(), face_albedos_.end());
    double max_a = *std::max_element(face_albedos_.begin(), face_albedos_.end());
    double sum_a = 0.0;
    for (double a : face_albedos_) sum_a += a;
    double mean_a = sum_a / count;

    std::cout << "[CameraSimulator] Loaded albedo map: " << count << " faces, range ["
              << std::fixed << std::setprecision(4) << min_a << ", " << max_a
              << "], mean " << mean_a << std::endl;

    return true;
}

void CameraSimulator::computeSmoothShadingAttributes() {
    auto mesh = output_reader_.getMesh();
    if (!mesh) return;
    const size_t nv = mesh->vertices.size();
    const size_t nf = mesh->faces.size();

    vertex_normals_.assign(nv, std::array<double, 3>{0.0, 0.0, 0.0});
    std::vector<double> w_normal(nv, 0.0);

    const bool has_albedo = (!face_albedos_.empty() && face_albedos_.size() == nf);

    // Uniform albedo for the vertices when there is no albedo map. The render
    // passes it to reflectedRadiance(..., face_albedo), which scales by
    // face_albedo / A_ref. For the Hapke law A_ref = hapke_w, so hapke_w is used
    // and the scale is 1. The other laws use params.albedo, which for
    // Lommel-Seeliger gives the scale albedo / ls_w (0.48 with the defaults), a
    // factor that the flat-shaded path does not apply. A negative value is
    // replaced by 0.051.
    double uniform_albedo = config_.photometric_params.albedo;
    if (config_.reflectance_type == PhotometricModel::ReflectanceType::HAPKE) {
        uniform_albedo = config_.photometric_params.hapke_w;
    }
    if (uniform_albedo < 0.0) uniform_albedo = 0.051;

    // With a map, vertex albedos are area-weighted means of the map below.
    // Without one, every vertex gets the uniform albedo.
    std::vector<double> w_albedo;
    if (has_albedo) {
        vertex_albedos_.assign(nv, 0.0);
        w_albedo.assign(nv, 0.0);
    } else {
        vertex_albedos_.assign(nv, uniform_albedo);
    }

    // Add each facet's normal and albedo, weighted by its area, to its three
    // vertices. Serial, since facets share vertex accumulators.
    for (size_t f = 0; f < nf; ++f) {
        const auto& tri = mesh->faces[f];
        const int v0 = tri[0], v1 = tri[1], v2 = tri[2];
        const auto& p0 = mesh->vertices[v0];
        const auto& p1 = mesh->vertices[v1];
        const auto& p2 = mesh->vertices[v2];
        const std::array<double, 3> e1 = {p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]};
        const std::array<double, 3> e2 = {p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2]};
        const std::array<double, 3> cr = vec::cross(e1, e2);
        const double area = 0.5 * vec::length(cr);
        if (area <= 0.0) continue;

        const auto& fn = mesh->face_normals[f];
        for (int k = 0; k < 3; ++k) {
            const int vi = tri[k];
            vertex_normals_[vi][0] += fn[0] * area;
            vertex_normals_[vi][1] += fn[1] * area;
            vertex_normals_[vi][2] += fn[2] * area;
            w_normal[vi] += area;

            if (has_albedo) {
                vertex_albedos_[vi] += face_albedos_[f] * area;
                w_albedo[vi] += area;
            }
        }
    }

    // Normalize the sums
    size_t n_normal = 0, n_albedo = 0;
    for (size_t v = 0; v < nv; ++v) {
        if (w_normal[v] > 0.0) {
            vertex_normals_[v] = vec::normalize(vertex_normals_[v]);
            ++n_normal;
        }
        if (has_albedo) {
            if (w_albedo[v] > 0.0) {
                vertex_albedos_[v] /= w_albedo[v];
                ++n_albedo;
            }
        } else {
            // Every vertex holds the uniform albedo
            ++n_albedo;
        }
    }

    smooth_attrs_ready_ = true;
    std::cout << "[CameraSimulator] Smooth-shading attributes: "
              << n_normal << " vertex normals, "
              << n_albedo << " vertex albedos populated" << std::endl;
}

bool CameraSimulator::initializeSPICE() {
    if (spice_initialized_) return true;

    // SPICE errors return to the caller, which checks failed_c(), instead of aborting
    erract_c("SET", 0, const_cast<char*>("RETURN"));
    errprt_c("SET", 0, const_cast<char*>("NONE"));

    // Load one kernel. A missing file or a SPICE error prints a message and returns false.
    auto loadKernel = [](const std::string& path, const char* label) -> bool {
        if (!fs::exists(path)) {
            std::cerr << "[CameraSimulator] " << label << " not found: " << path << std::endl;
            return false;
        }
        furnsh_c(path.c_str());
        if (failed_c()) {
            char msg[1024];
            getmsg_c("LONG", sizeof(msg), msg);
            std::cerr << "[CameraSimulator] Error loading " << label << ": " << msg << std::endl;
            reset_c();
            return false;
        }
        return true;
    };

    // Meta-kernel. An error is reported and the kernels below are still tried.
    if (!config_.meta_kernel.empty()) {
        furnsh_c(config_.meta_kernel.c_str());
        if (failed_c()) {
            char msg[1024];
            getmsg_c("LONG", sizeof(msg), msg);
            std::cerr << "[CameraSimulator] Warning: meta-kernel not fully loaded. Kernels it "
                         "loaded before the error stay loaded. Continuing with those, the IK and "
                         "CK, if given, and the standard kernels in the kernel directory. SPICE "
                         "lookups that need any other kernel fail. SPICE message: " << msg << std::endl;
            reset_c();
        }
    }

    // Instrument kernel (field of view, boresight, frame) and C-kernel
    // (attitude) for SPICE_CK pointing. A failure is reported, not fatal.
    if (!config_.ik_kernel.empty()) {
        loadKernel(config_.ik_kernel, "Instrument Kernel (IK)");
    }
    if (!config_.ck_kernel.empty()) {
        loadKernel(config_.ck_kernel, "C-Kernel (CK)");
    }

    // Standard kernels from kernels_path, each only if present: leapseconds,
    // PCK, the first of de440s/de440/de442, GM constants and Jupiter system SPKs
    if (!config_.kernels_path.empty()) {
        loadKernel(config_.kernels_path + "/lsk/naif0012.tls", "Leapseconds");
        loadKernel(config_.kernels_path + "/pck/pck00011.tpc", "PCK");

        for (const auto& spk_name : {"de440s.bsp", "de440.bsp", "de442.bsp"}) {
            std::string spk_path = config_.kernels_path + "/spk/" + spk_name;
            if (fs::exists(spk_path)) {
                loadKernel(spk_path, spk_name);
                break;
            }
        }

        std::string gm = config_.kernels_path + "/pck/gm_de431.tpc";
        if (fs::exists(gm)) {
            loadKernel(gm, "GM constants");
        }

        for (const auto& jup_spk : {"jup365.bsp", "jup363.bsp", "jup346.bsp", "jup344.bsp"}) {
            std::string path = config_.kernels_path + "/spk/" + jup_spk;
            if (fs::exists(path)) {
                loadKernel(path, jup_spk);
            }
        }
    }

    spice_initialized_ = true;
    std::cout << "[CameraSimulator] SPICE initialized" << std::endl;
    return true;
}

double CameraSimulator::lookupBondAlbedo(const std::string& body) {
    static const std::unordered_map<std::string, double> table = {
        {"EARTH", 0.306}, {"JUPITER", 0.343}, {"SATURN", 0.342},
        {"MARS", 0.250}, {"VENUS", 0.770}, {"NEPTUNE", 0.290},
        {"URANUS", 0.300},
    };
    auto it = table.find(body);
    return (it != table.end()) ? it->second : 0.12;
}

void CameraSimulator::resolvePrimaryBody() {
    // A configured primary body takes precedence
    if (!config_.primary_body.empty()) {
        primary_body_name_ = config_.primary_body;
    } else {
        // A satellite with NAIF ID N01-N98 orbits the planet N99
        // (301 Moon -> 399 Earth). For an asteroid or comet the derived ID
        // normally has no name, so no primary is set.
        SpiceInt target_id = 0;
        SpiceBoolean found = SPICEFALSE;
        bodn2c_c(config_.target_body.c_str(), &target_id, &found);
        if (failed_c()) { reset_c(); found = SPICEFALSE; }

        if (found && target_id > 100 && (target_id % 100) != 99) {
            SpiceInt primary_id = (target_id / 100) * 100 + 99;
            char name[64];
            SpiceBoolean found2 = SPICEFALSE;
            bodc2n_c(primary_id, sizeof(name), name, &found2);
            if (failed_c()) { reset_c(); found2 = SPICEFALSE; }
            if (found2) primary_body_name_ = name;
        }
        // Planets (ID ending in 99) and IDs below 100 have no primary
    }

    if (primary_body_name_.empty()) {
        std::cout << "[CameraSimulator] No primary body for target "
                  << config_.target_body << std::endl;
        return;
    }

    // Equatorial radius from SPICE unless primary_radius_km is set
    if (config_.primary_radius_km > 0) {
        primary_radius_km_ = config_.primary_radius_km;
    } else {
        SpiceInt n = 0;
        SpiceDouble radii[3];
        bodvrd_c(primary_body_name_.c_str(), "RADII", 3, &n, radii);
        if (!failed_c() && n >= 1) {
            primary_radius_km_ = radii[0];
        } else {
            reset_c();
            primary_radius_km_ = 6371.0;  // Earth's mean radius [km], with a warning
            std::cerr << "[CameraSimulator] Could not query radius for "
                      << primary_body_name_ << "; using fallback" << std::endl;
        }
    }

    // Bond albedo, from the configuration or the table
    if (config_.primary_bond_albedo >= 0) {
        primary_bond_albedo_ = config_.primary_bond_albedo;
    } else {
        primary_bond_albedo_ = lookupBondAlbedo(primary_body_name_);
    }

    std::cout << "[CameraSimulator] Primary body: " << primary_body_name_
              << " (radius " << std::fixed << std::setprecision(0)
              << primary_radius_km_ << " km, albedo "
              << std::setprecision(3) << primary_bond_albedo_ << ")"
              << std::endl;
}

bool CameraSimulator::updateOrientation(double et) {
    // LOOK_AT, QUATERNION and ROTATION_MATRIX are set by camera_.configure()
    if (config_.camera.pointing != CameraConfig::Pointing::SPICE_CK) {
        return true;
    }

    // Axes and field of view from the IK and CK at et. Position, principal
    // point and distortion stay as camera_.configure() set them.
    return camera_.configureFromSPICE(config_.camera, et,
                                       config_.target_body, config_.target_frame);
}

bool CameraSimulator::initializeEmbree() {
    auto mesh = output_reader_.getMesh();
    if (!mesh || mesh->vertices.empty()) {
        std::cerr << "[CameraSimulator] No mesh loaded" << std::endl;
        return false;
    }

    embree_device_ = rtcNewDevice(nullptr);
    if (!embree_device_) {
        std::cerr << "[CameraSimulator] Failed to create Embree device" << std::endl;
        return false;
    }
    ptm::reportEmbreeIsaOnce(embree_device_);

    embree_scene_ = rtcNewScene(embree_device_);
    RTCGeometry geom = rtcNewGeometry(embree_device_, RTC_GEOMETRY_TYPE_TRIANGLE);

    // Vertices are shifted by the bounding-box center before conversion to
    // float, so their precision is set by the mesh size, not its distance from
    // the body center
    {
        double min_x = std::numeric_limits<double>::max(), max_x = std::numeric_limits<double>::lowest();
        double min_y = min_x, max_y = max_x;
        double min_z = min_x, max_z = max_x;
        for (const auto& v : mesh->vertices) {
            if (v[0] < min_x) min_x = v[0]; if (v[0] > max_x) max_x = v[0];
            if (v[1] < min_y) min_y = v[1]; if (v[1] > max_y) max_y = v[1];
            if (v[2] < min_z) min_z = v[2]; if (v[2] > max_z) max_z = v[2];
        }
        scene_origin_offset_ = { 0.5*(min_x+max_x), 0.5*(min_y+max_y), 0.5*(min_z+max_z) };
    }

    float* vertices = (float*)rtcSetNewGeometryBuffer(
        geom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3,
        3 * sizeof(float), mesh->vertices.size());

    for (size_t i = 0; i < mesh->vertices.size(); ++i) {
        vertices[3*i + 0] = static_cast<float>(mesh->vertices[i][0] - scene_origin_offset_[0]);
        vertices[3*i + 1] = static_cast<float>(mesh->vertices[i][1] - scene_origin_offset_[1]);
        vertices[3*i + 2] = static_cast<float>(mesh->vertices[i][2] - scene_origin_offset_[2]);
    }

    unsigned* triangles = (unsigned*)rtcSetNewGeometryBuffer(
        geom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
        3 * sizeof(unsigned), mesh->faces.size());

    for (size_t i = 0; i < mesh->faces.size(); ++i) {
        triangles[3*i + 0] = static_cast<unsigned>(mesh->faces[i][0]);
        triangles[3*i + 1] = static_cast<unsigned>(mesh->faces[i][1]);
        triangles[3*i + 2] = static_cast<unsigned>(mesh->faces[i][2]);
    }

    rtcCommitGeometry(geom);
    rtcAttachGeometry(embree_scene_, geom);
    rtcReleaseGeometry(geom);
    rtcCommitScene(embree_scene_);

    // Mesh units from the mean vertex distance to the origin: meters above
    // 10,000, km otherwise. A body under 10 km in radius meshed in meters is
    // therefore taken as km.
    {
        double sum_r = 0.0;
        for (const auto& v : mesh->vertices) {
            sum_r += std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        }
        double avg_r = sum_r / mesh->vertices.size();
        if (avg_r > 10000.0) {
            km_to_mesh_ = 1000.0;  // mesh in meters
            std::cout << "[CameraSimulator] Mesh scale: meters (avg radius = "
                      << std::fixed << std::setprecision(0) << avg_r << " m)" << std::endl;
        } else {
            km_to_mesh_ = 1.0;  // mesh in km
            std::cout << "[CameraSimulator] Mesh scale: km (avg radius = "
                      << std::fixed << std::setprecision(1) << avg_r << " km)" << std::endl;
        }
    }

    std::cout << "[CameraSimulator] Embree scene: " << mesh->vertices.size()
              << " vertices, " << mesh->faces.size() << " faces" << std::endl;
    return true;
}

void CameraSimulator::cleanupEmbree() {
    if (embree_scene_) { rtcReleaseScene(embree_scene_); embree_scene_ = nullptr; }
    if (embree_device_) { rtcReleaseDevice(embree_device_); embree_device_ = nullptr; }
}

double CameraSimulator::utcToET(const std::string& utc) const {
    SpiceDouble et;
    str2et_c(utc.c_str(), &et);
    if (failed_c()) {
        char msg[1024];
        getmsg_c("LONG", sizeof(msg), msg);
        std::cerr << "[CameraSimulator] str2et_c error for '" << utc << "': " << msg << std::endl;
        reset_c();
        return 0.0;
    }
    return et;
}

std::array<double, 3> CameraSimulator::getSunPosition(double et) const {
    SpiceDouble pos[3];
    SpiceDouble lt;
    spkpos_c("SUN", et, config_.target_frame.c_str(), "LT+S",
             config_.target_body.c_str(), pos, &lt);

    if (failed_c()) {
        char msg[1024];
        getmsg_c("LONG", sizeof(msg), msg);
        std::cerr << "[CameraSimulator] getSunPosition error: " << msg << std::endl;
        reset_c();
        return {0, 0, 0};
    }

    return {pos[0], pos[1], pos[2]};
}

std::array<double, 3> CameraSimulator::getBodyPosition(const std::string& body, double et) const {
    SpiceDouble pos[3];
    SpiceDouble lt;
    spkpos_c(body.c_str(), et, config_.target_frame.c_str(), "LT+S",
             config_.target_body.c_str(), pos, &lt);

    if (failed_c()) {
        char msg[1024];
        getmsg_c("LONG", sizeof(msg), msg);
        std::cerr << "[CameraSimulator] getBodyPosition(" << body << ") error: " << msg << std::endl;
        reset_c();
        return {0, 0, 0};
    }

    return {pos[0], pos[1], pos[2]};
}

double CameraSimulator::renderCelestialBody(
    const std::array<double, 3>& cam_pos_km,
    const std::array<double, 3>& ray_dir,
    const CelestialBodyParams& body,
    const std::array<double, 3>& sun_dir_from_body,
    double solar_flux_at_body)
{
    auto to_body = vec::sub(body.pos_km, cam_pos_km);
    double dist = vec::length(to_body);
    if (dist <= body.radius_km) return 0.0;  // inside the body

    auto to_body_dir = vec::normalize(to_body);

    // Miss if the angle between the ray and the body center exceeds the
    // angular radius asin(R/d)
    double cos_ang = vec::dot(ray_dir, to_body_dir);
    double sin_ang_body = body.radius_km / dist;
    double cos_ang_body = std::sqrt(1.0 - sin_ang_body * sin_ang_body);

    if (cos_ang < cos_ang_body) return 0.0;  // ray misses the body

    // Near intersection of the ray cam + t dir with the sphere:
    // t^2 + 2 b t + c = 0, b = (cam - center) . dir, c = |cam - center|^2 - R^2
    auto oc = vec::sub(cam_pos_km, body.pos_km);
    double b = vec::dot(oc, ray_dir);
    double c = vec::dot(oc, oc) - body.radius_km * body.radius_km;
    double discriminant = b * b - c;
    if (discriminant < 0.0) return 0.0;

    double t = -b - std::sqrt(discriminant);
    if (t < 0.0) return 0.0;

    auto hit = vec::add(cam_pos_km, vec::scale(ray_dir, t));
    // Outward normal at the hit point
    auto normal = vec::normalize(vec::sub(hit, body.pos_km));

    if (body.is_emitter) {
        // Uniform disk of bolometric radiance L = S / Omega, with S = 1361 W m^-2
        // at 1 AU and Omega = pi (R_sun / 1 AU)^2 the solid angle of the Sun:
        // L = 1361 / (pi (6.96e5 / 1.496e8)^2) = 2.01e7 W m^-2 sr^-1
        constexpr double SUN_SURFACE_RADIANCE = 2.01e7;  // [W m^-2 sr^-1]
        return SUN_SURFACE_RADIANCE;
    } else {
        // Lambert sphere, L = (A/pi) cos(i) F, dark on the night side
        double cos_i = vec::dot(normal, sun_dir_from_body);
        if (cos_i <= 0.0) return 0.0;

        return (body.albedo / M_PI) * cos_i * solar_flux_at_body;
    }
}

// Rendering

std::vector<PixelData> CameraSimulator::renderFrame(const std::string& utc_time) {
    double et = utcToET(utc_time);
    if (et == 0.0) return {};

    auto mesh = output_reader_.getMesh();
    if (!mesh) return {};

    // Camera position [km], from the trajectory if one is loaded
    std::array<double, 3> cam_pos_km;
    if (trajectory_.isLoaded() || trajectory_.usesSPICE()) {
        cam_pos_km = trajectory_.getPosition(et);
    } else {
        cam_pos_km = config_.camera.position;
    }

    // The camera model works in mesh units. With use_latlon, configure()
    // ignores this position and places the camera at latlonaltToXYZ(lat, lon,
    // altitude_km, 0), since no body radius is passed below.
    CameraConfig cam_config = config_.camera;
    cam_config.position = {
        cam_pos_km[0] * km_to_mesh_,
        cam_pos_km[1] * km_to_mesh_,
        cam_pos_km[2] * km_to_mesh_
    };

    // Look-at point [km] for this frame. The body radius is the distance of
    // the first mesh vertex from the origin.
    std::array<double, 3> look_at_km = config_.camera.look_at;
    const double body_r_km = (km_to_mesh_ > 1.0)
        ? vec::length(mesh->vertices[0]) / km_to_mesh_   // mesh in meters
        : vec::length(mesh->vertices[0]);                 // mesh in km

    switch (config_.camera.look_at_mode) {
        case CameraConfig::LookAtMode::LATLON: {
            look_at_km = CameraModel::latlonaltToXYZ(
                config_.camera.look_at_lat_deg,
                config_.camera.look_at_lon_deg,
                0.0, body_r_km);
            break;
        }
        case CameraConfig::LookAtMode::LIMB_SUN:
        case CameraConfig::LookAtMode::LIMB_PRIMARY: {
            // Point on the visible limb nearest the Sun or the primary body
            std::array<double, 3> target_pos_km;
            if (config_.camera.look_at_mode == CameraConfig::LookAtMode::LIMB_SUN) {
                target_pos_km = getSunPosition(et);
            } else {
                target_pos_km = getBodyPosition(primary_body_name_, et);
            }
            const double dist_km = vec::length(cam_pos_km);
            if (dist_km > body_r_km) {
                // Direction from the spacecraft to the Sun or primary
                auto target_from_sc = vec::sub(target_pos_km, cam_pos_km);
                auto target_dir = vec::normalize(target_from_sc);
                // Direction from the spacecraft to the body center
                auto moon_dir = vec::normalize(vec::scale(cam_pos_km, -1.0));
                // Component of the target direction perpendicular to the line
                // of sight to the body center
                double proj = vec::dot(target_dir, moon_dir);
                auto perp = vec::sub(target_dir, vec::scale(moon_dir, proj));
                double perp_len = vec::length(perp);
                if (perp_len > 1e-10) {
                    perp = vec::scale(perp, 1.0 / perp_len);
                } else {
                    // Target on the line of sight: any perpendicular will do
                    perp = {0.0, 0.0, 1.0};
                    if (std::abs(vec::dot(perp, moon_dir)) > 0.99)
                        perp = {0.0, 1.0, 0.0};
                    auto tmp = vec::cross(moon_dir, perp);
                    perp = vec::normalize(tmp);
                }
                // Angle at the body center between the spacecraft and a limb
                // point, cos(theta) = R/d
                double limb_angle = std::acos(body_r_km / dist_km);
                // Limb point on the side of the target
                auto sc_from_body = vec::normalize(cam_pos_km);
                auto limb_dir = vec::add(
                    vec::scale(sc_from_body, std::cos(limb_angle)),
                    vec::scale(perp, std::sin(limb_angle)));
                look_at_km = vec::scale(vec::normalize(limb_dir), body_r_km);
            }
            // With the camera inside the body, look_at stays as configured
            break;
        }
        default:  // FIXED
            break;
    }

    // Look-at to mesh units
    cam_config.look_at = {
        look_at_km[0] * km_to_mesh_,
        look_at_km[1] * km_to_mesh_,
        look_at_km[2] * km_to_mesh_
    };

    // Up direction for this frame, LOOK_AT pointing only. The north pole is
    // body-fixed +Z (IAU and SPICE convention).
    // VELOCITY_POLE: up = normalize(pole - (pole . v_hat) v_hat), the direction
    // perpendicular to the velocity that is closest to the pole.
    // BORESIGHT_POLE: up = normalize(pole - (pole . b_hat) b_hat), b_hat the
    // look direction, so north lies in the image plane and points up. With the
    // boresight within 5 deg of the pole axis (|pole . b_hat| > cos 5 deg),
    // body +X (or +Y) projected off the boresight is used instead.
    if (cam_config.pointing == CameraConfig::Pointing::LOOK_AT &&
        (config_.camera.up_mode == CameraConfig::UpMode::VELOCITY_POLE ||
         config_.camera.up_mode == CameraConfig::UpMode::BORESIGHT_POLE)) {
        const std::array<double, 3> pole = {0.0, 0.0, 1.0};  // body-fixed +Z = north

        if (config_.camera.up_mode == CameraConfig::UpMode::VELOCITY_POLE) {
            // Velocity in target_frame. For PROP_MAN files it is the inertial
            // velocity rotated into that frame (see TrajectoryReader::loadPropMan).
            std::array<double, 3> vel_km_s = trajectory_.getVelocity(et);
            double vlen = vec::length(vel_km_s);
            if (vlen > 1e-12) {
                auto v_hat = vec::scale(vel_km_s, 1.0 / vlen);
                double proj = vec::dot(pole, v_hat);
                auto up = vec::sub(pole, vec::scale(v_hat, proj));
                double ulen = vec::length(up);
                if (ulen > 1e-6) {
                    cam_config.up_vector = vec::scale(up, 1.0 / ulen);
                } else {
                    // Velocity along the pole: use +X (or +Y) projected off the velocity
                    const std::array<double, 3> alt = {1.0, 0.0, 0.0};
                    auto up_alt = vec::sub(alt, vec::scale(v_hat, vec::dot(alt, v_hat)));
                    if (vec::length(up_alt) < 1e-6) {
                        up_alt = vec::sub(std::array<double, 3>{0.0, 1.0, 0.0},
                                          vec::scale(v_hat, vec::dot(
                                              std::array<double, 3>{0.0, 1.0, 0.0}, v_hat)));
                    }
                    cam_config.up_vector = vec::normalize(up_alt);
                }
            }
            // With zero velocity (no trajectory) up_vector stays as configured
        } else {  // BORESIGHT_POLE
            // Look direction, from km positions
            auto b_hat = vec::normalize(vec::sub(look_at_km, cam_pos_km));
            double proj = vec::dot(pole, b_hat);
            // Near the pole the projection is ill-conditioned, so +X (or +Y)
            // projected off the boresight is used
            constexpr double COS_5_DEG = 0.99619469809174553;
            std::array<double, 3> up;
            if (std::abs(proj) > COS_5_DEG) {
                const std::array<double, 3> alt = {1.0, 0.0, 0.0};
                double aproj = vec::dot(alt, b_hat);
                up = vec::sub(alt, vec::scale(b_hat, aproj));
                if (vec::length(up) < 1e-6) {
                    const std::array<double, 3> alt2 = {0.0, 1.0, 0.0};
                    up = vec::sub(alt2, vec::scale(b_hat, vec::dot(alt2, b_hat)));
                }
            } else {
                up = vec::sub(pole, vec::scale(b_hat, proj));
                // up . pole = 1 - proj^2 >= 0, so this flip does not occur
                if (vec::dot(up, pole) < 0.0) up = vec::scale(up, -1.0);
            }
            double ulen = vec::length(up);
            if (ulen > 1e-6) {
                cam_config.up_vector = vec::scale(up, 1.0 / ulen);
            }
            // configure() builds right = forward x up, so north is up and the
            // image is not mirrored
        }
    }

    camera_.configure(cam_config);
    // SPICE_CK: axes and field of view from the IK and CK for this frame. On
    // failure the axes from configure() are kept (rotation_matrix or the identity).
    if (cam_config.pointing == CameraConfig::Pointing::SPICE_CK) {
        if (!updateOrientation(et)) {
            std::cerr << "[CameraSimulator] SPICE-CK orientation lookup failed at "
                      << utc_time << " — falling back to look-at" << std::endl;
        }
    }
    auto cam_pos = camera_.position();  // Mesh units

    // Sun position relative to the body center [km]
    auto sun_pos_km = getSunPosition(et);
    double sun_dist_km = vec::length(sun_pos_km);
    auto sun_dir = vec::normalize(sun_pos_km);

    // Solar flux at the body, 1361 W m^-2 at 1 AU (Kopp and Lean, 2011) scaled by 1/r^2
    constexpr double SOLAR_CONSTANT = 1361.0;  // [W m^-2]
    constexpr double KM_PER_AU = 1.495978707e8;
    double sun_dist_au = sun_dist_km / KM_PER_AU;
    double solar_flux = SOLAR_CONSTANT / (sun_dist_au * sun_dist_au);

    // Sun and primary body for sky pixels
    constexpr double SUN_RADIUS_KM = 696000.0;

    CelestialBodyParams sun_body{}, primary_body{};
    bool have_sun_body = false, have_primary_body = false;
    std::array<double, 3> sun_dir_from_primary = {0, 0, 0};
    double solar_flux_at_primary = 0.0;

    if (config_.render_sun && sun_dist_km > 0.0) {
        sun_body.pos_km = sun_pos_km;
        sun_body.radius_km = SUN_RADIUS_KM;
        sun_body.is_emitter = true;
        have_sun_body = true;

        double sun_ang_deg = std::asin(SUN_RADIUS_KM / sun_dist_km) * 180.0 / M_PI;
        std::cout << "[CameraSimulator] Sun: distance " << std::fixed << std::setprecision(0)
                  << sun_dist_km << " km, angular diameter "
                  << std::setprecision(3) << 2.0 * sun_ang_deg << " deg" << std::endl;
    }

    if (config_.render_primary && !primary_body_name_.empty()) {
        auto prim_pos_km = getBodyPosition(primary_body_name_, et);
        double prim_dist_km = vec::length(prim_pos_km);
        if (prim_dist_km > 0.0) {
            primary_body.pos_km = prim_pos_km;
            primary_body.radius_km = primary_radius_km_;
            primary_body.albedo = primary_bond_albedo_;
            primary_body.is_emitter = false;
            have_primary_body = true;

            // Sun direction from the primary, for its lit hemisphere
            auto sun_from_prim = vec::sub(sun_pos_km, prim_pos_km);
            double sun_prim_dist = vec::length(sun_from_prim);
            sun_dir_from_primary = vec::normalize(sun_from_prim);

            double sun_prim_au = sun_prim_dist / KM_PER_AU;
            solar_flux_at_primary = SOLAR_CONSTANT / (sun_prim_au * sun_prim_au);

            // Phase angle of the primary seen from the camera, for the log
            auto cam_to_prim = vec::normalize(vec::sub(prim_pos_km, cam_pos_km));
            double prim_phase_cos = vec::dot(sun_dir_from_primary, vec::scale(cam_to_prim, -1.0));
            double prim_phase_deg = std::acos(std::max(-1.0, std::min(1.0, prim_phase_cos))) * 180.0 / M_PI;

            double prim_ang_deg = std::asin(primary_radius_km_ / prim_dist_km) * 180.0 / M_PI;
            std::cout << "[CameraSimulator] " << primary_body_name_
                      << ": distance " << std::fixed << std::setprecision(0)
                      << prim_dist_km << " km, angular diameter "
                      << std::setprecision(3) << 2.0 * prim_ang_deg << " deg, phase "
                      << std::setprecision(1) << prim_phase_deg << " deg" << std::endl;
        }
    }

    // Sunlight reflected by the primary onto each facet [W m^-2] (earthshine on
    // the Moon), from the PTM3D field primary_reflected
    std::vector<float> primary_reflected;
    if (output_reader_.hasPrimaryReflected()) {
        primary_reflected = output_reader_.getPrimaryReflectedAtET(et);
        if (!primary_reflected.empty()) {
            float max_es = *std::max_element(primary_reflected.begin(), primary_reflected.end());
            int n_nonzero = 0;
            for (float v : primary_reflected) if (v > 0.0f) n_nonzero++;
            std::cout << "[CameraSimulator] " << (primary_body_name_.empty() ? "Primary" : primary_body_name_)
                      << "-shine: " << n_nonzero << " illuminated faces, "
                      << "max " << std::setprecision(4) << max_es << " W/m^2" << std::endl;
        }
    }

    // Direct solar flux on each facet from PTM3D [W m^-2]. Where it is saved,
    // the shadows come from it (finite solar disk, terrain and body shadowing)
    // and the camera traces no shadow rays.
    std::vector<float> direct_solar;
    if (output_reader_.hasDirectSolar()) {
        direct_solar = output_reader_.getDirectSolarAtET(et);
        if (!direct_solar.empty()) {
            int n_lit = 0;
            for (float v : direct_solar) if (v > 0.0f) n_lit++;
            std::cout << "[CameraSimulator] PTM3D direct_solar: "
                      << n_lit << " / " << direct_solar.size()
                      << " faces illuminated" << std::endl;
        }
    }

    // Surface temperature for the thermal image
    std::vector<float> temperatures;
    if (config_.render_mode == CameraSimConfig::RenderMode::THERMAL ||
        config_.render_mode == CameraSimConfig::RenderMode::BOTH) {
        if (output_reader_.hasTemperature()) {
            temperatures = output_reader_.getTemperatureAtET(et);
        }
    }

    // N x N rays per pixel
    const int N = std::max(1, config_.supersample);
    const double inv_N = 1.0 / static_cast<double>(N);
    const double n_total_samples = static_cast<double>(N) * static_cast<double>(N);

    int nx = camera_.width();
    int ny = camera_.height();
    size_t n_pixels = static_cast<size_t>(nx) * ny;

    std::vector<PixelData> pixels(n_pixels);

    std::cout << "[CameraSimulator] Rendering " << nx << "x" << ny << " at " << utc_time
              << " (ET=" << std::fixed << std::setprecision(3) << et << ")";
    if (N > 1) {
        std::cout << " | supersample " << N << "x" << N << " = "
                  << (N * N) << " rays/pixel";
    }
    std::cout << std::endl;

    // Ray origin in the shifted scene frame, the same for every ray. Hits
    // nearer than max(1e-6 |origin|, 0.01) mesh units are skipped.
    const std::array<double, 3> cam_origin = camera_.position();
    const double cam_ox = cam_origin[0] - scene_origin_offset_[0];
    const double cam_oy = cam_origin[1] - scene_origin_offset_[1];
    const double cam_oz = cam_origin[2] - scene_origin_offset_[2];
    const double cam_r_local = std::sqrt(cam_ox*cam_ox + cam_oy*cam_oy + cam_oz*cam_oz);
    const float  ray_tnear = static_cast<float>(std::max(1e-6 * cam_r_local, 0.01));

    // Pixels in parallel, the N x N rays of a pixel in sequence
    #pragma omp parallel for schedule(dynamic, 64)
    for (size_t i = 0; i < n_pixels; ++i) {
        const int py = static_cast<int>(i / nx);
        const int px_idx = static_cast<int>(i % nx);

        // Sums over the rays of this pixel
        double sum_rad = 0.0;          // Reflected sunlight and light from the primary
        double sum_therm = 0.0;        // Thermal spectral radiance
        double sum_inc = 0.0;          // Incidence angle [deg]
        double sum_emi = 0.0;          // Emission angle [deg]
        double sum_pha = 0.0;          // Phase angle [deg]
        double sum_temp = 0.0;         // Surface temperature [K]
        double sum_dist_km = 0.0;      // Camera to surface distance [km]
        double sum_lat = 0.0;
        double sum_lon = 0.0;
        int n_surface_hits = 0;        // Rays that hit the surface
        int n_sun_hits = 0;
        int n_primary_hits = 0;
        double sum_sun_rad = 0.0;      // Radiance of the rays that hit the Sun
        double sum_primary_rad = 0.0;    // Radiance of the rays that hit the primary
        int first_face_id = -1;        // Written to FACE_IDX

        for (int sy = 0; sy < N; ++sy) {
            for (int sx = 0; sx < N; ++sx) {
                const double dx = (sx + 0.5) * inv_N - 0.5;  // Offset in (-0.5, 0.5) pixels
                const double dy = (sy + 0.5) * inv_N - 0.5;
                auto ray = camera_.generateRaySubpixel(px_idx, py, dx, dy);
                const auto& dir = ray.direction;

                RTCRayHit rayhit{};
                rayhit.ray.org_x = static_cast<float>(cam_ox);
                rayhit.ray.org_y = static_cast<float>(cam_oy);
                rayhit.ray.org_z = static_cast<float>(cam_oz);
                rayhit.ray.dir_x = static_cast<float>(dir[0]);
                rayhit.ray.dir_y = static_cast<float>(dir[1]);
                rayhit.ray.dir_z = static_cast<float>(dir[2]);
                rayhit.ray.tnear = ray_tnear;
                rayhit.ray.tfar = 1e20f;
                rayhit.ray.mask = 0xFFFFFFFF;
                rayhit.ray.flags = 0;
                rayhit.hit.geomID = RTC_INVALID_GEOMETRY_ID;

                RTCIntersectArguments args;
                rtcInitIntersectArguments(&args);
                rtcIntersect1(embree_scene_, &rayhit, &args);

                // A ray counts as sky if it misses, has an invalid facet ID, or hits
                // a facet from behind (cos e <= 1e-4), which happens when float
                // round-off lets a ray through at the limb. The test uses the facet
                // normal, the surface Embree intersected. The smooth normal is for
                // shading only and can face away near the limb.
                bool treat_as_sky = (rayhit.hit.geomID == RTC_INVALID_GEOMETRY_ID);
                int face_id = -1;
                std::array<double, 3> flat_normal{};    // Facet normal, for the back-face test
                std::array<double, 3> normal{};         // Shading normal, smooth if enabled
                std::array<double, 3> view_dir{};
                double cos_e_raw = 0.0;
                double face_albedo_smooth = 0.0;
                bool have_smooth_albedo = false;
                if (!treat_as_sky) {
                    face_id = static_cast<int>(rayhit.hit.primID);
                    if (face_id < 0 || face_id >= static_cast<int>(mesh->face_normals.size())) {
                        treat_as_sky = true;
                    } else {
                        flat_normal = mesh->face_normals[face_id];
                        view_dir = vec::normalize(vec::sub(ray.origin, mesh->face_centers[face_id]));

                        // Back-face test with the facet normal. The view direction is
                        // taken to the facet center.
                        const double cos_e_flat = vec::dot(flat_normal, view_dir);
                        if (cos_e_flat <= 1e-4) {
                            treat_as_sky = true;
                        } else {
                            // Shading normal and albedo, interpolated from the vertices
                            // with the barycentric coordinates (u, v) of the hit
                            if (config_.smooth_shading && smooth_attrs_ready_ &&
                                face_id < static_cast<int>(mesh->faces.size())) {
                                const auto& tri = mesh->faces[face_id];
                                const double hu = static_cast<double>(rayhit.hit.u);
                                const double hv = static_cast<double>(rayhit.hit.v);
                                const double hw = 1.0 - hu - hv;
                                const auto& n0 = vertex_normals_[tri[0]];
                                const auto& n1 = vertex_normals_[tri[1]];
                                const auto& n2 = vertex_normals_[tri[2]];
                                normal = vec::normalize(std::array<double, 3>{
                                    hw * n0[0] + hu * n1[0] + hv * n2[0],
                                    hw * n0[1] + hu * n1[1] + hv * n2[1],
                                    hw * n0[2] + hu * n1[2] + hv * n2[2]});
                                if (!vertex_albedos_.empty()) {
                                    face_albedo_smooth =
                                        hw * vertex_albedos_[tri[0]] +
                                        hu * vertex_albedos_[tri[1]] +
                                        hv * vertex_albedos_[tri[2]];
                                    have_smooth_albedo = true;
                                }
                            } else {
                                normal = flat_normal;
                            }
                            cos_e_raw = vec::dot(normal, view_dir);
                            // A smooth normal facing away gives cos e = 0 and no
                            // radiance, but the facet stays a surface hit
                            if (cos_e_raw < 0.0) cos_e_raw = 0.0;
                        }
                    }
                }

                if (treat_as_sky) {
                    // Sky ray: the Sun, then the primary body. The mesh body is
                    // not tested as an occluder here, since the ray missed it.
                    if (have_sun_body) {
                        double L = renderCelestialBody(cam_pos_km, dir, sun_body,
                                                        {0,0,0}, 0.0);
                        if (L > 0.0) {
                            sum_sun_rad += L;
                            n_sun_hits++;
                            continue;
                        }
                    }
                    if (have_primary_body) {
                        double L = renderCelestialBody(cam_pos_km, dir, primary_body,
                                                        sun_dir_from_primary,
                                                        solar_flux_at_primary);
                        if (L > 0.0) {
                            sum_primary_rad += L;
                            n_primary_hits++;
                            continue;
                        }
                    }
                    // Empty sky adds 0 to the pixel
                    continue;
                }

                // Surface hit. cos i uses the shading normal. The phase angle uses
                // the view direction to the facet center.
                double cos_e = std::min(1.0, cos_e_raw);
                double cos_i = std::max(0.0, vec::dot(normal, sun_dir));

                double cos_alpha = vec::dot(sun_dir, view_dir);
                cos_alpha = std::max(-1.0, std::min(1.0, cos_alpha));
                double alpha_rad = std::acos(cos_alpha);

                // Albedo of the hit: the interpolated vertex albedo, else the map
                // value of the facet, else params.albedo
                double effective_albedo;
                bool have_albedo = true;
                if (have_smooth_albedo) {
                    effective_albedo = face_albedo_smooth;
                } else if (!face_albedos_.empty() && face_id < static_cast<int>(face_albedos_.size())) {
                    effective_albedo = face_albedos_[face_id];
                } else {
                    effective_albedo = config_.photometric_params.albedo;
                    have_albedo = false;
                }

                // Reflected sunlight. PTM3D's direct_solar is S cos(i) times the
                // visible fraction of the solar disk, with i at the facet normal.
                // Its ratio to solar_flux cos(i) gives the lit fraction applied
                // here, at most 1. That ratio mixes the facet and shading normals
                // when smooth shading is on.
                double rad_sample = 0.0;
                if (config_.render_mode == CameraSimConfig::RenderMode::REFLECTED ||
                    config_.render_mode == CameraSimConfig::RenderMode::BOTH) {
                    if (!direct_solar.empty() && face_id < static_cast<int>(direct_solar.size())) {
                        const float ptm_flux = direct_solar[face_id];
                        if (ptm_flux > 0.0f && cos_i > 1e-6) {
                            double shadow_frac = std::min(1.0,
                                static_cast<double>(ptm_flux) / (solar_flux * cos_i));
                            if (have_albedo || have_smooth_albedo) {
                                rad_sample = shadow_frac * photometry_.reflectedRadiance(
                                    cos_i, cos_e, alpha_rad,
                                    solar_flux, effective_albedo);
                            } else {
                                rad_sample = shadow_frac * photometry_.reflectedRadiance(
                                    cos_i, cos_e, alpha_rad, solar_flux);
                            }
                        }
                        // Otherwise the facet is in shadow and rad_sample stays 0
                    } else {
                        // Without direct_solar there is no shadowing, only cos(i)
                        if (have_albedo || have_smooth_albedo) {
                            rad_sample = photometry_.reflectedRadiance(
                                cos_i, cos_e, alpha_rad,
                                solar_flux, effective_albedo);
                        } else {
                            rad_sample = photometry_.reflectedRadiance(
                                cos_i, cos_e, alpha_rad, solar_flux);
                        }
                    }
                }

                // Light from the primary body, reflected by a Lambert surface
                // with this albedo, (A/pi) E
                if (!primary_reflected.empty() && face_id < static_cast<int>(primary_reflected.size())) {
                    float es_flux = primary_reflected[face_id];
                    if (es_flux > 0.0f) {
                        rad_sample += effective_albedo / M_PI * es_flux;
                    }
                }

                // Thermal spectral radiance at thermal_wavelength_um
                double therm_sample = 0.0;
                float  T_sample = 0.0f;
                if (!temperatures.empty() && face_id < static_cast<int>(temperatures.size())) {
                    T_sample = temperatures[face_id];
                    if ((config_.render_mode == CameraSimConfig::RenderMode::THERMAL ||
                         config_.render_mode == CameraSimConfig::RenderMode::BOTH) &&
                         T_sample > 0.0f) {
                        therm_sample = photometry_.thermalSpectralRadiance(
                            T_sample, cos_e, config_.photometric_params.thermal_wavelength_um);
                    }
                }

                sum_rad += rad_sample;
                sum_therm += therm_sample;
                sum_emi  += std::acos(cos_e) * 180.0 / M_PI;
                sum_inc  += std::acos(std::max(0.0, cos_i)) * 180.0 / M_PI;
                sum_pha  += alpha_rad * 180.0 / M_PI;
                sum_temp += static_cast<double>(T_sample);
                sum_dist_km += rayhit.ray.tfar / km_to_mesh_;
                if (face_id < static_cast<int>(mesh->latitudes.size())) {
                    sum_lat += mesh->latitudes[face_id];
                    sum_lon += mesh->longitudes[face_id];
                }
                if (first_face_id < 0) first_face_id = face_id;
                n_surface_hits++;
            }  // sx
        }  // sy

        // Radiances are means over all N^2 rays, with sky rays counting 0.
        // Angles, temperature, distance and latitude and longitude are means over
        // the surface rays only. In a pixel with any surface ray, rays that hit the
        // Sun or the primary are not counted.
        PixelData& px = pixels[i];

        if (n_surface_hits > 0) {
            px.face_index = first_face_id;
            px.radiance         = static_cast<float>(sum_rad   / n_total_samples);
            px.thermal_radiance = static_cast<float>(sum_therm / n_total_samples);
            const double ih = 1.0 / static_cast<double>(n_surface_hits);
            px.incidence_angle  = static_cast<float>(sum_inc  * ih);
            px.emission_angle   = static_cast<float>(sum_emi  * ih);
            px.phase_angle      = static_cast<float>(sum_pha  * ih);
            px.temperature      = static_cast<float>(sum_temp * ih);
            px.distance_km      = static_cast<float>(sum_dist_km * ih);
            px.latitude         = static_cast<float>(sum_lat  * ih);
            px.longitude        = static_cast<float>(sum_lon  * ih);
        } else if (n_sun_hits > 0) {
            // No surface ray. The Sun takes precedence over the primary.
            px.face_index = -2;
            px.radiance   = static_cast<float>(sum_sun_rad / n_total_samples);
        } else if (n_primary_hits > 0) {
            px.face_index = -3;
            px.radiance   = static_cast<float>(sum_primary_rad / n_total_samples);
        } else {
            px.face_index = -1;
        }
    }

    int hits = 0;
    for (const auto& px : pixels) {
        if (px.face_index >= 0) hits++;
    }
    std::cout << "[CameraSimulator] " << hits << "/" << n_pixels
              << " pixels hit surface (" << std::fixed << std::setprecision(1)
              << (100.0 * hits / n_pixels) << "%)" << std::endl;

    return pixels;
}

void CameraSimulator::renderAllFrames() {
    for (size_t i = 0; i < config_.render_times.size(); ++i) {
        const auto& utc = config_.render_times[i];
        std::cout << "\n=== Frame " << (i+1) << "/" << config_.render_times.size()
                  << " ===" << std::endl;

        auto pixels = renderFrame(utc);
        if (pixels.empty()) {
            std::cerr << "[CameraSimulator] Frame " << i << " failed" << std::endl;
            continue;
        }

        double et = utcToET(utc);

        std::ostringstream oss;
        oss << config_.output_dir << "/frame_" << std::setw(4) << std::setfill('0') << i;

        if (config_.output_fits) {
            std::string fits_path = oss.str() + ".fits";
            writeFITS(fits_path, pixels, camera_.width(), camera_.height(), utc, et);
        }

        if (config_.output_png) {
            std::string png_path = oss.str() + ".pgm";  // PGM, which needs no image library
            writePNG(png_path, pixels, camera_.width(), camera_.height());
        }
    }
}

// FITS output

bool CameraSimulator::writeFITS(const std::string& filename,
                                 const std::vector<PixelData>& pixels,
                                 int nx, int ny,
                                 const std::string& utc_time, double et) const {
    fitsfile* fptr = nullptr;
    int status = 0;

    // The "!" prefix makes CFITSIO overwrite an existing file
    std::string bang_path = "!" + filename;
    fits_create_file(&fptr, bang_path.c_str(), &status);
    if (status) {
        std::cerr << "[CameraSimulator] FITS create error: " << status << std::endl;
        return false;
    }

    long naxes[2] = {nx, ny};
    size_t n = static_cast<size_t>(nx) * ny;

    // Append a float image HDU named extname
    auto writeFloatImage = [&](const char* extname, const std::vector<float>& data) {
        fits_create_img(fptr, FLOAT_IMG, 2, naxes, &status);
        fits_write_img(fptr, TFLOAT, 1, static_cast<long>(n),
                       const_cast<float*>(data.data()), &status);
        fits_write_key(fptr, TSTRING, "EXTNAME", const_cast<char*>(extname), nullptr, &status);
    };

    // Append an int32 image HDU named extname
    auto writeIntImage = [&](const char* extname, const std::vector<int32_t>& data) {
        fits_create_img(fptr, LONG_IMG, 2, naxes, &status);
        fits_write_img(fptr, TINT, 1, static_cast<long>(n),
                       const_cast<int32_t*>(data.data()), &status);
        fits_write_key(fptr, TSTRING, "EXTNAME", const_cast<char*>(extname), nullptr, &status);
    };

    std::vector<float> radiance(n), thermal_rad(n), incidence(n), emission(n);
    std::vector<float> phase(n), temperature(n), distance(n), lat(n), lon(n);
    std::vector<int32_t> face_idx(n);

    for (size_t i = 0; i < n; ++i) {
        const auto& px = pixels[i];
        radiance[i] = px.radiance;
        thermal_rad[i] = px.thermal_radiance;
        face_idx[i] = px.face_index;
        incidence[i] = px.incidence_angle;
        emission[i] = px.emission_angle;
        phase[i] = px.phase_angle;
        temperature[i] = px.temperature;
        distance[i] = px.distance_km;
        lat[i] = px.latitude;
        lon[i] = px.longitude;
    }

    // Primary HDU: radiance
    writeFloatImage("RADIANCE", radiance);

    // Keywords of the primary HDU. CAM_X/Y/Z are in mesh units (meters for a
    // mesh in meters), although their keyword comments give km.
    {
        char utc_buf[64];
        strncpy(utc_buf, utc_time.c_str(), sizeof(utc_buf)-1);
        utc_buf[sizeof(utc_buf)-1] = '\0';
        fits_update_key(fptr, TSTRING, "UTC_TIME", utc_buf, "Render time (UTC)", &status);
        fits_update_key(fptr, TDOUBLE, "ET_TIME", const_cast<double*>(&et), "Ephemeris time (s past J2000)", &status);

        auto cam_pos = camera_.position();
        fits_update_key(fptr, TDOUBLE, "CAM_X", &cam_pos[0], "Camera X (km, body-fixed)", &status);
        fits_update_key(fptr, TDOUBLE, "CAM_Y", &cam_pos[1], "Camera Y (km, body-fixed)", &status);
        fits_update_key(fptr, TDOUBLE, "CAM_Z", &cam_pos[2], "Camera Z (km, body-fixed)", &status);

        double fovx = camera_.fovXDeg();
        double fovy = camera_.fovYDeg();
        fits_update_key(fptr, TDOUBLE, "FOV_X", &fovx, "Horizontal FOV (deg)", &status);
        fits_update_key(fptr, TDOUBLE, "FOV_Y", &fovy, "Vertical FOV (deg)", &status);

        char target_buf[64];
        strncpy(target_buf, config_.target_body.c_str(), sizeof(target_buf)-1);
        target_buf[sizeof(target_buf)-1] = '\0';
        fits_update_key(fptr, TSTRING, "TARGET", target_buf, "Target body", &status);

        auto photmod = PhotometricModel::reflectanceTypeName(config_.reflectance_type);
        char mod_buf[64];
        strncpy(mod_buf, photmod.c_str(), sizeof(mod_buf)-1);
        mod_buf[sizeof(mod_buf)-1] = '\0';
        fits_update_key(fptr, TSTRING, "PHOTMOD", mod_buf, "Photometric model", &status);

        // Camera intrinsics
        double focal_mm = camera_.focalLengthMm();
        double pitch_x  = camera_.pixelPitchXMm();
        double pitch_y  = camera_.pixelPitchYMm();
        fits_update_key(fptr, TDOUBLE, "FOCLEN",  &focal_mm, "Focal length (mm)",       &status);
        fits_update_key(fptr, TDOUBLE, "PIXPITX", &pitch_x,  "Pixel pitch X (mm/px)",   &status);
        fits_update_key(fptr, TDOUBLE, "PIXPITY", &pitch_y,  "Pixel pitch Y (mm/px)",   &status);

        // Brown-Conrady coefficients, all zero for a pinhole camera
        char dist_buf[] = "BROWN-CONRADY";
        fits_update_key(fptr, TSTRING, "DISTMODL", dist_buf,
                        "Distortion model", &status);
        double k1 = camera_.k1(), k2 = camera_.k2(), k3 = camera_.k3();
        double p1 = camera_.p1(), p2 = camera_.p2();
        fits_update_key(fptr, TDOUBLE, "DISTK1", &k1, "Radial distortion k1",     &status);
        fits_update_key(fptr, TDOUBLE, "DISTK2", &k2, "Radial distortion k2",     &status);
        fits_update_key(fptr, TDOUBLE, "DISTK3", &k3, "Radial distortion k3",     &status);
        fits_update_key(fptr, TDOUBLE, "DISTP1", &p1, "Tangential distortion p1", &status);
        fits_update_key(fptr, TDOUBLE, "DISTP2", &p2, "Tangential distortion p2", &status);

        // SPICE instrument, after configureFromSPICE()
        if (!camera_.instrumentFrame().empty()) {
            char frm_buf[64];
            strncpy(frm_buf, camera_.instrumentFrame().c_str(), sizeof(frm_buf)-1);
            frm_buf[sizeof(frm_buf)-1] = '\0';
            fits_update_key(fptr, TSTRING, "INSTFRM", frm_buf,
                            "SPICE instrument frame",  &status);
            int nid = camera_.instrumentId();
            fits_update_key(fptr, TINT, "INSTID", &nid,
                            "SPICE NAIF instrument ID", &status);
        }

        // Longitude-latitude WCS (LON--TAN, LAT--TAN) at the principal point.
        // CD is a central difference of the facet-center longitudes and
        // latitudes over +-stencil pixels, min(nx, ny)/32 and at least 1, so it
        // spans several facets of a coarse mesh. It is a local linear fit, valid
        // near the reference pixel. All five pixels must hit the surface.
        const int ix0 = static_cast<int>(std::lround(camera_.principalPointX() - 0.5));
        const int iy0 = static_cast<int>(std::lround(camera_.principalPointY() - 0.5));
        const int stencil = std::max(1, std::min(nx, ny) / 32);

        auto pixelAt = [&](int px, int py) -> const PixelData* {
            if (px < 0 || px >= nx || py < 0 || py >= ny) return nullptr;
            const PixelData& p = pixels[static_cast<size_t>(py) * nx + px];
            if (p.face_index < 0) return nullptr;  // Sky
            return &p;
        };
        const PixelData* pC = pixelAt(ix0, iy0);
        const PixelData* pR = pixelAt(ix0 + stencil, iy0);
        const PixelData* pL = pixelAt(ix0 - stencil, iy0);
        const PixelData* pU = pixelAt(ix0, iy0 - stencil);
        const PixelData* pD = pixelAt(ix0, iy0 + stencil);

        if (pC && pR && pL && pU && pD) {
            auto unwrap = [](double lon, double ref) {
                double d = lon - ref;
                if (d >  180.0) lon -= 360.0;
                if (d < -180.0) lon += 360.0;
                return lon;
            };
            const double lonC = pC->longitude;
            const double lonR = unwrap(pR->longitude, lonC);
            const double lonL = unwrap(pL->longitude, lonC);
            const double lonU = unwrap(pU->longitude, lonC);
            const double lonD = unwrap(pD->longitude, lonC);

            double crval1 = lonC;
            double crval2 = pC->latitude;
            // In the camera the center of pixel px is at px + 0.5, in FITS at
            // px + 1, so CRPIX is the principal point + 0.5
            double crpix1 = camera_.principalPointX() + 0.5;
            double crpix2 = camera_.principalPointY() + 0.5;
            char ctype1[] = "LON--TAN";
            char ctype2[] = "LAT--TAN";
            char cunit[]  = "deg";

            // CD_ij = d(lon, lat)_i / d(pixel axis j). The FITS row is py + 1, so
            // d/d(row) = (down - up) / (2 stencil). cd1_2 and cd2_2 below use
            // (up - down), the opposite sign.
            const double inv_stencil2 = 0.5 / static_cast<double>(stencil);
            double cd1_1 = (lonR - lonL) * inv_stencil2;
            double cd1_2 = (lonU - lonD) * inv_stencil2;
            double cd2_1 = (pR->latitude - pL->latitude) * inv_stencil2;
            double cd2_2 = (pU->latitude - pD->latitude) * inv_stencil2;

            fits_update_key(fptr, TSTRING, "CTYPE1", ctype1, "Gnomonic (TAN) longitude", &status);
            fits_update_key(fptr, TSTRING, "CTYPE2", ctype2, "Gnomonic (TAN) latitude",  &status);
            fits_update_key(fptr, TSTRING, "CUNIT1", cunit,  "Units",                    &status);
            fits_update_key(fptr, TSTRING, "CUNIT2", cunit,  "Units",                    &status);
            fits_update_key(fptr, TDOUBLE, "CRVAL1", &crval1, "Longitude of reference",  &status);
            fits_update_key(fptr, TDOUBLE, "CRVAL2", &crval2, "Latitude of reference",   &status);
            fits_update_key(fptr, TDOUBLE, "CRPIX1", &crpix1, "Reference pixel X (1-indexed)", &status);
            fits_update_key(fptr, TDOUBLE, "CRPIX2", &crpix2, "Reference pixel Y (1-indexed)", &status);
            fits_update_key(fptr, TDOUBLE, "CD1_1",  &cd1_1, "Transformation matrix",    &status);
            fits_update_key(fptr, TDOUBLE, "CD1_2",  &cd1_2, "Transformation matrix",    &status);
            fits_update_key(fptr, TDOUBLE, "CD2_1",  &cd2_1, "Transformation matrix",    &status);
            fits_update_key(fptr, TDOUBLE, "CD2_2",  &cd2_2, "Transformation matrix",    &status);
            int stncl = stencil;
            fits_update_key(fptr, TINT, "WCSSTNCL", &stncl,
                            "CD matrix stencil (pixels)", &status);
        }
    }

    // Extension HDUs
    writeFloatImage("THERMAL", thermal_rad);
    writeIntImage("FACE_IDX", face_idx);
    writeFloatImage("INC_ANG", incidence);
    writeFloatImage("EMI_ANG", emission);
    writeFloatImage("PHA_ANG", phase);
    writeFloatImage("TEMP_K", temperature);
    writeFloatImage("DIST_KM", distance);
    writeFloatImage("LATITUDE", lat);
    writeFloatImage("LONGITUDE", lon);

    fits_close_file(fptr, &status);

    if (status) {
        std::cerr << "[CameraSimulator] FITS write error: " << status << std::endl;
        return false;
    }

    std::cout << "[CameraSimulator] Wrote FITS: " << filename << std::endl;
    return true;
}

bool CameraSimulator::writePNG(const std::string& filename,
                                const std::vector<PixelData>& pixels,
                                int nx, int ny) const {
    // Binary PGM (P5), rows from the top of the image
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[CameraSimulator] Cannot open " << filename << std::endl;
        return false;
    }

    // Scale to the brightest pixel, which is the Sun's when the Sun is in view
    float max_rad = 0.0f;
    for (const auto& px : pixels) {
        if (px.radiance > max_rad) max_rad = px.radiance;
    }
    if (max_rad <= 0.0f) max_rad = 1.0f;

    // PGM header
    file << "P5\n" << nx << " " << ny << "\n255\n";

    // 8 bits per pixel with gamma 2.2
    for (size_t i = 0; i < pixels.size(); ++i) {
        float val = pixels[i].radiance / max_rad;
        val = std::pow(std::max(0.0f, val), 1.0f / 2.2f);
        uint8_t byte = static_cast<uint8_t>(std::min(255.0f, val * 255.0f));
        file.write(reinterpret_cast<const char*>(&byte), 1);
    }

    std::cout << "[CameraSimulator] Wrote PGM: " << filename << std::endl;
    return true;
}

} // namespace ptm
