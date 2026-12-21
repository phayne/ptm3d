/**
 * @file camera_yaml.h
 * @brief Camera definition files in YAML for the camera simulator.
 */
#pragma once

#include "camera_simulator.h"

#include <string>

namespace ptm {

/**
 * @brief Merge a camera YAML file into a simulator configuration.
 *
 * Keys absent from the file leave the configuration unchanged, so the order is
 * defaults, then this file, then command-line options. All keys are optional,
 * but the top-level key camera is required:
 *
 *     camera:
 *       focal_length_mm: 700.0
 *       sensor_mm: [36.0, 24.0]          # width, height [mm]
 *       pixel_pitch_mm: [0.012, 0.012]   # x, y [mm]. Replaces sensor_mm if both > 0.
 *       fov_x_deg: 10.0                  # If > 0, sets the sensor width from the focal length
 *       nx: 2048
 *       ny: 2048
 *       principal_point: [1024.0, 1024.0]  # [pixels] from the left and top image edges
 *       distortion:
 *         model: brown_conrady           # or pinhole
 *         k1: 0.0
 *         k2: 0.0
 *         k3: 0.0
 *         p1: 0.0
 *         p2: 0.0
 *       pointing:
 *         mode: look_at      # look_at | quaternion | rotation_matrix | spice_ck
 *         look_at: [0, 0, 0]               # body-fixed [km]
 *         up:      [0, 0, 1]
 *         use_direction: false             # look_at is a direction
 *         up_mode: explicit                # explicit | velocity_pole | boresight_pole
 *         # quaternion: [w, x, y, z]
 *         # rotation_matrix: [[r11, r12, r13], [r21, r22, r23], [r31, r32, r33]]
 *         # instrument_name: CAMERA_NAME   (for spice_ck)
 *       position_km: [0, 0, 2000]        # body-fixed [km]
 *       latlon_alt: [0.0, 0.0, 100.0]    # [deg], [deg], [km]
 *       spice:
 *         instrument_name: CAMERA_NAME
 *         ik_kernel: kernels/ik/camera.ti
 *         ck_kernel: kernels/ck/camera.bc
 *         target_body: MOON
 *         target_frame: IAU_MOON
 *         primary_body: EARTH
 *         primary_bond_albedo: 0.306
 *       photometry:
 *         reflectance: lommel_seeliger   # lambertian | lommel_seeliger | minnaert | hapke
 *         albedo: 0.12
 *         emissivity: 0.95
 *         ls_w: 0.25
 *         minnaert_k: 0.5
 *         hapke_w: 0.25
 *         hapke_B0: 1.0
 *         hapke_h: 0.05
 *         hapke_g: -0.3
 *         hapke_theta_bar: 20.0
 *
 * @param filepath  Path of the YAML file
 * @param config    Configuration to update
 * @return True on success. False with a message for a parse error, a missing
 *         camera key, or an unknown model, mode or up_mode. Always false in a
 *         build without yaml-cpp.
 * @note latlon_alt sets CameraConfig::use_latlon, which the simulator does not
 *       place on the body surface (see CameraSimulator::renderFrame()).
 */
bool loadCameraYaml(const std::string& filepath, CameraSimConfig& config);

} // namespace ptm
