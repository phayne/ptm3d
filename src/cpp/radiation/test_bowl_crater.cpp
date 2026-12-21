/**
 * @file test_bowl_crater.cpp
 * @brief View-factor and radiosity checks on a spherical bowl-shaped crater.
 *
 * The crater is a spherical cap of depth d and rim radius r = D/2, the geometry
 * of Ingersoll, Svitek and Murray (1992), "Stability of polar frosts in
 * spherical bowl-shaped craters on the Moon, Mercury, and Mars", Icarus 100,
 * 40-47. Seen from any point on the inside of a sphere of radius R, an area A of
 * the sphere has view factor A/(4 pi R^2). The cap has area 2 pi R d, so its
 * terrain view factor is the same at every point of the cap,
 * f = d/(2R) = d^2/(d^2 + r^2), and its sky view factor is 1 - f. At
 * d/D = 0.2, f = 0.1379.
 *
 * The view factors here come from the point-to-point kernel
 * F_ij = A_j cos_i cos_j / (pi r_ij^2) between face centroids, without
 * occlusion, since facing pairs inside a concave cap see each other. This
 * program does not call radiation::ViewFactorCalculator. test_vf_production
 * checks that builder against closed forms.
 *
 * Each case records three required verdicts: the terrain view factor of the
 * floor face against f within 1%, reciprocity A_i F_ij = A_j F_ji within 5%,
 * and the sky view factor of every face against 1 - f within 1%. A radiosity
 * solve at a uniform 200 K and its energy balance are printed, not scored.
 *
 * GPU builds add a GPU-vs-CPU radiosity comparison, controlled by the
 * environment variable PTM_TEST_GPU. With 1, true, on or yes it runs, and a host
 * without a usable OpenCL device fails. Unset, 0, false, off or no skip it and
 * report the skip. Any other value is a usage error (exit 2). A CPU-only build
 * has no GPU comparison and ignores the variable.
 */

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <fstream>
#include <vector>
#include <array>
#include <cmath>
#include <memory>
#include <iomanip>
#include <chrono>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <string>

#include "../mesh/mesh_utils.h"
#include "radiation_config.h"
#include "view_factor.h"
#include "radiation_exchange.h"

#ifdef PTM_GPU_OPENCL
#include "../gpu/radiosity_opencl.h"
#include "../constants/stefan_boltzmann.h"  // ptm::kStefanBoltzmann
#endif

namespace radiation {
namespace test {

#ifdef PTM_GPU_OPENCL
// PTM_TEST_GPU, parsed once in main() (see the file comment).
bool g_gpu_arm_requested = false;
#endif

// Physical constants
constexpr double PI = 3.14159265358979323846;
constexpr double SIGMA_SB = ptm::kStefanBoltzmann;  // [W m^-2 K^-4]

/**
 * @brief Count of pass, fail and skip verdicts, from which main() sets the exit status.
 *
 * Each case records three required verdicts (floor view factor, reciprocity,
 * closure) and, when PTM_TEST_GPU requests it, one GPU-vs-CPU verdict. A GPU
 * comparison that was not requested is counted as skipped and does not fail
 * the run. A requested GPU comparison that cannot initialize, throws, or
 * disagrees with the CPU is a failure.
 */
struct VerdictTally {
    int passed = 0;
    int failed = 0;
    int skipped = 0;
    // Verdicts recorded through recordRequired(). main() checks this count, not
    // checked(), so the optional GPU verdicts cannot make up for a required
    // verdict that stopped running.
    int required = 0;

    void record(bool ok) {
        if (ok) {
            ++passed;
        } else {
            ++failed;
        }
    }
    void recordRequired(bool ok) {
        ++required;
        record(ok);
    }
    void skip() { ++skipped; }
    int checked() const { return passed + failed; }
};

/**
 * @brief Spherical-cap crater mesh, open upward, with normals into the cavity.
 *
 * The rim lies in the plane z = 0 and the floor center at z = -d. The sphere
 * through both has radius R = (d^2 + r^2)/(2d), with r = D/2, and its center is
 * at z = R - d, above the floor. Vertex rings are spaced evenly in the polar
 * angle theta, taken at the sphere center from the floor, out to the rim at
 * theta_max = asin(r/R). Adjacent rings are joined by two triangles per quad,
 * so the mesh has n_azimuth (2 n_rings - 1) faces. A nonzero latitude rotates
 * the whole crater about the x axis.
 *
 * @param diameter          Crater diameter D [m]
 * @param depth_to_diameter d/D, in (0, 0.5]. Above 0.5 the cap is more than a
 *                          hemisphere and asin(r/R) does not give the rim angle.
 *                          About 0.2 for fresh lunar simple craters.
 * @param n_rings           Number of vertex rings from the floor to the rim
 * @param n_azimuth         Vertices per ring
 * @param latitude_deg      Rotation of the crater about the x axis [deg]
 * @return The mesh, with vertices, faces, centroids and unit normals set.
 */
std::shared_ptr<ptm::Mesh> generateBowlCraterMesh(
    double diameter,
    double depth_to_diameter,
    int n_rings,
    int n_azimuth,
    double latitude_deg = 0.0)
{
    auto mesh = std::make_shared<ptm::Mesh>();

    double d = depth_to_diameter * diameter;  // crater depth [m]
    double r_rim = diameter / 2.0;            // rim radius [m]

    // Radius of the sphere through the rim and the floor center
    double R = (d * d + r_rim * r_rim) / (2.0 * d);

    // Polar angle of the rim at the sphere center, from the floor direction (d <= r_rim)
    double theta_max = std::asin(r_rim / R);

    // Not used. The sphere center is at z = R - d, above the floor (z_center_correct below).
    double z_center = -(R - d);

    // Vertex 0 is the floor center. Rings 1 to n_rings follow, the last on the rim.
    std::vector<std::array<double, 3>> vertices;
    std::vector<std::array<int, 3>> faces;

    // Floor center, the lowest point of the cap
    vertices.push_back({{0.0, 0.0, -d}});

    // Sphere center, above the floor
    double z_center_correct = R - d;

    // Rings from the floor outward: theta = 0 is the floor and theta_max the rim
    for (int ring = 1; ring <= n_rings; ++ring) {
        double t = static_cast<double>(ring) / n_rings;
        double theta = t * theta_max;  // polar angle from the downward direction

        // Point on the sphere at polar angle theta from the downward (-z) direction
        double r = R * std::sin(theta);  // distance from the axis
        double z = z_center_correct - R * std::cos(theta);  // rises from -d at theta = 0 to 0 at the rim

        for (int az = 0; az < n_azimuth; ++az) {
            double phi = 2.0 * PI * az / n_azimuth;
            double x = r * std::cos(phi);
            double y = r * std::sin(phi);
            vertices.push_back({{x, y, z}});
        }
    }

    // Fan of triangles from the floor center to ring 1
    for (int az = 0; az < n_azimuth; ++az) {
        int next_az = (az + 1) % n_azimuth;
        faces.push_back({{0, 1 + az, 1 + next_az}});
    }

    // Two triangles per quad between each pair of adjacent rings
    for (int ring = 1; ring < n_rings; ++ring) {
        int ring_start = 1 + (ring - 1) * n_azimuth;
        int next_ring_start = 1 + ring * n_azimuth;

        for (int az = 0; az < n_azimuth; ++az) {
            int next_az = (az + 1) % n_azimuth;

            int v0 = ring_start + az;
            int v1 = ring_start + next_az;
            int v2 = next_ring_start + az;
            int v3 = next_ring_start + next_az;

            faces.push_back({{v0, v2, v1}});
            faces.push_back({{v1, v2, v3}});
        }
    }

    // Rotate the crater about the x axis by the latitude
    if (std::abs(latitude_deg) > 1e-6) {
        double lat_rad = latitude_deg * PI / 180.0;
        double cos_lat = std::cos(lat_rad);
        double sin_lat = std::sin(lat_rad);

        for (auto& v : vertices) {
            double y_new = v[1] * cos_lat - v[2] * sin_lat;
            double z_new = v[1] * sin_lat + v[2] * cos_lat;
            v[1] = y_new;
            v[2] = z_new;
        }
    }

    mesh->vertices = std::move(vertices);
    mesh->faces = std::move(faces);

    // Face centroids, normals and angular positions
    mesh->face_centers.resize(mesh->faces.size());
    mesh->face_normals.resize(mesh->faces.size());
    mesh->latitudes.resize(mesh->faces.size());
    mesh->longitudes.resize(mesh->faces.size());

    // Sphere center, rotated with the vertices, for orienting the normals
    double z_center_sphere = R - d;
    std::array<double, 3> sphere_center = {{0.0, 0.0, z_center_sphere}};
    if (std::abs(latitude_deg) > 1e-6) {
        double lat_rad = latitude_deg * PI / 180.0;
        double cos_lat = std::cos(lat_rad);
        double sin_lat = std::sin(lat_rad);
        double y_new = sphere_center[1] * cos_lat - sphere_center[2] * sin_lat;
        double z_new = sphere_center[1] * sin_lat + sphere_center[2] * cos_lat;
        sphere_center[1] = y_new;
        sphere_center[2] = z_new;
    }

    for (size_t i = 0; i < mesh->faces.size(); ++i) {
        const auto& f = mesh->faces[i];
        const auto& v0 = mesh->vertices[f[0]];
        const auto& v1 = mesh->vertices[f[1]];
        const auto& v2 = mesh->vertices[f[2]];

        // Centroid
        mesh->face_centers[i] = {{
            (v0[0] + v1[0] + v2[0]) / 3.0,
            (v0[1] + v1[1] + v2[1]) / 3.0,
            (v0[2] + v1[2] + v2[2]) / 3.0
        }};

        // Normal (cross product)
        std::array<double, 3> e1 = {{v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]}};
        std::array<double, 3> e2 = {{v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]}};
        mesh->face_normals[i] = {{
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0]
        }};

        double len = std::sqrt(
            mesh->face_normals[i][0] * mesh->face_normals[i][0] +
            mesh->face_normals[i][1] * mesh->face_normals[i][1] +
            mesh->face_normals[i][2] * mesh->face_normals[i][2]);

        if (len > 1e-10) {
            mesh->face_normals[i][0] /= len;
            mesh->face_normals[i][1] /= len;
            mesh->face_normals[i][2] /= len;
        }

        // Normals point toward the sphere center, into the cavity, so that two
        // faces of the bowl that see each other have cos_i > 0 and cos_j > 0
        const auto& c = mesh->face_centers[i];
        std::array<double, 3> toward_center = {{
            sphere_center[0] - c[0],
            sphere_center[1] - c[1],
            sphere_center[2] - c[2]
        }};
        double dot = mesh->face_normals[i][0] * toward_center[0] +
                     mesh->face_normals[i][1] * toward_center[1] +
                     mesh->face_normals[i][2] * toward_center[2];

        // Flip a normal that points away from the sphere center
        if (dot < 0) {
            mesh->face_normals[i][0] = -mesh->face_normals[i][0];
            mesh->face_normals[i][1] = -mesh->face_normals[i][1];
            mesh->face_normals[i][2] = -mesh->face_normals[i][2];
        }

        // Angular position of the centroid about the rim center [deg]. Not used by these checks.
        double r_total = std::sqrt(c[0]*c[0] + c[1]*c[1] + c[2]*c[2]);
        mesh->latitudes[i] = std::asin(c[2] / std::max(r_total, 1e-10)) * 180.0 / PI;
        mesh->longitudes[i] = std::atan2(c[1], c[0]) * 180.0 / PI;
    }

    return mesh;
}

/**
 * @brief Terrain (wall) view factor of the crater, f = 1 - F_sky.
 *
 * From the floor center the rim opening is a parallel coaxial disk of radius r
 * at distance d. The view factor from a differential area to such a disk is
 * F_sky = sin^2(alpha) = r^2/(r^2 + d^2), with tan(alpha) = r/d
 * (alpha = 68.2 deg at d/D = 0.2). For a spherical cap the same value holds at
 * every point of the cap (see the file comment).
 *
 * @param depth_to_diameter d/D
 * @return f = d^2/(d^2 + r^2), evaluated with D = 1.
 */
double analyticalFloorToWallViewFactor(double depth_to_diameter) {
    double d_over_D = depth_to_diameter;
    double r_rim = 0.5;  // rim radius with D = 1
    double d = d_over_D;  // depth with D = 1

    // sin(alpha) = r / sqrt(r^2 + d^2)
    double dist_to_rim = std::sqrt(r_rim * r_rim + d * d);
    double sin_alpha = r_rim / dist_to_rim;

    double F_sky = sin_alpha * sin_alpha;

    double F_wall = 1.0 - F_sky;

    return F_wall;
}

/**
 * @brief Sky view factor of the crater, F_sky = r^2/(r^2 + d^2).
 *
 * The same at every point of a spherical cap (see
 * analyticalFloorToWallViewFactor()).
 *
 * @param depth_to_diameter d/D
 * @return F_sky, evaluated with D = 1.
 */
double analyticalFloorSkyViewFactor(double depth_to_diameter) {
    double d_over_D = depth_to_diameter;
    double r_rim = 0.5;  // rim radius with D = 1
    double d = d_over_D;

    // sin(alpha) = r / sqrt(r^2 + d^2)
    double dist_to_rim = std::sqrt(r_rim * r_rim + d * d);
    double sin_alpha = r_rim / dist_to_rim;

    return sin_alpha * sin_alpha;
}

/**
 * @brief Check reciprocity A_i F_ij = A_j F_ji over the stored pairs.
 *
 * F comes from the point-to-point kernel F_ij = A_j cos_i cos_j / (pi r^2) in
 * runBowlCraterTest(), for which A_i F_ij and A_j F_ji are the same product, so
 * they agree to rounding. The check guards the indexing and storage of
 * ViewFactorMatrix. It says nothing about the reciprocity of the production
 * view-factor builder (see test_vf_production).
 *
 * @param F               View-factor matrix
 * @param areas           Face areas [m^2]
 * @param tolerance       Largest relative difference |A_i F_ij - A_j F_ji|
 *                        divided by their mean (runBowlCraterTest passes 0.05)
 * @param min_significant Pairs with both F_ij and F_ji below this are skipped
 * @return True if no pair exceeds the tolerance.
 */
bool testReciprocity(const ViewFactorMatrix& F,
                     const std::vector<double>& areas,
                     double tolerance = 0.01,
                     double min_significant = 1e-5) {
    bool passed = true;
    double max_error = 0.0;
    int error_count = 0;
    int small_value_count = 0;

    for (size_t i = 0; i < F.numRows(); ++i) {
        std::vector<int> cols;
        std::vector<double> vals;
        F.getRow(static_cast<int>(i), cols, vals);

        for (size_t k = 0; k < cols.size(); ++k) {
            int j = cols[k];
            double F_ij = vals[k];
            double F_ji = F.get(j, static_cast<int>(i));

            double A_i_F_ij = areas[i] * F_ij;
            double A_j_F_ji = areas[j] * F_ji;

            // Skip very small view factors (numerical noise)
            if (F_ij < min_significant && F_ji < min_significant) {
                small_value_count++;
                continue;
            }

            double error = std::abs(A_i_F_ij - A_j_F_ji) /
                          std::max(1e-10, 0.5 * (A_i_F_ij + A_j_F_ji));

            if (error > tolerance) {
                error_count++;
                max_error = std::max(max_error, error);
                if (error_count <= 5) {
                    std::cerr << "  Reciprocity violation: faces " << i << "-" << j
                              << " (F_ij=" << F_ij << ", F_ji=" << F_ji << ")"
                              << ", error = " << (error * 100) << "%" << std::endl;
                }
            }
        }
    }

    // Maximum and mean residual over all significant pairs, printed whether or
    // not the check fails
    double overall_max_err = 0.0;
    double overall_sum_err = 0.0;
    size_t overall_count = 0;
    for (size_t i = 0; i < F.numRows(); ++i) {
        std::vector<int> cols2;
        std::vector<double> vals2;
        F.getRow(static_cast<int>(i), cols2, vals2);
        for (size_t k = 0; k < cols2.size(); ++k) {
            int j = cols2[k];
            double F_ij = vals2[k];
            double F_ji = F.get(j, static_cast<int>(i));
            if (F_ij < min_significant && F_ji < min_significant) continue;
            double e = std::abs(areas[i] * F_ij - areas[j] * F_ji) /
                       std::max(1e-30, 0.5 * (areas[i] * F_ij + areas[j] * F_ji));
            overall_max_err = std::max(overall_max_err, e);
            overall_sum_err += e;
            ++overall_count;
        }
    }
    double overall_mean_err = overall_count ? (overall_sum_err / overall_count) : 0.0;

    if (error_count > 0) {
        std::cerr << "  Total reciprocity violations: " << error_count
                  << " (skipped " << small_value_count << " small values)"
                  << ", max error = " << (max_error * 100) << "%" << std::endl;
        passed = false;
    } else {
        std::cout << "  Checked " << (F.numNonZeros() - small_value_count)
                  << " significant pairs (skipped " << small_value_count << " small)" << std::endl;
    }
    std::cout << "  Max relative residual (full scan): "
              << (overall_max_err * 100) << "%"
              << "   mean: " << (overall_mean_err * 100) << "%"
              << "   over " << overall_count << " significant pairs" << std::endl;

    return passed;
}

/**
 * @brief Check the sky view factor of every face, 1 - sum_j F_ij, against a reference.
 *
 * Closure means sum_j F_ij + F_sky,i = 1. For a spherical cap the exact sky view
 * factor is 1 - f on every face (see the file comment), so any spread of
 * 1 - sum_j F_ij across faces is discretization error of the view factors. The
 * deviation is relative to the reference sky view factor. Its maximum and mean
 * are printed whether or not the check fails.
 *
 * @param F                 View-factor matrix
 * @param expected_sky_view Reference sky view factor of each face, one per row of F
 * @param tolerance         Largest relative deviation allowed
 * @return True if every face is within the tolerance. False if the reference
 *         does not have one entry per row.
 */
bool testClosure(const ViewFactorMatrix& F,
                 const std::vector<double>& expected_sky_view,
                 double tolerance = 0.05) {
    bool passed = true;
    auto row_sums = F.rowSums();

    // A reference of the wrong length is an error in the caller. Fail rather
    // than read past its end.
    if (expected_sky_view.size() != row_sums.size()) {
        std::cerr << "  Closure test cannot run: reference has "
                  << expected_sky_view.size() << " entries, matrix has "
                  << row_sums.size() << " rows" << std::endl;
        return false;
    }

    double max_error = 0.0;
    double sum_error = 0.0;
    size_t worst_face = 0;
    int error_count = 0;

    for (size_t i = 0; i < row_sums.size(); ++i) {
        double F_terrain = row_sums[i];
        double F_sky_computed = 1.0 - F_terrain;
        double F_sky_expected = expected_sky_view[i];

        double error = std::abs(F_sky_computed - F_sky_expected) /
                      std::max(1e-10, F_sky_expected);

        if (error > max_error) {
            max_error = error;
            worst_face = i;
        }
        sum_error += error;

        if (error > tolerance) {
            error_count++;
            if (error_count <= 5) {
                std::cerr << "  Closure violation: face " << i
                          << ", F_sky computed = " << F_sky_computed
                          << ", expected = " << F_sky_expected
                          << ", error = " << (error * 100) << "%" << std::endl;
            }
        }
    }

    double mean_error = row_sums.empty()
                            ? 0.0
                            : (sum_error / static_cast<double>(row_sums.size()));
    std::cout << "  Max relative F_sky deviation: " << (max_error * 100) << "%"
              << " (face " << worst_face << ")"
              << "   mean: " << (mean_error * 100) << "%"
              << "   over " << row_sums.size() << " faces" << std::endl;
    std::cout << "  Tolerance: " << (tolerance * 100) << "%" << std::endl;

    if (error_count > 0) {
        std::cerr << "  Total closure violations: " << error_count
                  << " / " << row_sums.size()
                  << ", max error (all faces) = " << (max_error * 100) << "%" << std::endl;
        passed = false;
    }

    return passed;
}

/**
 * @brief Build one crater, compute its view factors and radiosity, and record the verdicts.
 *
 * @param diameter          Crater diameter D [m]
 * @param depth_to_diameter d/D, in (0, 0.5]
 * @param n_rings           Number of vertex rings from the floor to the rim
 * @param n_azimuth         Vertices per ring
 * @param latitude_deg      Rotation of the crater about the x axis [deg]
 * @param tally             Receives one verdict per check this case evaluates
 */
void runBowlCraterTest(double diameter,
                       double depth_to_diameter,
                       int n_rings,
                       int n_azimuth,
                       double latitude_deg,
                       VerdictTally& tally) {
    std::cout << "\n============================================================" << std::endl;
    std::cout << "Bowl Crater Test" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << "Parameters:" << std::endl;
    std::cout << "  Diameter: " << diameter << " m" << std::endl;
    std::cout << "  Depth/Diameter: " << depth_to_diameter << std::endl;
    std::cout << "  Latitude: " << latitude_deg << " deg" << std::endl;
    std::cout << "  Mesh: " << n_rings << " rings x " << n_azimuth << " azimuth" << std::endl;

    // Generate mesh
    auto t_start = std::chrono::high_resolution_clock::now();
    auto mesh = generateBowlCraterMesh(diameter, depth_to_diameter, n_rings, n_azimuth, latitude_deg);
    auto t_mesh = std::chrono::high_resolution_clock::now();

    std::cout << "\nMesh generated:" << std::endl;
    std::cout << "  Vertices: " << mesh->vertices.size() << std::endl;
    std::cout << "  Faces: " << mesh->faces.size() << std::endl;

    // Geometry, printed for inspection
    double d = depth_to_diameter * diameter;
    double r_rim = diameter / 2.0;
    double R = (d * d + r_rim * r_rim) / (2.0 * d);
    std::cout << "\nGeometry verification:" << std::endl;
    std::cout << "  Depth d = " << d << " m" << std::endl;
    std::cout << "  Rim radius r_rim = " << r_rim << " m" << std::endl;
    std::cout << "  Sphere radius R = " << R << " m" << std::endl;
    std::cout << "  Sphere center z = " << (R - d) << " m" << std::endl;
    std::cout << "  Floor vertex (0): (" << mesh->vertices[0][0] << ", "
              << mesh->vertices[0][1] << ", " << mesh->vertices[0][2] << ")" << std::endl;
    if (mesh->vertices.size() > 1) {
        size_t rim_start = 1 + (n_rings - 1) * n_azimuth;
        std::cout << "  Rim vertex (" << rim_start << "): (" << mesh->vertices[rim_start][0] << ", "
                  << mesh->vertices[rim_start][1] << ", " << mesh->vertices[rim_start][2] << ")" << std::endl;
    }

    // First normals, printed for inspection
    std::cout << "\nNormal orientations (first 5 faces):" << std::endl;
    for (size_t i = 0; i < std::min(size_t(5), mesh->faces.size()); ++i) {
        std::cout << "  Face " << i << ": center=("
                  << mesh->face_centers[i][0] << ", " << mesh->face_centers[i][1] << ", " << mesh->face_centers[i][2]
                  << ") normal=(" << mesh->face_normals[i][0] << ", " << mesh->face_normals[i][1] << ", " << mesh->face_normals[i][2] << ")" << std::endl;
    }

    // Compute face areas
    std::vector<double> areas(mesh->faces.size());
    for (size_t i = 0; i < mesh->faces.size(); ++i) {
        const auto& f = mesh->faces[i];
        const auto& v0 = mesh->vertices[f[0]];
        const auto& v1 = mesh->vertices[f[1]];
        const auto& v2 = mesh->vertices[f[2]];

        std::array<double, 3> e1 = {{v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]}};
        std::array<double, 3> e2 = {{v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]}};
        std::array<double, 3> cross = {{
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0]
        }};
        areas[i] = 0.5 * std::sqrt(cross[0]*cross[0] + cross[1]*cross[1] + cross[2]*cross[2]);
    }

    double total_area = 0.0;
    for (double a : areas) total_area += a;
    std::cout << "  Total area: " << total_area << " m^2" << std::endl;

    // Analytical predictions
    double F_wall_analytical = analyticalFloorToWallViewFactor(depth_to_diameter);
    double F_sky_analytical = analyticalFloorSkyViewFactor(depth_to_diameter);
    std::cout << "\nAnalytical predictions (floor center):" << std::endl;
    std::cout << "  F_floor_to_wall = " << F_wall_analytical << std::endl;
    std::cout << "  F_floor_to_sky  = " << F_sky_analytical << std::endl;

    // Only visibility_threshold is read below. No ViewFactorCalculator is built,
    // so the other settings have no effect.
    RadiationConfig config;
    config.enabled = true;
    config.verbose = true;
    config.max_neighbors = 1000;
    config.search_radius_factor = 20.0;
    config.visibility_threshold = 1e-6;
    config.nearfield_quadrature_order = 2;
    config.nearfield_window_factor = 15.0;

    std::cout << "\nComputing view factors..." << std::endl;

    // Point-to-point view factors between face centroids, without ray tracing:
    // in a concave cap every pair of faces that face each other is mutually visible
    std::vector<int> all_rows, all_cols;
    std::vector<double> all_vals;

    auto t_vf_start = std::chrono::high_resolution_clock::now();

    // Pair counts, printed below
    std::atomic<long long> total_pairs{0};
    std::atomic<long long> cos_rejected{0};
    std::atomic<long long> threshold_rejected{0};
    std::atomic<long long> accepted{0};

    #pragma omp parallel
    {
        std::vector<int> local_rows, local_cols;
        std::vector<double> local_vals;
        long long local_total = 0, local_cos_rej = 0, local_thresh_rej = 0, local_acc = 0;

        #pragma omp for schedule(dynamic)
        for (size_t i = 0; i < mesh->faces.size(); ++i) {
            const auto& c_i = mesh->face_centers[i];
            const auto& n_i = mesh->face_normals[i];

            for (size_t j = 0; j < mesh->faces.size(); ++j) {
                if (i == j) continue;
                local_total++;

                const auto& c_j = mesh->face_centers[j];
                const auto& n_j = mesh->face_normals[j];

                // Vector from i to j
                std::array<double, 3> r_vec = {{
                    c_j[0] - c_i[0],
                    c_j[1] - c_i[1],
                    c_j[2] - c_i[2]
                }};
                double r2 = r_vec[0]*r_vec[0] + r_vec[1]*r_vec[1] + r_vec[2]*r_vec[2];
                double r_len = std::sqrt(r2);

                if (r_len < 1e-10) continue;

                // Normalized direction
                std::array<double, 3> r_hat = {{r_vec[0]/r_len, r_vec[1]/r_len, r_vec[2]/r_len}};

                // Cosines between each normal and the line to the other face
                double cos_i = n_i[0]*r_hat[0] + n_i[1]*r_hat[1] + n_i[2]*r_hat[2];
                double cos_j = -(n_j[0]*r_hat[0] + n_j[1]*r_hat[1] + n_j[2]*r_hat[2]);

                // One pair of the equatorial case, printed for inspection
                if (i == 0 && j == 1 && latitude_deg == 0.0) {
                    #pragma omp critical
                    {
                        std::cout << "\nDebug: Face 0 -> Face 1" << std::endl;
                        std::cout << "  c_i = (" << c_i[0] << ", " << c_i[1] << ", " << c_i[2] << ")" << std::endl;
                        std::cout << "  n_i = (" << n_i[0] << ", " << n_i[1] << ", " << n_i[2] << ")" << std::endl;
                        std::cout << "  c_j = (" << c_j[0] << ", " << c_j[1] << ", " << c_j[2] << ")" << std::endl;
                        std::cout << "  n_j = (" << n_j[0] << ", " << n_j[1] << ", " << n_j[2] << ")" << std::endl;
                        std::cout << "  r_hat = (" << r_hat[0] << ", " << r_hat[1] << ", " << r_hat[2] << ")" << std::endl;
                        std::cout << "  cos_i = " << cos_i << ", cos_j = " << cos_j << std::endl;
                    }
                }

                // Both positive: the faces face each other
                if (cos_i <= 0 || cos_j <= 0) {
                    local_cos_rej++;
                    continue;
                }

                // F_ij = A_j cos_i cos_j / (pi r^2)
                double F_ij = (areas[j] / PI) * (cos_i * cos_j) / r2;

                if (F_ij > config.visibility_threshold) {
                    local_rows.push_back(static_cast<int>(i));
                    local_cols.push_back(static_cast<int>(j));
                    local_vals.push_back(F_ij);
                    local_acc++;
                } else {
                    local_thresh_rej++;
                }
            }
        }

        total_pairs += local_total;
        cos_rejected += local_cos_rej;
        threshold_rejected += local_thresh_rej;
        accepted += local_acc;

        #pragma omp critical
        {
            all_rows.insert(all_rows.end(), local_rows.begin(), local_rows.end());
            all_cols.insert(all_cols.end(), local_cols.begin(), local_cols.end());
            all_vals.insert(all_vals.end(), local_vals.begin(), local_vals.end());
        }
    }

    std::cout << "  Total pairs evaluated: " << total_pairs.load() << std::endl;
    std::cout << "  Rejected by cos check: " << cos_rejected.load()
              << " (" << (100.0 * cos_rejected.load() / total_pairs.load()) << "%)" << std::endl;
    std::cout << "  Rejected by threshold: " << threshold_rejected.load() << std::endl;
    std::cout << "  Accepted: " << accepted.load() << std::endl;

    ViewFactorMatrix F;
    F.buildFromTriplets(mesh->faces.size(), all_rows, all_cols, all_vals);

    auto t_vf_end = std::chrono::high_resolution_clock::now();
    auto vf_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_vf_end - t_vf_start).count();

    std::cout << "View factor computation: " << vf_ms << " ms" << std::endl;
    std::cout << "  Non-zeros: " << F.numNonZeros() << std::endl;
    std::cout << "  Density: " << (100.0 * F.numNonZeros() / (F.numRows() * F.numCols())) << "%" << std::endl;

    // Compute row sums (terrain view factors)
    auto row_sums = F.rowSums();

    // Face 0, a triangle of the fan around the floor center
    int floor_face = 0;
    double F_terrain_floor = row_sums[0];
    double F_sky_floor = 1.0 - F_terrain_floor;

    std::cout << "\nFloor face (index 0) view factors:" << std::endl;
    std::cout << "  F_terrain (computed) = " << F_terrain_floor << std::endl;
    std::cout << "  F_sky (computed)     = " << F_sky_floor << std::endl;
    std::cout << "  F_wall (analytical)  = " << F_wall_analytical << std::endl;
    std::cout << "  F_sky (analytical)   = " << F_sky_analytical << std::endl;

    double floor_error = std::abs(F_terrain_floor - F_wall_analytical) / F_wall_analytical;
    std::cout << "  Error: " << (floor_error * 100) << "%" << std::endl;

    // Floor view factor: the relative error of face 0's terrain view factor
    // sum_j F_0j against f = d^2/(d^2 + r^2). Relative to f (0.138 at d/D = 0.2)
    // rather than to F_sky (0.862), the same absolute error reads
    // (1 - f)/f = 6.25 times larger, and both are printed. The error comes from
    // the flat facets and the centroid kernel. It is about 0.5% on the 20 x 36
    // mesh, so the 1% tolerance leaves a factor of two.
    const double kIngersollFloorTolerance = 0.01;
    const double floor_error_vs_sky =
        std::abs(F_sky_floor - F_sky_analytical) / F_sky_analytical;
    bool ingersoll_passed = (floor_error <= kIngersollFloorTolerance);
    std::cout << "\n--- Ingersoll Floor View Factor Test ---" << std::endl;
    std::cout << "  Quantity: relative error of face " << floor_face
              << "'s terrain view factor sum_j F_ij vs analytic f = 1 - F_sky"
              << std::endl;
    std::cout << "  Error: " << (floor_error * 100) << "%"
              << "   tolerance: " << (kIngersollFloorTolerance * 100) << "%"
              << std::endl;
    std::cout << "  Same absolute error referenced to F_sky: "
              << (floor_error_vs_sky * 100) << "%" << std::endl;
    std::cout << "  Result: " << (ingersoll_passed ? "PASSED" : "FAILED") << std::endl;
    tally.recordRequired(ingersoll_passed);

    // Test reciprocity
    std::cout << "\n--- Reciprocity Test (analytic matrix; near-tautology) ---" << std::endl;
    std::cout << "  Note: this harness fills F itself from"
                 " F_ij = (A_j/pi) cos_i cos_j / r^2, so A_i F_ij and A_j F_ji"
                 " are the same product and reciprocity holds by construction,"
                 " at rounding level. It guards ViewFactorMatrix indexing and"
                 " storage; it does not validate the production assembler."
              << std::endl;
    // One pair of the equatorial case, printed for inspection
    if (latitude_deg == 0.0) {
        int i = 36, j = 107;
        if (static_cast<size_t>(i) < mesh->faces.size() && static_cast<size_t>(j) < mesh->faces.size()) {
            double F_ij = F.get(i, j);
            double F_ji = F.get(j, i);
            std::cout << "  Debug reciprocity: F_" << i << "_" << j << " = " << F_ij
                      << ", F_" << j << "_" << i << " = " << F_ji << std::endl;
            std::cout << "  Areas: A_" << i << " = " << areas[i] << ", A_" << j << " = " << areas[j] << std::endl;
            std::cout << "  A_i*F_ij = " << (areas[i] * F_ij) << ", A_j*F_ji = " << (areas[j] * F_ji) << std::endl;
        }
    }
    bool reciprocity_passed = testReciprocity(F, areas, 0.05);
    std::cout << "  Result: " << (reciprocity_passed ? "PASSED" : "FAILED") << std::endl;
    tally.recordRequired(reciprocity_passed);

    // Reference sky view factor 1 - f, the same for every face of the cap. The
    // sky view factor of a tilted plane on open ground, (1 + n_z)/2, is the wrong
    // reference here: it gives 1 at the floor instead of 0.862.
    std::vector<double> expected_sky_view(mesh->faces.size(), F_sky_analytical);

    // Statistics on sky view factors
    double min_sky = 1.0, max_sky = 0.0, avg_sky = 0.0;
    for (size_t i = 0; i < row_sums.size(); ++i) {
        double F_sky = 1.0 - row_sums[i];
        min_sky = std::min(min_sky, F_sky);
        max_sky = std::max(max_sky, F_sky);
        avg_sky += F_sky;
    }
    avg_sky /= row_sums.size();

    std::cout << "\n--- Sky View Factor Statistics ---" << std::endl;
    std::cout << "  Min: " << min_sky << std::endl;
    std::cout << "  Max: " << max_sky << std::endl;
    std::cout << "  Avg: " << avg_sky << std::endl;
    std::cout << "  Analytic (uniform over the cap): " << F_sky_analytical << std::endl;

    // Closure: 1 - sum_j F_ij against 1 - f on every face. The floor check
    // scores one face, this one scores all of them, so it sees a defect confined
    // to the rim or to one ring. Like reciprocity it scores the inline kernel and
    // the mesh generator, not the production view-factor builder. The largest
    // deviation on the 20 x 36 mesh is about 0.31%, so the 1% tolerance leaves a
    // factor of three. It is relative to F_sky, so it reads 6.25 times smaller
    // than the same absolute error in the floor check. Faces related by the
    // azimuthal symmetry of the mesh share the largest deviation, so the face
    // index printed with it changes with rounding and with the latitude.
    const double kClosureTolerance = 0.01;
    std::cout << "\n--- Closure Test (sum_j F_ij + F_sky = 1) ---" << std::endl;
    bool closure_passed = testClosure(F, expected_sky_view, kClosureTolerance);
    std::cout << "  Result: " << (closure_passed ? "PASSED" : "FAILED") << std::endl;
    tally.recordRequired(closure_passed);

    // Test radiosity solver
    std::cout << "\n--- Radiosity Solver Test ---" << std::endl;

    std::vector<double> emissivity(mesh->faces.size(), 0.95);
    RadiositySolver solver(F, emissivity, areas);

    RadiationConfig solver_config;
    solver_config.max_iterations = 100;
    solver_config.convergence_tolerance = 0.001;
    solver_config.use_acceleration = true;
    solver.setConfig(solver_config);

    // Uniform 200 K, no sunlight
    std::vector<double> temperatures(mesh->faces.size(), 200.0);  // [K]
    std::vector<double> solar_flux(mesh->faces.size(), 0.0);      // [W m^-2]

    auto t_rad_start = std::chrono::high_resolution_clock::now();
    auto indirect_flux = solver.solve(temperatures, solar_flux);
    auto t_rad_end = std::chrono::high_resolution_clock::now();
    auto rad_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_rad_end - t_rad_start).count();

    std::cout << "  Solver time: " << rad_ms << " ms" << std::endl;
    std::cout << "  Iterations: " << solver.getLastIterations() << std::endl;
    std::cout << "  Residual: " << solver.getLastResidual() << std::endl;
    std::cout << "  Converged: " << (solver.didConverge() ? "YES" : "NO") << std::endl;

    // Energy balance, printed only
    auto balance = solver.checkEnergyBalance(temperatures, solar_flux, indirect_flux);
    std::cout << "\n--- Energy Balance ---" << std::endl;
    std::cout << "  Total emission: " << balance[0] << " W" << std::endl;
    std::cout << "  Total absorption: " << balance[1] << " W" << std::endl;
    std::cout << "  Imbalance: " << balance[2] << " W ("
              << (100.0 * balance[2] / std::max(balance[0], 1e-10)) << "%)" << std::endl;

    // Print indirect flux statistics
    double min_flux = 1e10, max_flux = 0.0, avg_flux = 0.0;
    for (double f : indirect_flux) {
        min_flux = std::min(min_flux, f);
        max_flux = std::max(max_flux, f);
        avg_flux += f;
    }
    avg_flux /= indirect_flux.size();

    std::cout << "\n--- Indirect Flux Statistics ---" << std::endl;
    std::cout << "  Min: " << min_flux << " W/m^2" << std::endl;
    std::cout << "  Max: " << max_flux << " W/m^2" << std::endl;
    std::cout << "  Avg: " << avg_flux << " W/m^2" << std::endl;

    // Emitted flux eps sigma T^4 at 200 K, for comparison
    double expected_emission = 0.95 * SIGMA_SB * std::pow(200.0, 4);
    std::cout << "  Expected emission (200 K): " << expected_emission << " W/m^2" << std::endl;

#ifdef PTM_GPU_OPENCL
    // Test GPU radiosity solver
    std::cout << "\n--- GPU Radiosity Solver Test ---" << std::endl;

    if (!g_gpu_arm_requested) {
        // The skip line must not contain FAILED, which the CI log check rejects anywhere
        std::cout << "  GPU vs CPU validation: SKIPPED (opt-in; set PTM_TEST_GPU=1 to run "
                     "the GPU arm)" << std::endl;
        tally.skip();
        std::cout << "\n============================================================" << std::endl;
        return;
    }

    gpu::opencl::RadiosityOpenCLConfig gpu_config;
    gpu_config.max_iterations = 100;
    gpu_config.convergence_tolerance = 0.001;
    gpu_config.verbose = true;

    size_t n_faces = mesh->faces.size();
    gpu::opencl::RadiosityOpenCLSolver gpu_solver(n_faces, gpu_config);

    std::cout << "  Initializing GPU solver..." << std::flush;
    if (!gpu_solver.initialize()) {
        // The comparison was requested and cannot run. This is a failure, not a
        // skip, so that a request for GPU coverage cannot pass with none.
        std::cout << " unavailable" << std::endl;
        std::cout << "  Note: no usable OpenCL device, or kernel compilation was rejected"
                  << " by the driver" << std::endl;
        std::cout << "  GPU vs CPU validation: FAILED (PTM_TEST_GPU=1 but no usable OpenCL "
                     "device)" << std::endl;
        tally.record(false);
    } else {
        std::cout << " done" << std::endl;

        try {
            // Upload view factors
            std::cout << "  Uploading view factors..." << std::flush;
            gpu_solver.uploadViewFactors(F.values(), F.colIndices(), F.rowPointers());
            std::cout << " done" << std::endl;

            // Single-precision emissivity and reflectivity 1 - eps
            std::vector<float> emissivity_f(n_faces);
            std::vector<float> reflectivity_f(n_faces);
            for (size_t i = 0; i < n_faces; ++i) {
                emissivity_f[i] = static_cast<float>(emissivity[i]);
                reflectivity_f[i] = 1.0f - emissivity_f[i];
            }
            std::cout << "  Uploading face properties..." << std::flush;
            gpu_solver.uploadFaceProperties(emissivity_f, reflectivity_f);
            std::cout << " done" << std::endl;

            // Convert input to float
            std::vector<float> temps_f(n_faces);
            std::vector<float> solar_f(n_faces);
            for (size_t i = 0; i < n_faces; ++i) {
                temps_f[i] = static_cast<float>(temperatures[i]);
                solar_f[i] = static_cast<float>(solar_flux[i]);
            }

            // Solve on GPU
            std::cout << "  Running GPU solver..." << std::flush;
            std::vector<float> gpu_indirect_f;
            auto t_gpu_start = std::chrono::high_resolution_clock::now();
            gpu_solver.solve(temps_f, solar_f, gpu_indirect_f);
            auto t_gpu_end = std::chrono::high_resolution_clock::now();
            std::cout << " done" << std::endl;
            auto gpu_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_gpu_end - t_gpu_start).count();

        std::cout << "  GPU Solver time: " << gpu_ms << " ms" << std::endl;
        std::cout << "  GPU Iterations: " << gpu_solver.getLastIterations() << std::endl;
        std::cout << "  GPU Residual: " << gpu_solver.getLastResidual() << std::endl;
        std::cout << "  GPU Converged: " << (gpu_solver.didConverge() ? "YES" : "NO") << std::endl;

        // Compare GPU vs CPU results
        double max_diff = 0.0;
        double avg_diff = 0.0;
        for (size_t i = 0; i < n_faces; ++i) {
            double diff = std::abs(static_cast<double>(gpu_indirect_f[i]) - indirect_flux[i]);
            max_diff = std::max(max_diff, diff);
            avg_diff += diff;
        }
        avg_diff /= n_faces;

        std::cout << "\n  GPU vs CPU comparison:" << std::endl;
        std::cout << "    Max difference: " << max_diff << " W/m^2" << std::endl;
        std::cout << "    Avg difference: " << avg_diff << " W/m^2" << std::endl;
        std::cout << "    Relative error: " << (100.0 * max_diff / avg_flux) << "%" << std::endl;

        // Pass if the largest per-face difference is below 1% of the mean CPU indirect flux
        bool gpu_passed = (max_diff < avg_flux * 0.01);
        if (gpu_passed) {
            std::cout << "  GPU vs CPU validation: PASSED (< 1% relative error)" << std::endl;
        } else {
            std::cout << "  GPU vs CPU validation: FAILED (>= 1% relative error)" << std::endl;
        }
        tally.record(gpu_passed);
        } catch (const std::exception& e) {
            // The solver initialized, so a device exists and the comparison
            // itself failed
            std::cerr << "\n  GPU test error: " << e.what() << std::endl;
            std::cout << "  GPU vs CPU validation: FAILED (exception during the GPU arm)"
                      << std::endl;
            tally.record(false);
        }
    }
#endif

    std::cout << "\n============================================================" << std::endl;
}

} // namespace test
} // namespace radiation

int main(int argc, char** argv) {
    std::cout << "╔═══════════════════════════════════════════════════════════════╗" << std::endl;
    std::cout << "║  Bowl-Shaped Crater Radiation Exchange Validation Test        ║" << std::endl;
    std::cout << "║  Based on Ingersoll, Svitek, & Murray (1992)                  ║" << std::endl;
    std::cout << "╚═══════════════════════════════════════════════════════════════╝" << std::endl;

    // Crater and mesh: 1 km diameter, d/D = 0.2, 20 x 36 (1,404 faces)
    double diameter = 1000.0;  // [m]
    double depth_to_diameter = 0.2;  // about 0.2 for fresh lunar simple craters
    int n_rings = 20;
    int n_azimuth = 36;

    // Equator, then 70 deg, 80 deg, and 85 deg (near pole).
    const double latitudes_deg[] = {0.0, 70.0, 80.0, 85.0};
    const int n_cases =
        static_cast<int>(sizeof(latitudes_deg) / sizeof(latitudes_deg[0]));

    // Required verdicts per case: floor view factor, reciprocity and closure.
    // They are counted against tally.required, not tally.checked(), so the
    // optional GPU verdicts (one per case) cannot stand in for a required
    // verdict that stopped running. The latitude only rotates the crater, and
    // with no sunlight in this test the view factors and the radiosity do not
    // depend on it. The four cases give the same floor, closure and flux
    // numbers to the printed precision, so the 12 verdicts are three checks
    // repeated four times.
    const int n_assertions_per_case = 3;

#ifdef PTM_GPU_OPENCL
    {
        const char* v = std::getenv("PTM_TEST_GPU");
        const std::string s = v ? v : "";
        if (s.empty() || s == "0" || s == "false" || s == "off" || s == "no") {
            radiation::test::g_gpu_arm_requested = false;
        } else if (s == "1" || s == "true" || s == "on" || s == "yes") {
            radiation::test::g_gpu_arm_requested = true;
        } else {
            std::cerr << "[test_bowl_crater] usage: PTM_TEST_GPU must be 1/true/on/yes or "
                         "0/false/off/no; got '" << s << "'" << std::endl;
            return 2;
        }
        std::cout << "GPU arm: " << (radiation::test::g_gpu_arm_requested
                                         ? "ON (PTM_TEST_GPU=1): GPU-vs-CPU radiosity runs on "
                                           "an OpenCL device"
                                         : "SKIPPED (opt-in; set PTM_TEST_GPU=1)")
                  << std::endl;
    }
#else
    std::cout << "GPU arm: not built (CPU-only build)" << std::endl;
#endif

    radiation::test::VerdictTally tally;
    for (int c = 0; c < n_cases; ++c) {
        radiation::test::runBowlCraterTest(diameter, depth_to_diameter, n_rings,
                                           n_azimuth, latitudes_deg[c], tally);
    }

    // Analytic view factors for a range of d/D, printed only
    std::cout << "\n\n========== Depth/Diameter Ratio Study ==========" << std::endl;
    for (double dd : {0.1, 0.15, 0.2, 0.25, 0.3}) {
        double F_wall = radiation::test::analyticalFloorToWallViewFactor(dd);
        double F_sky = radiation::test::analyticalFloorSkyViewFactor(dd);
        std::cout << "d/D = " << dd << ": F_wall = " << F_wall
                  << ", F_sky = " << F_sky << std::endl;
    }

    std::cout << "\nTest completed." << std::endl;

    // Verdict, on one line and in the exit status. CI looks for the line
    // "[test_bowl_crater] PASS". Some callers scan the output for failure words
    // without regard to case, so the PASS line must not contain "fail" in any
    // case, not even as "0 failed". It states what passed and what was skipped.
    if (tally.required < n_assertions_per_case * n_cases) {
        std::cout << "[test_bowl_crater] FAIL: only " << tally.required
                  << " mandatory verdicts were recorded, expected "
                  << (n_assertions_per_case * n_cases) << " ("
                  << n_assertions_per_case << " assertions x " << n_cases
                  << " latitudes) -- one of the Ingersoll, reciprocity, or"
                     " closure assertions is no longer running, so this program"
                     " is not testing what it claims. Verdicts of every kind: "
                  << tally.checked() << "." << std::endl;
        return 1;
    }
    if (tally.failed > 0) {
        std::cout << "[test_bowl_crater] FAIL: " << tally.failed << " of "
                  << tally.checked() << " verdicts failed (" << tally.passed
                  << " passed, " << tally.skipped << " skipped, " << n_cases
                  << " latitudes)." << std::endl;
        return 1;
    }
    std::cout << "[test_bowl_crater] PASS: " << tally.passed << " of "
              << tally.checked() << " verdicts passed (" << tally.skipped
              << " skipped, " << n_cases << " latitudes)." << std::endl;
    return 0;
}
