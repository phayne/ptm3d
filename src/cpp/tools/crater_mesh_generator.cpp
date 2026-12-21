/**
 * @file crater_mesh_generator.cpp
 * @brief PLY mesh of a spherical bowl crater in flat terrain, for radiation exchange tests.
 *
 * The crater is a spherical cap of diameter D and depth d = (d/D) D, the bowl
 * of Ingersoll et al. (1992), set in a flat square of terrain. Heights are
 * applied to a uniform square grid, two triangles per cell. Face normals point
 * up, away from the body center, into the open bowl. The mesh is placed tangent
 * to a sphere of the body radius at the given latitude and longitude 0.
 *
 * Usage:
 *   crater_mesh_generator [options]
 *
 * Options:
 *   --diameter D        Crater diameter in meters (default: 1000)
 *   --depth-ratio R     Depth-to-diameter ratio (default: 0.2)
 *   --latitude LAT      Crater latitude in degrees (default: 85)
 *   --resolution N      Grid intervals per crater diameter (default: 40)
 *   --output FILE       Output PLY filename (default: crater_mesh.ply)
 *   --body-radius R     Planetary body radius in meters (default: 1737400 for Moon)
 *   --surrounding F     Side of the square domain in crater diameters (default: 2.0)
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <array>
#include <cmath>
#include <string>
#include <iomanip>
#include <algorithm>

constexpr double PI = 3.14159265358979323846;

/// Crater and grid settings, from the command line.
struct CraterParams {
    double diameter = 1000.0;           ///< Rim diameter D [m]
    double depth_to_diameter = 0.2;     ///< Depth-to-diameter ratio d/D, in (0, 0.5]
    double latitude_deg = 85.0;         ///< Latitude of the crater center [deg]
    int resolution = 40;                ///< Grid intervals per crater diameter, before fitting to the domain
    double body_radius = 1737400.0;     ///< Body radius [m], default the Moon
    double surrounding_factor = 2.0;    ///< Side of the square domain in crater diameters
    std::string output_file = "crater_mesh.ply";  ///< Output PLY path
};

/// Print the command-line options.
void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n\n";
    std::cout << "Generate bowl-shaped crater mesh for radiation exchange testing.\n\n";
    std::cout << "Options:\n";
    std::cout << "  --diameter D        Crater diameter in meters (default: 1000)\n";
    std::cout << "  --depth-ratio R     Depth-to-diameter ratio (default: 0.2)\n";
    std::cout << "  --latitude LAT      Crater latitude in degrees (default: 85)\n";
    std::cout << "  --resolution N      Grid points per crater diameter (default: 40)\n";
    std::cout << "  --output FILE       Output PLY filename (default: crater_mesh.ply)\n";
    std::cout << "  --body-radius R     Planetary body radius in meters (default: 1737400)\n";
    std::cout << "  --surrounding F     Domain size as multiple of diameter (default: 2.0)\n";
    std::cout << "  --help              Show this help message\n";
}

/**
 * @brief Height of the bowl crater surface at a point of the local plane.
 *
 * Inside the rim the surface is the lower part of the sphere
 * x^2 + y^2 + (z - z_center)^2 = R_sphere^2, so z = z_center - sqrt(R_sphere^2 - r^2).
 * Outside the rim the terrain is flat at z = 0.
 * @param x, y     Position relative to the crater center [m]
 * @param r_rim    Rim radius D/2 [m]
 * @param depth    Crater depth d [m]
 * @param R_sphere Radius of the bowl's sphere [m]
 * @param z_center Height of the sphere's center above the rim plane, R_sphere - d [m]
 * @return Height [m], 0 outside the rim and down to -depth at the center.
 */
double craterHeight(double x, double y, double r_rim, double depth, double R_sphere, double z_center) {
    double r = std::sqrt(x * x + y * y);

    if (r >= r_rim) {
        return 0.0;
    }

    double r_sq = r * r;
    double R_sq = R_sphere * R_sphere;

    if (r_sq >= R_sq) {
        // Not reached: r < r_rim <= R_sphere
        return -depth;
    }

    double z = z_center - std::sqrt(R_sq - r_sq);
    return z;
}

/**
 * @brief Build the crater grid, its triangles, and place them on the body.
 *
 * The local frame has +z up along the surface normal at the crater center.
 * It is rotated about the body y axis by 90 deg - latitude and translated to
 * (R cos(lat), 0, R sin(lat)), so local +x points south and +y east.
 * @param params   Crater and grid settings
 * @param vertices Output vertex positions, body-fixed [m]
 * @param faces    Output triangles as vertex index triples
 * @return true. Statistics are printed.
 */
bool generateCraterMesh(const CraterParams& params,
                        std::vector<std::array<double, 3>>& vertices,
                        std::vector<std::array<int, 3>>& faces) {

    double d = params.depth_to_diameter * params.diameter;
    double r_rim = params.diameter / 2.0;

    // Spherical cap through the rim (r = D/2, z = 0) and the floor (r = 0, z = -d):
    // R = (d^2 + r^2) / (2 d), with the sphere center at z = R - d
    double R = (d * d + r_rim * r_rim) / (2.0 * d);

    double z_center = R - d;

    std::cout << "Crater geometry:\n";
    std::cout << "  Diameter: " << params.diameter << " m\n";
    std::cout << "  Depth: " << d << " m\n";
    std::cout << "  d/D ratio: " << params.depth_to_diameter << "\n";
    std::cout << "  Sphere radius R: " << R << " m\n";
    std::cout << "  Latitude: " << params.latitude_deg << " deg\n";

    vertices.clear();
    faces.clear();

    // Square grid over [-half_domain, half_domain] in x and y. The spacing
    // D/resolution is reduced, if needed, so that the grid ends on the domain edge.
    double half_domain = params.surrounding_factor * r_rim;

    double spacing = params.diameter / params.resolution;

    int n_points = static_cast<int>(std::ceil(2.0 * half_domain / spacing)) + 1;

    spacing = 2.0 * half_domain / (n_points - 1);

    std::cout << "\nGrid parameters:\n";
    std::cout << "  Domain: " << (2.0 * half_domain) << " x " << (2.0 * half_domain) << " m\n";
    std::cout << "  Grid: " << n_points << " x " << n_points << " points\n";
    std::cout << "  Spacing: " << spacing << " m\n";

    // Vertex index j * n_points + i, x along i and y along j
    for (int j = 0; j < n_points; ++j) {
        double y = -half_domain + j * spacing;
        for (int i = 0; i < n_points; ++i) {
            double x = -half_domain + i * spacing;
            double z = craterHeight(x, y, r_rim, d, R, z_center);
            vertices.push_back({{x, y, z}});
        }
    }

    // Two triangles per cell, counterclockwise seen from +z, so that the
    // normal (v1 - v0) x (v2 - v0) points up, into the open bowl

    for (int j = 0; j < n_points - 1; ++j) {
        for (int i = 0; i < n_points - 1; ++i) {
            int v00 = j * n_points + i;           // bottom-left
            int v10 = j * n_points + (i + 1);     // bottom-right
            int v01 = (j + 1) * n_points + i;     // top-left
            int v11 = (j + 1) * n_points + (i + 1); // top-right

            faces.push_back({{v00, v10, v11}});  // lower-right triangle
            faces.push_back({{v00, v11, v01}});  // upper-left triangle
        }
    }

    size_t n_crater_faces = 0;
    size_t n_flat_faces = 0;

    // A face with any vertex inside the rim counts as a crater face
    for (const auto& f : faces) {
        bool in_crater = false;
        for (int vi = 0; vi < 3; ++vi) {
            const auto& v = vertices[f[vi]];
            double r = std::sqrt(v[0] * v[0] + v[1] * v[1]);
            if (r < r_rim) {
                in_crater = true;
                break;
            }
        }
        if (in_crater) n_crater_faces++;
        else n_flat_faces++;
    }

    // Body-fixed frame: +z along the spin axis, +x through latitude 0 on the
    // prime meridian, +y completing a right-handed frame. Rotating about +y by
    // theta = 90 deg - latitude takes local +z to the outward normal
    // (cos(lat), 0, sin(lat)) at longitude 0. No rotation at latitude 90 deg.
    double lat_rad = params.latitude_deg * PI / 180.0;
    double tilt_angle = (90.0 - params.latitude_deg) * PI / 180.0;
    double cos_tilt = std::cos(tilt_angle);
    double sin_tilt = std::sin(tilt_angle);

    if (std::abs(params.latitude_deg - 90.0) > 1e-6) {
        // x' = x cos(theta) + z sin(theta), y' = y, z' = -x sin(theta) + z cos(theta)
        for (auto& v : vertices) {
            double x_new = v[0] * cos_tilt + v[2] * sin_tilt;
            double z_new = -v[0] * sin_tilt + v[2] * cos_tilt;
            v[0] = x_new;
            v[2] = z_new;
        }
    }

    // Move the crater center to the body surface, (R cos(lat), 0, R sin(lat)) at
    // longitude 0. The rim plane is tangent to the sphere there and is not curved.
    // The mean facet-center latitude, which MeshUtils::determineMeshHemisphere
    // uses, then has the sign of the crater latitude.

    double center_x = params.body_radius * std::cos(lat_rad);
    double center_z = params.body_radius * std::sin(lat_rad);

    std::cout << "\nBody surface positioning:\n";
    std::cout << "  Body radius: " << params.body_radius << " m\n";
    std::cout << "  Center position: (" << center_x << ", 0, " << center_z << ") m\n";

    for (auto& v : vertices) {
        v[0] += center_x;
        v[2] += center_z;
    }

    std::cout << "\nMesh statistics:\n";
    std::cout << "  Total vertices: " << vertices.size() << "\n";
    std::cout << "  Total faces: " << faces.size() << "\n";
    std::cout << "  Crater faces: " << n_crater_faces << "\n";
    std::cout << "  Flat terrain faces: " << n_flat_faces << "\n";

    // Triangle quality, aspect ratio = longest edge / shortest edge
    double min_aspect = 1e10, max_aspect = 0.0, sum_aspect = 0.0;
    for (const auto& f : faces) {
        const auto& v0 = vertices[f[0]];
        const auto& v1 = vertices[f[1]];
        const auto& v2 = vertices[f[2]];

        double e0 = std::sqrt(std::pow(v1[0]-v0[0], 2) + std::pow(v1[1]-v0[1], 2) + std::pow(v1[2]-v0[2], 2));
        double e1 = std::sqrt(std::pow(v2[0]-v1[0], 2) + std::pow(v2[1]-v1[1], 2) + std::pow(v2[2]-v1[2], 2));
        double e2 = std::sqrt(std::pow(v0[0]-v2[0], 2) + std::pow(v0[1]-v2[1], 2) + std::pow(v0[2]-v2[2], 2));

        double max_edge = std::max({e0, e1, e2});
        double min_edge = std::min({e0, e1, e2});
        double aspect = max_edge / min_edge;

        min_aspect = std::min(min_aspect, aspect);
        max_aspect = std::max(max_aspect, aspect);
        sum_aspect += aspect;
    }

    std::cout << "\nTriangle quality (aspect ratio = max_edge/min_edge):\n";
    std::cout << "  Min aspect ratio: " << min_aspect << " (ideal = 1.0)\n";
    std::cout << "  Max aspect ratio: " << max_aspect << "\n";
    std::cout << "  Mean aspect ratio: " << (sum_aspect / faces.size()) << "\n";

    return true;
}

/**
 * @brief Write the mesh as an ASCII PLY file.
 *
 * Vertices are written with six decimals [m] and declared as float properties.
 * @param filename Output path
 * @param vertices Vertex positions [m]
 * @param faces    Triangles as vertex index triples
 * @return false if the file cannot be opened.
 */
bool writePLY(const std::string& filename,
              const std::vector<std::array<double, 3>>& vertices,
              const std::vector<std::array<int, 3>>& faces) {

    std::ofstream file(filename);
    if (!file) {
        std::cerr << "Error: Cannot open file for writing: " << filename << "\n";
        return false;
    }

    file << "ply\n";
    file << "format ascii 1.0\n";
    file << "comment Generated by crater_mesh_generator\n";
    file << "comment Rectangular grid with spherical bowl crater\n";
    file << "comment Face normals point INTO crater (concave surface)\n";
    file << "element vertex " << vertices.size() << "\n";
    file << "property float x\n";
    file << "property float y\n";
    file << "property float z\n";
    file << "element face " << faces.size() << "\n";
    file << "property list uchar int vertex_indices\n";
    file << "end_header\n";

    file << std::fixed << std::setprecision(6);
    for (const auto& v : vertices) {
        file << v[0] << " " << v[1] << " " << v[2] << "\n";
    }

    for (const auto& f : faces) {
        file << "3 " << f[0] << " " << f[1] << " " << f[2] << "\n";
    }

    file.close();
    std::cout << "\nMesh written to: " << filename << "\n";
    return true;
}

/**
 * @brief Parse the options, build the crater mesh and write it.
 * @return 0 on success or --help, 1 on an unknown option or a failure.
 */
int main(int argc, char** argv) {
    CraterParams params;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--diameter" && i + 1 < argc) {
            params.diameter = std::stod(argv[++i]);
        } else if (arg == "--depth-ratio" && i + 1 < argc) {
            params.depth_to_diameter = std::stod(argv[++i]);
        } else if (arg == "--latitude" && i + 1 < argc) {
            params.latitude_deg = std::stod(argv[++i]);
        } else if (arg == "--resolution" && i + 1 < argc) {
            params.resolution = std::stoi(argv[++i]);
        } else if (arg == "--output" && i + 1 < argc) {
            params.output_file = argv[++i];
        } else if (arg == "--body-radius" && i + 1 < argc) {
            params.body_radius = std::stod(argv[++i]);
        } else if (arg == "--surrounding" && i + 1 < argc) {
            params.surrounding_factor = std::stod(argv[++i]);
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    std::cout << "=== Crater Mesh Generator ===\n\n";

    std::vector<std::array<double, 3>> vertices;
    std::vector<std::array<int, 3>> faces;

    if (!generateCraterMesh(params, vertices, faces)) {
        std::cerr << "Error generating crater mesh\n";
        return 1;
    }

    if (!writePLY(params.output_file, vertices, faces)) {
        std::cerr << "Error writing PLY file\n";
        return 1;
    }

    std::cout << "\nTo use with ptm_thermal_sim:\n";
    std::cout << "  ./ptm_thermal_sim --mesh-file " << params.output_file
              << " --thermal-mesh --radiation-exchange --rad-verbose --body Moon\n";

    return 0;
}
