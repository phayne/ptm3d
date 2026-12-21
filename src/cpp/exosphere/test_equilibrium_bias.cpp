/**
 * @file test_equilibrium_bias.cpp
 * @brief Diagnostic of geometric bias in the smooth-kernel transport matrix on an icosphere mesh.
 *
 * M[j,i] is the fraction of the emission of facet i deposited on facet j. The
 * matrix builds set the Jeans escape fraction to zero below about 178 K
 * (v_esc / sqrt(2 k T/m) >= 5), so at the uniform 100 K used here a uniform
 * emission flux gives a uniform deposition flux only if
 * sum_i M[j,i] A_i = A_j for every j. Facets that touch a vertex shared by five
 * facets (pentagon facets) are compared with all others for three quantities,
 * each expected to be 1: the deposition flux of a unit emission flux, the mass
 * per area after relaxing from a uniform start, and (M A)_j / A_j. The results
 * are printed. There is no pass criterion and the exit code is 0 (1 if the mesh
 * cannot be opened).
 *
 * Usage: test_equilibrium_bias [mesh.ply], default PTM_TEST_EUROPA_MESH. The PLY
 * must have the layout ptm_thermal_sim writes (see readPLYMesh).
 */

#include <cstdlib>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <array>
#include <cmath>
#include <set>
#include <algorithm>
#include <numeric>
#include <Eigen/Sparse>
#include "exosphere_physics.h"

using namespace ptm::exosphere;

/// Read vertices and triangles from a binary little-endian PLY with x, y, z,
/// nx, ny, nz as doubles and float latitude and longitude after each face's
/// index list. The header is read for the counts only, so another layout is
/// misread without an error. Returns false only if the file cannot be opened.
bool readPLYMesh(const std::string& filename,
                 std::vector<std::array<double, 3>>& vertices,
                 std::vector<std::array<int, 3>>& faces) {

    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Cannot open PLY file: " << filename << std::endl;
        return false;
    }

    std::string line;
    int num_vertices = 0;
    int num_faces = 0;
    bool in_header = true;

    while (in_header && std::getline(file, line)) {
        if (line.find("element vertex") != std::string::npos) {
            sscanf(line.c_str(), "element vertex %d", &num_vertices);
        } else if (line.find("element face") != std::string::npos) {
            sscanf(line.c_str(), "element face %d", &num_faces);
        } else if (line == "end_header") {
            in_header = false;
        }
    }

    vertices.resize(num_vertices);
    for (int i = 0; i < num_vertices; ++i) {
        double coords[6];
        file.read(reinterpret_cast<char*>(coords), 6 * sizeof(double));
        vertices[i] = {coords[0], coords[1], coords[2]};
    }

    faces.resize(num_faces);
    for (int i = 0; i < num_faces; ++i) {
        unsigned char count;
        file.read(reinterpret_cast<char*>(&count), 1);
        int indices[3];
        file.read(reinterpret_cast<char*>(indices), 3 * sizeof(int));
        faces[i] = {indices[0], indices[1], indices[2]};
        float lat, lon;
        file.read(reinterpret_cast<char*>(&lat), sizeof(float));
        file.read(reinterpret_cast<char*>(&lon), sizeof(float));
    }

    return true;
}

/// Triangle centroids and flat triangle areas, in the mesh's length unit.
void calculateFaceGeometry(const std::vector<std::array<double, 3>>& vertices,
                           const std::vector<std::array<int, 3>>& faces,
                           std::vector<std::array<double, 3>>& face_centers,
                           std::vector<double>& face_areas) {

    size_t num_faces = faces.size();
    face_centers.resize(num_faces);
    face_areas.resize(num_faces);

    for (size_t i = 0; i < num_faces; ++i) {
        const auto& f = faces[i];
        const auto& v0 = vertices[f[0]];
        const auto& v1 = vertices[f[1]];
        const auto& v2 = vertices[f[2]];

        face_centers[i] = {
            (v0[0] + v1[0] + v2[0]) / 3.0,
            (v0[1] + v1[1] + v2[1]) / 3.0,
            (v0[2] + v1[2] + v2[2]) / 3.0
        };

        double e1[3] = {v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2]};
        double e2[3] = {v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2]};
        double cross[3] = {
            e1[1]*e2[2] - e1[2]*e2[1],
            e1[2]*e2[0] - e1[0]*e2[2],
            e1[0]*e2[1] - e1[1]*e2[0]
        };
        face_areas[i] = 0.5 * std::sqrt(cross[0]*cross[0] + cross[1]*cross[1] + cross[2]*cross[2]);
    }
}

/// Mark facets with at least one vertex shared by exactly five facets. On a
/// subdivided icosphere these are the 12 vertices of the base icosahedron.
void identifyPentagonFaces(const std::vector<std::array<int, 3>>& faces,
                           std::set<int>& pentagon_vertices,
                           std::vector<bool>& is_pentagon_face,
                           std::vector<int>& pentagon_vertex_count) {

    std::map<int, int> vertex_face_count;
    for (const auto& face : faces) {
        for (int v : face) {
            vertex_face_count[v]++;
        }
    }

    for (const auto& [v, count] : vertex_face_count) {
        if (count == 5) {
            pentagon_vertices.insert(v);
        }
    }

    is_pentagon_face.resize(faces.size(), false);
    pentagon_vertex_count.resize(faces.size(), 0);

    for (size_t i = 0; i < faces.size(); ++i) {
        int pent_count = 0;
        for (int v : faces[i]) {
            if (pentagon_vertices.count(v)) pent_count++;
        }
        pentagon_vertex_count[i] = pent_count;
        is_pentagon_face[i] = (pent_count > 0);
    }
}

int main(int argc, char* argv[]) {
    std::cout << "========================================" << std::endl;
    std::cout << " Equilibrium Bias Analysis" << std::endl;
    std::cout << "========================================" << std::endl;

    const char* mesh_env = std::getenv("PTM_TEST_EUROPA_MESH");
    std::string mesh_file = (argc > 1) ? argv[1] : (mesh_env ? mesh_env : "output/europa_high_res/mesh.ply");
    if (argc > 1) mesh_file = argv[1];

    // Load mesh
    std::vector<std::array<double, 3>> vertices;
    std::vector<std::array<int, 3>> faces;
    if (!readPLYMesh(mesh_file, vertices, faces)) return 1;

    std::cout << "Loaded: " << vertices.size() << " vertices, " << faces.size() << " faces" << std::endl;

    std::vector<std::array<double, 3>> face_centers;
    std::vector<double> face_areas;
    calculateFaceGeometry(vertices, faces, face_centers, face_areas);

    std::set<int> pentagon_vertices;
    std::vector<bool> is_pentagon_face;
    std::vector<int> pentagon_vertex_count;
    identifyPentagonFaces(faces, pentagon_vertices, is_pentagon_face, pentagon_vertex_count);

    size_t n = faces.size();

    // Use uniform temperature to isolate geometric effects
    std::vector<double> temperatures(n, 100.0);

    // Smooth-kernel build with pair threshold 1e-12. It applies its area-weighted
    // Sinkhorn correction when the bias range exceeds 2%.
    std::cout << "\nBuilding transport matrix with smooth kernel..." << std::endl;
    BallisticTransport transport;
    auto M = transport.buildTransportMatrixSmooth(face_centers, face_areas, temperatures, 1e-12);

    std::cout << "Matrix: " << n << " x " << n << ", " << M.nonZeros() << " non-zeros" << std::endl;

    // Test 1: deposition flux of a unit emission flux on every facet, expected 1
    std::cout << "\n=== Test 1: Uniform Emission Test ===" << std::endl;
    std::cout << "All faces emit flux = 1.0 kg/(m²·s)" << std::endl;

    // Emission rate of facet i = flux A_i
    Eigen::VectorXd emission(n);
    for (size_t i = 0; i < n; ++i) {
        emission(i) = 1.0 * face_areas[i];  // 1 kg m^-2 s^-1 times area
    }

    Eigen::VectorXd deposition = M * emission;

    Eigen::VectorXd deposition_flux(n);
    for (size_t i = 0; i < n; ++i) {
        deposition_flux(i) = deposition(i) / face_areas[i];
    }

    // Split by facet class
    std::vector<double> flux_pent, flux_regular;
    for (size_t i = 0; i < n; ++i) {
        if (is_pentagon_face[i]) {
            flux_pent.push_back(deposition_flux(i));
        } else {
            flux_regular.push_back(deposition_flux(i));
        }
    }

    auto mean = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    };

    double flux_pent_mean = mean(flux_pent);
    double flux_reg_mean = mean(flux_regular);

    std::cout << "Deposition flux (should be ~1.0 for all):" << std::endl;
    std::cout << "  Pentagon-adjacent: " << std::fixed << std::setprecision(6) << flux_pent_mean << std::endl;
    std::cout << "  Regular faces:     " << flux_reg_mean << std::endl;
    std::cout << "  Ratio:             " << (flux_pent_mean / flux_reg_mean) << std::endl;
    std::cout << "  Bias:              " << std::setprecision(4) << ((flux_pent_mean / flux_reg_mean - 1.0) * 100.0) << "%" << std::endl;

    // Test 2: relaxation from a uniform mass per area m = 1. dm/dt is the
    // deposition flux minus the emission flux, with the emission flux equal to
    // m. Explicit Euler steps of 0.01 (in units of the emission time), m clamped
    // at 0. m stays uniform if (M A)_j = A_j.
    std::cout << "\n=== Test 2: Equilibrium Iteration ===" << std::endl;
    std::cout << "Starting with uniform mass, iterating transport..." << std::endl;

    Eigen::VectorXd mass_per_area(n);
    for (size_t i = 0; i < n; ++i) {
        mass_per_area(i) = 1.0;  // 1 kg m^-2
    }

    int max_iters = 1000;
    double dt = 0.01;  // Relative time step

    for (int iter = 0; iter < max_iters; ++iter) {
        Eigen::VectorXd emission_iter(n);
        for (size_t i = 0; i < n; ++i) {
            emission_iter(i) = mass_per_area(i) * face_areas[i];
        }

        Eigen::VectorXd deposition_iter = M * emission_iter;

        for (size_t i = 0; i < n; ++i) {
            double dep_flux = deposition_iter(i) / face_areas[i];
            double em_flux = mass_per_area(i);  // emission flux = mass per area (normalized)
            mass_per_area(i) += dt * (dep_flux - em_flux);
            if (mass_per_area(i) < 0) mass_per_area(i) = 0;
        }

        // Progress every 200 iterations
        if ((iter + 1) % 200 == 0) {
            std::vector<double> mass_pent, mass_regular;
            for (size_t i = 0; i < n; ++i) {
                if (is_pentagon_face[i]) {
                    mass_pent.push_back(mass_per_area(i));
                } else {
                    mass_regular.push_back(mass_per_area(i));
                }
            }
            double m_pent = mean(mass_pent);
            double m_reg = mean(mass_regular);
            std::cout << "  Iter " << std::setw(4) << (iter+1)
                      << ": pent=" << std::setprecision(6) << m_pent
                      << ", reg=" << m_reg
                      << ", ratio=" << (m_pent/m_reg) << std::endl;
        }
    }

    std::vector<double> final_mass_pent, final_mass_regular;
    for (size_t i = 0; i < n; ++i) {
        if (is_pentagon_face[i]) {
            final_mass_pent.push_back(mass_per_area(i));
        } else {
            final_mass_regular.push_back(mass_per_area(i));
        }
    }

    double final_pent = mean(final_mass_pent);
    double final_reg = mean(final_mass_regular);

    std::cout << "\nEquilibrium mass per area:" << std::endl;
    std::cout << "  Pentagon-adjacent: " << final_pent << std::endl;
    std::cout << "  Regular faces:     " << final_reg << std::endl;
    std::cout << "  Ratio:             " << (final_pent / final_reg) << std::endl;
    std::cout << "  Bias:              " << ((final_pent / final_reg - 1.0) * 100.0) << "%" << std::endl;

    // Test 3: (M A)_j / A_j, the deposition flux of a unit emission flux
    // written as a matrix property, expected 1
    std::cout << "\n=== Test 3: Row Sum Analysis (M * areas) ===" << std::endl;

    Eigen::VectorXd areas_vec(n);
    for (size_t i = 0; i < n; ++i) {
        areas_vec(i) = face_areas[i];
    }

    Eigen::VectorXd weighted_row_sum = M * areas_vec;

    std::vector<double> ratio_pent, ratio_regular;
    for (size_t i = 0; i < n; ++i) {
        double ratio = weighted_row_sum(i) / face_areas[i];
        if (is_pentagon_face[i]) {
            ratio_pent.push_back(ratio);
        } else {
            ratio_regular.push_back(ratio);
        }
    }

    double r_pent = mean(ratio_pent);
    double r_reg = mean(ratio_regular);

    std::cout << "Ratio (M*areas)[j] / area[j] (should be 1.0):" << std::endl;
    std::cout << "  Pentagon-adjacent: " << r_pent << std::endl;
    std::cout << "  Regular faces:     " << r_reg << std::endl;
    std::cout << "  Pent/Reg ratio:    " << (r_pent / r_reg) << std::endl;
    std::cout << "  Bias:              " << ((r_pent / r_reg - 1.0) * 100.0) << "%" << std::endl;

    // Test 4: spread of the same ratio. Before the Sinkhorn correction
    // M[j,i] = p_ji A_j / norm_i, with norm_i = (self weight + sum_k p_ki A_k)
    // / (1 - escape_i), so (M A)_j = A_j sum_i p_ji A_i / norm_i. Nothing in
    // that construction makes the sum factor sum_i p_ji A_i / norm_i equal 1.
    std::cout << "\n=== Test 4: Effective Receiving Area ===" << std::endl;

    std::vector<double> sum_factor_pent, sum_factor_regular;
    for (size_t j = 0; j < n; ++j) {
        double sum_factor = weighted_row_sum(j) / face_areas[j];
        if (is_pentagon_face[j]) {
            sum_factor_pent.push_back(sum_factor);
        } else {
            sum_factor_regular.push_back(sum_factor);
        }
    }

    // Mean, standard deviation, minimum and maximum
    auto compute_stats = [](const std::vector<double>& v) {
        double sum = std::accumulate(v.begin(), v.end(), 0.0);
        double mean = sum / v.size();
        double var = 0;
        for (double x : v) var += (x - mean) * (x - mean);
        double std = std::sqrt(var / v.size());
        double mn = *std::min_element(v.begin(), v.end());
        double mx = *std::max_element(v.begin(), v.end());
        return std::make_tuple(mean, std, mn, mx);
    };

    auto [sf_p_mean, sf_p_std, sf_p_min, sf_p_max] = compute_stats(sum_factor_pent);
    auto [sf_r_mean, sf_r_std, sf_r_min, sf_r_max] = compute_stats(sum_factor_regular);

    std::cout << "Sum factor = sum_i[p[j,i] * A_i / norm_i] (should be 1.0):" << std::endl;
    std::cout << "  Pentagon-adjacent: mean=" << sf_p_mean << ", std=" << sf_p_std
              << ", range=[" << sf_p_min << ", " << sf_p_max << "]" << std::endl;
    std::cout << "  Regular faces:     mean=" << sf_r_mean << ", std=" << sf_r_std
              << ", range=[" << sf_r_min << ", " << sf_r_max << "]" << std::endl;

    std::cout << "\n========================================" << std::endl;
    std::cout << " Analysis Complete" << std::endl;
    std::cout << "========================================" << std::endl;

    return 0;
}
