/**
 * @file test_util.h
 * @brief Helpers shared by the exosphere test programs (header-only).
 *
 * make_icosphere builds the synthetic body of the PTMExosphereIntegration
 * tests. readPLYMesh and calculateFaceGeometry read the binary mesh that
 * ptm_thermal_sim writes and give its facet centers and areas.
 */

#ifndef PTM_EXOSPHERE_TEST_UTIL_H
#define PTM_EXOSPHERE_TEST_UTIL_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "../mesh/mesh_utils.h"

/**
 * @brief Icosphere with the given number of subdivision levels (20 x 4^levels facets).
 * @param levels Subdivision levels
 * @param radius Sphere radius, in the caller's length unit
 * @return Icosphere mesh with its vertices on the sphere.
 */
[[maybe_unused]] static ptm::Mesh make_icosphere(int levels, double radius) {
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    std::vector<std::array<double, 3>> v = {
        {-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
        {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    std::vector<std::array<int, 3>> f = {
        {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
        {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8},
        {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
    auto norm = [](std::array<double, 3> a) {
        const double r = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        return std::array<double, 3>{a[0] / r, a[1] / r, a[2] / r};
    };
    for (auto& p : v) p = norm(p);
    for (int l = 0; l < levels; ++l) {
        std::map<std::pair<int, int>, int> cache;
        auto mid = [&](int a, int b) {
            const auto key = std::make_pair(std::min(a, b), std::max(a, b));
            auto it = cache.find(key);
            if (it != cache.end()) return it->second;
            v.push_back(norm({v[a][0] + v[b][0], v[a][1] + v[b][1], v[a][2] + v[b][2]}));
            return cache[key] = static_cast<int>(v.size()) - 1;
        };
        std::vector<std::array<int, 3>> nf;
        for (const auto& tri : f) {
            const int ab = mid(tri[0], tri[1]), bc = mid(tri[1], tri[2]), ca = mid(tri[2], tri[0]);
            nf.push_back({tri[0], ab, ca});
            nf.push_back({tri[1], bc, ab});
            nf.push_back({tri[2], ca, bc});
            nf.push_back({ab, bc, ca});
        }
        f = std::move(nf);
    }
    ptm::Mesh m;
    for (auto& p : v) m.vertices.push_back({p[0] * radius, p[1] * radius, p[2] * radius});
    m.faces = f;
    return m;
}

/// Read vertices and triangles from a binary little-endian PLY with x, y, z,
/// nx, ny, nz as doubles and float latitude and longitude after each face's
/// index list. The header is read for the counts only, so another layout is
/// misread without an error. Returns false only if the file cannot be opened.
inline bool readPLYMesh(const std::string& filename,
                        std::vector<std::array<double, 3>>& vertices,
                        std::vector<std::array<int, 3>>& faces) {

    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Cannot open PLY file: " << filename << std::endl;
        return false;
    }

    // Header: element counts only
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

    // Read vertices (x, y, z, nx, ny, nz as doubles)
    vertices.resize(num_vertices);
    for (int i = 0; i < num_vertices; ++i) {
        double coords[6];
        file.read(reinterpret_cast<char*>(coords), 6 * sizeof(double));
        vertices[i] = {coords[0], coords[1], coords[2]};
    }

    // Read faces (uchar count, 3 ints, lat, lon as floats)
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
inline void calculateFaceGeometry(const std::vector<std::array<double, 3>>& vertices,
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

        // Area = |e1 x e2| / 2
        double e1[3] = {v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]};
        double e2[3] = {v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]};

        double cross[3] = {
            e1[1]*e2[2] - e1[2]*e2[1],
            e1[2]*e2[0] - e1[0]*e2[2],
            e1[0]*e2[1] - e1[1]*e2[0]
        };

        face_areas[i] = 0.5 * std::sqrt(cross[0]*cross[0] + cross[1]*cross[1] + cross[2]*cross[2]);
    }
}

#endif  // PTM_EXOSPHERE_TEST_UTIL_H
