/**
 * @file vf_dump_sparse.cpp
 * @brief Command-line tool: build the in-engine sparse view-factor matrix
 *        (ViewFactorCalculator) for a mesh and write it as a CSR file.
 *
 * The file has the layout written by tools/vf_referee/assemble_vf.py, so
 * tools/vf_referee/test_vf_cross_agreement.py can compare the two matrices
 * entry by entry on the same mesh:
 *
 *     int32    N
 *     float64  geomhash = sum(A) + 1e-9 sum(A_i (i+1))
 *     int64    indptr[N + 1]
 *     int64    nnz
 *     int32    cols[nnz]
 *     float32  data[nnz]           F_ij, not A_i F_ij
 *
 * Row i holds F_ij for the faces j that face i sees, as in ViewFactorMatrix.
 *
 * The mesh must be a binary little-endian PLY with three float64 vertex
 * properties and triangular faces with int32 indices. Normals follow the
 * winding, cross(v1 - v0, v2 - v0), as in assemble_vf.py and mc_ref_pp, and
 * are not reoriented. MeshUtils is not used because it turns normals away from
 * the mesh centroid, which flips faces on a mesh that is not star-shaped. The
 * scene is built in mesh coordinates, not recentered.
 *
 * Neighbor selection differs from a run. By default every face is a candidate
 * neighbor (max_neighbors = N, adaptive_neighbors off), so the matrix is not
 * truncated. A run uses the adaptive selector, which stops at
 * captured_energy_target (0.95 by default) and so recovers about 95% of a
 * closed-form row sum. --adaptive-neighbors turns the selector on.
 *
 * Usage:
 *   vf_dump_sparse <mesh.ply> <out.csr> [--quad-order M]
 *                  [--visibility-threshold X] [--window-factor X]
 *                  [--max-neighbors N] [--adaptive-neighbors] [--quiet]
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <embree4/rtcore.h>

#include "../mesh/mesh_utils.h"
#include "radiation_config.h"
#include "view_factor.h"

namespace {

[[noreturn]] void fail(const std::string& msg) {
    std::cerr << "FATAL: " << msg << "\n";
    std::exit(1);
}

/// Read a binary little-endian PLY with three float64 vertex properties. Any
/// other format or vertex layout, a truncated file, or a non-triangle face
/// stops the program with an error. Faces are read as a uchar count and int32
/// indices without checking the declared face property types.
std::shared_ptr<ptm::Mesh> readBinaryPly(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail("cannot open " + path);

    std::string line;
    if (!std::getline(f, line) || line.substr(0, 3) != "ply")
        fail(path + " is not a PLY file");

    size_t nv = 0, nf = 0;
    bool little = false, have_format = false;
    int vprops = 0;
    bool vprops_double = true;
    std::string elem;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line == "end_header") break;
        if (line.rfind("format", 0) == 0) {
            have_format = true;
            little = line.find("binary_little_endian") != std::string::npos;
            if (!little)
                fail(path + ": only binary_little_endian is supported; convert it first");
        } else if (line.rfind("element vertex", 0) == 0) {
            nv = std::strtoul(line.c_str() + 14, nullptr, 10);
            elem = "v";
        } else if (line.rfind("element face", 0) == 0) {
            nf = std::strtoul(line.c_str() + 12, nullptr, 10);
            elem = "f";
        } else if (line.rfind("property", 0) == 0 && elem == "v") {
            ++vprops;
            if (line.find("double") == std::string::npos) vprops_double = false;
        }
    }
    if (!have_format) fail(path + ": no format line");
    if (nv == 0 || nf == 0) fail(path + ": zero vertices or faces");
    if (vprops != 3 || !vprops_double)
        fail(path + ": expected exactly 3 double vertex properties (x, y, z), got " +
             std::to_string(vprops) + (vprops_double ? " double" : " with a non-double"));

    auto mesh = std::make_shared<ptm::Mesh>();
    mesh->vertices.resize(nv);
    for (size_t i = 0; i < nv; ++i) {
        double xyz[3];
        f.read(reinterpret_cast<char*>(xyz), sizeof(xyz));
        if (!f) fail(path + ": truncated vertex block");
        mesh->vertices[i] = {{xyz[0], xyz[1], xyz[2]}};
    }
    mesh->faces.resize(nf);
    for (size_t i = 0; i < nf; ++i) {
        unsigned char c = 0;
        int32_t idx[3];
        f.read(reinterpret_cast<char*>(&c), 1);
        f.read(reinterpret_cast<char*>(idx), sizeof(idx));
        if (!f) fail(path + ": truncated face block");
        if (c != 3) fail(path + ": face " + std::to_string(i) + " has " +
                         std::to_string(int(c)) + " vertices; must be triangulated");
        mesh->faces[i] = {{idx[0], idx[1], idx[2]}};
    }
    return mesh;
}

/// Set the face centroids and winding normals of m (not reoriented) and return
/// the face areas [m^2]. A zero-area face stops the program with an error.
std::vector<double> computeFaceData(ptm::Mesh& m) {
    const size_t nf = m.faces.size();
    m.face_centers.resize(nf);
    m.face_normals.resize(nf);
    std::vector<double> areas(nf);
    for (size_t i = 0; i < nf; ++i) {
        const auto& v0 = m.vertices[m.faces[i][0]];
        const auto& v1 = m.vertices[m.faces[i][1]];
        const auto& v2 = m.vertices[m.faces[i][2]];
        m.face_centers[i] = {{(v0[0] + v1[0] + v2[0]) / 3.0,
                              (v0[1] + v1[1] + v2[1]) / 3.0,
                              (v0[2] + v1[2] + v2[2]) / 3.0}};
        const double e1[3] = {v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]};
        const double e2[3] = {v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]};
        double n[3] = {e1[1] * e2[2] - e1[2] * e2[1],
                       e1[2] * e2[0] - e1[0] * e2[2],
                       e1[0] * e2[1] - e1[1] * e2[0]};
        const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (!(len > 0.0)) fail("degenerate face " + std::to_string(i) + " (zero area)");
        areas[i] = 0.5 * len;
        m.face_normals[i] = {{n[0] / len, n[1] / len, n[2] / len}};
    }
    return areas;
}

/// Embree scene of m in mesh coordinates (float32 vertices).
RTCScene makeScene(RTCDevice dev, const ptm::Mesh& m) {
    RTCScene scene = rtcNewScene(dev);
    RTCGeometry g = rtcNewGeometry(dev, RTC_GEOMETRY_TYPE_TRIANGLE);
    const size_t nv = m.vertices.size(), nf = m.faces.size();
    float* vb = static_cast<float*>(rtcSetNewGeometryBuffer(
        g, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, 3 * sizeof(float), nv));
    for (size_t i = 0; i < nv; ++i)
        for (int k = 0; k < 3; ++k) vb[3 * i + k] = static_cast<float>(m.vertices[i][k]);
    unsigned* ib = static_cast<unsigned*>(rtcSetNewGeometryBuffer(
        g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 3 * sizeof(unsigned), nf));
    for (size_t i = 0; i < nf; ++i)
        for (int k = 0; k < 3; ++k) ib[3 * i + k] = static_cast<unsigned>(m.faces[i][k]);
    rtcCommitGeometry(g);
    rtcAttachGeometry(scene, g);
    rtcReleaseGeometry(g);
    rtcCommitScene(scene);
    return scene;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mesh_path, out_path;
    int quad_order = -1;
    int max_neighbors = -1;
    bool adaptive = false;
    bool quiet = false;
    double vis_threshold = -1.0, window_factor = -1.0;

    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* what) -> std::string {
            if (i + 1 >= argc) fail(std::string(what) + " expects a value");
            return argv[++i];
        };
        if (a == "--quad-order") quad_order = std::stoi(need("--quad-order"));
        else if (a == "--visibility-threshold") vis_threshold = std::stod(need("--visibility-threshold"));
        else if (a == "--window-factor") window_factor = std::stod(need("--window-factor"));
        // --ns-threshold set a different quantity, Ns = r / (A_i A_j)^(1/4),
        // so it is refused rather than mapped onto --window-factor
        else if (a == "--ns-threshold")
            fail("--ns-threshold was removed with adaptive_ns_threshold (2026-08-23). "
                 "The near/far switch is now r < w (sqrt(A_i) + sqrt(A_j)); use "
                 "--window-factor w. They are NOT the same number: the old default 5 "
                 "corresponds to w = 2.5 on an equal-area pair only.");
        else if (a == "--max-neighbors") max_neighbors = std::stoi(need("--max-neighbors"));
        else if (a == "--adaptive-neighbors") adaptive = true;
        else if (a == "--quiet") quiet = true;
        else if (a.rfind("--", 0) == 0) fail("unknown option " + a);
        else pos.push_back(a);
    }
    if (pos.size() != 2) {
        std::cerr << "usage: vf_dump_sparse <mesh.ply> <out.csr> [--quad-order M]\n"
                     "       [--visibility-threshold X] [--window-factor X]\n"
                     "       [--max-neighbors N] [--adaptive-neighbors] [--quiet]\n";
        return 2;
    }
    mesh_path = pos[0];
    out_path = pos[1];

    auto mesh = readBinaryPly(mesh_path);
    const std::vector<double> areas = computeFaceData(*mesh);
    const size_t n = mesh->faces.size();

    radiation::RadiationConfig cfg;                 // RadiationConfig defaults, then:
    cfg.adaptive_neighbors = adaptive;
    cfg.max_neighbors = (max_neighbors > 0) ? max_neighbors : static_cast<int>(n);
    cfg.search_radius_factor = 1000.0;              // the extent-based radius already
                                                    // covers the mesh, this is a margin
    cfg.verbose = false;
    if (quad_order > 0) {
        if (quad_order > radiation::kMaxConfigNearFieldQuadOrder)
            fail("--quad-order must be 1.." +
                 std::to_string(radiation::kMaxConfigNearFieldQuadOrder));
        cfg.nearfield_quadrature_order = quad_order;
    }
    if (vis_threshold >= 0.0) cfg.visibility_threshold = vis_threshold;
    if (window_factor >= 0.0) cfg.nearfield_window_factor = window_factor;

    if (!quiet) {
        std::cout << "[vf_dump_sparse] " << mesh_path << ": " << n << " faces, "
                  << mesh->vertices.size() << " vertices\n"
                  << "[vf_dump_sparse] nearfield_quadrature_order="
                  << cfg.nearfield_quadrature_order
                  << "  nearfield_window_factor=" << cfg.nearfield_window_factor
                  << "  visibility_threshold=" << cfg.visibility_threshold
                  << "  adaptive_neighbors=" << (cfg.adaptive_neighbors ? "true" : "false")
                  << "  max_neighbors=" << cfg.max_neighbors << "\n";
    }

    RTCDevice dev = rtcNewDevice(nullptr);
    RTCScene scene = makeScene(dev, *mesh);
    radiation::ViewFactorMatrix F;
    {
        radiation::ViewFactorCalculator calc(mesh, dev, scene, cfg);
        F = calc.computeAll();
        calc.reportNearFieldBoundClamps();
    }
    rtcReleaseScene(scene);
    rtcReleaseDevice(dev);

    if (F.numRows() != n)
        fail("calculator returned " + std::to_string(F.numRows()) + " rows for " +
             std::to_string(n) + " faces");

    // Flatten to the assembler's CSR layout.
    std::vector<int64_t> indptr(n + 1, 0);
    std::vector<int32_t> out_cols;
    std::vector<float> out_data;
    std::vector<int> cols;
    std::vector<double> vals;
    double max_rowsum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        F.getRow(static_cast<int>(i), cols, vals);
        // Columns in ascending order within each row, so a reader can search
        // a row by bisection
        std::vector<size_t> order(cols.size());
        for (size_t k = 0; k < order.size(); ++k) order[k] = k;
        std::sort(order.begin(), order.end(),
                  [&](size_t a, size_t b) { return cols[a] < cols[b]; });
        double rs = 0.0;
        for (size_t k : order) {
            out_cols.push_back(cols[k]);
            out_data.push_back(static_cast<float>(vals[k]));
            rs += vals[k];
        }
        max_rowsum = std::max(max_rowsum, rs);
        indptr[i + 1] = static_cast<int64_t>(out_cols.size());
    }

    // Same geomhash formula as assemble_vf.py, so a comparison of matrices
    // for two different meshes fails on the hash
    double area_sum = 0.0, weighted = 0.0;
    for (size_t i = 0; i < n; ++i) {
        area_sum += areas[i];
        weighted += areas[i] * static_cast<double>(i + 1);
    }
    const double geomhash = area_sum + weighted * 1e-9;

    std::ofstream out(out_path, std::ios::binary);
    if (!out) fail("cannot write " + out_path);
    const int32_t n32 = static_cast<int32_t>(n);
    const int64_t nnz = static_cast<int64_t>(out_cols.size());
    out.write(reinterpret_cast<const char*>(&n32), sizeof(n32));
    out.write(reinterpret_cast<const char*>(&geomhash), sizeof(geomhash));
    out.write(reinterpret_cast<const char*>(indptr.data()),
              static_cast<std::streamsize>(indptr.size() * sizeof(int64_t)));
    out.write(reinterpret_cast<const char*>(&nnz), sizeof(nnz));
    out.write(reinterpret_cast<const char*>(out_cols.data()),
              static_cast<std::streamsize>(out_cols.size() * sizeof(int32_t)));
    out.write(reinterpret_cast<const char*>(out_data.data()),
              static_cast<std::streamsize>(out_data.size() * sizeof(float)));
    out.close();
    if (!out) fail("write failed on " + out_path);

    if (!quiet) {
        std::cout << "[vf_dump_sparse] wrote " << out_path << "  nnz=" << nnz
                  << "  max row sum=" << max_rowsum << "  geomhash=" << geomhash << "\n";
    }
    return 0;
}
