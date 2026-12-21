/**
 * @file test_vf_cluster_cull.cpp
 * @brief Test that the sparse view-factor build has no cluster cull by default
 *        and that an explicit request for it warns once (CPU only, seconds).
 *
 * The cluster cull drops candidate pairs on the mean normals of octree leaves,
 * not of the faces, so on rough terrain it drops pairs of faces that see each
 * other. The mesh here is a rough plane, so the cull has pairs to drop.
 * Case 1: the default RadiationConfig, and the parser default, have the cull
 * off. Case 2: the matrix built with the default configuration equals the one
 * built with use_cluster_cull false, entry for entry and bit for bit, and
 * neither build prints the warning. Case 3: use_cluster_cull true gives a
 * different matrix with fewer entries and prints the warning once. Case 4: a
 * second build with the cull on in the same process prints no second warning.
 */

#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../mesh/mesh_utils.h"
#include "../tools/config_parser.h"
#include "radiation_config.h"
#include "radiation_exchange.h"

namespace {

int g_fail = 0;

/// Print one check result and count a failure.
void check(bool ok, const std::string& what) {
    std::cout << (ok ? "  PASS  " : "  FAIL  ") << what << std::endl;
    if (!ok) ++g_fail;
}

/// nx x nx squares of side 1 m, two triangles each, at a height of 1000 m
/// plus a uniform random offset in [-amp, amp] at every vertex. The view-factor
/// builder takes outward to be away from the origin, so the plane sits above it
/// and every normal points to +z. The offsets come from mt19937, whose output
/// is fixed by the standard, so the mesh is the same on every platform.
std::shared_ptr<ptm::Mesh> roughPlane(int nx, double amp, uint32_t seed) {
    auto m = std::make_shared<ptm::Mesh>();
    std::mt19937 g(seed);
    for (int j = 0; j <= nx; ++j)
        for (int i = 0; i <= nx; ++i) {
            const double u = static_cast<double>(g()) / 4294967296.0;   // [0, 1)
            m->vertices.push_back({{static_cast<double>(i), static_cast<double>(j),
                                    1000.0 + amp * (2.0 * u - 1.0)}});
        }
    auto v = [nx](int i, int j) { return j * (nx + 1) + i; };
    for (int j = 0; j < nx; ++j)
        for (int i = 0; i < nx; ++i) {
            m->faces.push_back({{v(i, j), v(i + 1, j), v(i + 1, j + 1)}});
            m->faces.push_back({{v(i, j), v(i + 1, j + 1), v(i, j + 1)}});
        }
    return m;
}

/// Build the sparse matrix of mesh under cfg, with std::cerr captured. Returns
/// the CSR arrays and the number of cluster-cull warnings printed.
struct Built {
    bool ok = false;
    std::vector<int64_t> row_ptrs;
    std::vector<int> cols;
    std::vector<double> vals;
    int warnings = 0;
};

Built build(const std::shared_ptr<ptm::Mesh>& mesh, const radiation::RadiationConfig& cfg) {
    Built b;
    std::ostringstream cap;
    std::streambuf* old = std::cerr.rdbuf(cap.rdbuf());
    {
        radiation::RadiationExchangeManager mgr(mesh, cfg);
        mgr.setEmissivity(0.95);
        b.ok = mgr.computeViewFactorsOnly();
        const auto& F = mgr.getViewFactorMatrix();
        b.row_ptrs = F.rowPointers();
        b.cols = F.colIndices();
        b.vals = F.values();
    }
    std::cerr.rdbuf(old);
    const std::string s = cap.str();
    const std::string key = "APPROXIMATE CLUSTER CULL";
    for (size_t p = s.find(key); p != std::string::npos; p = s.find(key, p + 1)) ++b.warnings;
    return b;
}

/// True if the two matrices have the same structure and bitwise equal values.
bool identical(const Built& a, const Built& b) {
    return a.row_ptrs == b.row_ptrs && a.cols == b.cols && a.vals.size() == b.vals.size() &&
           (a.vals.empty() ||
            std::memcmp(a.vals.data(), b.vals.data(), a.vals.size() * sizeof(double)) == 0);
}

}  // namespace

int main() {
    std::cout << "test_vf_cluster_cull: cluster cull off by default (CPU)" << std::endl;

    // 1: both places the default is set
    {
        radiation::RadiationConfig rc;
        ptm::SimulationConfig sc;
        check(!rc.use_cluster_cull, "RadiationConfig default: use_cluster_cull false");
        check(!sc.radiation.use_cluster_cull, "parser default: radiation.use_cluster_cull false");
    }

    auto mesh = roughPlane(40, 0.5, 20261221u);   // 3,200 faces
    radiation::RadiationConfig dflt;
    dflt.enabled = true;
    radiation::RadiationConfig off = dflt;
    off.use_cluster_cull = false;
    radiation::RadiationConfig on = dflt;
    on.use_cluster_cull = true;

    // 2: default and explicit false give the same matrix, with no warning
    const Built bd = build(mesh, dflt);
    const Built bf = build(mesh, off);
    check(bd.ok && bf.ok && !bd.vals.empty(),
          "default and false builds succeed (" + std::to_string(bd.vals.size()) + " entries)");
    check(identical(bd, bf), "default matrix equals the use_cluster_cull false matrix bit for bit");
    check(bd.warnings == 0 && bf.warnings == 0,
          "no cluster-cull warning without the cull (printed " +
              std::to_string(bd.warnings + bf.warnings) + ")");

    // 3: explicit true drops pairs and warns once
    const Built bt = build(mesh, on);
    check(bt.ok && !identical(bt, bd),
          "use_cluster_cull true gives a different matrix (" + std::to_string(bt.vals.size()) +
              " entries)");
    check(bt.vals.size() < bd.vals.size(), "use_cluster_cull true stores fewer entries");
    check(bt.warnings == 1,
          "use_cluster_cull true prints the warning once (printed " +
              std::to_string(bt.warnings) + ")");

    // 4: once per process
    const Built bt2 = build(mesh, on);
    check(bt2.ok && identical(bt2, bt) && bt2.warnings == 0,
          "second build with the cull on: same matrix, no second warning (printed " +
              std::to_string(bt2.warnings) + ")");

    std::cout << (g_fail == 0 ? "test_vf_cluster_cull: PASSED" : "test_vf_cluster_cull: FAILED")
              << std::endl;
    return g_fail == 0 ? 0 : 1;
}
