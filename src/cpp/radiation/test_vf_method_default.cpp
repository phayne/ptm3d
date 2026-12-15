// test_vf_method_default -- the view-factor method is what the configuration
// says, at every mesh size (CPU only, a few seconds).
//
//   1. A plain configuration (radiation on, nothing said about the method)
//      builds the SPARSE view-factor matrix below and above 100,000 faces.
//      Until 2026-12 the manager switched such a run to the H-matrix above
//      100,000 faces without being asked; case 1b fails on that code.
//   2. radiation.use_hmatrix: true builds the H-matrix, and the solver that
//      solves it prints the non-standard-method warning exactly once.
//   3. A sparse solver prints no warning, and neither does the empty H-matrix
//      stub under a PTM_HMATRIX_VF_REPLACE matrix (the route that loads the
//      offline view factors): that run solves the replacement.
//
// The meshes are flat planes: every pair of faces is coplanar, so the sparse
// build finds no partner and finishes quickly even at 100,000+ faces, while
// still going through the full method selection and builder.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "../mesh/mesh_utils.h"
#include "radiation_config.h"
#include "radiation_exchange.h"

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::cout << (ok ? "  PASS  " : "  FAIL  ") << what << std::endl;
    if (!ok) ++g_fail;
}

// nx x nx unit squares in z = 0, two triangles each, counter-clockwise from
// +z, so every geometric normal is +z.
std::shared_ptr<ptm::Mesh> plane(int nx) {
    auto m = std::make_shared<ptm::Mesh>();
    for (int j = 0; j <= nx; ++j)
        for (int i = 0; i <= nx; ++i)
            m->vertices.push_back({{static_cast<double>(i), static_cast<double>(j), 0.0}});
    auto v = [nx](int i, int j) { return j * (nx + 1) + i; };
    for (int j = 0; j < nx; ++j)
        for (int i = 0; i < nx; ++i) {
            m->faces.push_back({{v(i, j), v(i + 1, j), v(i + 1, j + 1)}});
            m->faces.push_back({{v(i, j), v(i + 1, j + 1), v(i, j + 1)}});
        }
    return m;
}

std::vector<double> areas(const ptm::Mesh& m) {
    std::vector<double> a(m.faces.size());
    for (size_t f = 0; f < m.faces.size(); ++f) {
        const auto& p = m.vertices[m.faces[f][0]];
        const auto& q = m.vertices[m.faces[f][1]];
        const auto& r = m.vertices[m.faces[f][2]];
        const double e1[3] = {q[0] - p[0], q[1] - p[1], q[2] - p[2]};
        const double e2[3] = {r[0] - p[0], r[1] - p[1], r[2] - p[2]};
        const double c[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
                             e1[0] * e2[1] - e1[1] * e2[0]};
        a[f] = 0.5 * std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
    }
    return a;
}

// Runs fn with std::cerr captured; returns how often the warning was printed.
template <class Fn>
int countWarnings(Fn fn) {
    std::ostringstream cap;
    std::streambuf* old = std::cerr.rdbuf(cap.rdbuf());
    fn();
    std::cerr.rdbuf(old);
    const std::string s = cap.str();
    const std::string key = "NON-STANDARD RADIATIVE EXCHANGE";
    int n = 0;
    for (size_t p = s.find(key); p != std::string::npos; p = s.find(key, p + 1)) ++n;
    return n;
}

// Case 1: plain configuration, method selected and built by the manager.
void plainConfigIsSparse(int nx) {
    auto mesh = plane(nx);
    const size_t n = mesh->faces.size();
    radiation::RadiationConfig cfg;   // defaults: nothing said about the method
    cfg.enabled = true;
    radiation::RadiationExchangeManager mgr(mesh, cfg);
    mgr.setEmissivity(0.95);
    const bool ok = mgr.computeViewFactorsOnly();
    std::ostringstream w;
    w << "plain config, " << n << " faces (" << (n > 100000 ? "above" : "below")
      << " 100,000): sparse matrix built, no H-matrix";
    check(ok && mgr.getHMatrixViewFactors() == nullptr &&
              mgr.getViewFactorMatrix().numRows() == n,
          w.str());
}

}  // namespace

int main() {
    std::cout << "test_vf_method_default: view-factor method selection (CPU)" << std::endl;
    if (std::getenv("PTM_HMATRIX_VF_REPLACE")) {
        std::cerr << "unset PTM_HMATRIX_VF_REPLACE before running this test" << std::endl;
        return 2;
    }

    // 1a/1b: below and above the old 100,000-face switch.
    plainConfigIsSparse(100);   // 20,000 faces
    plainConfigIsSparse(225);   // 101,250 faces

    // 2: explicit opt-in builds the H-matrix; its solver warns once.
    auto mesh = plane(40);      // 3,200 faces
    const std::vector<double> a = areas(*mesh);
    const std::vector<double> eps(a.size(), 0.95);
    {
        radiation::RadiationConfig cfg;
        cfg.enabled = true;
        cfg.use_hmatrix = true;
        radiation::RadiationExchangeManager mgr(mesh, cfg);
        mgr.setEmissivity(0.95);
        const bool ok = mgr.computeViewFactorsOnly();
        check(ok && mgr.getHMatrixViewFactors() != nullptr,
              "use_hmatrix: true, 3,200 faces: H-matrix built");
        if (mgr.getHMatrixViewFactors()) {
            const int nw = countWarnings([&] {
                radiation::RadiositySolver s(*mgr.getHMatrixViewFactors(), eps, a);
            });
            check(nw == 1, "H-matrix solver prints the non-standard warning once (printed " +
                               std::to_string(nw) + ")");
        }
    }

    // 3a: a sparse solver does not warn.
    {
        radiation::RadiationConfig cfg;
        cfg.enabled = true;
        radiation::RadiationExchangeManager mgr(mesh, cfg);
        mgr.setEmissivity(0.95);
        mgr.computeViewFactorsOnly();
        const int nw = countWarnings([&] {
            radiation::RadiositySolver s(mgr.getViewFactorMatrix(), eps, a);
        });
        check(nw == 0, "sparse solver prints no warning (printed " + std::to_string(nw) + ")");
    }

    // 3b: empty H-matrix stub + PTM_HMATRIX_VF_REPLACE: the replacement is
    // solved, so no warning. Files as make_empty_vf / the offline assembler
    // write them (an empty CSR is a valid replacement).
    {
        char dir[] = "/tmp/test_vf_method_default.XXXXXX";
        if (!mkdtemp(dir)) { std::perror("mkdtemp"); return 2; }
        const std::string stub = std::string(dir) + "/stub.vf";
        const std::string csr = std::string(dir) + "/empty.csr";
        const uint64_t n = a.size();
        {
            std::ofstream f(stub, std::ios::binary);
            const uint32_t magic = 0x484D4154, ver = 2;   // "HMAT" v2, 0 blocks
            f.write(reinterpret_cast<const char*>(&magic), 4);
            f.write(reinterpret_cast<const char*>(&ver), 4);
            f.write(reinterpret_cast<const char*>(&n), 8);
            f.write(reinterpret_cast<const char*>(&n), 8);
            const char zeros[56] = {0};
            f.write(zeros, 80 - 24);
        }
        {
            double geomhash = 0.0;   // the solver's mesh-identity hash
            for (size_t i = 0; i < n; ++i) geomhash += a[i] + static_cast<double>(i + 1) * a[i] * 1e-9;
            std::ofstream f(csr, std::ios::binary);
            const int32_t nn = static_cast<int32_t>(n);
            const int64_t nnz = 0;
            f.write(reinterpret_cast<const char*>(&nn), 4);
            f.write(reinterpret_cast<const char*>(&geomhash), 8);
            const std::vector<int64_t> indptr(n + 1, 0);
            f.write(reinterpret_cast<const char*>(indptr.data()),
                    static_cast<std::streamsize>(indptr.size() * sizeof(int64_t)));
            f.write(reinterpret_cast<const char*>(&nnz), 8);
        }
        radiation::HMatrixViewFactor h;
        const bool loaded = h.readBinary(stub);
        setenv("PTM_HMATRIX_VF_REPLACE", csr.c_str(), 1);
        bool replaced = false;
        const int nw = countWarnings([&] {
            radiation::RadiositySolver s(h, eps, a);
            replaced = s.vfReplaceActive();
        });
        unsetenv("PTM_HMATRIX_VF_REPLACE");
        check(loaded && replaced && nw == 0,
              "empty H-matrix stub + PTM_HMATRIX_VF_REPLACE: replacement solved, no warning "
              "(printed " + std::to_string(nw) + ")");
        std::remove(stub.c_str());
        std::remove(csr.c_str());
        rmdir(dir);
    }

    std::cout << (g_fail == 0 ? "test_vf_method_default: PASSED" : "test_vf_method_default: FAILED")
              << std::endl;
    return g_fail == 0 ? 0 : 1;
}
