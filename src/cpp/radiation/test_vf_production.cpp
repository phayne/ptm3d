/**
 * @file test_vf_production.cpp
 * @brief Closed-form checks on the in-engine view-factor builders.
 *
 * Small meshes whose view factors are known in closed form are passed through
 * radiation::ViewFactorCalculator, the sparse view-factor builder that
 * ptm_thermal_sim uses unless radiation.use_hmatrix or
 * radiation.use_monte_carlo_vf selects another, with Embree occlusion.
 * test_bowl_crater does not call this builder: it fills its matrix from its own
 * centroid kernel. The offline sweep and assembler (tools/vf_referee/mc_ref_pp.cpp
 * and assemble_vf.py) are checked separately by
 * tools/vf_referee/test_vf_assembler_gate.py. The program prints what it does
 * not cover.
 *
 * In the output, M1 is the centroid kernel F_ij = A_j cos_i cos_j / (pi r^2)
 * and M2 the near-field quadrature (radiation::nearFieldPairIntegral). The
 * arm-M verdict tags [M0] to [M3] are unrelated labels.
 *
 * Arms on the sparse builder:
 *
 *   [I] Spherical cap of depth d and rim radius r. The terrain view factor is
 *       the same at every point of the cap, f = d^2/(d^2 + r^2), and
 *       F_sky = 1 - f (Ingersoll et al., 1992), so every face must reproduce
 *       f. The 1% tolerance applies to the terrain view factor. Referenced to
 *       F_sky the same absolute error is smaller by f/(1 - f).
 *
 *   [D] Coaxial parallel disks of radii r1 and r2 at separation L, with the
 *       exact configuration factor
 *           X = r1/L, Y = r2/L, S = 1 + (1 + Y^2)/X^2,
 *           F_12 = (S - sqrt(S^2 - 4 (r2/r1)^2))/2.
 *       Most of each disk's view is sky, so F_12 is not constrained by closure
 *       and a scale error on the view factors cannot be hidden by a row-sum cap
 *       or a symmetrization. The area-weighted mean row sum over disk 1 is
 *       F_12 by definition.
 *
 *   [T] Two perpendicular unit squares sharing an edge, as 2 + 2 triangles,
 *       with A_1 F_12 = 0.20004378 (Howell, configuration factor C-14). The
 *       kernel is singular on the shared edge, and the error of a fixed-order
 *       area quadrature falls only as 1/m, so the arm checks a band on the
 *       ratio to the closed form, not an accuracy tolerance. It prints the
 *       refinement table. In arms I and D the faces that share an edge are
 *       coplanar (disks) or nearly so (cap), so they do not test this
 *       singularity.
 *
 *   [W] Two triangles sharing an edge at a closing dihedral angle: the bound
 *       F_ij <= 1.
 *
 *   [R] Reciprocity A_i F_ij = A_j F_ji. ViewFactorCalculator::computeSubset
 *       computes each (i, j) on its own and never symmetrizes, so the identity
 *       holds only if the kernel, the areas and the occlusion agree in both
 *       directions.
 *
 *   [S] Row sums sum_j F_ij <= 1. Necessary but not sufficient: a matrix with
 *       every entry twice too large can pass it. A row sum above 1 creates
 *       energy.
 *
 * Arms on the two other in-engine builders, which run only when selected:
 *
 *   [H] The H-matrix builder (radiation.use_hmatrix), hierarchical blocks with
 *       low-rank compression: closed form, reciprocity, row sums, the wedge
 *       bound and agreement with the sparse builder, with compression on and off.
 *   [U] The H-matrix builder's dependence on its block decomposition: a near
 *       pair must get the same view factor in whichever block it lands.
 *   [M] The Monte Carlo ray-gather builder (radiation.use_monte_carlo_vf):
 *       closed form, reciprocity and near-field agreement with the sparse builder.
 *
 * These arms detect regressions in those builders. They do not make either one
 * a substitute for the sparse view-factor matrix, which is the standard method.
 *
 * The sparse builder runs in two configurations. No truncation
 * (adaptive_neighbors = false, max_neighbors = n_faces, as ptm_thermal_sim sets
 * with --rad-max-neighbors N) isolates the estimator, the occlusion and the
 * storage threshold, and has tight tolerances. The defaults (RadiationConfig{}:
 * adaptive_neighbors = true, captured_energy_target = 0.95, max_neighbors = 500)
 * stop the neighbor selection at 95% of the ranked radiative potential, so the
 * disk arm reads a few percent low there. It is checked against a band whose
 * upper edge rejects a factor-of-two error.
 *
 * Negative controls show that the checks can fail. They perturb the assembled
 * matrix after the calculator returns, print a banner, and their verdicts
 * describe the checks, not the builder. Arms H, U and M are skipped under them.
 *
 *   PTM_VFGATE_INJECT_SCALE=x    multiply every far-field entry (pairs outside
 *                                radiation::isNearFieldPair) by x
 *   PTM_VFGATE_INJECT_RECIP=x    multiply one entry by x, breaking reciprocity
 *                                for that pair
 *   --tol-ingersoll, --tol-disk  set a tolerance below the residual
 *
 * Usage: test_vf_production [--refine] [--quad-order M]
 *            [--tol-ingersoll PCT] [--tol-disk PCT] [--tol-perface PCT]
 *            [--tol-recip X] [--tol-recip-mass X] [--tol-recip-near X]
 *            [--tol-touch-lo X] [--tol-touch-hi X] [--band-lo X] [--band-hi X]
 *            [--tol-hmat-ingersoll PCT] [--tol-hmat-agree X]
 *            [--tol-hmat-recip-mass X] [--tol-hmat-mass X]
 *            [--tol-unify-near X] [--tol-unify-mass X] [--min-cross-near N]
 * PCT is a percentage and X a fraction or ratio.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include <embree4/rtcore.h>

#include "../mesh/mesh_utils.h"
#include "hmatrix_view_factor.h"
#include "mc_view_factor.h"
#include "radiation_config.h"
#include "view_factor.h"

namespace {

constexpr double PI = 3.14159265358979323846;

// ---------------------------------------------------------------------------
// closed forms
// ---------------------------------------------------------------------------

/// Terrain view factor f = d^2/(d^2 + r_rim^2) of a spherical-cap crater of depth d
/// and rim radius r_rim, the same at every point of the cap (Ingersoll et al., 1992).
double ingersollTerrainVF(double d, double r_rim) {
    return (d * d) / (d * d + r_rim * r_rim);
}

/// Configuration factor F_12 from rectangle 1 (l x w) to rectangle 2 (l x h),
/// perpendicular with a common edge of length l. Exact (Howell, "A Catalog of
/// Radiation Heat Transfer Configuration Factors", C-14).
double perpendicularRectF12(double l, double w, double h) {
    const double W = w / l;
    const double H = h / l;
    const double W2 = W * W, H2 = H * H;
    const double t = W * std::atan(1.0 / W) + H * std::atan(1.0 / H) -
                     std::sqrt(H2 + W2) * std::atan(1.0 / std::sqrt(H2 + W2));
    const double A = (1.0 + W2) * (1.0 + H2) / (1.0 + W2 + H2);
    const double B = std::pow(W2 * (1.0 + W2 + H2) / ((1.0 + W2) * (W2 + H2)), W2);
    const double C = std::pow(H2 * (1.0 + H2 + W2) / ((1.0 + H2) * (H2 + W2)), H2);
    return (t + 0.25 * std::log(A * B * C)) / (PI * W);
}

/// Configuration factor F_12 from a disk of radius r1 to a coaxial parallel disk of
/// radius r2 at separation L. Exact.
double coaxialDiskF12(double r1, double r2, double L) {
    const double R1 = r1 / L;
    const double R2 = r2 / L;
    const double S = 1.0 + (1.0 + R2 * R2) / (R1 * R1);
    const double disc = S * S - 4.0 * (r2 / r1) * (r2 / r1);
    return 0.5 * (S - std::sqrt(disc));
}

// ---------------------------------------------------------------------------
// Test geometry, built as ptm::Mesh and traced through a committed Embree scene
// ---------------------------------------------------------------------------

/// A test mesh with its face areas and a group label per face.
struct BuiltMesh {
    std::shared_ptr<ptm::Mesh> mesh;
    std::vector<double> areas;
    std::vector<int> group;   // 0 or 1: the two disks, squares or wedge triangles (0 on a cap)
};

/// Fill the face centroids, unit normals and areas. With radial_from_ref each
/// normal is turned toward inward_ref (the sphere center of a cap), otherwise
/// the winding normal is kept.
void finalizeMesh(BuiltMesh& b, const std::array<double, 3>& inward_ref, bool radial_from_ref) {
    auto& m = *b.mesh;
    const size_t nf = m.faces.size();
    m.face_centers.resize(nf);
    m.face_normals.resize(nf);
    b.areas.resize(nf);
    for (size_t i = 0; i < nf; ++i) {
        const auto& v0 = m.vertices[m.faces[i][0]];
        const auto& v1 = m.vertices[m.faces[i][1]];
        const auto& v2 = m.vertices[m.faces[i][2]];
        std::array<double, 3> c = {{(v0[0] + v1[0] + v2[0]) / 3.0,
                                    (v0[1] + v1[1] + v2[1]) / 3.0,
                                    (v0[2] + v1[2] + v2[2]) / 3.0}};
        m.face_centers[i] = c;
        const std::array<double, 3> e1 = {{v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]}};
        const std::array<double, 3> e2 = {{v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]}};
        std::array<double, 3> n = {{e1[1] * e2[2] - e1[2] * e2[1],
                                    e1[2] * e2[0] - e1[0] * e2[2],
                                    e1[0] * e2[1] - e1[1] * e2[0]}};
        const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        b.areas[i] = 0.5 * len;
        for (int k = 0; k < 3; ++k) n[k] /= (len > 0.0 ? len : 1.0);
        if (radial_from_ref) {
            // Spherical cap: the surface normal points at the sphere center.
            const std::array<double, 3> to_ref = {{inward_ref[0] - c[0],
                                                   inward_ref[1] - c[1],
                                                   inward_ref[2] - c[2]}};
            if (n[0] * to_ref[0] + n[1] * to_ref[1] + n[2] * to_ref[2] < 0.0)
                for (int k = 0; k < 3; ++k) n[k] = -n[k];
        }
        m.face_normals[i] = n;
    }
}

/// Spherical cap of depth d = dd * diameter, with the rim in the plane z = 0, the
/// floor center at z = -d and normals toward the sphere center, valid for
/// dd <= 0.5. Rings are spaced evenly in polar angle, n_az vertices each. There
/// is no flat apron outside the rim: an apron (as in bowl_crater_ptm.cpp) breaks
/// the uniform sky view factor near the rim, and arm I scores every face.
BuiltMesh buildSphericalCap(double dd, double diameter, int n_rings, int n_az) {
    const double d = dd * diameter;
    const double r_rim = 0.5 * diameter;
    const double R = (r_rim * r_rim + d * d) / (2.0 * d);
    const double z_c = R - d;                       // sphere center, above the rim plane
    const double theta_max = std::asin(r_rim / R);

    BuiltMesh b;
    b.mesh = std::make_shared<ptm::Mesh>();
    auto& V = b.mesh->vertices;
    auto& F = b.mesh->faces;

    V.push_back({{0.0, 0.0, -d}});
    for (int k = 1; k <= n_rings; ++k) {
        const double th = theta_max * k / n_rings;
        const double rho = R * std::sin(th);
        const double z = z_c - R * std::cos(th);
        for (int j = 0; j < n_az; ++j) {
            const double phi = 2.0 * PI * j / n_az;
            V.push_back({{rho * std::cos(phi), rho * std::sin(phi), z}});
        }
    }
    for (int j = 0; j < n_az; ++j)
        F.push_back({{0, 1 + j, 1 + (j + 1) % n_az}});
    for (int k = 1; k < n_rings; ++k) {
        const int bi = 1 + (k - 1) * n_az, bo = 1 + k * n_az;
        for (int j = 0; j < n_az; ++j) {
            const int j1 = (j + 1) % n_az;
            F.push_back({{bi + j, bo + j, bo + j1}});
            F.push_back({{bi + j, bo + j1, bi + j1}});
        }
    }
    b.group.assign(F.size(), 0);
    finalizeMesh(b, {{0.0, 0.0, z_c}}, true);
    return b;
}

/// Two coaxial disks with equal-area rings: radius r1 at z = 0 facing +z
/// (group 0) and radius r2 at z = L facing -z (group 1).
BuiltMesh buildCoaxialDisks(double r1, double r2, double L, int n_rings, int n_az) {
    BuiltMesh b;
    b.mesh = std::make_shared<ptm::Mesh>();
    auto& V = b.mesh->vertices;
    auto& F = b.mesh->faces;

    for (int disk = 0; disk < 2; ++disk) {
        const double rad = (disk == 0) ? r1 : r2;
        const double z = (disk == 0) ? 0.0 : L;
        const int base = static_cast<int>(V.size());
        const size_t f0 = F.size();
        V.push_back({{0.0, 0.0, z}});
        std::vector<int> ring_start;
        for (int k = 1; k <= n_rings; ++k) {
            ring_start.push_back(static_cast<int>(V.size()));
            // Equal-area rings so no facet dominates the area weighting.
            const double rk = rad * std::sqrt(static_cast<double>(k) / n_rings);
            for (int j = 0; j < n_az; ++j) {
                const double phi = 2.0 * PI * j / n_az;
                V.push_back({{rk * std::cos(phi), rk * std::sin(phi), z}});
            }
        }
        for (int j = 0; j < n_az; ++j)
            F.push_back({{base, ring_start[0] + j, ring_start[0] + (j + 1) % n_az}});
        for (int k = 0; k + 1 < n_rings; ++k) {
            const int a0 = ring_start[k], b0 = ring_start[k + 1];
            for (int j = 0; j < n_az; ++j) {
                const int j1 = (j + 1) % n_az;
                F.push_back({{a0 + j, b0 + j, b0 + j1}});
                F.push_back({{a0 + j, b0 + j1, a0 + j1}});
            }
        }
        for (size_t i = f0; i < F.size(); ++i) b.group.push_back(disk);
    }

    finalizeMesh(b, {{0.0, 0.0, 0.0}}, false);
    // finalizeMesh kept the winding normals, so set the sign explicitly: lower
    // disk +z, upper disk -z
    for (size_t i = 0; i < b.mesh->faces.size(); ++i) {
        const double want = (b.group[i] == 0) ? 1.0 : -1.0;
        if (b.mesh->face_normals[i][2] * want < 0.0)
            for (int k = 0; k < 3; ++k) b.mesh->face_normals[i][k] = -b.mesh->face_normals[i][k];
    }
    return b;
}

/// Concave wedge: two right triangles with unit legs sharing the edge from
/// (0,0,0) to (1,0,0) at dihedral angle dihedral_deg [deg], normals into the
/// wedge. As the angle closes the exact A_i F_ij rises toward A_i and never
/// past it, while a fixed-order area quadrature diverges, because the sample
/// pairs nearest the shared edge have r -> 0 with cos_a cos_b -> 1. Unclamped,
/// order 3 exceeds F_ij = 1 at 45 degrees. The wedge exercises the bound
/// A_i F_ij <= min(A_i, A_j) in radiation::nearFieldPairIntegral.
BuiltMesh buildConcaveWedge(double dihedral_deg) {
    const double th = dihedral_deg * PI / 180.0;
    BuiltMesh b;
    b.mesh = std::make_shared<ptm::Mesh>();
    auto& V = b.mesh->vertices;
    auto& F = b.mesh->faces;

    V.push_back({{0.0, 0.0, 0.0}});
    V.push_back({{1.0, 0.0, 0.0}});
    V.push_back({{0.0, 1.0, 0.0}});
    V.push_back({{0.0, std::cos(th), std::sin(th)}});

    F.push_back({{0, 1, 2}});
    b.group.push_back(0);
    F.push_back({{0, 3, 1}});
    b.group.push_back(1);

    finalizeMesh(b, {{0.0, 0.0, 0.0}}, false);
    // Both normals point into the wedge, or the pair does not couple
    const auto& C = b.mesh->face_centers;
    for (size_t i = 0; i < 2; ++i) {
        const size_t o = 1 - i;
        const std::array<double, 3> to_other = {{C[o][0] - C[i][0], C[o][1] - C[i][1],
                                                 C[o][2] - C[i][2]}};
        auto& n = b.mesh->face_normals[i];
        if (n[0] * to_other[0] + n[1] * to_other[1] + n[2] * to_other[2] < 0.0)
            for (int k = 0; k < 3; ++k) n[k] = -n[k];
    }
    return b;
}

/// Two perpendicular unit squares sharing the edge from (0,0,0) to (1,0,0):
/// square 1 in the plane z = 0 facing +z (group 0), square 2 in the plane y = 0
/// facing +y (group 1), two triangles each. The closed form is recovered from
/// the triangle pairs between the squares, as on a real mesh.
BuiltMesh buildTouchingSquares() {
    BuiltMesh b;
    b.mesh = std::make_shared<ptm::Mesh>();
    auto& V = b.mesh->vertices;
    auto& F = b.mesh->faces;

    V.push_back({{0.0, 0.0, 0.0}});   // 0  shared edge start
    V.push_back({{1.0, 0.0, 0.0}});   // 1  shared edge end
    V.push_back({{1.0, 1.0, 0.0}});   // 2  square 1
    V.push_back({{0.0, 1.0, 0.0}});   // 3  square 1
    V.push_back({{1.0, 0.0, 1.0}});   // 4  square 2
    V.push_back({{0.0, 0.0, 1.0}});   // 5  square 2

    F.push_back({{0, 1, 2}});         // square 1, winding gives +z
    F.push_back({{0, 2, 3}});
    b.group.push_back(0);
    b.group.push_back(0);

    F.push_back({{0, 4, 1}});         // square 2, winding gives +y
    F.push_back({{0, 5, 4}});
    b.group.push_back(1);
    b.group.push_back(1);

    finalizeMesh(b, {{0.0, 0.0, 0.0}}, false);
    // Set the orientation explicitly: square 1 faces +z and square 2 faces +y,
    // or the two do not see each other
    for (size_t i = 0; i < F.size(); ++i) {
        const int axis = (b.group[i] == 0) ? 2 : 1;
        if (b.mesh->face_normals[i][axis] < 0.0)
            for (int k = 0; k < 3; ++k) b.mesh->face_normals[i][k] = -b.mesh->face_normals[i][k];
    }
    return b;
}

/// Committed Embree scene of the mesh, with float32 vertices at mesh coordinates.
RTCScene makeScene(RTCDevice dev, const ptm::Mesh& m) {
    RTCScene scene = rtcNewScene(dev);
    RTCGeometry g = rtcNewGeometry(dev, RTC_GEOMETRY_TYPE_TRIANGLE);
    const size_t nv = m.vertices.size(), nf = m.faces.size();
    float* vb = static_cast<float*>(rtcSetNewGeometryBuffer(
        g, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, 3 * sizeof(float), nv));
    for (size_t i = 0; i < nv; ++i) {
        vb[3 * i + 0] = static_cast<float>(m.vertices[i][0]);
        vb[3 * i + 1] = static_cast<float>(m.vertices[i][1]);
        vb[3 * i + 2] = static_cast<float>(m.vertices[i][2]);
    }
    unsigned* ib = static_cast<unsigned*>(rtcSetNewGeometryBuffer(
        g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 3 * sizeof(unsigned), nf));
    for (size_t i = 0; i < nf; ++i) {
        ib[3 * i + 0] = static_cast<unsigned>(m.faces[i][0]);
        ib[3 * i + 1] = static_cast<unsigned>(m.faces[i][1]);
        ib[3 * i + 2] = static_cast<unsigned>(m.faces[i][2]);
    }
    rtcCommitGeometry(g);
    rtcAttachGeometry(scene, g);
    rtcReleaseGeometry(g);
    rtcCommitScene(scene);
    return scene;
}

// ---------------------------------------------------------------------------
// Negative controls, applied to the assembled matrix after the calculator
// returns. The builders themselves are not changed.
// ---------------------------------------------------------------------------

/// Scale factors of the negative controls. 1 means off.
struct Injection {
    double far_field_scale = 1.0;   // PTM_VFGATE_INJECT_SCALE
    double reciprocity_scale = 1.0; // PTM_VFGATE_INJECT_RECIP
    bool active() const { return far_field_scale != 1.0 || reciprocity_scale != 1.0; }
};

/// Read the negative controls from PTM_VFGATE_INJECT_SCALE and PTM_VFGATE_INJECT_RECIP.
Injection readInjection() {
    Injection inj;
    if (const char* s = std::getenv("PTM_VFGATE_INJECT_SCALE")) inj.far_field_scale = std::atof(s);
    if (const char* s = std::getenv("PTM_VFGATE_INJECT_RECIP")) inj.reciprocity_scale = std::atof(s);
    return inj;
}

/// Dense row-major copy of a view-factor matrix. The test meshes are small, so
/// the n^2 storage is acceptable. Not for production-size meshes.
struct DenseVF {
    size_t n = 0;
    std::vector<double> f;  // row-major n x n
    double& at(size_t i, size_t j) { return f[i * n + j]; }
    double at(size_t i, size_t j) const { return f[i * n + j]; }
};

/// Expand a CSR ViewFactorMatrix into a DenseVF.
DenseVF densify(const radiation::ViewFactorMatrix& F) {
    DenseVF d;
    d.n = F.numRows();
    d.f.assign(d.n * d.n, 0.0);
    std::vector<int> cols;
    std::vector<double> vals;
    for (size_t i = 0; i < d.n; ++i) {
        F.getRow(static_cast<int>(i), cols, vals);
        for (size_t k = 0; k < cols.size(); ++k) d.at(i, static_cast<size_t>(cols[k])) = vals[k];
    }
    return d;
}

/// Multiply every nonzero far-field entry by scale and return the number changed.
/// Far field means outside radiation::isNearFieldPair at window_factor, the pairs
/// the sparse builder computes with the centroid kernel M1.
size_t injectFarFieldScale(DenseVF& d, const BuiltMesh& b, double window_factor, double scale) {
    size_t touched = 0;
    const auto& C = b.mesh->face_centers;
    for (size_t i = 0; i < d.n; ++i) {
        for (size_t j = 0; j < d.n; ++j) {
            if (d.at(i, j) == 0.0) continue;
            const double dx = C[j][0] - C[i][0], dy = C[j][1] - C[i][1], dz = C[j][2] - C[i][2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double A_eff = std::sqrt(b.areas[i] * b.areas[j]);
            if (!radiation::isNearFieldPair(r, b.areas[i], b.areas[j], window_factor)) {
                d.at(i, j) *= scale;
                ++touched;
            }
        }
    }
    return touched;
}

/// Multiply one entry by scale: the two-sided pair with the largest A_i F_ij,
/// taken from the far field if there is one and otherwise from the near field
/// (every pair of arm T is near field). The near-field case is the only negative
/// control for the near-field reciprocity checks. The entry and its regime are
/// printed. Returns false if there is no two-sided entry, which the caller
/// treats as an error, since a control that changed nothing proves nothing.
bool injectReciprocityBreak(DenseVF& d, const BuiltMesh& b, double window_factor,
                            double scale) {
    const auto& C = b.mesh->face_centers;
    // pass 0 = far field only, pass 1 = anything.
    for (int pass = 0; pass < 2; ++pass) {
        double best = 0.0;
        size_t bi = 0, bj = 0;
        bool found = false;
        bool near = false;
        for (size_t i = 0; i < d.n; ++i) {
            for (size_t j = 0; j < d.n; ++j) {
                if (i == j || d.at(i, j) <= 0.0 || d.at(j, i) <= 0.0) continue;
                const double dx = C[j][0] - C[i][0], dy = C[j][1] - C[i][1],
                             dz = C[j][2] - C[i][2];
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                const bool is_far =
                    !radiation::isNearFieldPair(r, b.areas[i], b.areas[j], window_factor);
                if (pass == 0 && !is_far) continue;
                const double mass = b.areas[i] * d.at(i, j);
                if (mass > best) {
                    best = mass; bi = i; bj = j; found = true; near = !is_far;
                }
            }
        }
        if (!found) continue;
        d.at(bi, bj) *= scale;
        std::cout << "  injection: perturbed the single "
                  << (near ? "NEAR-field (M2)" : "far-field (M1)") << " entry F(" << bi
                  << "," << bj << ") by x" << std::fixed << std::setprecision(4)
                  << scale << "\n";
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Measurements
// ---------------------------------------------------------------------------

// Verdict printers, defined below with the other reporting helpers
void verdictBelow(const char* tag, const char* what, double measured, double limit,
                  bool& all_ok);
void verdictAbove(const char* tag, const char* what, double measured, double floor_v,
                  bool& all_ok);

/// Mean, minimum and maximum row sum over a set of faces.
struct RowStats {
    double mean = 0.0;
    double min = 0.0;
    double max = 0.0;
    size_t n = 0;
};

/// Row-sum statistics over the faces of group want, or over all faces if want < 0.
RowStats rowSumStats(const DenseVF& d, const std::vector<int>& group, int want) {
    RowStats s;
    s.min = 1e300;
    s.max = -1e300;
    double acc = 0.0;
    for (size_t i = 0; i < d.n; ++i) {
        if (want >= 0 && group[i] != want) continue;
        double rs = 0.0;
        for (size_t j = 0; j < d.n; ++j) rs += d.at(i, j);
        acc += rs;
        s.min = std::min(s.min, rs);
        s.max = std::max(s.max, rs);
        ++s.n;
    }
    s.mean = (s.n > 0) ? acc / static_cast<double>(s.n) : 0.0;
    return s;
}

/// Area-weighted mean row sum over group want. For a disk this is the configuration
/// factor F_12 = (1/A_1) integral over A_1 of F_dA1->2.
double areaWeightedRowSum(const DenseVF& d, const BuiltMesh& b, int want) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < d.n; ++i) {
        if (b.group[i] != want) continue;
        double rs = 0.0;
        for (size_t j = 0; j < d.n; ++j) rs += d.at(i, j);
        num += b.areas[i] * rs;
        den += b.areas[i];
    }
    return (den > 0.0) ? num / den : 0.0;
}

/// Sum over the faces of group want of A_i sum_j F_ij. For the touching squares
/// this is A_1 F_12, the closed form itself.
double areaWeightedCoupling(const DenseVF& d, const BuiltMesh& b, int want) {
    double acc = 0.0;
    for (size_t i = 0; i < d.n; ++i) {
        if (b.group[i] != want) continue;
        double rs = 0.0;
        for (size_t j = 0; j < d.n; ++j) rs += d.at(i, j);
        acc += b.areas[i] * rs;
    }
    return acc;
}

// Reciprocity is split into far and near pairs by radiation::isNearFieldPair at
// nearfield_window_factor, the test the calculator uses to choose its estimator.
// A far pair goes through M1, the centroid kernel A_j cos_i cos_j / (pi r^2),
// for which A_i F_ij and A_j F_ji are the same expression. A near pair goes
// through M2 (computeSubdivision), a quadrature over the sub-triangle centroids
// of both faces, evaluated in canonical order (lower face index first), so
// A_i F_ij = A_j F_ji holds to rounding there too. A residual in either regime
// therefore points to the occlusion or the storage threshold, and both regimes
// are held to machine precision.

/// Reciprocity statistics over the pairs i < j.
struct RecipResult {
    double worst_far = 0.0;
    double worst_near = 0.0;
    size_t pairs_far = 0;
    size_t pairs_near = 0;
    size_t pairs_one_sided = 0;
    double one_sided_weight = 0.0;   // fraction of the A_iF_ij mass that is one-sided
    double defect_mass = 0.0;        // sum|a-c| / sum max(a,c), over two-sided pairs
    size_t pairs_below_floor = 0;    // skipped by the significance cut, if any
};

/// Reciprocity statistics of d over all pairs i < j, split into far and near
/// pairs at window_factor. floor_F is a cut on the view factor itself (default 0,
/// every pair scored). The H-matrix and Monte Carlo arms pass visibility_threshold:
/// those builders keep round-off values on coplanar neighbors that the sparse
/// builder drops, and the ratio of two such values is noise. Pairs below the cut
/// are counted in pairs_below_floor.
RecipResult reciprocity(const DenseVF& d, const BuiltMesh& b, double window_factor,
                        double floor_F = 0.0) {
    RecipResult r;
    const auto& C = b.mesh->face_centers;
    double total = 0.0, one = 0.0, absdiff = 0.0, maxsum = 0.0;
    for (size_t i = 0; i < d.n; ++i) {
        for (size_t j = i + 1; j < d.n; ++j) {
            const double a = b.areas[i] * d.at(i, j);
            const double c = b.areas[j] * d.at(j, i);
            if (a == 0.0 && c == 0.0) continue;
            if (std::max(d.at(i, j), d.at(j, i)) < floor_F) { ++r.pairs_below_floor; continue; }
            total += std::max(a, c);
            if (a == 0.0 || c == 0.0) {
                ++r.pairs_one_sided;
                one += std::max(a, c);
                continue;
            }
            const double dx = C[j][0] - C[i][0], dy = C[j][1] - C[i][1], dz = C[j][2] - C[i][2];
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double A_eff = std::sqrt(b.areas[i] * b.areas[j]);
            const double rel = std::fabs(a - c) / std::max(a, c);
            absdiff += std::fabs(a - c);
            maxsum += std::max(a, c);
            if (!radiation::isNearFieldPair(dist, b.areas[i], b.areas[j], window_factor)) {
                ++r.pairs_far;
                r.worst_far = std::max(r.worst_far, rel);
            } else {
                ++r.pairs_near;
                r.worst_near = std::max(r.worst_near, rel);
            }
        }
    }
    r.one_sided_weight = (total > 0.0) ? one / total : 0.0;
    r.defect_mass = (maxsum > 0.0) ? absdiff / maxsum : 0.0;
    return r;
}

/// Print the reciprocity statistics and record three verdicts: the worst far-field
/// pair (tag_far), the mass-weighted defect (tag_mass) and the worst near-field
/// pair (tag_near).
void reportReciprocity(const char* label, const RecipResult& rr, double tol_far,
                       double tol_near_mass, double tol_near_worst, bool& all_ok,
                       const char* tag_far, const char* tag_mass, const char* tag_near) {
    std::cout << "  reciprocity on the PRODUCTION matrix (" << label << "): "
              << rr.pairs_far << " far-field (M1) pairs, " << rr.pairs_near
              << " near-field (M2) pairs, " << rr.pairs_one_sided << " one-sided ("
              << std::fixed << std::setprecision(3) << 100.0 * rr.one_sided_weight
              << "% of the A_iF_ij mass)\n";
    std::cout << "    NOT a tautology: computeSubset() computes every (i,j)\n"
              << "    independently from the kernel and never symmetrizes.\n";
    std::cout << "    worst relative residual: far-field " << std::scientific
              << std::setprecision(3) << rr.worst_far << ", near-field "
              << rr.worst_near << "; mass-weighted defect " << rr.defect_mass
              << std::defaultfloat << "\n";
    verdictBelow(tag_far, "reciprocity, far field (M1, exact identity)",
                 rr.worst_far, tol_far, all_ok);
    verdictBelow(tag_mass, "reciprocity, mass-weighted defect (M1+M2)",
                 rr.defect_mass, tol_near_mass, all_ok);
    verdictBelow(tag_near, "reciprocity, worst near-field pair (M2 quad.)",
                 rr.worst_near, tol_near_worst, all_ok);
}

// ---------------------------------------------------------------------------
// Builders
// ---------------------------------------------------------------------------

// Near-field quadrature order from --quad-order. 0 keeps the RadiationConfig default.
int g_quad_order_override = 0;

// Set when a requested fault injection could not be applied. Fatal at exit.
bool g_injection_failed = false;

/// Apply --quad-order to cfg, if it was given.
void applyQuadOrder(radiation::RadiationConfig& cfg) {
    if (g_quad_order_override > 0) cfg.nearfield_quadrature_order = g_quad_order_override;
}

/// Sparse-builder configuration with every face a candidate neighbor of every other.
radiation::RadiationConfig noTruncationConfig(size_t n_faces) {
    radiation::RadiationConfig cfg;              // defaults, then:
    cfg.adaptive_neighbors = false;              // as ptm_thermal_sim --rad-max-neighbors N
    cfg.max_neighbors = static_cast<int>(n_faces);
    cfg.search_radius_factor = 1000.0;           // in units of sqrt(face area), beyond any test mesh
    cfg.verbose = false;
    applyQuadOrder(cfg);
    return cfg;
}

/// Build the view factors of b with ViewFactorCalculator::computeAll, densify
/// them, and apply any requested negative control. injected_entries, if not
/// null, receives the number of entries the far-field scale changed.
DenseVF runProductionVF(const BuiltMesh& b, const radiation::RadiationConfig& cfg,
                        const Injection& inj, size_t* injected_entries) {
    RTCDevice dev = rtcNewDevice(nullptr);
    RTCScene scene = makeScene(dev, *b.mesh);
    radiation::ViewFactorMatrix F;
    {
        // The calculator prints a progress bar and a memory summary on
        // std::cout. They are captured and discarded so the verdict lines stay
        // easy to find in a CI log.
        std::ostringstream sink;
        std::streambuf* saved = std::cout.rdbuf(sink.rdbuf());
        radiation::ViewFactorCalculator calc(b.mesh, dev, scene, cfg);
        F = calc.computeAll();
        std::cout.rdbuf(saved);
    }
    DenseVF d = densify(F);
    rtcReleaseScene(scene);
    rtcReleaseDevice(dev);

    if (injected_entries) *injected_entries = 0;
    if (inj.far_field_scale != 1.0) {
        const size_t k = injectFarFieldScale(d, b, cfg.nearfield_window_factor, inj.far_field_scale);
        if (injected_entries) *injected_entries = k;
    }
    if (inj.reciprocity_scale != 1.0) {
        if (!injectReciprocityBreak(d, b, cfg.nearfield_window_factor, inj.reciprocity_scale)) {
            // A control that perturbed nothing proves nothing, so the run must
            // not exit as if it had worked
            std::cout << "  INJECTION ERROR: no two-sided entry to perturb on this "
                         "geometry. The reciprocity control did NOT run here.\n";
            g_injection_failed = true;
        }
    }
    return d;
}

/// Build the view factors of b with the Monte Carlo ray-gather builder
/// (radiation::computeMonteCarlo), rays_per_face rays from each face. The scene
/// is at mesh coordinates, so the builder's scene origin shift is left at its
/// default of zero.
DenseVF runMonteCarloVF(const BuiltMesh& b, const radiation::RadiationConfig& cfg,
                        int rays_per_face) {
    RTCDevice dev = rtcNewDevice(nullptr);
    RTCScene scene = makeScene(dev, *b.mesh);
    radiation::ViewFactorMatrix F;
    {
        std::ostringstream sink;
        std::streambuf* saved = std::cout.rdbuf(sink.rdbuf());
        F = radiation::computeMonteCarlo(b.mesh, dev, scene, cfg, rays_per_face);
        std::cout.rdbuf(saved);
    }
    DenseVF d = densify(F);
    rtcReleaseScene(scene);
    rtcReleaseDevice(dev);
    return d;
}

/**
 * @brief Build the view factors of b with the H-matrix builder and densify them.
 *
 * HMatrixViewFactor has no row accessor, so the matrix is recovered one column
 * at a time from matvec, y = F e_j, which is also how the radiosity solver
 * reads it. That takes n matvecs, acceptable only on small meshes.
 *
 * @param b                The mesh
 * @param cfg              Radiation configuration passed to the builder
 * @param no_truncation    Set aca_tolerance and compression_tolerance to 1e-14,
 *                         so the low-rank blocks keep every mode. The blocks and
 *                         the kernel calls are unchanged, so a difference from
 *                         the default run comes from compression alone.
 * @param force_dense      Set min_block_size above n_faces, which puts the whole
 *                         matrix in one block. That block still passes through
 *                         low-rank compression, so the result is not an exact
 *                         reference (see exactHMatrixReference()). No caller
 *                         sets it.
 * @param cross_near_pairs If not null, receives
 *                         HMatrixViewFactor::crossGeneratorNearPairs() after the build
 * @param stress_blocks    Set min_block_size and aca_min_block_size to 16, so ACA
 *                         runs on small, close clusters. At the default sizes the
 *                         ACA cross generators meet no near pair on these meshes.
 * @return The dense matrix.
 */
DenseVF runHMatrixVF(const BuiltMesh& b, const radiation::RadiationConfig& cfg,
                     bool no_truncation = false, bool force_dense = false,
                     size_t* cross_near_pairs = nullptr, bool stress_blocks = false) {
    RTCDevice dev = rtcNewDevice(nullptr);
    RTCScene scene = makeScene(dev, *b.mesh);
    DenseVF d;
    d.n = b.mesh->faces.size();
    d.f.assign(d.n * d.n, 0.0);
    {
        // The builder prints block statistics on std::cout even with verbose
        // off. They are captured and discarded.
        std::ostringstream sink;
        std::streambuf* saved = std::cout.rdbuf(sink.rdbuf());
        radiation::HMatrixViewFactor H;
        radiation::HMatrixConfig hc;             // library defaults
        hc.verbose = false;
        if (no_truncation) {
            // Low-rank tolerances at round-off, so ACA and SVD keep every mode
            hc.aca_tolerance = 1.0e-14;
            hc.compression_tolerance = 1.0e-14;
        }
        if (stress_blocks) {
            hc.min_block_size = 16;
            hc.aca_min_block_size = 16;
        }
        if (force_dense) {
            // min_block_size also sizes the octree leaf, so this puts the whole
            // matrix in one block. The block is still compressed (see the
            // function comment).
            hc.min_block_size = static_cast<int>(d.n) + 1;
        }
        H.build(b.mesh, dev, scene, cfg, hc);
        if (cross_near_pairs) {
            *cross_near_pairs = radiation::HMatrixViewFactor::crossGeneratorNearPairs();
        }
        std::vector<double> x(d.n, 0.0), y;
        for (size_t j = 0; j < d.n; ++j) {
            std::fill(x.begin(), x.end(), 0.0);
            x[j] = 1.0;
            H.matvec(x, y);
            for (size_t i = 0; i < d.n; ++i) d.at(i, j) = y[i];
        }
        std::cout.rdbuf(saved);
    }
    rtcReleaseScene(scene);
    rtcReleaseDevice(dev);
    return d;
}

/// The H-matrix builder's matrix with no block decomposition and no low-rank
/// approximation: every entry from its dense-block generator
/// (HMatrixViewFactor::computeDenseReference). Arm U compares the assembled
/// matrix with it, so the block structure is the only difference.
DenseVF exactHMatrixReference(const BuiltMesh& b, const radiation::RadiationConfig& cfg) {
    RTCDevice dev = rtcNewDevice(nullptr);
    RTCScene scene = makeScene(dev, *b.mesh);
    DenseVF d;
    d.n = b.mesh->faces.size();
    {
        std::ostringstream sink;
        std::streambuf* saved = std::cout.rdbuf(sink.rdbuf());
        radiation::HMatrixViewFactor H;
        radiation::HMatrixConfig hc;
        hc.verbose = false;
        H.build(b.mesh, dev, scene, cfg, hc);
        H.computeDenseReference(d.f);
        std::cout.rdbuf(saved);
    }
    rtcReleaseScene(scene);
    rtcReleaseDevice(dev);
    return d;
}

/// Entry-by-entry comparison of two builders' matrices s and h, over the entries
/// above floor_frac of the largest entry. Smaller entries are skipped, since
/// their relative difference reflects the storage thresholds, not the kernel.
struct AgreeResult {
    double worst_rel = 0.0;
    double worst_near = 0.0;  // worst over pairs inside radiation::isNearFieldPair (M2)
    double worst_far = 0.0;
    size_t compared = 0;
    size_t only_sparse = 0;   // significant entries nonzero in s only
    size_t only_hmat = 0;     // significant entries nonzero in h only
    double mass_rel = 0.0;    // sum|a-h| / sum max(a,h), area-weighted
    double worst_ns = 0.0;    // Ns = r/(A_i A_j)^(1/4) of the worst entry
};

/// Compare s and h (see AgreeResult). window_factor sets the near/far split.
AgreeResult agreement(const DenseVF& s, const DenseVF& h, const BuiltMesh& b,
                      double floor_frac, double window_factor) {
    AgreeResult r;
    const auto& C = b.mesh->face_centers;
    double peak = 0.0;
    for (size_t k = 0; k < s.f.size(); ++k) peak = std::max(peak, std::max(s.f[k], h.f[k]));
    const double floor_v = floor_frac * peak;
    double absdiff = 0.0, maxsum = 0.0;
    for (size_t i = 0; i < s.n; ++i) {
        for (size_t j = 0; j < s.n; ++j) {
            const double a = s.at(i, j), g = h.at(i, j);
            if (a < floor_v && g < floor_v) continue;
            absdiff += b.areas[i] * std::fabs(a - g);
            maxsum += b.areas[i] * std::max(a, g);
            if (a == 0.0) { ++r.only_hmat; continue; }
            if (g == 0.0) { ++r.only_sparse; continue; }
            ++r.compared;
            const double rel = std::fabs(a - g) / std::max(a, g);
            const double dx = C[j][0] - C[i][0], dy = C[j][1] - C[i][1], dz = C[j][2] - C[i][2];
            const double rr = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double ns = rr / std::sqrt(std::sqrt(b.areas[i] * b.areas[j]));
            if (rel > r.worst_rel) { r.worst_rel = rel; r.worst_ns = ns; }
            if (radiation::isNearFieldPair(rr, b.areas[i], b.areas[j], window_factor))
                r.worst_near = std::max(r.worst_near, rel);
            else
                r.worst_far = std::max(r.worst_far, rel);
        }
    }
    r.mass_rel = (maxsum > 0.0) ? absdiff / maxsum : 0.0;
    return r;
}

/// Print a verdict on the relative error of a quantity against its closed form
/// closed, in percent, with tolerance tol_pct [%]. Clears all_ok if it fails.
void verdict(const char* tag, const char* what, double measured, double closed,
             double tol_pct, bool& all_ok) {
    const double err = (closed != 0.0) ? 100.0 * (measured / closed - 1.0) : 0.0;
    const bool ok = std::fabs(err) <= tol_pct;
    std::cout << "  [" << tag << "] " << std::left << std::setw(46) << what
              << std::right << " measured " << std::fixed << std::setprecision(6) << measured
              << "  closed form " << closed
              << "  err " << std::showpos << std::setprecision(4) << err << "%" << std::noshowpos
              << "  tol " << std::setprecision(2) << tol_pct << "%   "
              << (ok ? "PASS" : "FAILED") << "\n";
    all_ok = all_ok && ok;
}

/// Verdict: lo <= ratio <= hi.
void verdictBand(const char* tag, const char* what, double ratio,
                 double lo, double hi, bool& all_ok) {
    const bool ok = (ratio >= lo && ratio <= hi);
    std::cout << "  [" << tag << "] " << std::left << std::setw(46) << what
              << std::right << " ratio to closed form " << std::fixed << std::setprecision(6)
              << ratio << "  band [" << std::setprecision(3) << lo << ", " << hi << "]   "
              << (ok ? "PASS" : "FAILED") << "\n";
    all_ok = all_ok && ok;
}

/// Verdict: the quantity is at most limit.
void verdictBelow(const char* tag, const char* what, double measured, double limit,
                  bool& all_ok) {
    const bool ok = (measured <= limit);
    std::cout << "  [" << tag << "] " << std::left << std::setw(46) << what
              << std::right << " measured " << std::scientific << std::setprecision(3) << measured
              << "  limit " << limit << "   " << std::defaultfloat
              << (ok ? "PASS" : "FAILED") << "\n";
    all_ok = all_ok && ok;
}

/// Verdict: the quantity is at least floor_v, for counts that show an arm tested
/// something.
void verdictAbove(const char* tag, const char* what, double measured, double floor_v,
                  bool& all_ok) {
    const bool ok = (measured >= floor_v);
    std::cout << "  [" << tag << "] " << std::left << std::setw(46) << what
              << std::right << " measured " << std::fixed << std::setprecision(0) << measured
              << "  floor " << floor_v << "   " << std::defaultfloat
              << (ok ? "PASS" : "FAILED") << "\n";
    all_ok = all_ok && ok;
}

}  // namespace

int main(int argc, char** argv) {
    bool refine = false;
    // Tolerances. Each is set from the refinement curve or residual its arm prints.
    //
    // [I1], [I2] Terrain and sky view factor of the cap [%]
    double tol_ingersoll = 1.0;
    // [D1] Disk-pair F_12 [%]. The error converges monotonically, -1.96, -0.55,
    // -0.18 and -0.08% at 168, 396, 720 and 1,344 faces, and 1% is far below a
    // factor-of-two scale error.
    double tol_disk = 1.0;
    // [I3] Worst per-face deviation from f [%]. This is the faceting error of
    // flat triangles on a curved cap, and it falls with resolution: 5.8, 3.8,
    // 2.2 and 1.5% at 342, 648, 1,404 and 2,750 faces.
    double tol_perface = 2.0;
    // [T1] Band on A_1 F_12 / closed form, not an accuracy tolerance. The
    // symmetric double-area rule reads 1.517, 1.274, 1.185 and 1.140 at orders
    // m = 1 to 4 (m = 3 is the default). The band accepts orders 2 and 3 and
    // rejects order 1 (no near-field treatment), a one-sided point-to-area rule
    // (0.82-0.95 here) and a factor-of-two error (2.37). The double-area rule
    // overestimates here. For sub-cells at the same position along the shared
    // edge, the distance between their centroids is shorter than the typical
    // distance between their points, so the kernel is sampled above its cell
    // average. The lower edge therefore sits slightly below the closed form.
    double tol_touch_lo = 0.98, tol_touch_hi = 1.40;
    // [R1a] to [R3c] Reciprocity residuals, relative. M1 and the symmetric
    // M2 both make A_i F_ij = A_j F_ji an algebraic identity, so all three are
    // held at 1e-6, far above the rounding level of about 1e-15.
    double tol_recip = 1.0e-6;       // worst far-field pair
    double tol_recip_mass = 1.0e-6;  // mass-weighted defect
    double tol_recip_near = 1.0e-6;  // worst near-field pair
    // [D2] Band on F_12 / closed form at the default configuration, which reads
    // a few percent low (0.949 on the 720-face disks)
    double band_lo = 0.90, band_hi = 1.02;
    // Arm H tolerances, set from the arm's printout on the 1,404-face cap. They
    // detect drift in the H-matrix builder and are not accuracy claims for it.
    //
    // [H1] Same 1% as [I1]. The H-matrix and the sparse builder both read about
    // +0.63% on this mesh, so the error is the faceting error common to both.
    double tol_hmat_ingersoll = 1.0;
    // [H4] Worst near-field entry difference from the sparse builder, with
    // compression off. The builders share the kernel, but on close pairs the
    // H-matrix raises the quadrature order to max(m, ceil(w d / r)), with
    // w = nearfield_window_factor and d = sqrt(A_i) + sqrt(A_j), while the
    // sparse builder uses m. The difference falls as m rises (0.56, 0.46, 0.37,
    // 0.25 and 0.17 at m = 2, 3, 4, 6 and 8), which ties it to the order. 0.80
    // clears m = 2 by a factor of 1.4.
    double tol_hmat_agree = 0.80;
    // [H2b] Mass-weighted reciprocity defect with default compression. It comes
    // from compression, not the kernel: about 1.5e-3 at aca_tolerance = 1e-3 and
    // 1e-15 with compression off. 1e-2 catches a tenfold loss of compression accuracy.
    double tol_hmat_recip_mass = 1.0e-2;
    // [H4b] Area-weighted mass difference from the sparse builder with default
    // compression (about 0.6%)
    double tol_hmat_mass = 2.0e-2;
    // Arm M tolerances.
    //
    // [M1] Wider than [I1] by the sampling error of the gather and by the
    // faceting error of the coarse 460-face cap, which is the larger of the two.
    // The arm prints the sparse builder's value on the same mesh (about +2%) so
    // the two can be told apart.
    double tol_mc_ingersoll = 4.0;
    // [M2] A round-off bound. The builder replaces each pair by
    // F_ij = (A_i F_ij + A_j F_ji)/(2 A_i), so reciprocity is an identity of the
    // stored entries.
    double tol_mc_recip = 1.0e-9;
    // [M3] Worst near-field entry difference from the sparse builder. Both call
    // radiation::nearFieldPairIntegral() on the same pairs, so only the
    // occlusion convention and rounding remain.
    double tol_mc_agree_near = 1.0e-6;

    // Arm U: at least 100 near pairs must reach the ACA cross generators [U0],
    // the dependence of a near pair on the block layout with compression off
    // stays at rounding [U1], and the near-field mass difference with default
    // compression stays below 2% [U2].
    double min_cross_near_pairs = 100.0;
    double tol_unify_near = 1.0e-9;
    double tol_unify_mass = 2.0e-2;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--refine") refine = true;
        else if (a == "--tol-ingersoll" && i + 1 < argc) tol_ingersoll = std::atof(argv[++i]);
        else if (a == "--tol-disk" && i + 1 < argc) tol_disk = std::atof(argv[++i]);
        else if (a == "--tol-recip" && i + 1 < argc) tol_recip = std::atof(argv[++i]);
        else if (a == "--tol-recip-mass" && i + 1 < argc) tol_recip_mass = std::atof(argv[++i]);
        else if (a == "--tol-recip-near" && i + 1 < argc) tol_recip_near = std::atof(argv[++i]);
        else if (a == "--tol-perface" && i + 1 < argc) tol_perface = std::atof(argv[++i]);
        else if (a == "--tol-touch-lo" && i + 1 < argc) tol_touch_lo = std::atof(argv[++i]);
        else if (a == "--tol-touch-hi" && i + 1 < argc) tol_touch_hi = std::atof(argv[++i]);
        else if (a == "--tol-hmat-ingersoll" && i + 1 < argc)
            tol_hmat_ingersoll = std::atof(argv[++i]);
        else if (a == "--tol-hmat-agree" && i + 1 < argc)
            tol_hmat_agree = std::atof(argv[++i]);
        else if (a == "--tol-hmat-recip-mass" && i + 1 < argc)
            tol_hmat_recip_mass = std::atof(argv[++i]);
        else if (a == "--tol-hmat-mass" && i + 1 < argc)
            tol_hmat_mass = std::atof(argv[++i]);
        else if (a == "--tol-unify-near" && i + 1 < argc)
            tol_unify_near = std::atof(argv[++i]);
        else if (a == "--tol-unify-mass" && i + 1 < argc)
            tol_unify_mass = std::atof(argv[++i]);
        else if (a == "--min-cross-near" && i + 1 < argc)
            min_cross_near_pairs = std::atof(argv[++i]);
        else if (a == "--quad-order" && i + 1 < argc) {
            // strtol, not atoi: atoi returns 0 for a typo, and 0 means no
            // override, so a mistyped order would run at the default
            char* end = nullptr;
            const long v = std::strtol(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0' || v < 1 ||
                v > radiation::kMaxConfigNearFieldQuadOrder) {
                std::cerr << "--quad-order expects an integer 1.."
                          << radiation::kMaxConfigNearFieldQuadOrder << ", got '" << argv[i]
                          << "'\n";
                return 2;
            }
            g_quad_order_override = static_cast<int>(v);
        }
        else if (a == "--band-lo" && i + 1 < argc) band_lo = std::atof(argv[++i]);
        else if (a == "--band-hi" && i + 1 < argc) band_hi = std::atof(argv[++i]);
        else {
            std::cerr << "unknown argument: " << a << "\n";
            return 2;
        }
    }

    const Injection inj = readInjection();

    std::cout << "================================================================\n";
    std::cout << "  test_vf_production -- closed-form gate on the PRODUCTION\n";
    std::cout << "  radiation::ViewFactorCalculator (Embree ray-traced).\n";
    std::cout << "================================================================\n";
    {
        const radiation::RadiationConfig probe;
        const int m = (g_quad_order_override > 0) ? g_quad_order_override
                                                  : probe.nearfield_quadrature_order;
        std::cout << "  near-field quadrature order m = " << m << " ("
                  << (m * m) << " sample points per face, " << (m * m * m * m)
                  << " kernel evaluations per pair)"
                  << (g_quad_order_override > 0 ? "   [--quad-order OVERRIDE]"
                                                : "   [production default]")
                  << "\n";
    }
    if (inj.active()) {
        std::cout << "\n";
        std::cout << "  ****************************************************************\n";
        std::cout << "  ** FAULT INJECTION ACTIVE -- THIS RUN IS A NEGATIVE CONTROL.  **\n";
        std::cout << "  ** Its verdicts describe the DETECTOR, not the production     **\n";
        std::cout << "  ** view-factor path. A run with this banner may never be      **\n";
        std::cout << "  ** quoted as a pass.                                          **\n";
        std::cout << "  **   far-field scale  x " << std::fixed << std::setprecision(4)
                  << inj.far_field_scale << "\n";
        std::cout << "  **   reciprocity      x " << inj.reciprocity_scale << "\n";
        std::cout << "  ****************************************************************\n";
        std::cerr << "test_vf_production: FAULT INJECTION ACTIVE (negative control)\n";
    }

    bool all_ok = true;

    // ------------------------------------------------------------------ ARM I
    // Spherical cap, d/D = 0.2. Only the finest level is scored. --refine also
    // prints three coarser levels.
    {
        const double dd = 0.2, diameter = 1.0;
        const double d_depth = dd * diameter, r_rim = 0.5 * diameter;
        const double f_exact = ingersollTerrainVF(d_depth, r_rim);

        std::cout << "\n=== ARM I: Ingersoll spherical cap, d/D = " << dd << " ===\n";
        std::cout << "  closed form: terrain VF f = d^2/(d^2+r^2) = "
                  << std::fixed << std::setprecision(6) << f_exact
                  << ",  F_sky = " << (1.0 - f_exact) << "\n";
        std::cout << "  Uniform over the WHOLE cap (Ingersoll & Svitek 1992), so every\n"
                  << "  face must read the same number: any per-face spread is numerical.\n";

        struct Level { int rings, az; };
        std::vector<Level> levels;
        if (refine) levels = {{10, 18}, {14, 24}, {20, 36}, {28, 50}};
        else levels = {{28, 50}};

        for (size_t li = 0; li < levels.size(); ++li) {
            BuiltMesh b = buildSphericalCap(dd, diameter, levels[li].rings, levels[li].az);
            auto cfg = noTruncationConfig(b.mesh->faces.size());
            size_t injected = 0;
            DenseVF d = runProductionVF(b, cfg, inj, &injected);
            const RowStats rs = rowSumStats(d, b.group, -1);
            const double dev_lo = 100.0 * (rs.min / f_exact - 1.0);
            const double dev_hi = 100.0 * (rs.max / f_exact - 1.0);
            const double worst_face = std::max(std::fabs(dev_lo), std::fabs(dev_hi));

            std::cout << "  refinement: " << std::setw(5) << b.mesh->faces.size()
                      << " faces (" << levels[li].rings << "x" << levels[li].az
                      << ")  mean " << std::fixed << std::setprecision(6) << rs.mean
                      << "  err " << std::showpos << std::setprecision(4)
                      << 100.0 * (rs.mean / f_exact - 1.0) << "%" << std::noshowpos
                      << "  per-face [" << std::showpos << dev_lo << "%, " << dev_hi
                      << "%]" << std::noshowpos;
            if (injected) std::cout << "   (injection touched " << injected << " entries)";
            std::cout << "\n";

            if (li + 1 == levels.size()) {
                std::cout << "  config: no-truncation (adaptive_neighbors=false, max_neighbors="
                          << cfg.max_neighbors << ")\n";
                verdict("I1", "terrain VF, mean over every cap face", rs.mean, f_exact,
                        tol_ingersoll, all_ok);
                verdict("I2", "sky VF closure, 1 - sum_j F_ij", 1.0 - rs.mean,
                        1.0 - f_exact, tol_ingersoll, all_ok);
                verdictBelow("I3", "worst PER-FACE deviation from f [%]", worst_face,
                             tol_perface, all_ok);
                const RecipResult rr = reciprocity(d, b, cfg.nearfield_window_factor);
                reportReciprocity("spherical cap", rr, tol_recip, tol_recip_mass,
                                  tol_recip_near, all_ok, "R1a", "R1b", "R1c");
                verdictBelow("S1", "max row sum (closure, must be <= 1)", rs.max, 1.0, all_ok);
            }
        }
    }

    // ------------------------------------------------------------------ ARM D
    // Coaxial unit disks at unit separation, F_12 = 0.381966
    {
        const double r1 = 1.0, r2 = 1.0, L = 1.0;
        const double f12 = coaxialDiskF12(r1, r2, L);
        std::cout << "\n=== ARM D: coaxial parallel disks, r1 = r2 = " << r1
                  << ", L = " << L << " ===\n";
        std::cout << "  closed form: F_12 = " << std::fixed << std::setprecision(6)
                  << f12 << "\n";
        std::cout << "  This arm is the SCALE detector: F_12 is not tied to closure,\n"
                  << "  so no row-sum cap and no symmetrization can hide a factor on it.\n";

        struct Level { int rings, az; };
        std::vector<Level> levels;
        if (refine) levels = {{4, 12}, {6, 18}, {8, 24}, {11, 32}};
        else levels = {{11, 32}};

        for (size_t li = 0; li < levels.size(); ++li) {
            BuiltMesh b = buildCoaxialDisks(r1, r2, L, levels[li].rings, levels[li].az);
            auto cfg = noTruncationConfig(b.mesh->faces.size());
            size_t injected = 0;
            DenseVF d = runProductionVF(b, cfg, inj, &injected);
            const double meas = areaWeightedRowSum(d, b, 0);
            const double ratio = meas / f12;
            std::cout << "  refinement: " << std::setw(5) << b.mesh->faces.size()
                      << " faces  ->  A-weighted mean row sum " << std::fixed
                      << std::setprecision(6) << meas << "  err " << std::showpos
                      << std::setprecision(4) << 100.0 * (ratio - 1.0) << "%"
                      << std::noshowpos;
            if (injected) std::cout << "   (injection touched " << injected << " entries)";
            std::cout << "\n";

            if (li + 1 == levels.size()) {
                verdict("D1", "disk-pair F_12, no-truncation config", meas, f12,
                        tol_disk, all_ok);
                const RecipResult rr = reciprocity(d, b, cfg.nearfield_window_factor);
                std::cout << "  NOTE: on this geometry every surviving pair is far field\n"
                          << "  (" << rr.pairs_far << " far vs " << rr.pairs_near
                          << " near), so R2 exercises only the analytically reciprocal M1\n"
                          << "  kernel. The spherical cap above is what probes M2.\n";
                reportReciprocity("coaxial disks", rr, tol_recip, tol_recip_mass,
                                  tol_recip_near, all_ok, "R2a", "R2b", "R2c");
                const RowStats rs = rowSumStats(d, b.group, -1);
                verdictBelow("S2", "max row sum (closure, must be <= 1)", rs.max, 1.0, all_ok);
            }
        }

        // The same disks (8 x 24, 720 faces) at the default configuration
        {
            BuiltMesh b = buildCoaxialDisks(r1, r2, L, 8, 24);
            radiation::RadiationConfig cfg;   // untouched production defaults
            cfg.verbose = false;
            applyQuadOrder(cfg);
            size_t injected = 0;
            DenseVF d = runProductionVF(b, cfg, inj, &injected);
            const double meas = areaWeightedRowSum(d, b, 0);
            const size_t partners_per_face = (b.mesh->faces.size() / 2);
            std::cout << "\n  production DEFAULTS on the same disks ("
                      << b.mesh->faces.size() << " faces, "
                      << partners_per_face << " potential partners/face,\n"
                      << "  so max_neighbors=" << cfg.max_neighbors
                      << " does not bind and captured_energy_target="
                      << std::setprecision(2) << cfg.captured_energy_target
                      << " is the only truncation):\n";
            std::cout << "    A-weighted mean row sum " << std::fixed << std::setprecision(6)
                      << meas << "  ratio to closed form " << (meas / f12) << "\n";
            std::cout << "    The greedy selector stops at " << std::setprecision(0)
                      << 100.0 * cfg.captured_energy_target
                      << "% of the ranked radiative potential, so a few percent low is\n"
                      << "    EXPECTED here and is not a defect. The band still rejects a\n"
                      << "    2x inflation and a coupling collapse.\n";
            verdictBand("D2", "disk-pair F_12, production DEFAULT config",
                        meas / f12, band_lo, band_hi, all_ok);
        }
    }

    // ------------------------------------------------------------------------ ARM T
    // Touching squares at orders 1 to 4 (and the configured order). The
    // configured order is scored.
    {
        const double f12 = perpendicularRectF12(1.0, 1.0, 1.0);
        std::cout << "\n=== ARM T: perpendicular unit squares sharing an edge ===\n";
        std::cout << "  closed form (Howell C-14): A_1 F_12 = " << std::fixed
                  << std::setprecision(8) << f12 << "\n";
        std::cout << "  Built as 2 + 2 triangles, so the aggregate is reassembled from\n"
                  << "  four DIRECTED near-field pairs -- the shape a real mesh presents.\n"
                  << "  Arms I and D cannot see this regime: the cap's near pairs are\n"
                  << "  shallow and the disks have no near pairs at all, yet on a real\n"
                  << "  crater mesh edge/vertex-touching pairs carry 17.6% of the\n"
                  << "  near-field coupling mass.\n";
        std::cout << "\n  READ THIS BEFORE QUOTING THE NUMBER. This arm is a REGRESSION\n"
                  << "  BOUND and a SIGN detector, not an accuracy certificate. The\n"
                  << "  integrand has an integrable 1/r^2 singularity ON the shared edge,\n"
                  << "  so NO production-order area quadrature is close to it: the\n"
                  << "  symmetric double-area rule's error falls only like 1/m, roughly\n"
                  << "  +57%/m, and reaching 2% would need m ~ 30, i.e. ~10^6 kernel\n"
                  << "  evaluations per pair. The refinement table below is printed so\n"
                  << "  the 1/m law is visible and a change in convergence ORDER shows up\n"
                  << "  even when the gated ratio does not move.\n";

        struct Row { int m; double meas; };
        std::vector<Row> table;
        const radiation::RadiationConfig probe;
        const int prod_m = (g_quad_order_override > 0) ? g_quad_order_override
                                                       : probe.nearfield_quadrature_order;
        std::vector<int> orders = {1, 2, 3, 4};
        if (std::find(orders.begin(), orders.end(), prod_m) == orders.end())
            orders.push_back(prod_m);

        DenseVF d_prod;
        BuiltMesh b = buildTouchingSquares();
        radiation::RadiationConfig cfg_prod = noTruncationConfig(b.mesh->faces.size());
        size_t injected = 0;
        std::cout << "\n";
        for (int m : orders) {
            auto cfg = noTruncationConfig(b.mesh->faces.size());
            cfg.nearfield_quadrature_order = m;
            size_t inj_here = 0;
            DenseVF d = runProductionVF(b, cfg, inj, &inj_here);
            const double meas = areaWeightedCoupling(d, b, 0);
            table.push_back({m, meas});
            std::cout << "    m = " << m << " (" << std::setw(4) << (m * m * m * m)
                      << " evals/pair):  A_1 F_12 = " << std::fixed << std::setprecision(6)
                      << meas << "   ratio " << std::setprecision(4) << (meas / f12)
                      << "   err " << std::showpos << std::setprecision(3)
                      << 100.0 * (meas / f12 - 1.0) << "%" << std::noshowpos
                      << "   err*m " << std::setprecision(1)
                      << 100.0 * (meas / f12 - 1.0) * m
                      << (m == prod_m ? "   <-- gated" : "") << "\n";
            if (m == prod_m) { d_prod = d; injected = inj_here; }
        }

        double meas_prod = 0.0;
        for (const auto& r : table) if (r.m == prod_m) meas_prod = r.meas;
        const RecipResult rr = reciprocity(d_prod, b, cfg_prod.nearfield_window_factor);
        std::cout << "  " << b.mesh->faces.size() << " faces; " << rr.pairs_near
                  << " of " << (rr.pairs_near + rr.pairs_far)
                  << " two-sided pairs are near field (M2)";
        if (injected) std::cout << "   (injection touched " << injected << " entries)";
        std::cout << "\n";
        verdictBand("T1", "touching-pair A_1 F_12 / closed form", meas_prod / f12,
                    tol_touch_lo, tol_touch_hi, all_ok);
        reportReciprocity("touching squares", rr, tol_recip, tol_recip_mass,
                          tol_recip_near, all_ok, "R3a", "R3b", "R3c");
        const RowStats rs = rowSumStats(d_prod, b.group, -1);
        verdictBelow("S3", "max row sum (closure, must be <= 1)", rs.max, 1.0, all_ok);
    }

    // ------------------------------------------------------------------------ ARM W
    // Concave wedge at 90, 45, 30 and 10 degrees: largest F_ij <= 1
    {
        std::cout << "\n=== ARM W: concave wedge, the physical bound F_ij <= 1 ===\n";
        std::cout << "  Two unit triangles sharing an edge at a closing dihedral. The\n"
                  << "  exact A_i F_ij rises toward A_i and never past it; a finite-order\n"
                  << "  area quadrature DIVERGES, because the sample pairs nearest the\n"
                  << "  shared edge have r -> 0 with cos_a cos_b -> 1. Unbounded, order 3\n"
                  << "  reads 1.07 at 45 deg and 19.2 at 10 deg against references 0.49\n"
                  << "  and 0.84 -- fabricated energy that the downstream row-sum\n"
                  << "  renormalization would absorb silently, zeroing that face's sky\n"
                  << "  view factor. computeSubdivision clamps at min(A_i, A_j) and counts\n"
                  << "  it; this arm is what proves the clamp is there.\n";
        double worst = 0.0;
        for (double deg : {90.0, 45.0, 30.0, 10.0}) {
            BuiltMesh b = buildConcaveWedge(deg);
            auto cfg = noTruncationConfig(b.mesh->faces.size());
            size_t injected = 0;
            DenseVF d = runProductionVF(b, cfg, inj, &injected);
            double mx = 0.0;
            for (size_t i = 0; i < d.n; ++i)
                for (size_t j = 0; j < d.n; ++j) mx = std::max(mx, d.at(i, j));
            worst = std::max(worst, mx);
            std::cout << "    dihedral " << std::setw(3) << static_cast<int>(deg)
                      << " deg:  max F_ij = " << std::fixed << std::setprecision(6) << mx
                      << "\n";
        }
        verdictBelow("W1", "max F_ij over a closing concave wedge", worst, 1.0, all_ok);
    }

    // ------------------------------------------------------------------------ ARM H
    // The H-matrix builder. Skipped under negative controls, which act only on
    // the output of runProductionVF, so a control run of this arm would be an
    // unperturbed run.
    if (!inj.active()) {
        std::cout << "\n=== ARM H: the H-MATRIX builder, same geometry, same closed forms ===\n";
        std::cout << "  radiation.use_hmatrix selects a SECOND in-engine view-factor\n"
                  << "  builder, and ptm_thermal_sim also switches to it on its own once\n"
                  << "  the sparse matrix would not fit in memory -- so which estimator a\n"
                  << "  production run used has been decided by a memory threshold, with\n"
                  << "  no gate on the other side of it. Until 2026-08-23 its near-field\n"
                  << "  kernel was a private copy: already double-area, but with NO\n"
                  << "  physical bound (F_ij = 4.59 at a 10 degree dihedral, 16.75 at 5),\n"
                  << "  no canonical ordering, and a grazing cut at exactly 0 instead of\n"
                  << "  1e-6. It now calls the same radiation::nearFieldPairIntegral() the\n"
                  << "  sparse builder calls. These arms are what holds that.\n";

        // The cap at 20 x 36 (1,404 faces), one level below the finest of arm I.
        // Densifying the H-matrix takes one matvec per column, O(n nnz), so the
        // finest level would dominate the run time.
        BuiltMesh b = buildSphericalCap(0.2, 100.0, 20, 36);
        auto cfg = noTruncationConfig(b.mesh->faces.size());
        const double f_closed = ingersollTerrainVF(0.2 * 100.0, 50.0);

        DenseVF ds = runProductionVF(b, cfg, Injection{}, nullptr);
        DenseVF dh = runHMatrixVF(b, cfg);

        auto meanRowSum = [](const DenseVF& d) {
            double m = 0.0;
            for (size_t i = 0; i < d.n; ++i) {
                double row = 0.0;
                for (size_t j = 0; j < d.n; ++j) row += d.at(i, j);
                m += row;
            }
            return m / static_cast<double>(d.n);
        };
        const double mean_h = meanRowSum(dh);
        const double mean_s = meanRowSum(ds);

        std::cout << "  " << b.mesh->faces.size() << " faces, densified column by column\n";
        std::cout << "  the SPARSE builder on this same mesh reads " << std::fixed
                  << std::setprecision(6) << mean_s << " (" << std::showpos
                  << std::setprecision(4) << 100.0 * (mean_s / f_closed - 1.0) << "%"
                  << std::noshowpos << "), so the faceting residual of the cap is common\n"
                  << "  to both and only the DIFFERENCE below is about the builder\n";
        verdict("H1", "H-matrix terrain VF, mean over cap faces", mean_h, f_closed,
                tol_hmat_ingersoll, all_ok);

        // The kernel and the compression are scored separately. With default
        // compression (aca_tolerance 1e-3) the worst per-entry residuals are on
        // adjacent, nearly coplanar facets with small view factors, where a
        // rank-truncated block leaves a low-rank residual in place of the kernel
        // value. So the builder runs twice. With compression off (tolerances
        // 1e-14) the kernel is checked at machine precision. With the defaults
        // the area-weighted quantities, which the radiosity solve integrates,
        // are checked, and the per-entry values are printed only.
        DenseVF dn = runHMatrixVF(b, cfg, /*no_truncation=*/true);

        // The significance cut is visibility_threshold, the sparse builder's
        // storage floor: the sparse matrix does not hold entries below it.
        const double floor_F = cfg.visibility_threshold;
        const RecipResult rp = reciprocity(dh, b, cfg.nearfield_window_factor, floor_F);
        const RecipResult rn = reciprocity(dn, b, cfg.nearfield_window_factor, floor_F);
        std::cout << "  H-matrix reciprocity, entries >= visibility_threshold ("
                  << std::scientific << std::setprecision(0) << floor_F << std::defaultfloat
                  << "): " << rp.pairs_far << " far-field, "
                  << rp.pairs_near << " near-field, " << rp.pairs_one_sided
                  << " one-sided, " << rp.pairs_below_floor << " below the floor\n"
                  << "    production  (aca_tolerance 1e-3): worst near " << std::scientific
                  << std::setprecision(3) << rp.worst_near << ", worst far " << rp.worst_far
                  << ", mass-weighted defect " << rp.defect_mass << "\n"
                  << "    no-truncation control:            worst near " << rn.worst_near
                  << ", worst far " << rn.worst_far
                  << ", mass-weighted defect " << rn.defect_mass << "\n"
                  << std::defaultfloat;
        verdictBelow("H2", "H-matrix near-field reciprocity, no truncation",
                     rn.worst_near, tol_recip_near, all_ok);

        // Print the worst near pair of the no-truncation matrix. With
        // compression off both directions are the same canonical-order
        // evaluation of the shared kernel, so they are the same number, and a
        // remaining asymmetry means one direction did not reach it. The M1
        // column shows which: a direction equal to its centroid estimate was
        // not refined.
        {
            size_t wi = 0, wj = 0;
            double worst = -1.0;
            const auto& C = b.mesh->face_centers;
            for (size_t i = 0; i < dn.n; ++i) {
                for (size_t j = i + 1; j < dn.n; ++j) {
                    const double a = b.areas[i] * dn.at(i, j);
                    const double c = b.areas[j] * dn.at(j, i);
                    if (a <= 0.0 || c <= 0.0) continue;
                    if (std::max(dn.at(i, j), dn.at(j, i)) < floor_F) continue;
                    const double dx = C[j][0] - C[i][0], dy = C[j][1] - C[i][1],
                                 dz = C[j][2] - C[i][2];
                    const double rr = std::sqrt(dx * dx + dy * dy + dz * dz);
                    if (!radiation::isNearFieldPair(rr, b.areas[i], b.areas[j],
                                                    cfg.nearfield_window_factor)) continue;
                    const double rel = std::fabs(a - c) / std::max(a, c);
                    if (rel > worst) { worst = rel; wi = i; wj = j; }
                }
            }
            if (worst > 0.0) {
                const auto& n_i = b.mesh->face_normals[wi];
                const auto& n_j = b.mesh->face_normals[wj];
                const double dx = C[wj][0] - C[wi][0], dy = C[wj][1] - C[wi][1],
                             dz = C[wj][2] - C[wi][2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double r = std::sqrt(r2);
                const double ci = (n_i[0] * dx + n_i[1] * dy + n_i[2] * dz) / r;
                const double cj = -(n_j[0] * dx + n_j[1] * dy + n_j[2] * dz) / r;
                const double d_size = std::sqrt(b.areas[wi]) + std::sqrt(b.areas[wj]);
                std::cout << "    worst near pair (" << wi << "," << wj << "), Ns = "
                          << std::fixed << std::setprecision(3)
                          << r / std::sqrt(std::sqrt(b.areas[wi] * b.areas[wj]))
                          << ", cos_i " << std::setprecision(5) << ci << ", cos_j " << cj
                          << ", r/4d " << std::setprecision(3) << r / (4.0 * d_size) << "\n"
                          << std::scientific << std::setprecision(6)
                          << "      F_ij  H-mat(no trunc) " << dn.at(wi, wj) << "  sparse "
                          << ds.at(wi, wj) << "  M1 " << (b.areas[wj] / PI) * ci * cj / r2
                          << "\n"
                          << "      F_ji  H-mat(no trunc) " << dn.at(wj, wi) << "  sparse "
                          << ds.at(wj, wi) << "  M1 " << (b.areas[wi] / PI) * ci * cj / r2
                          << "\n" << std::defaultfloat;
            }
        }
        verdictBelow("H2b", "H-matrix reciprocity mass defect, production",
                     rp.defect_mass, tol_hmat_recip_mass, all_ok);

        const RowStats rsh = rowSumStats(dh, b.group, -1);
        verdictBelow("H3", "H-matrix max row sum (closure, must be <= 1)", rsh.max, 1.0,
                     all_ok);

        // Agreement with the sparse builder. The two share the near/far switch
        // (radiation::isNearFieldPair), the grazing cut (kGrazingCosCut) and the
        // near-field kernel, but not the quadrature order on close pairs, which
        // the H-matrix raises above the configured order, nor the way pairs are
        // selected and stored. They are not expected to agree entry by entry
        // even with compression off.
        const AgreeResult ap = agreement(ds, dh, b, 1.0e-3, cfg.nearfield_window_factor);
        const AgreeResult an = agreement(ds, dn, b, 1.0e-3, cfg.nearfield_window_factor);
        std::cout << "  sparse vs H-matrix, entries above 1e-3 of the peak:\n"
                  << "    production     " << ap.compared << " compared, " << ap.only_sparse
                  << " sparse-only, " << ap.only_hmat << " H-matrix-only; area-weighted"
                  << " mass difference " << std::fixed << std::setprecision(4)
                  << 100.0 * ap.mass_rel << "%\n"
                  << "                   worst near " << std::scientific
                  << std::setprecision(3) << ap.worst_near << " (at Ns = " << std::fixed
                  << std::setprecision(2) << ap.worst_ns << "), worst far "
                  << std::scientific << std::setprecision(3) << ap.worst_far << "\n"
                  << "    no truncation  " << an.compared << " compared, " << an.only_sparse
                  << " sparse-only, " << an.only_hmat << " H-matrix-only; area-weighted"
                  << " mass difference " << std::fixed << std::setprecision(4)
                  << 100.0 * an.mass_rel << "%\n"
                  << "                   worst near " << std::scientific
                  << std::setprecision(3) << an.worst_near << ", worst far "
                  << an.worst_far << "\n" << std::defaultfloat;
        verdictBelow("H4", "sparse vs H-matrix worst near entry, no truncation",
                     an.worst_near, tol_hmat_agree, all_ok);
        verdictBelow("H4b", "sparse vs H-matrix area-weighted mass, production",
                     ap.mass_rel, tol_hmat_mass, all_ok);

        // The concave wedge on the H-matrix path. The bound
        // A_i F_ij <= min(A_i, A_j) in the shared kernel holds F_ij at or below
        // 1, and each clamp is reported on stderr.
        double worst_h = 0.0;
        for (double deg : {90.0, 45.0, 30.0, 10.0}) {
            BuiltMesh w = buildConcaveWedge(deg);
            auto wcfg = noTruncationConfig(w.mesh->faces.size());
            DenseVF dw = runHMatrixVF(w, wcfg);
            double mx = 0.0;
            for (size_t i = 0; i < dw.n; ++i)
                for (size_t j = 0; j < dw.n; ++j) mx = std::max(mx, dw.at(i, j));
            worst_h = std::max(worst_h, mx);
            std::cout << "    H-matrix, dihedral " << std::setw(3) << static_cast<int>(deg)
                      << " deg:  max F_ij = " << std::fixed << std::setprecision(6) << mx
                      << "\n";
        }
        verdictBelow("H5", "H-matrix max F_ij over a closing concave wedge", worst_h,
                     1.0, all_ok);
    }

    // ------------------------------------------------------------------------ ARM U
    // A near pair must get the same view factor in whichever H-matrix block it
    // lands. Skipped under negative controls, as arm H is.
    if (!inj.active()) {
        std::cout << "\n=== ARM U: same pair, same view factor, whichever BLOCK it lands in ===\n";
        std::cout << "  The H-matrix has THREE matrix-entry generators, not one:\n"
                  << "  computeViewFactorBlock (dense/small blocks), and\n"
                  << "  computeViewFactorRow / computeViewFactorColumn, the cross\n"
                  << "  generators ACA samples to build a low-rank factorization. The\n"
                  << "  first refines a close pair with the shared near-field\n"
                  << "  quadrature; until 2026-08-23 the other two did not, so whether a\n"
                  << "  pair got the near-field physics depended on where the OCTREE put\n"
                  << "  it -- not on the pair. This arm compares the production block\n"
                  << "  decomposition against the same builder collapsed onto a single\n"
                  << "  exact block (min_block_size >= n_faces), so the decomposition is\n"
                  << "  the only variable.\n"
                  << "  NOTE: reciprocity cannot see this. Both cross generators evaluate\n"
                  << "  the SAME M1 expression, and M1 satisfies A_i F_ij = A_j F_ji as an\n"
                  << "  algebraic identity, so an all-M1 block is perfectly reciprocal and\n"
                  << "  perfectly wrong. [H2] reads 4e-14 with the gap wide open.\n";

        BuiltMesh b = buildSphericalCap(0.2, 100.0, 20, 36);
        auto cfg = noTruncationConfig(b.mesh->faces.size());

        // Reference: the same builder, kernel and occlusion rays with no block
        // decomposition and no low-rank approximation. Building with
        // min_block_size >= n_faces is not equivalent: the single block still
        // passes through tryCompressToLowRank(), which caps the rank at
        // max_svd_rank (50) and reports success even when the tolerance was not
        // met.
        DenseVF dref = exactHMatrixReference(b, cfg);

        size_t near_exposed = 0, near_exposed_prod = 0;
        DenseVF dblk = runHMatrixVF(b, cfg, /*no_truncation=*/true, /*force_dense=*/false,
                                    &near_exposed, /*stress_blocks=*/true);
        DenseVF dprod = runHMatrixVF(b, cfg, /*no_truncation=*/false, /*force_dense=*/false,
                                     &near_exposed_prod, /*stress_blocks=*/true);
        // Near pairs the default block layout exposes, printed so the stressed
        // counts above are not mistaken for the default's
        size_t near_default = 0;
        (void)runHMatrixVF(b, cfg, /*no_truncation=*/true, /*force_dense=*/false,
                           &near_default, /*stress_blocks=*/false);
        const size_t cross_default = radiation::HMatrixViewFactor::crossGeneratorPairs();
        const double margin_default = radiation::HMatrixViewFactor::crossGeneratorMinROver4d();

        // Near pairs here are r < 4 (sqrt(A_i) + sqrt(A_j)), the near-field
        // window of both builders at the default nearfield_window_factor of 4.
        // The literal 4 does not follow a changed window factor.
        struct BlockAgree {
            double worst_near = 0.0;
            double mass_near = 0.0;     // area-weighted sum|a-b| / sum max(a,b)
            size_t near_compared = 0;
            size_t near_only_ref = 0;   // present in the reference, absent from the test
            size_t near_only_test = 0;
        };
        const double floor_F = cfg.visibility_threshold;
        auto compareNear = [&](const DenseVF& ref, const DenseVF& test) {
            BlockAgree g;
            const auto& C = b.mesh->face_centers;
            double absdiff = 0.0, maxsum = 0.0;
            for (size_t i = 0; i < ref.n; ++i) {
                for (size_t j = 0; j < ref.n; ++j) {
                    if (i == j) continue;
                    const double a = ref.at(i, j), t = test.at(i, j);
                    if (a < floor_F && t < floor_F) continue;
                    const double dx = C[j][0] - C[i][0], dy = C[j][1] - C[i][1],
                                 dz = C[j][2] - C[i][2];
                    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const double d4 = 4.0 * (std::sqrt(b.areas[i]) + std::sqrt(b.areas[j]));
                    if (r >= d4) continue;                       // far field, not this arm
                    absdiff += b.areas[i] * std::fabs(a - t);
                    maxsum += b.areas[i] * std::max(a, t);
                    if (a == 0.0) { ++g.near_only_test; continue; }
                    if (t == 0.0) { ++g.near_only_ref; continue; }
                    ++g.near_compared;
                    g.worst_near = std::max(g.worst_near, std::fabs(a - t) / std::max(a, t));
                }
            }
            g.mass_near = (maxsum > 0.0) ? absdiff / maxsum : 0.0;
            return g;
        };

        const BlockAgree gb = compareNear(dref, dblk);
        const BlockAgree gp = compareNear(dref, dprod);

        std::cout << "  " << b.mesh->faces.size() << " faces; near-field window r < 4d,"
                  << " entries >= visibility_threshold\n"
                  << "    at LIBRARY DEFAULTS the ACA cross generators see " << near_default
                  << " near pairs here (" << cross_default << " pairs of any kind";
        if (cross_default > 0) {
            std::cout << ", closest approach r/4d = " << std::fixed << std::setprecision(3)
                      << margin_default;
        } else {
            std::cout << ", so ACA never runs on this mesh at defaults";
        }
        std::cout << ")\n"
                  << "    -- so this arm runs\n"
                  << "    a STRESSED block layout (min_block_size 16, aca_min_block_size 16)"
                  << " to put real near pairs through them\n"
                  << "    stressed: " << near_exposed << " near pairs (no truncation), "
                  << near_exposed_prod << " (production tolerances)\n"
                  << "    vs the single-block reference, NO TRUNCATION: "
                  << gb.near_compared << " compared, " << gb.near_only_ref
                  << " reference-only, " << gb.near_only_test << " test-only;"
                  << " worst " << std::scientific << std::setprecision(3) << gb.worst_near
                  << ", area-weighted mass " << std::fixed << std::setprecision(4)
                  << 100.0 * gb.mass_near << "%\n"
                  << "    vs the single-block reference, PRODUCTION config:  "
                  << gp.near_compared << " compared, " << gp.near_only_ref
                  << " reference-only, " << gp.near_only_test << " test-only;"
                  << " worst " << std::scientific << std::setprecision(3) << gp.worst_near
                  << ", area-weighted mass " << std::fixed << std::setprecision(4)
                  << 100.0 * gp.mass_near << "%\n" << std::defaultfloat;

        // [U0] requires that the cross generators met near pairs, so that [U1]
        // cannot pass by measuring nothing
        verdictAbove("U0", "near pairs reaching the ACA cross generators",
                     static_cast<double>(near_exposed), min_cross_near_pairs, all_ok);
        verdictBelow("U1", "block-decomposition dependence of a near pair, no truncation",
                     gb.worst_near, tol_unify_near, all_ok);
        verdictBelow("U2", "block-decomposition dependence, near-field mass, production",
                     gp.mass_near, tol_unify_mass, all_ok);
    }

    // ------------------------------------------------------------------------ ARM M
    // The Monte Carlo ray-gather builder. Skipped under negative controls, as
    // arm H is.
    if (!inj.active()) {
        std::cout << "\n=== ARM M: the MONTE-CARLO ray-gather builder ===\n";
        std::cout << "  radiation.use_monte_carlo_vf selects a THIRD in-engine builder,\n"
                  << "  because H-matrix build memory is infeasible above roughly 4M\n"
                  << "  faces. Until 2026-08-23 it was ungated, it was NOT reciprocal at\n"
                  << "  any ray budget, and it had no near-field treatment at all: a\n"
                  << "  touching pair was estimated by the same centroid-launched\n"
                  << "  hemisphere sampler as a distant one, so it carried exactly the\n"
                  << "  M1 bias the other two builders removed. It now combines the two\n"
                  << "  directions of each pair and takes in-window pairs from the shared\n"
                  << "  quadrature. This arm holds that.\n";

        // A 12 x 20 cap (460 faces): small enough for 200,000 rays per face to
        // take seconds, and coarse enough that much of its coupling is near
        // field, where the builder uses the shared quadrature
        BuiltMesh b = buildSphericalCap(0.2, 100.0, 12, 20);
        auto cfg = noTruncationConfig(b.mesh->faces.size());
        const double f_closed = ingersollTerrainVF(0.2 * 100.0, 50.0);
        const int rays = 200000;

        DenseVF dm = runMonteCarloVF(b, cfg, rays);
        DenseVF ds = runProductionVF(b, cfg, Injection{}, nullptr);

        auto meanRowSum = [](const DenseVF& d) {
            double m = 0.0;
            for (size_t i = 0; i < d.n; ++i) {
                double row = 0.0;
                for (size_t j = 0; j < d.n; ++j) row += d.at(i, j);
                m += row;
            }
            return m / static_cast<double>(d.n);
        };
        const double mean_m = meanRowSum(dm);
        const double mean_s = meanRowSum(ds);

        std::cout << "  " << b.mesh->faces.size() << " faces, " << rays
                  << " rays/face; the SPARSE builder on this same mesh reads "
                  << std::fixed << std::setprecision(6) << mean_s << " ("
                  << std::showpos << std::setprecision(4)
                  << 100.0 * (mean_s / f_closed - 1.0) << "%" << std::noshowpos
                  << "), so the cap's faceting residual is common to both\n";

        // [M1] The closed form. The tolerance is wider than [I1] by the sampling
        // error, which falls as 1/sqrt(rays) and is smaller on a row sum than on
        // a single entry.
        verdict("M1", "MC terrain VF, mean over cap faces", mean_m, f_closed,
                tol_mc_ingersoll, all_ok);

        // [M2] Reciprocity. The builder combines both directions of each pair,
        // so this is held at round-off.
        const double floor_F = cfg.visibility_threshold;
        const RecipResult rm = reciprocity(dm, b, cfg.nearfield_window_factor, floor_F);
        std::cout << "  MC reciprocity, entries >= " << std::scientific
                  << std::setprecision(0) << floor_F << std::defaultfloat << ": "
                  << rm.pairs_far << " far, " << rm.pairs_near << " near, "
                  << rm.pairs_one_sided << " one-sided\n";
        verdictBelow("M2", "MC reciprocity, worst |A_i F_ij / A_j F_ji - 1|",
                     std::max(rm.worst_near, rm.worst_far), tol_mc_recip, all_ok);

        // [M3] Agreement with the sparse builder in the near field, where both
        // use the shared quadrature. The far field is a sampling estimate and is
        // printed, not scored.
        const AgreeResult am = agreement(ds, dm, b, 1.0e-3, cfg.nearfield_window_factor);
        std::cout << "  MC vs SPARSE, entries above 1e-3 of peak: " << am.compared
                  << " compared, " << am.only_sparse << " sparse-only, " << am.only_hmat
                  << " MC-only; area-weighted mass disagreement " << std::fixed
                  << std::setprecision(4) << 100.0 * am.mass_rel << "%, worst near "
                  << std::scientific << std::setprecision(3) << am.worst_near
                  << ", worst far " << am.worst_far << std::defaultfloat << "\n";
        verdictBelow("M3", "MC vs sparse, worst NEAR-field entry disagreement",
                     am.worst_near, tol_mc_agree_near, all_ok);

        // [M0] The mesh must present near pairs, or [M3] would pass by measuring
        // nothing.
        verdictAbove("M0", "near-field pairs this mesh actually presents",
                     static_cast<double>(rm.pairs_near), 100.0, all_ok);
    }

    // ------------------------------------------------------------------------
    std::cout << "\n=== NOT COVERED BY THIS PROGRAM ===\n";
    std::cout << "  * the OFFLINE sweep + assembler (mc_ref_pp + assemble_vf.py):\n"
              << "    gated separately by tools/vf_referee/test_vf_assembler_gate.py,\n"
              << "    and cross-checked against this builder by\n"
              << "    tools/vf_referee/test_vf_cross_agreement.py.\n";
    std::cout << "  * the Monte-Carlo builder's FAR field. Arm M gates its closure, its\n"
              << "    reciprocity and its NEAR-field agreement with the sparse builder;\n"
              << "    the far field is a sampling estimate and is reported, not gated.\n"
              << "    Nothing here runs it at production scale (>4M faces) either.\n";
    std::cout << "  * the H-matrix builder's FAR field. Arm H gates its near-field\n"
              << "    kernel, its closure and its agreement with the sparse builder, but\n"
              << "    its ACA low-rank compression is scored only by the printed\n"
              << "    far-field reciprocity residual, not by a verdict.\n";
    std::cout << "  * fault injection does not reach arm H: the hooks perturb the dense\n"
              << "    matrix runProductionVF returns, so arm H is SKIPPED under\n"
              << "    PTM_VFGATE_INJECT_*, not silently passed.\n";
    std::cout << "  * the GPU BVH visibility path (benchmark_gpu_visibility): the\n"
              << "    calculator above uses Embree on the CPU in every configuration.\n";
    std::cout << "  * the radiosity SOLVE. This program scores geometry only.\n";

    if (g_injection_failed) {
        std::cout << "\n[test_vf_production] FAULT INJECTION REQUESTED BUT NOT APPLIED on at\n"
                  << "[test_vf_production] least one arm (see INJECTION ERROR above). A\n"
                  << "[test_vf_production] control that perturbed nothing is not a control.\n";
        std::cerr << "test_vf_production: requested fault injection could not be applied\n";
        return 3;
    }

    if (inj.active()) {
        std::cout << "\n[test_vf_production] NEGATIVE CONTROL RUN -- verdicts above describe\n"
                  << "[test_vf_production] the detector, not production. Exit status "
                  << (all_ok ? 0 : 1) << ".\n";
        return all_ok ? 0 : 1;
    }

    if (all_ok) {
        std::cout << "\n[test_vf_production] PASS: every closed-form verdict met its tolerance\n"
                  << "                     on the production ViewFactorCalculator.\n";
        return 0;
    }
    std::cout << "\n[test_vf_production] at least one verdict FAILED (see above).\n";
    return 1;
}
