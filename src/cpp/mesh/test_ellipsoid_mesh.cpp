/**
 * @file test_ellipsoid_mesh.cpp
 * @brief Test of MeshUtils::createEllipsoidMesh: facet geometry must come from the
 *        ellipsoid vertices, whatever the object held before.
 *
 * createEllipsoidMesh() maps a unit icosphere onto a triaxial ellipsoid and must
 * recompute facet centroids, normals and latitudes from the moved vertices. The
 * engine calls it after setupMesh() has filled those arrays for a sphere of the
 * same facet count. The checks are:
 *
 * A. Order independence. The same call on a fresh MeshUtils is the reference, and
 *    the engine's call order must agree with it with no tolerance.
 * B. Analytic normal. The outward normal of x^2/a^2 + y^2/b^2 + z^2/c^2 = 1 is
 *    parallel to (x/a^2, y/b^2, z/c^2). Its direction does not change along a
 *    radial line, so evaluated at the facet centroid it is the normal at the
 *    centroid's radial projection onto the surface. The stored normal must be at
 *    least ten times closer to it than the radial direction is, and its deviation
 *    must fall by a factor of at least 1.5 per refinement level.
 * C. Consistency. Every facet centroid is the mean of its three vertices, and every
 *    vertex satisfies the ellipsoid equation to 1e-12.
 *
 * The radial-versus-analytic angle is printed, since on an ellipsoid the radial
 * direction is not the surface normal (on a sphere it is, which is why setupMesh
 * uses it there). The analytic_radial_normals flag must be false.
 *
 * Usage: test_ellipsoid_mesh [--dump <prefix>] [--resolution N]
 * --dump writes <prefix>_prod_res<N>.csv and <prefix>_fresh_res<N>.csv with the
 * per-facet geometry of both meshes. The checks run in either case.
 */

#include "mesh_utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using ptm::Mesh;
using ptm::MeshUtils;

namespace {

// The triaxial test body. On a near-sphere the geometry of the sphere left by
// setupMesh() would be almost right, and check A could not separate the two.
constexpr double kA = 7.0;   // km, semi-axis along X
constexpr double kB = 5.0;   // km, semi-axis along Y
constexpr double kC = 3.0;   // km, semi-axis along Z

double norm3(const std::array<double, 3>& v) {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

std::array<double, 3> unit3(std::array<double, 3> v) {
    const double n = norm3(v);
    if (n > 0.0) { v[0] /= n; v[1] /= n; v[2] /= n; }
    return v;
}

double dot3(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Angle in degrees between two unit vectors, computed via the chord length so
// it stays accurate for small angles (acos of a near-1 dot product does not).
double angle_deg(const std::array<double, 3>& u, const std::array<double, 3>& v) {
    const std::array<double, 3> d{{u[0] - v[0], u[1] - v[1], u[2] - v[2]}};
    const std::array<double, 3> s{{u[0] + v[0], u[1] + v[1], u[2] + v[2]}};
    return 2.0 * std::atan2(norm3(d), norm3(s)) * 180.0 / M_PI;
}

// Outward analytic normal at p, or at the surface point on the radial line through p
std::array<double, 3> analytic_normal(const std::array<double, 3>& p) {
    return unit3({{p[0] / (kA * kA), p[1] / (kB * kB), p[2] / (kC * kC)}});
}

// Planetocentric latitude asin(z/r) [deg], despite the name. Not the geodetic latitude.
double geodetic_lat_deg(const std::array<double, 3>& c) {
    const double r = norm3(c);
    return (r > 0.0) ? std::asin(c[2] / r) * 180.0 / M_PI : 0.0;
}

double lon_deg(const std::array<double, 3>& c) {
    return std::atan2(c[1], c[0]) * 180.0 / M_PI;
}

struct Stats {
    double max = 0.0;
    double mean = 0.0;
    size_t n = 0;
    void add(double v) { max = std::max(max, v); mean += v; ++n; }
    double avg() const { return n ? mean / static_cast<double>(n) : 0.0; }
};

// Build the ellipsoid in the engine's call order: set the body radius, then
// setMeshResolution() (which runs setupMesh() and fills the facet arrays for a
// sphere), then createEllipsoidMesh() at the same resolution.
std::shared_ptr<Mesh> build_production_order(int resolution) {
    MeshUtils mu;
    mu.setBodyRadius(std::cbrt(kA * kB * kC));   // BodyShape::meanRadiusKm()
    mu.setMeshResolution(resolution);            // -> setupMesh(), fills face arrays
    mu.createEllipsoidMesh(resolution, kA, kB, kC);
    auto m = mu.getMesh();
    return m;
}

// The reference: the same call on a fresh object, whose facet arrays are empty
std::shared_ptr<Mesh> build_fresh_order(int resolution) {
    MeshUtils mu;
    mu.setBodyRadius(std::cbrt(kA * kB * kC));
    mu.createEllipsoidMesh(resolution, kA, kB, kC);
    return mu.getMesh();
}

// Triangle area straight from the mesh's own vertices (what getFaceArea does).
double tri_area(const Mesh& m, size_t i) {
    const auto& f = m.faces[i];
    const auto& v0 = m.vertices[f[0]];
    const auto& v1 = m.vertices[f[1]];
    const auto& v2 = m.vertices[f[2]];
    const std::array<double, 3> e1{{v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]}};
    const std::array<double, 3> e2{{v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]}};
    const std::array<double, 3> cr{{e1[1] * e2[2] - e1[2] * e2[1],
                                    e1[2] * e2[0] - e1[0] * e2[2],
                                    e1[0] * e2[1] - e1[1] * e2[0]}};
    return 0.5 * norm3(cr);
}

void dump_csv(const std::string& path, const Mesh& m) {
    std::ofstream out(path);
    if (!out) {
        std::cerr << "  (could not open dump file " << path << ")\n";
        return;
    }
    out << std::setprecision(17);
    out << "face,cx,cy,cz,nx,ny,nz,area,lat_deg,lon_deg\n";
    for (size_t i = 0; i < m.faces.size(); ++i) {
        const auto& c = m.face_centers[i];
        const auto& n = m.face_normals[i];
        out << i << ',' << c[0] << ',' << c[1] << ',' << c[2] << ','
            << n[0] << ',' << n[1] << ',' << n[2] << ','
            << tri_area(m, i) << ','
            << geodetic_lat_deg(c) << ',' << lon_deg(c) << '\n';
    }
    std::cout << "  dumped " << m.faces.size() << " faces -> " << path << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    int resolution = 4;
    std::string dump_prefix;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump_prefix = argv[++i];
        } else if (std::strcmp(argv[i], "--resolution") == 0 && i + 1 < argc) {
            resolution = std::atoi(argv[++i]);
        } else {
            std::cerr << "usage: test_ellipsoid_mesh [--dump <prefix>] [--resolution N]\n";
            return 2;
        }
    }

    std::cout << "=== test_ellipsoid_mesh ===\n"
              << "Ellipsoid semi-axes a,b,c = " << kA << ", " << kB << ", " << kC << " km"
              << "   (mean radius " << std::cbrt(kA * kB * kC) << " km)\n"
              << "Resolution " << resolution << "\n\n";

    bool ok = true;

    auto prod = build_production_order(resolution);
    auto fresh = build_fresh_order(resolution);
    if (!prod || !fresh || prod->faces.empty()) {
        std::cerr << "FAIL: mesh construction produced no faces\n";
        return 1;
    }

    // ---------------------------------------------------------------- A ----
    // Order independence. No tolerance: the two call orders run the same code on the
    // same vertices, so any difference means stale arrays from setupMesh() were kept.
    std::cout << "[A] order independence (production order vs fresh object)\n";
    if (prod->faces.size() != fresh->faces.size()) {
        std::cerr << "FAIL: face counts differ (" << prod->faces.size()
                  << " vs " << fresh->faces.size() << ")\n";
        return 1;
    }
    size_t n_center_diff = 0, n_normal_diff = 0, n_lat_diff = 0;
    Stats center_err, normal_err, lat_err;
    for (size_t i = 0; i < prod->faces.size(); ++i) {
        const auto& cp = prod->face_centers[i];
        const auto& cf = fresh->face_centers[i];
        const double dc = norm3({{cp[0] - cf[0], cp[1] - cf[1], cp[2] - cf[2]}});
        if (dc != 0.0) { ++n_center_diff; center_err.add(dc); }

        const double dn = angle_deg(unit3(prod->face_normals[i]), unit3(fresh->face_normals[i]));
        if (prod->face_normals[i] != fresh->face_normals[i]) { ++n_normal_diff; }
        normal_err.add(dn);

        const double dl = std::fabs(prod->latitudes[i] - fresh->latitudes[i]);
        if (dl != 0.0) { ++n_lat_diff; }
        lat_err.add(dl);
    }
    std::cout << "    face_centers differing : " << n_center_diff << " / " << prod->faces.size()
              << "   max |dc| = " << center_err.max << " km,  mean " << center_err.avg() << " km\n"
              << "    face_normals differing : " << n_normal_diff << " / " << prod->faces.size()
              << "   max angle = " << normal_err.max << " deg, mean " << normal_err.avg() << " deg\n"
              << "    latitudes  differing : " << n_lat_diff << " / " << prod->faces.size()
              << "   max |dlat| = " << lat_err.max << " deg, mean " << lat_err.avg() << " deg\n";
    if (n_center_diff || n_normal_diff || n_lat_diff) {
        std::cout << "    -> FAIL: createEllipsoidMesh output depends on prior object state\n";
        ok = false;
    } else {
        std::cout << "    -> PASS\n";
    }

    // Areas come from the vertices, not from the stored arrays, so they agree in both
    // orders even when the stored arrays are stale. Printed, not checked.
    size_t n_area_diff = 0;
    for (size_t i = 0; i < prod->faces.size(); ++i)
        if (tri_area(*prod, i) != tri_area(*fresh, i)) ++n_area_diff;
    std::cout << "    face areas differing   : " << n_area_diff << " / " << prod->faces.size()
              << "   (areas are derived from vertices on demand, not cached)\n\n";

    // ---------------------------------------------------------------- B ----
    // Analytic surface normal, on the mesh built in the engine's order
    std::cout << "[B] analytic ellipsoid normal, production-order mesh\n";
    Stats vs_analytic, radial_vs_analytic;
    for (size_t i = 0; i < prod->faces.size(); ++i) {
        const auto& c = prod->face_centers[i];
        const auto na = analytic_normal(c);
        vs_analytic.add(angle_deg(unit3(prod->face_normals[i]), na));
        radial_vs_analytic.add(angle_deg(unit3(c), na));
    }
    std::cout << "    stored normal vs analytic : max " << vs_analytic.max
              << " deg, mean " << vs_analytic.avg() << " deg\n"
              << "    RADIAL       vs analytic : max " << radial_vs_analytic.max
              << " deg, mean " << radial_vs_analytic.avg() << " deg"
              << "   <- the error a radial-normal substitution would carry here\n";
    // The stored normal must be ten times closer to the analytic normal than the
    // radial direction is. On this body the radial direction is off by tens of
    // degrees, so the factor of 10 is a loose bound that a stale normal still fails.
    const double kMargin = 10.0;
    if (!(vs_analytic.max * kMargin < radial_vs_analytic.max)) {
        std::cout << "    -> FAIL: stored normals are not surface-fitted\n";
        ok = false;
    } else {
        std::cout << "    -> PASS (stored normal is "
                  << (radial_vs_analytic.max / std::max(vs_analytic.max, 1e-300))
                  << "x closer to analytic than radial is)\n";
    }

    // A discretization error falls under refinement, and a stale or misassigned normal
    // does not. Only a ratio of at least 1.5 per level is required, not a fixed order
    // of convergence, because the distribution of triangle shapes also changes.
    std::cout << "    refinement (production order), max deviation from analytic:\n";
    double prev = 0.0;
    bool monotone = true;
    for (int r = 2; r <= std::max(resolution, 5); ++r) {
        auto m = build_production_order(r);
        Stats s;
        for (size_t i = 0; i < m->faces.size(); ++i)
            s.add(angle_deg(unit3(m->face_normals[i]), analytic_normal(m->face_centers[i])));
        std::cout << "      res " << r << "  (" << m->faces.size() << " faces)  max "
                  << std::setw(12) << s.max << " deg  mean " << std::setw(12) << s.avg() << " deg";
        if (prev > 0.0) {
            const double ratio = prev / std::max(s.max, 1e-300);
            std::cout << "   ratio " << ratio;
            if (ratio < 1.5) monotone = false;
        }
        std::cout << "\n";
        prev = s.max;
    }
    if (!monotone) {
        std::cout << "    -> FAIL: deviation from the analytic normal does not shrink"
                     " under refinement\n";
        ok = false;
    } else {
        std::cout << "    -> PASS (deviation shrinks under refinement)\n";
    }
    std::cout << "\n";

    // ---------------------------------------------------------------- C ----
    std::cout << "[C] internal consistency of the production-order mesh\n";
    Stats centroid_err;
    for (size_t i = 0; i < prod->faces.size(); ++i) {
        const auto& f = prod->faces[i];
        const auto& v0 = prod->vertices[f[0]];
        const auto& v1 = prod->vertices[f[1]];
        const auto& v2 = prod->vertices[f[2]];
        const std::array<double, 3> mid{{(v0[0] + v1[0] + v2[0]) / 3.0,
                                         (v0[1] + v1[1] + v2[1]) / 3.0,
                                         (v0[2] + v1[2] + v2[2]) / 3.0}};
        const auto& c = prod->face_centers[i];
        centroid_err.add(norm3({{c[0] - mid[0], c[1] - mid[1], c[2] - mid[2]}}));
    }
    std::cout << "    |face_center - vertex centroid| : max " << centroid_err.max
              << " km, mean " << centroid_err.avg() << " km\n";
    if (centroid_err.max > 1e-12) {
        std::cout << "    -> FAIL: face centers are not the centroids of their own vertices\n";
        ok = false;
    } else {
        std::cout << "    -> PASS\n";
    }

    // Every vertex must satisfy the ellipsoid equation. This checks the geometry
    // itself, independent of the stored arrays.
    Stats surf_err;
    for (const auto& v : prod->vertices)
        surf_err.add(std::fabs(v[0] * v[0] / (kA * kA) + v[1] * v[1] / (kB * kB) +
                               v[2] * v[2] / (kC * kC) - 1.0));
    std::cout << "    |x^2/a^2+y^2/b^2+z^2/c^2 - 1| over vertices : max " << surf_err.max << "\n";
    if (surf_err.max > 1e-12) {
        std::cout << "    -> FAIL: vertices are not on the requested ellipsoid\n";
        ok = false;
    } else {
        std::cout << "    -> PASS\n";
    }

    // On an ellipsoid the surface normal is not radial, so the flag must be false and
    // consumers may recompute winding normals (PTM_ILLUM_TRUE_NORMALS)
    std::cout << "\n[flag] analytic_radial_normals = "
              << (prod->analytic_radial_normals ? "true" : "false")
              << "   (must be false: an ellipsoid's normal is not radial -- see the"
                 " RADIAL-vs-analytic figure above)\n";
    if (prod->analytic_radial_normals) {
        std::cout << "    -> FAIL\n";
        ok = false;
    } else {
        std::cout << "    -> PASS\n";
    }

    if (!dump_prefix.empty()) {
        std::cout << "\n";
        dump_csv(dump_prefix + "_prod_res" + std::to_string(resolution) + ".csv", *prod);
        dump_csv(dump_prefix + "_fresh_res" + std::to_string(resolution) + ".csv", *fresh);
    }

    std::cout << "\n=== " << (ok ? "ALL CHECKS PASSED" : "FAILURES ABOVE") << " ===\n";
    return ok ? 0 : 1;
}
