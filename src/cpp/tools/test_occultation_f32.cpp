/**
 * @file test_occultation_f32.cpp
 * @brief Float32 occultation light curve (occultation_f32.h) against the float64 definition.
 *
 * The float32 copy is written for a GPU port of the thermal kernel, and this test runs both on the
 * CPU with no GPU, SPICE or mesh. The float64 definition is in occultation.h. Geometry: the Sun
 * passes behind the occulter on a straight track with impact parameter 0.25 a_j, at Europa/Jupiter
 * and Moon/Earth scales, over one interval that starts 0.3 dt before the body-center first contact
 * for zero impact. The Europa interval (1600 s) holds the whole body-center ingress of about 90 s.
 * The lunar interval (3600 s) holds its first contact and about 40 minutes of an ingress that lasts
 * about 65 minutes. 400 faces cover the hemisphere toward +x. For the uniform and the
 * Neckel and Labs laws the test passes when |E32 - E64| < 1e-4 at 65 times per face, every face has
 * the same number of contacts in both and each contact time agrees within 0.1 s, and the correction
 * integral over each of 8 substeps agrees within 1e-4 of the face's eclipse deficit
 * Int D0 (1 - E) dt over the interval. Prints PASSED and exits 0, otherwise FAILED and exit 1.
 *
 * Build: cmake --build build --target test_occultation_f32
 * Run:   ./build/bin/test_occultation_f32
 */
#include "illumination/occultation.h"
#include "illumination/occultation_f32.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace ptm::occ;
namespace sd = ptm::sdisk;

static int g_failures = 0;
/// Print one result with its value and tolerance, and count a failure.
static void check(bool ok, const std::string& what, double got, double tol) {
    if (!ok) ++g_failures;
    std::printf("  [%s] %-70s %-11.4g (tol %.3g)\n", ok ? "PASS" : "FAIL", what.c_str(), got, tol);
}

/// Body radius Rb, occulter distance dOcc and radius Ro, Sun distance dSun [km], synodic rate
/// v_deg_h [deg h^-1] and interval length dt [s].
struct Case { const char* name; double Rb, dOcc, Ro, dSun, v_deg_h, dt; };

int main() {
    std::printf("test_occultation_f32: float32 mirror vs double definition\n");
    const double Rs = 695700.0;
    const Case cases[2] = {{"Europa (Jupiter)", 1560.8, 671100.0, 71492.0, 7.78e8, 4.2205, 1600.0},
                           {"Moon (Earth)", 1737.4, 384400.0, 6378.0, 1.496e8, 0.5079, 3600.0}};
    for (const Case& c : cases) {
        const double v = c.v_deg_h * M_PI / 180.0 / 3600.0;
        const double as = std::asin(Rs / c.dSun), aj = std::asin(c.Ro / c.dOcc);
        const double t_c1 = -(aj + as) / v;             // body-center first contact (impact 0)
        // The interval starts 0.3 dt before the body-center first contact. Track nodes are at most
        // 300 s apart and at least 17. The float32 track holds 7 floats per node: Sun xyz, occulter
        // xyz and the limb radius [km].
        const double t0 = t_c1 - 0.3 * c.dt, t1 = t0 + c.dt;
        const int K = std::max(16, static_cast<int>(std::ceil(c.dt / 300.0)));
        PositionTrack tr; tr.t0 = t0; tr.t1 = t1;
        std::vector<float> nodes;
        const double b = 0.25 * aj;   // impact parameter [rad]
        for (int j = 0; j <= K; ++j) {
            const double t = t0 + c.dt * j / K;
            const double ax = v * t;
            const Vec3 sun = {{c.dSun * std::cos(ax) * std::cos(b), c.dSun * std::sin(ax) * std::cos(b), c.dSun * std::sin(b)}};
            const Vec3 occ = {{c.dOcc, 0.0, 0.0}};
            tr.sun.push_back(sun); tr.occ.push_back(occ); tr.r_occ.push_back(c.Ro);
            for (int q = 0; q < 3; ++q) nodes.push_back(static_cast<float>(sun[q]));
            for (int q = 0; q < 3; ++q) nodes.push_back(static_cast<float>(occ[q]));
            nodes.push_back(static_cast<float>(c.Ro));
        }
        for (int law = 0; law < 2; ++law) {
            HiddenFractionTable tab;
            tab.build(law ? &sd::neckelLabs1994Bolometric() : nullptr, 0.99 * aj / as, 1.01 * aj / as * 1.01);
            std::vector<float> tv(tab.values().begin(), tab.values().end());
            f32::Table ft;
            if (!tab.uniform()) { ft.v = tv.data(); ft.n_u = tab.nU(); ft.n_rho = tab.nRho();
                                  ft.rho_lo = static_cast<float>(tab.rhoLo()); ft.rho_hi = static_cast<float>(tab.rhoHi()); }
            double maxE = 0.0, maxC = 0.0, maxI = 0.0;
            int n_faces_active = 0, contact_count_mismatch = 0;
            // Faces on the hemisphere toward +x (the occulter and Sun side), a spiral in x
            const int NF = 400;
            for (int i = 0; i < NF; ++i) {
                const double zf = 1.0 - (i + 0.5) / NF;          // x component in (0, 1)
                const double r = std::sqrt(std::max(0.0, 1.0 - zf * zf)), ph = i * 2.399963229728653;
                const Vec3 face = {{c.Rb * zf, c.Rb * r * std::cos(ph), c.Rb * r * std::sin(ph)}};
                const float ff[3] = {static_cast<float>(face[0]), static_cast<float>(face[1]), static_cast<float>(face[2])};
                const float span = static_cast<float>(c.dt);
                for (int s = 0; s <= 64; ++s) {
                    const double t = t0 + c.dt * s / 64.0;
                    const double e64 = visibleFraction(faceGeometryAt(tr, face, Rs, t), tab);
                    const double e32 = f32::visibleFraction(f32::geomAt(nodes.data(), K + 1, span, ff, static_cast<float>(Rs),
                                                                        static_cast<float>(t - t0)), ft);
                    maxE = std::max(maxE, std::fabs(e64 - e32));
                }
                // Contacts: a face whose contact count differs is counted as a failure and skipped.
                // The float32 times are seconds from t0.
                const std::vector<double> con = faceContacts(tr, face, Rs);
                float c32[f32::kMaxContacts];
                const int n32 = f32::faceContacts(nodes.data(), K + 1, span, ff, static_cast<float>(Rs), c32);
                if (static_cast<int>(con.size()) != n32) { ++contact_count_mismatch; continue; }
                for (int k = 0; k < n32; ++k) maxC = std::max(maxC, std::fabs((con[k] - t0) - c32[k]));
                if (con.empty()) continue;
                ++n_faces_active;
                // Substep integrals [J m^-2], scaled by the eclipse deficit from a 4000-step
                // midpoint sum. D0, D1 are the direct flux at the two frames [W m^-2].
                const double D0 = 23.0, D1 = 22.0;
                const double E0 = visibleFraction(faceGeometryAt(tr, face, Rs, t0), tab);
                const double E1 = visibleFraction(faceGeometryAt(tr, face, Rs, t1), tab);
                double deficit = 0.0;
                for (int s = 0; s < 4000; ++s) {
                    const double t = t0 + (s + 0.5) * c.dt / 4000.0;
                    deficit += D0 * (1.0 - visibleFraction(faceGeometryAt(tr, face, Rs, t), tab)) * c.dt / 4000.0;
                }
                for (int s = 0; s < 8; ++s) {
                    const double a = t0 + s * c.dt / 8, bb = t0 + (s + 1) * c.dt / 8;
                    const double i64 = correctionIntegral(tr, face, Rs, tab, con, D0, D1, E0, E1, a, bb);
                    const float i32 = f32::correctionIntegral(nodes.data(), K + 1, span, ff, static_cast<float>(Rs), ft, c32, n32,
                                                              static_cast<float>(D0), static_cast<float>(D1),
                                                              static_cast<float>(E0), static_cast<float>(E1),
                                                              static_cast<float>(a - t0), static_cast<float>(bb - t0));
                    if (deficit > 0.0) maxI = std::max(maxI, std::fabs(i64 - i32) / deficit);
                }
            }
            const std::string tag = std::string(c.name) + (law ? ", neckel_labs" : ", uniform");
            std::printf("     %s: %d faces with contacts of %d\n", tag.c_str(), n_faces_active, NF);
            check(maxE < 1e-4, "max |E32 - E64|, " + tag, maxE, 1e-4);
            check(contact_count_mismatch == 0 && maxC < 0.1, "max contact-time difference (s), " + tag, maxC, 0.1);
            check(maxI < 1e-4, "max substep-integral difference / eclipse deficit, " + tag, maxI, 1e-4);
        }
    }
    std::printf("test_occultation_f32: %s (%d failures)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
