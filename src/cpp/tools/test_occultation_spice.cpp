/**
 * @file test_occultation_spice.cpp
 * @brief Test of occultation contact times (occultation.h) against the SPICE occultation search gfoclt.
 *
 * Eclipses of the Sun by the Earth seen from the Moon (four events) and by Jupiter seen from Europa
 * (two events), observed from the body center. gfoclt treats both bodies as triaxial ellipsoids. The
 * test exercises effectiveLimbRadius with the SPICE radii and pole, faceGeometry and faceContacts
 * together. Both sides use aberration correction "LT", because gfoclt has no stellar-aberration
 * option (the engine uses "LT+S"), and both use the SPICE solar radius. Pass: for each event,
 * faceContacts finds as many contacts as gfoclt (C1 and C4 of the first "ANY" window, and C2 and C3
 * of the first "FULL" window if there is one), and every contact time agrees within 1 s. The contact
 * error with a spherical primary of mean radius and with the solar radius 695,700 km is printed,
 * not checked. Exit 0 when every event passes, 1 otherwise.
 *
 * Needs SPICE kernels under $PTM_SPICE_KERNELS, or data/kernels relative to the working directory:
 * lsk/naif0012.tls, pck/pck00011.tpc, spk/de440s.bsp, and spk/jup365.bsp for the Europa events
 * (skipped with a message without it). Without the first three, or if loading fails, it prints
 * SKIPPED and exits 77.
 *
 * Build: cmake --build build --target test_occultation_spice
 * Run:   ./build/bin/test_occultation_spice   (from the repository root)
 */
#include "illumination/occultation.h"

#include <SpiceUsr.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

using namespace ptm::occ;

static int g_failures = 0;
/// True if a file exists at `p`.
static bool exists(const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0; }

/// Sun and occulter positions relative to the observer [km].
struct Pos { Vec3 sun, occ; };
/// Positions of the Sun and `primary` seen from `target` at ephemeris time et [s], in `frame`, LT corrected.
static Pos positions(const char* target, const char* frame, const char* primary, double et) {
    double p[3], lt;
    Pos r;
    spkpos_c("SUN", et, frame, "LT", target, p, &lt);
    r.sun = {{p[0], p[1], p[2]}};
    spkpos_c(primary, et, frame, "LT", target, p, &lt);
    r.occ = {{p[0], p[1], p[2]}};
    return r;
}

/// Radius of `body` along axis 0, 1 or 2 from the PCK RADII variable [km].
static double radiusKm(const char* body, int axis) {
    SpiceInt n; double r[3];
    bodvrd_c(body, "RADII", 3, &n, r);
    return r[axis];
}

/// Spheroid of `primary` at et: a = mean of the two equatorial radii, c = polar radius, and the
/// pole (third axis of IAU_<primary>) expressed in `target_frame`.
static OcculterFigure figureAt(const char* primary, const char* target_frame, double et) {
    OcculterFigure F;
    F.a_km = 0.5 * (radiusKm(primary, 0) + radiusKm(primary, 1));
    F.c_km = radiusKm(primary, 2);
    double R[3][3];
    const std::string from = std::string("IAU_") + primary;
    pxform_c(from.c_str(), target_frame, et, R);
    F.pole = {{R[0][2], R[1][2], R[2][2]}};
    return F;
}

// Occultation windows of the Sun by `primary` seen from `target` in [et0, et1], search step `step`
// [s]: occtyp "ANY" gives [C1, C4], "FULL" gives [C2, C3].
static std::vector<std::pair<double, double>> gfWindows(const char* occtyp, const char* primary, const char* target,
                                                        double et0, double et1, double step) {
    SPICEDOUBLE_CELL(cnfine, 200);
    SPICEDOUBLE_CELL(result, 200);
    scard_c(0, &cnfine); scard_c(0, &result);
    wninsd_c(et0, et1, &cnfine);
    const std::string pf = std::string("IAU_") + primary;
    gfoclt_c(occtyp, primary, "ELLIPSOID", pf.c_str(), "SUN", "ELLIPSOID", "IAU_SUN", "LT", target, step,
             &cnfine, &result);
    std::vector<std::pair<double, double>> w;
    for (int i = 0; i < wncard_c(&result); ++i) { double a, b; wnfetd_c(&result, i, &a, &b); w.push_back({a, b}); }
    return w;
}

/// One search: observer `target` in `frame`, occulter `primary`, window start utc0 and length
/// `hours`, gfoclt step `step` [s].
struct Event { const char* name; const char* target; const char* frame; const char* primary; const char* utc0; double hours; double step; };

/// Compare faceContacts at the body center with the gfoclt contacts of the first window found.
static void runEvent(const Event& ev, double sun_r_spice) {
    double et0, et1;
    str2et_c(ev.utc0, &et0);
    et1 = et0 + ev.hours * 3600.0;
    const auto any = gfWindows("ANY", ev.primary, ev.target, et0, et1, ev.step);
    const auto full = gfWindows("FULL", ev.primary, ev.target, et0, et1, ev.step);
    if (any.empty()) { std::printf("  [FAIL] %s: gfoclt found no occultation in the window\n", ev.name); ++g_failures; return; }
    // Track over [C1 - 600 s, C4 + 600 s] with nodes at most 60 s apart, finer than the engine's
    // 300 s, so that the comparison tests the contacts rather than the interpolation.
    const double ta = any[0].first - 600.0, tb = any[0].second + 600.0;
    PositionTrack tr; tr.t0 = ta; tr.t1 = tb;
    const int K = static_cast<int>(std::ceil((tb - ta) / 60.0));
    for (int j = 0; j <= K; ++j) {
        const double et = (j == K) ? tb : ta + (tb - ta) * j / K;
        const Pos p = positions(ev.target, ev.frame, ev.primary, et);
        tr.sun.push_back(p.sun); tr.occ.push_back(p.occ);
        tr.r_occ.push_back(effectiveLimbRadius(figureAt(ev.primary, ev.frame, et), p.occ, p.sun));
    }
    const Vec3 center = {{0.0, 0.0, 0.0}};
    const std::vector<double> c = faceContacts(tr, center, sun_r_spice);
    std::vector<double> want = {any[0].first};
    if (!full.empty()) { want.push_back(full[0].first); want.push_back(full[0].second); }
    want.push_back(any[0].second);
    double worst = 0.0;
    bool ok = (c.size() == want.size());
    if (ok) for (size_t i = 0; i < c.size(); ++i) worst = std::max(worst, std::fabs(c[i] - want[i]));
    ok = ok && worst < 1.0;
    if (!ok) ++g_failures;
    char utc[40];
    et2utc_c(want[0], "ISOC", 0, sizeof(utc), utc);
    std::printf("  [%s] %-34s C1 %s, %zu contacts (SPICE %zu), worst |dt| = %.3f s (tol 1 s)\n",
                ok ? "PASS" : "FAIL", ev.name, utc, c.size(), want.size(), worst);
    // For scale, printed only: the same event with a spherical primary of mean radius instead of
    // the oblate limb.
    PositionTrack ts = tr;
    const double Rm = (std::string(ev.primary) == "JUPITER") ? 69911.0 : 6371.0;
    for (auto& r : ts.r_occ) r = Rm;
    const std::vector<double> cs = faceContacts(ts, center, sun_r_spice);
    if (cs.size() == want.size()) {
        double w2 = 0.0;
        for (size_t i = 0; i < cs.size(); ++i) w2 = std::max(w2, std::fabs(cs[i] - want[i]));
        std::printf("         mean-sphere primary (%.0f km) instead: worst |dt| = %.1f s\n", Rm, w2);
    }
    // Printed only: the solar radius 695,700 km in place of the SPICE value
    PositionTrack te = tr;
    const std::vector<double> ce = faceContacts(te, center, 695700.0);
    if (ce.size() == want.size()) {
        double w3 = 0.0;
        for (size_t i = 0; i < ce.size(); ++i) w3 = std::max(w3, std::fabs(ce[i] - want[i]));
        std::printf("         engine solar radius 695,700 km instead of SPICE %.0f km: worst |dt| = %.2f s\n", sun_r_spice, w3);
    }
}

int main() {
    std::printf("test_occultation_spice: contact times vs SPICE gfoclt (ellipsoids)\n");
    const char* env = std::getenv("PTM_SPICE_KERNELS");
    const std::string dir = (env && *env) ? env : "data/kernels";
    const std::string lsk = dir + "/lsk/naif0012.tls", pck = dir + "/pck/pck00011.tpc";
    const std::string de = dir + "/spk/de440s.bsp", jup = dir + "/spk/jup365.bsp";
    if (!exists(lsk) || !exists(pck) || !exists(de)) {
        std::printf("test_occultation_spice: SKIPPED (no SPICE kernels under %s; set PTM_SPICE_KERNELS)\n", dir.c_str());
        return 77;
    }
    erract_c("SET", 0, const_cast<char*>("RETURN"));
    furnsh_c(lsk.c_str()); furnsh_c(pck.c_str()); furnsh_c(de.c_str());
    const bool have_jup = exists(jup);
    if (have_jup) furnsh_c(jup.c_str());
    if (failed_c()) { std::printf("test_occultation_spice: SKIPPED (kernel load failed)\n"); return 77; }
    const double sun_r = radiusKm("SUN", 0);
    // Search windows, each holding one eclipse (start UTC, length [h], gfoclt step [s])
    std::vector<Event> evs = {
        {"Moon, total lunar eclipse", "MOON", "IAU_MOON", "EARTH", "2025-09-07T15:00:00", 8.0, 300.0},
        {"Moon, total lunar eclipse", "MOON", "IAU_MOON", "EARTH", "2026-03-03T08:00:00", 8.0, 300.0},
        {"Moon, partial lunar eclipse", "MOON", "IAU_MOON", "EARTH", "2026-08-28T01:00:00", 8.0, 300.0},
        {"Moon, penumbral lunar eclipse", "MOON", "IAU_MOON", "EARTH", "2027-02-20T20:00:00", 8.0, 300.0},
    };
    if (have_jup) {
        evs.push_back({"Europa, Jupiter eclipse", "EUROPA", "IAU_EUROPA", "JUPITER", "2025-01-01T00:00:00", 86.0, 60.0});
        evs.push_back({"Europa, Jupiter eclipse", "EUROPA", "IAU_EUROPA", "JUPITER", "2026-06-01T00:00:00", 86.0, 60.0});
    } else {
        std::printf("  (no jup365.bsp: Europa events skipped)\n");
    }
    for (const auto& e : evs) {
        runEvent(e, sun_r);
        if (failed_c()) {
            char msg[200]; getmsg_c("SHORT", sizeof(msg), msg); reset_c();
            std::printf("  [FAIL] %s: SPICE error %s\n", e.name, msg);
            ++g_failures;
        }
    }
    std::printf("test_occultation_spice: %s (%d failures)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
