/**
 * @file cadence_advisor.h
 * @brief Advice on whether the output step is short enough to record brief sunlit flashes.
 *
 * The advice goes to the log and the run provenance and changes no setting or output.
 * Frame-sampled statistics (T_max, direct_solar_max) see the Sun only at output times,
 * so a face lit for less than one output step can be recorded as colder than it is. On
 * rough terrain such flashes come from the Sun crossing a gap between occluders, which
 * lasts about (delta + theta)/omega, and from the solar disk grazing an occluding edge,
 * which can be arbitrarily short. omega is the Sun's apparent angular rate across the
 * sky, (2 pi / P_syn) cos(subsolar latitude), taken from the run's own sun
 * directions. theta is the angular diameter of the solar disk and delta the angular
 * width of the gap. No output step catches every grazing flash, and the angular size
 * of the occluders does not predict how short the flashes are. The advice is therefore
 * a fixed fraction of the disk-crossing time, dt_out <= 0.4 theta/omega (about 25 min
 * on the Moon), with 0.3 theta/omega as the limit for the peak flux to within 5%.
 *
 * The occluder probe (IlluminationModel::probeBlockerAngles, one shadow ray per face
 * per sampled sun position) decides only whether flashes can occur at all, and finds
 * the faces at risk.
 *
 * Indicators, from the frames the run already has:
 * N1 is the area lit in exactly one output frame. In tests over a range of output steps
 * and solar phases with dt >= theta/omega, it was never below the area whose sunlit
 * events the frames miss entirely. Below theta/omega every full transit is caught at
 * least twice and N1 can under-count by up to a factor of three, so the advice uses
 * N1 + N2 (lit in one or two frames), which came within 6% of that area.
 * R_ct(thr) is that area, over all faces, divided by the area with frame-sampled
 * T_max < thr. It estimates an upper bound on the fractional overstatement of the
 * cold-trap area at threshold thr.
 * dT_miss = min[(2 F_abs / Gamma) sqrt(dt / pi), F_abs / (4 eps sigma T^3)], with
 * F_abs = S (1 - A) / r_AU^2, is the largest rise in surface temperature from a missed
 * full-sun flash of duration dt: a semi-infinite conductor at normal incidence, capped
 * by the linearized radiative balance.
 *
 * Not implemented: a direct count of missed events, by re-tracing the faces at risk
 * (an occluder, lit in at most two frames) at a step of theta/(4 omega) over the output
 * window. On a mesh of 10^5 faces at risk and thousands of sun positions per lunation
 * that is minutes of ray tracing, so it would need its own switch.
 *
 * The pure functions here are what test_cadence_advisor tests.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace ptm {
namespace cadence {

constexpr double kRecC = 0.4;                 // recommended step = kRecC theta/omega
constexpr double kPeak5W = 0.3;               // dt <= kPeak5W theta/omega captures the peak flux to 5%
constexpr double kLitThresholdWm2 = 1.0;      // a face is lit in a frame when direct solar flux > 1 W m^-2
constexpr int    kProbeSunSamples = 64;       // sun positions sampled by the occluder probe
constexpr double kSolarConstant1AU = 1361.0;  // [W m^-2]
constexpr double kDeltaNonCore = M_PI;        // probe value [rad] for a block by geometry outside the core mesh (size unknown)
constexpr double kVerdictTolerance = 1.02;    // a step within 2% of the recommendation is OK (25.0 against 24.98 min)

/// Solar angular rate, disk size, output step and distance, as medians over the output window.
struct SunGeometry {
    bool   ok = false;
    double omega = 0.0;      // apparent angular rate of the Sun [rad s^-1]
    double theta = 0.0;      // angular diameter of the solar disk [rad]
    double dt_out = 0.0;     // output step [s]
    double r_au = 0.0;       // Sun distance [AU]
    bool   omega_from_day = false;   // fewer than 2 output steps: omega = 2 pi / day, declination ignored
};

/// Sun geometry from body-frame sun positions sun_km [km] at times times_s [s], over the
/// output window [i0, i1). sun_radius_km is the solar radius [km]. day_s [s] sets omega
/// when the window has fewer than two steps.
inline SunGeometry sunGeometry(const std::vector<std::array<double, 3>>& sun_km,
                               const std::vector<double>& times_s, size_t i0, size_t i1,
                               double sun_radius_km, double day_s) {
    SunGeometry g;
    i1 = std::min({i1, sun_km.size(), times_s.size()});
    if (i0 >= i1) return g;
    std::vector<double> rate, disk, step, dist;
    for (size_t t = i0; t < i1; ++t) {
        const auto& a = sun_km[t];
        const double ra = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        if (ra > sun_radius_km) { disk.push_back(2.0 * std::asin(sun_radius_km / ra)); dist.push_back(ra); }
        if (t + 1 < i1) {
            const auto& b = sun_km[t + 1];
            const double rb = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
            const double dt = times_s[t + 1] - times_s[t];
            if (ra > 0 && rb > 0 && dt > 0) {
                const double cx = a[1] * b[2] - a[2] * b[1], cy = a[2] * b[0] - a[0] * b[2],
                             cz = a[0] * b[1] - a[1] * b[0];
                const double ang = std::atan2(std::sqrt(cx * cx + cy * cy + cz * cz),
                                              a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
                rate.push_back(ang / dt);
                step.push_back(dt);
            }
        }
    }
    auto median = [](std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::nth_element(v.begin(), v.begin() + static_cast<long>(v.size() / 2), v.end());
        return v[v.size() / 2];
    };
    g.theta = median(disk);
    g.r_au = median(dist) / 1.495978707e8;
    if (!rate.empty()) {
        g.omega = median(rate);
        g.dt_out = median(step);
    } else if (day_s > 0) {
        g.omega = 2.0 * M_PI / day_s;
        g.omega_from_day = true;
    }
    g.ok = g.omega > 0 && g.theta > 0;
    return g;
}

/// Largest number of lit frames counted by the indicator: 1 for dt >= theta/omega, 2 below it.
inline int indicatorMaxLit(const SunGeometry& g) {
    return (g.ok && g.dt_out > 0 && g.dt_out < g.theta / g.omega) ? 2 : 1;
}

/// Fraction of the area in mask (or of all faces) with 1 <= n_lit <= max_lit. denom_out
/// receives the area in mask.
inline double litFrameFraction(const std::vector<int>& n_lit, const std::vector<double>& area, int max_lit,
                               const std::vector<char>* mask = nullptr, double* denom_out = nullptr) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n_lit.size() && i < area.size(); ++i) {
        if (mask && !(*mask)[i]) continue;
        den += area[i];
        if (n_lit[i] >= 1 && n_lit[i] <= max_lit) num += area[i];
    }
    if (denom_out) *denom_out = den;
    return den > 0 ? num / den : 0.0;
}

/// R_ct(thr): the indicator area over all faces divided by the area with T_max < thr [K].
/// Returns -1 when no area is below thr. ct_area_frac receives the fraction of the mesh area
/// below thr.
inline double coldTrapOverstatementBound(const std::vector<int>& n_lit, const std::vector<double>& area,
                                         const std::vector<float>& tmax, double thr, int max_lit,
                                         double* ct_area_frac = nullptr) {
    double num = 0.0, ct = 0.0, tot = 0.0;
    for (size_t i = 0; i < n_lit.size() && i < area.size() && i < tmax.size(); ++i) {
        tot += area[i];
        if (n_lit[i] >= 1 && n_lit[i] <= max_lit) num += area[i];
        if (tmax[i] < thr) ct += area[i];
    }
    if (ct_area_frac) *ct_area_frac = tot > 0 ? ct / tot : 0.0;
    return ct > 0 ? num / ct : -1.0;
}

/// Largest rise in surface temperature [K] from a missed full-sun flash of duration dt [s]:
/// (2 F / Gamma) sqrt(dt / pi) for a semi-infinite conductor, capped by the linearized
/// radiative balance F / (4 eps sigma T^3). F_abs [W m^-2], Gamma [J m^-2 K^-1 s^-1/2], T [K].
inline double missedFlashDeltaT(double F_abs, double Gamma, double eps, double T, double dt) {
    if (!(F_abs > 0) || !(Gamma > 0) || !(dt > 0)) return 0.0;
    const double cond = 2.0 * F_abs / Gamma * std::sqrt(dt / M_PI);
    const double rad = F_abs / (4.0 * eps * 5.670374419e-8 * T * T * T);
    return std::min(cond, rad);
}

/// Cadence verdict inputs and the values printed with it.
struct CadenceReport {
    SunGeometry sun;
    bool   probed = false;            // occluder probe ran (CPU scene available)
    double frac_resolved = 0.0;       // area fraction with an occluder at some sampled sun position
    double t_rec = 0.0;               // recommended output step 0.4 theta/omega [s]
    double t_peak5 = 0.0;             // 5% peak-flux limit [s]
    int    max_lit = 1;               // indicator counts frames lit in [1, max_lit]
    double indicator_frac = -1.0;     // mesh-area fraction with that frame count (-1 = not counted)
    double tau110 = 0.0, tau54 = 0.0; // surface thermal response time at 110 K and 54 K [s]
    double F_abs = 0.0;               // full-sun absorbed flux at normal incidence [W m^-2]
    double dT_run = 0.0, dT_rec = 0.0;  // dT_miss at 110 K at the run's step and the recommended step [K]
};

/// Recommended steps and occluder coverage. delta holds the probe result per face [rad]:
/// +inf for no occluder, and empty if the probe did not run.
inline CadenceReport evaluateCadence(const SunGeometry& sun, const std::vector<float>& delta,
                                     const std::vector<double>& area) {
    CadenceReport r;
    r.sun = sun;
    if (!sun.ok) return r;
    r.t_rec = kRecC * sun.theta / sun.omega;
    r.t_peak5 = kPeak5W * sun.theta / sun.omega;
    r.max_lit = indicatorMaxLit(sun);
    r.probed = !delta.empty() && delta.size() == area.size();
    if (r.probed) {
        double tot = 0.0, res = 0.0;
        for (size_t i = 0; i < area.size(); ++i) {
            tot += area[i];
            if (std::isfinite(delta[i])) res += area[i];
        }
        r.frac_resolved = tot > 0 ? res / tot : 0.0;
    }
    return r;
}

/// Duration s [s] in s, min, h or d, to three significant figures.
inline std::string fmtDuration(double s) {
    char b[48];
    if (!std::isfinite(s)) std::snprintf(b, sizeof b, "n/a");
    else if (s < 60.0) std::snprintf(b, sizeof b, "%.3g s", s);
    else if (s < 3600.0) std::snprintf(b, sizeof b, "%.3g min", s / 60.0);
    else if (s < 2.0 * 86400.0) std::snprintf(b, sizeof b, "%.3g h", s / 3600.0);
    else std::snprintf(b, sizeof b, "%.3g d", s / 86400.0);
    return b;
}

/// Temperature difference [K] to two significant figures, or "more than 100 K".
inline std::string fmtKelvin(double k) {
    char b[48];
    if (k > 100.0) std::snprintf(b, sizeof b, "more than 100 K");
    else std::snprintf(b, sizeof b, "%.2g K", k);
    return b;
}

/// Verdict: "UNMEASURED", "not needed" (no occluder anywhere), "OK" or "COARSE".
inline std::string verdictName(const CadenceReport& r) {
    if (!r.sun.ok) return "UNMEASURED";
    if (r.probed && r.frac_resolved == 0.0) return "not needed";
    return (r.sun.dt_out > 0 && r.sun.dt_out <= kVerdictTolerance * r.t_rec) ? "OK" : "COARSE";
}

/// Log phrase for the frame count of the indicator.
inline std::string indicatorPhrase(int max_lit) {
    return max_lit == 1 ? "exactly one output frame" : "one or two output frames";
}

/// The pre-run advice as log lines, each prefixed with "[cadence-advisor] ".
inline std::vector<std::string> formatCadenceAdvice(const CadenceReport& r, size_t n_probe_samples) {
    const std::string P = "[cadence-advisor] ";
    std::vector<std::string> L;
    char b[1000];
    const double deg = 180.0 / M_PI;
    if (!r.sun.ok) {
        L.push_back(P + "WARNING: could not measure the Sun's angular rate or disk from this run's epochs, so "
                        "the output-cadence check did NOT run.");
        return L;
    }
    const std::string v = verdictName(r);
    if (v == "not needed")
        std::snprintf(b, sizeof b, "not needed: no face on this mesh has an occluder between it and the Sun at "
                                   "the sampled sun positions, so there are no short sunlit flashes to miss.");
    else if (v == "OK")
        std::snprintf(b, sizeof b, "OK: the output step (%s) is no longer than the recommended %.1f theta/omega = "
                                   "%s. Very short grazing flashes are still missed, a small residual (see the "
                                   "post-run estimate).",
                      fmtDuration(r.sun.dt_out).c_str(), kRecC, fmtDuration(r.t_rec).c_str());
    else
        std::snprintf(b, sizeof b, "COARSE: the output step (%s) is longer than the recommended %.1f theta/omega = "
                                   "%s. Frame-sampled T_max can miss sunlit flashes (the Sun crossing gaps between "
                                   "occluders, and grazing partial-disk events, which can be arbitrarily short), so "
                                   "cold-trap areas can be overstated; the post-run line estimates by how much.",
                      fmtDuration(r.sun.dt_out).c_str(), kRecC, fmtDuration(r.t_rec).c_str());
    L.push_back(P + b);
    std::snprintf(b, sizeof b, "  Sun: angular rate omega = %.3g deg/h (%s), disk theta = %.3g deg, theta/omega "
                               "= %s.",
                  r.sun.omega * deg * 3600.0,
                  r.sun.omega_from_day ? "2 pi / solar day: fewer than 2 output steps, declination not included"
                                       : "from the run's own sun directions",
                  r.sun.theta * deg, fmtDuration(r.sun.theta / r.sun.omega).c_str());
    L.push_back(P + b);
    if (r.probed)
        std::snprintf(b, sizeof b, "  Occluder probe: %.3g%% of the area has an occluder between it and the Sun at "
                                   "some of the %zu sampled sun positions. Used only to decide whether flashes can "
                                   "occur; the occluder's angular size does not predict how short they are.",
                      100.0 * r.frac_resolved, n_probe_samples);
    else
        std::snprintf(b, sizeof b, "  Occluder probe: did not run (it needs the CPU ray tracer, which this run did "
                                   "not build); the verdict assumes flashes can occur.");
    L.push_back(P + b);
    std::snprintf(b, sizeof b, "  Peak flux of a flash is captured to within 5%% only for an output step <= "
                               "%.1f theta/omega = %s%s.",
                  kPeak5W, fmtDuration(r.t_peak5).c_str(),
                  (r.sun.dt_out > r.t_peak5) ? "; at this step, frame-sampled peak flux and T_max of sunlit "
                                               "flashes are underestimates" : "");
    L.push_back(P + b);
    if (r.tau110 > 0)
        L.push_back(P + "  Surface thermal response time tau = (Gamma/(4 eps sigma T^3))^2: " + fmtDuration(r.tau110) +
                    " at 110 K, " + fmtDuration(r.tau54) + " at 54 K.");
    if (r.F_abs > 0) {
        std::snprintf(b, sizeof b, "  A missed full-sun flash lasting one output step can raise a 110 K surface by up "
                                   "to dT = min[(2F/Gamma) sqrt(dt/pi), F/(4 eps sigma T^3)] = %s at this step and %s "
                                   "at the recommended step (F = S(1-A)/r^2 = %.3g W/m^2, normal incidence).",
                      fmtKelvin(r.dT_run).c_str(), fmtKelvin(r.dT_rec).c_str(), r.F_abs);
        L.push_back(P + b);
    }
    if (r.indicator_frac >= 0) {
        if (r.max_lit == 1)
            std::snprintf(b, sizeof b, "  Faces lit (direct solar > %g W/m^2) in exactly one output frame: %.3g%% of "
                                       "the mesh area. For steps >= theta/omega this was never below the mesh area "
                                       "whose sunlit events the frames miss entirely, over all phases of the n4990 "
                                       "cadence ladder (ratio min 1.00, median 1.7-3.2).",
                          kLitThresholdWm2, 100.0 * r.indicator_frac);
        else
            std::snprintf(b, sizeof b, "  Faces lit (direct solar > %g W/m^2) in one or two output frames: %.3g%% of "
                                       "the mesh area. This step is shorter than theta/omega, where the one-frame "
                                       "count can under-count the missed area (ratio down to 0.34 on the n4990 "
                                       "cadence ladder); the one-or-two-frame count's minimum ratio there was 0.94.",
                          kLitThresholdWm2, 100.0 * r.indicator_frac);
        L.push_back(P + b);
    }
    L.push_back(P + "  Silence with illumination.cadence_advisor: false. Criterion and guidance: "
                    "docs/thermal-model.md, \"Choosing the output cadence\".");
    return L;
}

/// The post-run log line. r110 and r54 are R_ct at 110 K and 54 K (-1 when no area is below
/// the threshold), ct110 and ct54 the cold-trap area fractions of the mesh. has_tmax is false
/// when the run has no per-face T_max.
inline std::string formatPostRun(int max_lit, double indicator_frac, bool has_tmax, double r110, double ct110,
                                 double r54, double ct54) {
    char b[1200];
    auto pct = [](double x) { char c[32]; std::snprintf(c, sizeof c, "%.3g%%", 100.0 * x); return std::string(c); };
    if (!has_tmax) {
        std::snprintf(b, sizeof b, "[cadence-advisor] post-run: faces lit in %s: %s of the mesh area (no per-face "
                                   "T_max for this run, so no cold-trap estimate).",
                      indicatorPhrase(max_lit).c_str(), pct(indicator_frac).c_str());
        return b;
    }
    auto est = [&](double r) { return r < 0 ? std::string("n/a (no area below the threshold)") : pct(r); };
    std::snprintf(b, sizeof b, "[cadence-advisor] post-run: estimated upper bound on the fractional overstatement of "
                               "the cold-trap area = (area of all faces lit in %s, %s of the mesh) / (area with "
                               "frame-sampled T_max below the threshold): %s at 110 K (cold traps %s of the mesh), "
                               "%s at 54 K (%s). On the n4990 cadence ladder (one phase) this estimate was "
                               "4.74 / 1.24 / 1.26%% at 5.9 h / 2 h / 1 h steps (one frame, one frame, one or two "
                               "frames), against true overstatements of 2.5 / 0.71-0.87 / 0.38-0.54%%.",
                  indicatorPhrase(max_lit).c_str(), pct(indicator_frac).c_str(), est(r110).c_str(), pct(ct110).c_str(),
                  est(r54).c_str(), pct(ct54).c_str());
    return b;
}

}  // namespace cadence
}  // namespace ptm
