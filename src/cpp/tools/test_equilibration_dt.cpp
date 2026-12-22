/**
 * @file test_equilibration_dt.cpp
 * @brief Accuracy test of the equilibration step of 192 steps per lunar day.
 *
 * At latitudes 0, 30, 60 and 85 deg a column (m = 10, n = 5, b = 10) is
 * driven for 24 lunar days by the flat-surface, zero-declination forcing of
 * Model::fastEquilibrate(). The reference uses the step
 * dt = 0.49 min(dz^2/kappa), and the candidates dt = day/N with
 * N = 768, 384, 192, 96, 48 and 24. The test passes when the largest
 * per-layer difference from the reference at N = 192, the default of
 * EQUILIBRATION_STEPS_PER_DAY, is below 1 K at every latitude. The other
 * cadences are printed to show how the error scales with the step.
 *
 * Usage: test_equilibration_dt [--csv-output DIR] [--record-last-days N].
 * DIR receives summary.csv and the profiles and surface-temperature cycles of
 * every run. N is the number of final lunar days recorded (default 3).
 * Exit status 0 and "[test_equilibration_dt] PASS" on success.
 */
#include "../thermal/thermal_model.h"
#include "../thermal/planetary_properties.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>

namespace {

/// Surface temperature at every step of the last days of a run, with the time
/// in hours from the start of the recorded window.
struct CycleRecorder {
    std::vector<double> t_hours;   // time within the recorded window [h]
    std::vector<double> T_surf;    // [K]
};

/**
 * @brief Equilibrate a column with the forcing of Model::fastEquilibrate() at a given step.
 *
 * The flux is S (1 - A) max(0, cos(lat) cos(h)) with hour angle
 * h = 2 pi step/steps_per_day + pi. The Hapke albedo branch of
 * fastEquilibrate() is not included. steps_per_day = floor(day/dt), so when
 * day/dt is not an integer a simulated day is slightly shorter than
 * planet.day.
 *
 * At cadences divisible by 4 the step at day fraction 0.75 has h = 5 pi/2,
 * where cos returns about 3e-16 instead of 0, so the surface receives a flux
 * below 1e-12 W m^-2 once a day. The forcing is kept as it is, because the
 * surface solver must handle such small positive fluxes.
 *
 * @param profile           Column, advanced in place
 * @param planet            Body properties (S, albedo, day, Qb)
 * @param lat               Latitude [rad]
 * @param days              Number of solar days
 * @param dt                Step [s]
 * @param recorder          If not null, receives the surface temperature
 * @param record_last_days  Number of final days to record
 */
void equilibrate(thermal::Profile& profile,
                 const thermal::Planet& planet,
                 double lat, int days, double dt,
                 CycleRecorder* recorder = nullptr,
                 int record_last_days = 0)
{
    const int steps_per_day = std::max(1, static_cast<int>(planet.day / dt));
    const int record_first_day = (recorder && record_last_days > 0)
                                   ? std::max(0, days - record_last_days) : days;

    for (int day = 0; day < days; ++day) {
        for (int step = 0; step < steps_per_day; ++step) {
            const double day_fraction = static_cast<double>(step) / steps_per_day;
            const double hour_angle = 2.0 * M_PI * day_fraction + M_PI;
            const double cos_zenith = std::cos(lat) * std::cos(hour_angle);
            const double flux_factor = std::max(0.0, cos_zenith);
            const double local_flux = planet.S * flux_factor * (1.0 - planet.albedo);
            profile.update_T(dt, local_flux, planet.Qb);

            if (recorder && day >= record_first_day) {
                const double rel_day = static_cast<double>(day - record_first_day) + day_fraction;
                recorder->t_hours.push_back(rel_day * 24.0);
                recorder->T_surf.push_back(profile.T()[0]);
            }
        }
    }
}

/// Candidate column compared with the reference.
struct ProfileStats {
    double surf;                  // surface temperature [K]
    double max_abs_diff;          // largest |dT| over all layers [K]
    double mean_abs_diff;         // mean |dT| over all layers [K]
    double deep_T;                // temperature of the deepest layer [K]
};

/// Layer-by-layer difference of a candidate from the reference.
ProfileStats compare(const thermal::Profile& ref, const thermal::Profile& cand)
{
    const auto& Tr = ref.T();
    const auto& Tc = cand.T();
    const size_t n = std::min(Tr.size(), Tc.size());
    double maxd = 0.0, sumd = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::abs(Tr[i] - Tc[i]);
        if (d > maxd) maxd = d;
        sumd += d;
    }
    return { Tc[0], maxd, sumd / std::max<size_t>(1, n), Tc[n - 1] };
}

/// Fourier-stable step 0.49 min_i dz_i^2/kappa_i [s] over nodes i >= 1, with
/// dz_i the layer below node i (above it at the bottom), at most planet_day.
double compute_fourier_dt(const thermal::Profile& p, double planet_day)
{
    const auto& z = p.z();
    const auto& kappa = p.kappa();
    const auto& k_arr = p.k();
    const auto& rho_arr = p.rho();
    const auto& cp_arr = p.cp();
    double dt_min = planet_day;
    for (size_t i = 1; i < z.size(); ++i) {
        const double kappa_val = (kappa.size() == k_arr.size())
                                   ? kappa[i]
                                   : k_arr[i] / (rho_arr[i] * cp_arr[i]);
        const double dz = (i < z.size() - 1) ? (z[i + 1] - z[i])
                                             : (z[i] - z[i - 1]);
        const double dt_stable = 0.49 * dz * dz / kappa_val;
        if (dt_stable < dt_min) dt_min = dt_stable;
    }
    return dt_min;
}

/// Write a profile as CSV, with the reference and |dT| if T_ref is given.
void write_profile_csv(const std::string& path,
                       const std::vector<double>& z,
                       const std::vector<double>& T,
                       const std::vector<double>* T_ref = nullptr)
{
    std::ofstream f(path);
    f << "layer_idx,z_m,T_K";
    if (T_ref) f << ",T_ref_K,abs_dT_K";
    f << "\n";
    const size_t n = std::min(z.size(), T.size());
    for (size_t i = 0; i < n; ++i) {
        f << i << "," << z[i] << "," << T[i];
        if (T_ref && i < T_ref->size()) {
            const double dd = std::abs(T[i] - (*T_ref)[i]);
            f << "," << (*T_ref)[i] << "," << dd;
        }
        f << "\n";
    }
}

/// Write a recorded surface-temperature cycle as CSV.
void write_cycle_csv(const std::string& path, const CycleRecorder& rec)
{
    std::ofstream f(path);
    f << "t_hours,T_surf_K\n";
    const size_t n = std::min(rec.t_hours.size(), rec.T_surf.size());
    for (size_t i = 0; i < n; ++i) {
        f << rec.t_hours[i] << "," << rec.T_surf[i] << "\n";
    }
}

// The tested cadence and its tolerance. 192 steps per day is the default of
// EQUILIBRATION_STEPS_PER_DAY, chosen for a 1 K accuracy target, so the
// tolerance is 1 K. The other cadences are not tested.
constexpr int    kGateStepsPerDay = 192;
constexpr double kGateMaxAbsDT_K  = 1.0;

}  // namespace

int main(int argc, char** argv)
{
    using thermal::Planet;
    using thermal::Profile;
    using thermal::Config;

    std::string csv_dir;
    int record_last_days = 3;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--csv-output") == 0 && i + 1 < argc) {
            csv_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--record-last-days") == 0 && i + 1 < argc) {
            record_last_days = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("Usage: %s [--csv-output DIR] [--record-last-days N]\n", argv[0]);
            std::printf("  --csv-output DIR        Write summary.csv, profile_*.csv, cycle_*.csv to DIR\n");
            std::printf("  --record-last-days N    Record surface-T trajectory over last N lunar days (default 3)\n");
            return 0;
        }
    }

    if (!csv_dir.empty()) {
        std::filesystem::create_directories(csv_dir);
    }

    Planet planet("Moon");
    Config config;
    config.m = 10;
    config.n = 5;
    config.b = 10;
    config.F = 0.5;
    config.NPERDAY = 24;
    config.NYEARSEQ = 2;
    config.sigma = ptm::kStefanBoltzmann;
    config.chi = 2.7;

    const int days = 24;

    const double latitudes_deg[] = { 0.0, 30.0, 60.0, 85.0 };
    const int candidate_steps_per_day[] = { 768, 384, 192, 96, 48, 24 };

    // Largest max|dT| at the tested cadence over all latitudes
    double gate_worst_dT = -1.0;
    double gate_worst_lat = 0.0;
    int    gate_samples = 0;

    std::printf("\n=== Equilibration accuracy test (Moon, %d days) ===\n", days);
    std::printf("Reference: Fourier-stable dt (mirrors fastEquilibrate)\n");
    std::printf("Candidate: dt = planet.day / N\n");
    std::printf("GATE: max|dT| at N=%d steps/day must be < %.3f K at every latitude\n",
                kGateStepsPerDay, kGateMaxAbsDT_K);
    if (!csv_dir.empty()) {
        std::printf("CSV output: %s\n", csv_dir.c_str());
    }
    std::printf("\n");

    std::ofstream summary;
    if (!csv_dir.empty()) {
        summary.open(csv_dir + "/summary.csv");
        summary << "lat_deg,N_steps_per_day,dt_s,surf_T_K,deep_T_K,"
                   "max_abs_dT_K,mean_abs_dT_K\n";
    }

    for (double lat_deg : latitudes_deg) {
        const double lat = lat_deg * M_PI / 180.0;

        Profile ref_profile(planet, lat, config, /*verbose=*/false);
        const double dt_fourier = compute_fourier_dt(ref_profile, planet.day);
        const int ref_steps_per_day = static_cast<int>(planet.day / dt_fourier);

        std::printf("Latitude %5.1f deg | Fourier dt = %.1f s (%d steps/day)\n",
                    lat_deg, dt_fourier, ref_steps_per_day);

        CycleRecorder ref_rec;
        equilibrate(ref_profile, planet, lat, days, dt_fourier,
                    csv_dir.empty() ? nullptr : &ref_rec, record_last_days);
        std::printf("  Reference final: surf=%.3f K  deep=%.3f K\n",
                    ref_profile.T()[0],
                    ref_profile.T()[ref_profile.T().size() - 1]);

        if (!csv_dir.empty()) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s/profile_ref_lat%02d.csv",
                          csv_dir.c_str(), static_cast<int>(lat_deg));
            write_profile_csv(buf,
                              std::vector<double>(ref_profile.z().begin(), ref_profile.z().end()),
                              std::vector<double>(ref_profile.T().begin(), ref_profile.T().end()));
            std::snprintf(buf, sizeof buf, "%s/cycle_ref_lat%02d.csv",
                          csv_dir.c_str(), static_cast<int>(lat_deg));
            write_cycle_csv(buf, ref_rec);
            summary << lat_deg << "," << ref_steps_per_day << "," << dt_fourier << ","
                    << ref_profile.T()[0] << "," << ref_profile.T().back() << ","
                    << 0.0 << "," << 0.0 << "\n";
        }

        for (int N : candidate_steps_per_day) {
            Profile cand(planet, lat, config, /*verbose=*/false);
            const double dt_large = planet.day / N;
            CycleRecorder rec;
            equilibrate(cand, planet, lat, days, dt_large,
                        csv_dir.empty() ? nullptr : &rec, record_last_days);
            auto s = compare(ref_profile, cand);
            std::printf("  N=%3d steps/day (dt=%8.1f s): surf=%7.3f K  deep=%7.3f K  "
                        "max|dT|=%7.3f  mean|dT|=%6.3f%s\n",
                        N, dt_large, s.surf, s.deep_T, s.max_abs_diff, s.mean_abs_diff,
                        N == kGateStepsPerDay ? "   <-- gated" : "");

            if (N == kGateStepsPerDay) {
                ++gate_samples;
                if (s.max_abs_diff > gate_worst_dT) {
                    gate_worst_dT = s.max_abs_diff;
                    gate_worst_lat = lat_deg;
                }
            }

            if (!csv_dir.empty()) {
                char buf[256];
                std::vector<double> Tref(ref_profile.T().begin(), ref_profile.T().end());
                std::snprintf(buf, sizeof buf, "%s/profile_lat%02d_N%04d.csv",
                              csv_dir.c_str(), static_cast<int>(lat_deg), N);
                write_profile_csv(buf,
                                  std::vector<double>(cand.z().begin(), cand.z().end()),
                                  std::vector<double>(cand.T().begin(), cand.T().end()),
                                  &Tref);
                std::snprintf(buf, sizeof buf, "%s/cycle_lat%02d_N%04d.csv",
                              csv_dir.c_str(), static_cast<int>(lat_deg), N);
                write_cycle_csv(buf, rec);
                summary << lat_deg << "," << N << "," << dt_large << ","
                        << s.surf << "," << s.deep_T << ","
                        << s.max_abs_diff << "," << s.mean_abs_diff << "\n";
            }
        }
        std::printf("\n");
    }

    // Verdict, on one line and in the exit status. CI looks for the line
    // "[test_equilibration_dt] PASS". The test also fails if N = 192 was not
    // run at every latitude.
    const int expected_samples =
        static_cast<int>(sizeof(latitudes_deg) / sizeof(latitudes_deg[0]));
    if (gate_samples != expected_samples) {
        std::printf("[test_equilibration_dt] FAIL: the gated cadence N=%d was evaluated "
                    "at %d of %d latitudes -- the candidate list no longer contains the "
                    "production cadence, so this program is not testing what it claims.\n",
                    kGateStepsPerDay, gate_samples, expected_samples);
        return 1;
    }
    if (!(gate_worst_dT < kGateMaxAbsDT_K)) {
        std::printf("[test_equilibration_dt] FAIL: worst max|dT| at N=%d steps/day = "
                    "%.3f K at latitude %.1f deg, tolerance %.3f K "
                    "(docs/thermal-model.md, 1 K production target).\n",
                    kGateStepsPerDay, gate_worst_dT, gate_worst_lat, kGateMaxAbsDT_K);
        return 1;
    }
    std::printf("[test_equilibration_dt] PASS: worst max|dT| at N=%d steps/day = %.3f K "
                "at latitude %.1f deg, tolerance %.3f K (%d/%d latitudes checked).\n",
                kGateStepsPerDay, gate_worst_dT, gate_worst_lat, kGateMaxAbsDT_K,
                gate_samples, expected_samples);
    return 0;
}
