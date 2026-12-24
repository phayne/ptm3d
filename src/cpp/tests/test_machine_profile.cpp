/**
 * @file test_machine_profile.cpp
 * @brief Unit test of the per-host GPU machine profile (gpu/machine_profile.h), with no GPU.
 *
 * Checks the conservative default, the resolution of the dispatch time budget (default,
 * gpu.dispatch_target_s, PTM_GPU_DISPATCH_TARGET_S, rejection of invalid values), the JSON
 * round trip, the grid match that decides whether a stored profile is reused, the fallback to
 * the default with a warning when no profile exists, the reduction on load of a stored step
 * ceiling that exceeds the budget, rejection of a corrupt profile, and the PTM_MACHINE_PROFILE
 * path. It also checks the schema-3 provenance: a schema-2 profile still loads, an incomplete or
 * implausible one is rejected, an in-run calibration writes only the grid cache and leaves the
 * host profile byte-identical, and every host write keeps the previous file as a backup. The GPU
 * measurement itself (`ptm_thermal_sim --calibrate-gpu`) is not tested here. Writes scratch files
 * in /tmp only, never under $HOME. Pass: every check passes (exit 0).
 *
 * The test has no CMake target. Build and run it with
 *   clang++ -std=c++17 src/cpp/tests/test_machine_profile.cpp -o /tmp/tmp_test && /tmp/tmp_test
 */

#include "../gpu/machine_profile.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

static int failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); ++failures; } \
    else         { std::fprintf(stdout, "ok:   %s\n", msg); } } while (0)

static bool approx(double a, double b) { return std::fabs(a - b) < 1e-9; }

/// Whole file as a string, empty if it cannot be read.
static std::string readFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/// Write `text` to `path`.
static void writeFile(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    f << text;
}

/// True if a file exists at `path`.
static bool exists(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

int main() {
    using namespace gpu;

    const std::string path = "/tmp/ptm_test_machine_profile.json";
    std::remove(path.c_str());

    // 1. The conservative default: 50 steps per launch, 1.5 s, batch 8000, not calibrated
    {
        MachineProfile d = MachineProfile::conservativeDefault();
        CHECK(!d.valid, "conservativeDefault marked invalid (not calibrated)");
        CHECK(d.max_timesteps_per_dispatch == 50, "default ceiling == 50 timesteps");
        CHECK(approx(d.safe_dispatch_ceiling_s, 1.5), "default ceiling == 1.5 s");
        CHECK(d.recommended_batch_size == 8000, "default batch == 8000");
    }

    // 1b. The dispatch budget: default 1.5 s, config value, environment override,
    //     and values outside 0.1-10 s or not numeric ignored
    {
        auto reset = [] { gpu::dispatch_target_detail::state() = {}; };
        unsetenv("PTM_GPU_DISPATCH_TARGET_S"); reset();
        CHECK(approx(dispatchTargetSeconds(), 1.5) && dispatchTargetSource() == "default",
              "dispatch target default 1.5 s");
        reset(); setDispatchTargetSeconds(1.2);
        CHECK(approx(dispatchTargetSeconds(), 1.2) &&
              dispatchTargetSource() == "config gpu.dispatch_target_s", "config value used");
        reset(); setDispatchTargetSeconds(50.0);
        CHECK(approx(dispatchTargetSeconds(), 1.5), "out-of-range config value ignored");
        reset(); setDispatchTargetSeconds(1.2); setenv("PTM_GPU_DISPATCH_TARGET_S", "0.8", 1);
        CHECK(approx(dispatchTargetSeconds(), 0.8) &&
              dispatchTargetSource() == "env PTM_GPU_DISPATCH_TARGET_S", "env overrides config");
        reset(); setenv("PTM_GPU_DISPATCH_TARGET_S", "abc", 1);
        CHECK(approx(dispatchTargetSeconds(), 1.5), "non-numeric env ignored");
        reset(); setenv("PTM_GPU_DISPATCH_TARGET_S", "0.01", 1);
        CHECK(approx(dispatchTargetSeconds(), 1.5), "out-of-range env ignored");
        unsetenv("PTM_GPU_DISPATCH_TARGET_S"); reset();
    }

    // 2. Round trip: save a calibrated profile, load it back, compare every field
    {
        MachineProfile p;
        p.valid = true;
        p.safe_dispatch_ceiling_s = 22.5;
        p.max_timesteps_per_dispatch = 417;
        p.recommended_batch_size = 16000;
        p.kernel_ms_per_step_per_batch = 0.0539;
        p.overhead_per_batch_s = 43.6;
        p.n_layers_probe = 50;
        p.batch_size_probe = 8000;
        p.dz_min_probe = 5.0e-4;
        p.dt_output_probe_s = 3600.0;
        p.kappa_probe = 3.03e-9;
        p.is_run_grid = 1;
        p.pass_complete = 1;   // as written by a finished calibration
        p.engine = "9.9 @ abc1234";
        p.host = "TestHost.local";
        p.device_name = "Synthetic GPU";
        p.created_utc = "2026-07-21T05:00:00Z";
        CHECK(saveMachineProfile(p, path), "saveMachineProfile succeeds");

        MachineProfile q;
        CHECK(loadMachineProfile(q, path), "loadMachineProfile succeeds");
        CHECK(q.valid, "loaded profile is valid");
        CHECK(q.max_timesteps_per_dispatch == 417, "round-trip max_timesteps");
        CHECK(approx(q.safe_dispatch_ceiling_s, 22.5), "round-trip ceiling_s");
        CHECK(q.recommended_batch_size == 16000, "round-trip batch_size");
        CHECK(approx(q.kernel_ms_per_step_per_batch, 0.0539), "round-trip kernel cost");
        CHECK(approx(q.overhead_per_batch_s, 43.6), "round-trip overhead");
        CHECK(q.n_layers_probe == 50, "round-trip n_layers_probe");
        CHECK(approx(q.dz_min_probe, 5.0e-4), "round-trip dz_min_probe (v2)");
        CHECK(approx(q.dt_output_probe_s, 3600.0), "round-trip dt_output_probe_s (v2)");
        CHECK(approx(q.kappa_probe, 3.03e-9), "round-trip kappa_probe (v2)");
        CHECK(q.is_run_grid == 1, "round-trip is_run_grid (v2)");
        CHECK(q.pass_complete == 1, "round-trip pass_complete (v3)");
        CHECK(q.engine == p.engine, "round-trip engine identity (v3)");
        CHECK(q.host == "TestHost.local", "round-trip host string");
        CHECK(q.device_name == "Synthetic GPU", "round-trip device string");
    }

    // 2b. gridMatchesProfile, which decides between reusing a stored profile and
    //     calibrating again. It requires the same number of layers, the ratio
    //     S = dt kappa / dz_min^2 within 25%, and the batch size within a factor of 2.
    {
        MachineProfile s;                 // a representative stored profile
        s.n_layers_probe    = 50;
        s.batch_size_probe  = 8000;
        s.dz_min_probe      = 5.0e-4;     // S = dt*kappa/dz^2 = 3600*3.0e-9/2.5e-7 = 43.2
        s.dt_output_probe_s = 3600.0;
        s.kappa_probe       = 3.0e-9;
        s.is_run_grid       = 1;
        std::string why;

        // Exact grid => match.
        CHECK(gridMatchesProfile(50, 5.0e-4, 3600.0, 3.0e-9, 8000, s, why),
              "gridMatchesProfile: exact grid matches");
        // S within +20% (dt 3600->4320) => still a match (tolerance is 25%).
        CHECK(gridMatchesProfile(50, 5.0e-4, 4320.0, 3.0e-9, 8000, s, why),
              "gridMatchesProfile: S +20% within tolerance matches");
        // S +50% (dt 3600->5400) => mismatch.
        CHECK(!gridMatchesProfile(50, 5.0e-4, 5400.0, 3.0e-9, 8000, s, why),
              "gridMatchesProfile: S +50% is a mismatch");
        // n_layers differs => mismatch (must be exact).
        CHECK(!gridMatchesProfile(48, 5.0e-4, 3600.0, 3.0e-9, 8000, s, why),
              "gridMatchesProfile: n_layers mismatch");
        // batch differs > 2x => mismatch.
        CHECK(!gridMatchesProfile(50, 5.0e-4, 3600.0, 3.0e-9, 20000, s, why),
              "gridMatchesProfile: batch >2x is a mismatch");
        // batch within 2x => match (16000 = 2x of 8000, at the boundary).
        CHECK(gridMatchesProfile(50, 5.0e-4, 3600.0, 3.0e-9, 16000, s, why),
              "gridMatchesProfile: batch 2x within tolerance matches");
        // A profile without grid provenance (schema before v2) never matches, so the run
        // calibrates again
        MachineProfile old = s; old.is_run_grid = 0; old.dz_min_probe = 0.0;
        CHECK(!gridMatchesProfile(50, 5.0e-4, 3600.0, 3.0e-9, 8000, old, why),
              "gridMatchesProfile: pre-v2 profile never matches (safe re-calibrate)");
    }

    // 3. Missing file: load fails, and load-or-default returns the conservative default
    {
        std::string missing = "/tmp/ptm_test_does_not_exist_ptm.json";
        std::remove(missing.c_str());
        MachineProfile q;
        CHECK(!loadMachineProfile(q, missing), "loadMachineProfile fails on missing file");
        MachineProfile d = loadMachineProfileOrDefault(missing);  // warns on stderr
        CHECK(!d.valid && d.max_timesteps_per_dispatch == 50,
              "load-or-default returns conservative default on miss");
    }

    // 3b. A stored ceiling whose launch time exceeds the budget is reduced on load
    //     from the profile's own per-step cost, so a stored profile cannot keep a
    //     long launch. Here 2986 steps at 8.371841 ms per step is a 25.0 s launch,
    //     and the 1.5 s budget gives floor(1.5 s / 8.371841 ms) = 179 steps.
    {
        const std::string stale = "/tmp/ptm_test_stale_profile.json";
        MachineProfile p;
        p.valid = true;
        p.safe_dispatch_ceiling_s = 25.0;
        p.max_timesteps_per_dispatch = 2986;
        p.kernel_ms_per_step_per_batch = 8.371841;
        p.n_layers_probe = 21;
        p.batch_size_probe = 327680;
        p.dz_min_probe = 3.762306e-03;
        p.dt_output_probe_s = 2556.0;
        p.kappa_probe = 2.412985e-08;
        p.is_run_grid = 1;
        p.pass_complete = 1;   // as written by a finished calibration
        CHECK(saveMachineProfile(p, stale), "stale profile written");

        MachineProfile q;
        CHECK(loadMachineProfile(q, stale), "stale profile still loads");
        CHECK(q.max_timesteps_per_dispatch == 179,
              "stale 25 s ceiling re-derived to 179 timesteps (1.5 s budget)");
        CHECK(approx(q.safe_dispatch_ceiling_s, 1.5),
              "stale profile's declared budget updated to 1.5 s");
        const double implied = q.max_timesteps_per_dispatch *
                               q.kernel_ms_per_step_per_batch / 1000.0;
        CHECK(implied <= 1.5, "re-derived ceiling implies a <= 1.5 s launch");
        // The grid provenance must be kept, or the profile would stop matching
        // its own run grid and every run would calibrate again.
        CHECK(q.n_layers_probe == 21 && q.is_run_grid == 1,
              "downgrade preserves grid provenance");

        // A profile already inside the budget is left unchanged
        MachineProfile ok = p;
        ok.max_timesteps_per_dispatch = 100;   // 100 * 8.37 ms = 0.84 s
        ok.safe_dispatch_ceiling_s = 1.5;
        CHECK(saveMachineProfile(ok, stale), "in-budget profile written");
        MachineProfile r;
        CHECK(loadMachineProfile(r, stale), "in-budget profile loads");
        CHECK(r.max_timesteps_per_dispatch == 100,
              "in-budget ceiling is NOT touched");

        // No per-step cost and a declared budget above the current one: the
        // ceiling is clamped to the default of 50 steps
        FILE* f = std::fopen(stale.c_str(), "w");
        std::fputs("{ \"schema_version\": 1, \"max_timesteps_per_dispatch\": 7523, "
                   "\"safe_dispatch_ceiling_s\": 25.0 }", f);
        std::fclose(f);
        MachineProfile s1;
        CHECK(loadMachineProfile(s1, stale), "schema-1 profile loads");
        CHECK(s1.max_timesteps_per_dispatch == 50,
              "schema-1 profile with no per-step cost clamped to 50");
        std::remove(stale.c_str());
    }

    // 4. A corrupt profile (ceiling <= 0) is rejected
    {
        std::string bad = "/tmp/ptm_test_bad_profile.json";
        FILE* f = std::fopen(bad.c_str(), "w");
        std::fputs("{ \"schema_version\": 1, \"max_timesteps_per_dispatch\": -5, "
                   "\"safe_dispatch_ceiling_s\": 25.0 }", f);
        std::fclose(f);
        MachineProfile q;
        CHECK(!loadMachineProfile(q, bad), "corrupt (negative ceiling) profile rejected");
        std::remove(bad.c_str());
    }

    // 5. $PTM_MACHINE_PROFILE path resolution.
    {
        setenv("PTM_MACHINE_PROFILE", path.c_str(), 1);
        std::string resolved = machine_profile_detail::defaultProfilePath();
        CHECK(resolved == path, "PTM_MACHINE_PROFILE overrides default path");
        MachineProfile q;
        CHECK(loadMachineProfile(q, ""), "empty path uses PTM_MACHINE_PROFILE");
        CHECK(q.max_timesteps_per_dispatch == 417, "env-resolved profile loads");
        unsetenv("PTM_MACHINE_PROFILE");
    }

    // 6. Provenance, plausibility and who may write the host profile. Uses a
    //    scratch directory so the cache and backups never touch $HOME.
    {
        const std::string dir = "/tmp/ptm_test_mp_" + std::to_string(::getpid());
        ::mkdir(dir.c_str(), 0755);
        const std::string host = dir + "/machine_profile.json";
        setenv("PTM_MACHINE_PROFILE", host.c_str(), 1);

        // 6a. A schema-2 profile (no engine, no pass_complete), in the exact
        //     format written before schema 3, still loads.
        const std::string legacy =
            "{\n  \"schema_version\": 2,\n  \"source\": \"calibrate-gpu\",\n"
            "  \"host\": \"TestHost\",\n  \"device_name\": \"Synthetic GPU\",\n"
            "  \"created_utc\": \"2000-01-01T00:00:00Z\",\n"
            "  \"safe_dispatch_ceiling_s\": 1.500000,\n"
            "  \"max_timesteps_per_dispatch\": 56,\n  \"recommended_batch_size\": 150000,\n"
            "  \"kernel_ms_per_step_per_batch\": 26.321705,\n  \"overhead_per_batch_s\": 0.023222,\n"
            "  \"n_layers_probe\": 43,\n  \"batch_size_probe\": 150000,\n"
            "  \"dz_min_probe\": 3.307907e-03,\n  \"kappa_probe\": 9.346463e-10,\n"
            "  \"dt_output_probe_s\": 106310.117188,\n  \"is_run_grid\": 1\n}\n";
        writeFile(host, legacy);
        MachineProfile q;
        CHECK(loadMachineProfile(q, "") && q.max_timesteps_per_dispatch == 56,
              "schema-2 profile without pass_complete still loads (ceiling 56)");

        // 6b. A schema-3 profile whose pass did not finish, or that was cut
        //     short before its last field, is rejected and the default is used.
        MachineProfile c;
        c.max_timesteps_per_dispatch = 300; c.kernel_ms_per_step_per_batch = 1.0;
        c.engine = "9.9 @ abc1234"; c.pass_complete = 0;
        const std::string inc = dir + "/incomplete.json";
        CHECK(saveMachineProfile(c, inc), "incomplete profile written");
        CHECK(!loadMachineProfile(q, inc), "schema-3 profile with pass_complete 0 rejected");
        CHECK(loadMachineProfileOrDefault(inc).max_timesteps_per_dispatch == 50,
              "rejected profile falls back to the conservative 50 timesteps");
        c.pass_complete = 1;
        CHECK(saveMachineProfile(c, inc), "complete profile written");
        std::string text = readFile(inc);
        writeFile(inc, text.substr(0, text.find("\"pass_complete\"")));
        CHECK(!loadMachineProfile(q, inc), "schema-3 profile cut before pass_complete rejected");

        // 6c. Implausible values are rejected.
        c.max_timesteps_per_dispatch = kMaxPlausibleTimestepsPerDispatch + 1;
        CHECK(saveMachineProfile(c, inc) && !loadMachineProfile(q, inc),
              "ceiling above the plausible maximum rejected");
        c.max_timesteps_per_dispatch = 300; c.kernel_ms_per_step_per_batch = -1.0;
        CHECK(saveMachineProfile(c, inc) && !loadMachineProfile(q, inc),
              "negative per-step cost rejected");
        c.kernel_ms_per_step_per_batch = std::nan("");
        CHECK(saveMachineProfile(c, inc) && !loadMachineProfile(q, inc),
              "non-finite per-step cost rejected");
        CHECK(!exists(inc + ".tmp"), "no temporary file left after a write");

        // 6d. An in-run auto-calibration writes the grid cache only: the host
        //     profile keeps its bytes.
        writeFile(host, legacy);
        MachineProfile a;
        a.max_timesteps_per_dispatch = 2723; a.kernel_ms_per_step_per_batch = 0.55;
        a.n_layers_probe = 33; a.batch_size_probe = 1280; a.dz_min_probe = 6.4e-4;
        a.kappa_probe = 6.9e-9; a.dt_output_probe_s = 375.0; a.is_run_grid = 1;
        a.engine = "9.9 @ abc1234"; a.pass_complete = 1;
        std::string cache_file;
        CHECK(saveAutoCalibration(a, 33, 6.4e-4, 375.0, 6.9e-9, 1280, cache_file),
              "auto-calibration result saved");
        CHECK(cache_file.rfind(dir + "/calib_cache/", 0) == 0 && exists(cache_file),
              "auto-calibration result is in the grid cache beside the profile");
        CHECK(readFile(host) == legacy, "auto-calibration leaves the host profile byte-identical");
        CHECK(loadMachineProfile(q, cache_file) && q.max_timesteps_per_dispatch == 2723,
              "cached auto-calibration loads");

        // 6e. The explicit host write keeps the previous file, byte for byte,
        //     under a distinct name on every write.
        std::string bak1, bak2;
        CHECK(saveHostMachineProfile(a, "", bak1), "host profile written");
        CHECK(!bak1.empty() && readFile(bak1) == legacy, "previous host profile kept byte-identical");
        CHECK(loadMachineProfile(q, "") && q.max_timesteps_per_dispatch == 2723 &&
              q.engine == "9.9 @ abc1234" && q.pass_complete == 1,
              "new host profile records engine and completion");
        const std::string first_new = readFile(host);
        CHECK(saveHostMachineProfile(c, "", bak2), "second host write");
        CHECK(!bak2.empty() && bak2 != bak1 && readFile(bak2) == first_new,
              "second write keeps a second, distinct backup");
        std::string none;
        const std::string fresh = dir + "/fresh.json";
        CHECK(saveHostMachineProfile(a, fresh, none) && none.empty(),
              "no backup when there was no previous file");

        unsetenv("PTM_MACHINE_PROFILE");
        for (const std::string& f : {host, inc, fresh, cache_file, bak1, bak2})
            std::remove(f.c_str());
        ::rmdir((dir + "/calib_cache").c_str());
        ::rmdir(dir.c_str());
    }

    std::remove(path.c_str());
    if (failures == 0) { std::fprintf(stdout, "\nALL MACHINE-PROFILE TESTS PASSED\n"); return 0; }
    std::fprintf(stderr, "\n%d MACHINE-PROFILE TEST(S) FAILED\n", failures);
    return 1;
}
