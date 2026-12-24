#pragma once

/**
 * @file machine_profile.h
 * @brief Per-host GPU limits: the thermal dispatch time budget, the calibrated dispatch profile and the VRAM record.
 *
 * The macOS OpenCL runtime on AMD GPUs can kill a client (gpusKillClientExt)
 * whose command buffer runs for a few seconds (launches of about 5 s were
 * killed, launches under 3 s ran). The GPU thermal solver
 * therefore splits its persistent kernel into launches of at most
 * max_timesteps_per_dispatch timesteps, sized so that one launch stays under
 * the budget of dispatchTargetSeconds().
 *
 * `ptm_thermal_sim --calibrate-gpu` measures the per-timestep kernel cost and
 * writes the host profile, a flat JSON object of scalars, through
 * saveHostMachineProfile(), which first keeps the previous file as a
 * time-stamped backup. Only that command writes the host profile. The in-run
 * auto-calibration of an ordinary run measures the run's own grid and stores
 * the result in the per-grid cache only (saveAutoCalibration()), so a run on
 * a small or unusual grid cannot replace the host profile.
 *
 * The profile is read by loadMachineProfile() here and by
 * scripts/ptm_run_guard.py. A host without a usable profile uses
 * conservativeDefault() and is warned; so does a profile that is incomplete or
 * implausible. A stored ceiling is only an upper bound: every GPU solve starts
 * at the conservative 50 timesteps per launch and sizes later launches from
 * the duration of earlier ones (enqueuePersistentSelfChunked in thermal_opencl.cpp).
 * The JSON is written and parsed by hand, so the GPU code needs no JSON
 * library.
 */

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <ctime>
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>
#include <sys/stat.h>
#include <dirent.h>
#include <unistd.h>

namespace gpu {

/// Default wall-clock budget for one GPU thermal kernel launch [s].
///
/// The macOS OpenCL runtime on AMD GPUs can kill a client whose command buffer
/// runs for a few seconds (launches of about 5 s were killed, launches under
/// 3 s ran). The adaptive self-chunk loop
/// (enqueuePersistentSelfChunked in thermal_opencl.cpp) sizes each launch from
/// the cost of the previous one and can overshoot by a few percent, so the
/// default sits below that limit. Splitting changes launch boundaries only,
/// never computed values. A host with a more tolerant driver can raise the
/// budget, or pin the step count with PTM_MAX_TIMESTEPS_PER_DISPATCH, which
/// takes precedence over everything in this header.
///
/// Resolution, first match wins: environment PTM_GPU_DISPATCH_TARGET_S, then
/// gpu.dispatch_target_s (passed in with setDispatchTargetSeconds()), then this
/// default. Values outside 0.1-10 s warn and are ignored. The main program
/// prints the resolved value and its source and writes both to provenance.txt.
constexpr double kDefaultDispatchTargetSeconds = 1.5;

/// Fraction of the budget the adaptive loop aims each launch at, so the budget
/// is a ceiling rather than a target. The per-step cost can rise by up to about
/// 9% from one launch to the next as the column warms, and 0.9 x 1.094 < 1.
constexpr double kDispatchSizingHeadroom = 0.9;

namespace dispatch_target_detail {
/// Resolved dispatch budget and where it came from.
struct State {
    double config_value = -1.0;   // from gpu.dispatch_target_s (-1 = unset)
    double resolved = -1.0;
    std::string source;
};
inline State& state() { static State s; return s; }
/// Accepted dispatch budget range [s].
inline bool inRange(double v) { return v >= 0.1 && v <= 10.0; }
}  // namespace dispatch_target_detail

/// Set the budget from gpu.dispatch_target_s [s]. Call before the first GPU
/// dispatch. Out-of-range values warn and are ignored.
inline void setDispatchTargetSeconds(double v) {
    auto& st = dispatch_target_detail::state();
    if (!dispatch_target_detail::inRange(v)) {
        std::cerr << "[gpu] WARNING: gpu.dispatch_target_s = " << v
                  << " is outside 0.1-10 s; ignored." << std::endl;
        return;
    }
    st.config_value = v;
    st.resolved = -1.0;   // re-resolve on next use
}

/// Per-launch wall-clock budget [s] that GPU thermal launches are sized
/// against (adaptive self-chunking, profile re-derivation, calibration).
/// Resolved on first use, see kDefaultDispatchTargetSeconds.
inline double dispatchTargetSeconds() {
    auto& st = dispatch_target_detail::state();
    if (st.resolved > 0.0) return st.resolved;
    if (const char* e = std::getenv("PTM_GPU_DISPATCH_TARGET_S")) {
        char* end = nullptr;
        const double v = std::strtod(e, &end);
        if (end != e && *end == '\0' && dispatch_target_detail::inRange(v)) {
            st.resolved = v;
            st.source = "env PTM_GPU_DISPATCH_TARGET_S";
            return v;
        }
        std::cerr << "[gpu] WARNING: PTM_GPU_DISPATCH_TARGET_S='" << e
                  << "' is not a number in 0.1-10 s; ignored." << std::endl;
    }
    if (st.config_value > 0.0) {
        st.resolved = st.config_value;
        st.source = "config gpu.dispatch_target_s";
        return st.resolved;
    }
    st.resolved = kDefaultDispatchTargetSeconds;
    st.source = "default";
    return st.resolved;
}

/// Where the budget came from: "env PTM_GPU_DISPATCH_TARGET_S",
/// "config gpu.dispatch_target_s" or "default".
inline std::string dispatchTargetSource() {
    dispatchTargetSeconds();
    return dispatch_target_detail::state().source;
}

/// Largest plausible step ceiling. A calibration on the run's own grid is capped
/// here, and a stored profile above it is rejected on load.
constexpr int kMaxPlausibleTimestepsPerDispatch = 50000;

/// Calibrated GPU dispatch limits of one host, as stored in machine_profile.json.
struct MachineProfile {
    int         schema_version          = 3;
    bool        valid                   = false;   // true only if loaded from a real file
    std::string source                  = "conservative-default";
    std::string host                    = "";
    std::string device_name             = "";
    std::string created_utc             = "";

    // Provenance (schema 3): the engine that produced the profile, as
    // "<version> @ <git sha>", and 1 once the profiling pass finished. The
    // flag is the last field written, so a file cut short is incomplete.
    // Schema-2 files carry neither field; they were written only after a
    // finished pass and are accepted.
    std::string engine                  = "";
    int         pass_complete           = 0;

    // The enforced limits.
    double      safe_dispatch_ceiling_s = kDefaultDispatchTargetSeconds;  // budget at calibration [s] (launches use dispatchTargetSeconds())
    int         max_timesteps_per_dispatch = 50;   // the self-chunking ceiling
    int         recommended_batch_size  = 8000;

    // Cost model: one launch of n timesteps costs about n kernel_ms_per_step_per_batch
    // [ms] plus overhead_per_batch_s [s]. Used to re-derive the ceiling and by
    // the run guard's launch-time check.
    double      kernel_ms_per_step_per_batch = 0.0;
    double      overhead_per_batch_s    = 0.0;
    int         n_layers_probe          = 0;
    int         batch_size_probe        = 0;

    // Grid the profile was calibrated on (schema 2), compared by
    // gridMatchesProfile() before a stored ceiling is reused. The kernel cost
    // per timestep scales with n_layers and, under the Fourier-number limit,
    // with the substep count, which is proportional to dt kappa / dz_min^2.
    // Zero on schema-1 profiles, which therefore never match.
    double      dz_min_probe            = 0.0;   // finest near-surface layer thickness [m]
    double      dt_output_probe_s       = 0.0;   // timestep the ceiling was bound on [s]: max(equilibration, output) dt when auto-calibrated, --dt-output-s otherwise
    double      kappa_probe             = 0.0;   // near-surface kc / (rho cp) [m^2 s^-1]: cp at the surface temperature when auto-calibrated, cp0 otherwise
    int         is_run_grid             = 0;     // 1 = calibrated on a representative run grid

    /// Profile for a host with no calibration (valid = false): 50 timesteps per
    /// launch, which keeps a launch on a large mesh within the macOS AMD limit
    /// before any per-step cost is known. The same value is the first launch
    /// size of each self-chunked session, and four times it caps a calibration
    /// on a generic probe grid.
    static MachineProfile conservativeDefault() {
        MachineProfile p;
        p.valid = false;
        p.source = "conservative-default";
        return p;
    }
};

namespace machine_profile_detail {

/// Resolve the profile path: $PTM_MACHINE_PROFILE if set, else
/// $HOME/.ptm3d/machine_profile.json. Empty string if neither is resolvable.
inline std::string defaultProfilePath() {
    if (const char* env = std::getenv("PTM_MACHINE_PROFILE")) {
        if (env[0] != '\0') return std::string(env);
    }
    const char* home = std::getenv("HOME");
    if (!home || home[0] == '\0') return "";
    return std::string(home) + "/.ptm3d/machine_profile.json";
}

/// Minimal reader for the flat JSON written in this header: finds "key", then
/// the next ':', then reads a quoted string (no escapes) or a bare token up to
/// the next ',', '}' or line end. Returns false if the key is absent.
inline bool jsonFind(const std::string& text, const std::string& key,
                     std::string& out) {
    const std::string needle = "\"" + key + "\"";
    size_t k = text.find(needle);
    if (k == std::string::npos) return false;
    size_t colon = text.find(':', k + needle.size());
    if (colon == std::string::npos) return false;
    size_t i = colon + 1;
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t' ||
                               text[i] == '\n' || text[i] == '\r')) ++i;
    if (i >= text.size()) return false;
    if (text[i] == '"') {
        size_t end = text.find('"', i + 1);
        if (end == std::string::npos) return false;
        out = text.substr(i + 1, end - i - 1);
        return true;
    }
    size_t end = i;
    while (end < text.size() && text[end] != ',' && text[end] != '}' &&
           text[end] != '\n' && text[end] != '\r') ++end;
    out = text.substr(i, end - i);
    // trim trailing whitespace
    while (!out.empty() && (out.back() == ' ' || out.back() == '\t')) out.pop_back();
    return true;
}

/// Typed readers on top of jsonFind(). Each leaves `v` unchanged and returns
/// false if the key is absent or does not parse. getInt truncates a decimal.
inline bool getDouble(const std::string& t, const std::string& k, double& v) {
    std::string s; if (!jsonFind(t, k, s)) return false;
    try { v = std::stod(s); return true; } catch (...) { return false; }
}
inline bool getInt(const std::string& t, const std::string& k, int& v) {
    std::string s; if (!jsonFind(t, k, s)) return false;
    try { v = static_cast<int>(std::stod(s)); return true; } catch (...) { return false; }
}
inline bool getStr(const std::string& t, const std::string& k, std::string& v) {
    return jsonFind(t, k, v);
}

inline bool getSize(const std::string& t, const std::string& k, size_t& v) {
    std::string s; if (!jsonFind(t, k, s)) return false;
    try { v = static_cast<size_t>(std::stoull(s)); return true; } catch (...) { return false; }
}
inline bool getLL(const std::string& t, const std::string& k, long long& v) {
    std::string s; if (!jsonFind(t, k, s)) return false;
    try { v = std::stoll(s); return true; } catch (...) { return false; }
}

/// Create the parent directories of `full`, ignoring any that exist. Each
/// component is built as "/" + name, so a relative path is created from the
/// filesystem root.
inline void mkdirParents(const std::string& full) {
    size_t slash = full.find_last_of('/');
    if (slash == std::string::npos || slash == 0) return;
    const std::string dir = full.substr(0, slash);
    const bool absolute = (!dir.empty() && dir[0] == '/');
    std::string acc;
    std::stringstream ds(dir);
    std::string part;
    while (std::getline(ds, part, '/')) {
        if (part.empty()) { if (absolute && acc.empty()) acc = ""; continue; }
        acc += "/" + part;
        ::mkdir(acc.c_str(), 0755);   // ignore EEXIST
    }
}

/// gethostname(), or "unknown-host".
inline std::string hostName() {
    char buf[256] = {0};
    if (::gethostname(buf, sizeof(buf) - 1) != 0) return "unknown-host";
    return std::string(buf);
}

/// Current UTC time as YYYY-MM-DDTHH:MM:SSZ.
inline std::string utcNow() {
    std::time_t t = std::time(nullptr);
    std::tm tm_utc{};
#if defined(_WIN32)
    gmtime_s(&tm_utc, &t);
#else
    gmtime_r(&t, &tm_utc);
#endif
    char buf[32] = {0};
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return std::string(buf);
}

}  // namespace machine_profile_detail

/// Lower a loaded profile's ceiling if it implies a launch longer than the
/// current budget (dispatchTargetSeconds()).
///
/// The reuse paths in ensureGpuCalibrated (ptm_thermal_sim.cpp) take a stored
/// ceiling as is, so a profile calibrated against a larger budget would
/// otherwise stay in force. With a stored per-step cost the ceiling becomes
/// floor(budget / cost), at least 1. Without one, a ceiling above the
/// conservative default is clamped to it when the stored budget exceeds the
/// current one. The ceiling is never raised. Each lowered ceiling is reported
/// on stderr every time the profile is loaded.
inline void enforceWatchdogCeiling(MachineProfile& mp, const std::string& path) {
    if (mp.max_timesteps_per_dispatch <= 0) return;
    const double budget_s = dispatchTargetSeconds();
    const double per_step_s = mp.kernel_ms_per_step_per_batch / 1000.0;

    if (per_step_s > 0.0) {
        // Stored per-step cost: test the implied launch time.
        const double implied_s = mp.max_timesteps_per_dispatch * per_step_s;
        if (implied_s <= budget_s) return;              // already within budget
        long derived = static_cast<long>(budget_s / per_step_s);
        if (derived < 1) derived = 1;
        const int old_ts = mp.max_timesteps_per_dispatch;
        mp.max_timesteps_per_dispatch = static_cast<int>(derived);
        mp.safe_dispatch_ceiling_s    = budget_s;
        std::cerr << "[machine-profile] NOTE: profile at " << path
                  << " was calibrated against a " << implied_s
                  << " s per-dispatch launch (" << old_ts
                  << " timesteps at " << mp.kernel_ms_per_step_per_batch
                  << " ms/step), above this host's " << budget_s
                  << " s watchdog budget; re-derived ceiling to "
                  << mp.max_timesteps_per_dispatch
                  << " timesteps/dispatch from its own measured per-step cost "
                     "(no re-probe needed).\n";
        return;
    }

    // No per-step cost (schema 1 or hand-written profile): fall back to the
    // uncalibrated step ceiling if the stored budget is larger than the current one.
    if (mp.safe_dispatch_ceiling_s > budget_s) {
        const int cons = MachineProfile::conservativeDefault().max_timesteps_per_dispatch;
        if (mp.max_timesteps_per_dispatch > cons) {
            const int old_ts = mp.max_timesteps_per_dispatch;
            mp.max_timesteps_per_dispatch = cons;
            std::cerr << "[machine-profile] WARNING: profile at " << path
                      << " declares a " << mp.safe_dispatch_ceiling_s
                      << " s dispatch budget (this host's is " << budget_s
                      << " s) and carries no measured per-step cost to re-derive "
                         "from; clamping its ceiling " << old_ts << " -> " << cons
                      << " timesteps/dispatch. Re-run `ptm_thermal_sim "
                         "--calibrate-gpu` to replace it.\n";
        }
        mp.safe_dispatch_ceiling_s = budget_s;
    }
}

/// Load the profile from `path`, or from $PTM_MACHINE_PROFILE or
/// $HOME/.ptm3d/machine_profile.json if `path` is empty. Missing keys keep
/// their defaults. The ceiling is checked by enforceWatchdogCeiling().
/// Returns true and fills `out` (with out.valid = true) on success. A profile
/// with a non-positive ceiling is rejected with a warning.
inline bool loadMachineProfile(MachineProfile& out, const std::string& path = "") {
    std::string p = path.empty() ? machine_profile_detail::defaultProfilePath() : path;
    if (p.empty()) return false;
    std::ifstream f(p);
    if (!f.good()) return false;
    std::stringstream ss; ss << f.rdbuf();
    const std::string text = ss.str();
    if (text.find('{') == std::string::npos) return false;

    MachineProfile mp;                       // start from conservative defaults
    using namespace machine_profile_detail;
    getInt(text, "schema_version", mp.schema_version);
    getStr(text, "source", mp.source);
    getStr(text, "host", mp.host);
    getStr(text, "device_name", mp.device_name);
    getStr(text, "created_utc", mp.created_utc);
    getDouble(text, "safe_dispatch_ceiling_s", mp.safe_dispatch_ceiling_s);
    getInt(text, "max_timesteps_per_dispatch", mp.max_timesteps_per_dispatch);
    getInt(text, "recommended_batch_size", mp.recommended_batch_size);
    getDouble(text, "kernel_ms_per_step_per_batch", mp.kernel_ms_per_step_per_batch);
    getDouble(text, "overhead_per_batch_s", mp.overhead_per_batch_s);
    getInt(text, "n_layers_probe", mp.n_layers_probe);
    getInt(text, "batch_size_probe", mp.batch_size_probe);
    // Schema-2 grid fields (absent on schema-1 profiles, which keep 0).
    getDouble(text, "dz_min_probe", mp.dz_min_probe);
    getDouble(text, "dt_output_probe_s", mp.dt_output_probe_s);
    getDouble(text, "kappa_probe", mp.kappa_probe);
    getInt(text, "is_run_grid", mp.is_run_grid);
    // Schema-3 provenance (absent on older profiles).
    getStr(text, "engine", mp.engine);
    getInt(text, "pass_complete", mp.pass_complete);

    // A non-positive ceiling means a corrupt profile.
    if (mp.max_timesteps_per_dispatch <= 0 || mp.safe_dispatch_ceiling_s <= 0.0) {
        std::cerr << "[machine-profile] WARNING: profile at " << p
                  << " has a non-positive dispatch ceiling; ignoring it and "
                     "using conservative defaults.\n";
        return false;
    }
    // A schema-3 profile records that its profiling pass finished. Without
    // the flag the file was cut short or written by an unfinished pass.
    if (mp.schema_version >= 3 && mp.pass_complete != 1) {
        std::cerr << "[machine-profile] WARNING: profile at " << p
                  << " is incomplete (its profiling pass did not finish); "
                     "ignoring it. GPU launches start at the conservative "
                  << MachineProfile::conservativeDefault().max_timesteps_per_dispatch
                  << " timesteps and are sized from the duration of earlier launches. Run "
                     "`ptm_thermal_sim --calibrate-gpu` to replace it.\n";
        return false;
    }
    // Values no measurement can produce.
    const bool finite = std::isfinite(mp.safe_dispatch_ceiling_s) &&
                        std::isfinite(mp.kernel_ms_per_step_per_batch) &&
                        std::isfinite(mp.overhead_per_batch_s) &&
                        std::isfinite(mp.dz_min_probe) &&
                        std::isfinite(mp.kappa_probe) &&
                        std::isfinite(mp.dt_output_probe_s);
    if (!finite || mp.kernel_ms_per_step_per_batch < 0.0 ||
        mp.overhead_per_batch_s < 0.0 ||
        mp.max_timesteps_per_dispatch > kMaxPlausibleTimestepsPerDispatch) {
        std::cerr << "[machine-profile] WARNING: profile at " << p
                  << " is implausible (a value is not finite, a cost is negative, "
                     "or the ceiling " << mp.max_timesteps_per_dispatch
                  << " exceeds " << kMaxPlausibleTimestepsPerDispatch
                  << " timesteps); ignoring it. GPU launches start at the "
                     "conservative "
                  << MachineProfile::conservativeDefault().max_timesteps_per_dispatch
                  << " timesteps and are sized from the duration of earlier launches.\n";
        return false;
    }
    // A ceiling calibrated against a larger budget must not survive a load.
    enforceWatchdogCeiling(mp, p);

    mp.valid = true;
    if (mp.source == "conservative-default") mp.source = p;
    out = mp;
    return true;
}

/// loadMachineProfile(), or the default profile with a warning on stderr if
/// none is usable.
inline MachineProfile loadMachineProfileOrDefault(const std::string& path = "") {
    MachineProfile mp;
    if (loadMachineProfile(mp, path)) return mp;
    std::string p = path.empty() ? machine_profile_detail::defaultProfilePath() : path;
    std::cerr << "[machine-profile] no usable GPU profile at "
              << (p.empty() ? "<unresolved path>" : p)
              << "; using CONSERVATIVE defaults (max_timesteps_per_dispatch="
              << mp.max_timesteps_per_dispatch << ", ceiling="
              << mp.safe_dispatch_ceiling_s << " s). Run "
                 "`ptm_thermal_sim --calibrate-gpu` to profile this host.\n";
    return mp;
}

/// Write the profile as flat JSON to `path` (or the default path if empty),
/// creating the parent directory. The file is written beside the target and
/// renamed over it, so a reader never sees a partial file. The source field is
/// written as "calibrate-gpu" and pass_complete last. Returns false on any
/// failure, with a warning for a path that cannot be resolved or written.
/// Strings are written without escaping. Writes any path it is given: the
/// host profile is written through saveHostMachineProfile(), the per-grid
/// cache through saveAutoCalibration().
inline bool saveMachineProfile(const MachineProfile& p, const std::string& path = "") {
    std::string full = path.empty() ? machine_profile_detail::defaultProfilePath() : path;
    if (full.empty()) {
        std::cerr << "[machine-profile] cannot resolve a profile path "
                     "(set $PTM_MACHINE_PROFILE or $HOME).\n";
        return false;
    }
    machine_profile_detail::mkdirParents(full);
    const std::string tmp = full + ".tmp";
    std::ofstream f(tmp);
    if (!f.good()) {
        std::cerr << "[machine-profile] failed to open " << tmp << " for writing.\n";
        return false;
    }
    f.setf(std::ios::fixed);
    f << "{\n";
    f << "  \"schema_version\": " << p.schema_version << ",\n";
    f << "  \"source\": \"calibrate-gpu\",\n";
    f << "  \"host\": \"" << p.host << "\",\n";
    f << "  \"device_name\": \"" << p.device_name << "\",\n";
    f << "  \"created_utc\": \"" << p.created_utc << "\",\n";
    f << "  \"safe_dispatch_ceiling_s\": " << p.safe_dispatch_ceiling_s << ",\n";
    f << "  \"max_timesteps_per_dispatch\": " << p.max_timesteps_per_dispatch << ",\n";
    f << "  \"recommended_batch_size\": " << p.recommended_batch_size << ",\n";
    f << "  \"kernel_ms_per_step_per_batch\": " << p.kernel_ms_per_step_per_batch << ",\n";
    f << "  \"overhead_per_batch_s\": " << p.overhead_per_batch_s << ",\n";
    f << "  \"n_layers_probe\": " << p.n_layers_probe << ",\n";
    f << "  \"batch_size_probe\": " << p.batch_size_probe << ",\n";
    f << std::scientific;
    f << "  \"dz_min_probe\": " << p.dz_min_probe << ",\n";
    f << "  \"kappa_probe\": " << p.kappa_probe << ",\n";
    f << std::fixed;
    f << "  \"dt_output_probe_s\": " << p.dt_output_probe_s << ",\n";
    f << "  \"is_run_grid\": " << p.is_run_grid << ",\n";
    f << "  \"engine\": \"" << p.engine << "\",\n";
    f << "  \"pass_complete\": " << p.pass_complete << "\n";
    f << "}\n";
    f.close();
    if (!f) {
        std::cerr << "[machine-profile] failed to write " << tmp << ".\n";
        std::remove(tmp.c_str());
        return false;
    }
    if (std::rename(tmp.c_str(), full.c_str()) != 0) {
        std::cerr << "[machine-profile] failed to move " << tmp << " to " << full << ".\n";
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

/// Write the host profile, keeping the previous file.
///
/// If a file exists at the resolved path, it is first copied to
/// "<path>.bak-<UTC time stamp>" (with "-2", "-3", ... appended if that name
/// is taken). If the copy fails, nothing is written. Only the explicit
/// `ptm_thermal_sim --calibrate-gpu` command calls this.
///
/// @param p           Profile to write
/// @param path        Target, or empty for $PTM_MACHINE_PROFILE or
///                    $HOME/.ptm3d/machine_profile.json
/// @param backup_path Receives the backup's path, empty if there was no
///                    previous file
/// @return true if the backup (when needed) and the write both succeeded.
inline bool saveHostMachineProfile(const MachineProfile& p, const std::string& path,
                                   std::string& backup_path) {
    backup_path.clear();
    const std::string full = path.empty() ? machine_profile_detail::defaultProfilePath()
                                          : path;
    if (full.empty()) return saveMachineProfile(p, full);   // reports the error
    std::ifstream old(full, std::ios::binary);
    if (old.good()) {
        // Time stamp without separators that a file name cannot hold
        std::string stamp = machine_profile_detail::utcNow();
        stamp.erase(std::remove(stamp.begin(), stamp.end(), '-'), stamp.end());
        stamp.erase(std::remove(stamp.begin(), stamp.end(), ':'), stamp.end());
        std::string bak = full + ".bak-" + stamp;
        struct stat st{};
        for (int n = 2; ::stat(bak.c_str(), &st) == 0; ++n)
            bak = full + ".bak-" + stamp + "-" + std::to_string(n);
        std::stringstream bytes;
        bytes << old.rdbuf();   // an empty file leaves `bytes` empty
        std::ofstream out(bak, std::ios::binary);
        out << bytes.str();
        out.close();
        if (!out) {
            std::cerr << "[machine-profile] failed to keep the previous profile as "
                      << bak << "; the profile at " << full << " was NOT replaced.\n";
            std::remove(bak.c_str());
            return false;
        }
        backup_path = bak;
    }
    return saveMachineProfile(p, full);
}

// ---------------------------------------------------------------------------
// Per-grid profile cache (auto-calibration). The auto path stores one profile
// per representative grid in <profile dir>/calib_cache/ and reuses the first
// cached profile whose grid matches the run, so runs that alternate between
// grids do not re-calibrate each time.
// ---------------------------------------------------------------------------

/// True if a stored profile's grid matches the run grid closely enough to
/// reuse its dispatch ceiling. n_layers must be equal, since the column solve
/// length scales the cost linearly. S = dt kappa / dz_min^2 must be within 25%
/// of the stored value, since S sets the substep count under the
/// Fourier-number limit. The batch sizes must be within a factor of 2 if both
/// are positive. A profile without schema-2 grid fields never matches.
///
/// @param run_n_layers Layers per column
/// @param run_dz_min   Thinnest near-surface layer [m]
/// @param run_dt_s     Largest timestep the run passes to the kernel [s]
/// @param run_kappa    Near-surface diffusivity [m^2 s^-1]
/// @param run_batch    Faces per GPU batch
/// @param stored       Profile to compare against
/// @param reason       Receives a description of the first mismatch
/// @return true if the grids match.
inline bool gridMatchesProfile(int run_n_layers, double run_dz_min,
                               double run_dt_s, double run_kappa, int run_batch,
                               const MachineProfile& stored, std::string& reason) {
    if (stored.n_layers_probe != run_n_layers) {
        reason = "n_layers " + std::to_string(stored.n_layers_probe) + " != run " +
                 std::to_string(run_n_layers);
        return false;
    }
    if (stored.dz_min_probe <= 0.0 || stored.dt_output_probe_s <= 0.0 ||
        stored.kappa_probe <= 0.0 || stored.is_run_grid == 0) {
        reason = "stored profile has no representative-grid provenance";
        return false;
    }
    if (run_dz_min <= 0.0 || run_kappa <= 0.0 || run_dt_s <= 0.0) {
        reason = "run grid parameters non-positive";
        return false;
    }
    const double S_run = run_dt_s * run_kappa / (run_dz_min * run_dz_min);
    const double S_sto = stored.dt_output_probe_s * stored.kappa_probe /
                         (stored.dz_min_probe * stored.dz_min_probe);
    if (S_sto <= 0.0) { reason = "stored stability ratio non-positive"; return false; }
    const double rel = std::fabs(S_run - S_sto) / S_sto;
    if (rel > 0.25) {
        char b[96];
        std::snprintf(b, sizeof(b), "stability ratio S differs by %.0f%% (>25%%)",
                      rel * 100.0);
        reason = b;
        return false;
    }
    if (stored.batch_size_probe > 0 && run_batch > 0) {
        const double r = static_cast<double>(run_batch) /
                         static_cast<double>(stored.batch_size_probe);
        if (r > 2.0 || r < 0.5) {
            reason = "batch " + std::to_string(run_batch) + " differs >2× from stored " +
                     std::to_string(stored.batch_size_probe);
            return false;
        }
    }
    reason.clear();
    return true;
}

/// Directory of the per-grid cache, beside the resolved profile path.
inline std::string calibCacheDir() {
    std::string base = machine_profile_detail::defaultProfilePath();
    if (base.empty()) return "";
    size_t slash = base.find_last_of('/');
    std::string dir = (slash == std::string::npos) ? std::string(".")
                                                   : base.substr(0, slash);
    return dir + "/calib_cache";
}

/// Cache file for a grid. The name is built from the grid values, so
/// re-calibrating the same grid overwrites its file.
inline std::string calibCacheFileForGrid(int n_layers, double dz_min,
                                         double dt_s, double kappa, int batch) {
    std::string dir = calibCacheDir();
    if (dir.empty()) return "";
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "/profile_nl%d_dz%.3e_dt%.1f_k%.3e_b%d.json",
                  n_layers, dz_min, dt_s, kappa, batch);
    return dir + buf;
}

/// Store the result of an in-run auto-calibration in the per-grid cache.
///
/// This is the only write of an ordinary run: the host profile is left
/// unchanged, so the last grid a run happened to calibrate does not become the
/// host's profile. Re-calibrating the same grid overwrites its cache file.
///
/// @param p          Profile calibrated on the run's grid
/// @param n_layers   Layers per column
/// @param dz_min     Thinnest near-surface layer [m]
/// @param dt_s       Largest timestep the run passes to the kernel [s]
/// @param kappa      Near-surface diffusivity [m^2 s^-1]
/// @param batch      Faces per GPU batch
/// @param cache_file Receives the cache file's path
/// @return true if the cache file was written.
inline bool saveAutoCalibration(const MachineProfile& p, int n_layers, double dz_min,
                                double dt_s, double kappa, int batch,
                                std::string& cache_file) {
    cache_file = calibCacheFileForGrid(n_layers, dz_min, dt_s, kappa, batch);
    return !cache_file.empty() && saveMachineProfile(p, cache_file);
}

/// Scan the cache for a profile whose grid matches this run (directory order).
/// Returns true and fills `out` and `matched_path` on the first match.
inline bool loadMatchingCachedProfile(int run_n_layers, double run_dz_min,
                                      double run_dt_s, double run_kappa,
                                      int run_batch, MachineProfile& out,
                                      std::string& matched_path) {
    std::string dir = calibCacheDir();
    if (dir.empty()) return false;
    DIR* d = ::opendir(dir.c_str());
    if (!d) return false;
    bool found = false;
    struct dirent* e = nullptr;
    while ((e = ::readdir(d)) != nullptr) {
        std::string name = e->d_name;
        if (name.size() < 6 || name.substr(name.size() - 5) != ".json") continue;
        std::string full = dir + "/" + name;
        MachineProfile mp;
        if (!loadMachineProfile(mp, full)) continue;
        std::string reason;
        if (gridMatchesProfile(run_n_layers, run_dz_min, run_dt_s, run_kappa,
                               run_batch, mp, reason)) {
            out = mp;
            matched_path = full;
            found = true;
            break;
        }
    }
    ::closedir(d);
    return found;
}

// ---------------------------------------------------------------------------
// Per-host VRAM record (schema 1)
//
// The device memory of this host and the largest radiosity CSR replica it has
// carried, used by the VRAM-margin guardrail (gpu_guardrails.h). It is kept in
// <profile dir>/vram_profile.json, separate from machine_profile.json, so that
// updating it cannot overwrite a calibration. A replica is recorded only after
// its upload succeeded.
// ---------------------------------------------------------------------------

/// Contents of vram_profile.json.
struct VramProfile {
    int schema_version = 1;
    bool valid = false;
    std::string host;
    std::string device_name;
    std::string vendor;
    std::string updated_utc;
    int n_devices = 0;                             ///< enumerated at last write
    size_t vram_total_bytes = 0;                   ///< smallest device seen [bytes]
    size_t largest_committed_replica_bytes = 0;    ///< per device [bytes]
    long long committed_margin_bytes = 0;          ///< margin left by that commit [bytes]
    int committed_devices = 0;                     ///< devices that commit spanned
};

/// $PTM_VRAM_PROFILE, else vram_profile.json beside the machine profile.
inline std::string vramProfilePath() {
    if (const char* env = std::getenv("PTM_VRAM_PROFILE")) {
        if (env[0] != '\0') return std::string(env);
    }
    std::string base = machine_profile_detail::defaultProfilePath();
    if (base.empty()) return "";
    size_t slash = base.find_last_of('/');
    std::string dir = (slash == std::string::npos) ? std::string(".")
                                                   : base.substr(0, slash);
    return dir + "/vram_profile.json";
}

/// Read the VRAM record. Returns false if the file is missing or holds no
/// JSON object. Missing keys keep their defaults.
inline bool loadVramProfile(VramProfile& out) {
    const std::string p = vramProfilePath();
    if (p.empty()) return false;
    std::ifstream f(p);
    if (!f.good()) return false;
    std::stringstream ss; ss << f.rdbuf();
    const std::string text = ss.str();
    if (text.find('{') == std::string::npos) return false;

    VramProfile v;
    using namespace machine_profile_detail;
    getInt(text, "schema_version", v.schema_version);
    getStr(text, "host", v.host);
    getStr(text, "device_name", v.device_name);
    getStr(text, "vendor", v.vendor);
    getStr(text, "updated_utc", v.updated_utc);
    getInt(text, "n_devices", v.n_devices);
    getSize(text, "vram_total_bytes", v.vram_total_bytes);
    getSize(text, "largest_committed_replica_bytes",
            v.largest_committed_replica_bytes);
    getLL(text, "committed_margin_bytes", v.committed_margin_bytes);
    getInt(text, "committed_devices", v.committed_devices);
    v.valid = true;
    out = v;
    return true;
}

/// Write the VRAM record. Returns false on failure.
inline bool saveVramProfile(const VramProfile& v) {
    const std::string p = vramProfilePath();
    if (p.empty()) return false;
    machine_profile_detail::mkdirParents(p);
    // Every GPU run updates this file, so two runs can write it at once. Write
    // a temporary file named with the pid and rename(2) it into place, which is
    // atomic within a filesystem, so a reader sees either the old or the new
    // file, never a partial one.
    const std::string tmp = p + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    std::ofstream f(tmp);
    if (!f.good()) return false;
    f << "{\n";
    f << "  \"schema_version\": " << v.schema_version << ",\n";
    f << "  \"host\": \"" << v.host << "\",\n";
    f << "  \"device_name\": \"" << v.device_name << "\",\n";
    f << "  \"vendor\": \"" << v.vendor << "\",\n";
    f << "  \"updated_utc\": \"" << v.updated_utc << "\",\n";
    f << "  \"n_devices\": " << v.n_devices << ",\n";
    f << "  \"vram_total_bytes\": " << v.vram_total_bytes << ",\n";
    f << "  \"largest_committed_replica_bytes\": "
      << v.largest_committed_replica_bytes << ",\n";
    f << "  \"committed_margin_bytes\": " << v.committed_margin_bytes << ",\n";
    f << "  \"committed_devices\": " << v.committed_devices << "\n";
    f << "}\n";
    const bool ok = f.good();
    f.close();
    if (!ok || std::rename(tmp.c_str(), p.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

/// Record a device's memory size [bytes]. The device fields keep the smallest
/// device seen, which bounds every fit check, and n_devices keeps the largest
/// count seen.
inline void noteVramDevice(size_t total_bytes, int n_devices,
                           const std::string& device_name,
                           const std::string& vendor) {
    if (total_bytes == 0) return;
    VramProfile v;
    loadVramProfile(v);
    if (v.vram_total_bytes == 0 || total_bytes < v.vram_total_bytes) {
        v.vram_total_bytes = total_bytes;
        v.device_name = device_name;
        v.vendor = vendor;
    }
    v.n_devices = std::max(v.n_devices, n_devices);
    v.host = machine_profile_detail::hostName();
    v.updated_utc = machine_profile_detail::utcNow();
    saveVramProfile(v);
}

/// Record a replica this host carried [bytes per device], with the margin it
/// left [bytes]. Only raises the recorded maximum. Call after the upload succeeded.
inline void noteCommittedReplica(size_t bytes_per_device,
                                 long long margin_bytes,
                                 int n_devices) {
    if (bytes_per_device == 0) return;
    VramProfile v;
    loadVramProfile(v);
    if (bytes_per_device > v.largest_committed_replica_bytes) {
        v.largest_committed_replica_bytes = bytes_per_device;
        v.committed_margin_bytes = margin_bytes;
        v.committed_devices = n_devices;
    }
    v.host = machine_profile_detail::hostName();
    v.updated_utc = machine_profile_detail::utcNow();
    saveVramProfile(v);
}

}  // namespace gpu
