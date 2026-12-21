#pragma once

/**
 * @file gpu_guardrails.h
 * @brief GPU safety policy: VRAM margin, radiation and thermal pool placement, and host power settings.
 *
 * The macOS OpenCL driver for AMD GPUs can hang the GPU (a wedge) during long
 * runs. The guardrails here that cost wall time or change a solver rung are
 * enforced only on macOS with an AMD GPU and are advisory elsewhere. An
 * explicit setting (config key present or environment variable set) is
 * enforced on every platform. docs/dev/gpu-wedge-guardrails.md gives the
 * rationale and the cost of each guardrail.
 *
 * The header has no OpenCL dependency, so radiation_exchange.cpp, the main
 * program and a CPU-only build can include it. State lives in function-local
 * statics. The main program fills policy() and thermalIntent() during
 * configuration, the radiosity solver records its choice in
 * placementDecision(), and the main program then moves the thermal pool to
 * the devices it names. Placement needs both the replica footprint (known to
 * the radiosity solver) and both device configurations (known to the main
 * program).
 */

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace gpu {
namespace guardrails {

// ---------------------------------------------------------------------------
// Platform gate
// ---------------------------------------------------------------------------

/// True when compiled for macOS. The power-settings advisory and the wedge
/// guardrails depend on it.
inline bool hostIsMacOS() {
#ifdef __APPLE__
    return true;
#else
    return false;
#endif
}

/// ASCII lower-case copy of `s`.
inline std::string toLower(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

/// True when an OpenCL vendor string names AMD (or ATI), in any case.
inline bool vendorIsAmd(const std::string& vendor) {
    const std::string v = toLower(vendor);
    return v.find("amd") != std::string::npos
        || v.find("advanced micro devices") != std::string::npos
        || v.find("ati ") != std::string::npos
        || v == "ati";
}

/// True on macOS with an AMD GPU, the platform on which the guardrails are
/// enforced. Elsewhere they only advise.
///
/// Test hook: PTM_GPU_FORCE_WEDGE_PLATFORM=1 forces true, =0 forces false.
/// The override is announced on stdout the first time it is read, because it
/// can change the solver rung of a run.
inline bool wedgeProneDriver(const std::string& vendor) {
    static int forced = -2;   // -2 = not yet read, -1 = unset, 0/1 = forced
    if (forced == -2) {
        forced = -1;
        if (const char* e = std::getenv("PTM_GPU_FORCE_WEDGE_PLATFORM")) {
            if (e[0] != '\0') {
                const std::string v = toLower(e);
                if (v == "1" || v == "true" || v == "yes") forced = 1;
                else if (v == "0" || v == "false" || v == "no") forced = 0;
                else {
                    std::cerr << "[gpu-guardrails] WARNING: "
                                 "PTM_GPU_FORCE_WEDGE_PLATFORM=\"" << e
                              << "\" is not 0/1; ignoring it and detecting the "
                                 "platform normally.\n";
                }
                if (forced >= 0) {
                    std::cout << "[gpu-guardrails] TEST HOOK: "
                                 "PTM_GPU_FORCE_WEDGE_PLATFORM=" << e
                              << " -- treating this host as "
                              << (forced == 1 ? "macOS+AMD (wedge-prone: "
                                                "guardrails ENFORCE)"
                                              : "not wedge-prone (guardrails "
                                                "ADVISORY only)")
                              << ".\n";
                }
            }
        }
    }
    if (forced >= 0) return forced == 1;
    return hostIsMacOS() && vendorIsAmd(vendor);
}

// ---------------------------------------------------------------------------
// Policy (filled from the YAML `gpu:` section by the main program)
// ---------------------------------------------------------------------------

/// GPU safety settings from the `gpu:` configuration section.
struct Policy {
    /// Smallest per-device VRAM margin [GiB] a resident radiosity CSR replica
    /// may leave. What happens below it is decided by judgeVramMargin().
    double min_vram_margin_gib = 2.0;
    /// True when the run asked for a specific value (YAML key present, or
    /// PTM_GPU_MIN_VRAM_MARGIN_GIB set). An explicit ask enforces on every
    /// platform.
    bool min_vram_margin_explicit = false;

    /// gpu.placement_policy: "auto", "shared" or "disjoint" (see decidePlacement()).
    std::string placement = "auto";
    /// Margin [GiB] below which `auto` puts the radiation and thermal pools
    /// on disjoint devices.
    double placement_margin_gib = 4.0;

    /// What a margin below min_vram_margin_gib does (see judgeVramMargin()).
    /// "separate" (default) keeps the GPU rung only behind disjoint placement
    /// and refuses below hard_min_vram_margin_gib. "refuse" gives up the GPU
    /// rung, so radiosity runs on the CPU, which on a large matrix is several
    /// times slower than the GPU pool.
    std::string thin_margin_policy = "separate";
    /// Margin [GiB] below which "separate" also refuses, unless the host record waives it.
    double hard_min_vram_margin_gib = 0.25;
};

/// The process-wide Policy.
inline Policy& policy() {
    static Policy p;
    return p;
}

/// Effective VRAM-margin floor [GiB]: PTM_GPU_MIN_VRAM_MARGIN_GIB if set and
/// valid (which also marks the floor explicit), else gpu.min_vram_margin_gib.
/// Resolved once, so a malformed value is reported once.
inline double minVramMarginGib() {
    static bool resolved = false;
    static double value = 0.0;
    if (resolved) return value;
    resolved = true;
    value = policy().min_vram_margin_gib;
    if (const char* env = std::getenv("PTM_GPU_MIN_VRAM_MARGIN_GIB")) {
        if (env[0] != '\0') {
            char* end = nullptr;
            const double gib = std::strtod(env, &end);
            if (end == env || !(gib >= 0.0)) {
                std::cerr << "[gpu-guardrails] WARNING: "
                             "PTM_GPU_MIN_VRAM_MARGIN_GIB=\"" << env
                          << "\" is not a non-negative number; ignoring it and "
                             "using gpu.min_vram_margin_gib=" << value << ".\n";
            } else {
                if (gib != value) {
                    std::cout << "[gpu-guardrails] PTM_GPU_MIN_VRAM_MARGIN_GIB "
                                 "overrides gpu.min_vram_margin_gib: " << value
                              << " -> " << gib << " GiB.\n";
                }
                value = gib;
                policy().min_vram_margin_explicit = true;
            }
        }
    }
    return value;
}

/// True when a margin below the floor is enforced (explicit floor, or a
/// wedge-prone driver). False when it only warns.
inline bool enforceVramMargin(const std::string& vendor) {
    return policy().min_vram_margin_explicit || wedgeProneDriver(vendor);
}

/// Outcome of judgeVramMargin() for one per-device margin.
enum class MarginVerdict {
    Pass,              ///< at or above the floor (or no floor set)
    Advisory,          ///< below the floor, but this platform only advises
    Refuse,            ///< below the floor: give up this GPU rung
    WaiveSeparation,   ///< below the floor but above the hard floor, and the
                       ///< radiosity replica and thermal pool are on separate
                       ///< devices, the mitigation the floor stands in for
    WaiveHostRecord    ///< below even the hard floor, separated, and this host
                       ///< has already carried a replica this large
};

/**
 * @brief Decide what a per-device VRAM margin below the floor means for a GPU rung.
 *
 * The risk of a thin margin is co-residency: the wedges on macOS with AMD GPUs
 * occurred in a GPU thermal dispatch while the radiosity replica was resident
 * on the same devices. With gpu.thin_margin_policy "refuse" a margin below
 * gpu.min_vram_margin_gib gives up the GPU rung. With "separate" (the default)
 * the rung is kept only when the replica and the thermal pool are on disjoint
 * devices and, in addition, the margin is at least hard_min_vram_margin_gib or
 * this host's VRAM record shows it has already carried a replica this large.
 *
 * The waiver requires separation_in_force, not separation that would apply:
 * the single-GPU rung cannot choose its device and a one-GPU host cannot split.
 *
 * @param margin_gib          Per-device VRAM left after the replica [GiB]
 * @param separation_in_force True if the replica and thermal pool are on disjoint devices
 * @param host_carried_before True if the host VRAM record holds a replica at least this large
 * @param vendor              Vendor string of the device the margin was computed on
 * @return The verdict. The margin is compared with Policy::min_vram_margin_gib.
 *         A floor of zero or less always passes, and on a platform that only
 *         advises a thin margin gives Advisory.
 */
inline MarginVerdict judgeVramMargin(double margin_gib,
                                     bool separation_in_force,
                                     bool host_carried_before,
                                     const std::string& vendor) {
    const Policy& p = policy();
    if (!(p.min_vram_margin_gib > 0.0)) return MarginVerdict::Pass;
    if (margin_gib >= p.min_vram_margin_gib) return MarginVerdict::Pass;
    if (!enforceVramMargin(vendor)) return MarginVerdict::Advisory;
    if (toLower(p.thin_margin_policy) != "separate") return MarginVerdict::Refuse;
    if (!separation_in_force) return MarginVerdict::Refuse;
    if (margin_gib >= p.hard_min_vram_margin_gib) {
        return MarginVerdict::WaiveSeparation;
    }
    return host_carried_before ? MarginVerdict::WaiveHostRecord
                               : MarginVerdict::Refuse;
}

// ---------------------------------------------------------------------------
// Placement: which devices the radiation and thermal pools may share
// ---------------------------------------------------------------------------

/// GPU plan of the thermal solver, published by the main program before the
/// radiosity solver initializes, so that decidePlacement() can see both.
struct ThermalIntent {
    bool published = false;
    bool use_gpu = false;
    int devices = 1;               ///< 0 = all enumerated
    std::vector<int> device_ids;   ///< non-empty = explicitly pinned
};

/// The process-wide ThermalIntent.
inline ThermalIntent& thermalIntent() {
    static ThermalIntent t;
    return t;
}

/// Outcome of the last placement decision, applied to the thermal pool by the main program.
struct PlacementDecision {
    bool evaluated = false;
    bool disjoint = false;
    std::vector<int> radiation_ids;
    std::vector<int> thermal_ids;
    /// One-line summary, printed on the radiosity ACTIVE RUNG line.
    std::string summary = "shared";
};

/// The process-wide PlacementDecision.
inline PlacementDecision& placementDecision() {
    static PlacementDecision d;
    return d;
}

/// Format device ids as "[0,1,2]".
inline std::string idsToString(const std::vector<int>& ids) {
    std::ostringstream o;
    o << "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) o << ",";
        o << ids[i];
    }
    o << "]";
    return o.str();
}

/// Device ids for a request: the explicit ids that exist, if any were given,
/// else the first `devices` ids (all of them when devices == 0).
inline std::vector<int> resolveDeviceIds(int devices,
                                         const std::vector<int>& device_ids,
                                         int n_enumerated) {
    std::vector<int> out;
    if (!device_ids.empty()) {
        for (int id : device_ids) {
            if (id >= 0 && id < n_enumerated) out.push_back(id);
        }
        return out;
    }
    const int n_req = (devices == 0) ? n_enumerated
                                     : std::min(devices, n_enumerated);
    for (int i = 0; i < n_req; ++i) out.push_back(i);
    return out;
}

/**
 * @brief Decide whether the radiosity replica and the GPU thermal pool may share
 * devices, and return the devices the radiosity pool should use.
 *
 * Wedges on macOS with AMD GPUs occurred in a GPU thermal dispatch while a
 * radiosity CSR replica was resident on the same devices. Disjoint placement
 * removes that co-residency at the cost of fewer devices for each pool.
 * gpu.placement_policy selects the rule. With "shared" the pools are never
 * split. With "disjoint" they are split whenever the thermal solver is on the
 * GPU, the two device sets overlap and at least two devices exist, even if
 * device ids are pinned. With "auto" they are split only if, in addition, the
 * margin is below gpu.placement_margin_gib, the driver is wedge-prone, and
 * neither side pinned explicit device ids. With pinned ids "auto" warns
 * instead. The decision is recorded in placementDecision().
 *
 * @param rad_ids          Device ids the radiosity pool would use
 * @param n_enumerated     Number of enumerated (available) GPUs
 * @param margin_gib       Per-device VRAM left after the replica [GiB]
 * @param vendor           Vendor string of the device the margin was computed on
 * @param rad_ids_explicit True if radiation.gpu_device_ids was set
 * @return The device ids the radiosity pool should use
 */
inline std::vector<int> decidePlacement(const std::vector<int>& rad_ids,
                                        int n_enumerated,
                                        double margin_gib,
                                        const std::string& vendor,
                                        bool rad_ids_explicit) {
    PlacementDecision& d = placementDecision();
    d.evaluated = true;
    d.disjoint = false;
    d.radiation_ids = rad_ids;
    d.thermal_ids.clear();

    const Policy& p = policy();
    const std::string mode = toLower(p.placement);

    if (mode == "shared") {
        d.summary = "shared (gpu.placement_policy: shared)";
        return rad_ids;
    }
    const bool force = (mode == "disjoint");
    if (!force && mode != "auto") {
        // Unknown value: warn and treat it as auto. The main program also
        // rejects it at startup.
        std::cerr << "[gpu-guardrails] WARNING: gpu.placement_policy=\""
                  << p.placement << "\" is not auto|shared|disjoint; treating "
                     "it as auto.\n";
    }

    const ThermalIntent& t = thermalIntent();
    if (!t.published) {
        d.summary = "shared (thermal intent not published; nothing to separate)";
        return rad_ids;
    }
    if (!t.use_gpu) {
        d.summary = "shared (thermal solver is not on the GPU)";
        return rad_ids;
    }

    const std::vector<int> thermal_ids =
        resolveDeviceIds(t.devices, t.device_ids, n_enumerated);
    d.thermal_ids = thermal_ids;

    bool overlaps = false;
    for (int r : rad_ids) {
        if (std::find(thermal_ids.begin(), thermal_ids.end(), r)
            != thermal_ids.end()) {
            overlaps = true;
            break;
        }
    }
    if (!overlaps) {
        d.summary = "already disjoint by configuration (radiation "
                    + idsToString(rad_ids) + " / thermal "
                    + idsToString(thermal_ids) + ")";
        return rad_ids;
    }

    if (!force) {
        if (!wedgeProneDriver(vendor)) {
            std::ostringstream o;
            o << "shared (auto: co-residency separation is a macOS+AMD "
                 "guardrail; this device reports vendor \"" << vendor << "\")";
            d.summary = o.str();
            if (margin_gib < p.placement_margin_gib) {
                std::cout << "[gpu-guardrails] NOTE: the radiosity replica and "
                             "the GPU thermal pool will share dies with only "
                          << margin_gib << " GiB of VRAM margin (below the "
                          << p.placement_margin_gib
                          << " GiB gpu.placement_margin_gib threshold). On "
                             "macOS+AMD this run would be split onto disjoint "
                             "dies; here it is advisory only. Set "
                             "gpu.placement_policy: disjoint to force it.\n";
            }
            return rad_ids;
        }
        if (margin_gib >= p.placement_margin_gib) {
            std::ostringstream o;
            o << "shared (auto: margin " << margin_gib << " GiB >= "
              << p.placement_margin_gib << " GiB threshold)";
            d.summary = o.str();
            return rad_ids;
        }
        if (rad_ids_explicit || !t.device_ids.empty()) {
            std::cout << "[gpu-guardrails] WARNING: the radiosity replica "
                         "leaves only " << margin_gib
                      << " GiB of margin and the GPU thermal pool shares the "
                         "same dies -- the condition common to both 2026-08 "
                         "GPU wedges. gpu.placement_policy: auto will NOT "
                         "overrule explicitly pinned device ids (radiation "
                      << idsToString(rad_ids) << ", thermal "
                      << idsToString(thermal_ids)
                      << "). Set gpu.placement_policy: disjoint, or pin "
                         "non-overlapping ids yourself.\n";
            d.summary = "shared (auto declined: device ids pinned explicitly)";
            return rad_ids;
        }
    }

    if (n_enumerated < 2) {
        std::cout << "[gpu-guardrails] WARNING: gpu.placement_policy asks for "
                     "disjoint radiation/thermal dies but only " << n_enumerated
                  << " GPU is enumerated, so they must share it. Consider "
                     "radiation.use_gpu: false for this run.\n";
        d.summary = "shared (only one GPU available)";
        return rad_ids;
    }

    // Split. Radiation keeps the first min(requested, n_enumerated / 2) of its
    // devices, at least one, and the thermal pool gets every enumerated device
    // radiation did not keep. With four devices all requested by radiation,
    // this gives radiation [0,1] and thermal [2,3].
    const int keep = std::max(1, std::min(static_cast<int>(rad_ids.size()),
                                          n_enumerated / 2));
    std::vector<int> rad_final(rad_ids.begin(), rad_ids.begin() + keep);
    std::vector<int> thermal_final;
    for (int i = 0; i < n_enumerated; ++i) {
        if (std::find(rad_final.begin(), rad_final.end(), i) == rad_final.end()) {
            thermal_final.push_back(i);
        }
    }

    d.disjoint = true;
    d.radiation_ids = rad_final;
    d.thermal_ids = thermal_final;
    std::ostringstream o;
    o << "DISJOINT (";
    if (force) {
        o << "gpu.placement_policy: disjoint";
    } else {
        o << "auto: margin " << margin_gib << " GiB < "
          << p.placement_margin_gib << " GiB threshold";
    }
    o << "): radiation " << idsToString(rad_final) << ", thermal "
      << idsToString(thermal_final);
    d.summary = o.str();

    std::cout << "[gpu-guardrails] GPU PLACEMENT: separating the radiosity "
                 "replica from the thermal pool -- radiation "
              << idsToString(rad_final) << ", thermal "
              << idsToString(thermal_final) << ". "
              << (force ? "Forced by gpu.placement_policy: disjoint."
                        : "Automatic: the post-fit VRAM margin is below "
                          "gpu.placement_margin_gib on a macOS+AMD host.")
              << " No die then holds the CSR replica and a thermal working set "
                 "at the same time -- the condition common to both 2026-08 GPU "
                 "wedges. Expect a wall-time cost: both pools lose devices "
                 "(derived, not measured: ~+7-10 min on a ~30 min A3GT "
                 "window). Set gpu.placement_policy: shared to opt out.\n";
    return rad_final;
}

/// Undo a disjoint placement the caller cannot honor, and print why. Otherwise
/// the main program would move the thermal pool off devices the radiosity
/// solver never left.
inline void revertPlacementToShared(const std::string& reason) {
    PlacementDecision& d = placementDecision();
    if (!d.disjoint) return;
    std::cout << "[gpu-guardrails] GPU PLACEMENT REVERTED to shared dies: "
              << reason << "\n";
    d.disjoint = false;
    d.thermal_ids.clear();
    d.summary = "shared (placement reverted: " + reason + ")";
}

/// For a rung that cannot select its device (the single-GPU radiosity solver
/// takes the device OpenCL gives it): clear any earlier decision and, if the
/// policy would have separated the pools, warn and say how to get the
/// separation.
inline void advisePlacementUnavailable(const std::string& rung,
                                       double margin_gib,
                                       const std::string& vendor) {
    PlacementDecision& d = placementDecision();
    // A decision taken for a rung that then failed (pool to single-GPU) must
    // not carry over to the rung that replaced it.
    revertPlacementToShared("the " + rung + " replaced the rung the decision "
                            "was taken for");
    d.evaluated = true;
    d.disjoint = false;
    const Policy& p = policy();
    const std::string mode = toLower(p.placement);
    const ThermalIntent& t = thermalIntent();
    const bool would_engage =
        (mode == "disjoint")
        || (mode == "auto" && t.published && t.use_gpu
            && margin_gib < p.placement_margin_gib && wedgeProneDriver(vendor));
    if (!would_engage) {
        d.summary = "shared (" + rung + " selects its own device)";
        return;
    }
    std::cout << "[gpu-guardrails] WARNING: gpu.placement_policy asks to keep "
                 "the radiosity replica off the GPU thermal pool's dies, but "
                 "the " << rung << " does not choose its device (OpenCL does), "
                 "so the separation CANNOT be applied here. The replica leaves "
              << margin_gib << " GiB of margin. To get the separation, set "
                 "radiation.gpu_devices: 2 (the multi-GPU rung honors it) or "
                 "pin non-overlapping radiation.gpu_device_ids / "
                 "thermal.gpu_device_ids yourself.\n";
    d.summary = "shared (" + rung + " cannot select a device; separation NOT applied)";
}

// ---------------------------------------------------------------------------
// Host power settings (macOS)
// ---------------------------------------------------------------------------

/// Read the output of `pmset -g custom` (no privileges needed) into `out`.
/// Test hook: PTM_GPU_POWER_PROBE_FILE=<path> reads that file instead.
/// Returns false when neither source is readable or off macOS without the hook.
inline bool readPowerSettings(std::string& out) {
    out.clear();
    if (const char* f = std::getenv("PTM_GPU_POWER_PROBE_FILE")) {
        if (f[0] != '\0') {
            std::FILE* fh = std::fopen(f, "r");
            if (!fh) {
                std::cerr << "[gpu-guardrails] WARNING: "
                             "PTM_GPU_POWER_PROBE_FILE=\"" << f
                          << "\" could not be opened; skipping the power-"
                             "settings advisory.\n";
                return false;
            }
            char buf[512];
            while (std::fgets(buf, sizeof(buf), fh)) out += buf;
            std::fclose(fh);
            std::cout << "[gpu-guardrails] TEST HOOK: power settings read from "
                      << f << " instead of pmset.\n";
            return true;
        }
    }
    if (!hostIsMacOS()) return false;
    std::FILE* pipe = ::popen("/usr/bin/pmset -g custom 2>/dev/null", "r");
    if (!pipe) return false;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), pipe)) out += buf;
    const int rc = ::pclose(pipe);
    return rc == 0 && !out.empty();
}

/// Largest value of `key` across the blocks pmset printed, or `missing` when
/// the key does not appear. A laptop prints an AC and a Battery block, so the
/// result is zero only when the setting is zero in every block.
inline int powerSettingValue(const std::string& text, const std::string& key,
                             int missing) {
    int best = missing;
    size_t pos = 0;
    while ((pos = text.find(key, pos)) != std::string::npos) {
        const bool word_start =
            (pos == 0) || std::isspace(static_cast<unsigned char>(text[pos - 1]));
        size_t after = pos + key.size();
        pos = after;
        if (!word_start || after >= text.size()) continue;
        if (!std::isspace(static_cast<unsigned char>(text[after]))) continue;
        while (after < text.size()
               && std::isspace(static_cast<unsigned char>(text[after]))) ++after;
        size_t end = after;
        while (end < text.size()
               && std::isdigit(static_cast<unsigned char>(text[end]))) ++end;
        if (end == after) continue;
        const int v = std::atoi(text.substr(after, end - after).c_str());
        best = (best == missing) ? v : std::max(best, v);
    }
    return best;
}

/**
 * @brief Warn when a GPU run is requested on macOS with system or display sleep enabled.
 *
 * A display or system sleep transition issues a GPU modeset, which can wedge an
 * AMD GPU under macOS. The fix is `sudo pmset -a disablesleep 1 displaysleep 0`.
 * Advisory only: it changes no setting, needs no privileges, and does nothing
 * off macOS unless the test hook of readPowerSettings() is set.
 *
 * @param gpu_requested True if any solver will use the GPU
 * @return true if it printed the warning
 */
inline bool powerSettingsAdvisory(bool gpu_requested) {
    if (!gpu_requested) return false;
    std::string text;
    if (!readPowerSettings(text)) return false;

    const int displaysleep = powerSettingValue(text, "displaysleep", -1);
    const int sleep_min = powerSettingValue(text, "sleep", -1);
    const int disablesleep = powerSettingValue(text, "disablesleep", -1);

    const bool risky = (displaysleep > 0) || (sleep_min > 0);
    if (risky) {
        std::cout << "\n[gpu-guardrails] ******** WARNING: macOS power "
                     "settings are NOT safe for a long GPU run ********\n"
                     "  displaysleep = "
                  << (displaysleep < 0 ? std::string("unknown")
                                       : std::to_string(displaysleep))
                  << " min, sleep = "
                  << (sleep_min < 0 ? std::string("unknown")
                                    : std::to_string(sleep_min))
                  << " min. A display or system sleep transition issues a GPU "
                     "modeset, which is the documented trigger of the SMC -128 "
                     "wedge on this hardware; the last system event before the "
                     "2026-08-20 power-off was \"Display is turned off\".\n"
                     "  Fix (one command, needs sudo, survives reboot):\n"
                     "      sudo pmset -a disablesleep 1 displaysleep 0\n"
                     "  Revert after the campaign:\n"
                     "      sudo pmset -a disablesleep 0 displaysleep 30\n"
                     "  See the GPU checklist in INSTALL.md and "
                     "docs/dev/gpu-wedge-guardrails.md.\n\n";
        return true;
    }
    if (disablesleep != 1) {
        std::cout << "[gpu-guardrails] NOTE: sleep and displaysleep are both "
                     "disabled, but `disablesleep` is not set. That is enough "
                     "for an idle machine; `sudo pmset -a disablesleep 1` also "
                     "blocks a sleep requested by software or a closed lid. "
                     "See INSTALL.md.\n";
    }
    return false;
}

}  // namespace guardrails
}  // namespace gpu
