/**
 * @file config_parser.cpp
 * @brief Reads, writes and checks the YAML run configuration (ConfigParser).
 *
 * loadFromYAML reads each section into SimulationConfig, keeping the
 * config_parser.h default for every key the file omits. Keys that nothing
 * reads are reported, a list-valued key written as a scalar is an error, and
 * data paths resolve against PTM_DATA_ROOT or the repository data/ directory.
 */
#include "config_parser.h"
#include "../thermal/conductivity_model.h"
#include "../thermal/eq_seed.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <iomanip>

#ifdef HAVE_YAML_CPP
#include <yaml-cpp/yaml.h>
#endif

#include <algorithm>
#include <set>
#include <tuple>
// Included directly because libstdc++ does not include them transitively
#include <cstddef>
#include <string>
#include <vector>

namespace ptm {

#ifdef HAVE_YAML_CPP

/**
 * @brief Value of node[key], or defaultVal if the node or the key is absent.
 *
 * Every call records (node, key) as read, for the unread-key report.
 *
 * @param node        YAML map holding the key
 * @param key         Key name
 * @param defaultVal  Value returned when the key is absent
 * @return The converted value or defaultVal. Throws YAML::Exception if the value
 *         cannot be converted to T.
 */
template<typename T>
T getWithDefault(const YAML::Node& node, const std::string& key, const T& defaultVal);

namespace {
// Every (map, key) the parser looks up, keyed by the map node's line and
// column in the file. A key in the file that is not in this set is reported
// as unknown (a typo, a key of another tool, or a key this version does not read).
std::set<std::tuple<int, int, std::string>> g_read_keys;
int g_unknown_key_count = 0;  ///< Unknown keys found by the last loadFromYAML

/// Record that key was looked up in map (no-op if map is not a YAML map).
void noteRead(const YAML::Node& map, const std::string& key) {
    if (!map || !map.IsMap()) return;
    const YAML::Mark m = map.Mark();
    g_read_keys.emplace(m.line, m.column, key);
}
} // namespace

template<typename T>
T getWithDefault(const YAML::Node& node, const std::string& key, const T& defaultVal) {
    noteRead(node, key);
    if (node && node[key]) return node[key].as<T>();
    return defaultVal;
}

namespace {
// ---------------- Data-path resolution ----------------
// Rules for every path-valued key (docs/ENVIRONMENT.md, data/README.md):
//   1. An absolute path is used as given.
//   2. With PTM_DATA_ROOT set, a "data/..." path resolves under it
//      (PTM_DATA_ROOT names the data directory itself).
//   3. A relative path that exists from the working directory is used as given.
//   4. Otherwise a "data/..." path resolves under the repository's data/
//      directory. The repository root is the first directory, going up from
//      the YAML file's directory (then from the working directory), that
//      contains data/data_manifest.json.
//   5. A required input that is still missing stops the run with an error
//      naming the dataset and the command that fetches it.

/// Dataset name in data/data_manifest.json for a "data/..." path prefix, or "".
std::string datasetForPath(const std::string& p) {
    static const struct { const char* prefix; const char* dataset; } kMap[] = {
        {"data/topo/",            "moon-topo"},
        {"data/property_maps/",   "moon-property-maps"},
        {"data/albedo_maps/",     "albedo-maps"},
        {"data/dem/validation/",  "validation-meshes"},
        {"data/dem/copernicus/",  "copernicus-dem"},
        {"data/meshes/moon3d_cartesian_double", "moon3d-mesh"},
    };
    for (const auto& m : kMap)
        if (p.rfind(m.prefix, 0) == 0) return m.dataset;
    return "";
}

/**
 * @brief Repository root holding data/data_manifest.json.
 *
 * Searches at most 10 directories up from the YAML file's directory, then
 * from the working directory.
 *
 * @param yaml_file  Configuration file path
 * @return The root, or an empty path if none is found.
 */
std::filesystem::path findRepoRootForData(const std::string& yaml_file) {
    std::error_code ec;
    auto probe = [&ec](std::filesystem::path dir) -> std::filesystem::path {
        for (int i = 0; i < 10 && !dir.empty(); ++i) {
            if (std::filesystem::exists(dir / "data" / "data_manifest.json", ec))
                return dir;
            auto parent = dir.parent_path();
            if (parent == dir) break;
            dir = parent;
        }
        return {};
    };
    auto abs = std::filesystem::absolute(yaml_file, ec);
    if (!ec) {
        auto r = probe(abs.parent_path());
        if (!r.empty()) return r;
    }
    auto cwd = std::filesystem::current_path(ec);
    if (!ec) return probe(cwd);
    return {};
}

/**
 * @brief Resolve one path-valued key by the data-path rules above.
 *
 * @param value       Path as written in the configuration ("" is returned as is)
 * @param repo_root   Repository root from findRepoRootForData(), may be empty
 * @param must_exist  True if the key is a required input of this run. A missing
 *                    file then prints the error and exits with status 1.
 * @param key_name    Dotted key name for the error message
 * @return The path to use: the value as written (rules 1 and 3), or the
 *         candidate under PTM_DATA_ROOT or the repository root (rules 2 and 4).
 *         When the key is not required, a path that does not exist is returned
 *         too, normalized. An empty value is returned as is.
 */
std::string resolveDataPath(const std::string& value,
                            const std::filesystem::path& repo_root,
                            bool must_exist,
                            const char* key_name) {
    if (value.empty()) return value;
    std::filesystem::path p(value);
    if (p.is_absolute()) return value;                      // rule 1
    std::error_code ec;
    const bool is_data_rel = (value.rfind("data/", 0) == 0);
    const char* env_root = std::getenv("PTM_DATA_ROOT");
    std::filesystem::path resolved;
    if (is_data_rel && env_root && *env_root) {             // rule 2
        resolved = std::filesystem::path(env_root) / value.substr(5);
    } else if (std::filesystem::exists(p, ec)) {
        return value;                                       // rule 3
    } else if (is_data_rel && !repo_root.empty()) {         // rule 4
        resolved = repo_root / value;
    } else {
        resolved = p;
    }
    if (std::filesystem::exists(resolved, ec))
        return resolved.lexically_normal().string();
    if (must_exist) {                                       // rule 5
        const std::string ds = datasetForPath(value);
        std::cerr << "ERROR: " << key_name << " = '" << value << "' not found";
        if (is_data_rel && env_root && *env_root)
            std::cerr << " under PTM_DATA_ROOT=" << env_root;
        else if (!repo_root.empty())
            std::cerr << " under " << (repo_root / "data").string()
                      << " (and PTM_DATA_ROOT is not set)";
        else
            std::cerr << " (PTM_DATA_ROOT not set; no repository data/ directory located)";
        std::cerr << ".\n";
        if (!ds.empty())
            std::cerr << "  Fetch it with: python3 scripts/fetch_data.py --dataset "
                      << ds << "\n";
        else if (value.rfind("data/kernels", 0) == 0)
            std::cerr << "  Fetch it with: python3 scripts/fetch_kernels.py\n";
        else if (value.rfind("data/external/", 0) == 0)
            std::cerr << "  This path is an external-dataset placeholder (not distributed);"
                         " see data/external/README.md.\n";
        std::cerr << "  Data location contract: data/README.md, docs/ENVIRONMENT.md"
                  << std::endl;
        std::exit(1);
    }
    return resolved.lexically_normal().string();
}

/**
 * @brief Warn, in one line, about every key under thermophysical: that the parser does not read.
 *
 * Material properties (ks, kd, H, rhos, rhod, cp0, Qb, chi, albedo,
 * emissivity) are read only under generic_body.surface. Five of them can be
 * changed on any body with thermophysical.ks_override, kd_override,
 * H_override, albedo_override and emissivity_override. rhos, rhod, cp0, Qb
 * and chi have no override. Of the use_default_<key> flags only
 * use_default_albedo is read. Unread keys are named, not mapped to the read
 * ones, since that would change the results of existing configurations.
 *
 * @param thermo  The thermophysical: node
 */
void warnUnreadThermophysicalKeys(const YAML::Node& thermo) {
    if (!thermo || !thermo.IsMap()) return;

    // Every key loadFromYAML reads from root["thermophysical"]. The list is
    // kept by hand and must change with the reads in that block.
    static const char* const kRead[] = {
        "H_override",          // ASCII sort: uppercase sorts before lowercase
        "albedo_hapke_w",
        "albedo_model",
        "albedo_override",
        "conductivity_model",
        "constant_thermal_inertia",
        "emissivity_override",
        "incidence_angle_albedo",
        "kd_override",
        "ks_override",
        "use_default_albedo",
    };

    std::vector<std::string> dead;
    for (const auto& kv : thermo) {
        std::string key;
        try { key = kv.first.as<std::string>(); } catch (...) { continue; }
        bool is_read = false;
        for (const char* r : kRead) { if (key == r) { is_read = true; break; } }
        if (!is_read) dead.push_back(key);
    }
    if (dead.empty()) return;

    std::sort(dead.begin(), dead.end());   // deterministic output
    std::ostringstream line;
    line << "[config] WARNING: " << dead.size()
         << " key(s) under `thermophysical:` are read by nothing and have NO effect: ";
    for (size_t i = 0; i < dead.size(); ++i)
        line << (i ? ", " : "") << dead[i];
    line << ". Editing them changes no result. Named properties are honored only under "
            "`generic_body.surface:`. On a built-in body, ks, kd, H, albedo and emissivity have `*_override` keys, "
            "thermal.geothermal_heat_flow sets Qb, and rhos, rhod, cp0 and chi have no key of their own. See docs/KNOWN_LIMITATIONS.md.";
    std::cerr << line.str() << std::endl;
}

/**
 * @brief Warn about keys under generic_body: and its subsections that the parser does not read.
 *
 * The subsections are shape, orbit, spin and surface. The read lists are kept
 * by hand and must change with the reads in the root["generic_body"] branch of
 * loadFromYAML. Keys used only outside the engine (spk_file, read by the GUI,
 * and the albedo provenance keys of the body-config writer) are listed as a
 * note, not as a warning.
 *
 * @param gb  The generic_body: node
 */
void warnUnreadGenericBodyKeys(const YAML::Node& gb) {
    if (!gb || !gb.IsMap()) return;
    struct Section { const char* name; std::vector<const char*> read; std::vector<const char*> inert; };
    const std::vector<Section> sections = {
        {"", {"config_file", "ephemeris_source", "name", "naif_id", "orbit", "shape",
              "spice_metakernel", "spin", "surface"},
             // Read by the GUI's body lookup (gui_core/body_lookup.py), never by
             // the engine, which takes its kernels from spice_metakernel.
             {"spk_file"}},
        {"shape", {"mesh_file", "mesh_scale", "radius_km", "semi_axes_km", "type"}, {}},
        {"orbit", {"arg_perihelion_deg", "eccentricity", "epoch", "inclination_deg",
                   "lon_ascending_node_deg", "mean_anomaly_deg", "semi_major_axis_au"}, {}},
        {"spin", {"epoch", "period_hours", "pole_dec_deg", "pole_ra_deg",
                  "prime_meridian_deg"}, {}},
        {"surface", {"H", "Qb", "albedo", "chi", "cp0", "emissivity", "kd", "ks",
                     "rhod", "rhos"},
             // How the Bond albedo was derived (body_config_writer.py). The
             // engine reads only `albedo`.
             {"albedo_geometric_pv", "albedo_provenance", "albedo_slope_parameter_g",
              "albedo_type"}},
    };
    std::vector<std::string> dead, inert;
    for (const auto& sec : sections) {
        const YAML::Node node = sec.name[0] ? gb[sec.name] : gb;
        if (!node || !node.IsMap()) continue;
        const std::string prefix = std::string("generic_body.") +
                                   (sec.name[0] ? std::string(sec.name) + "." : "");
        for (const auto& kv : node) {
            std::string key;
            try { key = kv.first.as<std::string>(); } catch (...) { continue; }
            bool is_read = false, is_inert = false;
            for (const char* r : sec.read) if (key == r) { is_read = true; break; }
            if (is_read) continue;
            for (const char* r : sec.inert) if (key == r) { is_inert = true; break; }
            (is_inert ? inert : dead).push_back(prefix + key);
        }
    }
    if (!inert.empty()) {
        std::sort(inert.begin(), inert.end());
        std::ostringstream line;
        line << "[config] NOTE: " << inert.size()
             << " provenance key(s) under `generic_body:` are recorded for the reader and "
                "IGNORED by the engine: ";
        for (size_t i = 0; i < inert.size(); ++i) line << (i ? ", " : "") << inert[i];
        line << ".";
        std::cerr << line.str() << std::endl;
    }
    if (dead.empty()) return;
    std::sort(dead.begin(), dead.end());
    std::ostringstream line;
    line << "[config] WARNING: " << dead.size()
         << " key(s) under `generic_body:` are read by nothing and have NO effect: ";
    for (size_t i = 0; i < dead.size(); ++i) line << (i ? ", " : "") << dead[i];
    line << ". Editing them changes no result (misspelled? see "
            "examples/quickstart_asteroid_diurnal.yaml for the key set).";
    std::cerr << line.str() << std::endl;
}

/**
 * @brief Warn about keys under flux_cubes: that the parser does not read.
 *
 * The read list is kept by hand and must change with the reads in the
 * root["flux_cubes"] branch. The cube geometry keys are inputs to
 * ptm_flux_cube_geom and are stored in the cache header, which the engine
 * reads instead. They are listed as a note, not as a warning.
 *
 * @param fc  The flux_cubes: node
 */
void warnUnreadFluxCubeKeys(const YAML::Node& fc) {
    if (!fc || !fc.IsMap()) return;

    static const char* const kRead[] = {
        "cache_file",
        "cache_files",
        "enabled",
        "locations",
        "shadow_probe_rays",
        "write_binary",
        "write_csv",
        "write_csv_max_cubes",
    };
    // Accepted and listed, not read: these values come from the cache header
    static const char* const kInertGeometry[] = {
        "center_lat_deg", "center_lon_deg", "edge_factor", "edge_m",
        "height_factor", "height_m", "n_rays", "radius_m", "sampler",
        "seed", "spacing_m", "truncate_rel",
    };

    std::vector<std::string> dead, inert;
    for (const auto& kv : fc) {
        std::string key;
        try { key = kv.first.as<std::string>(); } catch (...) { continue; }
        bool is_read = false;
        for (const char* r : kRead) { if (key == r) { is_read = true; break; } }
        if (is_read) continue;
        bool is_inert = false;
        for (const char* r : kInertGeometry) { if (key == r) { is_inert = true; break; } }
        if (is_inert) inert.push_back(key); else dead.push_back(key);
    }

    if (!inert.empty()) {
        std::sort(inert.begin(), inert.end());
        std::ostringstream line;
        line << "[config] NOTE: " << inert.size()
             << " geometry key(s) under `flux_cubes:` are recorded by the cache, not by the "
                "engine, and are IGNORED here: ";
        for (size_t i = 0; i < inert.size(); ++i) line << (i ? ", " : "") << inert[i];
        line << " -- they are inputs to ptm_flux_cube_geom. The engine takes these values from "
                "the cache header and refuses a cache whose key does not match the run.";
        std::cerr << line.str() << std::endl;
    }
    if (dead.empty()) return;

    std::sort(dead.begin(), dead.end());
    std::ostringstream line;
    line << "[config] WARNING: " << dead.size()
         << " key(s) under `flux_cubes:` are read by nothing and have NO effect: ";
    for (size_t i = 0; i < dead.size(); ++i) line << (i ? ", " : "") << dead[i];
    line << ". Editing them changes no result. See docs/flux-cubes.md.";
    std::cerr << line.str() << std::endl;
}

/**
 * @brief Warn about keys under shadow_depth: that the parser does not read.
 *
 * The read list is kept by hand and must change with the reads in the
 * root["shadow_depth"] branch.
 *
 * @param sd  The shadow_depth: node
 */
void warnUnreadShadowDepthKeys(const YAML::Node& sd) {
    if (!sd || !sd.IsMap()) return;
    static const char* const kRead[] = {
        "bisect_rounds",
        "enabled",
        "h_max_m",
        "march_steps",
        "monotonicity_epochs",
        "monotonicity_faces",
        "solar_disk_samples",
        "write_frames",
    };
    std::vector<std::string> dead;
    for (const auto& kv : sd) {
        std::string key;
        try { key = kv.first.as<std::string>(); } catch (...) { continue; }
        bool is_read = false;
        for (const char* r : kRead) { if (key == r) { is_read = true; break; } }
        if (!is_read) dead.push_back(key);
    }
    if (dead.empty()) return;
    std::sort(dead.begin(), dead.end());
    std::ostringstream line;
    line << "[config] WARNING: " << dead.size()
         << " key(s) under `shadow_depth:` are read by nothing and have NO effect: ";
    for (size_t i = 0; i < dead.size(); ++i) line << (i ? ", " : "") << dead[i];
    line << ". Editing them changes no result.";
    std::cerr << line.str() << std::endl;
}

/**
 * @brief Throw if the value of a list-valued key is not a YAML list.
 *
 * yaml-cpp iterates a scalar node as an empty range, so a list written without
 * brackets (map_depths_m: 0.05, or the quoted "0.05, 0.25") would otherwise
 * parse as an empty list and the run would continue without saying so. A null
 * node (the key with nothing after it, or ~) is accepted and leaves the list
 * empty, which is how these keys are switched off. A scalar is never turned
 * into a one-element list. The offending value is quoted back, cut to 60
 * characters, with control characters replaced by '?'.
 *
 * Every key read by iteration or gated on IsSequence() needs this guard:
 * output.map_depths_m, output.map_depth_stats, the three gpu_device_ids,
 * generic_body.shape.semi_axes_km, flux_cubes.cache_files and
 * flux_cubes.locations. A new list key must call it too.
 *
 * @param node         Value node of the key
 * @param dotted_key   Dotted key name for the message
 * @param what         What the list holds, for the message
 * @param consequence  What an empty list would mean for this key, for the message
 * @param example      A correct YAML example
 * @throws std::runtime_error if the node is neither a sequence nor null.
 */
void requireYamlSequence(const YAML::Node& node,
                         const char* dotted_key,
                         const char* what,
                         const char* consequence,
                         const char* example) {
    if (node.IsSequence() || node.IsNull()) return;

    std::ostringstream os;
    os << dotted_key << " must be a YAML LIST of " << what << ", and this "
          "config gives ";
    if (node.IsScalar()) {
        // Quote the value back, cut to 60 characters, with control characters
        // (below 0x20, and 0x7f) replaced so file content cannot write terminal
        // escape sequences. Bytes >= 0x80 are kept, so non-ASCII text shows.
        std::string got = node.Scalar();
        if (got.size() > 60) got = got.substr(0, 57) + "...";
        for (char& c : got) {
            const unsigned char u = static_cast<unsigned char>(c);
            if (u < 0x20 || u == 0x7f) c = '?';
        }
        os << "a single value (" << got << ")";
    } else if (node.IsMap()) {
        os << "a mapping";
    } else {
        os << "a value this parser cannot read as a list";
    }
    os << ". Read as a list, that is ZERO entries -- " << consequence
       << ". Write it as a list, for example:\n"
          "    " << example << "\n"
          "  (a value per line under a `- ` marker works too). Nothing is "
          "coerced: a quoted \"a, b\" is one value, not two.";
    throw std::runtime_error(os.str());
}

// Consequence text for the three gpu_device_ids keys. gpu_device_ids overrides
// gpu_devices only when it is non-empty. An empty list means no explicit
// selection, and the run follows gpu_devices (1, the default, is the first
// enumerated GPU, 0 is every enumerated GPU). A scalar meant to select one
// device would therefore select every GPU next to gpu_devices: 0, a load that
// can hang some GPU drivers.
const char* const kDeviceIdsConsequence =
    "the device list would be EMPTY, and an empty list is not 'no devices'. "
    "It means NO EXPLICIT PIN, so the run falls back to `gpu_devices` (1 = the "
    "first enumerated GPU, 0/auto = EVERY enumerated GPU). A scalar meant to "
    "pin one card would drop the pin with no message, "
    "and beside `gpu_devices: 0` it would select every card on the machine";

} // namespace

// The engine calls applyEngineEnv before loadFromYAML (which reads
// PTM_DATA_ROOT). That is early enough only while no environment variable is
// read during static initialization. A variable read before main() would need
// the call moved earlier.
int ConfigParser::applyEngineEnv(const std::string& filename) {
    YAML::Node root;
    try {
        root = YAML::LoadFile(filename);
    } catch (const std::exception& e) {
        // Not fatal here: loadFromYAML reports the parse error. The warning
        // states that no engine_env variable was applied.
        std::cerr << "[engine_env] WARNING: cannot read '" << filename
                  << "' (" << e.what() << "); NO engine_env variables applied."
                  << std::endl;
        return 0;
    }

    if (!root["engine_env"]) return 0;   // no engine_env block
    const YAML::Node& block = root["engine_env"];
    if (!block.IsMap()) {
        std::cerr << "[engine_env] WARNING: 'engine_env' in " << filename
                  << " is not a mapping; ignoring it. Expected 'KEY: value' pairs."
                  << std::endl;
        return 0;
    }

    std::cout << "[engine_env] " << block.size() << " variable(s) declared in "
              << filename << std::endl;

    int applied = 0, conflicts = 0;
    for (auto it = block.begin(); it != block.end(); ++it) {
        std::string key;
        std::string val;
        try {
            key = it->first.as<std::string>();
            val = it->second.as<std::string>();
        } catch (const std::exception&) {
            std::cerr << "[engine_env]   WARNING: skipping a non-scalar entry in "
                         "engine_env (keys and values must be plain scalars)."
                      << std::endl;
            continue;
        }
        if (key.empty()) {
            std::cerr << "[engine_env]   WARNING: skipping an empty key." << std::endl;
            continue;
        }

        const char* prior = std::getenv(key.c_str());
        if (prior != nullptr && val != prior) {
            // The process environment takes precedence over the configuration,
            // and the conflict is reported
            std::cerr << "[engine_env]   CONFLICT: " << key << " = '" << prior
                      << "' in the process environment overrides the config's '"
                      << val << "'. The PROCESS value is used." << std::endl;
            ++conflicts;
            continue;
        }
        if (prior != nullptr) {
            std::cout << "[engine_env]   " << key << "=" << val
                      << " (already set in the environment, identical)" << std::endl;
            continue;
        }
        if (::setenv(key.c_str(), val.c_str(), /*overwrite=*/1) != 0) {
            std::cerr << "[engine_env]   WARNING: setenv(" << key
                      << ") failed; this variable is NOT active." << std::endl;
            continue;
        }
        std::cout << "[engine_env]   " << key << "=" << val << " (applied)" << std::endl;
        ++applied;
    }
    std::cout << "[engine_env] applied " << applied << ", conflicts " << conflicts
              << std::endl;
    return applied;
}


namespace {
/**
 * @brief True for a (section, key) that loadFromYAML reads by subscript.
 *
 * These are lists, sub-maps and presence tests, read without getWithDefault.
 * Such keys are not recorded by noteRead, so the unread-key report needs this
 * list. It must change with those reads.
 *
 * @param section  Top-level section name
 * @param key      Key within that section
 * @return True if loadFromYAML reads the key by subscript.
 */
bool readDirectly(const std::string& section, const std::string& key) {
    static const std::set<std::pair<std::string, std::string>> k = {
        {"thermal", "eq_extrapolation"}, {"thermal", "gpu_device_ids"},
        {"thermal", "gpu_batch_size"}, {"thermal", "state_restore_allow_mismatch"},
        {"thermal", "seed_indirect"}, {"thermal", "seed_window"}, {"thermal", "seed_seasonal"}, {"thermal", "ice_stability"},
        {"illumination", "gpu_device_ids"},
        {"output", "map_depths_m"}, {"output", "map_depth_stats"},
        {"radiation", "beaming"}, {"radiation", "gpu_device_ids"},
    };
    return k.count({section, key}) > 0;
}

/**
 * @brief Append the dotted names of keys in map that were not read, recursing into read sub-maps.
 *
 * @param map      YAML map to scan
 * @param section  Top-level section name
 * @param path     Dotted path of map
 * @param out      Receives the unread dotted names
 */
void collectUnread(const YAML::Node& map, const std::string& section,
                   const std::string& path, std::vector<std::string>& out) {
    if (!map || !map.IsMap()) return;
    const YAML::Mark m = map.Mark();
    for (const auto& kv : map) {
        std::string key;
        try { key = kv.first.as<std::string>(); } catch (...) { continue; }
        const std::string dotted = path + "." + key;
        const bool read = g_read_keys.count({m.line, m.column, key}) > 0 ||
                          (path == section && readDirectly(section, key));
        if (!read) { out.push_back(dotted); continue; }
        if (kv.second.IsMap()) collectUnread(kv.second, section, dotted, out);
    }
}

/**
 * @brief Warn about every key in the file that the parser did not read.
 *
 * Sections other than simulation, mesh, thermal, illumination, radiation,
 * output, gpu and advanced are reported whole. The thermophysical,
 * generic_body, flux_cubes and shadow_depth sections have their own warners,
 * and engine_env holds free-form environment variables, so these are skipped.
 * Sets the count returned by lastUnknownConfigKeyCount().
 *
 * @param root  Root node of the file
 */
void warnUnknownConfigKeys(const YAML::Node& root) {
    g_unknown_key_count = 0;
    if (!root || !root.IsMap()) return;
    static const std::set<std::string> kSections = {
        "simulation", "mesh", "thermal", "illumination", "radiation", "output",
        "gpu", "advanced"};
    static const std::set<std::string> kOwnWarner = {
        "thermophysical", "generic_body", "flux_cubes", "shadow_depth", "engine_env"};
    std::vector<std::string> unknown;
    for (const auto& kv : root) {
        std::string sec;
        try { sec = kv.first.as<std::string>(); } catch (...) { continue; }
        if (kOwnWarner.count(sec)) continue;
        if (!kSections.count(sec)) { unknown.push_back(sec + " (whole section)"); continue; }
        collectUnread(kv.second, sec, sec, unknown);
    }
    g_unknown_key_count = static_cast<int>(unknown.size());
    if (unknown.empty()) return;
    std::sort(unknown.begin(), unknown.end());
    std::cerr << "[config] WARNING: " << unknown.size()
              << " key(s) in this file are not read by the engine and have NO effect"
                 " (a misspelling, or a key this version does not use):" << std::endl;
    for (const auto& u : unknown) std::cerr << "[config]   unknown key: " << u << std::endl;
}
} // namespace

int lastUnknownConfigKeyCount() { return g_unknown_key_count; }

SimulationConfig ConfigParser::loadFromYAML(const std::string& filename) {
    SimulationConfig config;
    try {
        YAML::Node root = YAML::LoadFile(filename);
        g_read_keys.clear();

        // simulation: start time, duration, output steps, body
        if (root["simulation"]) {
            const auto& sim = root["simulation"];
            config.time.start_time = getWithDefault(sim, "start_time", config.time.start_time);
            config.time.start_time_offset_seconds = getWithDefault(sim, "start_time_offset_seconds", config.time.start_time_offset_seconds);
            config.time.duration_days = getWithDefault(sim, "duration_days", config.time.duration_days);
            config.time.timesteps = getWithDefault(sim, "timesteps", config.time.timesteps);
            config.time.body = getWithDefault(sim, "body", config.time.body);
            config.time.spice_coverage_strict = getWithDefault(sim, "spice_coverage_strict", config.time.spice_coverage_strict);
        }
        
        // mesh: icosphere resolution or imported mesh, occluder, scale, topography
        if (root["mesh"]) {
            const auto& mesh = root["mesh"];
            config.mesh.resolution = getWithDefault(mesh, "resolution", config.mesh.resolution);
            config.mesh.import_file = getWithDefault(mesh, "import_file", config.mesh.import_file);
            config.mesh.occluder_file = getWithDefault(mesh, "occluder_file", config.mesh.occluder_file);
            config.mesh.scale_factor = getWithDefault(mesh, "scale_factor", config.mesh.scale_factor);
            config.mesh.export_basic = getWithDefault(mesh, "export_basic", config.mesh.export_basic);
            config.mesh.use_topographic = getWithDefault(mesh, "use_topographic", config.mesh.use_topographic);
            config.mesh.topo_directory = getWithDefault(mesh, "topo_directory", config.mesh.topo_directory);
            config.mesh.latitude_override = getWithDefault(mesh, "latitude_override", config.mesh.latitude_override);
            config.mesh.longitude_override = getWithDefault(mesh, "longitude_override", config.mesh.longitude_override);
        }
        
        // thermal: column grid, spin-up, GPU dispatch, property maps, state files,
        // seeds, lateral conduction, ice stability
        if (root["thermal"]) {
            const auto& thermal = root["thermal"];
            config.thermal.run_thermal_mesh = getWithDefault(thermal, "run_thermal_mesh", config.thermal.run_thermal_mesh);
            config.thermal.threads = getWithDefault(thermal, "threads", config.thermal.threads);
            // Depth grid: thermal_m layers per skin depth at the top, thermal_b
            // skin depths to the bottom. thermal_n is the growth of the
            // non-adaptive grid (each layer 1 + 1/n times the one above, Hayne
            // et al., 2017, Eq. A33) and has no effect on the adaptive grid the
            // engine uses. Also set by --thermal-m, --thermal-n, --thermal-b.
            config.thermal.grid_m = getWithDefault(thermal, "thermal_m", config.thermal.grid_m);
            config.thermal.grid_n = getWithDefault(thermal, "thermal_n", config.thermal.grid_n);
            config.thermal.grid_b = getWithDefault(thermal, "thermal_b", config.thermal.grid_b);
            config.thermal.equilibration_orbits = getWithDefault(thermal, "equilibration_orbits", config.thermal.equilibration_orbits);
            config.thermal.equilibration_steps_per_day = getWithDefault(thermal, "equilibration_steps_per_day", config.thermal.equilibration_steps_per_day);
            config.thermal.equilibration_samples_per_diurnal_cycle = getWithDefault(thermal, "equilibration_samples_per_diurnal_cycle", config.thermal.equilibration_samples_per_diurnal_cycle);
            config.thermal.equilibration_cycles = getWithDefault(thermal, "equilibration_cycles", config.thermal.equilibration_cycles);
            config.thermal.equilibration_target_K = getWithDefault(thermal, "equilibration_target_K", config.thermal.equilibration_target_K);
            config.thermal.equilibration_stop_on_certificate = getWithDefault(thermal, "equilibration_stop_on_certificate", config.thermal.equilibration_stop_on_certificate);
            if (thermal["eq_extrapolation"]) {
                const auto& ex = thermal["eq_extrapolation"];
                config.thermal.eq_extrapolation.method =
                    getWithDefault(ex, "method",  config.thermal.eq_extrapolation.method);
                config.thermal.eq_extrapolation.order_p =
                    getWithDefault(ex, "order_p", config.thermal.eq_extrapolation.order_p);
                config.thermal.eq_extrapolation.tol_K =
                    getWithDefault(ex, "tol_K",   config.thermal.eq_extrapolation.tol_K);
                // safety and r_cap are internal constants, not keys. A value in
                // the file is reported as ignored.
                for (const char* k : {"safety", "r_cap"}) {
                    if (ex[k]) {
                        std::cerr << "Warning: thermal.eq_extrapolation." << k
                                  << " is not a setting and is IGNORED. The value is "
                                     "an internal constant (safety 3.0, r_cap 0.9995).\n";
                    }
                }
                config.thermal.eq_extrapolation.hold_K =
                    getWithDefault(ex, "hold_K",  config.thermal.eq_extrapolation.hold_K);
            }
            config.thermal.compute_statistics = getWithDefault(thermal, "compute_statistics", config.thermal.compute_statistics);
            config.thermal.use_gpu = getWithDefault(thermal, "use_gpu", config.thermal.use_gpu);
            config.thermal.gpu_devices = getWithDefault(thermal, "gpu_devices", config.thermal.gpu_devices);
            if (thermal["gpu_device_ids"]) {
                requireYamlSequence(thermal["gpu_device_ids"],
                                    "thermal.gpu_device_ids",
                                    "GPU device indices",
                                    kDeviceIdsConsequence,
                                    "thermal:\n      gpu_device_ids: [0]");
                config.thermal.gpu_device_ids.clear();
                for (const auto& v : thermal["gpu_device_ids"]) {
                    config.thermal.gpu_device_ids.push_back(v.as<int>());
                }
            }
            // Read as a signed integer and cast to size_t (a negative value wraps)
            if (thermal["gpu_batch_size"]) {
                config.thermal.gpu_batch_size =
                    static_cast<size_t>(thermal["gpu_batch_size"].as<long long>());
            }
            config.thermal.gpu_inter_batch_pause_ms = getWithDefault(
                thermal, "gpu_inter_batch_pause_ms", config.thermal.gpu_inter_batch_pause_ms);
            config.thermal.auto_calibrate_gpu = getWithDefault(
                thermal, "auto_calibrate_gpu", config.thermal.auto_calibrate_gpu);
            config.thermal.thermal_inertia_map = getWithDefault(thermal, "thermal_inertia_map", config.thermal.thermal_inertia_map);
            config.thermal.h_parameter_map = getWithDefault(thermal, "h_parameter_map", config.thermal.h_parameter_map);
            config.thermal.use_default_property_map = getWithDefault(thermal, "use_default_property_map", config.thermal.use_default_property_map);
            config.thermal.property_maps_directory = getWithDefault(thermal, "property_maps_directory", config.thermal.property_maps_directory);
            config.thermal.enable_shadow_flux = getWithDefault(thermal, "enable_shadow_flux", config.thermal.enable_shadow_flux);
            config.thermal.crater_dd_ratio = getWithDefault(thermal, "crater_dd_ratio", config.thermal.crater_dd_ratio);
            config.thermal.integration_days = getWithDefault(thermal, "integration_days", config.thermal.integration_days);
            config.thermal.integration_steps = getWithDefault(thermal, "integration_steps", config.thermal.integration_steps);
            config.thermal.integration_offset_days = getWithDefault(thermal, "integration_offset_days", config.thermal.integration_offset_days);
            config.thermal.integration_offset_steps = getWithDefault(thermal, "integration_offset_steps", config.thermal.integration_offset_steps);
            config.thermal.geothermal_heat_flow = getWithDefault(thermal, "geothermal_heat_flow", config.thermal.geothermal_heat_flow);
            config.thermal.heat_flow_mask_file = getWithDefault(thermal, "heat_flow_mask_file", config.thermal.heat_flow_mask_file);
            config.thermal.heat_flow_mask_value = getWithDefault(thermal, "heat_flow_mask_value", config.thermal.heat_flow_mask_value);
            config.thermal.initial_state_file = getWithDefault(thermal, "initial_state_file", config.thermal.initial_state_file);
            config.thermal.final_state_file   = getWithDefault(thermal, "final_state_file",   config.thermal.final_state_file);
            // Per-field opt-out for the PTMT v2 restore guards. A scalar is
            // accepted as a one-element list so `epoch` and `[epoch]` mean the
            // same thing, and a null value means no opt-outs. Any other node
            // type, a map for example, is an error, since an opt-out that is
            // dropped cannot be told from one that is applied.
            if (thermal["state_restore_allow_mismatch"]) {
                config.thermal.state_restore_allow_mismatch.clear();
                if (thermal["state_restore_allow_mismatch"].IsSequence()) {
                    for (const auto& v : thermal["state_restore_allow_mismatch"])
                        config.thermal.state_restore_allow_mismatch.push_back(v.as<std::string>());
                } else if (thermal["state_restore_allow_mismatch"].IsScalar()) {
                    config.thermal.state_restore_allow_mismatch.push_back(
                        thermal["state_restore_allow_mismatch"].as<std::string>());
                } else if (thermal["state_restore_allow_mismatch"].IsNull()) {
                    // The key with nothing after it, or ~ or null: no opt-outs.
                    // yaml-cpp's operator bool() is IsDefined(), so a null node
                    // reaches this branch.
                } else {
                    throw std::runtime_error(
                        "thermal.state_restore_allow_mismatch must be a list of "
                        "field names (or one name), e.g. [epoch]. It is a "
                        "safety opt-out; a value this parser cannot read must "
                        "not be treated as an empty list.");
                }
            }
            config.thermal.checkpoint_lookahead_steps = getWithDefault(thermal, "checkpoint_lookahead_steps", config.thermal.checkpoint_lookahead_steps);
            config.thermal.checkpoint_every_output_steps = getWithDefault(thermal, "checkpoint_every_output_steps", config.thermal.checkpoint_every_output_steps);
            // Checkpoints written as thermal batches complete
            config.thermal.batch_checkpoint         = getWithDefault(thermal, "batch_checkpoint",         config.thermal.batch_checkpoint);
            config.thermal.batch_checkpoint_dir     = getWithDefault(thermal, "batch_checkpoint_dir",     config.thermal.batch_checkpoint_dir);
            config.thermal.batch_checkpoint_max_gib = getWithDefault(thermal, "batch_checkpoint_max_gib", config.thermal.batch_checkpoint_max_gib);
            config.thermal.batch_checkpoint_flush_mib = getWithDefault(thermal, "batch_checkpoint_flush_mib", config.thermal.batch_checkpoint_flush_mib);
            config.thermal.indirect_mean_out_file = getWithDefault(thermal, "indirect_mean_out_file", config.thermal.indirect_mean_out_file);
            config.thermal.eq_indirect_flux_file  = getWithDefault(thermal, "eq_indirect_flux_file",  config.thermal.eq_indirect_flux_file);
            config.thermal.eq_indirect_source     = getWithDefault(thermal, "eq_indirect_source",     config.thermal.eq_indirect_source);
            config.thermal.eq_indirect_passes     = getWithDefault(thermal, "eq_indirect_passes",     config.thermal.eq_indirect_passes);
            config.thermal.spinup_seed            = getWithDefault(thermal, "spinup_seed",            config.thermal.spinup_seed);
            config.thermal.seed_anchor            = getWithDefault(thermal, "seed_anchor",            config.thermal.seed_anchor);
            config.thermal.seed_indirect          = getWithDefault(thermal, "seed_indirect",          config.thermal.seed_indirect);
            if (thermal["seed_indirect"]) config.thermal.seed_indirect_source = "config";
            config.thermal.seed_window            = getWithDefault(thermal, "seed_window",            config.thermal.seed_window);
            config.thermal.eq_indirect_subcycle   = getWithDefault(thermal, "eq_indirect_subcycle",   config.thermal.eq_indirect_subcycle);
            config.thermal.gpu_flux_forcing       = getWithDefault(thermal, "gpu_flux_forcing",       config.thermal.gpu_flux_forcing);
            config.thermal.gpu_column_precision   = getWithDefault(thermal, "gpu_column_precision",   config.thermal.gpu_column_precision);
            if (thermal["gpu_column_precision"]) config.thermal.gpu_column_precision_explicit = true;
            config.thermal.gpu_rethermal          = getWithDefault(thermal, "gpu_rethermal",          config.thermal.gpu_rethermal);
            if (thermal["seed_window"]) config.thermal.seed_window_source = "config";
            config.thermal.seed_seasonal          = getWithDefault(thermal, "seed_seasonal",          config.thermal.seed_seasonal);
            if (thermal["seed_seasonal"]) config.thermal.seed_seasonal_source = "config";
            config.thermal.seed_seasonal_phases   = getWithDefault(thermal, "seed_seasonal_phases",   config.thermal.seed_seasonal_phases);
            config.thermal.seed_seasonal_samples  = getWithDefault(thermal, "seed_seasonal_samples",  config.thermal.seed_seasonal_samples);
            config.thermal.seed_seasonal_min_correction_K = getWithDefault(thermal, "seed_seasonal_min_correction_K", config.thermal.seed_seasonal_min_correction_K);
            config.thermal.seed_seasonal_window_days = getWithDefault(thermal, "seed_seasonal_window_days", config.thermal.seed_seasonal_window_days);
            config.thermal.lateral_conduction     = getWithDefault(thermal, "lateral_conduction",     config.thermal.lateral_conduction);
            config.thermal.lateral_activation_c   = getWithDefault(thermal, "lateral_activation_c",   config.thermal.lateral_activation_c);
            config.thermal.lateral_cg_rel_tol     = getWithDefault(thermal, "lateral_cg_rel_tol",     config.thermal.lateral_cg_rel_tol);
            config.thermal.rethermal_all_faces    = getWithDefault(thermal, "rethermal_all_faces",    config.thermal.rethermal_all_faces);
            config.thermal.lateral_scheme         = getWithDefault(thermal, "lateral_scheme",         config.thermal.lateral_scheme);
            config.thermal.lateral_picard         = getWithDefault(thermal, "lateral_picard",         config.thermal.lateral_picard);
            config.thermal.lateral_zero_coupling  = getWithDefault(thermal, "lateral_zero_coupling",  config.thermal.lateral_zero_coupling);
            config.thermal.column_step            = getWithDefault(thermal, "column_step",            config.thermal.column_step);
            config.thermal.column_step_passes     = getWithDefault(thermal, "column_step_passes",     config.thermal.column_step_passes);
            config.thermal.lateral_advisor        = getWithDefault(thermal, "lateral_advisor",        config.thermal.lateral_advisor);
            config.thermal.seed_anchor_refuse_two_timescale = getWithDefault(thermal, "seed_anchor_refuse_two_timescale", config.thermal.seed_anchor_refuse_two_timescale);
            config.thermal.analytic_seed_cycles   = getWithDefault(thermal, "analytic_seed_cycles",   config.thermal.analytic_seed_cycles);
            config.thermal.compute_ice_stability = getWithDefault(thermal, "compute_ice_stability", config.thermal.compute_ice_stability);
            if (thermal["ice_stability"]) {
                const auto& is_node = thermal["ice_stability"];
                config.thermal.ice_stability.criterion =
                    getWithDefault<std::string>(is_node, "criterion", config.thermal.ice_stability.criterion);
                config.thermal.ice_stability.retention_age_gyr =
                    getWithDefault(is_node, "retention_age_gyr", config.thermal.ice_stability.retention_age_gyr);
                config.thermal.ice_stability.ice_inventory =
                    getWithDefault<std::string>(is_node, "ice_inventory", config.thermal.ice_stability.ice_inventory);
                config.thermal.ice_stability.ice_weight_fraction =
                    getWithDefault(is_node, "ice_weight_fraction", config.thermal.ice_stability.ice_weight_fraction);
                config.thermal.ice_stability.grain_density_kgm3 =
                    getWithDefault(is_node, "grain_density_kgm3", config.thermal.ice_stability.grain_density_kgm3);
                config.thermal.ice_stability.flux_threshold_kgm2s =
                    getWithDefault(is_node, "flux_threshold_kgm2s", config.thermal.ice_stability.flux_threshold_kgm2s);
                // True when the key is in the file. The flux-criterion product
                // (ice_depth_flux.bin) is then written as well.
                config.thermal.ice_stability.flux_threshold_set =
                    is_node["flux_threshold_kgm2s"].IsDefined();
                config.thermal.ice_stability.grain_hop_length_um =
                    getWithDefault(is_node, "grain_hop_length_um", config.thermal.ice_stability.grain_hop_length_um);
                config.thermal.ice_stability.geothermal_gradient_K_per_m =
                    getWithDefault(is_node, "geothermal_gradient_K_per_m", config.thermal.ice_stability.geothermal_gradient_K_per_m);
                config.thermal.ice_stability.sublimation_enthalpy_kJmol =
                    getWithDefault(is_node, "sublimation_enthalpy_kJmol", config.thermal.ice_stability.sublimation_enthalpy_kJmol);
                config.thermal.ice_stability.n_depth_subsamples =
                    getWithDefault(is_node, "n_depth_subsamples", config.thermal.ice_stability.n_depth_subsamples);
            }
        }
        
        // illumination: primary reflection, albedo maps, GPU dispatch, solar disk, occultations
        if (root["illumination"]) {
            const auto& n = root["illumination"];
            config.illumination.include_primary_reflection =
                getWithDefault(n, "include_primary_reflection", config.illumination.include_primary_reflection);
            config.illumination.primary_phase_function =
                getWithDefault(n, "primary_phase_function", config.illumination.primary_phase_function);
            config.illumination.primary_phase_function_force_any_primary =
                getWithDefault(n, "primary_phase_function_force_any_primary",
                               config.illumination.primary_phase_function_force_any_primary);
            config.illumination.use_batch_processing =
                getWithDefault(n, "use_batch_processing", config.illumination.use_batch_processing);
            config.illumination.cadence_advisor =
                getWithDefault(n, "cadence_advisor", config.illumination.cadence_advisor);
            config.illumination.primary_disk_body_cull =
                getWithDefault(n, "primary_disk_body_cull", config.illumination.primary_disk_body_cull);
            config.illumination.use_albedo_map =
                getWithDefault(n, "use_albedo_map", config.illumination.use_albedo_map);
            config.illumination.albedo_map =
                getWithDefault(n, "albedo_map", config.illumination.albedo_map);
            config.illumination.albedo_maps_directory =
                getWithDefault(n, "albedo_maps_directory", config.illumination.albedo_maps_directory);
            config.illumination.positions_file =
                getWithDefault(n, "positions_file", config.illumination.positions_file);
            config.illumination.use_gpu = getWithDefault(n, "use_gpu",
                config.illumination.use_gpu);
            config.illumination.gpu_devices = getWithDefault(n, "gpu_devices",
                config.illumination.gpu_devices);
            if (n["gpu_device_ids"]) {
                requireYamlSequence(n["gpu_device_ids"],
                                    "illumination.gpu_device_ids",
                                    "GPU device indices",
                                    kDeviceIdsConsequence,
                                    "illumination:\n      gpu_device_ids: [0]");
                config.illumination.gpu_device_ids.clear();
                for (const auto& v : n["gpu_device_ids"]) {
                    config.illumination.gpu_device_ids.push_back(v.as<int>());
                }
            }
            config.illumination.gpu_inter_batch_pause_ms = getWithDefault(n,
                "gpu_inter_batch_pause_ms", config.illumination.gpu_inter_batch_pause_ms);
            config.illumination.bvh_cache_file = getWithDefault(n,
                "bvh_cache_file", config.illumination.bvh_cache_file);
            config.illumination.solar_disk_scheme = getWithDefault(n,
                "solar_disk_scheme", config.illumination.solar_disk_scheme);
            config.illumination.solar_limb_darkening = getWithDefault(n,
                "solar_limb_darkening", config.illumination.solar_limb_darkening);
            config.illumination.solar_disk_chord_check_adaptive_n = getWithDefault(n,
                "solar_disk_chord_check_adaptive_n", config.illumination.solar_disk_chord_check_adaptive_n);
            config.illumination.solar_disk_chord_fallback_n = getWithDefault(n,
                "solar_disk_chord_fallback_n", config.illumination.solar_disk_chord_fallback_n);
            config.illumination.solar_disk_chord_temporal = getWithDefault(n,
                "solar_disk_chord_temporal", config.illumination.solar_disk_chord_temporal);
            config.illumination.resolve_occultations = getWithDefault(n,
                "resolve_occultations", config.illumination.resolve_occultations);
        }
        
        // output: directory and formats, locations, raw statistics, depth maps
        if (root["output"]) {
            const auto& output = root["output"];
            config.output.directory = getWithDefault(output, "directory", config.output.directory);
            config.output.format = getWithDefault(output, "format", config.output.format);
            config.output.vtk_mode = getWithDefault(output, "vtk_mode", config.output.vtk_mode);
            config.output.include_primary_ir = getWithDefault(output, "include_primary_ir", config.output.include_primary_ir);
            config.output.thermal_vtk_file = getWithDefault(output, "thermal_vtk_file", config.output.thermal_vtk_file);
            config.output.complete_vtk_file = getWithDefault(output, "complete_vtk_file", config.output.complete_vtk_file);
            config.output.locations_file = getWithDefault(output, "locations_file", config.output.locations_file);
            config.output.series_output = getWithDefault(output, "series_output", config.output.series_output);
            config.output.location_data = getWithDefault(output, "location_data", config.output.location_data);
            config.output.depths_file = getWithDefault(output, "depths_file", config.output.depths_file);
            config.output.skip_time_series = getWithDefault(output, "skip_time_series", config.output.skip_time_series);
            config.output.write_raw_stats = getWithDefault(output, "write_raw_stats", config.output.write_raw_stats);
            // Subsurface depth maps: two lists, read by subscript and checked
            // by requireYamlSequence. A scalar map_depths_m would otherwise turn
            // the maps off without a message, and a scalar map_depth_stats would
            // be reported later as an empty list.
            if (output["map_depths_m"]) {
                requireYamlSequence(output["map_depths_m"], "output.map_depths_m",
                                    "depths in meters below the surface",
                                    "the depth-map product would be switched OFF and "
                                    "the run would finish normally, writing no "
                                    "subsurface maps and reporting nothing",
                                    "output:\n      map_depths_m: [0.05, 0.25]");
                config.output.map_depths_m.clear();
                for (const auto& item : output["map_depths_m"]) {
                    config.output.map_depths_m.push_back(item.as<double>());
                }
            }
            config.output.map_depth_snap_to_node = getWithDefault(
                output, "map_depth_snap_to_node", config.output.map_depth_snap_to_node);
            config.output.map_depths_per_step = getWithDefault(
                output, "map_depths_per_step", config.output.map_depths_per_step);
            if (output["map_depth_stats"]) {
                requireYamlSequence(output["map_depth_stats"], "output.map_depth_stats",
                                    "statistic names (avg, max, min)",
                                    "the run would stop later on anyway, reporting the "
                                    "list as EMPTY -- which is not what this file says "
                                    "and not the edit that fixes it",
                                    "output:\n      map_depth_stats: [avg, max, min]");
                config.output.map_depth_stats.clear();
                for (const auto& item : output["map_depth_stats"]) {
                    config.output.map_depth_stats.push_back(item.as<std::string>());
                }
            }
            config.output.skip_mesh = getWithDefault(output, "skip_mesh", config.output.skip_mesh);
        }

        // flux_cubes: top-level section (see FluxCubeParams)
        if (root["flux_cubes"]) {
            const auto& fc = root["flux_cubes"];
            config.flux_cubes.enabled = getWithDefault(fc, "enabled", config.flux_cubes.enabled);
            config.flux_cubes.cache_file = getWithDefault(fc, "cache_file", config.flux_cubes.cache_file);
            // One cache per cube height (the height is part of the cache key).
            // A list, so checked by requireYamlSequence. Empty entries are skipped.
            if (fc["cache_files"]) {
                requireYamlSequence(fc["cache_files"], "flux_cubes.cache_files",
                                    "geometry cache paths, one per cube height",
                                    "no cache would be loaded and the run would "
                                    "produce NO flux cubes at all while exiting 0",
                                    "flux_cubes:\n      cache_files:\n"
                                    "        - site_h0p35.fcg\n"
                                    "        - site_h1p00.fcg");
                config.flux_cubes.cache_files.clear();
                for (const auto& v : fc["cache_files"]) {
                    const std::string path = v.as<std::string>();
                    if (!path.empty()) config.flux_cubes.cache_files.push_back(path);
                }
            }
            // cache_file and cache_files together are an error, since only one can be used
            if (!config.flux_cubes.cache_files.empty() &&
                !config.flux_cubes.cache_file.empty()) {
                throw std::runtime_error(
                    "flux_cubes: BOTH `cache_file` and `cache_files` are set. They are "
                    "the single-cache and multi-height spellings of the same input and "
                    "only one can be honored. Using one would make the other "
                    "look like it was read. Use `cache_files:` (a list) for one or more "
                    "heights, or `cache_file:` for exactly one.");
            }
            config.flux_cubes.write_binary = getWithDefault(fc, "write_binary", config.flux_cubes.write_binary);
            config.flux_cubes.write_csv = getWithDefault(fc, "write_csv", config.flux_cubes.write_csv);
            config.flux_cubes.write_csv_max_cubes = getWithDefault(fc, "write_csv_max_cubes", config.flux_cubes.write_csv_max_cubes);
            config.flux_cubes.shadow_probe_rays = getWithDefault(fc, "shadow_probe_rays", config.flux_cubes.shadow_probe_rays);
            // A list of maps (fields in docs/flux-cubes.md section 12). Entry
            // fields are read by subscript, not getWithDefault, because the
            // parity extractor takes getWithDefault's first argument as a
            // section and an entry is not one. A scalar or a single map without
            // the "- " marker is an error (requireYamlSequence).
            if (fc["locations"]) {
                requireYamlSequence(fc["locations"], "flux_cubes.locations",
                                    "named locations (maps with name, lat_deg, lon_deg)",
                                    "no named location would be checked against the "
                                    "geometry cache, by name or by position",
                                    "flux_cubes:\n      locations:\n"
                                    "        - {name: pad_A, lat_deg: 85.0, lon_deg: 0.0}");
            }
            if (fc["locations"] && fc["locations"].IsSequence()) {
                for (const auto& entry : fc["locations"]) {
                    SimulationConfig::FluxCubeParams::NamedLocation nl;
                    if (entry["name"])     nl.name     = entry["name"].as<std::string>();
                    if (entry["lat_deg"])  nl.lat_deg  = entry["lat_deg"].as<double>();
                    if (entry["lon_deg"])  nl.lon_deg  = entry["lon_deg"].as<double>();
                    if (entry["height_m"]) nl.height_m = entry["height_m"].as<double>();
                    if (entry["edge_m"])   nl.edge_m   = entry["edge_m"].as<double>();
                    nl.has_lat_lon = entry["lat_deg"] && entry["lon_deg"];
                    if (static_cast<bool>(entry["lat_deg"]) != static_cast<bool>(entry["lon_deg"])) {
                        throw std::runtime_error(
                            "flux_cubes.locations: the entry '" + nl.name + "' gives only one of "
                            "lat_deg and lon_deg. The run compares each configured position with "
                            "the geometry cache, and half a coordinate cannot be compared. Give "
                            "both, or neither (then only the name is checked).");
                    }
                    if (nl.name.empty()) {
                        std::cerr << "[config] WARNING: a flux_cubes.locations entry has no "
                                     "`name:` and will be ignored -- outputs are keyed by name."
                                  << std::endl;
                        continue;
                    }
                    config.flux_cubes.locations.push_back(nl);
                }
            }
            warnUnreadFluxCubeKeys(fc);
        }

        // shadow_depth: top-level section, with its own unread-key warner
        if (root["shadow_depth"]) {
            const auto& sd = root["shadow_depth"];
            config.shadow_depth.enabled = getWithDefault(sd, "enabled", config.shadow_depth.enabled);
            config.shadow_depth.h_max_m = getWithDefault(sd, "h_max_m", config.shadow_depth.h_max_m);
            config.shadow_depth.march_steps = getWithDefault(sd, "march_steps", config.shadow_depth.march_steps);
            config.shadow_depth.bisect_rounds = getWithDefault(sd, "bisect_rounds", config.shadow_depth.bisect_rounds);
            config.shadow_depth.solar_disk_samples = getWithDefault(sd, "solar_disk_samples", config.shadow_depth.solar_disk_samples);
            config.shadow_depth.write_frames = getWithDefault(sd, "write_frames", config.shadow_depth.write_frames);
            config.shadow_depth.monotonicity_faces = getWithDefault(sd, "monotonicity_faces", config.shadow_depth.monotonicity_faces);
            config.shadow_depth.monotonicity_epochs = getWithDefault(sd, "monotonicity_epochs", config.shadow_depth.monotonicity_epochs);
            warnUnreadShadowDepthKeys(sd);
        }

        // radiation: exchange selection, coupling iterations, view-factor builders,
        // beaming, band separation, GPU dispatch
        if (root["radiation"]) {
            const auto& rad = root["radiation"];
            config.radiation.enabled = getWithDefault(rad, "enabled", config.radiation.enabled);
            config.radiation.exchange_selection = getWithDefault(rad, "exchange_selection", config.radiation.exchange_selection);
            config.radiation.min_shadow_fraction = getWithDefault(rad, "min_shadow_fraction", config.radiation.min_shadow_fraction);
            config.radiation.verbose = getWithDefault(rad, "verbose", config.radiation.verbose);
            config.radiation.use_gpu = getWithDefault(rad, "use_gpu", config.radiation.use_gpu);
            config.radiation.view_factor_file = getWithDefault(rad, "view_factor_file", config.radiation.view_factor_file);
            config.radiation.max_coupling_iterations = getWithDefault(rad, "max_coupling_iterations", config.radiation.max_coupling_iterations);
            config.radiation.coupling_temp_threshold = getWithDefault(rad, "coupling_temp_threshold", config.radiation.coupling_temp_threshold);
            config.radiation.coupling_flux_threshold = getWithDefault(rad, "coupling_flux_threshold", config.radiation.coupling_flux_threshold);
            config.radiation.coupling_face_fraction = getWithDefault(rad, "coupling_face_fraction", config.radiation.coupling_face_fraction);
            config.radiation.coupling_select_mode = getWithDefault(rad, "coupling_select_mode", config.radiation.coupling_select_mode);
            config.radiation.coupling_select_safety = getWithDefault(rad, "coupling_select_safety", config.radiation.coupling_select_safety);
            config.radiation.coupling_mode = getWithDefault(rad, "coupling_mode", config.radiation.coupling_mode);
            config.radiation.coupling_select_dt = getWithDefault(rad, "coupling_select_dt", config.radiation.coupling_select_dt);
            config.radiation.min_coupling_iterations = getWithDefault(rad, "min_coupling_iterations", config.radiation.min_coupling_iterations);
            config.radiation.anderson_acceleration = getWithDefault(rad, "anderson_acceleration", config.radiation.anderson_acceleration);
            config.radiation.anderson_depth        = getWithDefault(rad, "anderson_depth",        config.radiation.anderson_depth);
            config.radiation.anderson_tikhonov     = getWithDefault(rad, "anderson_tikhonov",     config.radiation.anderson_tikhonov);
            config.radiation.use_hmatrix = getWithDefault(rad, "use_hmatrix", config.radiation.use_hmatrix);
            config.radiation.use_aca = getWithDefault(rad, "use_aca", config.radiation.use_aca);
            config.radiation.aca_tolerance = getWithDefault(rad, "aca_tolerance", config.radiation.aca_tolerance);
            config.radiation.aca_max_rank = getWithDefault(rad, "aca_max_rank", config.radiation.aca_max_rank);
            config.radiation.hmatrix_threads = getWithDefault(rad, "hmatrix_threads", config.radiation.hmatrix_threads);
            // Adaptive neighbor selection
            config.radiation.adaptive_neighbors = getWithDefault(rad, "adaptive_neighbors", config.radiation.adaptive_neighbors);
            config.radiation.captured_energy_target = getWithDefault(rad, "captured_energy_target", config.radiation.captured_energy_target);
            config.radiation.max_neighbors = getWithDefault(rad, "max_neighbors", config.radiation.max_neighbors);
            config.radiation.min_neighbors = getWithDefault(rad, "min_neighbors", config.radiation.min_neighbors);
            config.radiation.use_cluster_cull = getWithDefault(rad, "use_cluster_cull", config.radiation.use_cluster_cull);
            // Order of the symmetric near-field quadrature of the in-engine sparse
            // builder. The engine stops on a value outside [1, 8].
            config.radiation.nearfield_quadrature_order = getWithDefault(rad, "nearfield_quadrature_order", config.radiation.nearfield_quadrature_order);
            // Near-field distance factor of the in-engine builders. The engine
            // stops on a negative value.
            config.radiation.nearfield_window_factor = getWithDefault(rad, "nearfield_window_factor", config.radiation.nearfield_window_factor);
            config.radiation.use_monte_carlo_vf = getWithDefault(rad, "use_monte_carlo_vf", config.radiation.use_monte_carlo_vf);
            config.radiation.mc_rays_per_face = getWithDefault(rad, "mc_rays_per_face", config.radiation.mc_rays_per_face);
            // Roughness-beamed thermal emission (Smith, 1967): beaming switches it
            // on and needs rms_slope_deg > 0 [deg], the RMS slope of the sub-facet
            // distribution. The engine stops on beaming: true without a slope.
            config.radiation.beaming = getWithDefault(rad, "beaming", config.radiation.beaming);
            config.radiation.rms_slope_deg = getWithDefault(rad, "rms_slope_deg", config.radiation.rms_slope_deg);
            config.radiation.beam_vf_threshold = getWithDefault(rad, "beam_vf_threshold", config.radiation.beam_vf_threshold);
            // Without a beaming key, rms_slope_deg > 0 also switches beaming on,
            // with a note, so older configurations keep their behavior
            if (!rad["beaming"] && config.radiation.rms_slope_deg > 0.0) {
                config.radiation.beaming = true;
                std::cerr << "[config] NOTE: radiation.rms_slope_deg = "
                          << config.radiation.rms_slope_deg << " > 0 with no radiation.beaming "
                             "key, so beaming is ON for this run (a positive slope alone turns "
                             "it on). Add 'beaming: true' to the config to state the "
                             "intent explicitly." << std::endl;
            }
            // Radiance-weighted view-factor pruning threshold [W m^-2], 0 = off.
            // Applied by the offline assembler (through PTM_RADIANCE_PRUNE_EPS),
            // not by the engine, which only logs it.
            config.radiation.radiance_prune_eps = getWithDefault(rad, "radiance_prune_eps", config.radiation.radiance_prune_eps);
            // Separate visible and thermal-IR radiosity bands, default true. false
            // gives the single gray solve (docs/radiation-exchange.md, section 3).
            config.radiation.band_separated = getWithDefault(rad, "band_separated", config.radiation.band_separated);

            // GPU devices for the radiosity solves, the same keys as in the thermal section
            config.radiation.gpu_devices = getWithDefault(rad, "gpu_devices", config.radiation.gpu_devices);
            if (rad["gpu_device_ids"]) {
                requireYamlSequence(rad["gpu_device_ids"],
                                    "radiation.gpu_device_ids",
                                    "GPU device indices",
                                    kDeviceIdsConsequence,
                                    "radiation:\n      gpu_device_ids: [0]");
                config.radiation.gpu_device_ids.clear();
                for (const auto& v : rad["gpu_device_ids"]) {
                    config.radiation.gpu_device_ids.push_back(v.as<int>());
                }
            }
            // Timesteps per GPU dispatch: a positive integer, or 0 or auto for a
            // size set by host memory (radiation::planPoolBatchSize). A negative
            // value is replaced by auto, with a warning.
            if (rad["gpu_batch_size"] && rad["gpu_batch_size"].IsScalar()
                    && rad["gpu_batch_size"].Scalar() == "auto") {
                noteRead(rad, "gpu_batch_size");
                config.radiation.gpu_batch_size = 0;
            } else {
                config.radiation.gpu_batch_size = getWithDefault(rad, "gpu_batch_size", config.radiation.gpu_batch_size);
                if (config.radiation.gpu_batch_size < 0) {
                    std::cerr << "[config] WARNING: radiation.gpu_batch_size="
                              << config.radiation.gpu_batch_size
                              << " is negative; using auto." << std::endl;
                    config.radiation.gpu_batch_size = 0;
                }
            }
            config.radiation.gpu_inter_batch_pause_ms = getWithDefault(rad, "gpu_inter_batch_pause_ms", config.radiation.gpu_inter_batch_pause_ms);

            // A relative view_factor_file is taken relative to the YAML file's
            // directory, so the cache path does not depend on the working directory
            if (!config.radiation.view_factor_file.empty()) {
                std::filesystem::path vf_path(config.radiation.view_factor_file);
                if (vf_path.is_relative()) {
                    std::error_code ec;
                    std::filesystem::path yaml_dir =
                        std::filesystem::absolute(filename, ec).parent_path();
                    if (!ec) {
                        config.radiation.view_factor_file =
                            (yaml_dir / vf_path).lexically_normal().string();
                    }
                }
            }
        }

        // generic_body: name, ephemeris, shape, orbit, spin and surface of a
        // body without built-in properties
        if (root["generic_body"]) {
            const auto& gb = root["generic_body"];
            warnUnreadGenericBodyKeys(gb);
            config.generic_body.name = getWithDefault(gb, "name", config.generic_body.name);
            config.generic_body.config_file = getWithDefault(gb, "config_file", config.generic_body.config_file);
            config.generic_body.ephemeris_source = getWithDefault(gb, "ephemeris_source", config.generic_body.ephemeris_source);
            config.generic_body.spice_metakernel = getWithDefault(gb, "spice_metakernel", config.generic_body.spice_metakernel);
            config.generic_body.naif_id = getWithDefault(gb, "naif_id", config.generic_body.naif_id);

            // Shape subsection
            if (gb["shape"]) {
                const auto& shape = gb["shape"];
                config.generic_body.shape_type = getWithDefault(shape, "type", config.generic_body.shape_type);
                config.generic_body.radius_km = getWithDefault(shape, "radius_km", config.generic_body.radius_km);
                config.generic_body.mesh_file = getWithDefault(shape, "mesh_file", config.generic_body.mesh_file);
                config.generic_body.mesh_scale = getWithDefault(shape, "mesh_scale", config.generic_body.mesh_scale);
                if (shape["semi_axes_km"]) {
                    // A scalar, or a list that does not hold three values, is an
                    // error rather than leaving the default shape in place
                    requireYamlSequence(shape["semi_axes_km"],
                                        "generic_body.shape.semi_axes_km",
                                        "three semi-axes a, b, c in kilometers",
                                        "the body would keep its default "
                                        "shape with no message, and the axes in this file "
                                        "would not be applied to anything",
                                        "shape:\n        semi_axes_km: [1.2, 1.0, 0.9]");
                    if (shape["semi_axes_km"].size() != 3) {
                        std::ostringstream os;
                        os << "generic_body.shape.semi_axes_km must list exactly THREE "
                              "semi-axes (a, b, c in kilometers); this config lists "
                           << shape["semi_axes_km"].size()
                           << ". A list of any other length is ignored, and the body "
                              "keeps its default shape while the file appears to set "
                              "it. Write, for example:\n"
                              "    shape:\n"
                              "      semi_axes_km: [1.2, 1.0, 0.9]";
                        throw std::runtime_error(os.str());
                    }
                    config.generic_body.semi_axis_a_km = shape["semi_axes_km"][0].as<double>();
                    config.generic_body.semi_axis_b_km = shape["semi_axes_km"][1].as<double>();
                    config.generic_body.semi_axis_c_km = shape["semi_axes_km"][2].as<double>();
                }
            }

            // Orbit subsection
            if (gb["orbit"]) {
                const auto& orbit = gb["orbit"];
                config.generic_body.semi_major_axis_au = getWithDefault(orbit, "semi_major_axis_au", config.generic_body.semi_major_axis_au);
                config.generic_body.eccentricity = getWithDefault(orbit, "eccentricity", config.generic_body.eccentricity);
                config.generic_body.inclination_deg = getWithDefault(orbit, "inclination_deg", config.generic_body.inclination_deg);
                config.generic_body.lon_ascending_node_deg = getWithDefault(orbit, "lon_ascending_node_deg", config.generic_body.lon_ascending_node_deg);
                config.generic_body.arg_perihelion_deg = getWithDefault(orbit, "arg_perihelion_deg", config.generic_body.arg_perihelion_deg);
                config.generic_body.mean_anomaly_deg = getWithDefault(orbit, "mean_anomaly_deg", config.generic_body.mean_anomaly_deg);
                config.generic_body.orbital_epoch = getWithDefault(orbit, "epoch", config.generic_body.orbital_epoch);
            }

            // Spin subsection
            if (gb["spin"]) {
                const auto& spin = gb["spin"];
                config.generic_body.spin_period_hours = getWithDefault(spin, "period_hours", config.generic_body.spin_period_hours);
                config.generic_body.pole_ra_deg = getWithDefault(spin, "pole_ra_deg", config.generic_body.pole_ra_deg);
                config.generic_body.pole_dec_deg = getWithDefault(spin, "pole_dec_deg", config.generic_body.pole_dec_deg);
                config.generic_body.prime_meridian_deg = getWithDefault(spin, "prime_meridian_deg", config.generic_body.prime_meridian_deg);
                // Presence, not value: 0.0 is both the default and a valid
                // angle, and the generic_body.config_file merge needs to know
                // whether this file set it
                if (spin["prime_meridian_deg"]) config.generic_body.prime_meridian_set = true;
                config.generic_body.spin_epoch = getWithDefault(spin, "epoch", config.generic_body.spin_epoch);
            }

            // Surface/thermophysical subsection
            if (gb["surface"]) {
                const auto& surf = gb["surface"];
                config.generic_body.albedo = getWithDefault(surf, "albedo", config.generic_body.albedo);
                config.generic_body.emissivity = getWithDefault(surf, "emissivity", config.generic_body.emissivity);
                config.generic_body.ks = getWithDefault(surf, "ks", config.generic_body.ks);
                config.generic_body.kd = getWithDefault(surf, "kd", config.generic_body.kd);
                config.generic_body.rhos = getWithDefault(surf, "rhos", config.generic_body.rhos);
                config.generic_body.rhod = getWithDefault(surf, "rhod", config.generic_body.rhod);
                config.generic_body.H_scale = getWithDefault(surf, "H", config.generic_body.H_scale);
                config.generic_body.cp0 = getWithDefault(surf, "cp0", config.generic_body.cp0);
                config.generic_body.Qb = getWithDefault(surf, "Qb", config.generic_body.Qb);
                config.generic_body.chi = getWithDefault(surf, "chi", config.generic_body.chi);
            }
        }

        // thermophysical: albedo flag, constant thermal inertia, property
        // overrides, albedo law, conductivity law
        if (root["thermophysical"]) {
            const auto& thermo = root["thermophysical"];
            warnUnreadThermophysicalKeys(thermo);
            bool use_default_albedo = getWithDefault(thermo, "use_default_albedo", true);
            config.thermophysical_albedo_explicit = !use_default_albedo;
            config.thermophysical.albedo_explicit = !use_default_albedo;
            config.thermophysical.constant_thermal_inertia = getWithDefault(
                thermo, "constant_thermal_inertia",
                config.thermophysical.constant_thermal_inertia);
            // Scalar overrides of the body's properties. albedo_override applies
            // at >= 0, and emissivity_override, ks_override, kd_override and
            // H_override at > 0. The default -1 leaves the body value. The
            // _override suffix keeps them apart from the unread property keys
            // some configurations carry.
            config.thermophysical.albedo_override = getWithDefault(
                thermo, "albedo_override", config.thermophysical.albedo_override);
            config.thermophysical.emissivity_override = getWithDefault(
                thermo, "emissivity_override", config.thermophysical.emissivity_override);
            config.thermophysical.ks_override = getWithDefault(
                thermo, "ks_override", config.thermophysical.ks_override);
            config.thermophysical.kd_override = getWithDefault(
                thermo, "kd_override", config.thermophysical.kd_override);
            config.thermophysical.H_override = getWithDefault(
                thermo, "H_override", config.thermophysical.H_override);

            // Directional-hemispheric (Hapke) albedo, off by default. Switched on
            // by incidence_angle_albedo: true or albedo_model: hapke (case-insensitive).
            bool inc_alb = getWithDefault(thermo, "incidence_angle_albedo", false);
            std::string albedo_model =
                getWithDefault<std::string>(thermo, "albedo_model", std::string{});
            for (auto& c : albedo_model) c = std::tolower(c);
            config.thermophysical.albedo_hapke = (inc_alb || albedo_model == "hapke");
            config.thermophysical.albedo_hapke_w = getWithDefault(
                thermo, "albedo_hapke_w", config.thermophysical.albedo_hapke_w);

            // Conductivity law: hayne2017 (default) or martinez2021. An unknown
            // value is printed here and stored as written, and ptm_thermal_sim
            // stops on it right after loading (exit status 1), naming the valid
            // values.
            {
                std::string cm = getWithDefault<std::string>(
                    thermo, "conductivity_model",
                    config.thermophysical.conductivity_model);
                thermal::ConductivityModel probe;
                if (!thermal::parseConductivityModel(cm, probe)) {
                    std::cerr << "ERROR: unknown thermophysical.conductivity_model '"
                              << cm << "'. Valid values: hayne2017 (default) | "
                                 "martinez2021." << std::endl;
                }
                config.thermophysical.conductivity_model = cm;
            }
        }

        // advanced: verbose output, default visible albedo
        if (root["advanced"]) {
            const auto& adv = root["advanced"];
            config.advanced.verbose = getWithDefault(adv, "verbose", config.advanced.verbose);
            config.advanced.default_visible_albedo = getWithDefault(adv, "default_visible_albedo", config.advanced.default_visible_albedo);
        }

        // gpu: memory margins and placement policy for every GPU stage
        // (gpu/gpu_guardrails.h). Named gpu_sec so it does not shadow namespace gpu.
        if (root["gpu"]) {
            const auto& gpu_sec = root["gpu"];
            config.gpu.min_vram_margin_gib = getWithDefault(gpu_sec, "min_vram_margin_gib", config.gpu.min_vram_margin_gib);
            config.gpu.placement_policy = getWithDefault(gpu_sec, "placement_policy", config.gpu.placement_policy);
            config.gpu.placement_margin_gib = getWithDefault(gpu_sec, "placement_margin_gib", config.gpu.placement_margin_gib);
            config.gpu.thin_margin_policy = getWithDefault(gpu_sec, "thin_margin_policy", config.gpu.thin_margin_policy);
            config.gpu.hard_min_vram_margin_gib = getWithDefault(gpu_sec, "hard_min_vram_margin_gib", config.gpu.hard_min_vram_margin_gib);
            config.gpu.dispatch_target_s = getWithDefault(gpu_sec, "dispatch_target_s", config.gpu.dispatch_target_s);
            config.gpu.dispatch_target_explicit = static_cast<bool>(gpu_sec["dispatch_target_s"]);
            // Presence, not value: a margin written in the file is enforced on
            // every platform, the default only on macOS with AMD GPUs
            config.gpu.min_vram_margin_explicit =
                static_cast<bool>(gpu_sec["min_vram_margin_gib"]);
        }

        // Resolve every path-valued key by the data-path rules (resolveDataPath).
        // A missing input stops the run only when its feature is in use.
        {
            const auto repo_root = findRepoRootForData(filename);
            auto& C = config;
            C.mesh.import_file = resolveDataPath(
                C.mesh.import_file, repo_root, true, "mesh.import_file");
            C.mesh.occluder_file = resolveDataPath(
                C.mesh.occluder_file, repo_root, true, "mesh.occluder_file");
            C.mesh.topo_directory = resolveDataPath(
                C.mesh.topo_directory, repo_root, C.mesh.use_topographic,
                "mesh.topo_directory");
            C.thermal.thermal_inertia_map = resolveDataPath(
                C.thermal.thermal_inertia_map, repo_root, true,
                "thermal.thermal_inertia_map");
            C.thermal.h_parameter_map = resolveDataPath(
                C.thermal.h_parameter_map, repo_root, true,
                "thermal.h_parameter_map");
            C.thermal.heat_flow_mask_file = resolveDataPath(
                C.thermal.heat_flow_mask_file, repo_root, true,
                "thermal.heat_flow_mask_file");
            // Map directories: the property-map directory is never required (the
            // engine uses uniform properties without maps). The albedo-map
            // directory and file are required when use_albedo_map is true.
            C.thermal.property_maps_directory = resolveDataPath(
                C.thermal.property_maps_directory, repo_root, false,
                "thermal.property_maps_directory");
            C.illumination.albedo_maps_directory = resolveDataPath(
                C.illumination.albedo_maps_directory, repo_root,
                C.illumination.use_albedo_map, "illumination.albedo_maps_directory");
            C.illumination.albedo_map = resolveDataPath(
                C.illumination.albedo_map, repo_root,
                C.illumination.use_albedo_map, "illumination.albedo_map");
            // A cache created on demand: resolved, not required
            C.illumination.bvh_cache_file = resolveDataPath(
                C.illumination.bvh_cache_file, repo_root, false,
                "illumination.bvh_cache_file");
            // view_factor_file was resolved against the YAML directory above.
            // It is written on the first run, so it is not required.
            C.output.locations_file = resolveDataPath(
                C.output.locations_file, repo_root, true, "output.locations_file");
            C.output.depths_file = resolveDataPath(
                C.output.depths_file, repo_root, true, "output.depths_file");
            // Not required: the Horizons pipeline can write the mesh after loading
            C.generic_body.mesh_file = resolveDataPath(
                C.generic_body.mesh_file, repo_root, false, "generic_body.mesh_file");
            // Not required: a bare file name (bennu.tm) is resolved later against
            // the SPICE kernel directory (illumination_model.cpp)
            C.generic_body.spice_metakernel = resolveDataPath(
                C.generic_body.spice_metakernel, repo_root, false,
                "generic_body.spice_metakernel");
        }

        warnUnknownConfigKeys(root);
        std::cout << "Successfully loaded configuration from: " << filename << std::endl;

    } catch (const YAML::Exception& e) {
        last_error_ = std::string("YAML parsing error: ") + e.what();
        throw std::runtime_error(last_error_);
    } catch (const std::exception& e) {
        last_error_ = std::string("Error loading config: ") + e.what();
        throw std::runtime_error(last_error_);
    }
    
    return config;
}

bool ConfigParser::saveToYAML(const std::string& filename, const SimulationConfig& config) {
    // Writes the simulation, mesh, thermal, illumination, output and advanced
    // sections. Many keys are written only when they differ from the default,
    // so a saved file carries no key the configuration did not need.
    try {
        YAML::Emitter out;
        out << YAML::BeginMap;
        
        // Simulation section
        out << YAML::Key << "simulation" << YAML::Value << YAML::BeginMap;
        out << YAML::Key << "start_time" << YAML::Value << config.time.start_time;
        if (config.time.start_time_offset_seconds != 0.0)
            out << YAML::Key << "start_time_offset_seconds" << YAML::Value << config.time.start_time_offset_seconds;
        out << YAML::Key << "duration_days" << YAML::Value << config.time.duration_days;
        out << YAML::Key << "timesteps" << YAML::Value << config.time.timesteps;
        out << YAML::Key << "body" << YAML::Value << config.time.body;
        // Written only when true
        if (config.time.spice_coverage_strict)
            out << YAML::Key << "spice_coverage_strict" << YAML::Value << config.time.spice_coverage_strict;
        out << YAML::EndMap;
        
        // Mesh section
        out << YAML::Key << "mesh" << YAML::Value << YAML::BeginMap;
        out << YAML::Key << "resolution" << YAML::Value << config.mesh.resolution;
        if (!config.mesh.import_file.empty())
            out << YAML::Key << "import_file" << YAML::Value << config.mesh.import_file;
        if (!config.mesh.occluder_file.empty())
            out << YAML::Key << "occluder_file" << YAML::Value << config.mesh.occluder_file;
        out << YAML::Key << "scale_factor" << YAML::Value << config.mesh.scale_factor;
        out << YAML::Key << "export_basic" << YAML::Value << config.mesh.export_basic;
        out << YAML::Key << "use_topographic" << YAML::Value << config.mesh.use_topographic;
        if (!config.mesh.topo_directory.empty())
            out << YAML::Key << "topo_directory" << YAML::Value << config.mesh.topo_directory;
        if (config.mesh.latitude_override > -900.0)
            out << YAML::Key << "latitude_override" << YAML::Value << config.mesh.latitude_override;
        if (config.mesh.longitude_override > -900.0)
            out << YAML::Key << "longitude_override" << YAML::Value << config.mesh.longitude_override;
        out << YAML::EndMap;
        
        // Thermal section
        out << YAML::Key << "thermal" << YAML::Value << YAML::BeginMap;
        out << YAML::Key << "run_thermal_mesh" << YAML::Value << config.thermal.run_thermal_mesh;
        out << YAML::Key << "threads" << YAML::Value << config.thermal.threads;
        out << YAML::Key << "thermal_m" << YAML::Value << config.thermal.grid_m;
        out << YAML::Key << "thermal_n" << YAML::Value << config.thermal.grid_n;
        out << YAML::Key << "thermal_b" << YAML::Value << config.thermal.grid_b;
        out << YAML::Key << "equilibration_orbits" << YAML::Value << config.thermal.equilibration_orbits;
        out << YAML::Key << "equilibration_steps_per_day" << YAML::Value << config.thermal.equilibration_steps_per_day;
        out << YAML::Key << "equilibration_samples_per_diurnal_cycle" << YAML::Value << config.thermal.equilibration_samples_per_diurnal_cycle;
        // Written only when set. The default -1 means one pass.
        if (config.thermal.equilibration_cycles > 0)
            out << YAML::Key << "equilibration_cycles" << YAML::Value << config.thermal.equilibration_cycles;
        out << YAML::Key << "equilibration_target_K" << YAML::Value << config.thermal.equilibration_target_K;
        out << YAML::Key << "equilibration_stop_on_certificate" << YAML::Value << config.thermal.equilibration_stop_on_certificate;
        out << YAML::Key << "spinup_seed" << YAML::Value << config.thermal.spinup_seed;
        out << YAML::Key << "seed_anchor" << YAML::Value << config.thermal.seed_anchor;
        // The seed keys are always written, so a saved file fixes the seed it ran with
        out << YAML::Key << "seed_indirect" << YAML::Value << config.thermal.seed_indirect;
        out << YAML::Key << "seed_window" << YAML::Value << config.thermal.seed_window;
        out << YAML::Key << "seed_seasonal" << YAML::Value << config.thermal.seed_seasonal;
        out << YAML::Key << "seed_seasonal_phases" << YAML::Value << config.thermal.seed_seasonal_phases;
        out << YAML::Key << "seed_seasonal_samples" << YAML::Value << config.thermal.seed_seasonal_samples;
        out << YAML::Key << "seed_seasonal_min_correction_K" << YAML::Value << config.thermal.seed_seasonal_min_correction_K;
        if (config.thermal.seed_seasonal_window_days > 0.0)
            out << YAML::Key << "seed_seasonal_window_days" << YAML::Value << config.thermal.seed_seasonal_window_days;
        out << YAML::Key << "eq_indirect_subcycle" << YAML::Value << config.thermal.eq_indirect_subcycle;
        out << YAML::Key << "gpu_flux_forcing" << YAML::Value << config.thermal.gpu_flux_forcing;
        // Always written, so a saved file states the GPU column precision
        out << YAML::Key << "gpu_column_precision" << YAML::Value << config.thermal.gpu_column_precision;
        out << YAML::Key << "gpu_rethermal" << YAML::Value << config.thermal.gpu_rethermal;
        // Written only when true
        if (config.thermal.rethermal_all_faces)
            out << YAML::Key << "rethermal_all_faces" << YAML::Value << true;
        if (config.thermal.lateral_conduction) {
            out << YAML::Key << "lateral_conduction" << YAML::Value << true;
            out << YAML::Key << "lateral_activation_c" << YAML::Value << config.thermal.lateral_activation_c;
            out << YAML::Key << "lateral_cg_rel_tol" << YAML::Value << config.thermal.lateral_cg_rel_tol;
            out << YAML::Key << "lateral_scheme" << YAML::Value << config.thermal.lateral_scheme;
            out << YAML::Key << "lateral_picard" << YAML::Value << config.thermal.lateral_picard;
            if (config.thermal.lateral_zero_coupling)
                out << YAML::Key << "lateral_zero_coupling" << YAML::Value << true;
        }
        // Written only when not the default "legacy"
        if (config.thermal.column_step != "legacy") {
            out << YAML::Key << "column_step" << YAML::Value << config.thermal.column_step;
            out << YAML::Key << "column_step_passes" << YAML::Value << config.thermal.column_step_passes;
        }
        // Written only when false
        if (!config.thermal.lateral_advisor)
            out << YAML::Key << "lateral_advisor" << YAML::Value << false;
        out << YAML::Key << "seed_anchor_refuse_two_timescale" << YAML::Value << config.thermal.seed_anchor_refuse_two_timescale;
        // Written only when set (the default -1 follows spinup_seed)
        if (config.thermal.analytic_seed_cycles >= 0.0)
            out << YAML::Key << "analytic_seed_cycles" << YAML::Value << config.thermal.analytic_seed_cycles;
        // Written only when the method is not "off"
        if (config.thermal.eq_extrapolation.method != "off") {
            out << YAML::Key << "eq_extrapolation" << YAML::Value << YAML::BeginMap;
            out << YAML::Key << "method"  << YAML::Value << config.thermal.eq_extrapolation.method;
            out << YAML::Key << "order_p" << YAML::Value << config.thermal.eq_extrapolation.order_p;
            out << YAML::Key << "tol_K"   << YAML::Value << config.thermal.eq_extrapolation.tol_K;
            out << YAML::Key << "hold_K"  << YAML::Value << config.thermal.eq_extrapolation.hold_K;
            out << YAML::EndMap;
        }
        out << YAML::Key << "compute_statistics" << YAML::Value << config.thermal.compute_statistics;
        // GPU dispatch keys, written only when not at their defaults
        if (config.thermal.gpu_devices != 1)
            out << YAML::Key << "gpu_devices" << YAML::Value << config.thermal.gpu_devices;
        if (!config.thermal.gpu_device_ids.empty()) {
            out << YAML::Key << "gpu_device_ids" << YAML::Value << YAML::Flow << YAML::BeginSeq;
            for (int id : config.thermal.gpu_device_ids) out << id;
            out << YAML::EndSeq;
        }
        if (config.thermal.gpu_batch_size != 0)
            out << YAML::Key << "gpu_batch_size" << YAML::Value
                << static_cast<long long>(config.thermal.gpu_batch_size);
        if (config.thermal.gpu_inter_batch_pause_ms != 0)
            out << YAML::Key << "gpu_inter_batch_pause_ms" << YAML::Value
                << config.thermal.gpu_inter_batch_pause_ms;
        if (!config.thermal.auto_calibrate_gpu)   // default true, written only when false
            out << YAML::Key << "auto_calibrate_gpu" << YAML::Value
                << config.thermal.auto_calibrate_gpu;
        if (!config.thermal.thermal_inertia_map.empty())
            out << YAML::Key << "thermal_inertia_map" << YAML::Value << config.thermal.thermal_inertia_map;
        if (!config.thermal.h_parameter_map.empty())
            out << YAML::Key << "h_parameter_map" << YAML::Value << config.thermal.h_parameter_map;
        if (config.thermal.use_default_property_map)
            out << YAML::Key << "use_default_property_map" << YAML::Value << config.thermal.use_default_property_map;
        if (config.thermal.property_maps_directory != "data/property_maps")
            out << YAML::Key << "property_maps_directory" << YAML::Value << config.thermal.property_maps_directory;
        out << YAML::Key << "enable_shadow_flux" << YAML::Value << config.thermal.enable_shadow_flux;
        out << YAML::Key << "crater_dd_ratio" << YAML::Value << config.thermal.crater_dd_ratio;
        if (config.thermal.integration_days > 0)
            out << YAML::Key << "integration_days" << YAML::Value << config.thermal.integration_days;
        if (config.thermal.geothermal_heat_flow > 0)
            out << YAML::Key << "geothermal_heat_flow" << YAML::Value << config.thermal.geothermal_heat_flow;
        if (!config.thermal.heat_flow_mask_file.empty())
            out << YAML::Key << "heat_flow_mask_file" << YAML::Value << config.thermal.heat_flow_mask_file;
        if (!config.thermal.heat_flow_mask_file.empty())
            out << YAML::Key << "heat_flow_mask_value" << YAML::Value << config.thermal.heat_flow_mask_value;
        if (!config.thermal.initial_state_file.empty())
            out << YAML::Key << "initial_state_file" << YAML::Value << config.thermal.initial_state_file;
        if (!config.thermal.final_state_file.empty())
            out << YAML::Key << "final_state_file" << YAML::Value << config.thermal.final_state_file;
        if (config.thermal.checkpoint_lookahead_steps != 0)
            out << YAML::Key << "checkpoint_lookahead_steps" << YAML::Value << config.thermal.checkpoint_lookahead_steps;
        // Emitted only when the feature is on, so a round-tripped config does
        // not acquire a resilience knob it never asked for.
        if (config.thermal.batch_checkpoint) {
            out << YAML::Key << "batch_checkpoint" << YAML::Value << config.thermal.batch_checkpoint;
            if (!config.thermal.batch_checkpoint_dir.empty())
                out << YAML::Key << "batch_checkpoint_dir" << YAML::Value << config.thermal.batch_checkpoint_dir;
            out << YAML::Key << "batch_checkpoint_max_gib" << YAML::Value << config.thermal.batch_checkpoint_max_gib;
            if (config.thermal.batch_checkpoint_flush_mib > 0.0)
                out << YAML::Key << "batch_checkpoint_flush_mib" << YAML::Value << config.thermal.batch_checkpoint_flush_mib;
        }
        if (!config.thermal.state_restore_allow_mismatch.empty()) {
            out << YAML::Key << "state_restore_allow_mismatch"
                << YAML::Value << YAML::Flow << YAML::BeginSeq;
            for (const auto& s : config.thermal.state_restore_allow_mismatch)
                out << s;
            out << YAML::EndSeq;
        }
        if (config.thermal.compute_ice_stability) {
            out << YAML::Key << "compute_ice_stability" << YAML::Value << config.thermal.compute_ice_stability;
            out << YAML::Key << "ice_stability" << YAML::Value << YAML::BeginMap;
            const auto& isp = config.thermal.ice_stability;
            out << YAML::Key << "criterion" << YAML::Value << isp.criterion;
            out << YAML::Key << "retention_age_gyr" << YAML::Value << isp.retention_age_gyr;
            out << YAML::Key << "ice_inventory" << YAML::Value << isp.ice_inventory;
            out << YAML::Key << "ice_weight_fraction" << YAML::Value << isp.ice_weight_fraction;
            out << YAML::Key << "grain_density_kgm3" << YAML::Value << isp.grain_density_kgm3;
            // Written only when in force, since writing it would turn on the
            // flux-criterion product when the file is run again
            if (isp.criterion == "flux" || isp.flux_threshold_set)
                out << YAML::Key << "flux_threshold_kgm2s" << YAML::Value << isp.flux_threshold_kgm2s;
            out << YAML::Key << "grain_hop_length_um" << YAML::Value << config.thermal.ice_stability.grain_hop_length_um;
            out << YAML::Key << "geothermal_gradient_K_per_m" << YAML::Value << config.thermal.ice_stability.geothermal_gradient_K_per_m;
            out << YAML::Key << "sublimation_enthalpy_kJmol" << YAML::Value << config.thermal.ice_stability.sublimation_enthalpy_kJmol;
            out << YAML::Key << "n_depth_subsamples" << YAML::Value << config.thermal.ice_stability.n_depth_subsamples;
            out << YAML::EndMap;
        }
        out << YAML::EndMap;

        // Illumination section
        out << YAML::Key << "illumination" << YAML::Value << YAML::BeginMap;
        out << YAML::Key << "include_primary_reflection" << YAML::Value << config.illumination.include_primary_reflection;
        // Written only when not the default "auto"
        if (config.illumination.primary_phase_function != "auto")
            out << YAML::Key << "primary_phase_function" << YAML::Value
                << config.illumination.primary_phase_function;
        if (config.illumination.primary_phase_function_force_any_primary)
            out << YAML::Key << "primary_phase_function_force_any_primary" << YAML::Value << true;
        out << YAML::Key << "use_batch_processing" << YAML::Value << config.illumination.use_batch_processing;
        // Written only when false
        if (!config.illumination.cadence_advisor)
            out << YAML::Key << "cadence_advisor" << YAML::Value << false;
        // Written only when false
        if (!config.illumination.primary_disk_body_cull)
            out << YAML::Key << "primary_disk_body_cull" << YAML::Value << false;
        out << YAML::Key << "use_albedo_map" << YAML::Value << config.illumination.use_albedo_map;
        if (!config.illumination.albedo_map.empty())
            out << YAML::Key << "albedo_map" << YAML::Value << config.illumination.albedo_map;
        out << YAML::Key << "albedo_maps_directory" << YAML::Value << config.illumination.albedo_maps_directory;
        if (!config.illumination.positions_file.empty())
            out << YAML::Key << "positions_file" << YAML::Value << config.illumination.positions_file;
        // GPU keys, written only when not at their defaults
        if (config.illumination.use_gpu)
            out << YAML::Key << "use_gpu" << YAML::Value << config.illumination.use_gpu;
        if (config.illumination.gpu_devices != 1)
            out << YAML::Key << "gpu_devices" << YAML::Value << config.illumination.gpu_devices;
        if (!config.illumination.gpu_device_ids.empty()) {
            out << YAML::Key << "gpu_device_ids" << YAML::Value << YAML::Flow << YAML::BeginSeq;
            for (int id : config.illumination.gpu_device_ids) out << id;
            out << YAML::EndSeq;
        }
        if (config.illumination.gpu_inter_batch_pause_ms != 0)
            out << YAML::Key << "gpu_inter_batch_pause_ms" << YAML::Value
                << config.illumination.gpu_inter_batch_pause_ms;
        if (!config.illumination.bvh_cache_file.empty())
            out << YAML::Key << "bvh_cache_file" << YAML::Value
                << config.illumination.bvh_cache_file;
        if (config.illumination.solar_disk_scheme != "legacy")
            out << YAML::Key << "solar_disk_scheme" << YAML::Value
                << config.illumination.solar_disk_scheme;
        if (config.illumination.solar_limb_darkening != "none")
            out << YAML::Key << "solar_limb_darkening" << YAML::Value
                << config.illumination.solar_limb_darkening;
        if (config.illumination.solar_disk_chord_check_adaptive_n != 0)
            out << YAML::Key << "solar_disk_chord_check_adaptive_n" << YAML::Value
                << config.illumination.solar_disk_chord_check_adaptive_n;
        if (config.illumination.solar_disk_chord_fallback_n != 1024)
            out << YAML::Key << "solar_disk_chord_fallback_n" << YAML::Value
                << config.illumination.solar_disk_chord_fallback_n;
        if (config.illumination.solar_disk_chord_temporal != 0.0)
            out << YAML::Key << "solar_disk_chord_temporal" << YAML::Value
                << config.illumination.solar_disk_chord_temporal;
        if (config.illumination.resolve_occultations)
            out << YAML::Key << "resolve_occultations" << YAML::Value << true;
        out << YAML::EndMap;
        
        // Output section
        out << YAML::Key << "output" << YAML::Value << YAML::BeginMap;
        out << YAML::Key << "directory" << YAML::Value << config.output.directory;
        out << YAML::Key << "format" << YAML::Value << config.output.format;
        out << YAML::Key << "vtk_mode" << YAML::Value << config.output.vtk_mode;
        out << YAML::Key << "include_primary_ir" << YAML::Value << config.output.include_primary_ir;
        if (!config.output.thermal_vtk_file.empty())
            out << YAML::Key << "thermal_vtk_file" << YAML::Value << config.output.thermal_vtk_file;
        if (!config.output.complete_vtk_file.empty())
            out << YAML::Key << "complete_vtk_file" << YAML::Value << config.output.complete_vtk_file;
        if (!config.output.locations_file.empty())
            out << YAML::Key << "locations_file" << YAML::Value << config.output.locations_file;
        if (!config.output.series_output.empty())
            out << YAML::Key << "series_output" << YAML::Value << config.output.series_output;
        if (!config.output.location_data.empty())
            out << YAML::Key << "location_data" << YAML::Value << config.output.location_data;
        if (!config.output.depths_file.empty())
            out << YAML::Key << "depths_file" << YAML::Value << config.output.depths_file;
        if (config.output.skip_time_series)
            out << YAML::Key << "skip_time_series" << YAML::Value << config.output.skip_time_series;
        if (config.output.write_raw_stats)
            out << YAML::Key << "write_raw_stats" << YAML::Value << config.output.write_raw_stats;
        // Depth-map keys, written only when depth maps are on
        if (!config.output.map_depths_m.empty()) {
            out << YAML::Key << "map_depths_m" << YAML::Value << YAML::Flow
                << config.output.map_depths_m;
            out << YAML::Key << "map_depth_snap_to_node" << YAML::Value
                << config.output.map_depth_snap_to_node;
            out << YAML::Key << "map_depth_stats" << YAML::Value << YAML::Flow
                << config.output.map_depth_stats;
        }
        if (config.output.skip_mesh)
            out << YAML::Key << "skip_mesh" << YAML::Value << config.output.skip_mesh;
        out << YAML::EndMap;

        // Advanced section
        out << YAML::Key << "advanced" << YAML::Value << YAML::BeginMap;
        out << YAML::Key << "verbose" << YAML::Value << config.advanced.verbose;
        out << YAML::EndMap;
        
        out << YAML::EndMap;
        
        std::ofstream fout(filename);
        if (!fout) {
            last_error_ = "Cannot open file for writing: " + filename;
            return false;
        }
        fout << out.c_str();
        return true;
        
    } catch (const std::exception& e) {
        last_error_ = std::string("Error saving config: ") + e.what();
        return false;
    }
}

#else

// Builds without yaml-cpp: loading and saving fail, and engine_env is not applied
int lastUnknownConfigKeyCount() { return 0; }
SimulationConfig ConfigParser::loadFromYAML(const std::string& filename) {
    last_error_ = "YAML support not available. Please install yaml-cpp library.";
    throw std::runtime_error(last_error_);
}

// Without yaml-cpp the engine_env block cannot be read, and a warning states
// that none of it is applied
int ConfigParser::applyEngineEnv(const std::string& filename) {
    std::cerr << "[engine_env] WARNING: this build has no YAML support, so any "
                 "engine_env block in " << filename << " is NOT applied. "
                 "Export those variables yourself (or use "
                 "scripts/ptm_run_with_engine_env.py)." << std::endl;
    return 0;
}

bool ConfigParser::saveToYAML(const std::string& filename, const SimulationConfig& config) {
    last_error_ = "YAML support not available. Please install yaml-cpp library.";
    return false;
}

#endif // HAVE_YAML_CPP

void ConfigParser::overrideFromCommandLine(SimulationConfig& config, int argc, char** argv) {
    // An option that needs a value and is the last argument is ignored, as is
    // any unrecognized option. Numbers are converted with std::stod/std::stoi,
    // which throw on text that is not a number.
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        
        // Time parameters
        if (arg == "--start" && i + 1 < argc) {
            config.time.start_time = argv[++i];
        } else if (arg == "--duration" && i + 1 < argc) {
            config.time.duration_days = std::stod(argv[++i]);
        } else if (arg == "--timesteps" && i + 1 < argc) {
            config.time.timesteps = std::stoi(argv[++i]);
        } else if ((arg == "--body" || arg == "-b") && i + 1 < argc) {
            config.time.body = argv[++i];
        }
        // Mesh parameters
        else if (arg == "--resolution" && i + 1 < argc) {
            config.mesh.resolution = std::stoi(argv[++i]);
        } else if (arg == "--mesh-file" && i + 1 < argc) {
            config.mesh.import_file = argv[++i];
        } else if (arg == "--occluder-file" && i + 1 < argc) {
            config.mesh.occluder_file = argv[++i];
        } else if (arg == "--mesh-scale" && i + 1 < argc) {
            config.mesh.scale_factor = std::stod(argv[++i]);
        } else if (arg == "--export-basic-mesh") {
            config.mesh.export_basic = true;
        }
        // Thermal parameters
        else if (arg == "--thermal-mesh") {
            config.thermal.run_thermal_mesh = true;
        } else if (arg == "--thermal-threads" && i + 1 < argc) {
            config.thermal.threads = std::stoi(argv[++i]);
        } else if (arg == "--equilibration-orbits" && i + 1 < argc) {
            config.thermal.equilibration_orbits = std::stod(argv[++i]);
        } else if (arg == "--equilibration-steps-per-day" && i + 1 < argc) {
            config.thermal.equilibration_steps_per_day = std::stod(argv[++i]);
        } else if (arg == "--equilibration-samples-per-diurnal" && i + 1 < argc) {
            config.thermal.equilibration_samples_per_diurnal_cycle = std::stod(argv[++i]);
        } else if (arg == "--equilibration-cycles" && i + 1 < argc) {
            config.thermal.equilibration_cycles = std::stoi(argv[++i]);
        } else if (arg == "--no-statistics") {
            config.thermal.compute_statistics = false;
        } else if (arg == "--thermal-inertia-map" && i + 1 < argc) {
            config.thermal.thermal_inertia_map = argv[++i];
        } else if (arg == "--h-parameter-map" && i + 1 < argc) {
            config.thermal.h_parameter_map = argv[++i];
        } else if (arg == "--use-default-property-map") {
            config.thermal.use_default_property_map = true;
        } else if (arg == "--property-maps-directory" && i + 1 < argc) {
            config.thermal.property_maps_directory = argv[++i];
        } else if (arg == "--shadow-flux") {
            config.thermal.enable_shadow_flux = true;
        } else if (arg == "--crater-dd-ratio" && i + 1 < argc) {
            config.thermal.crater_dd_ratio = std::stod(argv[++i]);
        } else if (arg == "--thermal-debug") {
            config.thermal.debug = true;
        } else if (arg == "--thermal-debug-lat" && i + 1 < argc) {
            config.thermal.debug_lat_threshold = std::stod(argv[++i]);
        } else if (arg == "--thermal-m" && i + 1 < argc) {
            config.thermal.grid_m = std::stoi(argv[++i]);
        } else if (arg == "--thermal-n" && i + 1 < argc) {
            config.thermal.grid_n = std::stoi(argv[++i]);
        } else if (arg == "--thermal-b" && i + 1 < argc) {
            config.thermal.grid_b = std::stoi(argv[++i]);
        } else if (arg == "--geothermal-heat-flow" && i + 1 < argc) {
            config.thermal.geothermal_heat_flow = std::stod(argv[++i]);
        } else if (arg == "--heat-flow-mask" && i + 1 < argc) {
            config.thermal.heat_flow_mask_file = argv[++i];
        } else if (arg == "--heat-flow-mask-value" && i + 1 < argc) {
            config.thermal.heat_flow_mask_value = std::stod(argv[++i]);
        }
        // Illumination parameters
        else if (arg == "--no-primary-reflection") {
            config.illumination.include_primary_reflection = false;
        } else if (arg == "--no-batch") {
            config.illumination.use_batch_processing = false;
        } else if (arg == "--no-albedo-map") {
            config.illumination.use_albedo_map = false;
        } else if (arg == "--albedo-map" && i + 1 < argc) {
            config.illumination.albedo_map = argv[++i];
        } else if (arg == "--albedo-maps-directory" && i + 1 < argc) {
            config.illumination.albedo_maps_directory = argv[++i];
        } else if (arg == "--positions" && i + 1 < argc) {
            config.illumination.positions_file = argv[++i];
        }
        // Output parameters
        else if (arg == "--output" && i + 1 < argc) {
            config.output.directory = argv[++i];
        } else if (arg == "--output-format" && i + 1 < argc) {
            config.output.format = argv[++i];
        } else if (arg == "--vtk-mode" && i + 1 < argc) {
            config.output.vtk_mode = argv[++i];
        } else if (arg == "--include-primary-ir") {
            config.output.include_primary_ir = true;
        } else if (arg == "--locations" && i + 1 < argc) {
            config.output.locations_file = argv[++i];
        }
        // Generic body parameters
        else if (arg == "--generic-body-config" && i + 1 < argc) {
            config.generic_body.config_file = argv[++i];
        } else if (arg == "--ephemeris-source" && i + 1 < argc) {
            config.generic_body.ephemeris_source = argv[++i];
        } else if (arg == "--body-radius" && i + 1 < argc) {
            config.generic_body.radius_km = std::stod(argv[++i]);
        } else if (arg == "--orbit-sma" && i + 1 < argc) {
            config.generic_body.semi_major_axis_au = std::stod(argv[++i]);
        } else if (arg == "--orbit-ecc" && i + 1 < argc) {
            config.generic_body.eccentricity = std::stod(argv[++i]);
        } else if (arg == "--orbit-inc" && i + 1 < argc) {
            config.generic_body.inclination_deg = std::stod(argv[++i]);
        } else if (arg == "--orbit-lan" && i + 1 < argc) {
            config.generic_body.lon_ascending_node_deg = std::stod(argv[++i]);
        } else if (arg == "--orbit-argp" && i + 1 < argc) {
            config.generic_body.arg_perihelion_deg = std::stod(argv[++i]);
        } else if (arg == "--orbit-ma" && i + 1 < argc) {
            config.generic_body.mean_anomaly_deg = std::stod(argv[++i]);
        } else if (arg == "--orbit-epoch" && i + 1 < argc) {
            config.generic_body.orbital_epoch = argv[++i];
        } else if (arg == "--spin-period" && i + 1 < argc) {
            config.generic_body.spin_period_hours = std::stod(argv[++i]);
        } else if (arg == "--spin-pole-ra" && i + 1 < argc) {
            config.generic_body.pole_ra_deg = std::stod(argv[++i]);
        } else if (arg == "--spin-pole-dec" && i + 1 < argc) {
            config.generic_body.pole_dec_deg = std::stod(argv[++i]);
        } else if (arg == "--chi" && i + 1 < argc) {
            config.generic_body.chi = std::stod(argv[++i]);
        }
        // Advanced parameters
        else if (arg == "--verbose") {
            config.advanced.verbose = true;
        }
    }
}

bool ConfigParser::generateTemplate(const std::string& filename) {
    // The template text is written as literal lines. It is not generated from
    // the struct defaults in config_parser.h, so it must be edited when a
    // default changes.
    std::ofstream out(filename);
    if (!out) {
        std::cerr << "Cannot create file: " << filename << std::endl;
        return false;
    }
    
    out << "# PTM3D Simulation Configuration Template\n";
    out << "# This file contains all available configuration parameters\n";
    out << "# with their default values and descriptions.\n\n";
    
    out << "# ========== Simulation Parameters ==========\n";
    out << "simulation:\n";
    out << "  start_time: \"2025-01-01T00:00:00\"  # ISO 8601 format\n";
    out << "  start_time_offset_seconds: 0.0      # ET-seconds offset applied after start_time is\n";
    out << "                                      # resolved (chunked runs use it so a window\n";
    out << "                                      # boundary is exact in ET, not in UTC)\n";
    out << "  duration_days: 3.55                # Simulation duration\n";
    out << "  timesteps: 72                       # Number of output timesteps\n";
    out << "  body: \"Europa\"                      # Target body (Europa, Moon, Mercury, etc.)\n";
    out << "  spice_coverage_strict: false        # true = REFUSE when the loaded SPK does not span\n";
    out << "                                      # the run window (spin-up included); false = warn\n";
    out << "                                      # and run on the Keplerian fallback\n\n";
    
    out << "# ========== Mesh Configuration ==========\n";
    out << "mesh:\n";
    out << "  resolution: 5                       # Global mesh resolution\n";
    out << "  import_file: \"\"                     # Import custom mesh (OBJ, PLY, VTK)\n";
    out << "  occluder_file: \"\"                   # Optional occluder-only ring/annulus PLY (shadow ray-tracing only; not solved/output)\n";
    out << "  scale_factor: 1.0                   # Scaling for imported meshes\n";
    out << "  export_basic: false                 # Export basic mesh to VTK\n";
    out << "  use_topographic: false              # Use pre-computed topographic mesh\n";
    out << "  topo_directory: \"\"                  # Directory containing topographic meshes\n";
    out << "                                      # (default: data/topo, with per-body subdir)\n\n";
    
    out << "# ========== Thermal Model ==========\n";
    out << "thermal:\n";
    out << "  run_thermal_mesh: true              # Run thermal model\n";
    out << "  threads: 0                          # Number of threads (0=auto)\n";
    out << "  equilibration_orbits: 10            # INTEGRATED day/night cycles of spin-up (all paths)\n";
    out << "  equilibration_steps_per_day: -1     # Explicit eq cadence (steps/Earth-day); -1 = auto\n";
    out << "  equilibration_samples_per_diurnal_cycle: 120  # Accuracy target when eq_steps_per_day<=0\n";
    out << "                                      # Calibrated on Moon ico3 vs legacy reference:\n";
    out << "                                      #   120 -> ~4 K max err (Balanced, default)\n";
    out << "                                      #   240 -> ~3 K max err (High accuracy)\n";
    out << "                                      #    30 -> ~7 K max err (Fast)\n";
    out << "                                      #   <=0 -> legacy (match output cadence)\n";
    out << "  # equilibration_cycles: 2           # Replays of the eq forcing block (GPU solver only).\n";
    out << "  # equilibration_target_K: 0.1        # accuracy the spin-up ESTIMATE targets, and the bar the\n";
    out << "                                      # retrospective certificate must clear.\n";
    out << "  # equilibration_stop_on_certificate: false   # end the analytic pre-conditioner when the\n";
    out << "                                      # certificate reaches equilibration_target_K instead of at a\n";
    out << "                                      # fixed cycle count. DEFAULT false. CPU SIMD batch path only;\n";
    out << "                                      # the other solver paths refuse to start with it set.\n";
    out << "                                      # The block is equilibration_orbits / cycles long, so\n";
    out << "                                      # the INTEGRATED spin-up stays equilibration_orbits and\n";
    out << "                                      # only the flux RAM and illumination cost fall (by N).\n";
    out << "                                      # Unset = 1. Before 2026-08-11 the default was 2 and\n";
    out << "                                      # the integrated total was cycles x orbits.\n";
    out << "  # eq_extrapolation:                  # Pass-stride RRE on the equilibration state. DEFAULT OFF.\n";
    out << "  #   method: off                      #   off | rre\n";
    out << "  #   order_p: 4                       #   3 or 4; needs equilibration_cycles >= order_p + 1\n";
    out << "  #   tol_K: 0.5                       #   certificate reporting threshold (state ships regardless)\n";
    out << "  #   hold_K: 1.0e-3                   #   hold a layer whose last-pass increment is below this (K)\n";
    out << "  compute_statistics: true            # Compute temperature statistics\n";
    out << "  compute_ice_stability: false        # Ice stability: depth of the ice table after an age (statistics/ice_depth.bin)\n";
    out << "  ice_stability:\n";
    out << "    criterion: retention              # retention (default) | flux (legacy: statistics/ice_depth_flux.bin)\n";
    out << "    retention_age_gyr: 1.0            # age over which ice is lost from the column\n";
    out << "    ice_inventory: pore_filling       # pore_filling | weight_fraction (initial ice in each layer)\n";
    out << "    ice_weight_fraction: 0.056        # weight_fraction only (LCROSS 5.6 wt%)\n";
    out << "    grain_density_kgm3: -1.0          # regolith grain density; -1 = the body's (Moon, Mercury 3100); a generic body must set it\n";
    out << "    # flux_threshold_kgm2s: 3.0e-14   # flux criterion J0: ~1 m of ice per Gyr (114.4 K); setting it also writes ice_depth_flux.bin\n";
    out << "    grain_hop_length_um: 75.0         # ell, vapor transport length (regolith grain diameter)\n";
    out << "    geothermal_gradient_K_per_m: 0.0  # extra g on top of solver T(z); 0 = trust solver\n";
    out << "    sublimation_enthalpy_kJmol: 51.058 # Q (Schorghofer Eq. 4)\n";
    out << "    n_depth_subsamples: -1            # -1 = use every native depth node\n";
    out << "  thermal_inertia_map: \"\"             # Path to per-face TI map (binary float32, n_faces values)\n";
    out << "  h_parameter_map: \"\"                 # Path to per-face H-parameter map (alternative to TI map)\n";
    out << "  use_default_property_map: false     # Auto-discover bundled icosphere map for the body\n";
    out << "  property_maps_directory: \"data/property_maps\"  # Root for bundled maps (<dir>/<body>/...)\n";
    out << "  enable_shadow_flux: false           # Enable crater flux enhancement\n";
    out << "  crater_dd_ratio: 8.0                # Crater diameter/depth ratio\n";
    out << "  integration_days: -1                # Integration window (-1=use output window)\n";
    out << "  integration_steps: -1               # Integration steps (-1=auto)\n";
    out << "  integration_offset_days: 0.0        # Offset for integration window\n";
    out << "  integration_offset_steps: 0         # Offset steps for integration\n";
    out << "  checkpoint_lookahead_steps: 0       # Extra output steps integrated past the export window,\n";
    out << "                                      # so final_state_file lands on the NEXT window's first\n";
    out << "                                      # epoch (chunked runs set 1; not exported, not reduced)\n";
    out << "  state_restore_allow_mismatch: []    # Per-field opt-out for the checkpoint identity guards:\n";
    out << "                                      # depth_grid mesh config body grid_m grid_n grid_b\n";
    out << "                                      # refgrid_H epoch. Names one clause and makes it a\n";
    out << "                                      # warning instead of a refusal; there is no blanket force\n\n";
    
    out << "# ========== Illumination ==========\n";
    out << "illumination:\n";
    out << "  include_primary_reflection: true    # Include reflected sunlight from primary\n";
    out << "  primary_phase_function: auto        # auto | lambert | earth_empirical (primary's phase law;\n";
    out << "                                      # auto = earth_empirical for Earth, lambert otherwise)\n";
    out << "  use_batch_processing: true          # Use SIMD batch processing\n";
    out << "  use_albedo_map: true                 # Auto-discover spatially-varying albedo maps\n";
    out << "  albedo_map: \"\"                      # Custom albedo map (FITS)\n";
    out << "  albedo_maps_directory: \"data/albedo_maps\"  # Albedo maps directory\n";
    out << "  positions_file: \"\"                  # Body positions file\n\n";
    
    out << "# ========== Output Configuration ==========\n";
    out << "output:\n";
    out << "  directory: \"output\"                 # Output directory\n";
    out << "  format: \"binary\"                    # Output format (binary or vtk)\n";
    out << "  vtk_mode: \"both\"                    # VTK mode (thermal, complete, both)\n";
    out << "  include_primary_ir: false           # Include primary IR in VTK\n";
    out << "  thermal_vtk_file: \"\"                # Custom thermal VTK filename\n";
    out << "  complete_vtk_file: \"\"               # Custom complete VTK filename\n";
    out << "  locations_file: \"\"                  # Specific lat/lon points file\n";
    out << "  depths_file: \"\"                     # Optional depths file (m); write per-location depth series\n";
    out << "  series_output: \"\"                   # Location time series output filename\n";
    out << "  location_data: \"\"                   # Custom location data\n";
    out << "  skip_time_series: false             # Skip per-step binary files (saves disk; statistics still computed)\n";
    out << "  write_raw_stats: false              # Write merge-friendly raw stats (statistics/_raw/*.bin) for chunked runs\n";
    out << "  map_depths_m: []                    # Mesh-wide temperature maps AT DEPTH (m). [] = off (byte-neutral)\n";
    out << "  map_depth_snap_to_node: true        # Snap each depth to the nearest grid node (off-node interpolation costs ~0.195 K at A=160 K)\n";
    out << "  map_depth_stats: [avg, max, min]    # Which statistics to write per depth\n";
    out << "  skip_mesh: false                    # Skip writing mesh.ply (used by chunked workflow on chunks 1+)\n\n";

    out << "# ========== Advanced Options ==========\n";
    out << "advanced:\n";
    out << "  verbose: false                      # Verbose output\n";
    out << "  default_visible_albedo: -1.0        # Override albedo (-1=use planet default)\n";
    out << "  chi: -1.0                           # Radiative conductivity parameter (-1=use default 2.7)\n";
    
    std::cout << "Template configuration file created: " << filename << std::endl;
    return true;
}

bool ConfigParser::validate(const SimulationConfig& config) {
    // Every failed check prints an error and the checks continue, so all
    // problems are listed in one pass
    bool valid = true;
    
    // Validate time parameters
    if (config.time.duration_days <= 0) {
        std::cerr << "Error: duration_days must be positive" << std::endl;
        valid = false;
    }
    if (config.time.timesteps <= 0) {
        std::cerr << "Error: timesteps must be positive" << std::endl;
        valid = false;
    }
    
    // Validate mesh parameters
    if (config.mesh.resolution < 1) {
        std::cerr << "Error: mesh resolution must be >= 1" << std::endl;
        valid = false;
    }
    if (config.mesh.scale_factor <= 0) {
        std::cerr << "Error: mesh scale_factor must be positive" << std::endl;
        valid = false;
    }
    
    // Validate thermal parameters
    if (config.thermal.threads < 0) {
        std::cerr << "Error: thermal threads cannot be negative (use 0 for auto)" << std::endl;
        valid = false;
    }
    if (config.thermal.equilibration_orbits < 0.0) {
        std::cerr << "Error: equilibration_orbits cannot be negative" << std::endl;
        valid = false;
    }
    // equilibration_cycles: -1 (unset, one pass) or >= 1
    if (config.thermal.equilibration_cycles != -1 &&
        config.thermal.equilibration_cycles < 1) {
        std::cerr << "Error: equilibration_cycles must be >= 1 "
                     "(or -1 for the solver default); got "
                  << config.thermal.equilibration_cycles << std::endl;
        valid = false;
    }
    // Spin-up seed and anchor, lateral conduction, coupling iterations,
    // Anderson acceleration and the other enumerated thermal keys. An
    // unrecognized name is an error, not a fallback to the default, since the
    // seed can change temperatures of shadowed columns by tens of kelvin.
    {
        thermal::EqSeedMode dummy;
        if (!thermal::parseEqSeedMode(config.thermal.spinup_seed, dummy)) {
            std::cerr << "Error: thermal.spinup_seed must be 'physical' or "
                         "'legacy'; got '" << config.thermal.spinup_seed << "'"
                      << std::endl;
            valid = false;
        }
        if (config.thermal.lateral_conduction &&
            (config.thermal.lateral_picard < 0 || config.thermal.lateral_picard > 4 ||
             (config.thermal.lateral_picard > 0 && config.thermal.lateral_scheme != "monolithic"))) {
            std::cerr << "Error: thermal.lateral_picard must be in [0, 4] and needs lateral_scheme: monolithic; got "
                      << config.thermal.lateral_picard << " with scheme '" << config.thermal.lateral_scheme << "'" << std::endl;
            valid = false;
        }
        if (config.thermal.lateral_conduction && config.thermal.lateral_scheme != "balanced" &&
            config.thermal.lateral_scheme != "monolithic") {
            std::cerr << "Error: thermal.lateral_scheme must be 'balanced' or 'monolithic'; got '"
                      << config.thermal.lateral_scheme << "'" << std::endl;
            valid = false;
        }
        if (config.radiation.min_coupling_iterations < 0 ||
            (config.radiation.min_coupling_iterations > config.radiation.max_coupling_iterations)) {
            std::cerr << "Error: radiation.min_coupling_iterations must be in [0, max_coupling_iterations]; got "
                      << config.radiation.min_coupling_iterations << std::endl;
            valid = false;
        }
        if (config.radiation.anderson_acceleration &&
            !(config.radiation.anderson_depth >= 0 && config.radiation.anderson_depth <= 16 &&
              config.radiation.anderson_tikhonov >= 0.0)) {
            std::cerr << "Error: radiation.anderson_depth must be in [0, 16] and anderson_tikhonov >= 0; got "
                      << config.radiation.anderson_depth << ", " << config.radiation.anderson_tikhonov << std::endl;
            valid = false;
        }
        if (config.thermal.lateral_conduction &&
            !(config.thermal.lateral_cg_rel_tol > 0.0 && config.thermal.lateral_cg_rel_tol <= 1e-8)) {
            std::cerr << "Error: thermal.lateral_cg_rel_tol must be in (0, 1e-8] (an unconverged lateral "
                         "solve stops the run, and 1e-8 is the loosest tolerance allowed); got "
                      << config.thermal.lateral_cg_rel_tol << std::endl;
            valid = false;
        }
        if (config.thermal.seed_indirect != "off" && config.thermal.seed_indirect != "series"
                && config.thermal.seed_indirect != "mean") {
            std::cerr << "Error: thermal.seed_indirect must be 'off', 'series' or "
                         "'mean'; got '" << config.thermal.seed_indirect << "'" << std::endl;
            valid = false;
        }
        if (config.thermal.seed_seasonal != "auto" && config.thermal.seed_seasonal != "on"
                && config.thermal.seed_seasonal != "off") {
            std::cerr << "Error: thermal.seed_seasonal must be 'auto', 'on' or 'off'; got '"
                      << config.thermal.seed_seasonal << "'" << std::endl;
            valid = false;
        }
        if (config.thermal.seed_seasonal_phases < 4 || config.thermal.seed_seasonal_phases > 64 ||
            config.thermal.seed_seasonal_samples < 8 || config.thermal.seed_seasonal_samples > 480) {
            std::cerr << "Error: thermal.seed_seasonal_phases must be in [4, 64] and "
                         "seed_seasonal_samples in [8, 480]" << std::endl;
            valid = false;
        }
        if (!(config.thermal.seed_seasonal_min_correction_K >= 0.0) || !(config.thermal.seed_seasonal_window_days >= 0.0)) {
            std::cerr << "Error: thermal.seed_seasonal_min_correction_K and seed_seasonal_window_days must be >= 0" << std::endl;
            valid = false;
        }
        if (config.thermal.gpu_rethermal != "seed_series" && config.thermal.gpu_rethermal != "resume") {
            std::cerr << "Error: thermal.gpu_rethermal must be 'seed_series' or 'resume'; got '"
                      << config.thermal.gpu_rethermal << "'" << std::endl;
            valid = false;
        }
        if (config.thermal.eq_indirect_subcycle != "phase" && config.thermal.eq_indirect_subcycle != "whole_cycle"
                && config.thermal.eq_indirect_subcycle != "legacy") {
            std::cerr << "Error: thermal.eq_indirect_subcycle must be 'phase', 'whole_cycle' or 'legacy'; got '"
                      << config.thermal.eq_indirect_subcycle << "'" << std::endl;
            valid = false;
        }
        if (config.thermal.gpu_flux_forcing != "interpolate" && config.thermal.gpu_flux_forcing != "hold") {
            std::cerr << "Error: thermal.gpu_flux_forcing must be 'interpolate' or 'hold'; got '"
                      << config.thermal.gpu_flux_forcing << "'" << std::endl;
            valid = false;
        }
        if (config.thermal.gpu_column_precision != "float32" &&
            config.thermal.gpu_column_precision != "compensated") {
            std::cerr << "Error: thermal.gpu_column_precision must be 'float32' or 'compensated'; got '"
                      << config.thermal.gpu_column_precision << "'" << std::endl;
            valid = false;
        }
        if (config.thermal.seed_window != "auto" && config.thermal.seed_window != "eq_span"
                && config.thermal.seed_window != "legacy") {
            std::cerr << "Error: thermal.seed_window must be 'auto', 'eq_span' or 'legacy'; got '"
                      << config.thermal.seed_window << "'" << std::endl;
            valid = false;
        }
        thermal::EqSeedAnchor dummy_anchor;
        if (!thermal::parseEqSeedAnchor(config.thermal.seed_anchor, dummy_anchor)) {
            std::cerr << "Error: thermal.seed_anchor must be 'lumped' or "
                         "'warm'; got '" << config.thermal.seed_anchor << "'"
                      << std::endl;
            valid = false;
        }
    }
    if (config.thermal.analytic_seed_cycles < -1.0) {
        std::cerr << "Error: thermal.analytic_seed_cycles must be >= 0 "
                     "(or -1 to follow thermal.spinup_seed); got "
                  << config.thermal.analytic_seed_cycles << std::endl;
        valid = false;
    }
    // eq_extrapolation: method off or rre. With rre, order_p >= 3 (order 2
    // makes the error larger than plain cycling), tol_K > 0 and hold_K > 0.
    // A bad value is an error, never replaced by one that runs.
    {
        const auto& ex = config.thermal.eq_extrapolation;
        if (ex.method != "off" && ex.method != "rre") {
            std::cerr << "Error: thermal.eq_extrapolation.method must be 'off' or 'rre'; got '"
                      << ex.method << "'" << std::endl;
            valid = false;
        }
        if (ex.method == "rre") {
            if (ex.order_p < 3) {
                std::cerr << "Error: thermal.eq_extrapolation.order_p must be >= 3; got "
                          << ex.order_p << ". order_p=2 makes the worst-column error "
                             "larger than plain 2-pass cycling: "
                             "the seed sits outside the linear regime and a "
                             "degree-1 annihilator cannot remove it. The value is not "
                             "raised automatically." << std::endl;
                valid = false;
            }
            if (ex.tol_K <= 0.0) {
                std::cerr << "Error: thermal.eq_extrapolation.tol_K must be > 0; got "
                          << ex.tol_K << std::endl;
                valid = false;
            }
            if (!(ex.hold_K > 0.0)) {
                std::cerr << "Error: thermal.eq_extrapolation.hold_K must be > 0; got "
                          << ex.hold_K << std::endl;
                valid = false;
            }
        }
    }
    // equilibration_steps_per_day: -1 (unset: the cadence comes from
    // equilibration_samples_per_diurnal_cycle when that is > 0, otherwise it
    // is the output cadence) or > 0
    if (config.thermal.equilibration_steps_per_day != -1.0 &&
        config.thermal.equilibration_steps_per_day <= 0.0) {
        std::cerr << "Error: equilibration_steps_per_day must be > 0 "
                     "(or -1 to take it from equilibration_samples_per_diurnal_cycle, or from the output cadence when that key is also <= 0); got "
                  << config.thermal.equilibration_steps_per_day << std::endl;
        valid = false;
    }

    // Per-face property maps: an H map and a thermal-inertia map are mutually
    // exclusive, since the model is parameterized on H and takes one source
    if (!config.thermal.h_parameter_map.empty() &&
        !config.thermal.thermal_inertia_map.empty()) {
        std::cerr << "Error: cannot set both h_parameter_map and "
                     "thermal_inertia_map (choose one)\n";
        valid = false;
    }

    // Validate output format
    if (config.output.format != "binary" && config.output.format != "vtk") {
        std::cerr << "Error: output format must be 'binary' or 'vtk'" << std::endl;
        valid = false;
    }
    
    // Validate VTK mode
    if (config.output.vtk_mode != "thermal" &&
        config.output.vtk_mode != "complete" &&
        config.output.vtk_mode != "both") {
        std::cerr << "Error: vtk_mode must be 'thermal', 'complete', or 'both'" << std::endl;
        valid = false;
    }

    return valid;
}

} // namespace ptm