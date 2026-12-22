/**
 * @file test_config_shape.cpp
 * @brief Tests the list-shape checks and the lateral-scheme default of ConfigParser::loadFromYAML.
 *
 * Each case writes a small YAML file and loads it. A list-valued key written
 * as a scalar or a map must fail to load, and the message must contain the
 * listed phrases. Every valid spelling (a list, the block form, an empty list,
 * null, an absent key) must load to the expected values. The program prints
 * one line per check and passes, with exit status 0, only if every check
 * holds. Run as ./build/bin/test_config_shape.
 */

#include "config_parser.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

int g_checks = 0;  ///< Checks run
int g_failed = 0;  ///< Checks failed

/// Count one check and print ok or FAIL with its description.
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) {
        std::cout << "  ok    " << what << "\n";
    } else {
        ++g_failed;
        std::cout << "  FAIL  " << what << "\n";
    }
}

// Scratch YAML files in one temporary directory, removed when the test ends
std::string g_dir;
std::vector<std::string> g_temps;

/// Create the scratch directory under /tmp on first use, and return it. Exits with status 2 on failure.
std::string scratchDir() {
    if (!g_dir.empty()) return g_dir;
    char tmpl[] = "/tmp/ptm_config_shape_XXXXXX";
    const char* made = ::mkdtemp(tmpl);
    if (!made) {
        std::cerr << "could not create a scratch directory\n";
        std::exit(2);
    }
    g_dir = made;
    return g_dir;
}

/// Write body to a new numbered YAML file in the scratch directory and return its path.
std::string writeConfig(const std::string& body) {
    const std::string path = scratchDir() + "/case" +
                             std::to_string(g_temps.size()) + ".yaml";
    std::ofstream out(path);
    out << body;
    out.close();
    g_temps.push_back(path);
    return path;
}

/// Remove the scratch files and directory.
void cleanup() {
    for (const auto& p : g_temps) ::remove(p.c_str());
    if (!g_dir.empty()) ::rmdir(g_dir.c_str());
}

/// Result of one load: whether it threw, the message, and the parsed configuration.
/// loadFromYAML prefixes the message ("Error loading config: "), so checks match a substring.
struct Load {
    bool threw = false;
    std::string message;
    ptm::SimulationConfig config;
};

/// Write body to a scratch file and load it with ConfigParser::loadFromYAML.
Load load(const std::string& body) {
    Load result;
    const std::string path = writeConfig(body);
    try {
        ptm::ConfigParser parser;
        result.config = parser.loadFromYAML(path);
    } catch (const std::exception& e) {
        result.threw = true;
        result.message = e.what();
    }
    return result;
}

/// True if the load's message contains needle.
bool says(const Load& load, const std::string& needle) {
    return load.message.find(needle) != std::string::npos;
}

/**
 * @brief Check that body fails to load and that the message contains every needle.
 *
 * The file is loaded once and each needle is a separate check.
 *
 * @param body     YAML text
 * @param needles  Phrases the message must contain
 * @param what     Description printed with the checks
 */
void refuses(const std::string& body,
             std::initializer_list<const char*> needles,
             const std::string& what) {
    const Load r = load(body);
    if (!r.threw) {
        ++g_checks;
        ++g_failed;
        std::cout << "  FAIL  " << what << " -- the config was ACCEPTED\n";
        return;
    }
    check(true, what);
    std::cout << "        -> " << r.message << "\n";
    for (const char* needle : needles) {
        check(says(r, needle),
              what + " -- the message names '" + needle + "'");
    }
}

}  // namespace

int main() {
    std::cout << "test_config_shape -- YAML list keys that are not lists\n";

    // [1] output.map_depths_m: a scalar, a quoted list and a map fail, the value
    // is quoted back safely, valid spellings parse
    std::cout << "\n[1] output.map_depths_m\n";
    refuses("output:\n  map_depths_m: 0.05\n",
            {"must be a YAML LIST",              // the shape expected
             "map_depths_m: [0.05, 0.25]",       // the edit that fixes it
             "(0.05)"},                          // the value it was given
            "a bare scalar depth is refused");
    refuses("output:\n  map_depths_m: \"0.05, 0.25\"\n", {"must be a YAML LIST"},
            "a QUOTED list is one scalar, and is refused too");
    refuses("output:\n  map_depths_m:\n    a: 1\n", {"a mapping"},
            "a mapping is refused and named as one");
    {
        // The quoted value must have control characters replaced and be cut
        // after 60 characters
        const Load r = load("output:\n  map_depths_m: \"\\e[31mred\"\n");
        check(r.threw && r.message.find('\x1b') == std::string::npos &&
                  says(r, "?[31mred"),
              "a control character in the offending value is neutralized, not "
              "written to the console");
        const Load r2 = load(
            "output:\n  map_depths_m: "
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n");
        check(r2.threw && says(r2, "aaa...") &&
                  r2.message.find(std::string(61, 'a')) == std::string::npos,
              "an over-long value is truncated rather than pasted in whole");
    }

    {
        const Load r = load("output:\n  map_depths_m: [0.05, 0.25]\n");
        check(!r.threw && r.config.output.map_depths_m.size() == 2 &&
                  r.config.output.map_depths_m[0] == 0.05 &&
                  r.config.output.map_depths_m[1] == 0.25,
              "a real list still parses to its two depths");
    }
    {
        const Load r = load("output:\n  map_depths_m:\n    - 0.0\n    - 0.5\n");
        check(!r.threw && r.config.output.map_depths_m.size() == 2 &&
                  r.config.output.map_depths_m[0] == 0.0 &&
                  r.config.output.map_depths_m[1] == 0.5,
              "the block form still parses");
    }
    {
        const Load r = load("output:\n  map_depths_m: []\n");
        check(!r.threw && r.config.output.map_depths_m.empty(),
              "an EMPTY list is accepted -- it is how the product is off");
    }
    {
        // The key with nothing after it is a null node and must mean the same as []
        const Load r = load("output:\n  map_depths_m:\n");
        check(!r.threw && r.config.output.map_depths_m.empty(),
              "a NULL value means off, exactly as [] does");
    }
    {
        const Load r = load("output:\n  directory: out\n");
        check(!r.threw && r.config.output.map_depths_m.empty(),
              "an ABSENT key is off, and is not a refusal");
    }

    // [2] output.map_depth_stats: a scalar fails, valid spellings parse, the
    // default is kept when the key is absent
    std::cout << "\n[2] output.map_depth_stats\n";
    refuses("output:\n  map_depth_stats: avg\n",
            {"must be a YAML LIST",
             "map_depth_stats: [avg, max, min]",
             "(avg)"},
            "a bare scalar statistic is refused");
    {
        // A file that names a statistic must not be told its list is empty
        const Load r = load("output:\n  map_depth_stats: avg\n");
        check(r.threw && !says(r, "output.map_depth_stats is empty"),
              "the refusal no longer DIAGNOSES a named statistic as an empty list");
    }
    {
        const Load r = load("output:\n  map_depth_stats: [avg, min]\n");
        check(!r.threw && r.config.output.map_depth_stats.size() == 2 &&
                  r.config.output.map_depth_stats[0] == "avg" &&
                  r.config.output.map_depth_stats[1] == "min",
              "a real list still parses to its two statistics");
    }
    {
        // A null statistic list loads as empty. The depth-map plan reports an
        // empty list later, where that message is correct.
        const Load r = load("output:\n  map_depth_stats:\n");
        check(!r.threw && r.config.output.map_depth_stats.empty(),
              "a NULL statistic list parses to empty and is left to the plan");
    }
    {
        const Load r = load("output:\n  directory: out\n");
        check(!r.threw && r.config.output.map_depth_stats.size() == 3,
              "an ABSENT statistic key keeps the engine's default three");
    }

    // [3] gpu_device_ids in thermal, illumination and radiation. The list
    // overrides gpu_devices only when non-empty, so a scalar read as an empty
    // list would fall back to gpu_devices (0 selects every GPU). The message
    // must say so.
    std::cout << "\n[3] the GPU device lists (thermal / illumination / radiation)\n";
    for (const char* section : {"thermal", "illumination", "radiation"}) {
        const std::string sec(section);
        refuses(sec + ":\n  gpu_device_ids: 0\n",
                {"must be a YAML LIST",          // the shape
                 "NO EXPLICIT PIN",              // why it is not a tidiness fix
                 "EVERY enumerated GPU",         // the safety consequence
                 "(0)"},                         // the value given
                "a scalar " + sec + ".gpu_device_ids is refused, naming the pin "
                "it would have dropped");
        {
            const Load r = load(sec + ":\n  gpu_device_ids: [0, 2]\n");
            check(!r.threw, "a real " + sec + ".gpu_device_ids list still parses");
        }
        {
            // A null value means no explicit selection, as an absent key does
            const Load r = load(sec + ":\n  gpu_device_ids:\n");
            check(!r.threw, "a NULL " + sec + ".gpu_device_ids is still 'no pin'");
        }
    }
    {
        const Load r = load("thermal:\n  gpu_device_ids: [1, 3]\n");
        check(!r.threw && r.config.thermal.gpu_device_ids.size() == 2 &&
                  r.config.thermal.gpu_device_ids[0] == 1 &&
                  r.config.thermal.gpu_device_ids[1] == 3,
              "...and the indices it parses are the ones written");
    }

    // [4] generic_body.shape.semi_axes_km: a scalar and a list of other than
    // three values fail, three values parse in order
    std::cout << "\n[4] generic_body.shape.semi_axes_km\n";
    refuses("generic_body:\n  shape:\n    semi_axes_km: 1.2\n",
            {"must be a YAML LIST", "keep its default", "(1.2)"},
            "a scalar semi-axis is refused");
    refuses("generic_body:\n  shape:\n    semi_axes_km: [1.2, 1.0]\n",
            {"exactly THREE", "lists 2"},
            "a list of the RIGHT type and the WRONG length is refused too -- "
            "the second silent skip in the old `&&` chain");
    refuses("generic_body:\n  shape:\n    semi_axes_km: [1.2, 1.0, 0.9, 0.8]\n",
            {"exactly THREE", "lists 4"},
            "...in both directions");
    {
        const Load r = load("generic_body:\n  shape:\n"
                            "    semi_axes_km: [1.2, 1.0, 0.9]\n");
        check(!r.threw && r.config.generic_body.semi_axis_a_km == 1.2 &&
                  r.config.generic_body.semi_axis_b_km == 1.0 &&
                  r.config.generic_body.semi_axis_c_km == 0.9,
              "three axes still parse, in order");
    }
    {
        const Load r = load("generic_body:\n  shape:\n    type: sphere\n");
        check(!r.threw,
              "a shape block WITHOUT the key is untouched by the guard");
    }

    // [4b] flux_cubes.locations, a list of maps: a scalar, a single map, and an
    // entry with only one of lat_deg and lon_deg fail
    std::cout << "\n[4b] flux_cubes.locations\n";
    refuses("flux_cubes:\n  locations: pad_A\n",
            {"must be a YAML LIST", "flux_cubes.locations", "(pad_A)"},
            "a scalar flux_cubes.locations is refused");
    refuses("flux_cubes:\n  locations:\n    name: pad_A\n    lat_deg: 85.0\n"
            "    lon_deg: 0.0\n",
            {"must be a YAML LIST", "a mapping"},
            "a single location written WITHOUT `- ` (a mapping) is refused");
    {
        const Load r = load("flux_cubes:\n  locations:\n"
                            "    - {name: pad_A, lat_deg: 85.0, lon_deg: 1.5}\n"
                            "    - {name: pad_B}\n");
        const auto& L = r.config.flux_cubes.locations;
        check(!r.threw && L.size() == 2 && L[0].name == "pad_A" &&
                  L[0].has_lat_lon && L[0].lat_deg == 85.0 && L[0].lon_deg == 1.5 &&
                  L[1].name == "pad_B" && !L[1].has_lat_lon,
              "a real list still parses; has_lat_lon is set only where both are given");
    }
    {
        const Load r = load("flux_cubes:\n  locations:\n");
        check(!r.threw && r.config.flux_cubes.locations.empty(),
              "a NULL locations value is still 'no named locations'");
    }
    {
        const Load r = load("flux_cubes:\n  enabled: false\n");
        check(!r.threw && r.config.flux_cubes.locations.empty(),
              "an ABSENT locations key is still 'no named locations'");
    }
    refuses("flux_cubes:\n  locations:\n    - {name: pad_A, lat_deg: 85.0}\n",
            {"only one of", "pad_A"},
            "an entry with lat_deg but no lon_deg is refused (half a coordinate)");

    // [5] Scalar keys next to the list keys still parse
    std::cout << "\n[5] the guard is scoped\n";
    {
        // thermal.gpu_batch_size is a scalar read by subscript, like gpu_device_ids
        const Load r = load("thermal:\n  gpu_batch_size: 4096\n");
        check(!r.threw && r.config.thermal.gpu_batch_size == 4096,
              "a neighboring SCALAR key is unaffected -- the guard is per key, "
              "not blanket strictness");
    }
    {
        // radiation.gpu_batch_size: an integer, or auto (stored as 0)
        const Load a = load("radiation:\n  gpu_batch_size: auto\n");
        check(!a.threw && a.config.radiation.gpu_batch_size == 0,
              "radiation.gpu_batch_size: auto parses as 0 (auto)");
        const Load n = load("radiation:\n  gpu_batch_size: 96\n");
        check(!n.threw && n.config.radiation.gpu_batch_size == 96,
              "radiation.gpu_batch_size: 96 parses as an explicit 96");
        const Load z = load("radiation:\n  enabled: true\n");
        check(!z.threw && z.config.radiation.gpu_batch_size == 0,
              "radiation.gpu_batch_size unset stays 0 (auto)");
    }
    {
        const Load r = load("output:\n  map_depths_m: [0.05]\n"
                            "  map_depth_stats: [avg]\n"
                            "  map_depth_snap_to_node: false\n");
        check(!r.threw && r.config.output.map_depths_m.size() == 1 &&
                  r.config.output.map_depth_stats.size() == 1 &&
                  !r.config.output.map_depth_snap_to_node,
              "a complete, well-formed depth-map block parses unchanged");
    }

    // [6] thermal.lateral_scheme defaults to monolithic when the file omits it,
    // and an explicit balanced is kept. Checked through loadFromYAML, since
    // test_config_parity.py compares only the header with engine_defaults.py.
    std::cout << "\n[6] thermal.lateral_scheme default\n";
    {
        const Load r = load("thermal:\n  lateral_conduction: true\n");
        check(!r.threw && r.config.thermal.lateral_scheme == "monolithic",
              "a lateral-ON file WITHOUT lateral_scheme gets monolithic");
    }
    {
        const Load r = load("output:\n  directory: out\n");
        check(!r.threw && r.config.thermal.lateral_scheme == "monolithic" &&
                  !r.config.thermal.lateral_conduction,
              "a file with no thermal section: lateral OFF, scheme monolithic");
    }
    {
        const Load r = load("thermal:\n  lateral_conduction: true\n"
                            "  lateral_scheme: balanced\n");
        check(!r.threw && r.config.thermal.lateral_scheme == "balanced",
              "an EXPLICIT lateral_scheme: balanced is still honored");
    }
    {
        // validate() accepts lateral_picard > 0 only with the monolithic scheme,
        // so it passes with the default scheme and fails with balanced
        const Load dflt = load("thermal:\n  lateral_conduction: true\n"
                               "  lateral_picard: 2\n");
        const Load bal = load("thermal:\n  lateral_conduction: true\n"
                              "  lateral_picard: 2\n  lateral_scheme: balanced\n");
        const Load mono = load("thermal:\n  lateral_conduction: true\n"
                               "  lateral_picard: 2\n  lateral_scheme: monolithic\n");
        const bool v_dflt = !dflt.threw && ptm::ConfigParser::validate(dflt.config);
        const bool v_bal  = !bal.threw && ptm::ConfigParser::validate(bal.config);
        const bool v_mono = !mono.threw && ptm::ConfigParser::validate(mono.config);
        check(v_mono, "control: lateral_picard 2 + explicit monolithic validates");
        check(v_dflt == v_mono,
              "lateral_picard 2 with the DEFAULT scheme validates like explicit monolithic");
        check(!v_bal, "lateral_picard 2 + explicit balanced is still refused");
    }

    cleanup();
    std::cout << "\n" << (g_checks - g_failed) << "/" << g_checks
              << " checks passed\n";
    if (g_failed) {
        std::cout << "test_config_shape: FAIL\n";
        return 1;
    }
    std::cout << "test_config_shape: PASS\n";
    return 0;
}
