/**
 * @file run_provenance.h
 * @brief Records how a run was produced: provenance.txt and config_used.yaml.
 *
 * Two files are written into the run directory. provenance.txt holds key=value
 * lines (engine version, commit, executable checksum, body, mesh, threads,
 * lateral-conduction settings, the command line). config_used.yaml is a copy of
 * the configuration file as read, absent when the run had no --config. It is
 * not the resolved configuration: command-line options and engine_env are
 * applied after it, so the command line is recorded too. The checksum covers
 * the executable only. With shared libraries (engine_shared_libraries=true) a
 * change in a library does not move it.
 */

#ifndef PTM_RUN_PROVENANCE_H
#define PTM_RUN_PROVENANCE_H

#include <string>
#include <utility>
#include <vector>

namespace ptm {

/**
 * @brief MD5 checksum of a file's contents (RFC 1321), read in 64 KiB blocks.
 * @param path  File to hash
 * @return Lowercase hex digest, or "" if the file cannot be opened.
 */
std::string md5File(const std::string& path);

/**
 * @brief Absolute path of the running executable.
 *
 * Uses _NSGetExecutablePath on macOS and /proc/self/exe on Linux. Otherwise
 * argv0 is resolved against the current directory.
 *
 * @param argv0  argv[0] of the process, may be null
 * @return The path, or "" if neither source gives one.
 */
std::string selfExecutablePath(const char* argv0);

/// Description of a run at its start, written by writeRunProvenance().
struct RunProvenance {
    std::string output_dir;        ///< Run directory to write into
    std::string config_file;       ///< Configuration file as given on the command line ("" = none)
    std::vector<std::string> argv; ///< Full command line, argv[0] included
    std::string body;              ///< Resolved body name
    bool        generic_body = false;  ///< True when a generic body definition replaces a built-in body
    std::string mesh_source;       ///< "icosphere resolution N" or a mesh file path
    std::size_t mesh_faces = 0;    ///< Number of facets
    std::string mesh_length_unit;  ///< "meters", "kilometers" or "unknown"
    double      mesh_median_radius = 0.0;  ///< Median facet-center distance from the origin, in mesh_length_unit
    /// omp_get_max_threads() as the engine sees it, filled by the caller. ptm_tools
    /// does not link OpenMP, so the call cannot be made in this library. 0 means
    /// not supplied, and the file records it as unknown.
    int         omp_max_threads = 0;
    // Lateral-conduction settings in effect, recorded whether lateral conduction is on or off
    bool        lateral_conduction = false;     ///< thermal.lateral_conduction
    std::string lateral_scheme;                 ///< Scheme run, from thermal.lateral_scheme
    int         lateral_picard = 0;             ///< thermal.lateral_picard
    double      lateral_cg_rel_tol = 0.0;       ///< thermal.lateral_cg_rel_tol
    double      lateral_activation_c = 0.0;     ///< thermal.lateral_activation_c
    bool        lateral_zero_coupling = false;  ///< thermal.lateral_zero_coupling
    /// Pre-run lateral advisor verdict: "RECOMMENDED", "BORDERLINE", "not needed",
    /// "UNMEASURED", "silenced", "not run" or "not run (no thermal run)"
    std::string lateral_advisor_verdict = "not run";
    double      lateral_advisor_dstar_50K_m = 0.0;     ///< Advisor D* at 50 K [m], 0 when the advisor gave none
    double      lateral_advisor_area_frac_50K = 0.0;   ///< Area fraction of facets smaller than that D*
};

/**
 * @brief Write provenance.txt, and config_used.yaml when a configuration file was given.
 *
 * A failure does not stop the run. It prints a warning and returns false.
 *
 * @param p  Run description
 * @return True if provenance.txt was written and closed without error.
 */
bool writeRunProvenance(const RunProvenance& p);

/**
 * @brief Append key=value lines to provenance.txt for values known only later in the run.
 *
 * The cadence advisor's pre-run and post-run numbers are written this way.
 *
 * @param output_dir  Run directory holding provenance.txt
 * @param kv          Key and value pairs, one line each
 * @return False, with a warning, if the file cannot be appended to.
 */
bool appendRunProvenance(const std::string& output_dir,
                         const std::vector<std::pair<std::string, std::string>>& kv);

}  // namespace ptm

#endif  // PTM_RUN_PROVENANCE_H
