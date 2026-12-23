/**
 * @file ptm_exosphere_main.cpp
 * @brief Europa water exosphere and surface ice program driven by PTM3D surface temperatures.
 *
 * The program reads the mesh and the per-step surface temperatures of a thermal run
 * (--ptm-output) and hands the work to PTMExosphereIntegration, which writes the
 * results under --output. Without --multiscale it runs the per-timestep diurnal
 * simulation with a 3600 s step. With --multiscale it runs the multi-timescale
 * evolution in epochs of --cycles-per-epoch diurnal cycles. Options add plasma
 * sputtering, the ice layer with its lag deposit, ice crystallization and the
 * albedo-composition feedback.
 */

#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <string>
#include <vector>
#include <array>
#include <filesystem>
#include <chrono>
#include <cmath>
#include <numeric>
#include <memory>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <limits>

#include "ptm_exosphere_integration.h"
#include "../fileio/frame_naming.h"
#include "sputtering_model.h"
#include "exosphere_physics.h"
#include "ice_crystallization_model.h"
#include "composition_albedo.h"
#include "spherical_index.h"
#include "../mesh/mesh_utils.h"
#include "diurnal_albedo_response.h"
#include "thermal/thermal_model.h"

// Exosphere physical constants
namespace exo_const = ptm::exosphere::constants;

/// Facet geometry with facet latitudes and longitudes. Not used.
struct MeshView {
    std::vector<std::array<double,3>> vertices;
    std::vector<std::array<int,3>> faces;
    std::vector<double> face_lat;
    std::vector<double> face_lon;
};

// Modified Bessel function K0 from exosphere_physics.h, used only by the code
// that is not compiled below. Use this shared implementation rather than a local copy.
using ptm::exosphere::besselK0;

/**
 * @brief Load a mesh with MeshUtils.
 *
 * Tries MeshUtils::loadMeshFromFile, then importTriangulatedMesh with scale 1. An
 * empty path gives a level-4 icosphere, but main() always passes a path.
 *
 * @param mesh_path  Mesh file
 * @return The mesh, or nullptr after a message if the file is missing or unreadable.
 */
static std::shared_ptr<ptm::Mesh> load_mesh_with_meshutils(const std::string& mesh_path)
{
    ptm::MeshUtils mu;
    try {
        if (mesh_path.empty()) {
            // Level-4 icosphere when no path is given
            mu.setMeshResolution(4);
            mu.setupMesh();
            return mu.getMesh();
        }
        if (!std::filesystem::exists(mesh_path)) {
            std::cerr << "Mesh file not found: " << mesh_path << std::endl;
            return nullptr;
        }
        // PTM3D PLY or VTK
        if (mu.loadMeshFromFile(mesh_path)) {
            return mu.getMesh();
        }
        // Otherwise import as a generic triangulated mesh
        if (mu.importTriangulatedMesh(mesh_path, 1.0)) {
            return mu.getMesh();
        }
        std::cerr << "Unsupported mesh format or failed to import: " << mesh_path << std::endl;
        return nullptr;
    } catch (const std::exception& e) {
        std::cerr << "MeshUtils exception while loading mesh '" << mesh_path << "': " << e.what() << std::endl;
        return nullptr;
    }
}

/**
 * @brief Scale the stored facet centers of a mesh to target_radius.
 *
 * Centers at the origin are left unchanged. PTMExosphereIntegration::setMesh projects
 * the centers onto Europa's radius again, so this step does not change the run.
 *
 * @param m              Mesh, may be null
 * @param target_radius  Sphere radius [m]
 */
static void ensure_face_centers_on_sphere(std::shared_ptr<ptm::Mesh> m,
                                          double target_radius = exo_const::EUROPA_RADIUS)
{
    if (!m) return;
    if (m->face_centers.empty()) return;
    for (auto &fc : m->face_centers) {
        double r = std::sqrt(fc[0]*fc[0] + fc[1]*fc[1] + fc[2]*fc[2]);
        if (r <= 0.0) continue;
        fc[0] *= target_radius / r;
        fc[1] *= target_radius / r;
        fc[2] *= target_radius / r;
    }
}

/// Text progress bar with a time-to-finish estimate, used only by the code that is not compiled below.
class ProgressBar {
private:
    int total_steps_;
    int current_step_;
    int bar_width_;
    std::chrono::steady_clock::time_point start_time_;
    
public:
    ProgressBar(int total_steps, int bar_width = 50) 
        : total_steps_(total_steps), current_step_(0), bar_width_(bar_width) {
        start_time_ = std::chrono::steady_clock::now();
    }
    
    void update(int step) {
        current_step_ = step;
        float progress = static_cast<float>(current_step_) / total_steps_;
        
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start_time_).count();
        int eta_seconds = (elapsed > 0 && current_step_ > 0) ?
                          static_cast<int>((elapsed / static_cast<float>(current_step_)) * (total_steps_ - current_step_)) : 0;
        
        std::cout << "\r[";
        int pos = static_cast<int>(bar_width_ * progress);
        for (int i = 0; i < bar_width_; ++i) {
            if (i < pos) std::cout << "=";
            else if (i == pos) std::cout << ">";
            else std::cout << " ";
        }
        std::cout << "] " << std::fixed << std::setprecision(1) << (progress * 100.0) << "% ";
        
        if (eta_seconds > 0) {
            int minutes = eta_seconds / 60;
            int seconds = eta_seconds % 60;
            std::cout << "ETA: " << minutes << "m" << std::setfill('0') << std::setw(2) << seconds << "s ";
        }
        std::cout << std::flush;
    }
    
    void finish() {
        update(total_steps_);
        std::cout << std::endl;
    }
};

/**
 * @brief Warn if the declared thermal-run albedo contradicts the thermal run's config.
 *
 * Reads the first use_albedo_map key of config_used.yaml, the copy of the config the
 * thermal run read. A uniform declaration against `use_albedo_map: true`, or a map
 * against `use_albedo_map: false`, most likely names the wrong temperature reference.
 * The file is scanned line by line, not parsed as YAML, so a contradiction gives a
 * warning, not an error.
 *
 * @param ptm_dir       Thermal output directory
 * @param declared_map  True if a per-facet thermal-run albedo map was declared
 */
static void checkThermalConfigAlbedoMode(const std::string& ptm_dir, bool declared_map) {
    const std::string cfg = ptm_dir + "/config_used.yaml";
    std::ifstream in(cfg);
    if (!in) {
        std::cout << "  (no " << cfg << " to cross-check the thermal-run albedo against)" << std::endl;
        return;
    }
    std::string line;
    while (std::getline(in, line)) {
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
        const size_t k = line.find("use_albedo_map:");
        if (k == std::string::npos) continue;
        std::string v = line.substr(k + std::string("use_albedo_map:").size());
        v.erase(0, v.find_first_not_of(" \t\"'"));
        v.erase(v.find_last_not_of(" \t\r\"'") + 1);
        const bool uses_map = (v == "true" || v == "True" || v == "yes");
        const bool no_map = (v == "false" || v == "False" || v == "no");
        if ((uses_map && !declared_map) || (no_map && declared_map)) {
            std::cout << "\n********************************************************************************\n"
                      << "WARNING: the declared thermal-run albedo is a " << (declared_map ? "per-face map" : "uniform value")
                      << ", but " << cfg << "\n  says use_albedo_map: " << v
                      << ". The temperature reference is probably wrong; check --thermal-albedo /\n"
                      << "  --thermal-albedo-map against the thermal config.\n"
                      << "********************************************************************************" << std::endl;
        } else if (uses_map || no_map) {
            std::cout << "  Thermal config cross-check: use_albedo_map: " << v << " is consistent with the "
                      << "declared " << (declared_map ? "per-face map" : "uniform value") << std::endl;
        }
        return;
    }
    // illumination.use_albedo_map defaults to true (a map is used when one is found)
    std::cout << "  Thermal config cross-check: " << cfg << " has no use_albedo_map key (the thermal "
              << "default is true: an auto-discovered map, when one exists)"
              << (declared_map ? "" : "; WARNING: a uniform thermal albedo was declared, check it")
              << std::endl;
}

/**
 * @brief Thermal column of the thermal run, for --albedo-response diurnal.
 *
 * Only the built-in Europa body with the engine's default column is supported, and
 * that is checked from the run's files, not assumed. provenance.txt must name body
 * europa (any case) with generic_body=false, and the command line must be
 * `<exe> --config <file>` with nothing else. config_used.yaml may hold only the
 * standard sections, `thermal:` keys from a list of solver controls that do not
 * change the column, and `thermophysical:` albedo_override. A deep-grid or chi
 * override is excluded because it moves the surface energy balance too little for
 * the balance check of prepareDiurnalAlbedoResponse() to detect.
 *
 * The grid is thermal::generateAdaptiveGrid() with the default thermal::Config, as
 * Profile::Profile builds it. kc(z) = kd + (ks - kd) exp(-z/H) and
 * rho(z) = rhod + (rhos - rhod) exp(-z/H) (Hayne et al., 2017, Eqs. A2 and A5).
 *
 * @param ptm_dir  Thermal output directory
 * @param col      Column, filled on success
 * @param err      Reason on failure
 * @return true if the run qualifies and the column passes ThermalColumn::validate().
 */
static bool buildThermalColumnForRun(const std::string& ptm_dir, ptm::exosphere::ThermalColumn& col,
                                     std::string& err) {
    std::ifstream in(ptm_dir + "/provenance.txt");
    if (!in) {
        err = "no " + ptm_dir + "/provenance.txt to identify the thermal run's body";
        return false;
    }
    std::string line, body, generic;
    while (std::getline(in, line)) {
        if (line.rfind("body=", 0) == 0) body = line.substr(5);
        if (line.rfind("generic_body=", 0) == 0) generic = line.substr(13);
    }
    std::string lower = body;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return std::tolower(c); });
    if (lower != "europa" || generic != "false") {
        err = "the thermal run is body '" + body + "' (generic_body=" + generic + "); the diurnal response "
              "supports only the built-in Europa column";
        return false;
    }
    // Command line: `<exe> --config <file>` and nothing else. Every other flag of
    // ptm_thermal_sim overrides the column or its forcing, or cannot be checked here.
    {
        in.clear();
        in.seekg(0);
        std::string cmd;
        while (std::getline(in, line))
            if (line.rfind("command_line=", 0) == 0) cmd = line.substr(13);
        std::istringstream ss(cmd);
        std::vector<std::string> tok;
        for (std::string t; ss >> t;) tok.push_back(t);
        if (tok.size() != 3 || tok[1] != "--config") {
            err = "the thermal run's command line is not `ptm_thermal_sim --config <file>` (provenance.txt: '" +
                  cmd + "'); its column cannot be verified";
            return false;
        }
    }
    // config_used.yaml: standard sections only, and `thermal:` keys from the list
    {
        std::ifstream yc(ptm_dir + "/config_used.yaml");
        if (!yc) {
            err = "no " + ptm_dir + "/config_used.yaml to verify the thermal column";
            return false;
        }
        static const std::vector<std::string> kSections = {"simulation", "mesh", "thermal", "illumination",
                                                           "output", "advanced", "thermophysical"};
        // thermophysical: only the albedo override. It does not touch the column, and the
        // albedo is checked against statistics/effective_albedo.bin when the response is built.
        static const std::vector<std::string> kThermophysicalKeys = {"albedo_override"};
        static const std::vector<std::string> kThermalKeys = {
            "run_thermal_mesh", "threads", "thermal_n", "equilibration_orbits", "equilibration_steps_per_day",
            "equilibration_samples_per_diurnal_cycle", "equilibration_cycles", "equilibration_target_K",
            "equilibration_stop_on_certificate", "eq_extrapolation", "compute_statistics", "use_gpu",
            "gpu_devices", "gpu_device_ids", "gpu_batch_size", "gpu_inter_batch_pause_ms", "integration_days",
            "integration_steps", "integration_offset_days", "integration_offset_steps", "initial_state_file",
            "final_state_file", "state_restore_allow_mismatch", "checkpoint_lookahead_steps",
            "checkpoint_every_output_steps", "batch_checkpoint", "batch_checkpoint_dir",
            "batch_checkpoint_max_gib", "batch_checkpoint_flush_mib", "spinup_seed", "seed_anchor",
            "seed_anchor_refuse_two_timescale", "analytic_seed_cycles", "compute_ice_stability",
            "ice_stability", "indirect_mean_out_file"};
        auto has = [](const std::vector<std::string>& v, const std::string& k) {
            return std::find(v.begin(), v.end(), k) != v.end();
        };
        std::string section;
        size_t child_indent = std::string::npos;
        while (std::getline(yc, line)) {
            const size_t hash = line.find('#');
            if (hash != std::string::npos) line.erase(hash);
            const size_t first = line.find_first_not_of(" \t");
            if (first == std::string::npos) continue;
            const size_t colon = line.find(':', first);
            if (colon == std::string::npos) continue;
            std::string key = line.substr(first, colon - first);
            key.erase(key.find_last_not_of(" \t\"'") + 1);
            key.erase(0, key.find_first_not_of(" \t\"'"));
            if (first == 0) {
                section = key;
                child_indent = std::string::npos;
                if (!has(kSections, key)) {
                    err = "the thermal config has a '" + key + ":' section (" + ptm_dir + "/config_used.yaml); "
                          "only simulation/mesh/thermal/illumination/output/advanced/thermophysical are verified";
                    return false;
                }
                continue;
            }
            if (section != "thermal" && section != "thermophysical") continue;
            if (child_indent == std::string::npos) child_indent = first;
            if (first != child_indent) continue;   // nested under a listed key
            if (section == "thermophysical") {
                if (!has(kThermophysicalKeys, key)) {
                    err = "the thermal config sets thermophysical." + key + " (" + ptm_dir + "/config_used.yaml); "
                          "only thermophysical.albedo_override is verified for the diurnal response";
                    return false;
                }
                continue;
            }
            if (!has(kThermalKeys, key)) {
                err = "the thermal config sets thermal." + key + " (" + ptm_dir + "/config_used.yaml), which "
                      "may change the depth column or its forcing; the diurnal response is verified only "
                      "for the engine's default Europa column";
                return false;
            }
        }
    }
    thermal::Config cfg;
    thermal::Planet planet("Europa");
    const std::vector<double> z = thermal::generateAdaptiveGrid(planet, cfg, false);
    col.z = z;
    col.kc.resize(z.size());
    col.rho.resize(z.size());
    for (size_t i = 0; i < z.size(); ++i) {
        const double df = std::exp(-z[i] / planet.H);
        col.kc[i] = planet.kd + (planet.ks - planet.kd) * df;
        col.rho[i] = planet.rhod + (planet.rhos - planet.rhod) * df;
    }
    col.emissivity = planet.emissivity;
    col.sigma = cfg.sigma;
    col.Qb = planet.Qb;
    col.R350 = cfg.getR350();
    col.cp0 = planet.cp0;
    col.cpCoeff = planet.cpCoeff;
    col.period_s = planet.day;
    err = col.validate();
    return err.empty();
}

/**
 * @brief Parse the options, configure PTMExosphereIntegration and run one mode.
 *
 * --help lists the options. Arguments are read in order, then the checks that
 * involve several options run. Some options switch on what they need: --epochs
 * turns on --multiscale, and --multiscale, --albedo-coupling, --crystallization and
 * the albedo-map options turn on the ice layer model.
 *
 * @return 0 on success or after --help, 1 on a usage error or a failed stage.
 */
int main(int argc, char** argv)
{
    std::string ptm_dir;
    std::string output_dir = "./exosphere_output";
    std::string mesh_file;
    int timesteps = 0;
    double equatorial_mm = 0.0;
    double polar_mm = 0.0;

    // Sputtering options
    bool sputtering_enabled = false;
    double sputtering_rate_scale = 1.0;
    double sputtering_hemisphere_contrast = 3.0;
    // Sputter mass accounting and products, with the defaults of SputteringConfig
    ptm::exosphere::SputteringConfig sputter_cfg;
    std::string sputter_physics_flag;   // first sputter-physics flag seen (needs --sputtering)
    std::vector<std::pair<std::string, double>> sputter_overrides;  // numeric sputter flags, in order

    // Ice layer model options (lag deposit tracking)
    bool ice_layer_enabled = false;
    double ice_layer_dust_fraction = 0.05;  // 5% dust by volume

    // Multi-timescale evolution options
    bool multiscale_enabled = false;
    int multiscale_epochs = 1000;           // with the default epoch, about 970 years
    int multiscale_cycles_per_epoch = 100;  // 100 Europa days of 3.55 d, about 0.97 years
    int multiscale_export_interval = 100;   // Export every 100 epochs
    // Not settable: runMultiTimescaleSimulation() always super-steps with the
    // closed-form solution and recomputes the diurnal cycle only on the first epoch
    // or when albedo coupling changes the temperatures. --no-analytical and
    // --cache-refresh are therefore errors.
    bool analytical_acceleration = true;
    int cache_refresh_interval = 0;
    double convergence_threshold = -1.0;    // <0 = use default (1e-6)
    double flux_convergence_threshold = -1.0; // <0 = use default (0.01 = 1%)
    int diurnal_stride = 1;                 // Use every Nth timestep in diurnal averaging
    bool superstep_legacy_deposition = false;  // deposition held over a super-step (not mass-conserving)
    bool no_albedo_step_limit = false;         // super-steps not ended by the albedo change
    bool albedo_refresh_global = false;        // full recompute at every refresh
    double albedo_refresh_tol = 1e-2;          // face-local refresh tolerance
    double albedo_refresh_fraction = 0.0;      // rescale faces whose albedo moved > this x threshold
    std::string albedo_response = "diurnal";   // temperature law at an albedo refresh
    bool albedo_response_flag = false;         // --albedo-response given explicitly
    double albedo_response_trust = 0.35;       // trust radius in |ln(r / r_anchor)|, r = (1-A)/(1-A_th)
    double garden_subcycle_kappa = 0.1;        // garden-step subcycling (0 = off)
    int max_superstep_epochs = 0;              // 0 = no cap
    std::string superstep_flag;                // first super-step flag seen (needs --multiscale)
    // Lag-layer diffusion barrier, on by default in --multiscale. --no-lag-barrier
    // gives the well-mixed layer.
    ptm::exosphere::LagBarrierConfig lag_cfg;
    bool no_lag_barrier = false;
    bool no_gardening = false, no_sputter_shield = false;   // lag gardening
    bool no_sputter_operator_cache = false;                  // cached sputter operator
    std::string garden_param_flag;
    std::string lag_param_flag;                // first lag parameter flag seen

    // Albedo-composition coupling options
    bool albedo_coupling_enabled = false;
    ptm::exosphere::CompositionAlbedoConfig albedo_config;
    // Bond albedo the thermal run used, to which the loaded temperatures correspond.
    // Albedo coupling requires --thermal-albedo A (uniform, alias --initial-albedo) or
    // --thermal-albedo-map F (per-facet .bin). Without either, hapke-intimate takes its
    // --ice-fraction-albedo-map and every other mode stops with an error.
    double thermal_albedo = std::numeric_limits<double>::quiet_NaN();
    std::string thermal_albedo_flag;     // which flag set thermal_albedo
    std::string thermal_albedo_map_path;
    std::string albedo_nonice_map_path;  // FITS/binary albedo map for per-face non-ice endmember
    std::string albedo_maps_dir;         // Directory for auto-discovery of albedo map
    bool init_from_albedo_map = false;   // Initialize concentrations from albedo map
    double albedo_percentile_low = 5.0;  // Lower percentile for concentration scaling
    double albedo_percentile_high = 95.0; // Upper percentile for concentration scaling

    // Ice fraction from albedo (--ice-fraction-from-albedo=uniform|percentile|hapke-intimate).
    // uniform (default) puts --dust-fraction on every facet.
    std::string ice_fraction_mode;        // empty = not given (uniform)
    ptm::exosphere::HapkeIceFractionConfig hapke_cfg;
    std::string hapke_param_given;        // first hapke-only flag seen (for mode checks)
    std::string legacy_albedo_flag_given; // first legacy albedo-model flag seen

    // Ice crystallization model options
    bool crystallization_enabled = false;
    ptm::exosphere::CrystallizationConfig cryst_config;

    // A value option without its value falls through to "Unknown arg"
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ptm-output" && i+1 < argc) { ptm_dir = argv[++i]; }
        else if (a == "--output" && i+1 < argc) { output_dir = argv[++i]; }
        else if (a == "--mesh" && i+1 < argc) { mesh_file = argv[++i]; }
        else if (a == "--timesteps" && i+1 < argc) { timesteps = std::stoi(argv[++i]); }
        else if (a == "--equatorial-ice" && i+1 < argc) { equatorial_mm = std::stod(argv[++i]); }
        else if (a == "--polar-ice" && i+1 < argc) { polar_mm = std::stod(argv[++i]); }
        // Sputtering options
        else if (a == "--sputtering") { sputtering_enabled = true; }
        else if (a == "--no-sputtering") { sputtering_enabled = false; }
        else if (a == "--sputtering-rate" && i+1 < argc) {
            sputtering_enabled = true;
            sputtering_rate_scale = std::stod(argv[++i]);
        }
        else if (a == "--sputter-legacy-escape-only") {
            if (sputter_physics_flag.empty()) sputter_physics_flag = a;
            sputter_cfg.legacy_escape_only = true;
        }
        else if (a == "--sputter-legacy-params") {
            if (sputter_physics_flag.empty()) sputter_physics_flag = a;
            sputter_cfg.legacy_params = true;
        }
        else if ((a == "--sputter-h2o-fraction" || a == "--sputter-escape-h2o" ||
                  a == "--sputter-escape-o2" || a == "--sputter-escape-h2" ||
                  a == "--sputter-launch-temperature" || a == "--sputter-binding-energy" ||
                  a == "--sputter-radiolysis-ea" || a == "--sputter-radiolysis-tref" ||
                  a == "--sputter-radiolysis-q0" ||
                  a == "--sputter-polar-enhancement") && i+1 < argc) {
            if (sputter_physics_flag.empty()) sputter_physics_flag = a;
            // Applied after parsing, once the parameter set is known.
            sputter_overrides.emplace_back(a, std::stod(argv[++i]));
        }
        else if (a == "--sputter-o2-map-absolute" && i+1 < argc) {
            if (sputter_physics_flag.empty()) sputter_physics_flag = a;
            sputter_cfg.o2_map_path = argv[++i];
        }
        else if ((a == "--sputter-ion-map" || a == "--sputter-ion-map-absolute") && i+1 < argc) {
            if (sputter_physics_flag.empty()) sputter_physics_flag = a;
            if (!sputter_cfg.ion_map_path.empty()) {
                std::cerr << "Error: give only one of --sputter-ion-map and --sputter-ion-map-absolute" << std::endl;
                return 1;
            }
            sputter_cfg.ion_map_path = argv[++i];
            sputter_cfg.ion_map_absolute = (a == "--sputter-ion-map-absolute");
        }
        else if (a == "--sputtering-contrast" && i+1 < argc) {
            sputtering_hemisphere_contrast = std::stod(argv[++i]);
        }
        // Ice layer model options
        else if (a == "--ice-layer") { ice_layer_enabled = true; }
        else if (a == "--no-ice-layer") { ice_layer_enabled = false; }
        else if (a == "--dust-fraction" && i+1 < argc) {
            ice_layer_enabled = true;
            ice_layer_dust_fraction = std::stod(argv[++i]);
        }
        // Multi-timescale evolution options
        else if (a == "--multiscale") {
            multiscale_enabled = true;
            ice_layer_enabled = true;  // Multi-timescale requires ice layer model
        }
        else if (a == "--epochs" && i+1 < argc) {
            multiscale_enabled = true;
            ice_layer_enabled = true;
            multiscale_epochs = std::stoi(argv[++i]);
        }
        else if (a == "--cycles-per-epoch" && i+1 < argc) {
            multiscale_cycles_per_epoch = std::stoi(argv[++i]);
        }
        else if (a == "--export-interval" && i+1 < argc) {
            multiscale_export_interval = std::stoi(argv[++i]);
        }
        else if (a == "--no-analytical" || a == "--cache-refresh") {
            std::cerr << "Error: " << a << " is not implemented and is refused.\n"
                      << "  The multi-timescale integrator always uses closed-form super-stepping\n"
                      << "  and recomputes the diurnal cycle only on the first epoch or when\n"
                      << "  --albedo-coupling changes temperatures by more than\n"
                      << "  --albedo-update-threshold. There is no periodic or adaptive cache\n"
                      << "  refresh and no way to disable super-stepping.\n"
                      << "  Remove the flag and run again." << std::endl;
            return 1;
        }
        else if (a == "--diurnal-stride" && i+1 < argc) {
            diurnal_stride = std::stoi(argv[++i]);
        }
        else if (a == "--convergence-threshold" && i+1 < argc) {
            convergence_threshold = std::stod(argv[++i]);
        }
        else if (a == "--flux-convergence" && i+1 < argc) {
            flux_convergence_threshold = std::stod(argv[++i]);
        }
        else if (a == "--albedo-refresh-global") {
            albedo_refresh_global = true;
            if (superstep_flag.empty()) superstep_flag = a;
        }
        else if (a == "--albedo-refresh-tolerance" && i+1 < argc) {
            albedo_refresh_tol = std::stod(argv[++i]);
            if (!(albedo_refresh_tol >= 0.0 && albedo_refresh_tol < 0.1)) {
                std::cerr << "Error: --albedo-refresh-tolerance must be in [0, 0.1)" << std::endl;
                return 1;
            }
            if (superstep_flag.empty()) superstep_flag = a;
        }
        else if (a == "--albedo-refresh-fraction" && i+1 < argc) {
            albedo_refresh_fraction = std::stod(argv[++i]);
            if (!(albedo_refresh_fraction >= 0.0 && albedo_refresh_fraction <= 1.0)) {
                std::cerr << "Error: --albedo-refresh-fraction must be in [0, 1]" << std::endl;
                return 1;
            }
            if (superstep_flag.empty()) superstep_flag = a;
        }
        else if (a == "--albedo-response" && i+1 < argc) {
            albedo_response = argv[++i];
            albedo_response_flag = true;
            if (albedo_response != "rescale" && albedo_response != "diurnal") {
                std::cerr << "Error: --albedo-response must be rescale or diurnal" << std::endl;
                return 1;
            }
        }
        else if (a == "--albedo-response-trust" && i+1 < argc) {
            albedo_response_trust = std::stod(argv[++i]);
            if (!(albedo_response_trust >= 0.0 && albedo_response_trust <= 2.0)) {
                std::cerr << "Error: --albedo-response-trust must be in [0, 2] (0 = never re-anchor)" << std::endl;
                return 1;
            }
        }
        else if (a == "--garden-subcycle-kappa" && i+1 < argc) {
            garden_subcycle_kappa = std::stod(argv[++i]);
            if (!(garden_subcycle_kappa >= 0.0 && garden_subcycle_kappa <= 1.0)) {
                std::cerr << "Error: --garden-subcycle-kappa must be in [0, 1] (0 = off)" << std::endl;
                return 1;
            }
        }
        else if (a == "--no-albedo-step-limit") {
            no_albedo_step_limit = true;
            if (superstep_flag.empty()) superstep_flag = a;
        }
        else if (a == "--no-lag-barrier") {
            no_lag_barrier = true;
        }
        // Garden mode: on by default with the lag barrier.
        else if (a == "--no-gardening") { no_gardening = true; }
        else if (a == "--no-sputter-operator-cache") { no_sputter_operator_cache = true; }
        else if (a == "--no-sputter-shield") { no_sputter_shield = true; }
        else if ((a == "--gardening-rate" || a == "--gardening-box-depth" || a == "--gardening-k99" ||
                  a == "--gardening-excavation-h" || a == "--gardening-overlap-c") && i+1 < argc) {
            if (garden_param_flag.empty()) garden_param_flag = a;
            const double v = std::stod(argv[++i]);
            if (!(std::isfinite(v) && v > 0.0)) {
                std::cerr << "Error: " << a << " must be > 0" << std::endl;
                return 1;
            }
            if (a == "--gardening-rate") lag_cfg.gardening_rate = v * 1e-6 / (365.25 * 86400.0);  // [um/yr] to [m/s]
            else if (a == "--gardening-box-depth") lag_cfg.box_depth0 = v;
            else if (a == "--gardening-k99") {                                                  // [m^2/yr] to [m^2/s]
                lag_cfg.box_K99 = v / (365.25 * 86400.0);
                lag_cfg.garden_K99_explicit = true;
            }
            else if (a == "--gardening-excavation-h") lag_cfg.garden_h = v;
            else lag_cfg.garden_c = v;
        }
        else if (a == "--gardening-case" && i+1 < argc) {
            if (garden_param_flag.empty()) garden_param_flag = a;
            const std::string v = argv[++i];
            // Costello et al. (2021), Eq. 1 with v = -4: gardening_constants::K gives
            // K99 = 10^6 u pi c^2 h^2 / (2 x 4.605) [m^2/yr], with u = 7.03e-12 (case B) or
            // 2.02e-12 (case A) [km^-2 yr^-1], h = 0.04 and c = 1, converted to [m^2/s].
            if (v == "B" || v == "A") lag_cfg.garden_case = v[0];
            else { std::cerr << "Error: --gardening-case must be A or B" << std::endl; return 1; }
        }
        else if ((a == "--lag-barrier-length" || a == "--lag-grain-radius" || a == "--lag-porosity" ||
                  a == "--lag-tortuosity" || a == "--lag-optical-depth" || a == "--lag-source-refresh-tol")
                 && i+1 < argc) {
            if (lag_param_flag.empty()) lag_param_flag = a;
            const double v = std::stod(argv[++i]);
            bool ok = std::isfinite(v);
            if (a == "--lag-barrier-length") { ok = ok && v > 0.0; lag_cfg.barrier_length = v; }
            else if (a == "--lag-grain-radius") { ok = ok && v > 0.0; lag_cfg.grain_radius = v; }
            else if (a == "--lag-porosity") { ok = ok && v > 0.0 && v < 1.0; lag_cfg.lag_porosity = v; }
            else if (a == "--lag-tortuosity") { ok = ok && v >= 1.0; lag_cfg.tortuosity = v; }
            else if (a == "--lag-optical-depth") { ok = ok && v > 0.0; lag_cfg.optical_depth = v; }
            else { ok = ok && v > 0.0 && v < 1.0; lag_cfg.source_refresh_tol = v; }
            if (!ok) {
                std::cerr << "Error: " << a << " " << v << " is out of range (lengths [m] > 0; porosity in (0, 1); "
                          << "tortuosity >= 1; refresh tolerance in (0, 1))" << std::endl;
                return 1;
            }
        }
        else if (a == "--superstep-legacy-deposition") {
            superstep_legacy_deposition = true;
            if (superstep_flag.empty()) superstep_flag = a;
        }
        else if (a == "--max-superstep-epochs" && i+1 < argc) {
            max_superstep_epochs = std::stoi(argv[++i]);
            if (max_superstep_epochs < 1) {
                std::cerr << "Error: --max-superstep-epochs must be >= 1" << std::endl;
                return 1;
            }
            if (superstep_flag.empty()) superstep_flag = a;
        }
        // Albedo-composition coupling options
        else if (a == "--albedo-coupling") {
            albedo_coupling_enabled = true;
            ice_layer_enabled = true;  // Albedo coupling requires ice layer model
        }
        else if (a == "--albedo-ice" && i+1 < argc) {
            if (legacy_albedo_flag_given.empty()) legacy_albedo_flag_given = a;
            albedo_coupling_enabled = true;
            ice_layer_enabled = true;
            albedo_config.albedo_ice = std::stod(argv[++i]);
        }
        else if (a == "--albedo-nonice" && i+1 < argc) {
            if (legacy_albedo_flag_given.empty()) legacy_albedo_flag_given = a;
            albedo_coupling_enabled = true;
            ice_layer_enabled = true;
            albedo_config.albedo_nonice = std::stod(argv[++i]);
        }
        else if (a == "--albedo-update-threshold" && i+1 < argc) {
            albedo_config.albedo_update_threshold = std::stod(argv[++i]);
        }
        else if ((a == "--thermal-albedo" || a == "--initial-albedo") && i+1 < argc) {
            if (!thermal_albedo_flag.empty()) {
                std::cerr << "Error: " << a << " given after " << thermal_albedo_flag
                          << " (they are the same setting; give one)" << std::endl;
                return 1;
            }
            thermal_albedo_flag = a;
            thermal_albedo = std::stod(argv[++i]);
        }
        else if (a == "--thermal-albedo-map" && i+1 < argc) {
            thermal_albedo_map_path = argv[++i];
        }
        else if (a == "--albedo-nonice-map" && i+1 < argc) {
            if (legacy_albedo_flag_given.empty()) legacy_albedo_flag_given = a;
            albedo_nonice_map_path = argv[++i];
            albedo_coupling_enabled = true;
            ice_layer_enabled = true;
        }
        else if (a == "--albedo-maps-dir" && i+1 < argc) {
            if (legacy_albedo_flag_given.empty()) legacy_albedo_flag_given = a;
            albedo_maps_dir = argv[++i];
            albedo_coupling_enabled = true;
            ice_layer_enabled = true;
        }
        else if (a == "--init-from-albedo-map") {
            init_from_albedo_map = true;
            albedo_coupling_enabled = true;
            ice_layer_enabled = true;
        }
        else if (a.rfind("--ice-fraction-from-albedo", 0) == 0) {
            if (a == "--ice-fraction-from-albedo" && i+1 < argc) {
                ice_fraction_mode = argv[++i];
            } else if (a.rfind("--ice-fraction-from-albedo=", 0) == 0) {
                ice_fraction_mode = a.substr(std::string("--ice-fraction-from-albedo=").size());
            } else {
                std::cerr << "Error: --ice-fraction-from-albedo needs a value "
                          << "(uniform|percentile|hapke-intimate)" << std::endl;
                return 1;
            }
        }
        else if ((a == "--ice-albedo" || a == "--nonice-albedo" || a == "--g-ice" ||
                  a == "--g-nonice" || a == "--grain-ratio" ||
                  a == "--nonice-albedo-percentile") && i+1 < argc) {
            const double v = std::stod(argv[++i]);
            if (a == "--ice-albedo") hapke_cfg.ice_albedo = v;
            else if (a == "--nonice-albedo") {
                if (!(v >= 0.0)) {
                    std::cerr << "Error: --nonice-albedo must be >= 0" << std::endl;
                    return 1;
                }
                hapke_cfg.nonice_albedo = v;
            }
            else if (a == "--nonice-albedo-percentile") hapke_cfg.nonice_percentile = v;
            else if (a == "--g-ice") hapke_cfg.g_ice = v;
            else if (a == "--g-nonice") hapke_cfg.g_nonice = v;
            else hapke_cfg.grain_ratio = v;
            if (hapke_param_given.empty()) hapke_param_given = a;
        }
        else if (a == "--fill-ice-fraction" || a.rfind("--fill-ice-fraction=", 0) == 0) {
            std::string v;
            if (a == "--fill-ice-fraction") {
                if (i + 1 >= argc) {
                    std::cerr << "Error: --fill-ice-fraction needs a value (map-value|uniform)" << std::endl;
                    return 1;
                }
                v = argv[++i];
            } else {
                v = a.substr(std::string("--fill-ice-fraction=").size());
            }
            if (v == "map-value") hapke_cfg.fill_from_map_value = true;
            else if (v == "uniform") hapke_cfg.fill_from_map_value = false;
            else {
                std::cerr << "Error: --fill-ice-fraction must be map-value or uniform (got '" << v << "')"
                          << std::endl;
                return 1;
            }
            if (hapke_param_given.empty()) hapke_param_given = "--fill-ice-fraction";
        }
        else if ((a == "--ice-fraction-albedo-map" || a == "--albedo-fill-fits") && i+1 < argc) {
            if (a == "--ice-fraction-albedo-map") hapke_cfg.albedo_map_path = argv[++i];
            else hapke_cfg.fill_fits_path = argv[++i];
            if (hapke_param_given.empty()) hapke_param_given = a;
        }
        else if (a == "--albedo-percentile-low" && i+1 < argc) {
            if (legacy_albedo_flag_given.empty()) legacy_albedo_flag_given = a;
            albedo_percentile_low = std::stod(argv[++i]);
        }
        else if (a == "--albedo-percentile-high" && i+1 < argc) {
            if (legacy_albedo_flag_given.empty()) legacy_albedo_flag_given = a;
            albedo_percentile_high = std::stod(argv[++i]);
        }
        // Ice crystallization model options
        else if (a == "--crystallization") {
            crystallization_enabled = true;
            ice_layer_enabled = true;  // Crystallization requires ice layer model
        }
        else if (a == "--initial-crystallinity" && i+1 < argc) {
            crystallization_enabled = true;
            ice_layer_enabled = true;
            cryst_config.initial_crystalline_fraction = std::stod(argv[++i]);
        }
        else if (a == "--activation-energy" && i+1 < argc) {
            cryst_config.activation_energy = std::stod(argv[++i]);
        }
        else if (a == "--amorphization-dose" && i+1 < argc) {
            cryst_config.amorphization_dose = std::stod(argv[++i]);
        }
        else if (a == "--equatorial-porosity" && i+1 < argc) {
            cryst_config.equatorial_porosity = std::stod(argv[++i]);
        }
        else if (a == "--polar-porosity" && i+1 < argc) {
            cryst_config.polar_porosity = std::stod(argv[++i]);
        }
        else if (a == "--dose-hemisphere-contrast" && i+1 < argc) {
            cryst_config.hemisphere_dose_contrast = std::stod(argv[++i]);
        }
        else if (a == "--dose-polar-enhancement" && i+1 < argc) {
            cryst_config.polar_dose_enhancement = std::stod(argv[++i]);
        }
        else if (a == "--base-dose-rate" && i+1 < argc) {
            cryst_config.base_dose_rate = std::stod(argv[++i]);
        }
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: " << argv[0] << " --ptm-output DIR --output DIR --timesteps N [OPTIONS]\n\n";
            std::cout << "Required:\n";
            std::cout << "  --ptm-output DIR       Directory containing PTM3D temperature output\n";
            std::cout << "  --output DIR           Output directory for exosphere results\n";
            std::cout << "  --timesteps N          Number of timesteps to simulate\n\n";
            std::cout << "Optional:\n";
            std::cout << "  --mesh FILE            Mesh file (default: ptm_output/mesh.ply)\n";
            std::cout << "  --equatorial-ice MM    Initial equatorial ice thickness [mm]\n";
            std::cout << "  --polar-ice MM         Initial polar ice thickness [mm]\n\n";
            std::cout << "Sputtering options:\n";
            std::cout << "  --sputtering           Enable magnetospheric plasma sputtering\n";
            std::cout << "  --no-sputtering        Disable sputtering (sublimation only, default)\n";
            std::cout << "  --sputtering-rate S    Sputtering rate scale factor (default: 1.0)\n";
            std::cout << "                         1.0 = Cassidy et al. 2013 rates\n";
            std::cout << "  --sputtering-contrast C  Trailing/leading hemisphere ratio (default: 3.0)\n";
            std::cout << "  --sputter-h2o-fraction F  Mass fraction of gross sputtered mass leaving as H2O at\n";
            std::cout << "                         T_ref (default 0.90, Cassidy et al. 2013; legacy 0.85); the\n";
            std::cout << "                         rest is radiolytic O2 + H2 (2 H2O -> 2 H2 + O2)\n";
            std::cout << "  --sputter-binding-energy U  Effective binding energy [eV] of the Sigmund energy\n";
            std::cout << "                         distribution (default 0.054, Plainaki et al. 2010); sets the\n";
            std::cout << "                         H2O escape fraction (0.232) AND launch temperature (673 K)\n";
            std::cout << "  --sputter-radiolysis-ea E / --sputter-radiolysis-q0 Q / --sputter-radiolysis-tref T\n";
            std::cout << "                         tau(T) on the radiolytic part: [1 + Q e^(-E/kT)] /\n";
            std::cout << "                         [1 + Q e^(-E/kTref)] (default 0.06 eV, 1000, 100 K;\n";
            std::cout << "                         Cassidy et al. 2013 p. 71)\n";
            std::cout << "  --sputter-o2-map-absolute FILE  Per-face O2 production (O2 cm^-2 s^-1, e.g.\n";
            std::cout << "                         Addison et al. 2022); H2 stoichiometric, H2O = gross - O2 - H2,\n";
            std::cout << "                         no tau(T) (the map carries its own)\n";
            std::cout << "  --sputter-polar-enhancement E  Linear polar factor of the default cosine pattern\n";
            std::cout << "                         (default 1 = none; 1.2 in the legacy set; not from Cassidy)\n";
            std::cout << "  --sputter-ion-map FILE  Per-face ion weights (uint64 count + float64), normalized\n";
            std::cout << "                         to an area-weighted mean of 1 at Cassidy's 2e27 H2O/s\n";
            std::cout << "  --sputter-ion-map-absolute FILE  Per-face H2O-equivalent molecules cm^-2 s^-1 at\n";
            std::cout << "                         T_ref (e.g. Addison et al. 2022); sets pattern AND total\n";
            std::cout << "  --sputter-legacy-params  Earlier parameter set (f 0.85; escape 0.10/0.90/0.95;\n";
            std::cout << "                         683 K; stepped tau(T) on the whole yield, 50 K cutoff;\n";
            std::cout << "                         count-normalized weights). Reproduces earlier products\n";
            std::cout << "  --sputter-escape-h2o F / --sputter-escape-o2 F / --sputter-escape-h2 F\n";
            std::cout << "  --sputter-launch-temperature K  Legacy parameters only (the current set derives them)\n";
            std::cout << "  --sputter-legacy-escape-only  Legacy accounting: remove only the escaping\n";
            std::cout << "                         share, no transport, 0.10/0.05 O2/H2 split (NOT mass-\n";
            std::cout << "                         conserving; reproduces old products; implies\n";
            std::cout << "                         --sputter-legacy-params)\n\n";
            std::cout << "Ice layer model options (lag deposit tracking):\n";
            std::cout << "  --ice-layer            Enable multi-layer ice model with lag deposits\n";
            std::cout << "  --no-ice-layer         Disable ice layer model (default)\n";
            std::cout << "  --dust-fraction F      Dust volume fraction in ice (default: 0.05 = 5 percent)\n";
            std::cout << "                         Controls lag deposit accumulation rate\n\n";
            std::cout << "Multi-timescale evolution options (geological timescales):\n";
            std::cout << "  --multiscale           Enable multi-timescale simulation\n";
            std::cout << "  --epochs N             Number of epochs to simulate (default: 1000)\n";
            std::cout << "                         Each epoch = cycles_per_epoch * 3.55 days\n";
            std::cout << "  --cycles-per-epoch N   Diurnal cycles per epoch (default: 100 ~ 1 year)\n";
            std::cout << "  --export-interval N    Export VTU every N epochs (default: 100, 0=final only)\n";
            std::cout << "  (--no-analytical and --cache-refresh are not implemented and are refused;\n";
            std::cout << "   the diurnal cycle is recomputed only on epoch 0 and on albedo-coupling\n";
            std::cout << "   temperature updates)\n";
            std::cout << "  --convergence-threshold T  Max concentration change per epoch for convergence\n";
            std::cout << "                         (default: 1e-6)\n";
            std::cout << "  --flux-convergence T   Flux imbalance fraction for convergence (default: 0.01 = 1 percent)\n";
            std::cout << "  --max-superstep-epochs N  Cap one super-step at N epochs (default: none; for\n";
            std::cout << "                         step-size refinement checks)\n";
            std::cout << "  --albedo-refresh-global  Recompute the full transport at every albedo refresh\n";
            std::cout << "                         (legacy; slower). Default: face-local update of the\n";
            std::cout << "                         sources whose emission/temperature moved\n";
            std::cout << "  --albedo-refresh-tolerance T  Face-local refresh: sources left stale may differ\n";
            std::cout << "                         from the current field by at most T of the totals\n";
            std::cout << "                         (default 1e-2; 0 = update every changed source)\n";
            std::cout << "  --albedo-refresh-fraction F  Face-local refresh: rescale the temperatures of faces\n";
            std::cout << "                         whose albedo moved by more than F x the threshold (default\n";
            std::cout << "                         0 = every face that moved, as the global refresh; F > 0 is\n";
            std::cout << "                         faster but re-bases faces at different times, face-scale\n";
            std::cout << "                         jitter that the albedo feedback amplifies)\n";
            std::cout << "  --albedo-response L    Temperature law at an albedo refresh: diurnal (default) =\n";
            std::cout << "                         per-face, per-timestep diurnal-shape response of the thermal\n";
            std::cout << "                         column (thermal inertia: the change is concentrated at the\n";
            std::cout << "                         daytime peak); rescale = legacy uniform ((1-A)/(1-A_ref))^(1/4)\n";
            std::cout << "                         (exact only without thermal inertia; reproduces earlier products;\n";
            std::cout << "                         implied by --no-albedo-step-limit, --superstep-legacy-deposition\n";
            std::cout << "                         and --sputter-legacy-escape-only unless given)\n";
            std::cout << "  --albedo-response-trust X  Diurnal law trust radius in |ln(r / r_anchor)| (default 0.35):\n";
            std::cout << "                         beyond it a face is re-anchored by an exact periodic solve at its\n";
            std::cout << "                         current r. 0 = never (each face keeps its first anchor, degrades above\n";
            std::cout << "                         |ln r| ~ 0.4: +0.5 K and +15% HK at r ~ 3)\n";
            std::cout << "  --garden-subcycle-kappa K  Garden mode: integrate a face whose box ice turns over within\n";
            std::cout << "                         the step in substeps of at most K x its turnover time, with the\n";
            std::cout << "                         gardening entrainment inside the step (default 0.1; 0 = off,\n";
            std::cout << "                         the legacy single call, whose equilibrium on such faces\n";
            std::cout << "                         depends on the super-step length)\n";
            std::cout << "  --no-albedo-step-limit  Do not end super-steps when a face's albedo would pass the\n";
            std::cout << "                         refresh threshold (legacy; reproduces earlier products)\n";
            std::cout << "  --no-lag-barrier       Legacy well-mixed layer: lost ice becomes non-ice volume and\n";
            std::cout << "                         nothing limits sublimation but the exposed ice area (for\n";
            std::cout << "                         comparison; default: the lag-layer diffusion barrier). To reproduce\n";
            std::cout << "                         products from before the lag barrier, also use --albedo-response rescale\n";
            std::cout << "  Lag barrier (default on in --multiscale): sublimation J_0 f / (1 + d/l) through a lag\n";
            std::cout << "  of thickness d left by the lost ice; sputtering is not barriered; deposition beyond\n";
            std::cout << "  the face's loss builds an unbarriered frost veneer; the lag darkens the face,\n";
            std::cout << "  A = A_lag + (A_mix - A_lag) exp(-d/delta_opt). Thermal inertia is unchanged.\n";
            std::cout << "  --lag-barrier-length L  l [m] directly (default: Knudsen, 1.128 [phi/(1-phi)] r / tau,\n";
            std::cout << "                         Schorghofer 2008 ApJ 682:697 eq. 3; 4.23e-6 m at the defaults)\n";
            std::cout << "  --lag-grain-radius R   Non-ice grain radius r [m] (default 5e-6)\n";
            std::cout << "  --lag-porosity P       Lag porosity phi_lag (default 0.6)\n";
            std::cout << "  --lag-tortuosity T     Lag tortuosity tau (default 2)\n";
            std::cout << "  --lag-optical-depth D  Albedo e-folding lag thickness delta_opt [m] (default 1e-5)\n";
            std::cout << "  --no-gardening         No micrometeoroid gardening (v_m = 0, fixed 5 cm box)\n";
            std::cout << "  --no-sputter-shield    H2O sputter ejection not barriered by the lag\n";
            std::cout << "  --no-sputter-operator-cache  Recompute the sputtered-H2O transport kernel at every\n";
            std::cout << "                         refresh (slower). Default: build the fixed-launch-\n";
            std::cout << "                         temperature operator once and reuse it\n";
            std::cout << "  --gardening-rate V     Lag/veneer gardening rate v_m [um/yr] (default 0.3; Johnson\n";
            std::cout << "                         et al. 2004 Table 20.2, citing Cooper et al. 2001)\n";
            std::cout << "  --gardening-case A|B   Costello et al. 2021 secondary rate for the box depth\n";
            std::cout << "                         h_g = sqrt(h_mm^2 + K99 t) (default B, 3.84e-9 m^2/yr)\n";
            std::cout << "  --gardening-box-depth H  h_mm [m] (default 0.01)\n";
            std::cout << "  --gardening-k99 K      Box-deepening coefficient K99 [m^2/yr] directly (overrides\n";
            std::cout << "                         the case, h and c)\n";
            std::cout << "  --gardening-excavation-h H  Costello excavation depth / diameter (default 0.04, UNVERIFIED)\n";
            std::cout << "  --gardening-overlap-c C  Costello overlap parameter (default 1, UNVERIFIED)\n";
            std::cout << "  --lag-source-refresh-tol X  Refresh the transport when the emission pattern has\n";
            std::cout << "                         moved by X (total variation; default 0.02)\n";
            std::cout << "  --superstep-legacy-deposition  Hold deposition at its start-of-step value over\n";
            std::cout << "                         each super-step (legacy; not mass-conserving;\n";
            std::cout << "                         reproduces earlier products only)\n";
            std::cout << "  --diurnal-stride N     Use every Nth timestep in diurnal averaging (default: 1)\n";
            std::cout << "                         stride=4 gives ~4x faster diurnal computation, <2 percent error\n\n";
            std::cout << "Albedo-composition coupling options (thermal segregation feedback):\n";
            std::cout << "  --albedo-coupling      Enable composition-dependent albedo feedback\n";
            std::cout << "  --albedo-ice A         Pure ice Bond albedo endmember (default: 0.65)\n";
            std::cout << "  --albedo-nonice A      Non-ice lag deposit Bond albedo (default: 0.10)\n";
            std::cout << "  --albedo-nonice-map F  FITS/binary albedo map for per-face non-ice endmember\n";
            std::cout << "                         Overrides --albedo-nonice with spatially-varying values\n";
            std::cout << "  --albedo-maps-dir DIR  Auto-discover albedo map in directory\n";
            std::cout << "  --albedo-update-threshold T  Refresh the temperatures when any face's albedo has\n";
            std::cout << "                         moved by more than T since the last refresh (default: 0.01)\n";
            std::cout << "  --thermal-albedo A     uniform Bond albedo the thermal run used; the temperature\n";
            std::cout << "                         reference (--initial-albedo is an alias)\n";
            std::cout << "  --thermal-albedo-map F per-face Bond albedo .bin the thermal run used\n";
            std::cout << "                         (uint64 count + double[count]). Albedo coupling requires\n";
            std::cout << "                         one of the two; hapke-intimate defaults to its\n";
            std::cout << "                         --ice-fraction-albedo-map. There is no silent default\n\n";
            std::cout << "Ice fraction from albedo (optional coupling of initial ice to the albedo map):\n";
            std::cout << "  --ice-fraction-from-albedo=MODE\n";
            std::cout << "      uniform         (default) uniform --dust-fraction on every face\n";
            std::cout << "      percentile      legacy rank mapping of the map (5th-95th percentile);\n";
            std::cout << "                      not a physical inversion. Same as --init-from-albedo-map\n";
            std::cout << "      hapke-intimate  invert the per-face Bond albedo with an intimate Hapke\n";
            std::cout << "                      mixture (w by extinction, g by scattering cross section);\n";
            std::cout << "                      sublimation scales with the EXPOSED ice area fraction f,\n";
            std::cout << "                      phi_ice = f r / (f r + 1 - f). Requires --multiscale.\n";
            std::cout << "  --ice-fraction-albedo-map F  per-face Bond albedo .bin used by the thermal run\n";
            std::cout << "                      (required for hapke-intimate)\n";
            std::cout << "  --albedo-fill-fits F  FITS map used to flag faces that mixed in fill pixels\n";
            std::cout << "                      (default: Europa-0.5deg-BondAlbedo.fits next to the .bin;\n";
            std::cout << "                      'none' skips fill detection, with a warning)\n";
            std::cout << "  --fill-ice-fraction M  initial composition of fill faces (hapke-intimate):\n";
            std::cout << "      map-value       (default) invert the face's own map value, the albedo the\n";
            std::cout << "                      thermal run used there, so composition and temperature\n";
            std::cout << "                      agree; faces with no usable value get 1 - --dust-fraction\n";
            std::cout << "      uniform         every fill face gets exposed ice fraction 1 - --dust-fraction\n";
            std::cout << "                      (the composition then disagrees with the thermal albedo)\n";
            std::cout << "  --ice-albedo A     ice endmember Bond albedo (default: 0.80)\n";
            std::cout << "  --nonice-albedo A  pin the non-ice endmember Bond albedo (e.g. 0.3814); overrides\n";
            std::cout << "                     the default, which is the map's area-weighted percentile below.\n";
            std::cout << "                     Pin it when the map is uniform (its percentile is the map value)\n";
            std::cout << "  --nonice-albedo-percentile P  percentile of the map (area-weighted, fill\n";
            std::cout << "                     faces excluded) used as the non-ice endmember (default: 10)\n";
            std::cout << "  --g-ice G          ice asymmetry parameter (default: 0)\n";
            std::cout << "  --g-nonice G       non-ice asymmetry parameter (default: 0)\n";
            std::cout << "  --grain-ratio R    D_ice / D_nonice (default: 10)\n\n";
            std::cout << "Ice crystallization model options:\n";
            std::cout << "  --crystallization      Enable ice crystallization tracking\n";
            std::cout << "                         (amorphous/crystalline competition)\n";
            std::cout << "  --initial-crystallinity F  Initial crystalline fraction [0-1] (default: 0.0)\n";
            std::cout << "  --activation-energy E  Crystallization activation energy [J/mol]\n";
            std::cout << "                         (default: 62000, Mitchell et al. 2017)\n";
            std::cout << "  --amorphization-dose D Dose threshold [eV/molecule] (default: 3.0)\n";
            std::cout << "  --equatorial-porosity P  Equatorial porosity [0-1] (default: 0.5)\n";
            std::cout << "  --polar-porosity P     Polar porosity [0-1] (default: 0.2)\n";
            std::cout << "  --dose-hemisphere-contrast C  Trailing/leading dose ratio (default: 5.0)\n";
            std::cout << "  --dose-polar-enhancement P    Pole/equator dose ratio (default: 2.5)\n";
            std::cout << "  --base-dose-rate R     Base dose rate [eV/(mol s)] (default: 2.3e-6)\n";
            return 0;
        } else {
            std::cerr << "Unknown arg: " << a << std::endl;
            return 1;
        }
    }

    // Resolve --ice-fraction-from-albedo. --init-from-albedo-map is the percentile mode,
    // and uniform changes nothing.
    if (init_from_albedo_map) {
        if (!ice_fraction_mode.empty() && ice_fraction_mode != "percentile") {
            std::cerr << "Error: --init-from-albedo-map (an alias for "
                      << "--ice-fraction-from-albedo=percentile) conflicts with "
                      << "--ice-fraction-from-albedo=" << ice_fraction_mode << std::endl;
            return 1;
        }
        ice_fraction_mode = "percentile";
    }
    if (ice_fraction_mode.empty()) ice_fraction_mode = "uniform";
    if (ice_fraction_mode != "uniform" && ice_fraction_mode != "percentile" &&
        ice_fraction_mode != "hapke-intimate") {
        std::cerr << "Error: unknown --ice-fraction-from-albedo mode '" << ice_fraction_mode
                  << "' (expected uniform|percentile|hapke-intimate)" << std::endl;
        return 1;
    }
    if (ice_fraction_mode != "hapke-intimate" && !hapke_param_given.empty()) {
        std::cerr << "Error: " << hapke_param_given << " is used only by "
                  << "--ice-fraction-from-albedo=hapke-intimate (mode is " << ice_fraction_mode
                  << ")" << std::endl;
        return 1;
    }
    if (ice_fraction_mode == "percentile") {
        // Same as --init-from-albedo-map
        init_from_albedo_map = true;
        albedo_coupling_enabled = true;
        ice_layer_enabled = true;
    }
    if (!lag_param_flag.empty() && no_lag_barrier) {
        std::cerr << "Error: " << lag_param_flag << " sets a lag-barrier parameter but --no-lag-barrier "
                  << "switches the barrier off" << std::endl;
        return 1;
    }
    if (!lag_param_flag.empty() && !multiscale_enabled) {
        std::cerr << "Error: " << lag_param_flag << " requires --multiscale (the lag barrier is a "
                  << "multiscale model)" << std::endl;
        return 1;
    }
    if (!superstep_flag.empty() && !multiscale_enabled) {
        std::cerr << "Error: " << superstep_flag << " requires --multiscale" << std::endl;
        return 1;
    }
    if (ice_fraction_mode == "hapke-intimate") {
        if (!multiscale_enabled) {
            std::cerr << "Error: --ice-fraction-from-albedo=hapke-intimate requires --multiscale. "
                      << "The standard diurnal path does not apply the ice availability factor "
                      << "to the emitted flux, so the exposed ice fraction would have no effect."
                      << std::endl;
            return 1;
        }
        if (hapke_cfg.albedo_map_path.empty()) {
            std::cerr << "Error: --ice-fraction-from-albedo=hapke-intimate requires "
                      << "--ice-fraction-albedo-map <per-face Bond albedo .bin> (the map the "
                      << "thermal run used, e.g. data/albedo_maps/Europa_Albedo_res6.bin)" << std::endl;
            return 1;
        }
        if (!legacy_albedo_flag_given.empty()) {
            std::cerr << "Error: " << legacy_albedo_flag_given << " belongs to the legacy linear "
                      << "albedo model; hapke-intimate uses --ice-albedo/--nonice-albedo/--g-ice/"
                      << "--g-nonice/--grain-ratio and its own forward model" << std::endl;
            return 1;
        }
        if (!(hapke_cfg.grain_ratio > 0.0)) {
            std::cerr << "Error: --grain-ratio must be > 0" << std::endl;
            return 1;
        }
        hapke_cfg.fill_exposed_ice_fraction = 1.0 - std::clamp(ice_layer_dust_fraction, 0.0, 1.0);
        albedo_coupling_enabled = true;
        ice_layer_enabled = true;
    }

    if (!thermal_albedo_flag.empty() && !thermal_albedo_map_path.empty()) {
        std::cerr << "Error: " << thermal_albedo_flag << " and --thermal-albedo-map both declare the "
                  << "thermal-run albedo; give one" << std::endl;
        return 1;
    }

    if (ptm_dir.empty()) {
        std::cerr << "Error: --ptm-output is required\n";
        return 1;
    }
    if (timesteps <= 0) {
        std::cerr << "Error: --timesteps N is required and must be > 0\n";
        return 1;
    }

    std::cout << "PTM3D output directory: " << ptm_dir << std::endl;
    std::cout << "Exosphere output directory: " << output_dir << std::endl;
    std::cout << "Number of timesteps: " << timesteps << std::endl;

    // Mesh: --mesh, or mesh.ply in the thermal output directory
    std::string mesh_path = mesh_file.empty() ? (ptm_dir + "/mesh.ply") : mesh_file;
    std::cout << "Loading mesh: " << mesh_path << "..." << std::flush;
    auto t_mesh_start = std::chrono::steady_clock::now();
    auto mesh = load_mesh_with_meshutils(mesh_path);
    if (!mesh) {
        std::cerr << "\nFailed to load mesh: " << mesh_path << std::endl;
        return 1;
    }
    ensure_face_centers_on_sphere(mesh);
    auto t_mesh_end = std::chrono::steady_clock::now();
    double mesh_sec = std::chrono::duration<double>(t_mesh_end - t_mesh_start).count();
    std::cout << " " << mesh->faces.size() << " faces (" << std::fixed
              << std::setprecision(1) << mesh_sec << " s)" << std::endl;

    // Create integration instance
    ptm::exosphere::PTMExosphereIntegration integrator(output_dir);
    integrator.setSputterOperatorCache(!no_sputter_operator_cache);
    if (no_sputter_operator_cache) {
        std::cout << "Sputter transport operator cache OFF (--no-sputter-operator-cache): the kernel is "
                  << "recomputed at every refresh, which is slower" << std::endl;
    }

    // With --mesh the integrator loads the file again, and the mesh loaded above only
    // gave the face count printed. Otherwise the integrator takes the mesh loaded above.
    if (!mesh_file.empty()) {
        if (!integrator.loadMesh(mesh_file)) {
            std::cerr << "Failed to load mesh via integrator: " << mesh_file << std::endl;
            return 1;
        }
    } else {
        // setMesh throws if the mesh geometry is unusable
        try {
            integrator.setMesh(mesh);
        } catch (const std::exception& e) {
            std::cerr << e.what() << std::endl;
            return 1;
        }
    }

    // Load temperatures from PTM output directory
    std::cout << "Loading temperature data (" << timesteps << " timesteps)..." << std::flush;
    auto t_temp_start = std::chrono::steady_clock::now();
    if (!integrator.loadTemperatureData(ptm_dir, timesteps)) {
        std::cerr << "\nFailed to load temperature data from: " << ptm_dir << std::endl;
        return 1;
    }
    auto t_temp_end = std::chrono::steady_clock::now();
    double temp_sec = std::chrono::duration<double>(t_temp_end - t_temp_start).count();
    std::cout << " done (" << std::fixed << std::setprecision(1) << temp_sec << " s)" << std::endl;

    // Sputter-physics flags have no effect without --sputtering, so they are an error
    if (!sputter_physics_flag.empty() && !sputtering_enabled) {
        std::cerr << "Error: " << sputter_physics_flag << " requires --sputtering" << std::endl;
        return 1;
    }

    // Sputter parameter set. The legacy set (--sputter-legacy-params, implied by
    // --sputter-legacy-escape-only) takes its fixed values, then the overrides. The
    // current set derives the H2O escape fraction and launch temperature from the
    // binding energy U and fixes the fates of O2 and H2, so the overrides of those
    // four values are errors with it.
    if (sputter_cfg.legacyParams()) {
        sputter_cfg.applyLegacyParams();
    }
    for (const auto& [flag, v] : sputter_overrides) {
        const bool legacy_only = (flag == "--sputter-escape-h2o" || flag == "--sputter-escape-o2" ||
                                  flag == "--sputter-escape-h2" || flag == "--sputter-launch-temperature");
        const bool current_only = (flag == "--sputter-binding-energy" || flag == "--sputter-radiolysis-ea" ||
                                   flag == "--sputter-radiolysis-tref" || flag == "--sputter-radiolysis-q0");
        if (legacy_only && !sputter_cfg.legacyParams()) {
            std::cerr << "Error: " << flag << " applies to the legacy sputter parameters only. The current set "
                      << "derives the H2O escape fraction and launch temperature from the binding energy "
                      << "(--sputter-binding-energy, Sigmund-Thompson) so they cannot disagree; O2 is "
                      << "atmospheric loss and H2 escapes. Add --sputter-legacy-params to set it." << std::endl;
            return 1;
        }
        if (current_only && sputter_cfg.legacyParams()) {
            std::cerr << "Error: " << flag << " has no effect with the legacy sputter parameters" << std::endl;
            return 1;
        }
        if (flag == "--sputter-h2o-fraction") sputter_cfg.h2o_fraction = v;
        else if (flag == "--sputter-escape-h2o") sputter_cfg.h2o_escape_fraction = v;
        else if (flag == "--sputter-escape-o2") sputter_cfg.o2_escape_fraction = v;
        else if (flag == "--sputter-escape-h2") sputter_cfg.h2_escape_fraction = v;
        else if (flag == "--sputter-launch-temperature") {
            sputter_cfg.launch_temperature_K = v;
            sputter_cfg.launch_temperature_given = true;
        }
        else if (flag == "--sputter-binding-energy") sputter_cfg.binding_energy_eV = v;
        else if (flag == "--sputter-radiolysis-ea") sputter_cfg.radiolysis_activation_eV = v;
        else if (flag == "--sputter-radiolysis-tref") sputter_cfg.radiolysis_reference_K = v;
        else if (flag == "--sputter-radiolysis-q0") sputter_cfg.radiolysis_q0 = v;
        else if (flag == "--sputter-polar-enhancement") sputter_cfg.polar_enhancement = v;
    }
    if (!sputter_cfg.o2_map_path.empty() && sputter_cfg.legacyParams()) {
        std::cerr << "Error: --sputter-o2-map-absolute needs the current sputter parameters" << std::endl;
        return 1;
    }
    if (!sputter_cfg.ion_map_path.empty() && sputter_cfg.legacyParams()) {
        std::cerr << "Error: --sputter-ion-map / --sputter-ion-map-absolute need the current sputter "
                  << "parameters (not --sputter-legacy-params / --sputter-legacy-escape-only)" << std::endl;
        return 1;
    }
    if (sputter_cfg.legacyParams() && sputtering_enabled) {
        std::cerr << "WARNING: legacy sputter parameters (f_H2O 0.85, escape 0.10/0.90/0.95, "
                  << "stepped tau(T) on the whole yield with a 50 K cutoff, count-normalized weights). "
                  << "Reproduces earlier products only." << std::endl;
    }

    // Enable sputtering if requested
    if (sputtering_enabled) {
        std::cout << "\nEnabling magnetospheric plasma sputtering:" << std::endl;
        std::cout << "  Rate scale factor: " << sputtering_rate_scale << std::endl;
        std::cout << "  Hemisphere contrast: " << sputtering_hemisphere_contrast << std::endl;
        sputter_cfg.rate_scale = sputtering_rate_scale;
        sputter_cfg.hemisphere_contrast = sputtering_hemisphere_contrast;
        try {
            integrator.enableSputtering(sputter_cfg);
        } catch (const std::exception& e) {
            std::cerr << "Error: " << e.what() << std::endl;
            return 1;
        }
        if (!multiscale_enabled && !sputter_cfg.legacy_escape_only) {
            std::cerr << "WARNING: the per-timestep (non --multiscale) path still removes only "
                      << "the escaping share of sputtered mass and does not transport the rest; the "
                      << "mass-conserving sputter accounting is implemented in --multiscale only." << std::endl;
        }
    } else {
        std::cout << "\nSputtering disabled (sublimation-only mode)" << std::endl;
    }

    // Enable ice layer model if requested
    if (ice_layer_enabled) {
        std::cout << "\nEnabling ice layer model (lag deposit tracking):" << std::endl;
        std::cout << "  Dust volume fraction: " << (ice_layer_dust_fraction * 100) << "%" << std::endl;
        integrator.enableIceLayerModel(ice_layer_dust_fraction);
    }

    // Ice fraction from albedo: startup banner (every mode) and the hapke-intimate
    // initialization (before crystallization, whose state initializeFromConcentrations
    // would otherwise reset).
    std::cout << "\nIce fraction from albedo: " << ice_fraction_mode;
    if (ice_fraction_mode == "uniform") {
        if (ice_layer_enabled) {
            std::cout << " (default): non-ice volume fraction " << ice_layer_dust_fraction
                      << " on every face" << std::endl;
        } else {
            std::cout << " (default): ice layer model off" << std::endl;
        }
    } else if (ice_fraction_mode == "percentile") {
        std::cout << " (legacy --init-from-albedo-map): rank mapping between the P"
                  << albedo_percentile_low << " and P" << albedo_percentile_high
                  << " albedo percentiles. NOTE: this is not a physical inversion" << std::endl;
    } else {
        std::cout << " (intimate Hapke inversion of the Bond albedo map)" << std::endl;
        if (!integrator.initializeConcentrationsFromHapkeIntimate(hapke_cfg, albedo_config)) {
            std::cerr << "Error: hapke-intimate ice-fraction initialization failed" << std::endl;
            return 1;
        }
    }

    // Enable crystallization model if requested (requires ice layer model)
    if (crystallization_enabled) {
        std::cout << "\nEnabling ice crystallization model:" << std::endl;
        cryst_config.enabled = true;
        integrator.enableCrystallizationModel(cryst_config);
    }

    // Enable albedo-composition coupling if requested (requires ice layer model)
    if (albedo_coupling_enabled) {
        // Per-facet non-ice endmember map of the legacy linear model, loaded before the
        // coupling is enabled. With hapke-intimate these flags are errors (see above).
        if (!albedo_nonice_map_path.empty() || !albedo_maps_dir.empty()) {
            integrator.loadNoniceAlbedoMap(albedo_nonice_map_path, albedo_maps_dir);
        }

        // Initialize concentrations from albedo map if requested
        // (must come after loadNoniceAlbedoMap and enableIceLayerModel)
        if (init_from_albedo_map) {
            integrator.initializeConcentrationsFromAlbedoMap(
                albedo_percentile_low, albedo_percentile_high);
        }

        // Temperature reference: the albedo the thermal run used. There is no default.
        bool thermal_ok = false;
        if (!thermal_albedo_map_path.empty()) {
            std::cout << "\nThermal-run albedo: per-face map " << thermal_albedo_map_path
                      << " (--thermal-albedo-map)" << std::endl;
            thermal_ok = integrator.loadThermalAlbedoMap(thermal_albedo_map_path);
        } else if (!thermal_albedo_flag.empty()) {
            std::cout << "\nThermal-run albedo: uniform " << thermal_albedo << " (" << thermal_albedo_flag
                      << ")" << std::endl;
            thermal_ok = integrator.setThermalAlbedoUniform(thermal_albedo, "uniform " +
                std::to_string(thermal_albedo) + " (" + thermal_albedo_flag + ")");
        } else if (ice_fraction_mode == "hapke-intimate") {
            std::cout << "\nThermal-run albedo: per-face map " << hapke_cfg.albedo_map_path
                      << " (the hapke-intimate --ice-fraction-albedo-map, documented as the map the "
                      << "thermal run used; override with --thermal-albedo-map/--thermal-albedo)" << std::endl;
            thermal_ok = integrator.loadThermalAlbedoMap(hapke_cfg.albedo_map_path);
        } else {
            std::cerr << "Error: albedo coupling (mode " << ice_fraction_mode << ") needs the Bond albedo "
                      << "the thermal run used, because the temperatures are rescaled relative to it. "
                      << "Pass --thermal-albedo A (uniform thermal albedo, e.g. 0.5 for the Europa "
                      << "uniform-ice configs) or --thermal-albedo-map F (the per-face .bin the thermal "
                      << "run used). The exosphere will not guess it." << std::endl;
            return 1;
        }
        if (!thermal_ok) {
            std::cerr << "Error: could not set the thermal-run albedo" << std::endl;
            return 1;
        }
        checkThermalConfigAlbedoMode(ptm_dir, !thermal_albedo_map_path.empty() ||
            (thermal_albedo_flag.empty() && ice_fraction_mode == "hapke-intimate"));
        if (!integrator.enableAlbedoCoupling(albedo_config)) {
            std::cerr << "Error: albedo coupling could not be enabled" << std::endl;
            return 1;
        }
        // Temperature law at a refresh. --superstep-legacy-deposition, --no-albedo-step-limit
        // and sputtering with --sputter-legacy-escape-only imply --albedo-response rescale
        // unless --albedo-response is given.
        const bool legacy_repro = superstep_legacy_deposition || no_albedo_step_limit ||
                                  (sputtering_enabled && sputter_cfg.legacy_escape_only);
        if (legacy_repro && !albedo_response_flag && albedo_response == "diurnal") {
            albedo_response = "rescale";
            std::cerr << "WARNING [albedo-response]: "
                      << (superstep_legacy_deposition ? "--superstep-legacy-deposition"
                          : no_albedo_step_limit      ? "--no-albedo-step-limit"
                                                      : "--sputter-legacy-escape-only")
                      << " implies --albedo-response rescale (reproduces earlier products)" << std::endl;
        }
        if (albedo_response == "rescale") {
            std::cout << "Albedo response: rescale (legacy uniform ((1-A)/(1-A_ref))^(1/4) law)" << std::endl;
        } else if (!multiscale_enabled) {
            std::cout << "Albedo response: diurnal (inert here: only --multiscale refreshes temperatures)" << std::endl;
        } else {
            ptm::exosphere::ThermalColumn column;
            std::string col_err;
            if (!buildThermalColumnForRun(ptm_dir, column, col_err)) {
                std::cerr << "Error [albedo-response]: " << col_err << ". Use --albedo-response rescale for "
                          << "this thermal run." << std::endl;
                return 1;
            }
            std::cout << "\nAlbedo response: diurnal; thermal column " << column.layers() << " layers, top dz "
                      << std::setprecision(6) << std::defaultfloat << (column.z[1] - column.z[0]) << " m, z_max "
                      << column.z.back() << " m, emissivity " << column.emissivity << ", Qb " << column.Qb
                      << " W/m^2, R350 " << column.R350 << ", period " << column.period_s << " s" << std::endl;
            integrator.setDiurnalTrustRadius(albedo_response_trust);
            if (!integrator.prepareDiurnalAlbedoResponse(column, ptm_dir, ptm::exosphere::DiurnalResponseOptions())) {
                std::cerr << "Error: the diurnal albedo response could not be built (see above)" << std::endl;
                return 1;
            }
        }
        if (!multiscale_enabled) {
            std::cout << "WARNING: albedo coupling refreshes temperatures only in --multiscale mode. "
                      << "This standard-mode run exports bond_albedo but keeps the thermal-run "
                      << "temperatures unchanged." << std::endl;
        }
    } else if (!thermal_albedo_flag.empty() || !thermal_albedo_map_path.empty()) {
        std::cerr << "Error: " << (thermal_albedo_map_path.empty() ? thermal_albedo_flag
                                                                   : std::string("--thermal-albedo-map"))
                  << " is used only with albedo coupling (--albedo-coupling or an "
                  << "--ice-fraction-from-albedo mode other than uniform)" << std::endl;
        return 1;
    }

    if (albedo_response_flag && !albedo_coupling_enabled) {
        std::cerr << "WARNING: --albedo-response " << albedo_response << " is inert without albedo coupling "
                  << "(the temperatures are never refreshed)" << std::endl;
    }

    // Run simulation based on mode
    if (multiscale_enabled) {
        // Multi-timescale evolution over geological timescales
        std::cout << "\nRunning multi-timescale evolution:" << std::endl;
        std::cout << "  Epochs: " << multiscale_epochs << std::endl;
        std::cout << "  Cycles per epoch: " << multiscale_cycles_per_epoch << std::endl;
        std::cout << "  Export interval: " << multiscale_export_interval << " epochs" << std::endl;
        std::cout << "  Diurnal-cycle refresh: epoch 0"
                  << (albedo_coupling_enabled ? " + albedo-coupling temperature updates" : " only")
                  << " (closed-form super-stepping always on)" << std::endl;

        // Calculate total simulation time for display
        double diurnal_period = 3.5512 * 24.0 * 3600.0;  // Europa's day [s]
        double epoch_duration = multiscale_cycles_per_epoch * diurnal_period;
        double total_years = multiscale_epochs * epoch_duration / (365.25 * 24.0 * 3600.0);
        std::cout << "  Total simulation time: " << std::scientific << std::setprecision(2)
                  << total_years << " years" << std::endl;

        // Set convergence thresholds if user specified them
        if (convergence_threshold >= 0.0) {
            integrator.setConvergenceThreshold(convergence_threshold);
        }
        if (flux_convergence_threshold >= 0.0) {
            integrator.setFluxConvergenceThreshold(flux_convergence_threshold);
        }
        integrator.setSuperstepConsistentDeposition(!superstep_legacy_deposition);
        if (sputtering_enabled && sputter_cfg.legacy_escape_only && !no_albedo_step_limit) {
            no_albedo_step_limit = true;
            std::cerr << "WARNING: --sputter-legacy-escape-only implies --no-albedo-step-limit "
                      << "(reproduces earlier products)" << std::endl;
        }
        if (no_albedo_step_limit && albedo_coupling_enabled) {
            std::cerr << "WARNING: --no-albedo-step-limit: super-steps are not limited by the albedo "
                      << "change, so the temperature refresh can lag by a whole step (the answer then depends "
                      << "on the step size). Reproduces earlier products only." << std::endl;
        }
        integrator.setAlbedoStepLimit(!no_albedo_step_limit);
        if (sputtering_enabled && sputter_cfg.legacy_escape_only) albedo_refresh_global = true;
        integrator.setLocalAlbedoRefresh(!albedo_refresh_global, albedo_refresh_tol, albedo_refresh_fraction);
        if (!albedo_refresh_global && albedo_refresh_fraction > 0.0 && albedo_coupling_enabled) {
            std::cerr << "WARNING: --albedo-refresh-fraction " << albedo_refresh_fraction
                      << ": faces are re-based at different times, which injects face-scale temperature "
                      << "jitter; the albedo-sublimation feedback is linearly unstable on warm faces "
                      << "and amplifies it, so local extremes can differ from the coherent "
                      << "refresh (cosine test case: max non-ice 35.9% vs 18.2%)." << std::endl;
        }
        integrator.setMaxSuperstepEpochs(max_superstep_epochs);
        integrator.setGardenSubcycle(garden_subcycle_kappa, 1024);
        if (garden_subcycle_kappa == 0.0) {
            std::cerr << "WARNING: --garden-subcycle-kappa 0: garden-step subcycling OFF (legacy; "
                      << "exhausted-box faces then depend on the super-step length)" << std::endl;
        }
        // Lag-layer diffusion barrier (default on). --superstep-legacy-deposition and
        // --sputter-legacy-escape-only imply --no-lag-barrier, with a warning.
        if (!no_lag_barrier && (superstep_legacy_deposition ||
                                (sputtering_enabled && sputter_cfg.legacy_escape_only))) {
            if (!lag_param_flag.empty()) {
                std::cerr << "Error: " << lag_param_flag << " needs the lag barrier, which the legacy reproduction "
                          << "flags (--superstep-legacy-deposition, --sputter-legacy-escape-only) switch off"
                          << std::endl;
                return 1;
            }
            no_lag_barrier = true;
            std::cerr << "WARNING [lag]: " << (superstep_legacy_deposition ? "--superstep-legacy-deposition"
                                                                           : "--sputter-legacy-escape-only")
                      << " implies --no-lag-barrier (reproduces products made without the lag)" << std::endl;
        }
        lag_cfg.enabled = !no_lag_barrier;
        if (!garden_param_flag.empty() && (no_lag_barrier || no_gardening)) {
            std::cerr << "Error: " << garden_param_flag << " needs gardening (not --no-gardening / --no-lag-barrier)"
                      << std::endl;
            return 1;
        }
        lag_cfg.gardening = lag_cfg.enabled && !no_gardening;
        // Box deepening: --gardening-k99 if given, else K99 from the case, h and c
        if (!lag_cfg.garden_K99_explicit) lag_cfg.box_K99 = lag_cfg.costelloK99();
        lag_cfg.sputter_shield = lag_cfg.enabled && !no_sputter_shield && sputtering_enabled;
        if (lag_cfg.enabled && !lag_cfg.gardenMode()) {
            std::cerr << "WARNING: --no-gardening --no-sputter-shield: the lag model "
                      << "(no gardening, fixed 5 cm box, H2O ejection unbarriered)" << std::endl;
        }
        integrator.setLagBarrier(lag_cfg);
        if (diurnal_stride > 1) {
            integrator.setDiurnalStride(diurnal_stride);
            std::cout << "  Diurnal accumulation stride: " << diurnal_stride << std::endl;
        }
        try {
            integrator.runMultiTimescaleSimulation(multiscale_epochs,
                                                    multiscale_cycles_per_epoch,
                                                    multiscale_export_interval,
                                                    analytical_acceleration,
                                                    cache_refresh_interval);
        } catch (const std::exception& e) {
            // For example an invalid EXO_DEP_SMOOTH_DEG. Print the reason and stop.
            std::cerr << "Error: " << e.what() << std::endl;
            return 1;
        }
    } else {
        if (ice_layer_enabled && !no_lag_barrier) {
            std::cerr << "WARNING [lag]: the lag-layer diffusion barrier is a --multiscale model; this "
                      << "per-timestep run uses the legacy well-mixed ice layer" << std::endl;
        }
        // Per-timestep diurnal simulation, 3600 s step, every step exported
        std::cout << "\nRunning standard diurnal simulation..." << std::endl;
        integrator.runSimulation(3600.0, true);
    }

    std::cout << "Exosphere simulation finished. Results in: " << output_dir << std::endl;
    return 0;
}