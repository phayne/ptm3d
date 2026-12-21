/**
 * @file thermal_model.h
 * @brief One-dimensional subsurface heat conduction for each mesh facet.
 *
 * Each facet carries a column of layers that obeys the heat equation
 * rho cp dT/dt = d/dz (k dT/dz), with temperature-dependent conductivity
 * and heat capacity (Hayne et al., 2017, Appendix A). The column is advanced
 * by Crank-Nicolson on a nonuniform grid. The surface temperature follows from
 * the radiative balance at z = 0 and the bottom boundary carries the interior
 * heat flow. This header defines the scalar column (Profile, Model), the
 * eight-facet SIMD batch (ThermalBatchSoA) and the surface-balance solver
 * shared by both.
 */
#ifndef THERMAL_MODEL_H
#define THERMAL_MODEL_H

#include <vector>
#include <cmath>
#include <cstdint>
#include <limits>
#include "../constants/stefan_boltzmann.h"
#include <string>
#include <memory>
#include <iostream>
#include <chrono>
#include <sstream>
#include <iomanip>
#include "eigen_config.h"
#include <map>
#include "planetary_properties.h"
#include "conductivity_model.h"    // k(T, rho) laws: Hayne et al. (2017), Martinez and Siegler (2021)
#include "eq_seed.h"               // initial temperature profile shared by all solver paths
#include "../maps/spatial_map.h"

namespace thermal {

// Fast power computation helpers - inline for header optimization
inline double pow2(double x) { return x * x; }
inline double pow3(double x) { return x * x * x; }
inline double pow4(double x) { double x2 = x * x; return x2 * x2; }

// Simple aligned allocator for vector data buffers
template <typename T, std::size_t Alignment = 64>
struct AlignedAllocator {
    using value_type = T;
    AlignedAllocator() noexcept {}
    template <class U> AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    T* allocate(std::size_t n) {
        void* p = nullptr;
    #if defined(_MSC_VER)
        p = _aligned_malloc(n * sizeof(T), Alignment);
        if (!p) throw std::bad_alloc();
    #else
        if (posix_memalign(&p, Alignment, n * sizeof(T)) != 0) throw std::bad_alloc();
    #endif
        return reinterpret_cast<T*>(p);
    }
    void deallocate(T* p, std::size_t) noexcept {
    #if defined(_MSC_VER)
        _aligned_free(p);
    #else
        free(p);
    #endif
    }
    template <class U> struct rebind { using other = AlignedAllocator<U, Alignment>; };
};

template <typename T>
using aligned_vector = std::vector<T, AlignedAllocator<T, 64>>;

// Forward declarations
class Planet;
class Profile;
class Config;

class ProgressBar {
private:
    int total;
    int current;
    int barWidth;
    std::string prefix;
    bool enabled;
    bool completed;
    int last_percentage;
    std::chrono::steady_clock::time_point start_time;
    bool started;

    // Format a duration in seconds as "Xs", "Xm Ys", or "XhYm" depending
    // on magnitude. Keep it short so the progress line stays readable.
    static std::string format_duration(double seconds) {
        if (seconds < 0.0 || !std::isfinite(seconds)) return "?";
        if (seconds < 60.0) {
            std::ostringstream o; o << std::fixed << std::setprecision(0)
                                     << seconds << "s"; return o.str();
        }
        if (seconds < 3600.0) {
            int m = static_cast<int>(seconds / 60.0);
            int s = static_cast<int>(seconds - m * 60);
            std::ostringstream o; o << m << "m " << s << "s"; return o.str();
        }
        int h = static_cast<int>(seconds / 3600.0);
        int m = static_cast<int>((seconds - h * 3600.0) / 60.0);
        std::ostringstream o; o << h << "h" << m << "m"; return o.str();
    }

public:
    ProgressBar(int total, const std::string& prefix = "Progress", int barWidth = 50, bool enabled = true)
        : total(total), current(0), barWidth(barWidth), prefix(prefix), enabled(enabled),
          completed(false), last_percentage(-1), started(false) {}

    void update(int current) {
        if (!enabled) return;
        this->current = current;

        // Nothing more to print once the bar is complete
        if (completed) return;

        // Lazily start the wall-clock timer on first real update.
        if (!started) {
            start_time = std::chrono::steady_clock::now();
            started = true;
        }

        // Calculate percentage
        float percent = static_cast<float>(current) / total;
        int percentage = static_cast<int>(percent * 100);

        // Only update display if percentage has changed (prevents duplicate output)
        if (percentage == last_percentage && current < total) {
            return;
        }
        last_percentage = percentage;

        int filledWidth = static_cast<int>(barWidth * percent);

        // Build progress bar string
        std::cerr << "\r" << prefix << " [";
        for (int i = 0; i < barWidth; ++i) {
            if (i < filledWidth) std::cerr << "=";
            else if (i == filledWidth) std::cerr << ">";
            else std::cerr << " ";
        }

        // Percentage, elapsed time and ETA. The ETA is shown only after the
        // first few percent, when it becomes meaningful.
        std::cerr << "] " << percentage << "%";
        if (started) {
            auto now = std::chrono::steady_clock::now();
            double elapsed_s = std::chrono::duration<double>(now - start_time).count();
            std::cerr << " | elapsed " << format_duration(elapsed_s);
            if (percent > 0.01 && current < total) {
                double eta_s = elapsed_s * (1.0 - percent) / percent;
                std::cerr << ", ETA " << format_duration(eta_s);
            }
            std::cerr << "       ";  // pad for shrinking ETA strings
        }
        std::cerr.flush();

        // Mark as completed and add newline when reaching 100%
        if (current >= total) {
            std::cerr << std::endl;
            completed = true;
        }
    }

    void finish() {
        if (enabled && !completed) {
            update(total);
        }
    }
};

// Stefan-Boltzmann constant [W m^-2 K^-4] (defined in constants/stefan_boltzmann.h)
const double SIGMA_SB = ptm::kStefanBoltzmann;
// Lower bound on any node temperature [K]: the cosmic microwave background
const double ABSOLUTE_ZERO_K = 2.7;

// Temperatures have no upper bound on any solver path. The only lower bounds
// are ABSOLUTE_ZERO_K and, where Qb > 0, the geothermal floor
// T_geo = (Qb/(eps*sigma))^(1/4): the temperature at which a surface in
// steady darkness radiates exactly the interior heat flow. The floor removes
// numerical undershoot after a sharp sunlit-to-shadow transition. A converged
// dark column approaches T_geo from above, so there the floor has no effect.

// Surface energy balance solver constants (see solveSurfaceBC)
constexpr double kSurfaceBCTolK    = 1e-4;   // convergence tolerance on surface temperature [K]
constexpr int    kSurfaceBCMaxIter = 10;     // maximum Newton iterations
constexpr double kSurfaceBCUlpC    = 2.0;    // round-off floor, in units of eps_mach*T0*|df|
constexpr double kSurfaceBCCoolCap   = 0.5;  // largest cooling step, as a fraction of T0
constexpr double kSurfaceBCGrowthCap = 4.0;  // largest warming step, as a multiple of T0

/// Surface temperature and convergence diagnostics returned by solveSurfaceBC().
struct SurfaceBCSolution {
    double T            = 0.0;   // root of the surface energy balance [K]
    double residual_K   = 0.0;   // achieved |f| / (4*eps*sigma*T^3)   [K]
    int    iterations   = 0;     // Newton steps taken
    bool   hit_iter_cap = false; // gave up at kSurfaceBCMaxIter
    bool   ulp_limited  = false; // exited on the round-off floor, not on tol_K
    bool   growth_capped = false;// the warming-step limiter fired
};

/**
 * @brief Convergence tolerance of the surface balance [K].
 *
 * Returns kSurfaceBCTolK unless the environment variable PTM_SURFACE_BC_TOLK
 * sets another positive value. The override is for tests that vary the
 * tolerance to separate surface-solver error from interior discretization
 * error. The Crank-Nicolson steady state does not depend on dt, so dt cannot
 * make that separation.
 *
 * @return Tolerance [K].
 */
double surfaceBCTolK();

/// Add one solve to the per-run convergence summary printed by
/// reportSurfaceNewtonStats().
void noteSurfaceBCSolution(const SurfaceBCSolution& s);

/**
 * @brief Solve the surface energy balance for the surface temperature.
 *
 * The surface node has no heat capacity, so at every step its temperature T
 * satisfies
 *
 *     f(T) = Qs + k0 (T1 - T)/dz0 - eps sigma T^4 = 0
 *
 * (Hayne et al., 2017, Eq. A7), with the conductive flux written as a
 * two-point difference between the surface and the first interior node.
 * f is decreasing and concave, and the seed max(T_eq, T1), with
 * T_eq = (Qs/(eps sigma))^(1/4), lies at or above the root. Undamped Newton
 * iteration therefore converges monotonically from above. A seed at the
 * previous surface temperature lies below the root after a sharp rise in
 * Qs, at sunrise, and the iteration then overshoots.
 *
 * Iteration stops when |f| / (4 eps sigma T^3) <= tol_K, which is the
 * temperature error in kelvin on a steady column. In the float32 OpenCL kernel
 * the round-off in f is comparable to tol_K at about 24 K, so the test also
 * accepts a residual at the round-off floor and reports it through
 * ulp_limited. A sweep over five decades of k0/dz0 and Qs = 0-5444 W m^-2
 * (tools/test_surface_newton.cpp) gives a worst-case error of 1.8e-4 K.
 *
 * @param Qs     Absorbed flux at the surface [W m^-2], >= 0
 * @param T1     Temperature of the first interior node [K]
 * @param k0     Thermal conductivity at the surface node [W m^-1 K^-1]
 * @param dz0    Thickness of the top layer [m], > 0
 * @param eps    Infrared emissivity, 0-1
 * @param sigma  Stefan-Boltzmann constant [W m^-2 K^-4]
 * @param tol_K  Convergence tolerance [K], normally surfaceBCTolK()
 * @return Surface temperature and convergence diagnostics.
 * @note The OpenCL kernel (gpu/thermal_kernels.cl) implements the same
 *       algorithm in float32 with the same constants. Change both together.
 */
inline SurfaceBCSolution solveSurfaceBC(double Qs, double T1, double k0, double dz0,
                                        double eps, double sigma, double tol_K) {
    SurfaceBCSolution out;

    // Seed at the upper end of the bracket [min(T_eq, T1), max(T_eq, T1)]
    double Tn = T1;
    if (Qs > 0.0) {
        // sqrt(sqrt(x)) is both faster and more accurate than pow(x, 0.25)
        const double T_eq = std::sqrt(std::sqrt(Qs / (eps * sigma)));
        if (T_eq > Tn) Tn = T_eq;
    }

    const double eps_mach = std::numeric_limits<double>::epsilon();
    double h_rad = 0.0, f = 0.0;
    int iter = 0;
    for (; iter < kSurfaceBCMaxIter; ++iter) {
        const double T0  = Tn;
        const double T03 = T0 * T0 * T0;

        f = Qs + k0 * (T1 - T0) / dz0 - eps * sigma * T03 * T0;
        double df = -k0 / dz0 - 4.0 * eps * sigma * T03;
        if (std::abs(df) < 1e-10) df = -1e-10;
        h_rad = 4.0 * eps * sigma * T03;

        // Always take at least one Newton step. Testing before the first step
        // would accept any starting value already within tol_K of the root, and
        // a slowly drifting column with Qb = 0 would then stop short by up to
        // tol_K instead of converging.
        if (iter > 0) {
            const double tol_res = tol_K * h_rad;
            const double tol_ulp = kSurfaceBCUlpC * std::abs(df) * eps_mach * T0;
            if (std::abs(f) <= tol_res || std::abs(f) <= tol_ulp) {
                out.ulp_limited = (std::abs(f) > tol_res);
                break;
            }
        }

        double dTi = f / df;   // full Newton step (no relaxation)

        // Limit the step size. The cooling limit keeps every iterate positive
        // when df -> 0 on a cold, poorly conducting surface. The warming limit
        // cannot be reached from the seed above. It is wide (4 T0) so that it
        // would not stall the iteration if it were, and growth_capped reports
        // any case where it acts.
        const double cool_cap   = kSurfaceBCCoolCap * T0;
        const double growth_cap = kSurfaceBCGrowthCap * T0;
        if (dTi >  cool_cap) dTi = cool_cap;
        if (dTi < -growth_cap) { dTi = -growth_cap; out.growth_capped = true; }
        Tn = T0 - dTi;
    }

    // Residual of the accepted iterate. If the iteration cap was reached, this
    // is the residual one step earlier, which is the larger of the two.
    out.T          = Tn;
    out.residual_K  = (h_rad > 0.0) ? std::abs(f) / h_rad : std::abs(f);
    out.iterations  = iter;
    out.hit_iter_cap = (iter >= kSurfaceBCMaxIter);
    return out;
}

/**
 * @brief True if the experimental option PTM_SOLVER_EQFIX is set.
 *
 * The option removes the geothermal floor T_geo, leaving only ABSOLUTE_ZERO_K
 * as a lower bound. It is off by default. The value is read once per process
 * and must be the same for every facet.
 *
 * @note Implemented on the CPU scalar path only. The CPU SIMD batch and GPU
 *       paths always apply the floor and stop with an error if the option is set.
 */
bool solverEqFixEnabled();

/// Print the surface-balance convergence summary for the run, with a warning
/// if the warming-step limiter or the iteration cap was ever reached.
void reportSurfaceNewtonStats();

/// Count nodes that the geothermal floor would have raised when
/// PTM_SOLVER_EQFIX removes it.
void noteTgeoRelease(long long would_clamp, long long tested);

/// Radiative conductivity coefficient chi/350^3 [K^-3] (Hayne et al., 2017, Eq. A4).
double R350(double chi);
/// Thermal skin depth sqrt(kappa P / pi) [m] for period P [s] and diffusivity kappa [m^2 s^-1].
double skinDepth(double P, double kappa);
/// Depth grid [m] with top layer thickness zs/m, each layer (1 + 1/n) thicker
/// than the one above, to a depth of b skin depths zs.
std::vector<double> spatialGrid(double zs, int m, int n, int b);
/// Like spatialGrid(), but with no layer thinner than max(1 mm, skin_depth/100),
/// and a top layer one growth step thicker, (skin_depth/m)(1 + 1/n).
std::vector<double> generateStableGrid(double skin_depth, int m, int n, int b, bool verbose = false);
double albedoVar(double A0, double a, double b, double i);
/// Noon radiative equilibrium temperature [K] at latitude lat [rad] for zero
/// solar declination: ((1 - A) S cos(lat) / (eps sigma))^(1/4).
double T_radeq(const Planet& planet, double lat);
/// T_radeq/sqrt(2) [K], a rough mean surface temperature at latitude lat [rad].
/// At lat = 0 it is the temperature of an isothermal body (Hayne et al., 2017,
/// Eq. A35). Not used by the current solvers.
double T_eq(const Planet& planet, double lat);
std::vector<double> heatCapacity(const Planet& planet, const std::vector<double>& T);
std::vector<double> thermCond(const std::vector<double>& kc, const std::vector<double>& T, double R350);
/// Set the surface node of p from the energy balance with absorbed flux Qs [W m^-2].
void surfTemp(Profile& p, double Qs);
/// Set the bottom node of p so the bottom layer conducts the interior heat flow Qb [W m^-2].
void botTemp(Profile& p, double Qb);

/**
 * @brief Surface temperature to report at an output time [K].
 *
 * Solves the surface balance with the absorbed flux Qs at the output time and
 * the column as it stands at that time, and applies the same lower bound as
 * Profile::update_T(). The column is not modified.
 *
 * @param p   Column at the output time
 * @param Qs  Absorbed flux at the output time [W m^-2]
 * @param Qb  Interior heat flow [W m^-2]
 * @return Surface temperature [K].
 */
double outputSurfaceTemp(const Profile& p, double Qs, double Qb);

/**
 * @brief Largest stable explicit time step for the column [s].
 *
 * Returns the smallest 0.49 dz^2/kappa over the nodes below the surface, with
 * dz the spacing below each node (above it for the bottom node), and at most
 * day/NPERDAY.
 *
 * @param p        Column
 * @param planet   Body properties (not used)
 * @param day      Solar day [s]
 * @param config   Solver settings, of which only NPERDAY is used
 * @param verbose  Print the critical layer
 * @return Time step [s].
 */
double getTimeStep(const Profile& p, const Planet& planet, double day,
                   const Config& config, bool verbose = false);

/// Numerical and physical settings shared by every column solver.
class Config {
public:
    // Physical constants
    double sigma = SIGMA_SB;  // Stefan-Boltzmann constant [W m^-2 K^-4]
    double S0 = 1361.0;       // Solar constant at 1 AU [W m^-2]
    double chi = 2.7;         // Radiative conductivity parameter (form of Mitchell and de Pater, 1994, value from Hayne et al., 2017)

    // Numerical parameters
    double F = 0.5;           // Fourier mesh number, must be <= 0.5 for stability
    int m = 10;               // Number of layers in upper skin depth
    int n = 15;               // Layer growth factor (non-adaptive grid only)
    // Depth of the bottom boundary, in diurnal skin depths of the surface
    // layer (about 47 cm on the Moon for b = 15). The denser, more conductive
    // deep regolith and the radiative term, which roughly doubles k at depth,
    // lengthen the local skin depth, so the bottom lies about seven local
    // e-folding depths down. There the diurnal amplitude is about 0.1 K at the
    // lunar equator.
    int b = 15;

    // Adaptive grid controls
    bool   ADAPTIVE_GRID = true;     // Use per-profile adaptive grid instead of fixed geometric
    double R_MAX         = 2.0;     // Max per-step growth factor for dz (geometric stretching cap)
    // Minimum number of layers per local skin depth at depth, where the
    // near-surface refinement (m, RES_DECAY_SKINS) has decayed away. This sets
    // the deep layer thickness (see generateAdaptiveGrid).
    double MIN_LAYERS_DEEP_PER_SKIN = 0.5;
    // Columns whose uncoarsened grid has fewer layers than this are not
    // coarsened at depth. They lie entirely within a few skin depths of the
    // surface, as on small asteroids, and coarsening would only lose accuracy.
    int    MIN_TOTAL_LAYERS_FOR_DEEP_COARSENING = 20;
    double RES_DECAY_SKINS = 3.0;    // e-folding depth (in skin depths) for resolution decay
    
    // Accuracy and duration of the calculation
    double DTSURF = 0.1;      // Surface temperature accuracy [K] (not read by the current solvers)
    int NYEARSEQ = 1;         // Equilibration time [orbits]
    int NPERDAY = 24;         // Minimum number of time steps per diurnal cycle
    // Substeps per diurnal cycle for the Crank-Nicolson solver. The scheme is
    // unconditionally stable, so these are set by accuracy. Against a
    // fine-step reference the worst error is slightly under 1 K at 192 steps
    // per day and about 0.2 K at 768 (tools/test_equilibration_dt.cpp). With
    // m = 10 the top-layer Fourier number pi m^2 / N is about 1.6 and 0.4 at
    // the grid's reference diffusivity. The actual value is 1.5 to 8 times
    // larger, because the surface diffusivity exceeds that reference (see
    // topCellFourierNumber).
    // 0 falls back to the explicit stability limit from getTimeStep().
    int EQUILIBRATION_STEPS_PER_DAY = 192;  // target steps-per-day in fastEquilibrate
    int MAIN_LOOP_STEPS_PER_DAY     = 768;  // target steps-per-day in Model::run main loop
    double DTBOT = 0.1;       // Bottom layer temperature accuracy [K] (not read by the current solvers)

    // Radiative conductivity coefficient chi/350^3 [K^-3]
    double getR350() const { return R350(chi); }

    // Initial temperature profile (thermal/eq_seed.h). Physical: the steady
    // conductive profile for each facet's mean absorbed flux. Legacy: the
    // initial condition and analytic pre-conditioning of earlier versions,
    // kept to reproduce older results.
    EqSeedMode spinup_seed = EqSeedMode::Physical;
    // Surface temperature from which the initial profile is built. Lumped: the
    // cycle mean for a lumped substrate. Warm: the fourth-moment temperature
    // T_w of earlier versions. Used only when the facet's flux series is given.
    EqSeedAnchor seed_anchor = EqSeedAnchor::Lumped;
    // True when radiation exchange is on, so a facet's absorbed flux depends
    // on its neighbors' temperatures. The lumped anchor assumes an external
    // flux and is then not used. Set from radiation.enabled.
    bool seed_forcing_radiation_coupled = false;
    // If true, a facet whose forcing has both diurnal and seasonal cycles uses T_w
    // instead of the lumped anchor (thermal.seed_anchor_refuse_two_timescale).
    bool seed_anchor_refuse_two_timescale = false;
    // Number of equilibration samples at the start of the flux series, or 0.
    // When the equilibration and output windows are sampled at different
    // intervals, the combined series is unevenly spaced and the lumped anchor
    // cannot use it. The anchor is then computed from the first
    // seed_forcing_steps samples alone, provided they are evenly spaced.
    int seed_forcing_steps = 0;
    // thermal.seed_window: eq_span. If true and seed_forcing_steps > 0, the
    // anchor is always computed from the equilibration samples, and it is also
    // used under radiation coupling, since those samples already contain the
    // scattered and thermal flux the column receives.
    bool seed_window_eq_span = false;
    // Length of the analytic clear-sky pre-conditioning on the CPU, in diurnal
    // cycles. Negative: follow spinup_seed (0 for Physical, NYEARSEQ years for
    // Legacy). Any non-zero value is reported in the run log.
    double analytic_seed_cycles = -1.0;

    // Regolith conductivity law, Hayne2017 by default. It is held here
    // rather than on Planet because each solver entry point constructs its own
    // Planet from the body name, discarding settings made on the caller's copy,
    // while the same Config reaches every solver.
    ConductivityModel conductivity_model = ConductivityModel::Hayne2017;

    // Material property update interval
    int MATERIAL_UPDATE_INTERVAL = 1;

    // Not read by the current solvers (the surface balance uses solveSurfaceBC)
    double RELAXATION_FACTOR = 0.7;
    int MAX_ITERATIONS = 10;
    double TEMP_TOLERANCE = 0.1;
    double MIN_DERIVATIVE = 1e-10;

    // Solver control and adaptive stepping
    bool IMPLICIT_ALL = true;            // Force implicit (Thomas) for all layer counts
    int  THOMAS_LIMIT = 4096;            // Also use Thomas up to this size if IMPLICIT_ALL == false

    bool MULTIRATE_ADAPTIVE_STEP = true; // Enable adaptive dt using surface-controlled criterion
    double SURF_DMAX = 0.1;              // Target max |ΔT_surface| per step [K]
    double DT_GROW = 1.0;                // Factor to grow dt_scale when changes are small
    double DT_SHRINK = 0.1;              // Factor to shrink dt_scale when changes are large
    double MAX_DT_SCALE = 8.0;           // Cap for dt scaling (relative to base dt)

    // Event-aware dt control for sharp flux transitions (e.g., eclipses)
    bool  EVENT_AWARE_DT     = true;   // enable derivative-based dt refinement
    double FLUX_DERIV_THRESH = 0.0005;    // |dQ/dt| threshold [W m^-2 s^-1] to trigger refinement
    double FLUX_DQ_TARGET    = 0.1;    // target max |ΔQ| per step [W m^-2]
    double MIN_EVENT_DT      = 0.25;   // minimum dt during events [s]

    // Custom properties storage
    std::map<std::string, std::string> custom_properties;
    
    // Get a custom property with default value if not found
    std::string getProperty(const std::string& key, const std::string& default_value = "") const {
        auto it = custom_properties.find(key);
        return (it != custom_properties.end()) ? it->second : default_value;
    }
    
    // Get a custom property as integer
    int getPropertyInt(const std::string& key, int defaultValue = 0) const {
        auto it = custom_properties.find(key);
        return (it != custom_properties.end()) ? std::stoi(it->second) : defaultValue;
    }
    
    // Get a custom property as boolean
    bool getPropertyBool(const std::string& key, bool defaultValue = false) const {
        auto it = custom_properties.find(key);
        return (it != custom_properties.end()) ? (it->second == "true") : defaultValue;
    }
    
    // Get a custom property as double
    double getPropertyDouble(const std::string& key, double defaultValue = 0.0) const {
        auto it = custom_properties.find(key);
        return (it != custom_properties.end()) ? std::stod(it->second) : defaultValue;
    }
    
    // Set a custom property
    void setProperty(const std::string& key, const std::string& value) {
        custom_properties[key] = value;
    }
    
    // Set a custom property as integer
    void setProperty(const std::string& key, int value) {
        custom_properties[key] = std::to_string(value);
    }
    
    // Set a custom property as boolean
    void setProperty(const std::string& key, bool value) {
        custom_properties[key] = value ? "true" : "false";
    }
    
    // Set a custom property as double
    void setProperty(const std::string& key, double value) {
        custom_properties[key] = std::to_string(value);
    }

    // Debug output configuration
    bool THERMAL_DEBUG = false;              // Enable thermal debug output for equatorial face
    std::string DEBUG_OUTPUT_DIR = "";       // Output directory for debug file (empty = /tmp)
    double DEBUG_LAT_THRESHOLD = 10.0;       // Maximum latitude (degrees) for debug face selection
};

/**
 * @brief Depth grid [m] for one column, adapted to its local skin depth.
 *
 * The top layer is delta/max(m, 4) thick, with delta = sqrt(2 kappa/omega)
 * the diurnal skin depth at the surface. Layers thicken downward by at most
 * R_MAX per layer while keeping at least MIN_LAYERS_DEEP_PER_SKIN layers per
 * local skin depth, to a total depth of b surface skin depths.
 */
std::vector<double> generateAdaptiveGrid(const Planet& planet, const Config& config, bool verbose = false);

/**
 * @brief Fourier number of the top layer, Fo0 = kappa_0 dt / dz_0^2.
 *
 * Crank-Nicolson is stable for any Fo0, but the amplification factor of the
 * shortest mode, (1 - 2 Fo0)/(1 + 2 Fo0) on a uniform grid, is negative for
 * Fo0 > 1/2, so a sharp change in forcing then decays with oscillation. On the
 * stretched default lunar grids it turns negative near Fo0 = 0.6. The default
 * warning threshold fo_warn = 1 is therefore above the onset of ringing. On
 * the adaptive grid, dz_0 = delta/m (m >= 4 there), with delta computed from
 * kappa_ref, the diffusivity for the contact conductivity and cp at 200 K. So
 * Fo0 = (kappa_0/kappa_ref) pi m^2 / (steps per solar day). The ratio
 * kappa_0/kappa_ref depends on the surface temperature, not on m or the
 * body's skin depth. On the Moon it is at least 1.5 (near 200 K), about 2
 * at 100 K and 3 at 390 K, and about 8 at 25 K, where cp is small.
 */
double topCellFourierNumber(const Profile& profile, double dt);

/**
 * @brief Warn once per process if the top-layer Fourier number exceeds fo_warn.
 *
 * The CPU solvers use a fixed number of steps per day, so refining the grid
 * raises Fo0 as m^2. The GPU solver chooses its own substeps to keep Fo0 below
 * 0.49, subject to a cap on substeps per output step. This check only reports.
 * It changes neither the grid nor the step.
 */
void warnIfTopCellFourierHigh(const Profile& profile, double dt,
                              const char* context, double fo_warn = 1.0);

void autoTuneTimeStepping(const Planet& planet,
                          double lat,
                          const Profile& profile,
                          Config& cfg,
                          const std::vector<double>& flux_times = {},
                          const std::vector<double>& flux_values = {},
                          bool verbose = false);

/**
 * @brief Bulk and thermophysical properties of a planetary body.
 *
 * Property values for the Moon follow Hayne et al. (2017, Table A1). Other
 * bodies are defined in planetary_properties.h. Density and contact
 * conductivity vary with depth z as f(z) = f_d - (f_d - f_s) exp(-z/H).
 */
class Planet {
public:
    std::string name;
    double albedo;    // Bond albedo at normal incidence A0
    double emissivity;// Infrared emissivity
    double day;       // Solar day [s]
    double year;      // Orbital period [s]
    double rAU;       // Distance from Sun [AU]
    double S;         // Solar flux at the body's distance [W m^-2]
    double Qb;        // Interior heat flow [W m^-2]
    double ks;        // Contact conductivity at the surface [W m^-1 K^-1]
    double kd;        // Contact conductivity at depth [W m^-1 K^-1]
    double rhos;      // Density at the surface [kg m^-3]
    double rhod;      // Density at depth [kg m^-3]
    double H;         // e-folding depth of density and conductivity [m]
    double cp0;       // Constant term c0 of the heat capacity polynomial [J kg^-1 K^-1]
    std::vector<double> cpCoeff; // c1, c2, ... with cp(T) = c0 + c1 T + c2 T^2 + ... (empty: cp = c0)
    std::vector<double> albedoCoef; // a, b of the incidence-angle albedo law
    double body_radius_km = 0.0; // Mean body radius [km], 0 = use the mesh as given

    /// Properties of a built-in body, looked up by name.
    Planet(const std::string& name = "Europa");
    /// Properties of a built-in body.
    Planet(PlanetaryBody body);
    /// Properties supplied directly.
    Planet(const std::string& name, const ThermophysicalProperties& props);

    /// Set one scalar property by name (case-insensitive).
    void setProperty(const std::string& property_name, double value);
    /// Set one vector property by name (cpCoeff or albedoCoef).
    void setVectorProperty(const std::string& property_name, const std::vector<double>& values);

    // Optional maps of normal albedo and thermal inertia in longitude and latitude
    std::shared_ptr<ptm::SpatialMap> albedo_map;
    std::shared_ptr<ptm::SpatialMap> thermal_inertia_map;
    bool using_albedo_map = false;
    bool using_thermal_inertia_map = false;

    // Hapke directional-hemispheric albedo, used in place of the Hayne et al.
    // (2017) polynomial when use_hapke_albedo is true and hapke_albedo_w >= 0:
    //   A_h(mu0) = 1 - gamma H(mu0),  H(mu0) = (1 + 2 mu0) / (1 + 2 mu0 gamma),
    // with mu0 the cosine of the incidence angle (Hapke, 2012). gamma is set
    // from each facet's A0 as (1 - A0)/(1 + 2 A0), so that A_h(1) = A0.
    bool use_hapke_albedo = false;
    double hapke_albedo_w = -1.0;

    // H-parameter for each facet [m], in mesh order, from a map or user input.
    // Empty when no map is loaded.
    std::vector<double> face_H_overrides;
    std::vector<std::uint8_t> face_H_valid;
    inline double H_for_face(int face_idx) const {
        if (face_idx >= 0 && face_idx < static_cast<int>(face_H_overrides.size())) {
            return face_H_overrides[face_idx];
        }
        return H;
    }
    
    // Load a map of albedo or thermal inertia, false if the file cannot be read
    bool loadAlbedoMap(const std::string& filename, bool verbose = true);
    bool loadThermalInertiaMap(const std::string& filename, bool verbose = true);

    // Map values at longitude and latitude
    double getAlbedo(double lon, double lat) const;
    double getThermalInertia(double lon, double lat) const;

    /**
     * @brief Bond albedo at solar incidence angle theta.
     *
     * A(theta) = A0 + a (theta/(pi/4))^3 + b (theta/(pi/2))^8
     * (Hayne et al., 2017, Eq. A8), with a, b from albedoCoef and the result
     * limited to [0, 1]. A0 is the map value at (lon, lat) if a map is loaded,
     * otherwise the body albedo.
     *
     * @param lon, lat          Location [deg]
     * @param incidence_angle   Solar incidence angle [rad]
     * @return Bond albedo, 0-1.
     */
    double getAlbedoWithIncidence(double lon, double lat, double incidence_angle) const;

    /// As above, with the normal albedo A0 of one facet given directly.
    double getAlbedoWithIncidence(double A0, double incidence_angle) const;

private:
    // Angular albedo law shared by both getAlbedoWithIncidence overloads
    double albedoWithIncidenceFromA0(double A0, double incidence_angle) const;

public:
};

/**
 * @brief Temperature and properties of one subsurface column.
 *
 * Node 0 is the surface and has no heat capacity. Its temperature follows
 * from the surface energy balance. The last node carries the interior heat
 * flow. Nodes in between are advanced by update_T().
 */
class Profile {
public:
    Planet planet;
    double emissivity;
    double chi;
    double R350_val;        // chi/350^3 [K^-3]
    // Conductivity law, copied from Config so the inner loops need not read it
    ConductivityModel cond_model = ConductivityModel::Hayne2017;
    int nlayers;
    double day;             // Solar day [s]
    const Config* config;

private:
    // Column arrays, 64-byte aligned for vector loads
    struct ThermalGrid {
        aligned_vector<double> z;     // Node depth [m]
        aligned_vector<double> dz;    // Spacing z[i+1] - z[i] [m]
        aligned_vector<double> d3z;   // dz[i+1]*dz[i]*(dz[i+1]+dz[i]) [m^3]
        aligned_vector<double> g1;    // g1[j] = 2 dz[j+1]/d3z[j] = p_i for interior node i = j + 1 (Hayne et al., 2017, Eq. A18) [m^-2]
        aligned_vector<double> g2;    // g2[j] = 2 dz[j]/d3z[j] = q_i [m^-2]
        aligned_vector<double> kc;    // Contact (phonon) conductivity [W m^-1 K^-1]
        aligned_vector<double> rho;   // Density [kg m^-3]
        aligned_vector<double> T;     // Temperature [K]
        aligned_vector<double> cp;    // Heat capacity [J kg^-1 K^-1]
        aligned_vector<double> k;     // Thermal conductivity [W m^-1 K^-1]
        aligned_vector<double> kappa; // Thermal diffusivity k/(rho cp) [m^2 s^-1]

        void resize(size_t size) {
            z.resize(size);
            dz.resize(size > 0 ? size - 1 : 0);
            d3z.resize(size > 0 ? size - 2 : 0);
            g1.resize(size > 0 ? size - 2 : 0);
            g2.resize(size > 0 ? size - 2 : 0);
            kc.resize(size);
            rho.resize(size);
            T.resize(size);
            cp.resize(size);
            k.resize(size);
            kappa.resize(size);
        }

        void reserve(size_t capacity) {
            z.reserve(capacity);
            dz.reserve(capacity > 0 ? capacity - 1 : 0);
            d3z.reserve(capacity > 0 ? capacity - 2 : 0);
            g1.reserve(capacity > 0 ? capacity - 2 : 0);
            g2.reserve(capacity > 0 ? capacity - 2 : 0);
            kc.reserve(capacity);
            rho.reserve(capacity);
            T.reserve(capacity);
            cp.reserve(capacity);
            k.reserve(capacity);
            kappa.reserve(capacity);
        }
    };

    // Memory pool for temporary arrays used in calculations
    struct MemoryPool {
        aligned_vector<double> a_buffer;
        aligned_vector<double> b_buffer;
        aligned_vector<double> c_buffer;
        aligned_vector<double> d_buffer;

        void ensure_capacity(size_t n) {
            if (a_buffer.size() < n) {
                a_buffer.resize(n);
                b_buffer.resize(n);
                c_buffer.resize(n);
                d_buffer.resize(n);
            }
        }

        double* a() { return a_buffer.data(); }
        double* b() { return b_buffer.data(); }
        double* c() { return c_buffer.data(); }
        double* d() { return d_buffer.data(); }
    };

    // Material counter for updating material thermophysical properties
    size_t material_counter = 0;

    ThermalGrid grid;
    MemoryPool memory_pool;

public:
    ThermalGrid& getGrid() { return grid; }
    const ThermalGrid& getGrid() const { return grid; }

    // Accessors to maintain API compatibility (aligned_vector)
    aligned_vector<double>& z()     { return grid.z; }
    aligned_vector<double>& dz()    { return grid.dz; }
    aligned_vector<double>& d3z()   { return grid.d3z; }
    aligned_vector<double>& g1()    { return grid.g1; }
    aligned_vector<double>& g2()    { return grid.g2; }
    aligned_vector<double>& kc()    { return grid.kc; }
    aligned_vector<double>& rho()   { return grid.rho; }
    aligned_vector<double>& T()     { return grid.T; }
    aligned_vector<double>& cp()    { return grid.cp; }
    aligned_vector<double>& k()     { return grid.k; }
    aligned_vector<double>& kappa() { return grid.kappa; }

    // Const accessors
    const aligned_vector<double>& z() const     { return grid.z; }
    const aligned_vector<double>& dz() const    { return grid.dz; }
    const aligned_vector<double>& d3z() const   { return grid.d3z; }
    const aligned_vector<double>& g1() const    { return grid.g1; }
    const aligned_vector<double>& g2() const    { return grid.g2; }
    const aligned_vector<double>& kc() const    { return grid.kc; }
    const aligned_vector<double>& rho() const   { return grid.rho; }
    const aligned_vector<double>& T() const     { return grid.T; }
    const aligned_vector<double>& cp() const    { return grid.cp; }
    const aligned_vector<double>& k() const     { return grid.k; }
    const aligned_vector<double>& kappa() const { return grid.kappa; }

    /**
     * @brief Build the depth grid and initial properties of a column.
     *
     * @param planet      Body properties
     * @param lat         Latitude [rad] (not used by the initial temperature, see init_T)
     * @param config      Solver settings, which must outlive the Profile
     * @param verbose     Print the grid summary
     * @param H_override  H-parameter for this facet [m], or negative for planet.H
     */
    Profile(const Planet& planet = Planet(), double lat = 0.0,
            const Config& config = Config(), bool verbose = false,
            double H_override = -1.0);

    /**
     * @brief Initial temperature profile used with thermal.spinup_seed: legacy.
     *
     * The surface starts at T_avg = T_max/sqrt(2), with T_max the subsolar
     * radiative equilibrium temperature of the body. With depth the profile
     * approaches T_avg plus the geothermal rise Qb z_max/k over the grid depth
     * (at most 50 K), with an e-folding depth of one surface skin depth. The
     * result does not depend on latitude, so that legacy runs reproduce
     * earlier results. With the default spinup_seed: physical this profile is
     * replaced before the first step whenever the column has a flux series.
     * Without one it is used as is, and a warning is printed.
     *
     * @param planet   Body properties
     * @param lat      Latitude [rad] (not used)
     * @param verbose  Print the profile summary
     */
    void init_T(const Planet& planet, double lat, bool verbose = false);

    /**
     * @brief Replace the column with the steady profile for a given mean flux.
     *
     * Uses eqSeedColumn() (thermal/eq_seed.h), as the SIMD batch and GPU paths
     * do, then recomputes k, cp and kappa.
     *
     * @param mean_absorbed_flux  Absorbed flux averaged over the forcing series [W m^-2]
     * @param Qb                  Interior heat flow [W m^-2]
     * @param forcing             Flux series for the lumped anchor, or nullptr
     * @param anchor              Surface anchor (see Config::seed_anchor)
     * @return Surface and deep temperatures of the seed and flags for degenerate input.
     */
    EqSeedResult seedFromMeanFlux(double mean_absorbed_flux, double Qb,
                                  const EqSeedForcing* forcing = nullptr,
                                  EqSeedAnchor anchor = EqSeedAnchor::Warm);

    /// Heat capacity cp(T) = c0 + c1 T + c2 T^2 + ... at every node (Hayne et al., 2017, Eq. A6).
    void update_cp();
    /// Thermal conductivity k(T) at every node under the selected conductivity law.
    void update_k();
    /**
     * @brief Advance the column by one time step.
     *
     * The surface and bottom nodes are set first from the boundary conditions
     * at the start of the step. Properties k, cp and kappa are then refreshed
     * at the current temperatures, and the interior nodes are advanced by
     * Crank-Nicolson applied to rho cp dT/dt = d/dz (k dT/dz) (Hayne et al.,
     * 2017, Eqs. A13-A17). Finally every node is held at or above
     * max(ABSOLUTE_ZERO_K, T_geo).
     *
     * @param dt  Time step [s]
     * @param Qs  Absorbed flux at the surface [W m^-2]
     * @param Qb  Interior heat flow at the bottom [W m^-2]
     */
    void update_T(double dt, double Qs = 0, double Qb = 0);

    // Thermal diffusivity k/(rho cp) at every node
    void recomputeKappa() {
        const size_t n = k().size();
        auto& kk = kappa();
        const auto& kr = k();
        const auto& rr = rho();
        const auto& cc = cp();
        if (kk.size() != n) kk.resize(n);
        #pragma omp parallel for schedule(static) if(n > 1024)
        for (size_t i = 0; i < n; ++i) {
            kk[i] = kr[i] / (rr[i] * cc[i]);
        }
    }

    void updateThermalProperties(bool update_k_first = true) {
        if (update_k_first) {
            update_k();
            update_cp();
        } else {
            update_cp();
            update_k();
        }
        recomputeKappa();
    }
};

/**
 * @brief One column driven through time by a prescribed or analytic surface flux.
 *
 * Used for single locations and for the per-facet CPU scalar path. The
 * absorbed flux is interpolated from a time series when one is given,
 * otherwise computed for a flat surface at zero solar declination,
 * cos(zenith) = cos(lat) cos(h).
 */
class Model {
public:
    Planet planet;
    double lat;       // Latitude [rad]
    double Sabs;      // Absorbed solar flux on a flat surface at time t, from updateOrbit() [W m^-2]
    double r;         // Not used
    double nu;        // Not used
    double nudot;     // Not used
    double dec;       // Not used
    double Qs;        // Absorbed flux at the surface [W m^-2]
    
    // Time tracking
    double t;
    double dt;
    double dtout;
    double equiltime;
    double endtime;
    
    // Arrays for flux data
    Eigen::MatrixXd flux_arr;
    
    // Output arrays
    Eigen::MatrixXd T;
    Eigen::VectorXd lt;
    
    // Number of steps and layers
    int N_steps;
    int N_z;
    
    // Profile object
    Profile profile;
    
    // Tuned configuration owned by the model (mutable)
    Config tuned_config;
    // Config pointer used throughout (points to tuned_config)
    const Config* config;
    
    // Store explicit output time points
    std::vector<double> output_time_points;
    
    // Equilibration control
    bool use_full_time_series;
    int equilibration_steps;
    int main_simulation_steps;

    // Initial profile applied by the constructor, kept for reporting. With
    // spinup_seed: legacy, or with no flux series, seed_applied is false and
    // the other two are undefined.
    bool         seed_applied   = false;
    double       seed_mean_flux = 0.0;
    EqSeedResult seed_result;
    
    // Constructor
    Model(const Planet& planet = Planet(), double lat = 0.0, 
          const std::vector<double>& output_times = std::vector<double>(),
          const Eigen::MatrixXd& flux_arr = Eigen::MatrixXd(), 
          const Config& config = Config(),
          bool show_progress = true);
    
    // True after restoreState(). run() then skips the analytic clear-sky
    // pre-conditioning, which would replace the restored column with a
    // flat-surface solution lacking shadowing and scattered or thermal flux.
    bool warm_started = false;

    void run();                 // equilibrate, then integrate over the output times
    void advance();             // one step toward the next output time
    void updateOrbit();         // flat-surface absorbed flux Sabs at time t
    void surfFlux();            // set Qs from the flux series or from updateOrbit()
    void fastEquilibrate(int days, double target_time);

    /**
     * @brief Replace the column with a saved temperature profile.
     *
     * The profile is float32 on disk (thermal/thermal_state_io.h) and is widened
     * to float64, and k, cp and kappa are then recomputed.
     *
     * @return false, with nothing changed, if n differs from the number of
     *         layers. The caller must then stop rather than start cold.
     * @note The checkpoint does not record the depth grid, so only the layer
     *       count can be checked.
     */
    bool restoreState(const float* T_column, int n);

    /// Copy the column temperatures to T_column as float32, or return false if n differs
    /// from the number of layers.
    bool captureState(float* T_column, int n) const;

    // Number of leading flux samples used for equilibration
    void setEquilibrationSteps(int steps) {
        equilibration_steps = steps;
        if (equilibration_steps > 0) {
            use_full_time_series = true;
        }
    }

    // Model time at which the integration starts [s]
    void setStartTime(double startTime) {
        t = startTime;
    }
    
    // Progress bar flag
    bool show_progress;

protected:
    // Method to interpolate flux from arrays
    double interpolateFlux(double time);
    std::vector<double> flux_times;
    std::vector<double> flux_values;
    size_t flux_idx = 1;  // rolling index for monotonic time

    // Not used by the current solvers (never set from 0)
    double flux_time_offset = 0.0;

    // Adaptive time step control
    double dt_scale = 1.0;                       // multiplicative dt scaling
    double last_surface_T = std::numeric_limits<double>::quiet_NaN();
    double chooseAdaptiveDt(double target_time); // compute next dt considering stability/accuracy
    double estimateFluxDerivative(double time);          // finite-difference dQ/dt from series
    double eventLimitedDt(double base_dt, double target_time); // clamp dt when |dQ/dt| is large
};

// Function to automatically optimize grid parameters based on physical properties
void calculateOptimalGridParameters(const Planet& planet, Config& config);

// =============================================================================
// SIMD Batch Thermal Solver (SIMD-over-Pixels)
// =============================================================================

// Facets per batch: eight doubles fill one 512-bit vector register
constexpr int THERMAL_BATCH_SIZE = 8;
// Largest number of layers the CPU batch solver accepts. Arrays in
// ThermalBatchSoA have this fixed size, and a grid with more layers (for example
// a finely resolved buried ice layer) is rejected with an error. The GPU
// solver has its own limit, which need not match.
constexpr int MAX_THERMAL_LAYERS = 512;

/**
 * @brief Columns of eight facets solved together, stored layer by layer.
 *
 * Element (layer, facet) is at index layer * THERMAL_BATCH_SIZE + facet, so
 * one vector load reads a layer for all eight facets. The tridiagonal solve
 * is sequential in depth but proceeds for the eight facets in parallel. All
 * facets in a batch share one depth grid.
 */
struct ThermalBatchSoA {
    int n_layers;            // Number of depth layers (same for all faces in batch)
    int n_faces;             // Actual faces in batch (may be < THERMAL_BATCH_SIZE)

    // Temperature [K], indexed [layer * THERMAL_BATCH_SIZE + facet]
    alignas(64) double T[MAX_THERMAL_LAYERS * THERMAL_BATCH_SIZE];

    // Material properties, same indexing (SI units as in Profile)
    alignas(64) double cp[MAX_THERMAL_LAYERS * THERMAL_BATCH_SIZE];
    alignas(64) double k[MAX_THERMAL_LAYERS * THERMAL_BATCH_SIZE];
    alignas(64) double kappa[MAX_THERMAL_LAYERS * THERMAL_BATCH_SIZE];
    alignas(64) double rho[MAX_THERMAL_LAYERS * THERMAL_BATCH_SIZE];
    alignas(64) double kc[MAX_THERMAL_LAYERS * THERMAL_BATCH_SIZE];   // Contact conductivity

    // Thomas algorithm buffers [n_layers * THERMAL_BATCH_SIZE]
    alignas(64) double a_coef[MAX_THERMAL_LAYERS * THERMAL_BATCH_SIZE];   // Sub-diagonal
    alignas(64) double b_coef[MAX_THERMAL_LAYERS * THERMAL_BATCH_SIZE];   // Main diagonal
    alignas(64) double c_coef[MAX_THERMAL_LAYERS * THERMAL_BATCH_SIZE];   // Super-diagonal
    alignas(64) double d_coef[MAX_THERMAL_LAYERS * THERMAL_BATCH_SIZE];   // RHS / solution

    // Depth grid, shared by all facets in the batch (as in Profile)
    alignas(64) double z[MAX_THERMAL_LAYERS];       // Node depth [m]
    alignas(64) double dz[MAX_THERMAL_LAYERS];      // Spacing z[i+1] - z[i] [m] (n_layers - 1 used)
    alignas(64) double g1[MAX_THERMAL_LAYERS];      // p_i (Hayne et al., 2017, Eq. A18) [m^-2]
    alignas(64) double g2[MAX_THERMAL_LAYERS];      // q_i [m^-2]

    // Surface and bottom boundary values, one per facet
    alignas(64) double emissivity[THERMAL_BATCH_SIZE];
    alignas(64) double flux[THERMAL_BATCH_SIZE];    // Absorbed flux at the surface [W m^-2]
    alignas(64) double Qb[THERMAL_BATCH_SIZE];      // Interior heat flow [W m^-2]

    // Uniform initial column temperature [K], before the initial profile is applied
    alignas(64) double T_eq_init[THERMAL_BATCH_SIZE];

    // Material parameters, shared by all facets in the batch
    double cp0;              // c0 of the heat capacity polynomial [J kg^-1 K^-1]
    double R350_val;         // chi/350^3 [K^-3]
    ConductivityModel cond_model = ConductivityModel::Hayne2017;
    double rho_s;            // Density at the surface [kg m^-3]
    double rho_d;            // Density at depth [kg m^-3]
    double k_s;              // Contact conductivity at the surface [W m^-1 K^-1]
    double k_d;              // Contact conductivity at depth [W m^-1 K^-1]
    double H_val;            // e-folding depth of density and conductivity [m]
    int n_cp_coeffs;         // Number of heat capacity coefficients c1, c2, ...
    alignas(64) double cp_coeffs[8];  // c1, c2, ... as in Planet::cpCoeff

    double sigma_sb;         // Stefan-Boltzmann constant [W m^-2 K^-4]

    // Pointer to one layer of a batch array
    inline double* layer_ptr(double* arr, int layer_idx) {
        return &arr[layer_idx * THERMAL_BATCH_SIZE];
    }
    inline const double* layer_ptr(const double* arr, int layer_idx) const {
        return &arr[layer_idx * THERMAL_BATCH_SIZE];
    }

    /// Set the layer count, facet count and material parameters of the batch.
    void initialize(int layers, int faces, const Planet& planet, const Config& config);

    /**
     * @brief Copy the depth grid of a reference column and set rho and kc.
     *
     * @param ref_profile  Column whose grid all facets share
     * @param H_per_face   H-parameter of each facet [m] (n_faces values), or
     *                     nullptr to use H_val for all
     * @note Stops with an error if the grid has more than MAX_THERMAL_LAYERS layers.
     */
    void copyGridFromProfile(const Profile& ref_profile,
                             const double* H_per_face = nullptr);

    /// Set the absorbed flux of each facet [W m^-2].
    void setFlux(const double* flux_values, int num_faces);
    /// As setFlux(), for eight values contiguous in memory.
    void setFluxContiguous(const double* flux_values, int num_faces);

    /// Advance all facets by one Crank-Nicolson step of dt [s].
    void advanceTimestep(double dt);
    /// As advanceTimestep(), with a temperature increment src[(i-1)*THERMAL_BATCH_SIZE + f] [K]
    /// added to interior node i of facet f. Used for lateral conduction.
    void advanceTimestepWithSource(double dt, const double* src);

    /**
     * @brief Advance by one implicit-midpoint step (thermal.column_step: midpoint).
     *
     * The first pass evaluates k and cp at the start of the step, and each
     * later pass at the midpoint of the previous pass. Every pass solves the
     * surface balance with those properties, linearizes it and couples it
     * implicitly to the top interior row, then solves the column. With
     * passes = 2 the step is second order in dt. passes = 0 and 1 are for
     * testing only. On return, layer 0 holds the midpoint surface temperature.
     *
     * @param dt      Time step [s]
     * @param passes  0, 1 or 2
     */
    void advanceTimestepMidpoint(double dt, int passes);

    // Optional energy accounting (PTM_ENERGY_LEDGER), disabled by nullptr.
    // ledger_floor_J[f] accumulates the energy the geothermal floor adds to
    // facet f [J m^-2]. ledger_T0_used holds the surface and layer 1
    // temperatures before the floor is applied (2 x THERMAL_BATCH_SIZE values).
    double* ledger_floor_J = nullptr;
    double* ledger_T0_used = nullptr;
    // If true, outputSurfaceTempBatch() iterates k0 = k(T0) to convergence
    // instead of using k at the stored layer 0, which on the midpoint step
    // lags by half a step. Set with thermal.column_step: midpoint.
    bool output_surface_self_consistent_k0 = false;

    /// Enthalpy of the column of facet f [J m^-2]: the sum over interior nodes
    /// of rho_i w_i H(T_i), with w_i = (dz_{i-1} + dz_i)/2.
    double columnEnthalpy(int f) const;
    /// H(T), the integral of cp from 0 to T [J kg^-1].
    double nodeEnthalpyPerMass(double Tval) const;

    // Surface temperature of one facet [K]
    double getSurfaceTemp(int face_idx) const { return T[face_idx]; }

    // Temperature of one facet at one layer [K]
    double getTemp(int layer, int face_idx) const {
        return T[layer * THERMAL_BATCH_SIZE + face_idx];
    }
};

// Steps of the batch solver. advanceTimestep() calls, in order: material
// properties, surface balance, tridiagonal assembly, solve, bottom boundary.
void initializeBatchGrid(ThermalBatchSoA& batch, const std::vector<double>& z_grid,
                         const Planet& planet);
void updateMaterialPropertiesBatchSIMD(ThermalBatchSoA& batch);
void buildTridiagonalSystemBatch(ThermalBatchSoA& batch, double dt);
void solveThomasBatchSIMD(ThermalBatchSoA& batch);
void applySurfaceBCBatch(ThermalBatchSoA& batch, double dt);
void applyBottomBCBatch(ThermalBatchSoA& batch);

/**
 * @brief Couple the surface node implicitly to the top interior row.
 *
 * The surface balance F + k0 (T1 - T0)/dz0 = eps sigma T0^4, linearized about
 * the current surface temperature T0*, gives T0 = alpha + beta T1 with
 * D = k0/dz0 + 4 eps sigma T0*^3, alpha = (F + 3 eps sigma T0*^4)/D and
 * beta = (k0/dz0)/D. The implicit half of the top row then uses this
 * expression in place of T0*. Steady states are unchanged. Call after
 * applySurfaceBCBatch() and buildTridiagonalSystemBatch().
 *
 * @note Used only by a test (test_lateral_g15). advanceTimestepMidpoint()
 *       applies the same coupling in its own form.
 */
void applyImplicitSurfaceCouplingBatch(ThermalBatchSoA& batch, double dt);
/// Add to ledger_floor_J the energy the geothermal floor is about to add.
void ledgerFloorInjection(ThermalBatchSoA& batch, const double* floor_T);

/// Batch form of outputSurfaceTemp(): surface temperature [K] of facet
/// face_idx at an output time, for absorbed flux Qs [W m^-2]. The column is
/// not modified.
double outputSurfaceTempBatch(const ThermalBatchSoA& batch, int face_idx, double Qs);

} // namespace thermal

#endif // THERMAL_MODEL_H