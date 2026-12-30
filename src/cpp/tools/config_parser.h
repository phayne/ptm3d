/**
 * @file config_parser.h
 * @brief Run configuration of ptm_thermal_sim and the YAML parser that fills it.
 *
 * SimulationConfig holds every setting a configuration file can make. Each
 * nested struct is one top-level YAML section and each member is one key of
 * that section, with the same name unless its comment gives another. The
 * initializers are the defaults.
 */
#ifndef PTM_CONFIG_PARSER_H
#define PTM_CONFIG_PARSER_H

#include <string>
#include <map>
#include <vector>
#include <optional>
#include <stdexcept>

namespace ptm {

/**
 * @brief All settings of one run, grouped by YAML section.
 *
 * Members marked "not a YAML key" are set by the parser or the command line.
 * Accepted values are checked partly in ConfigParser::validate() and mostly
 * where ptm_thermal_sim uses them.
 */
struct SimulationConfig {
    /// @brief Section `simulation:` (start, length and cadence of the output window, and the body).
    struct TimeParams {
        // Start of the output window, UTC in ISO 8601 form
        std::string start_time = "2025-01-01T00:00:00";
        // Ephemeris-time offset [s] added after start_time is converted to ET.
        // Chunked runs (scripts/run_chunked_simulation.py) set it so that chunk k
        // starts k N dt ET seconds after the base start. Shifting the UTC string
        // instead is not the same shift, because TDB - UTC has an annual term of
        // about 1.7 ms amplitude and steps by 1 s at a leap second.
        double start_time_offset_seconds = 0.0;
        double duration_days = 3.55;  // length of the output window [d], > 0
        int timesteps = 72;           // number of output steps in the window, > 0
        std::string body = "Europa";  // built-in body, matched case-insensitively
        // Where the loaded SPK does not cover the run window (spin-up included),
        // each uncovered epoch uses Keplerian two-body positions. false: warn,
        // naming both spans, and run. true: stop. PTM_SPICE_COVERAGE_STRICT=1
        // sets it too.
        bool spice_coverage_strict = false;
    } time;
    
    /// @brief Section `mesh:` (global icosphere, imported mesh, occluders).
    struct MeshParams {
        int resolution = 5;            // icosphere subdivision level, >= 1
        std::string import_file = "";  // mesh to load instead of the icosphere, must exist
        // Occluder-only mesh, for example a coarse ring around a high-resolution
        // core. It is added to the shadow-ray BVH only and is never solved,
        // coupled by radiation, or written. Empty = none.
        // See docs/extended-occluder-architecture.md.
        std::string occluder_file = "";
        // Factor on the imported mesh's vertex coordinates, > 0. Face centers,
        // areas and normals keep their loaded values, so a value other than 1
        // gives inconsistent geometry. A mismatch above a factor of 2 stops the
        // run at the mesh-unit check.
        double scale_factor = 1.0;
        bool export_basic = false;     // write the basic mesh to VTK
        // Load the precomputed topographic icosphere for the body from
        // topo_directory (default data/topo). The run stops if none exists.
        bool use_topographic = false;
        std::string topo_directory = "";
        // Rotate the mesh to this latitude and longitude [deg]. Applied when
        // latitude_override > -900 (default -999 = off).
        double latitude_override = -999.0;
        double longitude_override = -999.0;
    } mesh;
    
    /// @brief Section `thermal:` (subsurface solver, spin-up, checkpoints, GPU pool, ice stability).
    struct ThermalParams {
        bool run_thermal_mesh = false;  // solve the heat equation on every facet
        int threads = 0;  // 0 = auto
        // Spin-up before the output window [day/night cycles]: diurnal cycles of
        // real ephemeris forcing. The same total on every solver path.
        // equilibration_cycles changes only how the total is reached. The CPU
        // analytic pre-conditioner (analytic_seed_cycles, off under the default
        // spinup_seed: physical) is not counted here.
        double equilibration_orbits = 1.0;
        // Spin-up cadence [steps per Earth day]. > 0 sets it directly and takes
        // precedence over equilibration_samples_per_diurnal_cycle. -1 = unset.
        // validate() rejects 0 and other negative values.
        double equilibration_steps_per_day = -1.0;

        // Spin-up cadence as samples per diurnal cycle of the body, used when
        // equilibration_steps_per_day <= 0: steps per Earth day =
        // samples / (synodic day in Earth days). <= 0 = the output cadence.
        double equilibration_samples_per_diurnal_cycle = -1.0;

        // Number of replays of the spin-up forcing block (GPU persistent solver).
        // The block is equilibration_orbits / equilibration_cycles diurnal cycles
        // long and the temperature state carries over between replays, so the
        // total spin-up stays equilibration_orbits while flux memory and the
        // illumination cost fall by this factor. Replays of a short block are not
        // the same forcing as one long block, so a block of whole diurnal cycles
        // is preferred (the engine warns otherwise). -1 = 1 replay, otherwise
        // >= 1. CPU runs use one replay of the full block, with a notice.
        int equilibration_cycles = -1;

        // Accuracy target [K] of the spin-up estimate. The estimate is printed
        // only: the diurnal cycles this problem needs to settle, from the slowest
        // eigenvalue of the discrete column and the distance of the seed from its
        // conductive steady profile. It changes no setting.
        double equilibration_target_K = 0.1;

        // End the CPU analytic pre-conditioner when the cycle-mean interface flux
        // residual, in kelvin, reaches equilibration_target_K instead of after a
        // fixed cycle count. The configured count stays the maximum. CPU SIMD
        // batch path only. The other solver paths stop with an error when it is set.
        bool equilibration_stop_on_certificate = false;

        /**
         * @brief Sub-section `thermal.eq_extrapolation:` (reduced-rank extrapolation).
         *
         * Extrapolates the spin-up state across replays. Off by default. The
         * forcing block is replayed unchanged, so the map from one replay to
         * the next is the same at every replay and the replay is the
         * extrapolation stride. There is no stride key.
         */
        struct EqExtrapolation {
            std::string method = "off";  // "off" | "rre"
            // Polynomial order, >= 3. validate() rejects lower orders, since order 2
            // makes the error larger than plain replays. Needs equilibration_cycles
            // >= order_p + 1.
            int    order_p = 4;
            // Error threshold [K]: facets with an estimated error above it are
            // counted as cert_refused. The extrapolated state is used regardless. > 0.
            double tol_K   = 0.5;
            // Hold threshold [K per replay]: a layer whose last increment
            // |S_{N-1} - S_{N-2}| is below it is held at its last value instead
            // of extrapolated. > 0.
            double hold_K  = 1e-3;
        } eq_extrapolation;

        bool compute_statistics = true;  // accumulate and write the window statistics
        bool use_gpu = false;  // OpenCL GPU thermal solver

        // GPU thermal pool. gpu_devices: 1 = first available GPU, 0 = every
        // enumerated GPU. gpu_device_ids (a YAML list of indices from
        // --list-gpu-devices) overrides gpu_devices when not empty.
        // gpu_batch_size: facets per batch, 0 = the built-in cap (6 GB or
        // 500,000 facets). gpu_inter_batch_pause_ms: pause between batches [ms].
        int gpu_devices = 1;
        std::vector<int> gpu_device_ids;
        size_t gpu_batch_size = 0;
        int    gpu_inter_batch_pause_ms = 0;

        // With no matching machine profile, time this run's grid once and size
        // GPU dispatches from it. Off with false, PTM_NO_AUTO_CALIBRATE, or an
        // explicit PTM_MAX_TIMESTEPS_PER_DISPATCH. Affects dispatch size only,
        // not results.
        bool auto_calibrate_gpu = true;

        // Per-facet property maps: binary float32, one value per facet in facet
        // order. thermal_inertia_map holds the depth-weighted thermal inertia
        // with cp at 273 K [J m^-2 K^-1 s^-1/2] (thermal/thermal_property_map.h),
        // not I273K of Hayne et al. (2017, Eq. 4), and h_parameter_map the H
        // parameter [m]. Set at most one (validate() rejects both, and
        // ptm_thermal_sim then uses h_parameter_map). With
        // use_default_property_map true and both paths empty, the bundled
        // icosphere map for the body is loaded from
        // <property_maps_directory>/<body>/.
        std::string thermal_inertia_map = "";
        std::string h_parameter_map = "";
        bool        use_default_property_map = false;
        std::string property_maps_directory  = "data/property_maps";
        bool enable_shadow_flux = false;  // crater flux enhancement in the illumination model
        double crater_dd_ratio = 8.0;     // crater diameter-to-depth ratio for enable_shadow_flux
        // Statistics window. integration_days [d] (-1 = the output window) or
        // integration_steps (> 0 takes precedence). The window starts after the
        // spin-up at integration_offset_steps output steps, or, only when that
        // key is negative, at integration_offset_days [d]. With the default
        // integration_offset_steps = 0, integration_offset_days has no effect.
        double integration_days = -1.0;
        int integration_steps = -1;
        double integration_offset_days = 0.0;
        int integration_offset_steps = 0;
        // Not YAML keys (--thermal-debug, --thermal-debug-lat): debug output
        // for one equatorial facet, and the largest latitude of that facet.
        bool debug = false;
        double debug_lat_threshold = 10.0; // [deg]
        // Depth grid, YAML keys thermal_m, thermal_n and thermal_b. m is the
        // number of layers in the top diurnal skin depth. b is the depth of the
        // bottom boundary in diurnal skin depths of the surface layer. The denser,
        // more conductive deep regolith and the radiative term of k lengthen the
        // local skin depth, so b = 15 puts the bottom about seven local
        // e-folding depths down, where the diurnal wave is damped.
        int grid_m = 10;                  // layers per upper skin depth (key thermal_m)
        int grid_n = 15;                  // layer growth factor, non-adaptive grid only (key thermal_n)
        int grid_b = 15;                  // depth of the bottom in skin depths (key thermal_b)
        // Interior heat flow Qb [W m^-2]. <= 0 = the body's value, so Qb = 0
        // cannot be set here.
        double geothermal_heat_flow = -1.0;
        // Localized interior heat flow
        std::string heat_flow_mask_file = "";  // facet index file, must exist
        double heat_flow_mask_value = 1.0;     // Qb on the listed facets [W m^-2]

        // Per-face thermal-state checkpointing (used by the chunked-run
        // orchestrator scripts/run_chunked_simulation.py).
        // initial_state_file: if non-empty, load per-face T(z) profile
        //   from this binary file at the start of the run, skip
        //   equilibration entirely (forces equilibration_steps=0).
        // final_state_file: if non-empty, dump per-face T(z) profile
        //   to this binary file at the end of the run (after the GPU
        //   solver finishes).
        // Format: uint32 magic 0x50544D54 ('PTMT'), uint32 n_faces,
        //   uint32 n_layers, then n_layers*n_faces float32 values
        //   (layer-major to match the GPU SoA layout).
        std::string initial_state_file = "";
        std::string final_state_file   = "";

        // Per-field opt-out for the PTMT v2 identity guards
        // (thermal/thermal_state_io.h checkRestore). Each entry names one
        // clause and turns its refusal into a warning:
        //   depth_grid  mesh  config  body  grid_m  grid_n  grid_b
        //   refgrid_H   epoch
        // No key turns off every guard at once, and the batch-completion
        // refusal cannot be turned off here. Allowing `epoch` lets a state from
        // another season seed the run, which can move minimum temperatures and
        // ice-stability depths by large amounts.
        std::vector<std::string> state_restore_allow_mismatch;

        // Checkpoint look-ahead, in output steps. 0: final_state_file holds the
        // state at the last exported frame. 1: the run integrates one more grid
        // point past the window and writes the state at the first epoch of the
        // next window. The output grid is half-open (epochs t0 + i D/N for i in
        // [0, N)), so without the look-ahead consecutive chunks either repeat a
        // sample or hand off a state one step old.
        // scripts/run_chunked_simulation.py sets 1 for every chunk. The extra
        // point is not exported or included in statistics. It costs one
        // illumination sample and one integration step.
        int checkpoint_lookahead_steps = 0;

        // Not implemented: a value > 0 prints a warning and has no other effect.
        // The GPU persistent solver runs each facet batch through all time steps
        // before the next batch, so no moment holds every facet at the same
        // output step. A dump at a batch boundary would carry unsolved facets
        // at 0 K. The runner's chunk split bounds the work lost instead.
        int checkpoint_every_output_steps = 0;

        // Batch-completion checkpoints. Each GPU facet batch finishes the whole
        // window before the next starts. With this on, each finished batch's
        // products are written to a partial file (thermal/batch_checkpoint.h,
        // "PTMB"), and a restart checks them, skips those batches and integrates
        // the rest. A run that stops inside a batch loses that batch. A partial
        // holds the batch's surface time series as well as its column, because
        // every statistic is reduced from it, so the partial set can be far
        // larger than a column dump. The engine prints the projected size and
        // stops when it exceeds batch_checkpoint_max_gib. Off by default.
        bool batch_checkpoint = false;
        // Directory of the partials. Empty = <output.directory>/_thermal_state/partial.
        std::string batch_checkpoint_dir = "";
        // Largest projected size of the partial set [GiB]. A larger projection stops the run.
        double batch_checkpoint_max_gib = 64.0;
        // Completed work accumulated before a partial is written [MiB].
        // 0 = one sixteenth of the projected set, clamped to [1, 64] MiB. The
        // engine prints the value in effect and the largest possible loss.
        double batch_checkpoint_flush_mib = 0.0;

        // Two-run scheme for the indirect flux during spin-up.
        //  - indirect_mean_out_file: if not empty, write each facet's time-mean
        //    indirect flux <q_ind> [W m^-2] over the output window, taken after
        //    the radiation-coupling loop.
        //  - eq_indirect_flux_file: if not empty, read <q_ind> per facet and add
        //    it to the absorbed flux of the spin-up only (the output window gets
        //    the time-varying indirect flux from the coupling).
        // Format: uint32 magic 0x51494E44 ('QIND'), uint32 n_faces, then
        //   n_faces float64 values (per global facet index).
        std::string indirect_mean_out_file = "";
        std::string eq_indirect_flux_file  = "";

        // Source of the spin-up indirect flux when radiation coupling is on
        // (docs/radiation-exchange.md, section 7.7):
        //   "auto" (default): estimated internally. A first whole-mesh solve
        //     gives surface temperatures, one radiosity sweep gives the indirect
        //     flux, its output-window mean becomes <q_ind>, and the whole-mesh
        //     solve is repeated with <q_ind> in the spin-up forcing.
        //   "converged": the same, with <q_ind> read after the coupling loop
        //     converges instead of at its iteration 0. "auto" reads a sweep whose
        //     emitters carry no output-window indirect flux, so its estimate is
        //     low at any pass count. "converged" costs one extra coupling loop per pass.
        //   "off": no indirect term in the spin-up, so a facet heated only by
        //     infrared from other facets settles on the geothermal floor.
        // A non-empty eq_indirect_flux_file takes precedence over all three.
        // PTM_EQ_INDIRECT_SOURCE overrides the key.
        std::string eq_indirect_source = "auto";

        // Number of passes of the internal estimate. Each pass re-reduces <q_ind>
        // from the temperatures of the previous pass, a fixed-point iteration on
        // the spin-up forcing. Pass 1 starts from temperatures with no indirect
        // term, so its estimate is low. Each pass costs one radiosity sweep and
        // one whole-mesh solve over spin-up and output (with "converged", one
        // extra coupling loop as well), so the cost grows with
        // equilibration_orbits. >= 1. 0 stops the run (use eq_indirect_source:
        // off instead). PTM_EQ_INDIRECT_PASSES overrides the key.
        int eq_indirect_passes = 1;

        // Initial condition of every solver path (thermal/eq_seed.h).
        // PTM_SPINUP_SEED overrides the key.
        //   "physical" (default): one shared per-facet seed, the cycle-mean
        //     conductive steady profile T(z) = T_0 + Qb integral dz/k anchored at
        //     the surface (see seed_anchor). A permanently shadowed column starts
        //     on the geothermal floor. The CPU analytic pre-conditioner is off.
        //   "legacy": each path's earlier seed and the analytic pre-conditioner,
        //     to reproduce results made with them.
        std::string spinup_seed = "physical";

        // Surface anchor of the shared seed (thermal/eq_seed.h), used under
        // spinup_seed: physical. PTM_SEED_ANCHOR overrides the key.
        //   "lumped" (default): solve eps sigma T^4 + G T = F(t) + Qb + G T_d
        //     for T_d = <T(t)>, with G fixed by matching the variance of this
        //     facet's own forcing. Anchors the column at the cycle-mean
        //     temperature, which the conductive profile describes.
        //   "warm": T_0 = ((<F_abs> + Qb)/(eps sigma))^(1/4). This is the fourth
        //     moment of T, which by Jensen's inequality is >= <T>.
        std::string seed_anchor = "lumped";

        // Indirect-flux-aware spin-up seed for radiation-coupled runs. Also
        // --seed-indirect <mode>. The seed is otherwise built from the absorbed
        // direct flux only, so a column heated only by indirect flux starts on
        // the geothermal floor and stays far too cold at depth after a short
        // spin-up. Acts only in the eq-indirect re-solve
        // (eq_indirect_source != off), where an indirect estimate first exists.
        //   "series" (default): seed each facet from its absorbed flux plus the
        //     time-varying indirect flux over the output window, cut to whole
        //     cycles. The window must hold at least one whole cycle, otherwise
        //     the run stops. The spin-up forcing of that re-solve also carries
        //     the indirect flux, each spin-up step taking the box average of the
        //     output samples in its interval, folded by phase.
        //   "off": the seed without indirect flux.
        //   "mean": add the time-mean <q_ind> to every forcing sample. The
        //     surface then sits at the warm bound T_rad(<F> + <q_ind>), above <T>
        //     on facets whose indirect flux varies. Kept for comparison.
        std::string seed_indirect = "series";
        // Not a YAML key: where seed_indirect was set, "default" | "config" |
        // "cli". A default that cannot act (no eq-indirect pass, a warm-started
        // chunk, the CPU scalar solver) falls back to the seed without indirect
        // flux and prints one line. An explicit setting that cannot act stops
        // the run. Written to provenance.txt.
        std::string seed_indirect_source = "default";

        // Forcing the spin-up seed is built from. Also --seed-window <mode> or
        // PTM_SEED_WINDOW.
        //   "auto" (default): "legacy", except where the legacy seed cannot act:
        //     an eq-indirect re-solve whose output window is shorter than one
        //     whole cycle (chunk 0 of a chunked run, eclipse or flyby windows).
        //     There the series seed is inert and the legacy seed falls back to
        //     the warm bound T_w, so "eq_span" is used.
        //   "eq_span": the forcing the spin-up steps integrate, samples
        //     [0, equilibration_steps) of the absorbed-flux table on the spin-up
        //     cadence, including their indirect flux. The lumped anchor and the
        //     Kirchhoff profile run on every solve, with radiation on or off. On a
        //     run whose output window covers a year, the legacy series seed sits on
        //     the annual mean and eq_span (a few cycles before the window) is worse.
        //   "legacy": the whole forcing table (the output-window series in the
        //     eq-indirect re-solve under seed_indirect: series), and T_w with the
        //     plain profile wherever radiation is on.
        // eq_span and auto fall back to legacy, with a notice in the log and in
        // provenance.txt, when the run has less than about one cycle of spin-up.
        std::string seed_window = "auto";
        std::string seed_window_source = "default";   // not a YAML key: "default" | "config" | "cli" | "env"

        // Seasonal correction of the seed (thermal/eq_seed.h, EqSeedSeasonal).
        // The deep column at high latitude carries the seasonal cycle, which a seed
        // or spin-up within the run's own window cannot represent. K phases over
        // the seasonal period (the eclipse year on the Moon), each one diurnal
        // cycle sampled NS times, are illuminated in a pre-pass. A
        // harmonic-balance solve on each facet's column gives its seasonal
        // storage state, and the seed is moved to it in Kirchhoff (G) space.
        // Coupled runs add a per-phase indirect estimate in the eq-indirect re-solve.
        //   "off" (default): no correction.
        //   "auto": on for the Moon, off for other bodies.
        //   "on": on for any body (period = the body's year, the eclipse year for the Moon).
        // Also --seed-seasonal or PTM_SEED_SEASONAL. Written to provenance.txt.
        std::string seed_seasonal = "off";
        std::string seed_seasonal_source = "default";  // not a YAML key: where seed_seasonal was set
        int seed_seasonal_phases = 12;    // K, in [4, 64] (validate())
        int seed_seasonal_samples = 24;   // NS per diurnal cycle, in [8, 480] (validate())
        // "auto" acts only for the Moon, on an output span under half an eclipse
        // year, when the run is not warm-started. A facet is corrected only where
        // the correction moves its column by more than
        // seed_seasonal_min_correction_K [K], >= 0. seed_seasonal_window_days
        // [d], >= 0: the whole output window of a chunked run (the runner sets it
        // on every chunk, so the test sees the whole window). 0 = this run's
        // duration_days.
        double seed_seasonal_min_correction_K = 0.5;
        double seed_seasonal_window_days = 0.0;

        // Spin-up indirect flux of a run whose output window is shorter than
        // one cycle (chunk 0 of a chunked run, eclipse or flyby windows). The
        // output-window mean is then a phase-biased sample.
        //   "phase" (default): the coupling sweep's own indirect series over the
        //     last whole cycle of the spin-up span, folded onto every spin-up step
        //     by phase, so the spin-up carries the time-varying indirect flux (a
        //     constant <q> spread over the night biases the column warm). Needs the
        //     spin-up span swept against real temperatures (CPU always, GPU under
        //     gpu_rethermal: seed_series), seed_indirect: series and a spin-up-span
        //     seed (seed_window auto or eq_span). Otherwise whole_cycle applies,
        //     with a warning.
        //   "whole_cycle": one radiosity solve per Picard pass driven by the
        //     cycle-mean absorbed flux (emission from <eps sigma T^4> =
        //     <F_abs> + Qb) and the cycle-mean direct flux, both over the last
        //     whole cycle of the spin-up span, so CPU and GPU get the same
        //     estimate. Needs at least one cycle of spin-up, otherwise the window
        //     mean is kept, with a warning.
        //   "legacy": the output-window mean.
        // Runs whose output window covers a whole cycle are unaffected.
        std::string eq_indirect_subcycle = "phase";

        // Surface forcing within an output interval on the GPU thermal path.
        //   "interpolate" (default): linear in time across [t, t+1] at each
        //     substep midpoint, as on the CPU.
        //   "hold": flux[t] for the whole interval, which applies the forcing half
        //     an interval early and biases the maximum temperature. For
        //     reproducing earlier GPU products. PTM_GPU_FLUX_FORCING overrides.
        // The CPU solvers ignore it.
        std::string gpu_flux_forcing = "interpolate";
        // Precision of the subsurface column state in the GPU persistent kernel
        // (docs/thermal-model.md, section 6.5).
        //   "compensated" (default): the state is two float32 (T + T_lo), the
        //     Crank-Nicolson step is solved for the increment from neighbor
        //     differences, and the increment is added with Fast2Sum. Legacy and
        //     midpoint steps. T_lo is stored in the checkpoint (PTMT v3).
        //   "float32": one float32 per node, with each substep's increment added
        //     to it. Deep in a column the increment falls below half a float32
        //     ulp of T (3.8e-6 K at 64-128 K, 7.6e-6 K at 128-256 K), so slow
        //     change is rounded away or biased. This matters for multi-year
        //     histories of deep columns.
        // --gpu-column-precision overrides. The CPU solvers (float64) ignore it.
        std::string gpu_column_precision = "compensated";
        // Not a YAML key: true when the config or the command line set
        // gpu_column_precision. A CPU run then also prints the mode, and in a
        // build without OpenCL an explicit "compensated" stops the run.
        bool gpu_column_precision_explicit = false;

        // Start of each GPU radiation-coupling re-thermal pass.
        //   "seed_series" (default): as on the CPU (PTM_CPU_RETHERMAL=seed-series).
        //     Every pass re-seeds the selected facets from this pass's flux
        //     (absorbed plus the current indirect series), spins up on it, then
        //     integrates the window. The whole-mesh solve records the spin-up
        //     surface temperatures so the coupling sweep covers the spin-up span too.
        //   "resume": continue from the iteration-0 column after spin-up and
        //     integrate the output window only. For reproducing earlier GPU
        //     products. PTM_GPU_RETHERMAL overrides. The CPU solvers ignore it.
        std::string gpu_rethermal = "seed_series";

        // Lateral heat conduction between facet columns. Off by default.
        //   lateral_conduction:    2.5-D conductive network on all capacitive nodes,
        //                          with the scheme set by lateral_scheme
        //   lateral_activation_c:  an edge is coupled when min(l_i, l_j) < c max(D*_i, D*_j),
        //                          with l the facet size and D* the critical length.
        //                          <= 0 couples every edge
        //   lateral_cg_rel_tol:    relative residual of each conjugate-gradient solve,
        //                          in (0, 1e-8]. An unconverged solve stops the run
        bool   lateral_conduction   = false;
        double lateral_activation_c = 2.0;
        double lateral_cg_rel_tol   = 1e-8;
        //   lateral_scheme: "monolithic" (default: vertical Crank-Nicolson and backward-Euler
        //                   lateral conduction in one coupled solve) or "balanced" (Douglas
        //                   split per substep, kept for comparison)
        std::string lateral_scheme  = "monolithic";
        //   lateral_picard: monolithic only. N extra solves per substep with the material
        //                   properties (k, rho c, hence G and the matrix rows) taken at the
        //                   midpoint (T^n + T*)/2 of the previous solve. Lagged properties do
        //                   not conserve energy when a large contrast mixes within one
        //                   substep. In [0, 4]. 0 = off.
        int         lateral_picard  = 0;
        //   lateral_zero_coupling: the lateral code path with every edge inactive (G = 0), the
        //                   lateral-off companion of a lateral-on run on the same code path
        //                   (scheme, Picard passes, time-outer driver, all-facet re-thermal),
        //                   so the two differ in the lateral term only.
        bool        lateral_zero_coupling = false;
        //   column_step: Crank-Nicolson column step. "legacy" (default): surface
        //                   Newton solve from T1^n held over the substep, k and cp lagged
        //                   at T^n (first order in dt). "midpoint": implicit-midpoint
        //                   step, with the massless surface linearized and coupled into the
        //                   implicit half of the top row, and column_step_passes midpoint
        //                   re-linearizations of surface, k and cp. The scheme is 2 passes
        //                   (second order). 0 and 1 are diagnostics. 3 or more stop the
        //                   run, since they are less accurate at facets lit in a flash.
        //                   Midpoint substeps per output interval dt_out:
        //                   n_sub = max(8, ceil(dt_out / (P/1024))), P = the body's solar
        //                   day (legacy keeps ceil(dt_out / (P/768))). A midpoint substep
        //                   longer than P/384 stops the run.
        //                   Runs on the CPU SIMD batch-outer driver and, with use_gpu, in
        //                   the GPU persistent kernel (n_sub held to the kernel cap of 200
        //                   per output step, with a warning, and the run stops if the capped
        //                   substep exceeds P/768, that is dt_out above about 0.26 P).
        //                   Stops the run on the time-outer or lateral
        //                   driver, with radiation coupling, and on the CPU scalar path.
        std::string column_step = "legacy";
        int         column_step_passes = 2;   // [0, 2], midpoint only. 2 = the scheme, 0 and 1 = diagnostics
        //   lateral_advisor: print the pre-run lateral-conduction advisory (thermal/lateral_advisor.h).
        //                   It compares the facet sizes with the critical length D*(T) = 8k/(pi h)
        //                   of this run's surface material and reports whether
        //                   thermal.lateral_conduction is advised. Log only. false = no advisory.
        bool        lateral_advisor = true;
        // Radiation-coupling re-thermal of all facets instead of the selected
        // subset, so that the lateral-off companion of a lateral-on run takes the
        // same path. Lateral conduction implies it. Off by default.
        bool   rethermal_all_faces  = false;

        // Action on a facet with two timescales in its forcing. The anchor fits
        // one conductance G to the variance of the forcing, and diurnal plus
        // seasonal power in one series asks a single G to cover two regimes.
        // Detection is always on and reported (status lumped-two-timescale or
        // fallback-two-timescale, with the sub-diurnal variance fraction).
        // false (default): run the anchor anyway. true: use T_w on such facets.
        // T_w carries the warm Jensen bias, which on lit facets is larger than
        // the anchor's error.
        bool seed_anchor_refuse_two_timescale = false;

        // Length, in diurnal cycles, of the CPU analytic clear-sky
        // pre-conditioner: cos(lat) cos(h) insolation with no topography,
        // shadowing, infrared or indirect flux, integrated before the real
        // forcing. It is a forcing, not a seed. equilibration_orbits does not
        // count it, and the GPU has no equivalent.
        //   -1 (default): follow spinup_seed (physical: 0, legacy:
        //     2 round(year/day), that is Moon 24, Europa 2, Mercury 2, and at
        //     least 1)
        //    0: off.  > 0: this many, with a notice.
        // PTM_ANALYTIC_SEED_CYCLES overrides the key.
        double analytic_seed_cycles = -1.0;

        // Ice stability. When on, the solver accumulates the time-mean
        // sublimation rate <E(T(z,t))> at each depth node over the statistics
        // window. After the solve, the default criterion ("retention",
        // ice/ice_retention.h) fills the column with ice at the start of an
        // age, lets the ice table retreat by vapor diffusion through the dry
        // overburden, and writes the ice-table depth at the end of the age to
        // statistics/ice_depth.bin. The "flux" criterion solves
        // J(z) = mu l <E>(z)/(2z) = J0 (Schorghofer and Taylor, 2007, Eq. 11)
        // and writes statistics/ice_depth_flux.bin. Off by default.
        bool compute_ice_stability = false;
        /// @brief Sub-section `thermal.ice_stability:` (criterion and regolith parameters).
        struct IceStabilityParams {
            std::string criterion           = "retention";  // "retention" | "flux" (legacy)
            double retention_age_gyr        = 1.0;      // age of the retention criterion [Gyr]
            std::string ice_inventory       = "pore_filling";  // pore_filling | weight_fraction
            double ice_weight_fraction      = 0.056;    // weight_fraction only (LCROSS, Colaprete et al., 2010)
            // Regolith grain density [kg m^-3]. Porosity = 1 - rho(z)/rho_grain.
            // -1 = the body's value (3100 for the Moon and Mercury). A generic
            // body must set it. The run stops for an ice regolith (Europa).
            double grain_density_kgm3       = -1.0;
            // J0 of the flux criterion [kg m^-2 s^-1]: 947 kg m^-2 Gyr^-1, about
            // 1 m of ice per Gyr, 114.4 K. Schorghofer and Taylor (2007) and
            // Paige et al. (2010) use 3.17e-17.
            double flux_threshold_kgm2s     = 3.0e-14;
            // Not a YAML key: true when the file sets flux_threshold_kgm2s. With
            // the retention criterion such a config also gets the flux product
            // (statistics/ice_depth_flux.bin), with a notice.
            bool   flux_threshold_set       = false;
            double grain_hop_length_um      = 75.0;     // l [um], vapor transport length (both criteria)
            double geothermal_gradient_K_per_m = 0.0;   // gradient added to the solver T(z) [K m^-1], 0 = none
            double sublimation_enthalpy_kJmol  = 51.058; // Q [kJ mol^-1] (Schorghofer Eq. 4)
            int    n_depth_subsamples       = -1;       // -1 = every depth node
        } ice_stability;
    } thermal;
    
    /// @brief Section `illumination:` (direct and reflected sunlight, shadow rays, albedo maps).
    struct IlluminationParams {
        bool include_primary_reflection = true;  // sunlight reflected by the primary
        // Phase law of the primary's reflected light (primary_disk.h):
        //   "auto" (default): earth_empirical for Earth, lambert for every other
        //       primary (resolved in illumination_model.cpp). provenance.txt
        //       records the result.
        //   "lambert": Lambert sphere with the body's *_BOND_ALBEDO constant.
        //   "earth_empirical": Earth's observed phase curve, Bond albedo 0.294.
        //       The run stops for a primary other than Earth unless
        //       primary_phase_function_force_any_primary is true.
        std::string primary_phase_function = "auto";
        bool primary_phase_function_force_any_primary = false;
        bool use_batch_processing = true;  // SIMD batch illumination
        // Print the output-cadence advisory (thermal/cadence_advisor.h): the
        // shortest direct-sun events this mesh can produce against the output
        // step, and after the run the area lit in exactly one output frame. Log
        // and provenance.txt only.
        bool cadence_advisor = true;
        // Test primary-disk rays (planetshine) against the open-mesh body sphere
        // R_occ, as for direct sunlight. false omits the test, which lets primary
        // light through the body onto facets tilted toward a primary below the
        // horizon. Written to provenance.txt.
        bool primary_disk_body_cull = true;
        // Find and load a spatial albedo map. When true, albedo_maps_directory
        // and a non-empty albedo_map must exist.
        bool use_albedo_map = true;
        std::string albedo_map = "";  // albedo map file (FITS), empty = found in albedo_maps_directory
        std::string albedo_maps_directory = "data/albedo_maps";
        std::string positions_file = "";  // body positions file, empty = none

        // GPU shadow rays through BVHGPUPool. Off by default (Embree on the CPU).
        bool use_gpu = false;

        // GPU pool of the shadow-ray tracer. gpu_devices: 1 = one GPU, 0 = every
        // enumerated GPU. gpu_device_ids (a YAML list) overrides gpu_devices
        // when not empty. gpu_inter_batch_pause_ms: pause between batches [ms].
        int gpu_devices = 1;
        std::vector<int> gpu_device_ids;
        int  gpu_inter_batch_pause_ms = 0;

        // Serialized BVH cache of the GPU shadow-ray tracer (use_gpu: true only),
        // written after the first build and read on later runs. Empty =
        // <output>/bvh_cache.bvh1. "off" disables it.
        std::string bvh_cache_file = "";

        // Solar-disk rule for direct sunlight:
        //   "legacy" (default): center ray clear gives the full disk, otherwise 9
        //       Hammersley samples. The body sphere is tested on the center ray only.
        //   "chord": a 25-probe screen, then three columns are bisected and a
        //       piecewise-linear fit of the disk edge is integrated analytically, with
        //       a 128-ray check of the fit (1024-sample fallback). Body sphere tested
        //       per ray. CPU batch path only.
        //   "reference": for validation, about 12,900 rays per partly lit facet and frame.
        std::string solar_disk_scheme = "legacy";
        // Solar limb darkening for the non-legacy schemes: "none" (uniform disk,
        // default) or "neckel_labs" (bolometric, Neckel and Labs, 1994). The disk
        // total stays S cos i.
        std::string solar_limb_darkening = "none";
        // Chord-scheme options that change results (off by default, solar_disk_scheme:
        // chord only, docs/solar-disk-scheme.md). check_adaptive_n > 0: check the
        // fit with that many points when every screen probe agrees with it (else
        // 128). fallback_n: Hammersley samples of the fallback.
        int solar_disk_chord_check_adaptive_n = 0;
        int solar_disk_chord_fallback_n = 1024;
        // > 0 [disk radii]: start each column's edge search from a bracket around
        // the edge extrapolated from the facet's two previous frames. Results then
        // depend on the frame sequence.
        double solar_disk_chord_temporal = 0.0;
        // Resolve the primary's occultation of the Sun (eclipses) between frames.
        // An ephemeris-only pass flags the intervals in which the primary covers
        // part of the solar disk for any facet. Inside them the thermal forcing
        // uses each facet's analytic, limb-darkened light curve (oblate limb from
        // the SPICE figure) times its eclipse-free direct flux, integrated over
        // each thermal substep. Acts in the spin-up and the output window. No
        // effect without a primary or an eclipse. See docs/thermal-model.md,
        // section 6.4. Off by default. Implemented on the CPU SIMD batch solver
        // only: the GPU, CPU scalar, streamed-forcing and lateral (time-outer)
        // paths stop when it is on, and so does a run whose positions do not come
        // from SPICE.
        bool resolve_occultations = false;
    } illumination;
    
    /// @brief Section `output:` (output directory, formats and optional products).
    struct OutputParams {
        std::string directory = "output";
        std::string format = "binary";  // "binary" or "vtk"
        std::string vtk_mode = "both";  // "thermal", "complete", "both"
        bool include_primary_ir = false;    // include the primary's infrared in the VTK output
        std::string thermal_vtk_file = "";  // thermal VTK file name
        std::string complete_vtk_file = ""; // complete VTK file name
        std::string locations_file = "";    // latitude-longitude points for per-location output, must exist
        std::string series_output = "";     // per-location illumination series, empty = illumination_series.csv
        std::string location_data = "";
        std::string depths_file = "";       // depths [m] for per-location depth series, must exist
        bool skip_time_series = false;  // skip per-step binary writes (statistics still computed)
        // Write merge-friendly raw statistics (per-facet sums, sample counts and
        // the ice-stability <E(z)> accumulator) to statistics/_raw/ next to the
        // {datatype}_{max,avg,min}.bin files, for ptm_merge_chunks.
        bool write_raw_stats = false;

        // Subsurface temperature maps. Depths [m] at which mesh-wide statistics
        // are written like the surface ones, as temperature_z<meters>m_<stat>.bin.
        // Must be a YAML list. Empty (default) = off, and then no other product
        // changes. Weights, snapped depths, residuals and the predicted
        // interpolation bias per depth go to statistics/depth_map_z.json. The
        // checks (a depth below the deepest node, duplicates, an unknown
        // statistic, a file-name collision after snapping, an oversized product)
        // are in thermal/depth_map_plan.h.
        std::vector<double> map_depths_m;

        // Snap each requested depth to the nearest grid node. Linear
        // interpolation at an off-node depth has an instantaneous error of about
        // 1.2e-3 A for a diurnal amplitude A (0.2 K at A = 160 K). With false the
        // run prints the per-depth bias.
        bool map_depth_snap_to_node = true;

        // Statistics per depth: any subset of avg, max, min (a YAML list). avg
        // commutes with interpolation. max and min do not, so they are
        // accumulated in the solver at the requested depth.
        std::vector<std::string> map_depth_stats = {"avg", "max", "min"};

        // Also write the temperature at each map_depths_m depth at every output
        // step, as frames <field>/<field>_NNNNNN.bin beside temperature/ (same
        // format and frame numbering). Off by default. CPU solvers only. The
        // size, depths x frames x facets x 4 bytes, is checked before the run.
        bool map_depths_per_step = false;

        // Skip writing mesh.ply. Chunked runs write it from chunk 0 only.
        bool skip_mesh = false;
    } output;

    /**
     * @brief Section `flux_cubes:` (passive measurement cubes on the terrain).
     *
     * Reports incident irradiance on six oriented faces of each cube, by
     * component, at every output step. Cubes never occlude, emit, scatter or
     * enter the radiosity solve, so enabling them changes no mesh-wide field.
     * A top-level section, so that the body-default handling of built-in
     * bodies does not reach it. See docs/flux-cubes.md.
     */
    struct FluxCubeParams {
        bool enabled = false;
        // Geometry cache from ptm_flux_cube_geom. Required when enabled. A
        // missing cache or one with a mismatched key stops the run.
        std::string cache_file = "";
        // One cache per cube height (FcgHeader.height_m is part of the cache
        // key). All are used in one run: one thermal solve, one flux-cube pass
        // and one .fcb file per cache. Must be a YAML list. Empty (default) =
        // the single cache_file, whose outputs keep their names. Setting both
        // cache_file and cache_files stops the run.
        std::vector<std::string> cache_files;
        bool write_binary = true;      // flux_cubes/flux_cubes.fcb
        bool write_csv = true;         // flux_cubes/csv/cube_XXXXX.csv
        int  write_csv_max_cubes = 0;  // largest number of CSV files, 0 = every cube
        // Solar shadow probe: 1 = center ray only, 5 = center and the four
        // horizontal face centers (spread = edge_m), which also sets the
        // per-epoch `penumbral` flag when the five disagree.
        int  shadow_probe_rays = 5;
        // Named locations, checked against the cache. Placement is fixed in the
        // cache by ptm_flux_cube_geom. The run stops if the cache lacks a name
        // in this list, or a position when one is given, so an edited list with
        // a stale cache is caught. Must be a YAML list of maps.
        struct NamedLocation {
            std::string name;
            double lat_deg = 0.0;
            double lon_deg = 0.0;
            // Not a YAML key: true when the entry gives both lat_deg and lon_deg
            // (one without the other stops the run). The position is then checked too.
            bool has_lat_lon = false;
            double height_m = -1.0;   // <0 => cache/site default
            double edge_m = -1.0;     // <0 => cache/site default
        };
        std::vector<NamedLocation> locations;
    } flux_cubes;

    /**
     * @brief Section `shadow_depth:` (per-facet shadow depth above the surface).
     *
     * The shadow depth is the largest height above the surface at which the Sun
     * is not even partly visible, per facet and output epoch. A top-level
     * section, like flux_cubes. The pass reads arrays and writes its own
     * files, so it changes no other output.
     */
    struct ShadowDepthParams {
        bool enabled = false;
        // Search ceiling [m]. A mission parameter, not a physical constant.
        double h_max_m = 5.0;
        // March rungs, then bisections inside the bracket the march found. Pure
        // bisection assumes one blocked-to-clear transition, which an overhang
        // breaks. Final bracket = h_max/(march_steps 2^bisect_rounds) =
        // 0.0195 m at the defaults.
        int march_steps = 16;
        int bisect_rounds = 4;
        // Solar-disk directions for a facet whose five probes are all blocked,
        // at the surface and top rungs only (at least 8). The umbra is defined
        // by the engine's own finite disk.
        int solar_disk_samples = 128;
        // Per-epoch frames in shadow_depth/. The window statistics and the
        // manifest are written regardless.
        bool write_frames = true;
        // Sampled monotonicity check of the rungs above the first clear one,
        // which the march does not test. 0 disables it, and the manifest then
        // records a zero sample rather than a zero failure count.
        int monotonicity_faces = 10000;
        int monotonicity_epochs = 10;
    } shadow_depth;

    /// @brief Section `radiation:` (view factors, radiosity, radiation-thermal coupling).
    struct RadiationParams {
        bool enabled = false;
        // Facets that keep the indirect flux the radiosity solve computed for
        // them. The solve always covers all facets. This set only masks the copy.
        //   "all" (default): every facet.
        //   "shadow": facets shadowed at least min_shadow_fraction of the time,
        //       counted over the run's own illumination series. A warm-started
        //       chunk has no spin-up samples, so a chunked run classifies facets
        //       differently from a single run and zeroes the indirect flux of
        //       some. For reproducing published runs, with coupling_mode: legacy.
        // PTM_EXCHANGE_SELECTION=all|shadow or --rad-exchange-selection <mode> override.
        std::string exchange_selection = "all";
        // Shadow fraction threshold, used only with exchange_selection: shadow.
        double min_shadow_fraction = 0.3;
        bool verbose = false;
        bool use_gpu = false;
        // View-factor matrix file. A relative path is taken from the YAML
        // file's directory. Written on the first run when absent.
        std::string view_factor_file = "";
        // Largest number of Picard sweeps of the radiation-thermal coupling
        // loop. The loop contracts at a rate r <= eps rho(F)/(1 - (1 - eps) rho(F)),
        // with rho(F) the spectral radius of the view-factor matrix, so meshes
        // with large rho(F) need more sweeps, and a truncated loop leaves
        // surfaces cold. The engine prints rho(F) and the implied sweep count
        // before the loop and warns when this value is lower.
        int max_coupling_iterations = 16;
        double coupling_temp_threshold = 0.5;  // convergence threshold on surface temperature [K]
        // Indirect-flux selection threshold [W m^-2], coupling_select_mode: legacy only
        double coupling_flux_threshold = 0.1;
        // Stop when fewer than this fraction of facets still change, coupling_mode: legacy only
        double coupling_face_fraction = 0.01;
        // Facet selection for the coupling re-thermal.
        //   "physics" (default): linearized prediction
        //       dT = (1 - alpha) dF / (4 eps sigma T^3). Facets whose predicted
        //       change exceeds the selection threshold (see coupling_mode) are
        //       solved again. Facets whose change in the previous iteration was
        //       below the threshold are held.
        //   "legacy": absolute flux threshold (largest indirect flux >
        //       coupling_flux_threshold).
        std::string coupling_select_mode = "physics";
        // Factor on the predicted-dT threshold (default 0.5, toward inclusion),
        // since the linear prediction fails for large dF. Used only with
        // coupling_mode: legacy.
        double coupling_select_safety = 0.5;
        // Stopping and selection rules of the Picard coupling. Under legacy every
        // input to the selection and exit tests is a maximum over the window, so
        // windows of different length select different facets and stop after a
        // different number of sweeps, and the result depends on where chunk
        // boundaries fall.
        //   "bounded" (default): the selection threshold is the absolute
        //       coupling_select_dt (default 0 K, every facet with any indirect
        //       flux) and the coupling_face_fraction exit is off.
        //   "fixed": as bounded, and the exit on coupling_temp_threshold is off
        //       too, so every window runs max_coupling_iterations sweeps.
        //   "legacy": threshold coupling_temp_threshold x coupling_select_safety
        //       and the face-fraction exit is on. For reproducing published runs.
        // PTM_COUPLING_MODE=bounded|fixed|legacy or --rad-coupling-mode <mode> override.
        std::string coupling_mode = "bounded";
        // Absolute predicted-dT selection threshold [K], bounded and fixed only.
        // 0 = every facet with any indirect flux. A value > 0 saves time and
        // makes the result depend on chunk boundaries at that size. The run
        // warns when it is set.
        double coupling_select_dt = 0.0;
        // Anderson acceleration of the thermal-radiation coupling loop. It acts on
        // the per-facet, per-step indirect flux the re-thermal uses, from iteration 1
        // on (iteration 0 and the eq-indirect seed are unchanged). Depth m = number of
        // history columns. Mixing beta = the loop relaxation (PTM_RAD_COUPLING_RELAX,
        // default 1). Tikhonov regularization is relative to the largest diagonal
        // entry of the normal matrix. The mixed flux is clipped at 0. A growing
        // residual restarts the history, and the third restart switches to plain Picard.
        // Converged when the Picard residual in kelvin,
        // max |G(x) - x| / (4 eps sigma T^3) < coupling_temp_threshold, and one further plain sweep moves
        // no surface temperature by more than coupling_temp_threshold (the quoted number).
        // m = 0 keeps the bookkeeping but takes the relaxed fixed-point step and the stopping tests of
        // the loop without Anderson.
        // min_coupling_iterations: the Anderson, max-temperature and face-fraction exits wait until this
        // many coupling sweeps. The exit taken when no facet needs a re-run does not wait. A warm-started
        // run needs >= 3 sweeps: the change of sweep 1 is taken from the temperatures before the first
        // coupled sweep, and the contraction-rate estimate needs two changes after it. 0 = no minimum (default).
        int    min_coupling_iterations = 0;
        bool   anderson_acceleration = false;
        int    anderson_depth        = 4;
        double anderson_tikhonov     = 1e-10;
        bool use_hmatrix = false;
        bool use_aca = true;
        double aca_tolerance = 1e-3;  // ACA relative tolerance (H-matrix builder)
        int aca_max_rank = 50;        // largest ACA block rank (H-matrix builder)
        int hmatrix_threads = 0;  // 0 = auto
        // Adaptive neighbor selection (sparse view factors)
        bool adaptive_neighbors = true;           // per-facet adaptive selection
        double captured_energy_target = 0.95;     // fraction of the radiative potential each facet's neighbors capture
        int max_neighbors = 500;                  // largest number of neighbors per facet
        int min_neighbors = 20;                   // smallest number of neighbors per facet
        bool use_cluster_cull = false;            // approximate octree cluster-pair cull before ranking (drops visible pairs on rough terrain)
        // Near-field quadrature order m of the in-engine sparse view-factor
        // builder. Both facets of a near pair are sampled at the centroids of
        // m x m equal-area sub-triangles (m^2 points per facet, m^4 kernel
        // evaluations per pair), so A_i F_ij = A_j F_ji holds as an identity. 1 to 8,
        // out of range stops the run. Not used by the H-matrix and Monte Carlo
        // builders, or when view_factor_file is loaded.
        int nearfield_quadrature_order = 3;
        // Near/far switch of both in-engine builders: a pair is near when
        // r < nearfield_window_factor (sqrt(A_i) + sqrt(A_j)). 0 = no pair is
        // near (centroid estimate only, with a warning). A very large value
        // makes every pair near. Negative stops the run.
        double nearfield_window_factor = 4.0;
        // Monte Carlo ray-gather view-factor builder (mc_view_factor.cpp). Off by
        // default. It takes precedence over use_hmatrix, and the default is the
        // sparse matrix builder.
        bool use_monte_carlo_vf = false;
        int mc_rays_per_face = 100000;  // rays per source facet
        // Anisotropic (roughness-beamed) thermal emission (Smith, 1967).
        // false (default): Lambertian emission. true requires rms_slope_deg > 0,
        // otherwise the run stops. A config with rms_slope_deg > 0 and no
        // beaming key gets beaming on, with a notice. Meant for facets much
        // larger than the thermal-isolation scale of the roughness. Meshes that
        // resolve the roughness leave it off. See docs/radiation-exchange.md, section 8.
        bool beaming = false;
        // RMS sub-facet slope w [deg]. Literature range 20-37 deg. 32.5 is the
        // lunar highlands value of Jhoti et al. (2024), Table 1. No effect
        // unless beaming: true. 0 (default) = Lambertian.
        double rms_slope_deg = 0.0;
        double beam_vf_threshold = 1e-7;  // smallest renormalized view factor kept as a beaming pair
        // Radiance-weighted pruning threshold [W m^-2], applied when the
        // view-factor matrix is assembled by tools/vf_referee/assemble_vf.py,
        // not in the engine, which only logs it. 0.0 (default) = no pruning.
        // Distinct from visibility_threshold, the storage floor of the build.
        // The run scripts pass it to the assembler as PTM_RADIANCE_PRUNE_EPS,
        // which takes precedence. See docs/radiation-exchange.md, section 11.
        double radiance_prune_eps = 0.0;
        // Band-separated radiosity (visible and thermal infrared). Default on.
        // false gives the gray solve. See docs/radiation-exchange.md, section 3.
        bool band_separated = true;
        // GPU radiosity pool, used only with use_gpu. The time steps of a sweep
        // are independent, so they are split across GPUs. gpu_devices: 1 = one
        // GPU. gpu_device_ids (a YAML list) overrides gpu_devices when not empty.
        int gpu_devices = 1;
        std::vector<int> gpu_device_ids;
        // Time steps per pool dispatch. 0 or `auto` = sized from free host RAM
        // at each sweep. A positive integer sets it. Either is raised to at least
        // min(time steps of the sweep, 4 gpu_devices), and a negative value warns
        // and becomes 0. radiation::planPoolBatchSize().
        int gpu_batch_size = 0;
        int gpu_inter_batch_pause_ms = 0;    // pause between batches [ms]
    } radiation;

    /**
     * @brief Section `generic_body:` (a user-defined body).
     *
     * Keys sit in sub-sections shape:, orbit:, spin: and surface: as noted.
     * A value of -1 (or empty) means not set. A body file named by config_file
     * is loaded first, and values set in the main file take precedence.
     */
    struct GenericBodyParams {
        std::string name = "";            // body name
        std::string config_file = "";     // body YAML file loaded as the base
        std::string ephemeris_source = "auto"; // "auto" (Keplerian), "keplerian" or "spice"
        std::string spice_metakernel = "";    // SPICE metakernel
        std::string naif_id = "";             // NAIF body ID (e.g. "2000269"), needed for SPICE to resolve a small body

        // Sub-section shape:
        std::string shape_type = "";      // key type: "spherical", "ellipsoidal", "custom_mesh"
        double radius_km = -1.0;          // [km]
        // Key semi_axes_km: a list of exactly three semi-axes a, b, c [km]
        double semi_axis_a_km = -1.0;
        double semi_axis_b_km = -1.0;
        double semi_axis_c_km = -1.0;
        std::string mesh_file = "";       // custom mesh file (OBJ/PLY), custom_mesh only
        double mesh_scale = 1.0;          // scale factor of the custom mesh

        // Sub-section orbit: [AU, deg]. semi_major_axis_au > 0 marks the orbit
        // as given. The angles and the eccentricity are applied when >= 0.
        double semi_major_axis_au = -1.0;
        double eccentricity = -1.0;
        double inclination_deg = -1.0;
        double lon_ascending_node_deg = -1.0;
        double arg_perihelion_deg = -1.0;
        double mean_anomaly_deg = -1.0;  // M0 at orbital_epoch
        // Key orbit.epoch: epoch of the osculating elements (TDB,
        // orbital/epoch_parse.h). Empty = J2000.
        std::string orbital_epoch = "";

        // Sub-section spin: [h, deg]. spin_period_hours (key period_hours) > 0
        // marks the spin as given.
        double spin_period_hours = -1.0;
        double pole_ra_deg = -1.0;
        double pole_dec_deg = -1.0;
        // Prime meridian angle W0 [deg] at spin_epoch, taken about the pole
        // from the body's reference axis (orbital/body_fixed_frame.cpp): J2000
        // ecliptic +x (the vernal equinox) projected onto the body's equatorial
        // plane, or ecliptic +y if the pole is within 25.8 deg of +x.
        // W(t) = W0 + 360 deg (t - epoch) / period.
        double prime_meridian_deg = 0.0;
        bool prime_meridian_set = false;  // not a YAML key: prime_meridian_deg is present in this file
        // Key spin.epoch: epoch of prime_meridian_deg (TDB, orbital/epoch_parse.h).
        // Empty = J2000 (JD 2451545.0 TDB).
        std::string spin_epoch = "";

        // Sub-section surface: overrides of the rocky-asteroid defaults
        // (-1 = not set). Units: ks, kd [W m^-1 K^-1], rhos, rhod [kg m^-3],
        // H_scale (key H) [m], cp0 [J kg^-1 K^-1], Qb [W m^-2].
        double albedo = -1.0;
        double emissivity = -1.0;
        double ks = -1.0;
        double kd = -1.0;
        double rhos = -1.0;
        double rhod = -1.0;
        double H_scale = -1.0;
        double cp0 = -1.0;
        double Qb = -1.0;
        double chi = -1.0;  // radiative conductivity parameter (-1 = 2.7)

        /// True when an orbit is given (semi_major_axis_au > 0).
        bool hasOrbitalElements() const {
            return semi_major_axis_au > 0.0;
        }
        /// True when a spin is given (spin_period_hours > 0).
        bool hasSpinState() const {
            return spin_period_hours > 0.0;
        }
        /// True when any part of the section is set.
        bool isConfigured() const {
            return !config_file.empty() || !name.empty()
                || hasOrbitalElements() || hasSpinState();
        }
    } generic_body;

    /**
     * @brief Section `thermophysical:` (property overrides, albedo and conductivity laws).
     *
     * Overrides are applied to the body after construction, built-in bodies
     * included. A negative value leaves the body's value.
     */
    struct ThermophysicalParams {
        bool albedo_explicit = false;  // not a YAML key: true when use_default_albedo: false
        // > 0: thermal inertia [J m^-2 K^-1 s^-1/2] constant in temperature and
        // depth (chi = 0, constant cp)
        double constant_thermal_inertia = -1.0;
        double albedo_override = -1.0;      // >= 0: Bond albedo A0
        double emissivity_override = -1.0;  // > 0: emissivity
        double ks_override = -1.0;          // > 0: surface conductivity ks [W m^-1 K^-1]
        double kd_override = -1.0;          // > 0: deep conductivity kd [W m^-1 K^-1]
        // > 0: e-folding depth H [m] over which density and contact
        // conductivity go from their surface to their deep values
        // (Hayne et al., 2017):
        //     rho(z) = rhod + (rhos - rhod) exp(-z/H)
        //     kc(z)  = kd   + (ks   - kd  ) exp(-z/H)
        // H has no effect when ks == kd and rhos == rhod (as
        // constant_thermal_inertia sets), and a per-facet H map takes
        // precedence on the facets it covers. Both cases print a warning.
        double H_override = -1.0;

        // Directional-hemispheric (Hapke) albedo, off by default. When on, the
        // absorbed sunlight uses
        //   A_h(mu0) = 1 - gamma H(mu0),  H(mu0) = (1 + 2 mu0) / (1 + 2 mu0 gamma),
        // with mu0 the cosine of the incidence angle and gamma = (1 - A0)/(1 + 2 A0)
        // from each facet's own albedo A0, so that A_h(1) = A0 (Hapke, 2012),
        // in place of the Hayne et al. (2017) albedo law. Turned on by
        // `incidence_angle_albedo: true` or `albedo_model: hapke`.
        bool   albedo_hapke = false;        // not a YAML key: set by either spelling above
        double albedo_hapke_w = -1.0;       // single-scattering albedo w, logged only. <0 =
                                            // derived from the Bond albedo A0 for the log.

        // Regolith thermal-conductivity law.
        //   "hayne2017"    (default) k = kc(z) (1 + chi (T/350)^3)
        //   "martinez2021"           k = (A1 rho - A2) k_am(T) + (B1 rho - B2) T^3
        //                            (Martinez and Siegler, 2021, JGR Planets 126,
        //                            e2021JE006829). Temperature-dependent solid
        //                            conduction for very cold regolith, where the
        //                            Hayne form is extrapolated below its laboratory
        //                            range (about 150 K).
        // An unknown value is printed by the parser and kept. ptm_thermal_sim
        // then stops with an error naming the valid values. Under martinez2021
        // ks and kd have no effect on conduction (Eq. 10 depends on rho(z) only),
        // and the engine prints so at startup.
        std::string conductivity_model = "hayne2017";
    } thermophysical;

    bool thermophysical_albedo_explicit = false;  // not a YAML key: copy of thermophysical.albedo_explicit

    /// @brief Section `advanced:`.
    struct AdvancedParams {
        bool verbose = false;
        double default_visible_albedo = -1.0;  // not read by the engine
    } advanced;

    /**
     * @brief Section `gpu:` (GPU radiosity rung and die placement).
     *
     * It sets whether a GPU radiosity rung may run, and on which dies each pool
     * may run. The per-solver keys (gpu_devices, gpu_device_ids, gpu_batch_size) set how
     * an allowed rung runs. The mechanism is in gpu/gpu_guardrails.h, the
     * platform table and the cost of each guard in
     * docs/dev/gpu-wedge-guardrails.md.
     */
    struct GpuParams {
        // Smallest VRAM headroom [GiB] a resident radiosity matrix copy may leave
        // on a device. A smaller margin is enforced on macOS with AMD GPUs, or on
        // any platform when the key (or PTM_GPU_MIN_VRAM_MARGIN_GIB) is set, and
        // only flagged elsewhere. Enforced means thin_margin_policy decides: by
        // default the rung is kept on dies disjoint from the thermal pool and
        // dropped to the CPU only without that separation or below
        // hard_min_vram_margin_gib. 0 = fit check only.
        double min_vram_margin_gib = 2.0;
        // auto | shared | disjoint. Whether the radiosity matrix copy and the GPU
        // thermal pool may share dies. See decidePlacement().
        std::string placement_policy = "auto";
        // Margin below which `auto` separates the two pools [GiB].
        double placement_margin_gib = 4.0;
        // Action on a margin below min_vram_margin_gib:
        //   separate (default): keep the GPU rung on dies disjoint from the
        //            thermal pool, and drop it only below hard_min_vram_margin_gib.
        //   refuse:  drop the GPU rung (radiosity on the CPU).
        // Both avoid sharing a die. On a large matrix, separation costs far
        // less than CPU radiosity.
        std::string thin_margin_policy = "separate";
        // The floor below which even `separate` drops the rung [GiB].
        double hard_min_vram_margin_gib = 0.25;
        // Not a YAML key: true when min_vram_margin_gib was set in the config or
        // the environment, which makes the floor apply on every platform.
        bool min_vram_margin_explicit = false;
        // Wall-clock budget [s] each GPU thermal dispatch is sized against
        // (adaptive self-chunking, machine-profile ceiling, calibration).
        // Affects dispatch boundaries only, not results.
        // PTM_GPU_DISPATCH_TARGET_S overrides. 0.1-10 s, otherwise warned and ignored.
        double dispatch_target_s = 1.5;
        // Not a YAML key: true when dispatch_target_s was set in the config
        // (provenance then names the config as the source).
        bool dispatch_target_explicit = false;
    } gpu;
};

/**
 * @brief Reads, writes and checks the YAML run configuration.
 *
 * Without yaml-cpp (HAVE_YAML_CPP undefined) loadFromYAML throws, saveToYAML
 * returns false and applyEngineEnv only warns.
 */
class ConfigParser {
public:
    ConfigParser() = default;
    ~ConfigParser() = default;
    
    // Not copyable, movable
    ConfigParser(const ConfigParser&) = delete;
    ConfigParser& operator=(const ConfigParser&) = delete;
    ConfigParser(ConfigParser&&) = default;
    ConfigParser& operator=(ConfigParser&&) = default;
    
    /**
     * @brief Read a YAML configuration file.
     *
     * Reads the sections simulation, mesh, thermal, illumination, output,
     * radiation, generic_body, thermophysical, advanced, gpu, flux_cubes and
     * shadow_depth. A missing key keeps the default of SimulationConfig.
     * Keys whose value is a list must be YAML sequences. Relative data paths
     * are resolved against PTM_DATA_ROOT or the repository data/ directory,
     * and a relative radiation.view_factor_file against the directory of the
     * file. Keys the engine does not read are listed in one warning (see
     * lastUnknownConfigKeyCount()). Value ranges are not checked here (see
     * validate()). The `engine_env:` block is read by applyEngineEnv().
     *
     * @param filename Path to the YAML configuration file
     * @return The configuration, defaults filled in.
     * @throws std::runtime_error on a YAML error, a scalar where a list is
     *         required, generic_body.shape.semi_axes_km not of length 3, both
     *         flux_cubes.cache_file and cache_files set, a flux_cubes location
     *         with only one of lat_deg and lon_deg, or a build without
     *         yaml-cpp. The message is also kept in getLastError().
     * @note A required data file that does not exist ends the process
     *       (exit status 1) after naming the file and how to fetch it.
     */
    SimulationConfig loadFromYAML(const std::string& filename);

    /**
     * @brief Apply a config's `engine_env:` block to the process environment.
     *
     * The block maps environment variable names to values that the run needs.
     * A variable already set in the process environment to a different value
     * is left as it is and the conflict is logged, so a command-line override
     * (or scripts/ptm_run_with_engine_env.py) still works. Every variable is
     * logged with its disposition (applied, already set, conflict). A file
     * that cannot be read, a block that is not a mapping, and entries that are
     * not plain scalars are skipped with a warning.
     *
     * @param filename Path to the YAML configuration file
     * @return Number of variables newly set in the environment.
     * @note Call before loadFromYAML and before any solver is constructed:
     *       several options read their variable once, on first use.
     */
    static int applyEngineEnv(const std::string& filename);

    /**
     * @brief Write a configuration as YAML.
     *
     * Writes the simulation, mesh, thermal, illumination, output and advanced
     * (verbose only) sections. Many keys are written only when they differ
     * from the default. The radiation, generic_body, thermophysical, gpu,
     * flux_cubes and shadow_depth sections are not written.
     *
     * @param filename Path of the output YAML file
     * @param config Configuration to write
     * @return true on success. On failure the message is in getLastError().
     */
    bool saveToYAML(const std::string& filename, const SimulationConfig& config);
    
    /**
     * @brief Override configuration values from command-line arguments.
     *
     * Handles a subset of the flags of ptm_thermal_sim (for example --start,
     * --duration, --timesteps, --body, --resolution, --mesh-file,
     * --thermal-m/-n/-b, --output). Other arguments are skipped.
     *
     * @param config Configuration to modify
     * @param argc Argument count
     * @param argv Argument vector
     * @throws std::invalid_argument or std::out_of_range from std::stod and
     *         std::stoi when a numeric flag has a value that is not a number.
     * @note ptm_thermal_sim parses its own command line and does not call this.
     */
    void overrideFromCommandLine(SimulationConfig& config, int argc, char** argv);
    
    /**
     * @brief Write a commented template configuration file.
     *
     * Covers the simulation, mesh, thermal, illumination, output and advanced
     * sections. Some values in it differ from the defaults of SimulationConfig.
     *
     * @param filename Output file name
     * @return false if the file cannot be created.
     */
    static bool generateTemplate(const std::string& filename);
    
    /**
     * @brief Check value ranges and allowed values of a configuration.
     *
     * Checks duration and time steps, mesh resolution and scale, thread
     * count, the spin-up keys, the seed and GPU solver modes, the lateral
     * conduction and Anderson keys, eq_extrapolation, the exclusive property
     * maps, and the output format and VTK mode.
     *
     * @param config Configuration to check
     * @return true if every check passes. Each failure is printed to stderr.
     * @note ptm_thermal_sim does not call this. It repeats the checks it needs
     *       where it uses the values.
     */
    static bool validate(const SimulationConfig& config);
    
    /// Message of the last failed load or save.
    const std::string& getLastError() const { return last_error_; }

private:
    std::string last_error_;
    
    // Section parsers. Declared but not defined: loadFromYAML parses inline.
    void parseTimeSection(SimulationConfig::TimeParams& params, const void* node);
    void parseMeshSection(SimulationConfig::MeshParams& params, const void* node);
    void parseThermalSection(SimulationConfig::ThermalParams& params, const void* node);
    void parseIlluminationSection(SimulationConfig::IlluminationParams& params, const void* node);
    void parseOutputSection(SimulationConfig::OutputParams& params, const void* node);
    void parseRadiationSection(SimulationConfig::RadiationParams& params, const void* node);
    void parseAdvancedSection(SimulationConfig::AdvancedParams& params, const void* node);
};

/// Number of keys in the last YAML file loaded by ConfigParser::loadFromYAML that
/// the engine does not read (each listed in its warning). 0 when none.
int lastUnknownConfigKeyCount();

} // namespace ptm

#endif // PTM_CONFIG_PARSER_H