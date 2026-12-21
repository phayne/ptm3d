/**
 * @file ptm_exosphere_integration.h
 * @brief Coupling of the Europa exosphere and ice model to PTM3D thermal output.
 *
 * The integration reads the surface temperature frames of a PTM3D run on the same
 * mesh and drives the exosphere model with them, either step by step over the
 * loaded frames or, in the multi-timescale mode, by averaging fluxes over one
 * diurnal cycle and advancing the ice layer in epochs and super-steps.
 */
#ifndef PTM_EXOSPHERE_INTEGRATION_H
#define PTM_EXOSPHERE_INTEGRATION_H

#include <memory>
#include <vector>
#include <array>
#include <string>
#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "albedo_refresh.h"
#include "diurnal_albedo_response.h"
#include "ice_layer_model.h"   // LagBarrierConfig (held by value)

namespace ptm {
    struct Mesh;

    namespace exosphere {

        // Declared only. The integration holds these by unique_ptr, and the
        // destructor is defined in the .cpp where the types are complete.
        class ExosphereModel;
        class FixedKernelTransportOperator;
        class SputteringModel;
        struct SputteringConfig;
        struct SputteringState;
        class IceLayerModel;
        struct IceLayerState;
        struct IceLayerConfig;
        class IceCrystallizationModel;
        struct CrystallizationConfig;
        class MultiTimescaleEvolution;
        struct MultiTimescaleConfig;
        class CompositionAlbedoMapper;
        struct CompositionAlbedoConfig;

        /**
         * @brief Parameters of --ice-fraction-from-albedo=hapke-intimate.
         *
         * The per-face Bond albedo map is inverted for the exposed ice area
         * fraction with a two-endmember intimate Hapke mixture (hapke_mixing.h).
         * The map is the one the thermal run used, and a FITS map flags faces
         * whose baked value mixed in fill pixels.
         */
        struct HapkeIceFractionConfig {
            double ice_albedo = 0.80;        ///< Bond albedo of the ice endmember
            /// Bond albedo of the non-ice endmember. A negative value means: the
            /// area-weighted nonice_percentile of the map over non-fill faces.
            double nonice_albedo = -1.0;
            double nonice_percentile = 10.0; ///< Percentile for the derived non-ice albedo, in (0, 100)
            double g_ice = 0.0;              ///< Asymmetry parameter of the ice endmember
            double g_nonice = 0.0;           ///< Asymmetry parameter of the non-ice endmember
            double grain_ratio = 10.0;       ///< Grain-size ratio r = D_ice / D_nonice
            std::string albedo_map_path;     // per-face .bin (uint64 count, then float64 values)
            std::string fill_fits_path;      // "" = Europa-0.5deg-BondAlbedo.fits beside the .bin, "none" = skip
            // true (default): a fill face whose map value is a finite albedo in
            // [0, 1] is inverted from that value, the one the thermal run used, so
            // its composition and temperature agree (clamped at f = 0 or 1 outside
            // the endmember range). Fill faces with no usable value get
            // fill_exposed_ice_fraction. false (--fill-ice-fraction=uniform): every
            // fill face gets fill_exposed_ice_fraction, which then disagrees with
            // the albedo of its thermal temperatures.
            bool fill_from_map_value = true;
            double fill_exposed_ice_fraction = 0.95;  ///< Exposed ice area fraction for fill faces, [0, 1]
        };

        /**
         * @brief Face centers and areas in SI units from a mesh in any length unit.
         *
         * One scale s = R_Europa / (mean vertex radius) converts the mesh's
         * length unit to meters (s = 1000 for a mesh in km), and areas scale by
         * s^2. Face centers are projected onto the sphere of radius R_Europa.
         * A mesh without vertices gets equal areas 4 pi R_Europa^2 / N. The total
         * area must lie within a relative 1e-2 of 4 pi R_Europa^2. This catches
         * unit errors (factors such as 1e6) and meshes that are not a closed
         * global sphere. Flat-faceted icospheres fall short of the sphere's area
         * (level 3 by 4.8e-3, level 4 by 1.2e-3), so levels 3 and finer pass.
         *
         * @param mesh     Mesh with vertices or face centers
         * @param centers  Face centers on the sphere [m], output
         * @param areas    Face areas [m^2], output
         * @param normals  Unnormalized face normals (edge cross products) in the
         *                 mesh's unit, output, or nullptr
         * @param error    Reason for a failure, output
         * @return false if the geometry is unusable.
         */
        bool computeExosphereFaceGeometry(const Mesh& mesh,
                                          std::vector<std::array<double,3>>& centers,
                                          std::vector<double>& areas,
                                          std::vector<std::array<double,3>>* normals,
                                          std::string& error);

        /**
         * @brief Drives the exosphere and ice model with PTM3D surface temperatures.
         *
         * The mesh is the one the thermal run used, and the temperatures are its
         * per-face output frames. Two drivers use them. runSimulation() steps the
         * exosphere model through the loaded frames one at a time.
         * runMultiTimescaleSimulation() averages emission, sputtering and escape
         * over one diurnal cycle, transports the averaged emission once, and
         * advances the ice layer in epochs of many cycles, with super-steps
         * between flux refreshes. Optional parts: sputtering, the ice layer, ice
         * crystallization, the lag barrier and the albedo-composition coupling.
         */
        class PTMExosphereIntegration {
        private:
            std::shared_ptr<Mesh> mesh_;
            std::string output_dir_;

            // Face geometry in SI units (computeExosphereFaceGeometry)
            std::vector<double> face_areas_;                     // [m^2]
            std::vector<std::array<double, 3>> face_centers_;    // on the sphere of radius R_Europa [m]
            std::vector<std::array<double, 3>> face_normals_;    // unnormalized, mesh units

            // Surface temperatures of the thermal run [K], indexed [face][frame]
            std::vector<std::vector<double>> surface_temperatures_;
            std::vector<double> time_points_;   // Not used
            int num_timesteps_;   // Not used (set to 0 in loadMesh)
            int num_faces_;

            // Not used
            const double g_europa_ = 1.314;  // m/s^2
            const double dt_default_ = 3600.0;  // 1 hour timestep

            // Not filled anywhere. The per-face getters below read them.
            std::vector<double> surface_ice_mass_;     // kg per face
            std::vector<double> emission_rates_;       // kg/s per face
            std::vector<double> deposition_rates_;     // kg/s per face
            std::vector<double> net_flux_rates_;       // kg/s per face (deposition - emission)

            // Not used (the transport is computed by ExosphereModel)
            Eigen::SparseMatrix<double> transport_matrix_;
            bool matrix_built_;

            /// Global mass rates of the per-timestep driver (analyzeMassBalance).
            struct MassBalance {
                double total_sublimation_rate;   // kg/s
                double total_deposition_rate;    // kg/s
                double total_escape_rate;        // kg/s, not set
                double net_loss_rate;            // kg/s, set to the escape rate

                double polar_deposition_rate = 0.0;   // kg/s, sum of net gains of the faces at |lat| > 70 deg with a net gain
                double equatorial_loss_rate = 0.0;    // kg/s, sum of net losses of the faces at |lat| < 30 deg with a net loss

                // Not set
                double polar_deposition_fraction = 0.0;
                double equatorial_loss_fraction = 0.0;

                std::vector<double> latitude_distribution;
                std::vector<double> longitude_distribution;
            };

            MassBalance mass_balance_;

            std::unique_ptr<ExosphereModel> exosphere_model_;

            // Sputtering model (optional)
            std::unique_ptr<SputteringModel> sputtering_model_;
            std::unique_ptr<SputteringState> sputtering_state_;
            bool sputtering_enabled_ = false;

            // True when sputtering is on with the mass-conserving accounting (not
            // --sputter-legacy-escape-only). Used by the multiscale driver only.
            bool sputterTransportActive() const;
            // Print the global sputter mass audit of the current multiscale fluxes.
            // Throws if the audit does not close to 1e-6. No-op without sputtering.
            void reportSputterAudit(const char* when) const;

            // Ice layer: non-ice concentration in the thermally active layer (optional)
            std::unique_ptr<IceLayerModel> ice_layer_model_;
            std::unique_ptr<IceLayerState> ice_layer_state_;
            bool ice_layer_enabled_ = false;

            // Amorphous to crystalline ice transition (optional)
            std::unique_ptr<IceCrystallizationModel> crystallization_model_;
            bool crystallization_enabled_ = false;

            // Multi-timescale evolution (optional)
            std::unique_ptr<MultiTimescaleEvolution> multiscale_evolution_;
            bool multiscale_enabled_ = false;   // set, not read

            // True during runMultiTimescaleSimulation(): exports write diurnal
            // mean, min and max temperatures and the averaged fluxes
            bool multiscale_export_mode_ = false;

            // Albedo-composition coupling (optional)
            bool albedo_coupling_enabled_ = false;
            std::unique_ptr<CompositionAlbedoMapper> albedo_mapper_;
            std::vector<double> current_face_albedos_;    // per-face composition albedo
            std::vector<double> previous_face_albedos_;   // previous pass (per-pass diagnostic only)
            double initial_albedo_ = 0.5;                 // uniform fallback for getFaceAlbedo()

            // Albedo the thermal run used, per face (--thermal-albedo / --thermal-albedo-map,
            // or the hapke-intimate --ice-fraction-albedo-map). Required by enableAlbedoCoupling.
            std::vector<double> thermal_face_albedos_;
            std::string thermal_albedo_source_;
            // Per-face albedo the current surface_temperatures_ correspond to. Seeded from
            // thermal_face_albedos_ and moved to the composition albedo on each refresh.
            AlbedoRefreshTracker albedo_refresh_;
            // hapke-intimate faces the forward model cannot reproduce at t = 0 (fill and
            // clamped classes), anchored at their t = 0 composition albedo instead.
            size_t albedo_anchored_faces_ = 0;
            // Final-state sublimation split into map-fill faces and the rest. A face
            // with no map value is reported separately, with its count and area.
            std::string fill_contribution_report_;

            // Per-face non-ice albedo endmembers from a spatial map
            std::vector<double> nonice_albedo_map_;

            // Per-face albedo map the composition was initialized from
            std::vector<double> initial_face_albedos_;

            // hapke-intimate mode: availability is the exposed ice area fraction.
            bool exposed_area_mode_ = false;
            // Per-face initialization class: 0 = inverted, 1 = fill,
            // 2 = clamped at f = 0, 3 = clamped at f = 1.
            std::vector<double> ice_fraction_init_class_;
            // Unscaled (pure-ice potential) diurnal fluxes, the cache base [kg m^-2 s^-1]
            std::vector<double> unscaled_sublimation_;
            std::vector<double> unscaled_sputtering_;

            // --albedo-response diurnal (diurnal_albedo_response.h): the t = 0 thermal
            // curves and per-face, per-frame log sensitivities, face-major (face x frame).
            // At every refresh a face's T(t) is recomputed from T0 against the albedo T0
            // corresponds to, so nothing accumulates across refreshes.
            bool diurnal_albedo_response_ = false;
            std::vector<float> diurnal_T0_, diurnal_g1_, diurnal_g2_;
            std::vector<double> diurnal_reference_albedo_;
            // The law T = T_a exp(x (g1 + x g2 / 2)), x = ln(r / r_a), is an expansion
            // about an anchor (r_a, T_a(t), g1, g2), initially the thermal run itself
            // (r_a = 1, T_a = T0). r is the absorbed-solar ratio (1 - A) / (1 - A_ref).
            // When |ln(r / r_a)| exceeds the trust radius the face is re-anchored by a
            // periodic solve at r (solveDiurnalAnchor), which needs Fs and Qir.
            std::vector<float> diurnal_Fs_, diurnal_Qir_, diurnal_Ta_;
            std::vector<double> diurnal_ra_;
            std::vector<double> diurnal_fail_ratio_;   // ratio of the last failed re-anchor (0 = none)
            long long diurnal_reanchor_failures_reported_ = 0;
            ThermalColumn diurnal_column_;
            DiurnalResponseOptions diurnal_options_;
            double diurnal_trust_ = 0.35;
            long long diurnal_reanchors_ = 0, diurnal_reanchor_failures_ = 0;
            std::vector<char> diurnal_reanchored_;     // face ever re-anchored
            double diurnal_max_abs_log_r_ = 0.0, diurnal_reanchor_seconds_ = 0.0;
            bool diurnal_reanchor_warned_ = false;
            std::vector<char> diurnal_fallback_;       // 1 = no response: 1/4-power law from T0
            std::string diurnal_response_report_;      // evolution_summary lines
            double diurnal_apply_seconds_ = 0.0;
            long long albedo_refreshes_fired_ = 0;

            // Re-anchor face f at the absorbed-solar ratio `ratio`. Thread-safe, called
            // from the parallel refresh loop. On failure the old anchor is kept and counted.
            void reanchorDiurnalFace(size_t f, double ratio);

            // Recompute the composition albedos. Returns the largest change since the last call.
            double updateAlbedoFromComposition();
            bool updateTemperaturesForAlbedoChange();  // true if a refresh fired

            // Declared, not defined, and not called
            void calculateFaceProperties();
            double calculateGreatCircleDistance(int face_i, int face_j);
            double calculateBallisticProbability(double distance, double temperature);
            double calculateEscapeFraction(double temperature);
            void buildTransportMatrix(double avg_temperature);

            bool show_progress_ = true;

            // Convergence thresholds (command line, applied to MultiTimescaleConfig)
            double convergence_threshold_ = -1.0;       // <0 means use default
            double flux_convergence_threshold_ = -1.0;   // <0 means use default
            bool superstep_consistent_deposition_ = true;  // see setSuperstepConsistentDeposition()
            bool albedo_step_limit_ = true;                 // see setAlbedoStepLimit()
            double albedo_limit_seconds_ = 0.0;             // wall time spent in the step limiter [s]
            double max_refresh_deviation_ = 0.0;            // max |A - A_ref| when a refresh fired

            /// Face-local refresh: transport sums of the source field the cached
            /// deposition represents. raw and cal are the uncorrected transport
            /// and calibration sums per receiver, src the emission [kg s^-1] and
            /// temp the kernel temperature [K] per source.
            struct TransportCache {
                std::vector<double> raw, cal, src, temp;
                bool valid = false;
            };
            TransportCache sub_cache_, sput_cache_;
            bool local_refresh_ = true;
            double local_refresh_tol_ = 1e-2;
            double local_refresh_fraction_ = 0.0;   // rescale faces past this x threshold (0 = all that moved)
            bool last_refresh_local_ = false;
            long long local_refresh_count_ = 0, local_sources_sub_ = 0, local_sources_sput_ = 0;
            // Face-local refresh is used only with the step-consistent deposition, no
            // spatial smoothing, and sputtering off or mass-conserving.
            bool localRefreshEnabled() const;
            // Update the cached transport sums for the sources whose emission or
            // temperature moved, then finalize the deposition [kg s^-1 per receiver].
            void localTransportUpdate(TransportCache& cache, const std::vector<double>& T_new,
                                      const std::vector<double>& e_new, bool apply_jeans,
                                      bool private_index, bool temperature_dependent, std::vector<double>& deposition,
                                      long long& sources_updated,
                                      const FixedKernelTransportOperator* op = nullptr);
            // True (default): the sputtered-H2O transport reuses one operator at the
            // fixed launch temperature. False: the kernel is recomputed at every refresh.
            bool sputter_operator_cache_ = true;
            double sputter_operator_seconds_ = 0.0;  // applying it (build excluded)
            double sputter_transport_seconds_ = 0.0; // sputtered-H2O transport, either path
            // Rescale the super-step source totals to the source field the cached
            // deposition represents, after a face-local refresh.
            void applyRepresentedSourceTotals();
            int max_superstep_epochs_ = 0;                  // 0 = no cap
            double garden_subcycle_kappa_ = 0.1;            // garden-step subcycling (0 = off)
            int garden_subcycle_cap_ = 1024;                // maximum substeps per face-step

            // Lag-layer diffusion barrier of the multiscale driver (LagBarrierConfig, ice_layer_model.h)
            LagBarrierConfig lag_cfg_;
            long long lag_source_refreshes_ = 0;           // transport refreshes forced by the emission pattern
            bool lag_warned_thickness_ = false;
            std::vector<char> lag_top_decile_;             // top 10% of area by t = 0 diurnal-mean temperature
            void enableLagBarrierState();                  // freeze x_n, verify the t = 0 invariance
            // Composition albedo per face, with the lag darkening when lag_d is given.
            void computeCompositionAlbedos(const std::vector<double>& nonice,
                                           const std::vector<double>* lag_d,
                                           std::vector<double>& out) const;
            // Append one row to lag/lag_timeseries.csv (header = start a new file).
            void writeLagTimeseriesRow(int epoch, double t_seconds, bool header);

            // Diurnal accumulation stride: every Nth frame enters the diurnal
            // averages, with equal weight (1 = all frames).
            int diurnal_accumulation_stride_ = 1;

        public:
            /**
             * @brief Create the output directory and set unbuffered stdout and stderr.
             * @param output_dir Directory for exosphere output files
             */
            PTMExosphereIntegration(const std::string& output_dir = "./exosphere_output");

            ~PTMExosphereIntegration();

            /**
             * @brief Use a mesh already in memory (the mesh of the thermal run).
             *
             * Computes the SI face geometry with computeExosphereFaceGeometry() and
             * creates the exosphere model. A null or empty mesh is reported and
             * ignored.
             *
             * @param mesh Mesh in any length unit
             * @throws std::runtime_error if the face geometry is unusable
             */
            void setMesh(const std::shared_ptr<Mesh>& mesh);

            /**
             * @brief Load the mesh from a file, or build the default icosphere.
             *
             * An empty path gives the level-4 icosphere. A named file that does not
             * load is an error, with no fallback to the icosphere.
             *
             * @param mesh_file Mesh file read by MeshUtils, or "" for the icosphere
             * @return false if the file is missing or unreadable or the geometry is unusable.
             */
            bool loadMesh(const std::string& mesh_file);

            /**
             * @brief Read surface temperature frames written by PTM3D.
             *
             * Frame t is temperature_dir/temperature/temperature_<t>.bin with an
             * index of six or more digits, or four in older runs (resolveFrameFile). Each file
             * holds a uint32 face count followed by float32 temperatures [K].
             *
             * @param temperature_dir Output directory of the thermal run
             * @param num_timesteps   Number of frames to read, from frame 0
             * @return false if a frame is missing or its face count differs from the mesh.
             */
            bool loadTemperatureData(const std::string& temperature_dir, int num_timesteps);

            /// Declared, not defined, and not called.
            bool loadTemperatureDataVTK(const std::string& vtk_dir, int num_timesteps);

            /**
             * @brief Advance the exosphere and the optional models by one frame.
             *
             * Emission and transport come from ExosphereModel at the frame's
             * temperatures. Then, when enabled, the ice layer takes the sublimation
             * and deposition, sputtering removes mass, and crystallinity and the
             * radiation dose advance.
             *
             * @param timestep_idx Frame index
             * @param dt_seconds   Step length [s]
             */
            void simulateTimestep(int timestep_idx, double dt_seconds = 3600.0);

            /**
             * @brief Step through every loaded frame (the per-timestep driver).
             *
             * Frame t is at time t dt_seconds. The last frame, and every frame when
             * export_all_steps is set, is exported. The mass balance is updated
             * every tenth frame, and the final analysis is written at the end.
             *
             * @param dt_seconds       Step length [s]
             * @param export_all_steps Export every frame and write time_steps.txt
             */
            void runSimulation(double dt_seconds = 3600.0, bool export_all_steps = false);

            /**
             * @brief Global sublimation, deposition and escape rates [kg s^-1].
             *
             * Also the summed net gain of the faces at |lat| > 70 deg that gain mass, and
             * the summed net loss of the faces at |lat| < 30 deg that lose mass (faces of
             * the other sign are left out).
             *
             * @param timestep_idx Not used
             */
            void analyzeMassBalance(int timestep_idx);

            /// Write the exosphere state as exosphere_t<NNN>.csv in the output directory.
            void exportTimestep(int timestep_idx);

            /**
             * @brief Write mass_balance_analysis.txt from the last analyzeMassBalance().
             *
             * Includes sublimation - (deposition + escape) and the time for the
             * escape rate to remove a 1 m global ice layer at 917 kg m^-3.
             */
            void exportFinalAnalysis();

            /**
             * @brief Write a sampled illustration of transport, not the model's transport.
             *
             * Every 100th face pair within 0.5 R_Europa gets exp(-d / (0.1 R_Europa)),
             * written where it exceeds 0.01. Not called by the program.
             *
             * @param filename Output CSV file
             */
            void exportTransportMatrix(const std::string& filename);

            /**
             * @brief Write per-face fields of one frame or snapshot as binary files.
             *
             * Each field goes to <output_dir>/<name>/<name>_<NNNN>.bin as a uint32
             * count followed by float32 values, the format of ptm_thermal_sim,
             * for src/python/vtk_converter_exosphere.py. Field names carry their
             * units. In the multiscale driver the temperatures are the diurnal
             * mean, minimum and maximum.
             *
             * @param timestep_idx Frame index, or the snapshot label in epochs
             * @param time_value   Time of the state [s]
             */
            void exportTimestepVTU(int timestep_idx, double time_value);

            /// Write mesh.ply (binary, vertices in mesh units, face latitude and longitude [deg]).
            void exportMeshPLY();

            /**
             * @brief Write time_steps.txt and metadata.txt for the VTK converter.
             *
             * No PVD file is written.
             *
             * @param num_timesteps Number of exported states
             * @param time_values   Time of each state [s]
             */
            void createPVDFile(int num_timesteps, const std::vector<double>& time_values);

            /**
             * @brief Append one row of global atmospheric values to atmosphere/atmospheric_mass.csv.
             *
             * The H2O column mass of an isothermal hydrostatic column is
             * rho_v H = p / g, with rho_v = p M / (R T) and H = k T / (m g),
             * area-weighted over the faces. The O2 and H2 pressures are fixed
             * multiples of the H2O pressure, not a radiolysis model.
             *
             * @param timestep_idx Frame index or snapshot label
             * @param time_value   Time of the state [s]
             */
            void exportAtmosphericMass(int timestep_idx, double time_value);

            /**
             * @brief Emission rate of a face [kg s^-1].
             * @param face_idx Face index
             * @return Emission rate [kg s^-1], 0 for face_idx >= num_faces_.
             * @note Not called by the program. emission_rates_ is never filled, so
             *       any face_idx < num_faces_ reads past the end of an empty vector.
             *       The same holds for the three getters below.
             */
            double getEmissionRate(int face_idx) const {
                return (face_idx < num_faces_) ? emission_rates_[face_idx] : 0.0;
            }

            /// Deposition rate of a face [kg s^-1]. See getEmissionRate().
            double getDepositionRate(int face_idx) const {
                return (face_idx < num_faces_) ? deposition_rates_[face_idx] : 0.0;
            }

            /// Net mass rate of a face [kg s^-1], positive for a gain. See getEmissionRate().
            double getNetFlux(int face_idx) const {
                return (face_idx < num_faces_) ? net_flux_rates_[face_idx] : 0.0;
            }

            /// Surface ice mass of a face [kg]. See getEmissionRate().
            double getSurfaceIceMass(int face_idx) const {
                return (face_idx < num_faces_) ? surface_ice_mass_[face_idx] : 0.0;
            }

            /// Global rates from the last analyzeMassBalance().
            const MassBalance& getMassBalance() const { return mass_balance_; }

            /// Show or hide the progress lines on stderr.
            void setShowProgress(bool enabled) { show_progress_ = enabled; }

            // =========================================================
            // Sputtering Model Interface
            // =========================================================

            /**
             * @brief Enable sputtering with default parameters except two.
             * @param rate_scale          Multiplier on the sputtering rate (1 = nominal)
             * @param hemisphere_contrast Trailing to leading ion flux ratio
             */
            void enableSputtering(double rate_scale = 1.0, double hemisphere_contrast = 3.0);

            /**
             * @brief Enable sputtering with a full configuration.
             *
             * Reads the optional per-face ion and O2 maps (uint64 count, then
             * float64 values) and sets up the spatial distribution. Sputtering
             * stays off, with a message, if that setup fails.
             *
             * @param config Mass accounting, species split, escape fractions, launch temperature
             * @throws std::invalid_argument on an invalid configuration or map
             */
            void enableSputtering(const SputteringConfig& config);

            /// Turn sputtering off (sublimation only).
            void disableSputtering();

            bool isSputteringEnabled() const { return sputtering_enabled_; }

            /// Multiplier on the sputtering rate (1 = nominal). No-op before enableSputtering().
            void setSputteringRateScale(double scale);

            /// Total sputtered mass that escaped [kg].
            double getSputteringEscapedMass() const;

            /// Escaping share of the sputtered mass flux of a face, all products [kg m^-2 s^-1], 0 when off.
            double getSputteringFlux(int face_idx) const;

            // =========================================================
            // Ice Layer Model Interface
            // =========================================================

            /**
             * @brief Enable the ice layer: non-ice concentration in the thermally active layer.
             *
             * The layer is the default thermal skin depth deep
             * (layer_constants::DEFAULT_THERMAL_SKIN_DEPTH, 5 cm) with a uniform
             * initial concentration. The ice masses are copied to the exosphere state.
             *
             * @param initial_nonice_concentration Initial non-ice volume fraction, clamped to [0, 1]
             */
            void enableIceLayerModel(double initial_nonice_concentration = 0.01);

            /**
             * @brief Enable the amorphous to crystalline ice transition.
             *
             * Avrami kinetics after Mitchell et al. (2017) and an ion dose rate
             * after Nordheim et al. (2022) (see ice_crystallization_model.h).
             * Porosity and dose rate are set per face from latitude and east
             * longitude [deg]. Needs enableIceLayerModel() first.
             *
             * @param config Crystallization model configuration
             */
            void enableCrystallizationModel(const CrystallizationConfig& config);

            /// Turn the ice layer off. The model and its state are kept.
            void disableIceLayerModel();

            bool isIceLayerEnabled() const { return ice_layer_enabled_; }

            bool isCrystallizationEnabled() const { return crystallization_enabled_; }

            /// Non-ice volume fraction of a face (0 = pure ice, 1 = no ice), 0 without the ice layer.
            double getNoniceConcentration(int face_idx) const;

            /// Ice mass per unit area of a face [kg m^-2], 0 without the ice layer.
            double getIceMass(int face_idx) const;

            /// Factor on the pure-ice sublimation of a face, in [0, 1], 1 without the ice layer.
            double getIceAvailabilityFactor(int face_idx) const;

            /// Cumulative ice sublimated from a face [kg m^-2].
            double getCumulativeSublimated(int face_idx) const;

            /// Cumulative ice sputtered from a face [kg m^-2].
            double getCumulativeSputtered(int face_idx) const;

            /// Cumulative ice deposited on a face [kg m^-2].
            double getCumulativeDeposited(int face_idx) const;

            // =========================================================
            // Albedo-Composition Coupling Interface
            // =========================================================

            /**
             * @brief Enable the albedo-composition coupling.
             *
             * The non-ice concentration c of the ice layer sets the Bond albedo of
             * each face, A = A_ice (1 - c) + A_nonice c, or the Hapke forward model
             * in hapke-intimate mode, darkened toward the non-ice endmember by a lag
             * when the lag barrier is on. When the albedo of some face has moved by more
             * than albedo_update_threshold from the albedo its temperatures
             * correspond to, the temperatures are rescaled. The default law is the
             * radiative-equilibrium ratio T_new = T_ref ((1 - A_new) / (1 - A_ref))^(1/4),
             * and prepareDiurnalAlbedoResponse() replaces it by the diurnal response.
             * The coupling closes a loop in which sublimation raises c, which lowers
             * A, which raises T and the sublimation rate. Temperatures are refreshed
             * only by the multiscale driver.
             *
             * The reference is the thermal-run albedo (setThermalAlbedoUniform() or
             * loadThermalAlbedoMap(), required), except for hapke-intimate fill and
             * clamped faces, which are referenced to their t = 0 composition albedo.
             * Needs enableIceLayerModel() first.
             *
             * @param config Endmembers, mixing model and refresh threshold
             * @return false if a prerequisite is missing or a non-anchored face has a
             *         thermal-run albedo outside [0, 1).
             */
            bool enableAlbedoCoupling(const CompositionAlbedoConfig& config);

            /**
             * @brief Declare one Bond albedo the thermal run used on every face.
             *
             * This, or loadThermalAlbedoMap(), must precede enableAlbedoCoupling():
             * it is the albedo the loaded temperatures correspond to.
             *
             * @param albedo Bond albedo, finite and in [0, 1)
             * @param source Description for the log and the summary
             * @return false if no mesh is loaded or the value is out of range.
             */
            bool setThermalAlbedoUniform(double albedo, const std::string& source);

            /**
             * @brief Use the per-face diurnal response for temperature refreshes (--albedo-response diurnal).
             *
             * Replaces the uniform 1/4-power rescale by the response of each face's
             * diurnal curve to its absorbed-solar ratio (diurnal_albedo_response.h).
             * The response is computed once here from the loaded temperatures, the
             * thermal run's illumination/ and primary_ir/ frames under thermal_dir,
             * the thermal-run albedo, and the depth column of the thermal model.
             * Call after enableAlbedoCoupling() and before any refresh.
             *
             * @param column      Depth column of the thermal model for the body
             * @param thermal_dir Output directory of the thermal run
             * @param options     Response options
             * @return false, with a message, if the frames are missing, the frames do
             *         not span one forcing period at uniform spacing, or the column
             *         does not reproduce the thermal run's surface energy balance
             *         (median residual above 0.015 of the flux scale).
             */
            bool prepareDiurnalAlbedoResponse(const ThermalColumn& column, const std::string& thermal_dir,
                                              const DiurnalResponseOptions& options);
            bool diurnalAlbedoResponseActive() const { return diurnal_albedo_response_; }
            /// Trust radius of the diurnal law in |ln(r / r_a)| (0 = never re-anchor).
            void setDiurnalTrustRadius(double t) { diurnal_trust_ = t; }
            /// Garden-step subcycling kappa (0 = off) and the substep cap.
            void setGardenSubcycle(double kappa, int cap) { garden_subcycle_kappa_ = kappa; garden_subcycle_cap_ = cap; }
            /**
             * @brief Declare the per-face Bond albedo the thermal run used.
             *
             * The file holds a uint64 face count, then one float64 per face. Values
             * outside [0, 1) are accepted here and checked in enableAlbedoCoupling(),
             * where only anchored hapke-intimate faces may hold them.
             *
             * @param path Per-face albedo file
             * @return false if the file cannot be read or its count differs from the mesh.
             */
            bool loadThermalAlbedoMap(const std::string& path);
            const std::vector<double>& getThermalFaceAlbedos() const { return thermal_face_albedos_; }
            /// Per-face albedo the current temperature array corresponds to.
            const std::vector<double>& getAlbedoAtLastRefresh() const { return albedo_refresh_.baseline(); }
            /// hapke-intimate init class per face: 0 inverted, 1 fill, 2 clamped f = 0, 3 clamped f = 1.
            const std::vector<double>& getIceFractionInitClass() const { return ice_fraction_init_class_; }

            /// Turn the coupling off. The albedo state is kept.
            void disableAlbedoCoupling();

            bool isAlbedoCouplingEnabled() const { return albedo_coupling_enabled_; }

            /**
             * @brief Bond albedo of a face.
             *
             * The composition albedo when the coupling is on, else the albedo map the
             * composition was initialized from, else the uniform fallback.
             *
             * @param face_idx Face index
             * @return Bond albedo.
             */
            double getFaceAlbedo(int face_idx) const;

            /**
             * @brief Uniform fallback albedo for getFaceAlbedo() and the summary.
             *
             * Not used for the temperature rescale, which takes the thermal-run
             * albedo from setThermalAlbedoUniform() or loadThermalAlbedoMap().
             *
             * @param albedo Bond albedo
             */
            void setInitialAlbedo(double albedo) { initial_albedo_ = albedo; }

            /**
             * @brief Load per-face non-ice albedo endmembers from a Europa albedo map.
             *
             * With the map, the linear mixing law is per face,
             * A(c) = A_ice (1 - c) + A_map c, in place of the uniform albedo_nonice.
             *
             * @param map_path Albedo map file (FITS or binary)
             * @param maps_dir Directory searched for a Europa map when map_path is empty
             */
            void loadNoniceAlbedoMap(const std::string& map_path,
                                     const std::string& maps_dir = "");

            /**
             * @brief Initialize the non-ice concentration from the loaded albedo map.
             *
             * The map albedo at percentile_low maps to c = 1, the albedo at
             * percentile_high to c = 0, and c is linear in A between them, clamped
             * to [0, 1]. Needs loadNoniceAlbedoMap() and enableIceLayerModel() first.
             *
             * @param percentile_low  Percentile mapped to c = 1 [%]
             * @param percentile_high Percentile mapped to c = 0 [%]
             */
            void initializeConcentrationsFromAlbedoMap(double percentile_low,
                                                       double percentile_high);

            /**
             * @brief Initialize the ice layer from the albedo map with the intimate Hapke mixture.
             *
             * For --ice-fraction-from-albedo=hapke-intimate. The per-face Bond albedo
             * is inverted for the exposed ice area fraction f, converted to the ice
             * volume fraction phi = f r / (f r + 1 - f) with r = D_ice / D_nonice,
             * and the ice layer is seeded with c = 1 - phi and switched to
             * exposed-area availability. Fill faces are seeded as set by
             * cfg.fill_from_map_value. albedo_config receives the matching Hapke
             * forward model, and the forward model must reproduce the map to 1e-6 on
             * every inverted face. Needs enableIceLayerModel() first.
             *
             * @param cfg           Endmembers, maps and fill handling
             * @param albedo_config Albedo configuration, set to the Hapke forward model
             * @return false, with a message on stderr, on any failure.
             */
            bool initializeConcentrationsFromHapkeIntimate(const HapkeIceFractionConfig& cfg,
                                                           CompositionAlbedoConfig& albedo_config);

            // =========================================================
            // Multi-Timescale Evolution Interface
            // =========================================================

            /// Convergence threshold: largest concentration change per epoch (< 0 = default).
            void setConvergenceThreshold(double threshold) { convergence_threshold_ = threshold; }

            /// Convergence threshold on the flux imbalance fraction, in [0, 1] (< 0 = default).
            void setFluxConvergenceThreshold(double threshold) { flux_convergence_threshold_ = threshold; }

            /**
             * @brief Super-step deposition mode.
             *
             * True (default): deposition over a super-step is consistent with that
             * step's emission. False: deposition is held at its start-of-step value,
             * which does not conserve mass. Needed to reproduce older products.
             *
             * @param on True for the step-consistent deposition
             */
            void setSuperstepConsistentDeposition(bool on) { superstep_consistent_deposition_ = on; }

            /**
             * @brief Lag-layer diffusion barrier of the multiscale evolution.
             *
             * On when cfg.enabled, the command-line default. Applied at the start of
             * runMultiTimescaleSimulation().
             *
             * @param cfg Barrier configuration (LagBarrierConfig, ice_layer_model.h)
             */
            void setLagBarrier(const LagBarrierConfig& cfg) { lag_cfg_ = cfg; }
            const LagBarrierConfig& getLagBarrier() const { return lag_cfg_; }

            /// Upper bound on one multiscale super-step in epochs (0 = none), for step refinement checks.
            void setMaxSuperstepEpochs(int n) { max_superstep_epochs_ = std::max(0, n); }

            /**
             * @brief Albedo step limit.
             *
             * True (default): a super-step ends before any face's predicted albedo
             * moves past the refresh threshold. False: super-steps ignore the albedo
             * change, so the temperature refresh can lag by a whole step.
             *
             * @param on True to end super-steps at the albedo threshold
             */
            void setAlbedoStepLimit(bool on) { albedo_step_limit_ = on; }

            /**
             * @brief Cached sputter transport operator.
             *
             * True (default): the sputtered-H2O transport operator is built once and
             * reused. False: the kernel is recomputed at every refresh.
             *
             * @param on True to build the operator once and reuse it
             */
            void setSputterOperatorCache(bool on) { sputter_operator_cache_ = on; }

            /**
             * @brief Face-local albedo refresh.
             *
             * When on (default), a refresh after the first full diurnal computation
             * updates the transport only for sources whose emission or temperature
             * moved by more than tol of the totals (tol = 0 updates every changed
             * source). Off: the full recompute. Temperature rescaling then skips
             * faces whose albedo moved by fraction x threshold or less.
             *
             * @param on       Use the face-local refresh
             * @param tol      Relative tolerance, >= 0
             * @param fraction Fraction of the refresh threshold, in [0, 1] (0 = every face that moved)
             */
            void setLocalAlbedoRefresh(bool on, double tol, double fraction = 0.0) {
                local_refresh_ = on;
                local_refresh_tol_ = std::max(0.0, tol);
                local_refresh_fraction_ = std::clamp(fraction, 0.0, 1.0);
            }

            /// Use every Nth frame in the diurnal averages (1 = all frames).
            void setDiurnalStride(int stride) { diurnal_accumulation_stride_ = std::max(1, stride); }

            /**
             * @brief Evolve the ice layer over many diurnal cycles by operator splitting.
             *
             * The loaded frames are one diurnal cycle (Europa's period over the
             * number of frames is the step). Fluxes are averaged over the cycle and
             * the averaged emission is transported once. The ice layer then advances
             * by epochs of cycles_per_epoch cycles with those fluxes, scaled by the
             * current ice availability, and by super-steps of several epochs whose
             * length is bounded by the predicted depletion events, the albedo step
             * limit and the next snapshot. The fluxes are recomputed when the cache
             * is invalid, an albedo refresh fires, or (with the lag barrier) the
             * emission pattern has drifted. Snapshot L is the state after L epochs,
             * at t = L x epoch length, and the final state is always written.
             *
             * @param num_epochs              Number of epochs
             * @param cycles_per_epoch        Diurnal cycles per epoch (100 cycles = 0.97 yr)
             * @param export_interval         Snapshot every N epochs (0 = final only). The
             *                                default 100 with num_epochs <= 200 becomes
             *                                max(1, num_epochs / 10).
             * @param analytical_acceleration Must be true (no other mode is implemented)
             * @param cache_refresh_interval  Must be 0 (no other mode is implemented)
             * @throws std::invalid_argument for the unimplemented modes, or the lag
             *         barrier without the step-consistent deposition
             */
            void runMultiTimescaleSimulation(int num_epochs,
                                              int cycles_per_epoch = 100,
                                              int export_interval = 100,
                                              bool analytical_acceleration = true,
                                              int cache_refresh_interval = 0);

            /**
             * @brief Average fluxes over the loaded diurnal cycle and transport the averaged emission.
             *
             * Emission, sputtering and escape are accumulated at the pure-ice
             * potential (the ice mass gate lifted), then scaled by the ice
             * availability before the transport. Deposition is the transport of the
             * diurnal-mean emission, with the kernel at each source's
             * emission-weighted temperature, plus the redeposited share of the
             * sputtered H2O. Used by runMultiTimescaleSimulation().
             *
             * @param dt_seconds Not used
             * @return false if the multiscale controller does not exist.
             */
            bool computeDiurnalAverages(double dt_seconds);

            /**
             * @brief Advance the ice layer over one step with the cached fluxes.
             *
             * Advances the non-ice concentration (and the lag, when on) through
             * MultiTimescaleEvolution::evolveEpoch(), then crystallinity with the
             * time-averaged crystallization rate, depositional amorphization and the
             * radiation dose, and updates the ice masses. Used by
             * runMultiTimescaleSimulation() for one epoch and for super-steps.
             *
             * @param epoch_idx      Not used
             * @param epoch_duration Length of the step [s]
             */
            void evolveEpoch(int epoch_idx, double epoch_duration);

            /// Write evolution_summary.txt: parameters, final state, mass balance and audits.
            void exportEvolutionSummary();
        };

    } // namespace exosphere
} // namespace ptm

#endif // PTM_EXOSPHERE_INTEGRATION_H