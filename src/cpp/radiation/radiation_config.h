/**
 * @file radiation_config.h
 * @brief Settings of the radiative exchange module and the face classification.
 *
 * The view factors form a sparse matrix. By default it is built in the engine
 * (ViewFactorCalculator, view_factor.h). A sparse matrix assembled offline by
 * ray tracing can be loaded in its place (PTM_HMATRIX_VF_REPLACE,
 * docs/radiation-exchange.md, section 4.7). The H-matrix approximation
 * (use_hmatrix) and the Monte Carlo builder (use_monte_carlo_vf) are used only
 * when requested, and a run that solves an H-matrix prints a warning that it
 * is not the validated sparse method.
 */
#pragma once

#include <vector>
#include <cmath>

namespace radiation {

// Limits on the near-field quadrature order m. Order m puts m^2 sample points
// on each face, so one pair costs m^4 kernel evaluations.
//
// kMaxNearFieldQuadOrder is the largest order the kernel can hold. It sizes the
// sample buffers on the stack (SubCentroidSamples, about 6 kB each at m = 16,
// two per pair), so it must cover the highest order any caller requests. The
// H-matrix builder raises its order on close pairs up to this value.
//
// kMaxConfigNearFieldQuadOrder is the largest order a configuration may set.
// On the sparse path the order applies to every near pair, and m = 16 would be
// 65,536 kernel evaluations per pair. ptm_thermal_sim stops with an error at
// startup for an order outside 1 to this value.
constexpr int kMaxNearFieldQuadOrder = 16;
constexpr int kMaxConfigNearFieldQuadOrder = 8;
constexpr int kMaxNearFieldQuadPoints = kMaxNearFieldQuadOrder * kMaxNearFieldQuadOrder;

// Cut on the pair cosines, shared by every view-factor kernel in the engine. A
// pair or sample pair with cos_i or cos_j below this value contributes zero but
// stays in the count the quadrature divides by. Dividing by the surviving pairs
// only would bias the estimate high. The sparse and H-matrix builders use the
// same value, so they agree on which pairs exist.
constexpr double kGrazingCosCut = 1e-6;

/// Settings of the radiative exchange module (view factors, radiosity solver,
/// beaming, GPU dispatch). ptm_thermal_sim fills most fields from the radiation
/// section of the configuration file. Fields marked "not read" have no effect.
struct RadiationConfig {
    bool enabled = false;                // radiative exchange on or off

    // Faces that keep the indirect flux of the radiosity solve. The solve
    // computes the flux of every face. This set is applied afterwards as a
    // mask, so it does not change the solve.
    //
    // All (default): every face keeps its flux. The radiosity is one coupled
    // linear solve, so zeroing part of its output removes energy rather than
    // approximating it.
    // Shadow: keep only faces in shadow for at least min_shadow_fraction of the
    // run's illumination series. That series is n_equilibration_steps +
    // n_output_steps long, and a warm-started chunk has no equilibration steps,
    // so the face set depends on how a run is divided into chunks. A short
    // chunk in local daytime can remove most faces from the exchange. For
    // reproducing earlier runs only.
    enum class ExchangeSelection { All, Shadow };
    ExchangeSelection exchange_selection = ExchangeSelection::All;

    // Least fraction of time in shadow for a face to keep its indirect flux.
    // Read only when exchange_selection is Shadow.
    double min_shadow_fraction = 0.3;

    // Sparse view-factor matrix: candidate partners and storage
    double visibility_threshold = 1e-8;  // pair stored if max(F_ij, F_ji) exceeds this
    int max_neighbors = 500;             // most partners kept per face
    double search_radius_factor = 10.0;  // smallest search radius, in units of sqrt(mean face area)

    // Partner selection of the sparse builder. Candidates are ranked by
    // A_j cos_i cos_j / r^2, and the strongest are kept until their sum reaches
    // captured_energy_target times the sum over all front-facing candidates,
    // with at least min_neighbors where that many exist and at most
    // max_neighbors. If false, the max_neighbors candidates with the largest
    // A_j |cos_i| |cos_j| / r^2 are kept.
    bool adaptive_neighbors = true;
    double captured_energy_target = 0.95; // fraction of the ranking sum to keep
    int min_neighbors = 20;              // fewest partners kept per face

    // Drop candidates before ranking when the average normal of either octree
    // leaf points away from the other leaf by more than 120 deg (cosine below
    // -0.5), the same threshold as the H-matrix cluster cull. The test uses leaf
    // averages, not individual faces, so on rough terrain it drops pairs of
    // faces that see each other and leaves shadowed faces too cold. Off by
    // default. The adaptive builder prints a warning once when it is on.
    bool use_cluster_cull = false;

    // Monte Carlo ray-gather view factors (mc_view_factor.cpp) in place of the
    // sparse builder. Each entry carries the sampling noise of the rays cast
    // from its face. The relative error of an entry F is about
    // 1/sqrt(F mc_rays_per_face), about 10% for F = 1e-3 at the default.
    bool use_monte_carlo_vf = false;
    int mc_rays_per_face = 100000;       // rays cast from each face

    // Not read by the view-factor builder, which always chooses between the
    // centroid formula and the near-field quadrature with isNearFieldPair()
    enum class ViewFactorMethod {
        CENTROID,       // centroid formula for every pair
        SUBDIVISION,    // near-field quadrature for every pair
        ADAPTIVE        // choice by face separation
    };
    ViewFactorMethod method = ViewFactorMethod::ADAPTIVE;

    // Near-field quadrature order m. Both faces are sampled at the centroids of
    // m x m equal-area sub-triangles, which gives m^2 points per face and m^4
    // kernel evaluations per pair, and makes A_i F_ij = A_j F_ji an identity of
    // the estimator (nearFieldPairIntegral). Valid range 1 to
    // kMaxConfigNearFieldQuadOrder. A value outside it stops the run at startup.
    // The sparse builder uses m as given. The H-matrix builder uses it as the
    // lowest order and raises it on close pairs to
    // min(max(m, ceil(w d / r)), kMaxNearFieldQuadOrder), with
    // w = nearfield_window_factor, d = sqrt(A_i) + sqrt(A_j) and r the distance
    // between face centers.
    int nearfield_quadrature_order = 3;

    // Near/far switch of both builders (isNearFieldPair()): a pair is near if
    // r < nearfield_window_factor (sqrt(A_i) + sqrt(A_j)), with r the distance
    // between face centers. Near pairs use the quadrature, far pairs the
    // centroid formula. 0 gives the centroid formula for every pair.
    double nearfield_window_factor = 4.0;

    // Radiosity solver
    int max_iterations = 100;            // most iterations per solve
    double convergence_tolerance = 0.01; // relative change that ends the iteration
    bool use_acceleration = true;        // Gauss-Seidel when sparse rows are in host memory, else Jacobi
    // Jacobi iterations between convergence checks on the GPU. Each check is a
    // transfer from device to host, so the GPU checks less often than the CPU,
    // which checks every iteration. 0 lets
    // gpu::opencl::resolveConvergenceCheckInterval() choose from the matrix.
    // A positive value sets it.
    int convergence_check_interval = 0;

    // Separate visible and thermal infrared bands. The visible band scatters and
    // absorbs with the Bond albedo A of each face, the infrared band with
    // reflectance 1 - eps, and the two absorbed fluxes are summed. It needs a
    // per-face albedo (setSolarAlbedo). Without one, enableTwoBand() warns and
    // the solve stays single-band. false gives the single gray band, which
    // equals the two-band result when A = 1 - eps. The environment variable
    // PTM_RAD_TWO_BAND also turns it on. See docs/radiation-exchange.md,
    // section 3.
    bool band_separated = true;

    // Not read by the radiation code
    int max_bounces = 1;
    bool parallel_view_factors = true;
    bool cache_view_factors = true;
    int visibility_batch_size = 1024;

    bool use_gpu = false;                // radiosity solve on the GPU (OpenCL)

    // Several GPUs (only with use_gpu). The solves of different time steps are
    // independent, so a batch of steps is divided among the devices.
    int gpu_devices = 1;                 // 1 = one GPU, > 1 = a pool of devices
    std::vector<int> gpu_device_ids;     // device indices, used in place of gpu_devices if set
    // Time steps per pool dispatch. 0 (auto in YAML) sizes it from free host
    // memory at each sweep (planPoolBatchSize()). A positive value sets it.
    int gpu_batch_size = 0;
    int gpu_inter_batch_pause_ms = 0;    // pause between pool batches [ms], as in the thermal pool

    // H-matrix approximation of the view factors (hierarchical low-rank blocks)
    bool use_hmatrix = false;            // use the H-matrix in place of the sparse matrix
    bool force_hmatrix = false;          // not read by the radiation code
    double hmatrix_tolerance = 1e-2;     // relative truncation tolerance of the SVD for low-rank blocks
    int hmatrix_max_depth = 10;          // deepest level of the cluster tree
    int hmatrix_min_block_size = 64;     // faces in a block below which it is stored as a leaf
    int hmatrix_max_rank = 50;           // largest rank of a low-rank block

    // Adaptive cross approximation (ACA) of low-rank blocks, in place of the SVD
    bool use_aca = true;
    double aca_tolerance = 1e-3;         // relative tolerance that ends the ACA
    int aca_max_rank = 50;               // largest rank of an ACA block

    // Split a large admissible block in two and approximate each half again,
    // rather than set it to zero. The environment variable PTM_HMATRIX_SUBDIVIDE
    // (1 or 0) overrides this.
    bool hmatrix_subdivide_admissible = true;

    // Beamed thermal emission of a rough surface (Smith, 1967, smith_beaming.h).
    // It runs when beaming is true and rms_slope_deg > 0. A configuration file
    // that sets rms_slope_deg > 0 with no beaming key turns it on, and one with
    // beaming true and no positive slope stops at startup
    // (docs/radiation-exchange.md, section 8.2).
    bool beaming = false;                // radiation.beaming
    double rms_slope_deg = 0.0;          // RMS micro-slope w [deg], about 20-37 for lunar regolith
    double beam_vf_threshold = 1e-7;     // smallest renormalized view factor kept as a beam pair

    // Radiance-weighted pruning threshold [W m^-2]. Pruning is applied when a
    // matrix is assembled offline (assemble_vf.py). The simulation does not
    // prune and only records the value. 0 is off. It is a different quantity
    // from visibility_threshold. See docs/radiation-exchange.md, section 11.
    double radiance_prune_eps = 0.0;

    int hmatrix_threads = 0;             // most threads for the H-matrix build, 0 for no limit

    // output_view_factors and output_indirect_flux are not read by the radiation code
    bool output_view_factors = false;
    bool output_indirect_flux = false;
    bool verbose = false;                // print progress and diagnostics
};

/// Faces selected for radiative exchange, with the shadow statistics behind
/// the selection.
struct FaceClassification {
    std::vector<bool> needs_exchange;       // true if the face takes part in the exchange
    std::vector<int> exchange_face_indices; // indices of those faces, set by finalize()

    std::vector<double> shadow_fractions;   // fraction of time in shadow, 0-1
    std::vector<double> min_temperatures;   // lowest surface temperature [K]

    size_t total_faces = 0;
    size_t exchange_faces = 0;
    double mean_shadow_fraction = 0.0;      // mean of shadow_fractions, set by finalize()

    /// Empty every array and zero the counts.
    void clear() {
        needs_exchange.clear();
        exchange_face_indices.clear();
        shadow_fractions.clear();
        min_temperatures.clear();
        total_faces = 0;
        exchange_faces = 0;
    }

    /// Reserve space for n faces.
    void reserve(size_t n) {
        needs_exchange.reserve(n);
        shadow_fractions.reserve(n);
        min_temperatures.reserve(n);
    }

    /// Resize to n faces, none selected.
    void resize(size_t n) {
        needs_exchange.resize(n, false);
        shadow_fractions.resize(n, 0.0);
        min_temperatures.resize(n, 0.0);
        total_faces = n;
    }

    /// Build exchange_face_indices and the summary statistics from needs_exchange.
    void finalize() {
        exchange_face_indices.clear();
        double sum_shadow = 0.0;

        for (size_t i = 0; i < needs_exchange.size(); ++i) {
            if (needs_exchange[i]) {
                exchange_face_indices.push_back(static_cast<int>(i));
            }
            sum_shadow += shadow_fractions[i];
        }

        exchange_faces = exchange_face_indices.size();
        if (total_faces > 0) {
            mean_shadow_fraction = sum_shadow / total_faces;
        }
    }
};

} // namespace radiation
