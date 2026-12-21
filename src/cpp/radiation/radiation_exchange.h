/**
 * @file radiation_exchange.h
 * @brief Radiative exchange between facets: radiosity solver and beamed emission.
 *
 * The header also declares face selection and the GPU batch planning.
 * The radiosity B of each facet (emitted plus reflected flux) satisfies
 * B = E + R F B + S, with E the thermal emission, R the reflectance, F the
 * view-factor matrix and S the first scattering of direct sunlight. The flux
 * each facet absorbs from the others is returned to the thermal model as
 * indirect flux. By default F is the sparse view-factor matrix (view_factor.h),
 * built in the engine or loaded from an offline assembly
 * (PTM_HMATRIX_VF_REPLACE). See docs/radiation-exchange.md.
 */
#pragma once

#include <vector>
#include <array>
#include <memory>
#include <functional>
#include <string>
#include <cstddef>

#include "radiation_config.h"
#include "view_factor.h"
#include "hmatrix_view_factor.h"
#include "smith_beaming.h"     // smith::SunAxis, held per emitter in BeamEmitStep
#include "../mesh/mesh_utils.h"
#include "../constants/stefan_boltzmann.h"  // ptm::kStefanBoltzmann

// Forward declaration for GPU radiosity solver
#ifdef PTM_GPU_OPENCL
namespace gpu {
namespace opencl {
    class RadiosityOpenCLSolver;
    class RadiosityGPUDevicePool;
}
}
#endif

namespace radiation {

// Stefan-Boltzmann constant [W m^-2 K^-4]
constexpr double SIGMA_SB = ptm::kStefanBoltzmann;

// ---------------------------------------------------------------------------
// GPU radiosity pool: time steps per dispatch (radiation.gpu_batch_size)
// ---------------------------------------------------------------------------
// Each time step is an independent solve from a cold start, so the batch size
// changes run time and host memory but not the results.
//
// Automatic size (gpu_batch_size unset, 0 or auto): the largest batch the host
// memory allows, evaluated at the start of each sweep.
// The budget is kPoolHostRamFraction (available - reserve), with available from
// hostAvailableMemoryBytes() and reserve = max(kPoolHostReserveMin,
// kPoolHostReserveFraction times total memory). Memory already in use when the
// sweep starts (view factors, flux stores, thermal state) is not in available.
// A step needs kPoolHostBytesPerFaceStep n_faces bytes, the larger case in
// which results are copied onto a subset of faces.
// A sweep that fits in one batch is split in two when each half has at least
// kPoolOverlapMinSteps steps, so host post-processing of one half overlaps the
// GPU work on the other.
// Otherwise the sweep takes the fewest batches the budget allows, of even
// size, rounded up to whole steps per device when that keeps the number of
// batches and stays within the budget. Else the batch stays uneven, since an
// extra batch costs every device a pause, and RadiositySolver::solveBatch()
// rotates which device takes the remainder.
// The smallest batch is min(sweep, 4 times the number of devices). If the
// budget allows less, this floor is used with a warning.
// PTM_RAD_POOL_BATCH_BUDGET_MB replaces the memory-derived budget. If the
// memory query fails, a budget of kPoolFallbackBudgetMB is used with a warning.
//
// An explicit gpu_batch_size > 0 is used as given, limited to the sweep. A
// value below the floor is raised to it with a warning.
//
// GPU memory does not enter: each device solves its steps one after another
// in fixed buffers per face, so device memory does not grow with the batch.
constexpr size_t kPoolHostBytesPerFaceStep = 72;   // 9 doubles per face per step [bytes]
constexpr double kPoolHostRamFraction      = 0.25;
constexpr double kPoolHostReserveFraction  = 0.10;
constexpr size_t kPoolHostReserveMin       = size_t{4} << 30;   // 4 GiB
constexpr int    kPoolOverlapMinSteps      = 150;
constexpr size_t kPoolFallbackBudgetMB     = 4096;

/// Inputs of planPoolBatchSize().
struct PoolBatchInputs {
    int    configured = 0;            // radiation.gpu_batch_size (<= 0 = auto)
    int    n_steps = 0;               // time steps in this sweep
    int    n_devices = 1;             // active pool devices
    size_t n_faces = 0;
    size_t host_available_bytes = 0;  // 0 = unknown
    size_t host_total_bytes = 0;      // 0 = unknown
    size_t env_budget_mb = 0;         // PTM_RAD_POOL_BATCH_BUDGET_MB after validation (0 = unset)
};

/// Batch size chosen by planPoolBatchSize(), with the reasons for the log.
struct PoolBatchPlan {
    int    batch = 1;                 // time steps per dispatch
    int    n_dispatch = 1;            // dispatches for the sweep
    int    floor_batch = 1;           // min(sweep, 4 x n_devices)
    size_t bytes_per_step = 0;        // host bytes per time step of a batch
    size_t budget_bytes = 0;          // automatic size only
    size_t reserve_bytes = 0;         // automatic size with a memory-derived budget only
    long long affordable = -1;        // steps the budget allows (automatic size only)
    std::string budget_source;        // "host RAM" | "PTM_RAD_POOL_BATCH_BUDGET_MB" | "fixed fallback"
    std::string why;                  // reason printed with the batch size
    std::vector<std::string> warnings;
};

/// Batch size of the GPU radiosity pool by the rules above. No environment
/// access and no I/O (tested by test_pool_batch_size).
PoolBatchPlan planPoolBatchSize(const PoolBatchInputs& in);

/// Query host memory and PTM_RAD_POOL_BATCH_BUDGET_MB, plan the batch, print
/// the warnings, record the decision for provenance and, if announce is true,
/// log the batch and its inputs. Returns the batch size.
int resolvePoolBatchSize(int configured, int n_steps, int n_devices,
                         size_t n_faces, bool announce);

/// Lines for provenance.txt, each ending in a newline, describing every pool
/// batch decision of the run. "rad_pool_batch=not used ..." if no sweep used the pool.
std::string poolBatchProvenance();

/**
 * @brief Product with a view-factor matrix, whatever its storage.
 *
 * Lets RadiositySolver use a sparse matrix, an H-matrix or an external sparse
 * matrix through one interface.
 */
class IViewFactorOperator {
public:
    virtual ~IViewFactorOperator() = default;
    /// y = F x.
    virtual void matvec(const std::vector<double>& x, std::vector<double>& y) const = 0;
    /// y1 = F x1 and y2 = F x2. The default makes two calls to matvec(). An
    /// override may read each row once for both products (the two bands of the
    /// radiosity), with the same per-row sums.
    virtual void matvec2(const std::vector<double>& x1, const std::vector<double>& x2,
                         std::vector<double>& y1, std::vector<double>& y2) const {
        matvec(x1, y1);
        matvec(x2, y2);
    }
    virtual size_t numRows() const = 0;
    virtual size_t numCols() const = 0;
    virtual void getRow(int row, std::vector<int>& cols, std::vector<double>& vals) const = 0;
};

/// IViewFactorOperator over a ViewFactorMatrix (not owned).
class ViewFactorOperator : public IViewFactorOperator {
public:
    explicit ViewFactorOperator(const ViewFactorMatrix& F) : F_(F) {}
    void matvec(const std::vector<double>& x, std::vector<double>& y) const override {
        F_.matvec(x, y);
    }
    size_t numRows() const override { return F_.numRows(); }
    size_t numCols() const override { return F_.numCols(); }
    void getRow(int row, std::vector<int>& cols, std::vector<double>& vals) const override {
        F_.getRow(row, cols, vals);
    }
private:
    const ViewFactorMatrix& F_;
};

/// IViewFactorOperator over an HMatrixViewFactor (not owned). It has no row
/// access, so the solver uses Jacobi iteration.
class HMatrixOperator : public IViewFactorOperator {
public:
    explicit HMatrixOperator(const HMatrixViewFactor& H) : H_(H) {}
    void matvec(const std::vector<double>& x, std::vector<double>& y) const override {
        H_.matvec(x, y);
    }
    size_t numRows() const override { return H_.numRows(); }
    size_t numCols() const override { return H_.numCols(); }
    void getRow(int row, std::vector<int>& cols, std::vector<double>& vals) const override {
        // No row access in an H-matrix
        cols.clear();
        vals.clear();
    }
private:
    const HMatrixViewFactor& H_;
};

/**
 * @brief Row-sum rescaling y = D F D x of another view-factor operator.
 *
 * D = diag(d_i), with d_i chosen by the caller (Sinkhorn iteration) so that the
 * row sums d_i sum_j F_ij d_j equal reference row sums read from the file
 * named by PTM_HMATRIX_ROWFIX. If A_i F_ij = A_j F_ji, the rescaled matrix keeps
 * that reciprocity. Used only when PTM_HMATRIX_ROWFIX is set. It has no row
 * access, so the solver uses Jacobi iteration.
 */
class CorrectedRowFixOperator : public IViewFactorOperator {
public:
    CorrectedRowFixOperator(std::unique_ptr<IViewFactorOperator> base,
                            std::vector<double> d)
        : base_(std::move(base)), d_(std::move(d)) {}
    void matvec(const std::vector<double>& x, std::vector<double>& y) const override {
        const size_t n = x.size();
        xs_.resize(n);
        for (size_t i = 0; i < n; ++i) xs_[i] = (i < d_.size() ? d_[i] : 1.0) * x[i];
        base_->matvec(xs_, y);
        for (size_t i = 0; i < n && i < d_.size(); ++i) y[i] *= d_[i];
    }
    size_t numRows() const override { return base_->numRows(); }
    size_t numCols() const override { return base_->numCols(); }
    void getRow(int, std::vector<int>& cols, std::vector<double>& vals) const override {
        cols.clear();  // no sparse rows
        vals.clear();
    }
    const std::vector<double>& scale() const { return d_; }  // d_i
private:
    std::unique_ptr<IViewFactorOperator> base_;
    std::vector<double> d_;
    mutable std::vector<double> xs_;
};

/**
 * @brief External sparse view-factor matrix (float32 CSR) in place of the built one.
 *
 * Read from the file named by PTM_HMATRIX_VF_REPLACE, a matrix assembled offline
 * from ray-traced view factors, made reciprocal (A_i F_ij = A_j F_ji) and with
 * row sums limited to 1 (docs/radiation-exchange.md, section 4.7). Used only
 * when PTM_HMATRIX_VF_REPLACE is set.
 */
class SparseVFOperator : public IViewFactorOperator {
public:
    SparseVFOperator(size_t n, std::vector<int64_t> indptr,
                     std::vector<int32_t> cols, std::vector<float> data)
        : n_(n), indptr_(std::move(indptr)), cols_(std::move(cols)), data_(std::move(data)) {}
    // y = F x. Every y[i] is fully overwritten. Each row is reduced
    // independently, so the result does not depend on which thread computes
    // which row. Implementation (and the row-sum order) in the .cpp: see
    // spmvCanonical() there.
    void matvec(const std::vector<double>& x, std::vector<double>& y) const override;
    // Fused width-2 traversal: read each row's (col,val) once, accumulate two dot
    // products. Byte-identical to two matvec() calls (same per-row reduction);
    // only the CSR bandwidth read is halved.
    void matvec2(const std::vector<double>& x1, const std::vector<double>& x2,
                 std::vector<double>& y1, std::vector<double>& y2) const override;
    size_t numRows() const override { return n_; }
    size_t numCols() const override { return n_; }
    void getRow(int, std::vector<int>& c, std::vector<double>& v) const override { c.clear(); v.clear(); }
    // The stored CSR, so initGPU() can promote this operator to a GPU
    // ViewFactorMatrix without re-reading the file or keeping a second copy
    // alive from load time. Read-only: the operator stays the owner and stays
    // installed, which is what makes the GPU's CPU fallback correct by
    // construction rather than by repair.
    const std::vector<int64_t>& rowPointers() const { return indptr_; }
    const std::vector<int32_t>& colIndices() const { return cols_; }
    const std::vector<float>&   values() const { return data_; }

private:
    size_t n_;
    std::vector<int64_t> indptr_;
    std::vector<int32_t> cols_;
    std::vector<float>   data_;
};

/// Radiosity cost counters of the process, the ones PTM_RAD_COST_REPORT prints
/// at exit. For the run-timing file (PTM_TIMING_JSON). No solve reads them.
struct RadCostTotals {
    long   solves     = 0;    // radiosity solves (one per time step and band route)
    long   traversals = 0;    // passes over the matrix (a fused two-band sweep counts once)
    double seconds    = 0.0;  // time in the solver, summed over solves [s]
};
/// Current values of the radiosity cost counters.
RadCostTotals radCostTotals();

/**
 * @brief Spectral radius of the view-factor operator, from power iteration.
 *
 * For reporting only. No solve uses it. Linearizing the iteration between
 * radiation and surface temperature gives the sweep-to-sweep map
 * M = G eps F (I - (1 - eps) F)^-1 D, with D = diag(4 eps sigma T^3) and
 * G <= D^-1. M is then bounded by a matrix similar to
 * eps F (I - (1 - eps) F)^-1, so for uniform eps the asymptotic rate of the
 * coupling iteration is at most eps rho(F) / (1 - (1 - eps) rho(F)), which
 * depends on eps and the geometry, not on temperature.
 */
struct SpectralRadiusEstimate {
    bool   ok         = false;  // false if there is no operator or F is zero
    double rho        = 0.0;    // Rayleigh quotient at the last iterate
    int    iterations = 0;      // power iterations performed
    double seconds    = 0.0;    // run time [s]
    bool   converged  = false;  // relative change of the Rayleigh quotient fell below rel_tol
    size_t n          = 0;      // dimension of the operator
};

/**
 * @brief Radiosity solver for the exchange of scattered sunlight and thermal emission.
 *
 * With one gray band, B = E + R F^ B + A_s Q, where E = eps sigma T^4,
 * R = 1 - eps, A_s is the Bond albedo (1 - eps if none is set) and Q the
 * direct solar flux. The absorbed indirect flux is eps (F^ B). With two bands
 * (band_separated), the visible band solves (I - A F^) B_vis = A_src Q and
 * absorbs (1 - A) F^ B_vis, and the infrared band solves
 * (I - (1 - eps) F^) B_ir = E and absorbs eps F^ B_ir. The direct absorbed flux
 * (1 - A_src) Q is left to the surface boundary condition. Here
 * F^ = diag(1/max(1, sum_j F_ij)) F, which keeps every row sum at most 1.
 * See docs/radiation-exchange.md, sections 3 and 6.
 */
class RadiositySolver {
public:
    /// Solver on a sparse matrix F (not owned, must outlive the solver).
    RadiositySolver(const ViewFactorMatrix& F,
                    const std::vector<double>& emissivity,
                    const std::vector<double>& areas);

    /// Solver on an H-matrix (not owned, must outlive the solver).
    RadiositySolver(const HMatrixViewFactor& H,
                    const std::vector<double>& emissivity,
                    const std::vector<double>& areas);

    // Defined in the .cpp, because the GPU solver types are only declared here
    ~RadiositySolver();

    void setConfig(const RadiationConfig& config) { config_ = config; }

    /**
     * @brief Absorbed indirect flux for one time step.
     *
     * @param temperatures  Surface temperature of every face [K]
     * @param solar_flux    Direct solar flux on every face [W m^-2]
     * @return Absorbed indirect flux of every face, both bands summed [W m^-2].
     */
    std::vector<double> solve(const std::vector<double>& temperatures,
                              const std::vector<double>& solar_flux);

    /// solve() for each time step of a batch ([step][face] in and out). With
    /// a GPU pool the steps are divided among its devices and solved
    /// concurrently. Otherwise solve() is called for each step in turn.
    std::vector<std::vector<double>> solveBatch(
        const std::vector<std::vector<double>>& temperatures_per_timestep,
        const std::vector<std::vector<double>>& solar_flux_per_timestep);

    /// True if the GPU pool was initialized (gpu_devices > 1).
    bool hasGPUPool() const;

    /// Devices in the active radiosity pool, 0 if there is none. This can
    /// differ from radiation.gpu_devices, after device selection and fallback.
    int gpuPoolDeviceCount() const;

    /**
     * @brief Spectral radius of the operator the solve applies, F^ = diag(1/max(1, sum_j F_ij)) F.
     *
     * F^ equals F when no row sum exceeds 1. Power iteration from a start
     * vector drawn with a fixed seed, so the result is reproducible. F is
     * nonnegative, so a nonnegative start converges to the dominant eigenvalue
     * (Perron-Frobenius). Costs one product with F per iteration. Reads F only
     * and changes no solver state.
     *
     * @param max_iterations  Most iterations
     * @param rel_tol         Relative change of the Rayleigh quotient that ends the iteration
     * @param seed            Seed of the start vector
     * @return Estimate of rho(F^), with ok = false if there is no square
     *         operator, F is zero or max_iterations < 1.
     */
    SpectralRadiusEstimate estimateSpectralRadius(int max_iterations = 60,
                                                  double rel_tol = 1e-6,
                                                  uint64_t seed = 0) const;

    /// True if the two-band solve runs on a GPU after initGPU(), on one device
    /// or on the pool. Lets a test confirm that the GPU path is in use.
    bool isGPUTwoBand() const {
#ifdef PTM_GPU_OPENCL
        return two_band_gpu_ok_ && use_gpu_;
#else
        return false;
#endif
    }

    /// Thermal emission eps sigma T^4 of every face [W m^-2].
    std::vector<double> computeThermalEmission(const std::vector<double>& temperatures) const;

    /// First scattering of direct sunlight, A_s Q, of every face [W m^-2].
    std::vector<double> computeScatteredSolar(const std::vector<double>& solar_flux) const;

    /// True if the two-band solve is active.
    bool isTwoBand() const { return two_band_; }

    /**
     * @brief Set the visible Bond albedo A of each face.
     *
     * A is the reflectance of the visible band for diffuse light (scattered
     * fraction A, absorbed fraction 1 - A). It may be set again before any
     * solve(). A vector whose size is not the face count is ignored with a
     * warning.
     *
     * @param solar_albedo  Bond albedo A per face, 0-1
     */
    void setSolarAlbedo(const std::vector<double>& solar_albedo);

    /**
     * @brief Set the albedo for direct sunlight, A_src, of each face for the next solve().
     *
     * The visible band has two reflectances. A_src is the fraction of the
     * direct beam that face i scatters. The surface boundary condition absorbs
     * (1 - A(theta_i)) Q_i, so the exchange must receive A(theta_i) Q_i, and
     * with an albedo that depends on incidence A(theta_i) changes with face and
     * time step. The Bond albedo A (setSolarAlbedo()) is the reflectance for
     * diffuse light between faces, which has no single incidence angle. Pass
     * the albedo the boundary condition used in the same step. With none set,
     * A_src = A.
     *
     * @param source_albedo  Albedo A_src per face for the direct beam, 0-1
     */
    void setSolarSourceAlbedo(const std::vector<double>& source_albedo);

    /// A_src for each step of the next solveBatch(), [step][face]. The outer
    /// size must equal the batch length, otherwise it is ignored with a
    /// warning. Pass std::move(batch) to avoid a copy.
    void setSolarSourceAlbedoBatch(std::vector<std::vector<double>> source_albedo);

    /// Remove A_src, single and batch, so that A_src = A again.
    void clearSolarSourceAlbedo();

    /// True if an A_src is set, single or batch.
    bool hasSolarSourceAlbedo() const {
        return !solar_albedo_source_.empty() || !solar_albedo_source_batch_.empty();
    }

    /// Turn on the two-band solve (radiation.band_separated). It needs a Bond
    /// albedo from setSolarAlbedo(). Without one it warns and stays single-band.
    void enableTwoBand();

    /// Absorbed indirect flux of each band from the last two-band solve()
    /// [W m^-2], (1 - A_i) (F^ B_vis)_i and eps_i (F^ B_ir)_i. Their sum is
    /// what solve() returned. Empty after a single-band solve.
    const std::vector<double>& lastIndirectVisible() const { return last_indirect_vis_; }
    const std::vector<double>& lastIndirectIR() const { return last_indirect_ir_; }

    /// Keep copies of the converged radiosities B_ir and B_vis of the CPU
    /// two-band solve (default off), for test_flux_cube_identity to check
    /// radiosity_reconstruction.h.
    /// @note For tests only. The GPU pool does not return B to the host, so on
    ///       that route these stay empty. Other code uses the reconstruction.
    void setRetainRadiosityB(bool on) { retain_radiosity_b_ = on; }
    const std::vector<double>& retainedBIR() const { return retained_b_ir_; }
    const std::vector<double>& retainedBVis() const { return retained_b_vis_; }

    /// Move the band results of the last two-band solveBatch() on the GPU pool,
    /// [step][face], into ir and vis, and leave them empty here. Empty after a
    /// single-band or single-step solve (use lastIndirectVisible() and
    /// lastIndirectIR() there).
    void takeIndirectBandBatches(std::vector<std::vector<double>>& ir,
                                 std::vector<std::vector<double>>& vis) {
        ir  = std::move(last_indirect_ir_batch_);  last_indirect_ir_batch_.clear();
        vis = std::move(last_indirect_vis_batch_); last_indirect_vis_batch_.clear();
    }

    // Convergence of the last solve
    int getLastIterations() const { return last_iterations_; }
    int getLastIterationsIR() const { return last_iterations_ir_; }   // two-band solve
    int getLastIterationsVis() const { return last_iterations_vis_; } // two-band solve
    /// Passes over the matrix in the last solve. This differs from the
    /// iteration count: a solve may add a final product to turn B into absorbed
    /// flux, and the fused two-band solve counts one pass while both bands iterate.
    int getLastCsrTraversals() const { return last_csr_traversals_; }
    double getLastResidual() const { return last_residual_; }
    bool didConverge() const { return converged_; }

    /// Energy balance of a solution: {total emission, total absorption, imbalance}.
    std::array<double, 3> checkEnergyBalance(const std::vector<double>& temperatures,
                                              const std::vector<double>& solar_flux,
                                              const std::vector<double>& indirect_flux) const;

    /// Set up the GPU solver if radiation.use_gpu is set. Call after setConfig().
    void initGPU();

    /**
     * @brief Offer a PTM_HMATRIX_VF_REPLACE matrix to the GPU solvers for upload.
     *
     * Called from initGPU(), the first point at which the configuration is
     * set. The float32 CSR of the SparseVFOperator is uploaded as it is, with no
     * copy. The CPU operator stays installed, so if no GPU solver takes the
     * matrix, releaseVfReplaceGpuOperator() only withdraws the offer. Both do
     * nothing when no external matrix is installed.
     *
     * @param gpu_rung_reachable  False when radiation.use_gpu is off, so no GPU
     *        solver could use the matrix. PTM_HMATRIX_VF_REPLACE_GPU is then
     *        ignored with a message and the CPU solve is used.
     */
    void promoteVfReplaceToGpuOperator(bool gpu_rung_reachable);
    /// Withdraw the GPU offer. why is printed with the message.
    void releaseVfReplaceGpuOperator(const char* why);

    /// Emissivity in use, after any PTM_RAD_EMISSIVITY override. The infrared
    /// reflectance is 1 minus this.
    const std::vector<double>& operativeEmissivity() const { return emissivity_; }

    // State of PTM_HMATRIX_VF_REPLACE. The beamed-emission pass reads its pairs
    // from the same matrix as the radiosity, and uses these to find it.
    bool vfReplaceActive() const { return vf_replace_cpu_route_; }
    const std::string& vfReplacePath() const { return vf_replace_path_; }
    /// The external matrix, or nullptr if none is installed or if
    /// PTM_HMATRIX_ROWFIX wraps it in a CorrectedRowFixOperator, which has no
    /// rows. A caller must treat vfReplaceActive() && !vfReplaceRows() as an
    /// error. Not owning.
    const SparseVFOperator* vfReplaceRows() const {
        if (!vf_replace_cpu_route_) return nullptr;
        return dynamic_cast<const SparseVFOperator*>(F_op_.get());
    }

private:
    // Emissivity, reflectance, areas and the row normalization (both constructors)
    void initCommon(const std::vector<double>& emissivity,
                    const std::vector<double>& areas);

    // Jacobi iteration for B = emission + solar_source + R F^ B, with
    // R = scatter_refl: 1 - eps for the gray and infrared bands, the Bond
    // albedo A for the visible band
    std::vector<double> solveJacobi(const std::vector<double>& emission,
                                    const std::vector<double>& solar_source,
                                    const std::vector<double>& scatter_refl);

    // Jacobi for both bands together, with one matvec2() per iteration while
    // both iterate. Each band stops at its own convergence, so the result equals
    // two solveJacobi() calls. Sets last_iterations_ir_ and last_iterations_vis_.
    void solveTwoBandJacobiFused(const std::vector<double>& emission,
                                 const std::vector<double>& vis_source,
                                 std::vector<double>& B_ir, std::vector<double>& B_vis);

    // Gauss-Seidel iteration, scatter_refl as in solveJacobi(). Needs row access.
    std::vector<double> solveGaussSeidel(const std::vector<double>& emission,
                                         const std::vector<double>& solar_source,
                                         const std::vector<double>& scatter_refl);

    // Two-band solve (see the class description), with the same operator and
    // iteration as the gray solve. Absorbed fluxes from the identity
    // Q = a (B - E - S)/R, a the absorptance, with no second matrix product.
    std::vector<double> solveTwoBand(const std::vector<double>& temperatures,
                                     const std::vector<double>& solar_flux);

#ifdef PTM_GPU_OPENCL
    // Gray solve on the GPU (float32)
    std::vector<double> solveGPU(const std::vector<double>& temperatures,
                                 const std::vector<double>& solar_flux);

    // Two-band solve on the GPU, as two gray solves: infrared (no solar source,
    // eps and 1 - eps) and visible (zero temperature, 1 - A and A, source A Q),
    // summed. Used only when two_band_gpu_ok_. In float32, so it agrees with the
    // CPU solve to float32 precision.
    std::vector<double> solveGPUTwoBand(const std::vector<double>& temperatures,
                                        const std::vector<double>& solar_flux);
#endif

    // The matrix uploaded to the GPU comes from one of two places, and only
    // initGPU() reads either. An external matrix offered to the GPU is the
    // float32 CSR of the SparseVFOperator (vf_replace_gpu_src_), uploaded by
    // reference. Otherwise it is the float64 ViewFactorMatrix F_ptr_, owned by
    // the caller. Gauss-Seidel row access depends on F_ptr_ only.
    bool gpuCsrAvailable() const {
        return vf_replace_gpu_src_ != nullptr || F_ptr_ != nullptr;
    }
    size_t gpuCsrNumNonZeros() const {
        if (vf_replace_gpu_src_) return vf_replace_gpu_src_->values().size();
        return F_ptr_ ? F_ptr_->numNonZeros() : 0;
    }
    // Call fn(values, col_indices, row_ptrs) on the matrix to upload. The
    // single-GPU and pool setups both use this, so they upload the same matrix.
    // fn is generic because the value type (float or double) selects the
    // uploader overload.
    template <typename Fn>
    void withGpuCsr(Fn&& fn) const {
        if (vf_replace_gpu_src_) {
            fn(vf_replace_gpu_src_->values(),
               vf_replace_gpu_src_->colIndices(),
               vf_replace_gpu_src_->rowPointers());
        } else if (F_ptr_) {
            fn(F_ptr_->values(), F_ptr_->colIndices(), F_ptr_->rowPointers());
        }
    }

    std::unique_ptr<IViewFactorOperator> F_op_;
    const ViewFactorMatrix* F_ptr_ = nullptr;  // sparse matrix for row access, null otherwise
    // The SparseVFOperator held by F_op_ while it is offered to the GPU, null
    // otherwise and after releaseVfReplaceGpuOperator(). Not owning.
    const SparseVFOperator* vf_replace_gpu_src_ = nullptr;
    bool use_hmatrix_ = false;
    std::vector<double> emissivity_;
    std::vector<double> reflectivity_;  // infrared reflectance 1 - eps
    // Bond albedo A of each face (PTM_SOLAR_ALBEDO or setSolarAlbedo()). In the
    // gray solve it scales the first scattering of sunlight. In the two-band
    // solve it is the reflectance of the whole visible band. Empty: 1 - eps.
    std::vector<double> solar_reflectivity_;
    // A_src for one step and for a batch (see setSolarSourceAlbedo()). Empty: A.
    std::vector<double> solar_albedo_source_;
    std::vector<std::vector<double>> solar_albedo_source_batch_;
    // False if A_src cannot be passed to the GPU. The GPU kernel forms the
    // source as A Q, so A_src is applied by scaling the uploaded flux by
    // A_src/A, which is undefined where A -> 0. The CPU two-band solve then
    // runs, with a warning.
    bool src_albedo_gpu_ok_ = true;
    void checkSourceAlbedoGPURepresentable();
    // A_src for a single-step solve: the albedo from setSolarSourceAlbedo(),
    // else solar_reflectivity_ itself. The batch values are not used, since a
    // single-step solve has no step index to pair them with.
    const std::vector<double>& visSourceAlbedoSingle() const {
        if (!solar_albedo_source_.empty()) return solar_albedo_source_;
        return solar_reflectivity_;
    }
    std::vector<double> areas_;

    // --- Two-band state -------------------------------------------------------
    // Set by enableTwoBand() (radiation.band_separated) or PTM_RAD_TWO_BAND,
    // either one with a Bond albedo. False gives the single gray band.
    bool two_band_ = false;
    // True if the two-band solve runs on the GPU. The GPU applies the row
    // normalization in its iteration (uploadRowNorm), and initGPU() requires
    // the Jacobi gain R_max max_i min(sum_j F_ij, 1) to be below 1.
    bool two_band_gpu_ok_ = false;
    // Absorbed indirect flux of each band from the last solveTwoBand(). Their
    // sum is what solve() returns. solve() writes them, so it must not be
    // called concurrently on one instance (the GPU pool uses one solver per
    // device).
    std::vector<double> last_indirect_vis_;
    std::vector<double> last_indirect_ir_;
    // Copies of B_ir and B_vis, written only if retain_radiosity_b_ (setRetainRadiosityB())
    bool retain_radiosity_b_ = false;
    std::vector<double> retained_b_ir_;
    std::vector<double> retained_b_vis_;
    std::vector<std::vector<double>> last_indirect_vis_batch_;  // [step][face], pool two-band
    std::vector<std::vector<double>> last_indirect_ir_batch_;   // [step][face], pool two-band
    // (F^ B)_i from the last solveJacobi(). solveTwoBand() uses it where
    // R_i <= 1e-9, since the identity (B - E - S)/R cannot be evaluated there.
    // Not thread-safe, like last_iterations_.
    std::vector<double> last_jacobi_incoming_;
    // The visible band is solved again at every call. In the coupling loop the
    // calls step through time, so consecutive calls have different sunlight and
    // a cache keyed on solar_flux would not be reused. The visible solve
    // converges in a few sweeps, since rho(A F^) <= A_max < 1.
    //
    // Row normalization 1/max(1, sum_j F_ij) of each face. A row sum above 1 is
    // not physical, and the centroid formula can produce one on near pairs of
    // fine or concave meshes. Left as it is, it can raise the gain of the
    // radiosity iteration above 1 and make the coupling with temperature
    // diverge. Every product F x is multiplied by this factor.
    std::vector<double> vf_row_norm_;
    // max_i sum_j F_ij, and the number of rows the normalization changed, for
    // the GPU check of the Jacobi gain R_max max_i min(sum_j F_ij, 1)
    double vf_row_sum_max_ = 0.0;
    size_t vf_row_norm_count_ = 0;
    // How the external matrix of PTM_HMATRIX_VF_REPLACE was installed. At most
    // one is true. cpu: as a SparseVFOperator for the CPU solve. gpu: also
    // offered to the GPU through vf_replace_gpu_src_. The operator stays
    // installed in both cases, so if no GPU solver takes it the CPU solve runs
    // on the same matrix.
    bool vf_replace_cpu_route_ = false;
    bool vf_replace_gpu_route_ = false;
    std::string vf_replace_path_;  // file of the external matrix, for messages
    // use_hmatrix_ before the GPU offer, restored when it is withdrawn
    bool vf_replace_hmatrix_saved_ = false;
    RadiationConfig config_;

#ifdef PTM_GPU_OPENCL
    // GPU solver on one device (gpu_devices == 1)
    std::unique_ptr<gpu::opencl::RadiosityOpenCLSolver> gpu_solver_;
    // Pool of GPU devices (gpu_devices > 1). Each batch goes to the solver of
    // the next idle device.
    std::unique_ptr<gpu::opencl::RadiosityGPUDevicePool> gpu_pool_;
    // True if either GPU solver is active (gpu_solver_ or gpu_pool_ set)
    bool use_gpu_ = false;
    int  pool_batch_size_ = 0;  // radiation.gpu_batch_size, 0 for automatic (resolvePoolBatchSize())
    size_t pool_batch_rotation_ = 0;  // which device takes the remainder steps of the next batch
    bool pool_single_fallback_warned_ = false;
#endif

    // Set while solveBatch() calls solve() for each step, so that solve() does
    // not hand the step back to solveBatch(). Outside the GPU #ifdef, since
    // that loop is in both builds.
    bool in_batch_serial_ = false;
    struct BatchSerialGuard {
        bool& flag;
        explicit BatchSerialGuard(bool& f) : flag(f) { flag = true; }
        ~BatchSerialGuard() { flag = false; }
        BatchSerialGuard(const BatchSerialGuard&) = delete;
        BatchSerialGuard& operator=(const BatchSerialGuard&) = delete;
    };

    // Convergence tracking
    int last_iterations_ = 0;
    int last_iterations_ir_ = 0;
    int last_iterations_vis_ = 0;
    double last_residual_ = 0.0;
    bool converged_ = false;

    // Passes over the matrix in the last solve() (PTM_RAD_COST_REPORT). Each
    // solver sets it, since the relation to the iteration count differs: the
    // fused CPU two-band solve makes one pass per iteration, the GPU two-band
    // solve one per band.
    int last_csr_traversals_ = 0;

    // Work arrays reused across calls
    mutable std::vector<double> radiosity_;
    mutable std::vector<double> radiosity_new_;
    mutable std::vector<double> temp_vec_;
};

/// Selection of the faces that keep their indirect flux (exchange_selection).
class FaceSelector {
public:
    FaceSelector(const std::shared_ptr<ptm::Mesh>& mesh,
                 const RadiationConfig& config);

    /**
     * @brief Shadow fractions and the face set of exchange_selection.
     *
     * With All every face is selected. With Shadow a face is selected if its
     * shadow fraction is at least min_shadow_fraction, and the number left out
     * is printed as a warning.
     *
     * @param illumination_series  Direct flux per face and time step, [face][step] [W m^-2]
     * @param temperatures         Optional surface temperatures, [face][step] [K],
     *                             used only for min_temperatures
     * @return Shadow fractions, minimum temperatures and the selected faces.
     */
    FaceClassification classify(
        const std::vector<std::vector<double>>& illumination_series,
        const std::vector<std::vector<double>>& temperatures = {});

    /// classify() with no illumination history, so every shadow fraction is 0.
    /// It does not use the geometry.
    FaceClassification classifyGeometric();

    /// Fraction of time steps in which each face receives less than 1e-6 W m^-2.
    std::vector<double> computeShadowFractions(
        const std::vector<std::vector<double>>& illumination_series) const;

private:
    std::shared_ptr<ptm::Mesh> mesh_;
    RadiationConfig config_;
    std::vector<std::array<double, 3>> face_normals_;
    std::vector<std::array<double, 3>> face_centers_;
};

/**
 * @brief One emitter-receiver pair of the beamed-emission pass (smith_beaming.h).
 *
 * Pairs run from a sunlit wall face j to a shadowed floor face i, and are built
 * once when beaming is on. The receiver i is not stored. The pairs are grouped
 * by receiver in rows (beam_row_face_, beam_row_off_), so addBeamedFlux() sums
 * one receiver per thread without atomic updates.
 */
struct BeamPair {
    int j;                       // emitter face (sunlit wall)
    float Fhat_ij;               // row-normalized view factor, as in the radiosity
    float cos_e;                 // n_j . dir_ji
    std::array<float, 3> dir_ji; // unit vector from emitter to receiver, body-fixed frame
};

/// Values of one emitter for the current time step, computed once per face
/// rather than once per pair (fillEmitSteps()).
struct BeamEmitStep {
    double Ej;              // eps_j sigma T_j^4, thermal emission [W m^-2]
    double Sj;              // solar_albedo_beam_ solar_flux[j] with PTM_BEAM_SOLAR, else 0 [W m^-2]
    smith::SunAxis ax;      // cos_sun axis of the chi lookup
    double cos_sun;         // n_j . s_hat
};

/**
 * @brief Stop if a PTM_HMATRIX_VF_REPLACE matrix was traced for the other side of the surface.
 *
 * Compares the face orientation digest in the matrix's .provenance.json (a
 * file without one counts as raw winding) with the orientation this run's
 * illumination uses. Exits with status 3 on a mismatch, or warns if
 * PTM_VF_ORIENT_OVERRIDE=1. Does nothing without PTM_HMATRIX_VF_REPLACE, and runs
 * once per process.
 *
 * @param mesh              The run's mesh
 * @param illum_batch_path  True for calculateIlluminationFromMesh (radial normal
 *                          per face, or winding majority with PTM_ILLUM_TRUE_NORMALS=1),
 *                          false for calculateIllumination (--no-batch), which
 *                          uses the raw winding
 */
void vfReplaceOrientationGate(const ptm::Mesh& mesh, bool illum_batch_path);

/**
 * @brief Radiative exchange for a mesh, from view factors to absorbed indirect flux.
 *
 * It builds the view factors, selects faces, runs the radiosity solves and adds
 * beamed emission. Call initializeScene(), then prepare(), then computeIndirectFlux() or
 * computeIndirectFluxBatch() for each time step.
 */
class RadiationExchangeManager {
public:
    RadiationExchangeManager(const std::shared_ptr<ptm::Mesh>& mesh,
                             const RadiationConfig& config);

    ~RadiationExchangeManager();

    /// Build the Embree scene of the mesh for occlusion rays, centered on the
    /// mesh bounding box (scene_origin_shift_). Returns false on failure.
    bool initializeScene();

    /**
     * @brief Select faces, build or load the view factors, and create the solver.
     *
     * @param illumination_series  Direct flux per face and time step, [face][step]
     *                             [W m^-2], for the face selection
     * @return True if radiative exchange is active.
     */
    bool prepare(const std::vector<std::vector<double>>& illumination_series);

    bool isActive() const { return is_active_; }

    /// Number of faces that keep their indirect flux.
    size_t numExchangeFaces() const {
        return classification_.exchange_face_indices.size();
    }

    /**
     * @brief Absorbed indirect flux for one time step, without beaming.
     *
     * @param temperatures  Surface temperature of every face [K]
     * @param solar_flux    Direct solar flux on every face [W m^-2]
     * @return Indirect flux of every face, 0 for faces not selected [W m^-2].
     */
    std::vector<double> computeIndirectFlux(
        const std::vector<double>& temperatures,
        const std::vector<double>& solar_flux);

    /// As above, with the unit Sun direction in the body-fixed frame, which the
    /// beamed-emission pass needs. Without beaming the result is that of the
    /// overload above, which calls this one with sun_dir = {0, 0, 0}.
    std::vector<double> computeIndirectFlux(
        const std::vector<double>& temperatures,
        const std::vector<double>& solar_flux,
        const std::array<double, 3>& sun_dir);

    /// computeIndirectFlux() for a batch of time steps, [step][face] in and
    /// out. With a GPU pool the steps are divided among its devices. The
    /// caller chooses the batch length (resolvePoolBatchSize()).
    std::vector<std::vector<double>> computeIndirectFluxBatch(
        const std::vector<std::vector<double>>& temperatures_per_timestep,
        const std::vector<std::vector<double>>& solar_flux_per_timestep);

    /// As above, with one Sun direction per step (unit, body-fixed). With
    /// beaming on, the beamed pass is applied to each step after the solve.
    /// sun_dirs must have the batch length. Empty sun_dirs, or beaming off,
    /// gives the result of the overload above.
    std::vector<std::vector<double>> computeIndirectFluxBatch(
        const std::vector<std::vector<double>>& temperatures_per_timestep,
        const std::vector<std::vector<double>>& solar_flux_per_timestep,
        const std::vector<std::array<double, 3>>& sun_dirs);

    /// True if the radiosity runs on a GPU pool.
    bool hasGPUPool() const;

    /// Devices in the active radiosity pool, 0 if there is none.
    int gpuPoolDeviceCount() const;

    /// Set the Bond albedo A of each face (RadiositySolver::setSolarAlbedo()).
    /// Kept and passed to the solver when prepare() creates it, or at once if
    /// it exists. The size must equal the face count.
    void setSolarAlbedo(const std::vector<double>& solar_albedo);

    /// Set A_src for the next step (RadiositySolver::setSolarSourceAlbedo()),
    /// the albedo the surface boundary condition used. Not kept, so the solver
    /// must already exist.
    void setSolarSourceAlbedo(const std::vector<double>& source_albedo);

    /// A_src for each step of the next batch, [step][face]. Pass
    /// std::move(batch) to avoid a copy.
    void setSolarSourceAlbedoBatch(std::vector<std::vector<double>> source_albedo);

    /// Turn on the two-band solve in an existing solver. Enabled after
    /// initGPU(), it runs on the CPU. Does nothing before the solver exists.
    void enableTwoBand();

    bool isTwoBand() const;

    /// Absorbed indirect flux of each band from the last computeIndirectFlux(),
    /// visible (scattered sunlight) and infrared, for every face, 0 for faces
    /// not selected [W m^-2]. Their sum is the total indirect flux. Empty after
    /// a single-band solve.
    const std::vector<double>& lastIndirectVisible() const { return indirect_flux_vis_; }
    const std::vector<double>& lastIndirectIR() const { return indirect_flux_ir_; }

    /// As lastIndirectVisible() and lastIndirectIR(), for the last
    /// computeIndirectFluxBatch() on the GPU pool, [step][face]. Empty after a
    /// single-band solve.
    const std::vector<std::vector<double>>& lastIndirectVisibleBatch() const { return indirect_vis_batch_; }
    const std::vector<std::vector<double>>& lastIndirectIRBatch() const { return indirect_ir_batch_; }

    const FaceClassification& getClassification() const { return classification_; }

    /// The sparse view-factor matrix, after prepare(). Empty when an H-matrix is used.
    const ViewFactorMatrix& getViewFactorMatrix() const { return view_factors_; }

    /// The H-matrix, after prepare() with use_hmatrix, else nullptr.
    const HMatrixViewFactor* getHMatrixViewFactors() const { return hmatrix_view_factors_.get(); }

    /// Load view factors from a file, which prepare() then uses instead of
    /// building them. The format, sparse (.vf) or H-matrix, is detected from
    /// the magic number. Returns true on success.
    bool loadViewFactors(const std::string& filename);

    /// True if the view factors came from a file.
    bool hasLoadedViewFactors() const { return view_factors_loaded_; }

    /// Build the view factors without face selection or a solver, before the
    /// illumination is known, so that they can be saved and loaded in
    /// prepare(). Returns true on success.
    bool computeViewFactorsOnly();

    /// Emissivity of every face, one value or one per face.
    void setEmissivity(double emissivity);
    void setEmissivity(const std::vector<double>& emissivity);

    /// Emissivity the solver uses, after any PTM_RAD_EMISSIVITY override, which
    /// can make the radiosity's 1 - eps differ from the emissivity of the
    /// thermal model. Empty before prepare(). For the engine's consistency
    /// check of the two, not as a setting.
    const std::vector<double>& operativeEmissivity() const;

    const RadiationConfig& getConfig() const { return config_; }
    void setConfig(const RadiationConfig& config);

    /// Spectral radius of the operator the solver holds after prepare()
    /// (RadiositySolver::estimateSpectralRadius()), whatever its kind. ok is
    /// false before prepare() or without an operator.
    SpectralRadiusEstimate estimateVFSpectralRadius(int max_iterations = 60,
                                                    double rel_tol = 1e-6) const;

    /// Summary of the last indirect-flux computation.
    struct Statistics {
        double mean_indirect_flux = 0.0;
        double max_indirect_flux = 0.0;
        double mean_sky_view_factor = 0.0;  // not computed, always 0
        int solver_iterations = 0;
        double solver_residual = 0.0;
    };
    Statistics getStatistics() const { return stats_; }

private:
    // Release the Embree scene and device
    void cleanup();

    std::shared_ptr<ptm::Mesh> mesh_;
    RadiationConfig config_;

    void* device_ = nullptr;  // RTCDevice
    void* scene_ = nullptr;   // RTCScene
    bool scene_initialized_ = false;
    // Mesh bounding-box center subtracted from the scene vertices before the
    // float32 conversion. Every ray traced in scene_ must be shifted by it
    // (ViewFactorCalculator::setSceneOriginShift()).
    std::array<double, 3> scene_origin_shift_{{0.0, 0.0, 0.0}};

    ViewFactorMatrix view_factors_;
    std::unique_ptr<HMatrixViewFactor> hmatrix_view_factors_;
    std::unique_ptr<RadiositySolver> solver_;
    bool using_hmatrix_ = false;
    bool view_factors_loaded_ = false;  // true if loaded from a file

    FaceClassification classification_;
    bool is_active_ = false;

    // True when every face keeps its indirect flux. The result is then moved
    // or copied whole rather than face by face.
    bool writeBackAll() const {
        return classification_.exchange_faces == classification_.total_faces;
    }

    // Copy a solver result (global face index, at least dst.size() long) into
    // dst, which is sized and zero-filled. Only the selected faces are copied
    // when exchange_selection is Shadow. The total and the per-band results
    // all go through this function.
    void writeBackFlux(const std::vector<double>& src,
                       std::vector<double>& dst) const {
        const size_t n = dst.size();
        if (writeBackAll() && src.size() >= n) {
            std::copy(src.begin(), src.begin() + n, dst.begin());
            return;
        }
        for (int face_idx : classification_.exchange_face_indices) {
            if (face_idx >= 0 && static_cast<size_t>(face_idx) < src.size()) {
                dst[face_idx] = src[face_idx];
            }
        }
    }

    // As above, moving src when every face is selected
    void writeBackFlux(std::vector<double>&& src, std::vector<double>& dst) const {
        if (writeBackAll() && src.size() == dst.size()) {
            dst = std::move(src);
            return;
        }
        writeBackFlux(static_cast<const std::vector<double>&>(src), dst);
    }

    // Receivers of the beamed-emission pass: faces in shadow for at least
    // min_shadow_fraction of the run. Separate from the exchange set, which is
    // every face by default. Built in buildBeamPairs().
    std::vector<int> beam_receivers_;

    std::vector<double> emissivity_;
    std::vector<double> areas_;            // [m^2]
    // Bond albedo of each face from setSolarAlbedo(), passed to the solver.
    // Empty: the solver keeps the albedo of PTM_SOLAR_ALBEDO, if any.
    std::vector<double> solar_albedo_;

    Statistics stats_;

    std::vector<double> indirect_flux_;
    // Absorbed indirect flux of each band for all faces, filled only by a
    // two-band solve
    std::vector<double> indirect_flux_vis_;
    std::vector<double> indirect_flux_ir_;
    std::vector<std::vector<double>> indirect_vis_batch_;  // [step][face], pool two-band
    std::vector<std::vector<double>> indirect_ir_batch_;   // [step][face], pool two-band

    // --- Beamed thermal emission (smith_beaming.h) ---------------------------
    // Off unless beamingRequested() and the pair list is not empty.
    bool beam_active_ = false;
    double chi_w_rad_ = 0.0;                       // RMS micro-slope [rad]
    // Also beam the scattered sunlight of the walls toward the floor, not only
    // their thermal emission (PTM_BEAM_SOLAR). solar_albedo_beam_ is the albedo
    // applied to the direct flux of each wall face.
    bool beam_solar_ = false;
    double solar_albedo_beam_ = 0.0;
    std::vector<BeamPair> beam_pairs_;             // sunlit wall -> shadowed floor
    // Rows of beam_pairs_ by receiver: row r is face beam_row_face_[r], with
    // pairs beam_pairs_[beam_row_off_[r]] to beam_pairs_[beam_row_off_[r + 1] - 1].
    // Only receivers with pairs have a row.
    std::vector<int> beam_row_face_;
    std::vector<size_t> beam_row_off_;             // size beam_row_face_.size() + 1
    // Emitter values for the current step (fillEmitSteps()). A member so it is
    // allocated once per run. mutable because addBeamedFlux() is const.
    mutable std::vector<BeamEmitStep> beam_emit_;
    std::vector<std::array<float, 3>> beam_normals_; // mean normal of each face
    // chi on a regular (cos_sun, cos_e, cos_phi) grid from smith::buildChiTable().
    // chi_npsi_ is the number of cos_phi cells.
    std::vector<float> chi_table_;
    int chi_ns_ = 0, chi_ne_ = 0, chi_npsi_ = 0;

    // Face areas and the sky view factor F_sky,j = 1 - sum_i F_ji of each emitter,
    // from the matrix the beam pairs came from. Only with beaming on.
    // beam_fsky_ is empty when that matrix has receiver rows only (the in-engine
    // subset), and the energy audit then reports that it could not run.
    std::vector<double> beam_area_;
    std::vector<double> beam_fsky_;
    // Name of the matrix the beam pairs came from, for the log. Empty until
    // buildBeamPairs() runs.
    std::string beam_vf_source_;
    // Set once auditBeamEnergy() has reported. mutable because addBeamedFlux()
    // is const and runs the audit on the first step that beams.
    mutable bool beam_audit_done_ = false;

    // --- Cost of beaming, reported by reportBeamCost() ----------------------
    // Setup, with the chi table and the pair build timed separately [s]
    double beam_chi_build_s_ = 0.0;
    double beam_pair_build_s_ = 0.0;
    // Time and calls of addBeamedFlux(), summed over steps. addBeamedFlux() is
    // called from the serial time loop, so these need no synchronization.
    mutable double beam_flux_s_ = 0.0;
    mutable long long beam_flux_calls_ = 0;
    // Time of the energy audit, one extra pass over the pairs per run [s]
    mutable double beam_audit_s_ = 0.0;
    // Set once a warning has been printed that the band arrays could not take
    // the beamed correction on a run that writes bands
    mutable bool beam_band_gap_warned_ = false;
    // Set once a notice has been printed that a receiver's flux went negative
    // and was set to 0
    mutable bool beam_clamp_warned_ = false;
    // Print the cost summary. Called from the destructor.
    void reportBeamCost() const;

    // Beaming is on only with both radiation.beaming and rms_slope_deg > 0
    bool beamingRequested() const {
        return config_.beaming && config_.rms_slope_deg > 0.0;
    }
    // Build the chi table, the beam pairs and the solar beaming settings, and
    // print a one-line notice that beaming is on. Called from both exits of
    // prepare() (view factors loaded or built).
    void activateBeaming();
    // Tabulate chi for chi_w_rad_ on a 48 x 48 x 65 grid (smith::buildChiTable())
    void buildChiTable();
    // Energy audit for one step. Reports the flux-weighted mean, median and 95th
    // percentile of chi over the pairs that beam, and for each emitter the
    // beamed excess D_j = sum_i F_ji (chi_ji - 1) as a fraction of its
    // emission. Beaming redistributes a fixed emission eps sigma T^4, so the
    // excess sent to the floor must come out of the wall's share toward the
    // sky, and D_j <= F_sky,j is required. Violations are counted and reported,
    // not limited. Returns false if no pair beams in this step. Reads the
    // emitter values from beam_emit_, so fillEmitSteps() must run first.
    bool auditBeamEnergy(const std::array<double, 3>& sun_dir) const;
    // With PTM_BEAM_VF_AUDIT=N, build in-engine view factors for N sampled
    // receivers and print their row sums beside those of the matrix the beam
    // pass uses. Diagnostic only.
    void auditBeamViewFactorSource(ViewFactorCalculator& calc,
                                   const std::vector<int>& receivers,
                                   const SparseVFOperator* vfr) const;
    // Build the sunlit-wall to shadowed-floor pairs, with the row normalization
    // of the radiosity. The rows come from the external matrix when
    // PTM_HMATRIX_VF_REPLACE is set, otherwise from sparse rows computed for the
    // receivers (ViewFactorCalculator::computeSubset())
    void buildBeamPairs();
    // Add the beamed correction for one step. For each pair,
    // flux[i] += eps_i (E_j + S_j) Fhat_ij (chi - 1), with E_j = eps_j sigma T_j^4
    // and S_j the scattered sunlight of PTM_BEAM_SOLAR (else 0). A receiver
    // whose flux becomes negative is set to 0. band_ir and band_vis, if given,
    // receive the same change by band (E_j to infrared, S_j to visible), so the
    // band results still sum to the total. Pass nullptr for a single-band run.
    void addBeamedFlux(const std::vector<double>& temperatures,
                       const std::vector<double>& solar_flux,
                       const std::array<double, 3>& sun_dir,
                       std::vector<double>& flux,
                       std::vector<double>* band_ir = nullptr,
                       std::vector<double>* band_vis = nullptr) const;
    // Read PTM_BEAM_SOLAR and PTM_SOLAR_ALBEDO, which also beam the scattered
    // sunlight of the walls. Called from activateBeaming().
    void configureSolarBeaming();
    // smith::evalChi() on chi_table_. 1 outside the domain of the table.
    float lookupChi(double cos_sun, double cos_e, double cos_psi) const;
    // Fill beam_emit_ for this step's Sun direction, one pass over the faces.
    // addBeamedFlux() and auditBeamEnergy() both read it.
    void fillEmitSteps(const std::vector<double>& temperatures,
                       const std::vector<double>& solar_flux,
                       const std::array<double, 3>& sun_dir) const;
};

} // namespace radiation
