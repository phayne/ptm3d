#pragma once

/**
 * @file radiosity_opencl.h
 * @brief OpenCL Jacobi solver for the radiosity equation on a sparse view-factor matrix.
 *
 * The view-factor matrix is held on the device in CSR form with float32 values and int32
 * indices. Each Jacobi iteration is one sparse matrix-vector product followed by a
 * per-face update. The CPU twin is RadiositySolver (radiation/radiation_exchange.cpp).
 */

#ifdef PTM_GPU_OPENCL

#include "opencl_config.h"
#include <vector>
#include <memory>
#include <string>
#include <cstdint>

namespace gpu {
namespace opencl {

/**
 * @brief Configuration for RadiosityOpenCLSolver.
 */
struct RadiosityOpenCLConfig {
    size_t work_group_size = 256;      // Work items per work group of the per-face kernels. Power of two (the max reduction halves it)
    int max_iterations = 100;          // Max Jacobi iterations
    double convergence_tolerance = 1e-4;  // Tolerance on max|dB| / max|B|, raised to 1e-6 if smaller (float32 floor)
    // Check convergence every N Jacobi iterations. 0 = auto, resolved per
    // matrix by resolveConvergenceCheckInterval() below. > 0 pins it.
    int convergence_check_interval = 0;
    bool warm_start = true;            // Start solve() from the previous solution. Not used by solveTwoBandFused()
    bool verbose = false;
};

/**
 * @brief Resolve the Jacobi convergence-check interval for one matrix.
 *
 * A convergence check costs one device-to-host round trip (a reduction kernel
 * and a blocking read of the per-work-group partial maxima). Checking less often
 * costs iterations the solve did not need, since the loop stops only at a
 * multiple of the interval. The rule compares the two costs for this matrix:
 * t_traversal = nnz / kSpmvThroughputNnzPerSec against t_check =
 * kConvergenceReadSeconds. It checks every iteration when t_traversal >= t_check
 * (nnz >= about 7.6e7) and every 10 iterations otherwise. The constants are
 * timings of the SpMV kernel and of one convergence read on a large CSR.
 * The interval depends on nnz only, not on wall-clock timing, so the iteration
 * count and the result are the same from run to run.
 *
 * @param configured `RadiosityOpenCLConfig::convergence_check_interval`. A value > 0 is returned unchanged.
 * @param nnz Stored non-zeros of the view-factor matrix on this device.
 * @return Iterations between convergence checks (>= 1).
 */
int resolveConvergenceCheckInterval(int configured, size_t nnz);

/**
 * @brief Jacobi solver for the radiosity equation on one OpenCL device.
 *
 * solve() iterates B = E + rho Q + rho N (F B) to convergence, where B is the
 * radiosity [W m^-2], E = eps sigma T^4 the thermal emission, rho the
 * reflectivity uploaded with the emissivity (1 - eps), Q the incident solar
 * flux, F the sparse view-factor matrix and N = diag(1/max(1, sum_j F_ij)) the
 * row normalization (uploadRowNorm()). It returns the absorbed indirect flux
 * eps N (F B). All device arithmetic is float32.
 *
 * Iteration stops when max|B_new - B_old| / max|B| < max(tol, 1e-6) (the
 * absolute change when max|B| <= 1e-10), tested every
 * resolveConvergenceCheckInterval() iterations. RadiositySolver::solveJacobi() uses the same quantity and guard
 * in float64, tests every iteration, does not floor the tolerance, and
 * cold-starts from E + rho Q where this solver cold-starts from E.
 */
class RadiosityOpenCLSolver {
public:
    /**
     * @brief Construct an uninitialized solver for n_faces faces.
     *
     * PTM_RAD_GPU_CHECK_INTERVAL, if set to an integer in [1, 1000000], replaces
     * config.convergence_check_interval and is announced. Other values are
     * ignored with a warning.
     *
     * @param n_faces Number of mesh faces
     * @param config Solver configuration
     */
    RadiosityOpenCLSolver(size_t n_faces, const RadiosityOpenCLConfig& config = RadiosityOpenCLConfig());

    ~RadiosityOpenCLSolver();

    // No copy
    RadiosityOpenCLSolver(const RadiosityOpenCLSolver&) = delete;
    RadiosityOpenCLSolver& operator=(const RadiosityOpenCLSolver&) = delete;

    /**
     * @brief Create the OpenCL context on the default device (a GPU if one is
     *        found), build the kernels and allocate the per-face buffers.
     * @return true if initialization succeeded
     */
    bool initialize();

    /**
     * @brief Same as initialize(), on a given enumerated device.
     *
     * RadiosityGPUDevicePool uses this to place one solver on each device.
     *
     * @param device_handle Device handle from OpenCLContext::enumerateGPUs().
     * @return true if initialization succeeded.
     */
    bool initialize(const OpenCLDeviceInfo& device_handle);

    /**
     * @brief Upload the CSR view-factor matrix with float32 values (call once at start).
     *
     * float32 is the device format, so the values go to the device directly
     * from the caller's array, with no host copy, on both the single-buffer and
     * the chunked path. A caller that holds float32 values (SparseVFOperator)
     * should use this overload rather than the float64 one. A matrix whose
     * values or column indices would exceed the per-buffer limit is split on
     * row boundaries into several device buffers.
     *
     * @param values Non-zero values of the view factor matrix (float32)
     * @param col_indices Column indices for each non-zero
     * @param row_ptrs Row pointers (size = n_faces + 1)
     * @throws std::runtime_error if not initialized, if an OpenCL call fails, or
     *         if one row alone exceeds the per-buffer limit.
     */
    void uploadViewFactors(
        const std::vector<float>& values,
        const std::vector<int>& col_indices,
        const std::vector<int64_t>& row_ptrs);

    /**
     * @brief Upload the CSR view-factor matrix with float64 values (ViewFactorMatrix).
     *
     * The values are narrowed to float32 on the host, for the whole matrix on the
     * single-buffer path (at most about 2 GB of float32) and one chunk at a time
     * on the chunked path, so a large matrix never has a second full copy in host
     * memory. Widening float32 values to call this overload gives the same device
     * values as the float32 overload, at extra cost.
     *
     * @param values Non-zero values of the view factor matrix (float64)
     * @param col_indices Column indices for each non-zero
     * @param row_ptrs Row pointers (size = n_faces + 1)
     * @throws std::runtime_error as for the float32 overload.
     */
    void uploadViewFactors(
        const std::vector<double>& values,
        const std::vector<int>& col_indices,
        const std::vector<int64_t>& row_ptrs);

    /**
     * @brief Upload the IR face properties (call once at start).
     *
     * The sizes are not checked. Pass n_faces entries in each vector.
     *
     * @param emissivity Emissivity for each face
     * @param reflectivity Reflectivity (1 - emissivity) for each face
     */
    void uploadFaceProperties(
        const std::vector<float>& emissivity,
        const std::vector<float>& reflectivity);

    /**
     * @brief Upload the view-factor row normalization (call once at start)
     *
     * row_norm[i] = 1 / max(1, sum_j F_ij) scales row i of F B inside every
     * Jacobi update and in the final absorbed flux, as RadiositySolver does on
     * the CPU, so rows with sum_j F_ij > 1 see the same operator on both paths.
     * Without this call the buffer holds its seed of 1.0 and F is used unscaled.
     *
     * @param row_norm Per-face 1/max(1, sum_j F_ij). Must have n_faces entries.
     * @throws std::runtime_error on a size mismatch.
     */
    void uploadRowNorm(const std::vector<float>& row_norm);

    /**
     * @brief Upload the visible-band face properties (call once at start).
     *
     * The band-separated solve runs the same operator F with two property pairs:
     * IR uses (eps, 1-eps) from uploadFaceProperties(), visible uses (1-A, A)
     * from this call. Holding the visible pair in its own device buffers lets
     * solveTwoBandFused() advance both bands in one CSR traversal. The first
     * call also allocates the visible band's state buffers, so a gray-only
     * caller does not pay for them.
     *
     * @param emissivity_vis Visible-band absorptivity 1 - A_i (n_faces entries).
     * @param reflectivity_vis Visible-band reflectivity A_i (n_faces entries).
     * @throws std::runtime_error on a size mismatch.
     */
    void uploadVisibleProperties(const std::vector<float>& emissivity_vis,
                                 const std::vector<float>& reflectivity_vis);

    /// True once uploadVisibleProperties() has run, i.e. solveTwoBandFused() is usable.
    bool hasVisibleProperties() const { return visible_properties_uploaded_; }

    /**
     * @brief Solve the gray radiosity equation for one timestep.
     *
     * Cold start B = E, or the previous solution when warm_start is set. An
     * empty matrix (nnz = 0) returns zero indirect flux.
     *
     * @param temperatures Surface temperatures [K] for all faces
     * @param solar_flux Incident solar flux [W m^-2] for all faces
     * @param indirect_flux_out Output: absorbed indirect flux eps N (F B) [W m^-2] for all faces
     * @throws std::runtime_error if the solver, the matrix or the face properties are not ready.
     */
    void solve(
        const std::vector<float>& temperatures,
        const std::vector<float>& solar_flux,
        std::vector<float>& indirect_flux_out);

    /**
     * @brief Band-separated (two-band) solve, both bands sharing each CSR traversal.
     *
     * Solves both bands with the same view-factor matrix and row normalization N:
     * B_ir = E + (1 - eps) N (F B_ir) with E = eps sigma T^4, and
     * B_vis = A Q + A N (F B_vis). It returns each band's absorbed indirect flux,
     * Q_ir = eps N (F B_ir) and Q_vis = (1 - A) N (F B_vis).
     *
     * While both bands iterate, one width-2 SpMV reads each CSR row once for both
     * dot products and one Jacobi launch advances both bands. A band that passes
     * the stopping test at a convergence check is frozen (its radiosity kept, its
     * matvec skipped) and the other finishes on the single-band SpMV. A timestep
     * costs max(iters_ir, iters_vis) + 1 traversals, against
     * (iters_ir + 1) + (iters_vis + 1) for two solve() calls.
     *
     * Per band the arithmetic equals two solve() calls with warm_start off (IR:
     * solar flux 0, visible: temperatures 0 and properties (1-A, A)): the same
     * cold start (B_ir = E, B_vis = 0), update expression, row-norm placement,
     * per-row summation order, stopping test and check interval.
     * test_two_band_rownorm (section B1f) checks that both routes give identical
     * float values. The CPU twin is
     * RadiositySolver::solveTwoBandJacobiFused(), which cold-starts the visible
     * band at A Q instead of 0. warm_start is not used here.
     *
     * @param temperatures Surface temperatures [K] (IR band source).
     * @param solar_flux Incident solar flux [W m^-2], already carrying any
     *        direct-beam source-albedo scaling the caller applies.
     * @param indirect_ir_out Output: absorbed indirect IR flux [W m^-2].
     * @param indirect_vis_out Output: absorbed indirect visible flux [W m^-2].
     * @throws std::runtime_error if uploadVisibleProperties() has not run.
     */
    void solveTwoBandFused(
        const std::vector<float>& temperatures,
        const std::vector<float>& solar_flux,
        std::vector<float>& indirect_ir_out,
        std::vector<float>& indirect_vis_out);

    /**
     * @brief Wait for all operations to complete
     */
    void synchronize();

    /**
     * @brief Jacobi iterations run by the last solve.
     *
     * After solveTwoBandFused() this is the visible band's count, which is what
     * the second of two solve() calls (IR, then visible) would report.
     */
    int getLastIterations() const { return last_iterations_; }

    /// Jacobi iterations the IR band ran in the last solveTwoBandFused().
    int getLastIterationsIR() const { return last_iterations_ir_; }
    /// Jacobi iterations the visible band ran in the last solveTwoBandFused().
    int getLastIterationsVis() const { return last_iterations_vis_; }

    /**
     * @brief CSR traversals (matvecs) dispatched by the last solve.
     *
     * On a large matrix the cost of a solve is the number of times the matrix is
     * read. That differs from the iteration count: every solve ends with one more
     * matvec to form the absorbed flux, and the fused two-band solve shares one
     * traversal between the bands while both iterate. Each logical matvec counts
     * once, however many chunk launches it takes.
     */
    long getLastTraversals() const { return last_traversals_; }

    /**
     * @brief Residual of the last solve at its last convergence check.
     *
     * max|dB| / max|B|, or max|dB| [W m^-2] under PTM_RAD_GPU_ABS_CRITERION.
     * After solveTwoBandFused(), the larger of the two bands.
     */
    double getLastResidual() const { return last_residual_; }

    /**
     * @brief Check if last solve converged (both bands, after solveTwoBandFused())
     */
    bool didConverge() const { return converged_; }

    /**
     * @brief Check if solver is ready
     */
    bool isReady() const { return initialized_; }

    /// Wall time [ms] of the last solve.
    float getLastSolveTimeMs() const { return last_solve_time_ms_; }

    /**
     * @brief Get device information
     */
    const OpenCLDeviceInfo& getDeviceInfo() const;

private:
    // Create OpenCL buffers
    void createBuffers();

    // Build kernel program
    void buildKernels();

    // Release resources
    void release();

    // Shared implementation of both uploadViewFactors() overloads. ValueT is
    // float (the device format, written from the caller's array) or double
    // (narrowed on the host, as described on the public overload). Defined in
    // the .cpp, and both instantiations are used only there.
    template <typename ValueT>
    void uploadViewFactorsT(const std::vector<ValueT>& values,
                            const std::vector<int>& col_indices,
                            const std::vector<int64_t>& row_ptrs);

    // Build the chunked CSR sub-buffers when the matrix exceeds the per-buffer
    // budget. Throws if a single row exceeds the budget. float32 values are
    // written to each chunk buffer from the caller's array, float64 values are
    // narrowed one chunk at a time.
    template <typename ValueT>
    void buildChunkedCsrT(const std::vector<ValueT>& values,
                          const std::vector<int>& col_indices,
                          const std::vector<int64_t>& row_ptrs,
                          size_t max_chunk_nnz);

    // Enqueue y = F * x with the CSR-vector kernel (64 work items per row), on
    // the single-buffer or the chunked path. global_size and local_size are not
    // used. Counts one traversal.
    void enqueueSpMV(cl_mem x, cl_mem y, size_t global_size, size_t local_size);

    // Enqueue y1 = F * x1 and y2 = F * x2 in one width-2 traversal, on the
    // single-buffer or the chunked path. Per band the per-row stride and tree
    // reduction are those of enqueueSpMV(), so each output equals the
    // single-band kernel's. Counts one traversal.
    void enqueueSpMV2(cl_mem x1, cl_mem x2, cl_mem y1, cl_mem y2);

    // Allocate the visible band's state and property buffers and the all-zero
    // cold-start buffer. Called from uploadVisibleProperties() so a gray-only
    // caller does not pay for them. Idempotent.
    void createTwoBandBuffers();

    // Reduce the first `n_segments` segments of the residual scratch in one
    // kernel launch and one device-to-host read, and write their maxima to
    // out[0, n_segments). Each segment starts on a work-group boundary, so each
    // maximum equals the reduction of that quantity's own n_faces-long array.
    //   n_segments = 2 : gray / single band  (|dB|, |B|)
    //   n_segments = 4 : fused two-band      (|dB_ir|, |B_ir|, |dB_vis|, |B_vis|)
    void computeScratchMaxima(int n_segments, double* out);

public:
    /**
     * @brief Time the SpMV kernel alone (single-buffer path only).
     *
     * Runs the kernel n_reps times back to back between two clFinish calls,
     * with the uploaded CSR and buf_radiosity_ as x. Scalar mode uses one work
     * item per row, vector mode 64 work items per row (coalesced). It throws
     * rather than launch because OpenCL accepts null cl_mem kernel arguments,
     * and the kernels would then run against null buffers without an error.
     *
     * @param n_reps Kernel launches timed.
     * @param mode 0 for the scalar kernel, otherwise the vector kernel.
     * @return Total time of the n_reps launches [ms].
     * @throws std::runtime_error after a chunked upload or with no CSR resident.
     */
    double benchmarkSpMV(int n_reps, int mode);
private:

    // Release the chunked CSR sub-buffers and reset the chunked state.
    void releaseChunkBuffers();

    size_t n_faces_;
    size_t nnz_;  // Number of non-zeros in view factor matrix
    RadiosityOpenCLConfig config_;

    // OpenCL context
    std::unique_ptr<OpenCLContext> context_;

    // OpenCL program and kernels
    cl_program program_ = nullptr;
    cl_kernel spmv_kernel_ = nullptr;           // Scalar CSR SpMV (one work item per row), used by benchmarkSpMV only
    cl_kernel spmv_vector_kernel_ = nullptr;    // CSR-Vector SpMV (one work group of 64 per row)
    cl_kernel max_reduction_kernel_ = nullptr;  // Parallel max reduction
    cl_kernel jacobi_kernel_ = nullptr;         // Jacobi update
    cl_kernel emission_kernel_ = nullptr;       // Compute thermal emission
    cl_kernel solar_source_kernel_ = nullptr;   // Compute reflected solar
    cl_kernel indirect_flux_kernel_ = nullptr;  // Compute absorbed indirect flux
    cl_kernel spmv_chunk_kernel_ = nullptr;     // Chunked scalar CSR SpMV. Built but not launched
    cl_kernel spmv_vector_chunk_kernel_ = nullptr;  // Chunked CSR-Vector SpMV (coalesced)
    cl_kernel spmv_vector2_kernel_ = nullptr;       // Width-2 CSR-Vector SpMV (both bands)
    cl_kernel spmv_vector2_chunk_kernel_ = nullptr; // Width-2 chunked CSR-Vector SpMV
    cl_kernel jacobi2_kernel_ = nullptr;            // Fused two-band Jacobi update
    cl_kernel indirect_flux2_kernel_ = nullptr;     // Fused two-band absorbed flux

    // CSR matrix buffers (view factors)
    cl_mem buf_csr_values_ = nullptr;      // float [nnz]
    cl_mem buf_csr_col_indices_ = nullptr; // int [nnz]
    cl_mem buf_csr_row_ptrs_ = nullptr;    // int [n_faces + 1]

    // Chunked CSR, used only when a single values or col_indices buffer would
    // exceed the per-buffer budget (at most 2.0e9 bytes). The matrix is split on row
    // boundaries into sub-buffers below the budget, and the SpMV runs one launch
    // per chunk. Otherwise csr_chunks_ is empty and the single buffers above are used.
    struct CsrChunk {
        cl_mem values = nullptr;      // float [nnz_chunk]  (chunk-local)
        cl_mem col_indices = nullptr; // int [nnz_chunk]    (GLOBAL column indices)
        cl_mem row_ptrs = nullptr;    // int [n_rows+1]     (chunk-local, starts at 0)
        int row_offset = 0;           // global row index of this chunk's first row
        int n_rows = 0;               // rows owned by this chunk
        size_t nnz = 0;               // non-zeros in this chunk
    };
    std::vector<CsrChunk> csr_chunks_;
    bool use_chunked_csr_ = false;

    // State buffers
    cl_mem buf_radiosity_ = nullptr;       // float [n_faces] - current radiosity
    cl_mem buf_radiosity_new_ = nullptr;   // float [n_faces] - next iteration
    cl_mem buf_F_B_ = nullptr;             // float [n_faces] - SpMV result (F * B)

    // Input/output buffers
    cl_mem buf_temperatures_ = nullptr;    // float [n_faces]
    cl_mem buf_solar_flux_ = nullptr;      // float [n_faces]
    cl_mem buf_emission_ = nullptr;        // float [n_faces] - epsilon * sigma * T^4
    cl_mem buf_solar_source_ = nullptr;    // float [n_faces] - rho Q (solve), A Q (solveTwoBandFused)
    cl_mem buf_indirect_flux_ = nullptr;   // float [n_faces] - output

    // Face property buffers
    cl_mem buf_emissivity_ = nullptr;      // float [n_faces]
    cl_mem buf_reflectivity_ = nullptr;    // float [n_faces]
    cl_mem buf_row_norm_ = nullptr;        // float [n_faces] - 1/max(1, sum_j F_ij), seeded to 1

    // Visible-band state, allocated only when uploadVisibleProperties() runs
    // (createTwoBandBuffers). The IR band uses the gray buffers above.
    cl_mem buf_radiosity_vis_ = nullptr;      // float [n_faces]
    cl_mem buf_radiosity_vis_new_ = nullptr;  // float [n_faces]
    cl_mem buf_F_B_vis_ = nullptr;            // float [n_faces]
    cl_mem buf_emissivity_vis_ = nullptr;     // float [n_faces] - 1 - A
    cl_mem buf_reflectivity_vis_ = nullptr;   // float [n_faces] - A
    cl_mem buf_indirect_flux_vis_ = nullptr;  // float [n_faces]
    // All-zero buffer, written once with clEnqueueWriteBuffer and copied into
    // the visible radiosity at each cold start. clEnqueueFillBuffer is not used:
    // under Apple's OpenCL 1.2 on AMD GPUs it can return CL_SUCCESS and leave
    // arbitrary values in the buffer (scripts/check_no_fill_buffer.py rejects
    // the call).
    cl_mem buf_zeros_ = nullptr;              // float [n_faces], all 0.0f

    // Residual scratch, allocated for every solver in createBuffers():
    //   gray / single band : [0*seg,1*seg) |dB|      [1*seg,2*seg) |B|
    //   fused two-band     : + [2*seg,3*seg) |dB_vis| [3*seg,4*seg) |B_vis|
    // seg = n_reduction_groups_ * work_group_size >= n_faces, so every segment
    // starts on a work-group boundary and one reduction launch over the segments
    // in use yields every maximum with one device-to-host read. The
    // [n_faces, seg) tail of each segment is zeroed at creation and never
    // written, and every entry is >= 0, so the tail does not change a maximum.
    // |B| is reduced in the same launch as |dB|, so the relative stopping test
    // costs no extra read.
    cl_mem buf_resid_scratch_ = nullptr;   // float [4 * seg]
    cl_mem buf_partial_max4_ = nullptr;    // float [4 * n_reduction_groups_]
    size_t band_segment_ = 0;              // seg

    // Convergence checking
    size_t n_reduction_groups_ = 0;        // Number of work groups for reduction

    bool initialized_ = false;
    bool view_factors_uploaded_ = false;
    bool properties_uploaded_ = false;
    bool visible_properties_uploaded_ = false;
    bool has_previous_solution_ = false;  // buf_radiosity_ holds a solution to warm-start from

    // Convergence tracking
    int last_iterations_ = 0;
    int last_iterations_ir_ = 0;
    int last_iterations_vis_ = 0;
    long last_traversals_ = 0;   // CSR matvecs dispatched by the last solve
    double last_residual_ = 0.0;
    bool converged_ = false;
    float last_solve_time_ms_ = 0.0f;
    // Announce the resolved check interval once per solver (per device in a
    // pool), not once per timestep.
    bool logged_check_interval_ = false;
};

/**
 * @brief OpenCL C source of the radiosity kernels, compiled at run time.
 *
 * This embedded string is the only kernel text the solver compiles.
 * radiosity_kernels.cl in the source tree is not loaded by any code and does
 * not match this string.
 */
std::string getRadiosityKernelSource();

}  // namespace opencl
}  // namespace gpu

#endif  // PTM_GPU_OPENCL
