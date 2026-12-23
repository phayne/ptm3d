/**
 * @file radiosity_opencl.cpp
 * @brief RadiosityOpenCLSolver and its embedded OpenCL kernels.
 */

#ifdef PTM_GPU_OPENCL

#include "radiosity_opencl.h"
#include "gpu_dispatch_log.h"
#include <chrono>
#include <fstream>
#include <sstream>
#include <chrono>
#include <type_traits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <atomic>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "../constants/stefan_boltzmann.h"  // ptm::kStefanBoltzmann

namespace gpu {
namespace opencl {

// Embedded kernel source for radiosity solver
std::string getRadiosityKernelSource() {
    return R"CL_SOURCE(
/*
 * OpenCL kernels of the GPU radiosity solver.
 *
 * Jacobi iteration for the radiosity B = E + rho Q + rho N (F B) [W m^-2], with E the
 * thermal emission, Q the solar flux on the facet, rho the facet reflectance, F the
 * view-factor matrix in CSR form and N = diag(1/max(1, sum_j F_ij)) the row
 * normalization. The absorbed indirect flux is alpha N (F B), with alpha the
 * absorptivity of the band. Every per-facet array is float32 of length n_faces, and
 * the CSR indices are int32. The CPU twins are RadiositySolver::solveJacobi() and
 * RadiositySolver::solveTwoBandJacobiFused().
 */

// Stefan-Boltzmann constant [W m^-2 K^-4]. OpenCL C cannot include the C++ header,
// so the static_assert after getRadiosityKernelSource() checks this value against
// ptm::kStefanBoltzmann.
#define SIGMA_SB 5.670374419e-8f

/**
 * @brief Scalar CSR product y = F x, one work item per row.
 *
 * Work items of one wavefront wait for the longest row among them. The host
 * launches this kernel only from benchmarkSpMV().
 *
 * @param values      View factors F_ij of the nonzeros [nnz]
 * @param col_indices Column j of each nonzero, in [0, n_rows) [nnz]
 * @param row_ptrs    Row pointers, row i holds entries [row_ptrs[i], row_ptrs[i+1]) [n_rows + 1]
 * @param x           Input vector [n_rows], the radiosity [W m^-2] when called
 *                     from the solver
 * @param y           Output y_i = sum_j F_ij x_j [n_rows]
 * @param n_rows      Number of rows (facets)
 */
__kernel void spmv_kernel(
    __global const float* values,
    __global const int* col_indices,
    __global const int* row_ptrs,
    __global const float* x,
    __global float* y,
    int n_rows)
{
    int row = get_global_id(0);
    if (row >= n_rows) return;

    int row_start = row_ptrs[row];
    int row_end = row_ptrs[row + 1];

    float sum = 0.0f;
    for (int j = row_start; j < row_end; ++j) {
        sum += values[j] * x[col_indices[j]];
    }
    y[row] = sum;
}

/**
 * @brief Scalar CSR product y = F x over one row chunk of a split matrix.
 *
 * A matrix too large for one buffer is split on row boundaries, so that the values
 * and col_indices buffers of each chunk stay within the per-buffer budget (at most
 * 2.0e9 bytes, below the 2^31-byte limit of a device with 32-bit addressing). Same
 * per-row summation order as spmv_kernel. The host builds this kernel but does not launch it.
 *
 * @param values       View factors of the chunk's nonzeros [chunk nnz]
 * @param col_indices  Global column indices into x, in [0, n_faces) [chunk nnz]
 * @param row_ptrs     Chunk-local row pointers, starting at 0 [n_rows_chunk + 1]
 * @param x            Full input vector [n_faces]
 * @param y            Full output vector, rows [row_offset, row_offset + n_rows_chunk)
 *                     written [n_faces]
 * @param row_offset   Global index of the chunk's first row
 * @param n_rows_chunk Number of rows in the chunk
 */
__kernel void spmv_chunk_kernel(
    __global const float* values,
    __global const int* col_indices,
    __global const int* row_ptrs,
    __global const float* x,
    __global float* y,
    int row_offset,
    int n_rows_chunk)
{
    int lr = get_global_id(0);
    if (lr >= n_rows_chunk) return;

    int row_start = row_ptrs[lr];
    int row_end = row_ptrs[lr + 1];

    float sum = 0.0f;
    for (int j = row_start; j < row_end; ++j) {
        sum += values[j] * x[col_indices[j]];
    }
    y[row_offset + lr] = sum;
}

/**
 * @brief CSR-vector product y = F x over one row chunk, one work group per row.
 *
 * The chunked form of spmv_vector_kernel, with the same stride and tree reduction
 * per row. The host launches one 64-wide work group per chunk row, once per chunk,
 * when the matrix is split (see spmv_chunk_kernel for the chunk layout).
 *
 * @param values       View factors of the chunk's nonzeros [chunk nnz]
 * @param col_indices  Global column indices into x, in [0, n_faces) [chunk nnz]
 * @param row_ptrs     Chunk-local row pointers [n_rows_chunk + 1]
 * @param x            Full input vector [n_faces]
 * @param y            Full output vector [n_faces]
 * @param row_offset   Global index of the chunk's first row
 * @param n_rows_chunk Number of rows in the chunk
 * @param shared_sum   Local memory, one float per work item
 */
__kernel void spmv_vector_chunk_kernel(
    __global const float* values,
    __global const int* col_indices,
    __global const int* row_ptrs,   /* chunk-local, starts at 0 */
    __global const float* x,        /* full radiosity [n_faces] */
    __global float* y,              /* full output [n_faces] */
    int row_offset,
    int n_rows_chunk,
    __local float* shared_sum)
{
    int lr = get_group_id(0);
    int lid = get_local_id(0);
    int warp = get_local_size(0);
    if (lr >= n_rows_chunk) return;

    int row_start = row_ptrs[lr];
    int row_end = row_ptrs[lr + 1];

    float sum = 0.0f;
    for (int j = row_start + lid; j < row_end; j += warp) {
        sum += values[j] * x[col_indices[j]];
    }
    shared_sum[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = warp / 2; s > 0; s >>= 1) {
        if (lid < s) shared_sum[lid] += shared_sum[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) y[row_offset + lr] = shared_sum[0];
}

/**
 * @brief CSR-vector product y = F x, one work group per row.
 *
 * The work items of a group stride the row, so neighboring work items read
 * neighboring nonzeros, and a tree reduction in local memory adds their partial
 * sums. The host launches 64 work items per row on every device. The halving loop
 * needs a power-of-two local size. The summation order differs from spmv_kernel's,
 * so the two kernels agree to float32 round-off.
 *
 * @param values      View factors F_ij of the nonzeros [nnz]
 * @param col_indices Column j of each nonzero, in [0, n_rows) [nnz]
 * @param row_ptrs    Row pointers [n_rows + 1]
 * @param x           Input vector [n_rows], the radiosity [W m^-2] when called
 *                     from the solver
 * @param y           Output y_i = sum_j F_ij x_j [n_rows]
 * @param n_rows      Number of rows (facets)
 * @param shared_sum  Local memory, one float per work item
 */
__kernel void spmv_vector_kernel(
    __global const float* values,
    __global const int* col_indices,
    __global const int* row_ptrs,
    __global const float* x,
    __global float* y,
    int n_rows,
    __local float* shared_sum)
{
    int row = get_group_id(0);
    int lid = get_local_id(0);
    int warp_size = get_local_size(0);

    if (row >= n_rows) return;

    int row_start = row_ptrs[row];
    int row_end = row_ptrs[row + 1];

    float sum = 0.0f;
    for (int j = row_start + lid; j < row_end; j += warp_size) {
        sum += values[j] * x[col_indices[j]];
    }

    shared_sum[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = warp_size / 2; s > 0; s >>= 1) {
        if (lid < s) {
            shared_sum[lid] += shared_sum[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        y[row] = shared_sum[0];
    }
}

/**
 * @brief CSR-vector products y1 = F x1 and y2 = F x2 in one pass over the matrix.
 *
 * The IR and visible bands of a band-separated solve share F and differ only in
 * their sources and reflectances. Each nonzero (column, value) is read once and
 * used for both products. Per vector the stride and the tree reduction are those
 * of spmv_vector_kernel. The host launches 64 work items per row.
 *
 * @param values      View factors F_ij of the nonzeros [nnz]
 * @param col_indices Column j of each nonzero, in [0, n_rows) [nnz]
 * @param row_ptrs    Row pointers [n_rows + 1]
 * @param x1          IR radiosity [W m^-2] [n_rows]
 * @param x2          Visible radiosity [W m^-2] [n_rows]
 * @param y1          Output F x1 [n_rows]
 * @param y2          Output F x2 [n_rows]
 * @param n_rows      Number of rows (facets)
 * @param shared      Local memory of 2 L floats for local size L, partial sums of
 *                    x1 in [0, L) and of x2 in [L, 2 L)
 */
__kernel void spmv_vector2_kernel(
    __global const float* values,
    __global const int* col_indices,
    __global const int* row_ptrs,
    __global const float* x1,
    __global const float* x2,
    __global float* y1,
    __global float* y2,
    int n_rows,
    __local float* shared)
{
    int row = get_group_id(0);
    int lid = get_local_id(0);
    int warp_size = get_local_size(0);

    if (row >= n_rows) return;

    int row_start = row_ptrs[row];
    int row_end = row_ptrs[row + 1];

    float sum1 = 0.0f;
    float sum2 = 0.0f;
    for (int j = row_start + lid; j < row_end; j += warp_size) {
        float v = values[j];
        int c = col_indices[j];
        sum1 += v * x1[c];
        sum2 += v * x2[c];
    }

    shared[lid] = sum1;
    shared[warp_size + lid] = sum2;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = warp_size / 2; s > 0; s >>= 1) {
        if (lid < s) {
            shared[lid] += shared[lid + s];
            shared[warp_size + lid] += shared[warp_size + lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        y1[row] = shared[0];
        y2[row] = shared[warp_size];
    }
}

/**
 * @brief CSR-vector products y1 = F x1 and y2 = F x2 over one row chunk.
 *
 * The two-vector form of spmv_vector_chunk_kernel. The chunk layout is that of
 * spmv_chunk_kernel, and the arithmetic per vector is that of spmv_vector2_kernel.
 * Each chunk writes its own rows of y1 and y2.
 *
 * @param values       View factors of the chunk's nonzeros [chunk nnz]
 * @param col_indices  Global column indices, in [0, n_faces) [chunk nnz]
 * @param row_ptrs     Chunk-local row pointers [n_rows_chunk + 1]
 * @param x1, x2       Full IR and visible radiosity [W m^-2] [n_faces]
 * @param y1, y2       Full outputs F x1 and F x2 [n_faces]
 * @param row_offset   Global index of the chunk's first row
 * @param n_rows_chunk Number of rows in the chunk
 * @param shared       Local memory of 2 L floats for local size L
 */
__kernel void spmv_vector2_chunk_kernel(
    __global const float* values,
    __global const int* col_indices,
    __global const int* row_ptrs,   /* chunk-local, starts at 0 */
    __global const float* x1,       /* full radiosity [n_faces] */
    __global const float* x2,
    __global float* y1,             /* full output [n_faces] */
    __global float* y2,
    int row_offset,
    int n_rows_chunk,
    __local float* shared)          /* 2 * warp floats */
{
    int lr = get_group_id(0);
    int lid = get_local_id(0);
    int warp = get_local_size(0);
    if (lr >= n_rows_chunk) return;

    int row_start = row_ptrs[lr];
    int row_end = row_ptrs[lr + 1];

    float sum1 = 0.0f;
    float sum2 = 0.0f;
    for (int j = row_start + lid; j < row_end; j += warp) {
        float v = values[j];
        int c = col_indices[j];
        sum1 += v * x1[c];
        sum2 += v * x2[c];
    }
    shared[lid] = sum1;
    shared[warp + lid] = sum2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = warp / 2; s > 0; s >>= 1) {
        if (lid < s) {
            shared[lid] += shared[lid + s];
            shared[warp + lid] += shared[warp + lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        y1[row_offset + lr] = shared[0];
        y2[row_offset + lr] = shared[warp];
    }
}

/**
 * @brief Maximum of each work group's entries of input[0, n).
 *
 * Work group g writes the maximum of its entries to partial_max[g], and the host
 * takes the maximum over the partials of each segment (computeScratchMaxima()).
 * A segment of the residual scratch spans whole work groups, so no group mixes
 * two segments. Every input is an absolute value, so a padding 0 leaves the maximum
 * unchanged. The host launches exactly n work items, and the [n_faces, seg) tail of
 * each segment holds zeros it wrote when it allocated the scratch, since the Jacobi
 * kernels never write there. The halving loop needs a power-of-two local size.
 *
 * @param input       Residual scratch, absolute values [n]
 * @param partial_max One maximum per work group [number of groups]
 * @param n           Number of entries, the segments reduced times seg
 * @param shared      Local memory, one float per work item
 * @note fmax returns the other operand when one is NaN, and the program is built
 *       with -cl-fast-relaxed-math, so a NaN entry can be lost from the maximum.
 */
__kernel void max_reduction_kernel(
    __global const float* input,
    __global float* partial_max,
    int n,
    __local float* shared)
{
    int gid = get_global_id(0);
    int lid = get_local_id(0);
    int wg_size = get_local_size(0);
    int group_id = get_group_id(0);

    float val = (gid < n) ? input[gid] : 0.0f;
    shared[lid] = val;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = wg_size / 2; s > 0; s >>= 1) {
        if (lid < s) {
            shared[lid] = fmax(shared[lid], shared[lid + s]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        partial_max[group_id] = shared[0];
    }
}

/**
 * @brief Thermal emission E_i = eps_i sigma T_i^4 [W m^-2].
 *
 * T^4 is formed as (T^2)^2 in float32, as RadiositySolver::computeThermalEmission()
 * does in float64. The unfused visible solve passes zero temperatures, so its
 * emission is 0.
 *
 * @param temperatures Facet temperatures [K] [n_faces]
 * @param emissivity   Facet emissivity eps [n_faces]
 * @param emission     Output E [W m^-2] [n_faces]
 * @param n_faces      Number of facets
 */
__kernel void emission_kernel(
    __global const float* temperatures,
    __global const float* emissivity,
    __global float* emission,
    int n_faces)
{
    int i = get_global_id(0);
    if (i >= n_faces) return;

    float T = temperatures[i];
    float T2 = T * T;
    float T4 = T2 * T2;
    emission[i] = emissivity[i] * SIGMA_SB * T4;
}

/**
 * @brief Scattered solar source S_i = rho_i Q_i [W m^-2].
 *
 * rho is the reflectance the host passes: 1 - eps in the gray solve, the visible
 * Bond albedo A in the band-separated solve. In the band-separated solve the host
 * scales Q by A_src/A when a separate direct-beam albedo A_src applies.
 *
 * @param solar_flux   Solar flux on each facet, Q [W m^-2] [n_faces]
 * @param reflectivity Reflectance rho [n_faces]
 * @param solar_source Output S [W m^-2] [n_faces]
 * @param n_faces      Number of facets
 */
__kernel void solar_source_kernel(
    __global const float* solar_flux,
    __global const float* reflectivity,
    __global float* solar_source,
    int n_faces)
{
    int i = get_global_id(0);
    if (i >= n_faces) return;

    solar_source[i] = reflectivity[i] * solar_flux[i];
}

/**
 * @brief One Jacobi update of the radiosity, B_new = E + S + rho N (F B_old) [W m^-2].
 *
 * F_B = F B_old comes from the SpMV launched before this kernel. The row
 * normalization N_i = row_norm[i] = 1/max(1, sum_j F_ij) scales it on every
 * update, as in RadiositySolver::solveJacobi(). On fine or concave meshes some
 * estimated rows sum to more than 1, and without N the iteration gain can exceed 1.
 * Rows that sum to 1 or less carry 1.0f, which leaves F B unchanged. The kernel
 * writes |B_new - B_old| to resid_scratch[i] and |B_new| to resid_scratch[seg + i],
 * so one max_reduction_kernel launch gives max|dB| and max|B| for the host's
 * stopping test (radiosityStopTest(), relative by default).
 *
 * @param emission      Thermal emission E [W m^-2] [n_faces]
 * @param solar_source  Scattered solar source S [W m^-2] [n_faces]
 * @param reflectivity  Reflectance rho: 1 - eps (gray and IR solves), A (unfused
 *                      visible solve) [n_faces]
 * @param F_B           Product F B_old [W m^-2] [n_faces]
 * @param row_norm      Row normalization N [n_faces]
 * @param radiosity_old Previous iterate B_old [W m^-2] [n_faces]
 * @param radiosity_new Output B_new [W m^-2] [n_faces]
 * @param resid_scratch Residual scratch, two segments of seg floats used [4 seg]
 * @param seg           Segment length, n_faces rounded up to a multiple of the
 *                      reduction work-group size
 * @param n_faces       Number of facets
 * @note Change together with jacobi2_kernel and the CPU solveJacobi().
 */
__kernel void jacobi_kernel(
    __global const float* emission,
    __global const float* solar_source,
    __global const float* reflectivity,
    __global const float* F_B,
    __global const float* row_norm,
    __global const float* radiosity_old,
    __global float* radiosity_new,
    __global float* resid_scratch,
    int seg,
    int n_faces)
{
    int i = get_global_id(0);
    if (i >= n_faces) return;

    float B_new = emission[i] + solar_source[i] + reflectivity[i] * (row_norm[i] * F_B[i]);
    radiosity_new[i] = B_new;
    float diff = B_new - radiosity_old[i];
    resid_scratch[i] = (diff >= 0.0f) ? diff : -diff;
    resid_scratch[seg + i] = (B_new >= 0.0f) ? B_new : -B_new;
}

/**
 * @brief One Jacobi update of both bands of the band-separated solve.
 *
 * B_ir_new = E + (1 - eps) N (F B_ir) and B_vis_new = A Q + A N (F B_vis) [W m^-2].
 * Per band this is the jacobi_kernel update with that band's source and
 * reflectance, without the zero solar term of the IR band and the zero emission
 * of the visible band. Bit 0 of active_mask selects the IR band and bit 1 the
 * visible band. The host clears a band's bit once its stopping test passes, as
 * RadiositySolver::solveTwoBandJacobiFused() stops updating a converged band.
 * The kernel then writes neither that band's radiosity nor its scratch segments,
 * and the band keeps its last iterate.
 *
 * @param ir_source    IR source E [W m^-2] [n_faces]
 * @param ir_refl      IR reflectance 1 - eps [n_faces]
 * @param ir_F_B       Product F B_ir [W m^-2] [n_faces]
 * @param vis_source   Visible source A Q [W m^-2] [n_faces]
 * @param vis_refl     Visible reflectance A [n_faces]
 * @param vis_F_B      Product F B_vis [W m^-2] [n_faces]
 * @param row_norm     Row normalization N [n_faces]
 * @param B_ir_old     Previous IR iterate [W m^-2] [n_faces]
 * @param B_ir_new     Output IR iterate [W m^-2] [n_faces]
 * @param B_vis_old    Previous visible iterate [W m^-2] [n_faces]
 * @param B_vis_new    Output visible iterate [W m^-2] [n_faces]
 * @param band_scratch Residual scratch, |dB_ir|, |B_ir|, |dB_vis| and |B_vis| in four
 *                     segments of seg floats, reduced by one max_reduction_kernel
 *                     launch [4 seg]
 * @param seg          Segment length, as in jacobi_kernel
 * @param active_mask  Bands to update, bit 0 IR and bit 1 visible
 * @param n_faces      Number of facets
 * @note Change together with jacobi_kernel and the CPU solveTwoBandJacobiFused().
 */
__kernel void jacobi2_kernel(
    __global const float* ir_source,      /* E = eps sigma T^4 */
    __global const float* ir_refl,        /* 1 - eps */
    __global const float* ir_F_B,
    __global const float* vis_source,     /* A * Q_solar */
    __global const float* vis_refl,       /* A */
    __global const float* vis_F_B,
    __global const float* row_norm,
    __global const float* B_ir_old,
    __global float* B_ir_new,
    __global const float* B_vis_old,
    __global float* B_vis_new,
    __global float* band_scratch,
    int seg,
    int active_mask,
    int n_faces)
{
    int i = get_global_id(0);
    if (i >= n_faces) return;

    float nrm = row_norm[i];

    if (active_mask & 1) {
        float b = ir_source[i] + ir_refl[i] * (nrm * ir_F_B[i]);
        B_ir_new[i] = b;
        float d = b - B_ir_old[i];
        band_scratch[i] = (d >= 0.0f) ? d : -d;
        band_scratch[seg + i] = (b >= 0.0f) ? b : -b;
    }
    if (active_mask & 2) {
        float b = vis_source[i] + vis_refl[i] * (nrm * vis_F_B[i]);
        B_vis_new[i] = b;
        float d = b - B_vis_old[i];
        band_scratch[2 * seg + i] = (d >= 0.0f) ? d : -d;
        band_scratch[3 * seg + i] = (b >= 0.0f) ? b : -b;
    }
}

/**
 * @brief Absorbed indirect flux of both bands [W m^-2].
 *
 * Q_ir = eps N (F B_ir) and Q_vis = (1 - A) N (F B_vis), the indirect_flux_kernel
 * product for each band, from one final two-vector SpMV. The caller adds the two
 * bands.
 *
 * @param ir_absorb  IR absorptivity eps [n_faces]
 * @param ir_F_B     Product F B_ir of the final IR radiosity [W m^-2] [n_faces]
 * @param vis_absorb Visible absorptivity 1 - A [n_faces]
 * @param vis_F_B    Product F B_vis of the final visible radiosity [W m^-2] [n_faces]
 * @param row_norm   Row normalization N [n_faces]
 * @param ir_out     Output Q_ir [W m^-2] [n_faces]
 * @param vis_out    Output Q_vis [W m^-2] [n_faces]
 * @param n_faces    Number of facets
 */
__kernel void indirect_flux2_kernel(
    __global const float* ir_absorb,   /* eps */
    __global const float* ir_F_B,
    __global const float* vis_absorb,  /* 1 - A */
    __global const float* vis_F_B,
    __global const float* row_norm,
    __global float* ir_out,
    __global float* vis_out,
    int n_faces)
{
    int i = get_global_id(0);
    if (i >= n_faces) return;

    float nrm = row_norm[i];
    ir_out[i]  = ir_absorb[i]  * (nrm * ir_F_B[i]);
    vis_out[i] = vis_absorb[i] * (nrm * vis_F_B[i]);
}

/**
 * @brief Absorbed indirect flux Q_ind = alpha N (F B) [W m^-2].
 *
 * F_B is F times the final radiosity. alpha is the emissivity eps in the gray and
 * IR solves (Kirchhoff's law) and 1 - A in the unfused visible solve. N is the
 * row normalization of jacobi_kernel, applied here, so the host does not apply it
 * again.
 *
 * @param emissivity    Absorptivity alpha of the band [n_faces]
 * @param F_B           Product F B [W m^-2] [n_faces]
 * @param row_norm      Row normalization N [n_faces]
 * @param indirect_flux Output Q_ind [W m^-2] [n_faces]
 * @param n_faces       Number of facets
 * @note Change together with indirect_flux2_kernel and the absorbed-flux loop of
 *       RadiositySolver::solve().
 */
__kernel void indirect_flux_kernel(
    __global const float* emissivity,
    __global const float* F_B,
    __global const float* row_norm,
    __global float* indirect_flux,
    int n_faces)
{
    int i = get_global_id(0);
    if (i >= n_faces) return;

    indirect_flux[i] = emissivity[i] * (row_norm[i] * F_B[i]);
}
)CL_SOURCE";
}

static_assert(ptm::kStefanBoltzmann == 5.670374419e-8,
              "ptm::kStefanBoltzmann changed. Update the `#define SIGMA_SB` in "
              "getRadiosityKernelSource(), then update this assert.");

// Constants of resolveConvergenceCheckInterval() (see its header). They set the
// iteration count, and therefore the result, of every auto-interval solve, so a
// change to either changes results on matrices near the threshold.
namespace {
// SpMV throughput of the Jacobi traversal [nnz s^-1], from a timing of a
// 4.95e8-nnz CSR at 24.2 ms per traversal.
constexpr double kSpmvThroughputNnzPerSec = 2.05e10;
// Upper bound on one device-to-host convergence read [s]: the whole fixed
// per-solve cost of the same timing, which includes one read.
constexpr double kConvergenceReadSeconds = 3.7e-3;
// Interval used when a traversal costs less than a check.
constexpr int kCheapTraversalInterval = 10;
}  // namespace

int resolveConvergenceCheckInterval(int configured, size_t nnz) {
    if (configured > 0) return configured;   // pinned by the caller
    const double t_traversal = static_cast<double>(nnz) / kSpmvThroughputNnzPerSec;
    return (t_traversal >= kConvergenceReadSeconds) ? 1 : kCheapTraversalInterval;
}

namespace {
// Lower bound on the relative tolerance. B_new and |B_new - B_old| are float32:
// near B = 1e3 W m^-2 one ulp is 6.1e-5 W m^-2, so max|dB| / max|B| cannot
// resolve below about 6e-8. The floor sits more than an order of magnitude above that.
constexpr double kFloat32RelResidualFloor = 1e-6;

/**
 * @brief True when PTM_RAD_GPU_ABS_CRITERION is set (read once, announced once).
 *
 * The variable selects the absolute stopping test max|dB| < max(tol, 1e-5)
 * [W m^-2] in place of the relative one. It is a diagnostic for comparing the two
 * tests on one binary, not a physics option.
 */
bool useLegacyAbsoluteCriterion() {
    static const bool on = []() {
        if (!std::getenv("PTM_RAD_GPU_ABS_CRITERION")) return false;
        std::cout << "  [Radiosity GPU] PTM_RAD_GPU_ABS_CRITERION set: using the LEGACY "
                     "ABSOLUTE stopping test max|dB| < max(tol, 1e-5) W/m^2 instead of the "
                     "CPU's relative max|dB|/max|B| < tol. At B ~ 900 W/m^2 that bar is "
                     "~900x stricter, so the solve does strictly more Jacobi iterations for "
                     "the same configured tolerance. Diagnostic only.\n";
        return true;
    }();
    return on;
}

/// Result of radiosityStopTest().
struct StopTest {
    double residual;   // the quantity compared against the tolerance
    bool   converged;
};

/**
 * @brief Stopping test for one band, shared by solve() and solveTwoBandFused().
 *
 * rel = max|dB| / max|B| when max|B| > 1e-10, else max|dB|. The band has
 * converged when rel < max(tolerance, 1e-6). The quantity and the 1e-10 guard
 * are those of RadiositySolver::solveJacobi() and solveTwoBandJacobiFused().
 * The CPU compares against tolerance itself, without the 1e-6 floor. The
 * guard scores an all-zero band (a fully shadowed visible band) on its
 * absolute change instead of dividing by zero.
 *
 * @param max_change max|B_new - B_old| over faces [W m^-2]
 * @param max_val    max|B_new| over faces [W m^-2]
 * @param tolerance  Configured relative tolerance
 * @return The residual compared and whether it passed.
 */
StopTest radiosityStopTest(double max_change, double max_val, double tolerance) {
    if (useLegacyAbsoluteCriterion()) {
        const double tol_abs = std::max(tolerance, 1e-5);
        return {max_change, max_change < tol_abs};
    }
    const double tol_rel = std::max(tolerance, kFloat32RelResidualFloor);
    const double rel = (max_val > 1e-10) ? max_change / max_val : max_change;
    return {rel, rel < tol_rel};
}
}  // namespace

// RadiosityOpenCLSolver implementation

RadiosityOpenCLSolver::RadiosityOpenCLSolver(size_t n_faces,
                                             const RadiosityOpenCLConfig& config)
    : n_faces_(n_faces)
    , nnz_(0)
    , config_(config)
{
    // Diagnostic override of the convergence-check interval. It changes how many
    // Jacobi iterations run, so it is announced.
    if (const char* e = std::getenv("PTM_RAD_GPU_CHECK_INTERVAL")) {
        const long long v = std::atoll(e);
        if (v > 0 && v <= 1000000) {
            config_.convergence_check_interval = static_cast<int>(v);
            std::cout << "  [Radiosity GPU] PTM_RAD_GPU_CHECK_INTERVAL=" << v
                      << ": pinning the convergence-check interval (overrides the "
                         "auto rule).\n";
        } else {
            std::cerr << "  [Radiosity GPU] WARNING: ignoring "
                         "PTM_RAD_GPU_CHECK_INTERVAL='" << e
                      << "' (must be a positive integer <= 1000000); the "
                         "configured/auto interval stands.\n";
        }
    }
}

RadiosityOpenCLSolver::~RadiosityOpenCLSolver() {
    release();
}

bool RadiosityOpenCLSolver::initialize() {
    if (initialized_) return true;

    // Create OpenCL context
    context_ = std::make_unique<OpenCLContext>();
    if (!context_->initialize(true)) {  // Prefer GPU
        if (config_.verbose) {
            std::cerr << "Failed to initialize OpenCL context for radiosity solver\n";
        }
        return false;
    }

    if (config_.verbose) {
        printDeviceInfo(context_->deviceInfo());
    }

    try {
        buildKernels();
        createBuffers();
    } catch (const std::exception& e) {
        if (config_.verbose) {
            std::cerr << "WARNING: GPU radiosity solver not set up (in a simulation, radiosity "
                         "is then solved on the CPU). OpenCL message: " << e.what() << "\n";
        }
        release();
        return false;
    }

    initialized_ = true;

    if (config_.verbose) {
        std::cout << "RadiosityOpenCLSolver initialized: " << n_faces_ << " faces\n";
    }

    return true;
}

bool RadiosityOpenCLSolver::initialize(const OpenCLDeviceInfo& device_handle) {
    if (initialized_) return true;

    context_ = std::make_unique<OpenCLContext>();
    if (!context_->initialize(device_handle)) {
        if (config_.verbose) {
            std::cerr << "Failed to initialize OpenCL context on device "
                      << device_handle.name << "\n";
        }
        return false;
    }

    if (config_.verbose) {
        printDeviceInfo(context_->deviceInfo());
    }

    try {
        buildKernels();
        createBuffers();
    } catch (const std::exception& e) {
        if (config_.verbose) {
            std::cerr << "WARNING: GPU radiosity solver not set up (in a simulation, the multi-GPU "
                         "pool is dropped and the run tries a single GPU, then the CPU). Device "
                      << device_handle.name << ": " << e.what() << "\n";
        }
        release();
        return false;
    }

    initialized_ = true;

    if (config_.verbose) {
        std::cout << "RadiosityOpenCLSolver initialized on "
                  << device_handle.name
                  << ": " << n_faces_ << " faces\n";
    }

    return true;
}

void RadiosityOpenCLSolver::buildKernels() {
    std::string source = getRadiosityKernelSource();

    // Build program manually (not using context_->buildProgram to avoid exception issues
    // with CL_CHECK macro across shared library boundaries on macOS)
    const char* src = source.c_str();
    size_t len = source.size();

    cl_int err;
    program_ = clCreateProgramWithSource(context_->context(), 1, &src, &len, &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("clCreateProgramWithSource failed: ") +
                                 clErrorString(err));
    }

    std::string options = "-cl-fast-relaxed-math -cl-mad-enable";
    cl_device_id device = context_->device();
    err = clBuildProgram(program_, 1, &device, options.c_str(), nullptr, nullptr);
    if (err != CL_SUCCESS) {
        // Get build log
        size_t log_size;
        clGetProgramBuildInfo(program_, device, CL_PROGRAM_BUILD_LOG,
                             0, nullptr, &log_size);
        std::vector<char> log(log_size);
        clGetProgramBuildInfo(program_, device, CL_PROGRAM_BUILD_LOG,
                             log_size, log.data(), nullptr);

        std::string msg = std::string("clBuildProgram failed: ") + clErrorString(err) +
                         "\nBuild log:\n" + log.data();
        clReleaseProgram(program_);
        program_ = nullptr;
        throw std::runtime_error(msg);
    }

    // Create kernels
    spmv_kernel_ = clCreateKernel(program_, "spmv_kernel", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create spmv_kernel: ") + clErrorString(err));
    }

    spmv_vector_kernel_ = clCreateKernel(program_, "spmv_vector_kernel", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create spmv_vector_kernel: ") + clErrorString(err));
    }

    max_reduction_kernel_ = clCreateKernel(program_, "max_reduction_kernel", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create max_reduction_kernel: ") + clErrorString(err));
    }

    emission_kernel_ = clCreateKernel(program_, "emission_kernel", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create emission_kernel: ") + clErrorString(err));
    }

    solar_source_kernel_ = clCreateKernel(program_, "solar_source_kernel", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create solar_source_kernel: ") + clErrorString(err));
    }

    jacobi_kernel_ = clCreateKernel(program_, "jacobi_kernel", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create jacobi_kernel: ") + clErrorString(err));
    }

    indirect_flux_kernel_ = clCreateKernel(program_, "indirect_flux_kernel", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create indirect_flux_kernel: ") + clErrorString(err));
    }

    spmv_chunk_kernel_ = clCreateKernel(program_, "spmv_chunk_kernel", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create spmv_chunk_kernel: ") + clErrorString(err));
    }

    spmv_vector_chunk_kernel_ = clCreateKernel(program_, "spmv_vector_chunk_kernel", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create spmv_vector_chunk_kernel: ") + clErrorString(err));
    }

    spmv_vector2_kernel_ = clCreateKernel(program_, "spmv_vector2_kernel", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create spmv_vector2_kernel: ") + clErrorString(err));
    }

    spmv_vector2_chunk_kernel_ = clCreateKernel(program_, "spmv_vector2_chunk_kernel", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create spmv_vector2_chunk_kernel: ") + clErrorString(err));
    }

    jacobi2_kernel_ = clCreateKernel(program_, "jacobi2_kernel", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create jacobi2_kernel: ") + clErrorString(err));
    }

    indirect_flux2_kernel_ = clCreateKernel(program_, "indirect_flux2_kernel", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create indirect_flux2_kernel: ") + clErrorString(err));
    }

    // The preferred work-group size multiple of the CSR-vector kernel is printed
    // in verbose mode only. The SpMV launches use 64 work items per row on every
    // device, and the other kernels use config_.work_group_size.
    size_t preferred_wg = 0;
    err = clGetKernelWorkGroupInfo(spmv_vector_kernel_, device,
                                   CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
                                   sizeof(preferred_wg), &preferred_wg, nullptr);
    if (err == CL_SUCCESS && preferred_wg > 0) {
        if (config_.verbose) {
            std::cout << "  Preferred work group size multiple: " << preferred_wg << "\n";
        }
    }
}

void RadiosityOpenCLSolver::createBuffers() {
    cl_context ctx = context_->context();
    cl_int err;

    auto check = [](cl_int e, const char* name) {
        if (e != CL_SUCCESS) {
            throw std::runtime_error(std::string("Failed to create buffer ") + name +
                                     ": " + clErrorString(e));
        }
    };

    // Per-face state buffers
    buf_radiosity_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                                   n_faces_ * sizeof(float), nullptr, &err);
    check(err, "radiosity");

    buf_radiosity_new_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                                       n_faces_ * sizeof(float), nullptr, &err);
    check(err, "radiosity_new");

    buf_F_B_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                             n_faces_ * sizeof(float), nullptr, &err);
    check(err, "F_B");

    buf_temperatures_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                      n_faces_ * sizeof(float), nullptr, &err);
    check(err, "temperatures");

    buf_solar_flux_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                    n_faces_ * sizeof(float), nullptr, &err);
    check(err, "solar_flux");

    buf_emission_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                                  n_faces_ * sizeof(float), nullptr, &err);
    check(err, "emission");

    buf_solar_source_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                                      n_faces_ * sizeof(float), nullptr, &err);
    check(err, "solar_source");

    buf_indirect_flux_ = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY,
                                       n_faces_ * sizeof(float), nullptr, &err);
    check(err, "indirect_flux");

    buf_emissivity_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                    n_faces_ * sizeof(float), nullptr, &err);
    check(err, "emissivity");

    buf_reflectivity_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                      n_faces_ * sizeof(float), nullptr, &err);
    check(err, "reflectivity");

    // View-factor row normalization 1/max(1, sum_j F_ij), applied inside the
    // Jacobi iteration and to the final flux. Seeded to 1.0 so that without
    // uploadRowNorm() F is used unscaled (1.0f * x == x).
    buf_row_norm_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                   n_faces_ * sizeof(float), nullptr, &err);
    check(err, "row_norm");
    {
        const std::vector<float> ones(n_faces_, 1.0f);
        err = clEnqueueWriteBuffer(context_->queue(), buf_row_norm_, CL_TRUE, 0,
                                   n_faces_ * sizeof(float), ones.data(),
                                   0, nullptr, nullptr);
        check(err, "row_norm(seed=1)");
    }

    // Work groups per residual segment = ceil(n_faces / work_group_size)
    n_reduction_groups_ = (n_faces_ + config_.work_group_size - 1) / config_.work_group_size;
    // Residual scratch: up to four work-group-aligned segments of `seg` floats
    // (layout on buf_resid_scratch_ in the header). The [n_faces, seg) tail of
    // each segment is zeroed here and never written, since the Jacobi kernels
    // return for i >= n_faces.
    band_segment_ = n_reduction_groups_ * config_.work_group_size;
    const size_t scratch_len = 4 * band_segment_;
    buf_resid_scratch_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                                        scratch_len * sizeof(float), nullptr, &err);
    check(err, "resid_scratch");
    {
        // Zeroed with clEnqueueWriteBuffer. clEnqueueFillBuffer can leave
        // arbitrary values in the buffer under Apple's OpenCL 1.2 on AMD GPUs
        // (see buf_zeros_).
        const std::vector<float> zeros(scratch_len, 0.0f);
        err = clEnqueueWriteBuffer(context_->queue(), buf_resid_scratch_, CL_TRUE, 0,
                                   scratch_len * sizeof(float), zeros.data(),
                                   0, nullptr, nullptr);
        check(err, "resid_scratch(zero)");
    }
    buf_partial_max4_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                                       4 * n_reduction_groups_ * sizeof(float),
                                       nullptr, &err);
    check(err, "partial_max4");

    // The CSR buffers are created by uploadViewFactors(), once nnz is known.
}

// Both overloads forward to uploadViewFactorsT(), which resolves the value type
// with `if constexpr`.
void RadiosityOpenCLSolver::uploadViewFactors(
    const std::vector<double>& values,
    const std::vector<int>& col_indices,
    const std::vector<int64_t>& row_ptrs)
{
    uploadViewFactorsT(values, col_indices, row_ptrs);
}

void RadiosityOpenCLSolver::uploadViewFactors(
    const std::vector<float>& values,
    const std::vector<int>& col_indices,
    const std::vector<int64_t>& row_ptrs)
{
    uploadViewFactorsT(values, col_indices, row_ptrs);
}

template <typename ValueT>
void RadiosityOpenCLSolver::uploadViewFactorsT(
    const std::vector<ValueT>& values,
    const std::vector<int>& col_indices,
    const std::vector<int64_t>& row_ptrs)
{
    if (!initialized_) {
        throw std::runtime_error("RadiosityOpenCLSolver not initialized");
    }

    nnz_ = values.size();

    if (nnz_ == 0) {
        if (config_.verbose) {
            std::cout << "Warning: Empty view factor matrix uploaded\n";
        }
        view_factors_uploaded_ = true;
        return;
    }

    // Choose the single-buffer or the chunked path. On a device that reports
    // CL_DEVICE_ADDRESS_BITS = 32 (Apple's OpenCL on AMD GPUs), a kernel that
    // indexes a buffer of 2^31 bytes or more makes the driver abort the process
    // (SIGABRT, not catchable) when the kernel runs. A matrix within the
    // per-buffer budget uses one buffer each for values and column indices.
    // A larger one is split on row boundaries into sub-buffers within the budget
    // (buildChunkedCsrT, which throws if one row alone exceeds it).
    {
        // Release any chunk buffers from a previous upload.
        releaseChunkBuffers();

        cl_device_id dev = context_->device();
        cl_uint address_bits = 64;
        cl_ulong max_alloc = 0;
        clGetDeviceInfo(dev, CL_DEVICE_ADDRESS_BITS, sizeof(address_bits),
                        &address_bits, nullptr);
        clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc),
                        &max_alloc, nullptr);
        const unsigned long long elem =
            static_cast<unsigned long long>(std::max(sizeof(float), sizeof(int)));
        const unsigned long long addr_wall =
            (address_bits <= 32) ? (1ull << 31) : ~0ull;
        unsigned long long wall = addr_wall;
        if (max_alloc != 0 && static_cast<unsigned long long>(max_alloc) < wall)
            wall = static_cast<unsigned long long>(max_alloc);

        // Per-buffer budget 2.0e9 bytes (5e8 nnz of 4-byte values or indices),
        // about 1.5e8 bytes below 2^31, or less if the device's maximum allocation is
        // smaller. PTM_RADIOSITY_CHUNK_NNZ can lower the per-chunk nnz cap, to
        // exercise the chunked path on a small matrix.
        unsigned long long budget_bytes = 2000000000ull;
        if (budget_bytes > wall) budget_bytes = wall;
        size_t max_chunk_nnz = static_cast<size_t>(budget_bytes / elem);
        if (const char* e = std::getenv("PTM_RADIOSITY_CHUNK_NNZ")) {
            unsigned long long v = std::strtoull(e, nullptr, 10);
            if (v > 0 && v < static_cast<unsigned long long>(max_chunk_nnz))
                max_chunk_nnz = static_cast<size_t>(v);
        }

        if (nnz_ > max_chunk_nnz) {
            use_chunked_csr_ = true;
            buildChunkedCsrT(values, col_indices, row_ptrs, max_chunk_nnz);
            view_factors_uploaded_ = true;
            return;
        }
    }

    cl_context ctx = context_->context();
    cl_command_queue queue = context_->queue();
    cl_int err;

    // The device value format is float32. float32 values are written from the
    // caller's array. float64 values are narrowed into `staged`, which this path
    // bounds at the per-buffer budget (5e8 nnz, 2.0e9 bytes).
    std::vector<float> staged;
    const float* values_f = nullptr;
    if constexpr (std::is_same_v<ValueT, float>) {
        values_f = values.data();
    } else {
        staged.resize(nnz_);
        for (size_t i = 0; i < nnz_; ++i) staged[i] = static_cast<float>(values[i]);
        values_f = staged.data();
    }

    // Helper for error checking without CL_CHECK macro (avoids SIGILL issue)
    auto checkErr = [](cl_int e, const char* op) {
        if (e != CL_SUCCESS) {
            throw std::runtime_error(std::string(op) + " failed: " + clErrorString(e));
        }
    };

    // Create CSR buffers
    buf_csr_values_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                    nnz_ * sizeof(float), nullptr, &err);
    checkErr(err, "clCreateBuffer(csr_values)");

    buf_csr_col_indices_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                         nnz_ * sizeof(int), nullptr, &err);
    checkErr(err, "clCreateBuffer(csr_col_indices)");

    buf_csr_row_ptrs_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                      row_ptrs.size() * sizeof(int), nullptr, &err);
    checkErr(err, "clCreateBuffer(csr_row_ptrs)");

    // The kernels read row_ptrs as int32. This path is taken only when
    // nnz_ <= the per-buffer budget (< 2^31), so every row pointer fits.
    std::vector<int> row_ptrs32(row_ptrs.size());
    for (size_t i = 0; i < row_ptrs.size(); ++i) {
        row_ptrs32[i] = static_cast<int>(row_ptrs[i]);
    }

    // Upload CSR data
    err = clEnqueueWriteBuffer(queue, buf_csr_values_, CL_FALSE, 0,
                               nnz_ * sizeof(float),
                               values_f, 0, nullptr, nullptr);
    checkErr(err, "clEnqueueWriteBuffer(csr_values)");

    err = clEnqueueWriteBuffer(queue, buf_csr_col_indices_, CL_FALSE, 0,
                               nnz_ * sizeof(int),
                               col_indices.data(), 0, nullptr, nullptr);
    checkErr(err, "clEnqueueWriteBuffer(csr_col_indices)");

    err = clEnqueueWriteBuffer(queue, buf_csr_row_ptrs_, CL_TRUE, 0,
                               row_ptrs32.size() * sizeof(int),
                               row_ptrs32.data(), 0, nullptr, nullptr);
    checkErr(err, "clEnqueueWriteBuffer(csr_row_ptrs)");

    view_factors_uploaded_ = true;

    if (config_.verbose) {
        size_t mem_mb = (nnz_ * (sizeof(float) + sizeof(int)) +
                        row_ptrs.size() * sizeof(int)) / (1024 * 1024);
        std::cout << "Uploaded view factor matrix to GPU: "
                  << nnz_ << " non-zeros (" << mem_mb << " MB)\n";
    }
}

template <typename ValueT>
void RadiosityOpenCLSolver::buildChunkedCsrT(
    const std::vector<ValueT>& values,
    const std::vector<int>& col_indices,
    const std::vector<int64_t>& row_ptrs,
    size_t max_chunk_nnz)
{
    cl_context ctx = context_->context();
    cl_command_queue queue = context_->queue();
    cl_int err;
    auto checkErr = [](cl_int e, const char* op) {
        if (e != CL_SUCCESS) {
            throw std::runtime_error(std::string(op) + " failed: " + clErrorString(e));
        }
    };

    const size_t n = n_faces_;
    // Partition rows greedily so each chunk's nnz <= max_chunk_nnz. Chunk-local
    // row_ptrs then fit int32 and each chunk buffer stays within the budget.
    // col_indices stay global (they index the full radiosity vector).
    size_t row = 0;
    while (row < n) {
        const size_t chunk_row_begin = row;
        const size_t base = static_cast<size_t>(row_ptrs[chunk_row_begin]);

        size_t next = chunk_row_begin;
        while (next < n) {
            const size_t nnz_if_add =
                static_cast<size_t>(row_ptrs[next + 1]) - base;
            if (nnz_if_add > max_chunk_nnz) {
                if (next == chunk_row_begin) {
                    // One row alone exceeds the budget and cannot be split on a
                    // row boundary. Throw rather than let the driver abort.
                    const size_t row_nnz =
                        static_cast<size_t>(row_ptrs[next + 1]) -
                        static_cast<size_t>(row_ptrs[next]);
                    throw std::runtime_error(
                        "RadiosityOpenCLSolver: row " + std::to_string(next) +
                        " has " + std::to_string(row_nnz) +
                        " non-zeros, exceeding the per-chunk budget of " +
                        std::to_string(max_chunk_nnz) +
                        " nnz (2^31-byte GPU addressing wall). This "
                        "matrix cannot run on this GPU without a wider SpMV "
                        "kernel; use CPU radiosity.");
                }
                break;
            }
            ++next;
        }

        const size_t chunk_row_end = next;
        const int chunk_rows = static_cast<int>(chunk_row_end - chunk_row_begin);
        const size_t chunk_nnz =
            static_cast<size_t>(row_ptrs[chunk_row_end]) - base;

        CsrChunk chunk;
        chunk.row_offset = static_cast<int>(chunk_row_begin);
        chunk.n_rows = chunk_rows;
        chunk.nnz = chunk_nnz;

        // Chunk-local row_ptrs (subtract base so the first entry is 0). base can
        // exceed int32 for a large matrix, so subtract in int64 first. Each
        // resulting value is <= chunk_nnz <= max_chunk_nnz < 2^31 and fits int.
        std::vector<int> local_rowptr(static_cast<size_t>(chunk_rows) + 1);
        for (int r = 0; r <= chunk_rows; ++r) {
            const int64_t local =
                row_ptrs[chunk_row_begin + static_cast<size_t>(r)] -
                static_cast<int64_t>(base);
            local_rowptr[static_cast<size_t>(r)] = static_cast<int>(local);
        }

        // float32 values are written from the caller's array, like the column
        // indices. float64 values are narrowed one chunk at a time (at most
        // max_chunk_nnz floats), so the host never holds a float32 copy of the
        // whole matrix.
        std::vector<float> chunk_staged;
        const float* chunk_vals = nullptr;
        if constexpr (std::is_same_v<ValueT, float>) {
            chunk_vals = values.data() + base;
        } else {
            chunk_staged.resize(chunk_nnz);
            for (size_t k = 0; k < chunk_nnz; ++k) {
                chunk_staged[k] = static_cast<float>(values[base + k]);
            }
            chunk_vals = chunk_staged.data();
        }

        chunk.values = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                      chunk_nnz * sizeof(float), nullptr, &err);
        checkErr(err, "clCreateBuffer(chunk values)");
        chunk.col_indices = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                           chunk_nnz * sizeof(int), nullptr, &err);
        checkErr(err, "clCreateBuffer(chunk col_indices)");
        chunk.row_ptrs = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                        (static_cast<size_t>(chunk_rows) + 1) * sizeof(int),
                                        nullptr, &err);
        checkErr(err, "clCreateBuffer(chunk row_ptrs)");

        err = clEnqueueWriteBuffer(queue, chunk.values, CL_FALSE, 0,
                                   chunk_nnz * sizeof(float),
                                   chunk_vals, 0, nullptr, nullptr);
        checkErr(err, "clEnqueueWriteBuffer(chunk values)");
        err = clEnqueueWriteBuffer(queue, chunk.col_indices, CL_FALSE, 0,
                                   chunk_nnz * sizeof(int),
                                   col_indices.data() + base, 0, nullptr, nullptr);
        checkErr(err, "clEnqueueWriteBuffer(chunk col_indices)");
        err = clEnqueueWriteBuffer(queue, chunk.row_ptrs, CL_TRUE, 0,
                                   (static_cast<size_t>(chunk_rows) + 1) * sizeof(int),
                                   local_rowptr.data(), 0, nullptr, nullptr);
        checkErr(err, "clEnqueueWriteBuffer(chunk row_ptrs)");

        csr_chunks_.push_back(chunk);
        row = chunk_row_end;
    }

    if (config_.verbose) {
        std::cout << "Uploaded CHUNKED view factor matrix to GPU: " << nnz_
                  << " non-zeros in " << csr_chunks_.size()
                  << " chunk(s) (budget " << max_chunk_nnz << " nnz/chunk)\n";
    }
}

void RadiosityOpenCLSolver::releaseChunkBuffers()
{
    for (auto& ch : csr_chunks_) {
        if (ch.values) clReleaseMemObject(ch.values);
        if (ch.col_indices) clReleaseMemObject(ch.col_indices);
        if (ch.row_ptrs) clReleaseMemObject(ch.row_ptrs);
    }
    csr_chunks_.clear();
    use_chunked_csr_ = false;
}

double RadiosityOpenCLSolver::benchmarkSpMV(int n_reps, int mode)
{
    cl_command_queue queue = context_->queue();
    cl_int err;
    auto ck = [](cl_int e, const char* op) {
        if (e != CL_SUCCESS)
            throw std::runtime_error(std::string(op) + ": " + clErrorString(e));
    };
    const int n_faces = static_cast<int>(n_faces_);
    auto tick = []() {
        return std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::high_resolution_clock::now().time_since_epoch())
                   .count() / 1000.0;
    };

    // The single-buffer CSR must exist. After a chunked upload the single
    // buffers are null, and OpenCL accepts a null cl_mem kernel argument, so the
    // kernels would run against null buffers and return a timing without error.
    if (use_chunked_csr_) {
        throw std::runtime_error(
            "benchmarkSpMV: this matrix (" + std::to_string(nnz_) +
            " nnz) was uploaded through the CHUNKED CSR path, so the "
            "single-buffer CSR buffers this benchmark drives do not exist. "
            "Benchmarking it here would time the kernels against null buffers "
            "and report a meaningless number. Use the solver's own per-solve "
            "timing (getLastSolveTimeMs / getLastTraversals) at this scale.");
    }
    if (!view_factors_uploaded_ || !buf_csr_values_ || !buf_csr_col_indices_ ||
        !buf_csr_row_ptrs_) {
        throw std::runtime_error(
            "benchmarkSpMV: no single-buffer CSR is resident on the device "
            "(uploadViewFactors has not run, or ran with an empty matrix).");
    }

    if (mode == 0) {
        const size_t local_size = config_.work_group_size;
        const size_t gs = ((n_faces_ + local_size - 1) / local_size) * local_size;
        // Every clSetKernelArg is checked, so a wrong argument raises an error
        // instead of producing a timing.
        ck(clSetKernelArg(spmv_kernel_, 0, sizeof(cl_mem), &buf_csr_values_), "arg0");
        ck(clSetKernelArg(spmv_kernel_, 1, sizeof(cl_mem), &buf_csr_col_indices_), "arg1");
        ck(clSetKernelArg(spmv_kernel_, 2, sizeof(cl_mem), &buf_csr_row_ptrs_), "arg2");
        ck(clSetKernelArg(spmv_kernel_, 3, sizeof(cl_mem), &buf_radiosity_), "arg3");
        ck(clSetKernelArg(spmv_kernel_, 4, sizeof(cl_mem), &buf_F_B_), "arg4");
        ck(clSetKernelArg(spmv_kernel_, 5, sizeof(int), &n_faces), "arg5");
        clFinish(queue);
        const double t0 = tick();
        for (int r = 0; r < n_reps; ++r) {
            err = clEnqueueNDRangeKernel(queue, spmv_kernel_, 1, nullptr,
                                         &gs, &local_size, 0, nullptr, nullptr);
            ck(err, "scalar spmv");
        }
        clFinish(queue);
        return tick() - t0;
    } else {
        const size_t warp = 64;  // Work items per row (one AMD wavefront)
        const size_t gs = n_faces_ * warp;
        ck(clSetKernelArg(spmv_vector_kernel_, 0, sizeof(cl_mem), &buf_csr_values_), "arg0");
        ck(clSetKernelArg(spmv_vector_kernel_, 1, sizeof(cl_mem), &buf_csr_col_indices_), "arg1");
        ck(clSetKernelArg(spmv_vector_kernel_, 2, sizeof(cl_mem), &buf_csr_row_ptrs_), "arg2");
        ck(clSetKernelArg(spmv_vector_kernel_, 3, sizeof(cl_mem), &buf_radiosity_), "arg3");
        ck(clSetKernelArg(spmv_vector_kernel_, 4, sizeof(cl_mem), &buf_F_B_), "arg4");
        ck(clSetKernelArg(spmv_vector_kernel_, 5, sizeof(int), &n_faces), "arg5");
        ck(clSetKernelArg(spmv_vector_kernel_, 6, warp * sizeof(float), nullptr), "arg6");
        clFinish(queue);
        const double t0 = tick();
        for (int r = 0; r < n_reps; ++r) {
            err = clEnqueueNDRangeKernel(queue, spmv_vector_kernel_, 1, nullptr,
                                         &gs, &warp, 0, nullptr, nullptr);
            ck(err, "vector spmv");
        }
        clFinish(queue);
        return tick() - t0;
    }
}

void RadiosityOpenCLSolver::enqueueSpMV(cl_mem x, cl_mem y,
                                        size_t global_size, size_t local_size)
{
    cl_command_queue queue = context_->queue();
    cl_int err;
    auto checkErr = [](cl_int e, const char* op) {
        if (e != CL_SUCCESS) {
            throw std::runtime_error(std::string(op) + " failed: " + clErrorString(e));
        }
    };
    const int n_faces = static_cast<int>(n_faces_);

    // CSR-vector SpMV: a work group of 64 per row reads the row with coalesced
    // loads and sums it with a local tree reduction. Its summation order differs
    // from the scalar spmv_kernel's, so the two kernels agree to float32
    // round-off, not exactly. The single-buffer and chunked vector kernels use
    // the same stride and reduction, so they give identical values for a row.
    (void)global_size; (void)local_size;
    const size_t warp = 64;
    const size_t local_bytes = warp * sizeof(float);

    // One logical traversal of the matrix, however many chunk launches it takes.
    ++last_traversals_;

    if (!use_chunked_csr_) {
        const size_t gs = n_faces_ * warp;
        err = clSetKernelArg(spmv_vector_kernel_, 0, sizeof(cl_mem), &buf_csr_values_);
        checkErr(err, "clSetKernelArg(spmv_vector,csr_values)");
        err = clSetKernelArg(spmv_vector_kernel_, 1, sizeof(cl_mem), &buf_csr_col_indices_);
        checkErr(err, "clSetKernelArg(spmv_vector,csr_col_indices)");
        err = clSetKernelArg(spmv_vector_kernel_, 2, sizeof(cl_mem), &buf_csr_row_ptrs_);
        checkErr(err, "clSetKernelArg(spmv_vector,csr_row_ptrs)");
        err = clSetKernelArg(spmv_vector_kernel_, 3, sizeof(cl_mem), &x);
        checkErr(err, "clSetKernelArg(spmv_vector,x)");
        err = clSetKernelArg(spmv_vector_kernel_, 4, sizeof(cl_mem), &y);
        checkErr(err, "clSetKernelArg(spmv_vector,y)");
        err = clSetKernelArg(spmv_vector_kernel_, 5, sizeof(int), &n_faces);
        checkErr(err, "clSetKernelArg(spmv_vector,n_faces)");
        err = clSetKernelArg(spmv_vector_kernel_, 6, local_bytes, nullptr);
        checkErr(err, "clSetKernelArg(spmv_vector,shared)");
        err = clEnqueueNDRangeKernel(queue, spmv_vector_kernel_, 1, nullptr,
                                     &gs, &warp, 0, nullptr, nullptr);
        checkErr(err, "clEnqueueNDRangeKernel(spmv_vector_kernel)");
        return;
    }

    // Chunked path: one work group of 64 per chunk-local row, one launch per chunk.
    for (const CsrChunk& ch : csr_chunks_) {
        err = clSetKernelArg(spmv_vector_chunk_kernel_, 0, sizeof(cl_mem), &ch.values);
        checkErr(err, "clSetKernelArg(spmv_vchunk,values)");
        err = clSetKernelArg(spmv_vector_chunk_kernel_, 1, sizeof(cl_mem), &ch.col_indices);
        checkErr(err, "clSetKernelArg(spmv_vchunk,col_indices)");
        err = clSetKernelArg(spmv_vector_chunk_kernel_, 2, sizeof(cl_mem), &ch.row_ptrs);
        checkErr(err, "clSetKernelArg(spmv_vchunk,row_ptrs)");
        err = clSetKernelArg(spmv_vector_chunk_kernel_, 3, sizeof(cl_mem), &x);
        checkErr(err, "clSetKernelArg(spmv_vchunk,x)");
        err = clSetKernelArg(spmv_vector_chunk_kernel_, 4, sizeof(cl_mem), &y);
        checkErr(err, "clSetKernelArg(spmv_vchunk,y)");
        err = clSetKernelArg(spmv_vector_chunk_kernel_, 5, sizeof(int), &ch.row_offset);
        checkErr(err, "clSetKernelArg(spmv_vchunk,row_offset)");
        err = clSetKernelArg(spmv_vector_chunk_kernel_, 6, sizeof(int), &ch.n_rows);
        checkErr(err, "clSetKernelArg(spmv_vchunk,n_rows)");
        err = clSetKernelArg(spmv_vector_chunk_kernel_, 7, local_bytes, nullptr);
        checkErr(err, "clSetKernelArg(spmv_vchunk,shared)");
        const size_t gsz = static_cast<size_t>(ch.n_rows) * warp;
        err = clEnqueueNDRangeKernel(queue, spmv_vector_chunk_kernel_, 1, nullptr,
                                     &gsz, &warp, 0, nullptr, nullptr);
        checkErr(err, "clEnqueueNDRangeKernel(spmv_vector_chunk_kernel)");
    }
}

void RadiosityOpenCLSolver::enqueueSpMV2(cl_mem x1, cl_mem x2, cl_mem y1, cl_mem y2)
{
    cl_command_queue queue = context_->queue();
    cl_int err;
    auto checkErr = [](cl_int e, const char* op) {
        if (e != CL_SUCCESS) {
            throw std::runtime_error(std::string(op) + " failed: " + clErrorString(e));
        }
    };
    const int n_faces = static_cast<int>(n_faces_);
    const size_t warp = 64;
    const size_t local_bytes = 2 * warp * sizeof(float);  // two band accumulators

    // One traversal serves both bands and counts once.
    ++last_traversals_;

    if (!use_chunked_csr_) {
        const size_t gs = n_faces_ * warp;
        err = clSetKernelArg(spmv_vector2_kernel_, 0, sizeof(cl_mem), &buf_csr_values_);
        checkErr(err, "clSetKernelArg(spmv_vector2,csr_values)");
        err = clSetKernelArg(spmv_vector2_kernel_, 1, sizeof(cl_mem), &buf_csr_col_indices_);
        checkErr(err, "clSetKernelArg(spmv_vector2,csr_col_indices)");
        err = clSetKernelArg(spmv_vector2_kernel_, 2, sizeof(cl_mem), &buf_csr_row_ptrs_);
        checkErr(err, "clSetKernelArg(spmv_vector2,csr_row_ptrs)");
        err = clSetKernelArg(spmv_vector2_kernel_, 3, sizeof(cl_mem), &x1);
        checkErr(err, "clSetKernelArg(spmv_vector2,x1)");
        err = clSetKernelArg(spmv_vector2_kernel_, 4, sizeof(cl_mem), &x2);
        checkErr(err, "clSetKernelArg(spmv_vector2,x2)");
        err = clSetKernelArg(spmv_vector2_kernel_, 5, sizeof(cl_mem), &y1);
        checkErr(err, "clSetKernelArg(spmv_vector2,y1)");
        err = clSetKernelArg(spmv_vector2_kernel_, 6, sizeof(cl_mem), &y2);
        checkErr(err, "clSetKernelArg(spmv_vector2,y2)");
        err = clSetKernelArg(spmv_vector2_kernel_, 7, sizeof(int), &n_faces);
        checkErr(err, "clSetKernelArg(spmv_vector2,n_faces)");
        err = clSetKernelArg(spmv_vector2_kernel_, 8, local_bytes, nullptr);
        checkErr(err, "clSetKernelArg(spmv_vector2,shared)");
        err = clEnqueueNDRangeKernel(queue, spmv_vector2_kernel_, 1, nullptr,
                                     &gs, &warp, 0, nullptr, nullptr);
        checkErr(err, "clEnqueueNDRangeKernel(spmv_vector2_kernel)");
        return;
    }

    for (const CsrChunk& ch : csr_chunks_) {
        err = clSetKernelArg(spmv_vector2_chunk_kernel_, 0, sizeof(cl_mem), &ch.values);
        checkErr(err, "clSetKernelArg(spmv_v2chunk,values)");
        err = clSetKernelArg(spmv_vector2_chunk_kernel_, 1, sizeof(cl_mem), &ch.col_indices);
        checkErr(err, "clSetKernelArg(spmv_v2chunk,col_indices)");
        err = clSetKernelArg(spmv_vector2_chunk_kernel_, 2, sizeof(cl_mem), &ch.row_ptrs);
        checkErr(err, "clSetKernelArg(spmv_v2chunk,row_ptrs)");
        err = clSetKernelArg(spmv_vector2_chunk_kernel_, 3, sizeof(cl_mem), &x1);
        checkErr(err, "clSetKernelArg(spmv_v2chunk,x1)");
        err = clSetKernelArg(spmv_vector2_chunk_kernel_, 4, sizeof(cl_mem), &x2);
        checkErr(err, "clSetKernelArg(spmv_v2chunk,x2)");
        err = clSetKernelArg(spmv_vector2_chunk_kernel_, 5, sizeof(cl_mem), &y1);
        checkErr(err, "clSetKernelArg(spmv_v2chunk,y1)");
        err = clSetKernelArg(spmv_vector2_chunk_kernel_, 6, sizeof(cl_mem), &y2);
        checkErr(err, "clSetKernelArg(spmv_v2chunk,y2)");
        err = clSetKernelArg(spmv_vector2_chunk_kernel_, 7, sizeof(int), &ch.row_offset);
        checkErr(err, "clSetKernelArg(spmv_v2chunk,row_offset)");
        err = clSetKernelArg(spmv_vector2_chunk_kernel_, 8, sizeof(int), &ch.n_rows);
        checkErr(err, "clSetKernelArg(spmv_v2chunk,n_rows)");
        err = clSetKernelArg(spmv_vector2_chunk_kernel_, 9, local_bytes, nullptr);
        checkErr(err, "clSetKernelArg(spmv_v2chunk,shared)");
        const size_t gsz = static_cast<size_t>(ch.n_rows) * warp;
        err = clEnqueueNDRangeKernel(queue, spmv_vector2_chunk_kernel_, 1, nullptr,
                                     &gsz, &warp, 0, nullptr, nullptr);
        checkErr(err, "clEnqueueNDRangeKernel(spmv_vector2_chunk_kernel)");
    }
}

void RadiosityOpenCLSolver::uploadFaceProperties(
    const std::vector<float>& emissivity,
    const std::vector<float>& reflectivity)
{
    if (!initialized_) {
        throw std::runtime_error("RadiosityOpenCLSolver not initialized");
    }

    cl_command_queue queue = context_->queue();
    cl_int err;

    auto checkErr = [](cl_int e, const char* op) {
        if (e != CL_SUCCESS) {
            throw std::runtime_error(std::string(op) + " failed: " + clErrorString(e));
        }
    };

    err = clEnqueueWriteBuffer(queue, buf_emissivity_, CL_FALSE, 0,
                               emissivity.size() * sizeof(float),
                               emissivity.data(), 0, nullptr, nullptr);
    checkErr(err, "clEnqueueWriteBuffer(emissivity)");

    err = clEnqueueWriteBuffer(queue, buf_reflectivity_, CL_TRUE, 0,
                               reflectivity.size() * sizeof(float),
                               reflectivity.data(), 0, nullptr, nullptr);
    checkErr(err, "clEnqueueWriteBuffer(reflectivity)");

    properties_uploaded_ = true;
}

void RadiosityOpenCLSolver::uploadRowNorm(const std::vector<float>& row_norm)
{
    if (!initialized_) {
        throw std::runtime_error("RadiosityOpenCLSolver not initialized");
    }
    // A wrong-length row norm would scale the wrong faces or leave a tail at the
    // 1.0 seed, so a size mismatch throws.
    if (row_norm.size() != n_faces_) {
        throw std::runtime_error("uploadRowNorm: row_norm has " +
                                 std::to_string(row_norm.size()) + " entries but the solver "
                                 "was built for " + std::to_string(n_faces_) + " faces");
    }

    cl_int err = clEnqueueWriteBuffer(context_->queue(), buf_row_norm_, CL_TRUE, 0,
                                      n_faces_ * sizeof(float), row_norm.data(),
                                      0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("clEnqueueWriteBuffer(row_norm) failed: ") +
                                 clErrorString(err));
    }
}

void RadiosityOpenCLSolver::createTwoBandBuffers()
{
    if (buf_radiosity_vis_) return;   // already allocated

    cl_context ctx = context_->context();
    cl_command_queue queue = context_->queue();
    cl_int err;
    auto check = [](cl_int e, const char* name) {
        if (e != CL_SUCCESS) {
            throw std::runtime_error(std::string("Failed to create buffer ") + name +
                                     ": " + clErrorString(e));
        }
    };

    auto make = [&](const char* name) {
        cl_mem b = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                                  n_faces_ * sizeof(float), nullptr, &err);
        check(err, name);
        return b;
    };

    buf_radiosity_vis_ = make("radiosity_vis");
    buf_radiosity_vis_new_ = make("radiosity_vis_new");
    buf_F_B_vis_ = make("F_B_vis");
    buf_indirect_flux_vis_ = make("indirect_flux_vis");

    // All-zero cold-start buffer, written once with clEnqueueWriteBuffer (see
    // buf_zeros_ in the header for why not clEnqueueFillBuffer).
    buf_zeros_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                n_faces_ * sizeof(float), nullptr, &err);
    check(err, "zeros");
    {
        const std::vector<float> zeros(n_faces_, 0.0f);
        err = clEnqueueWriteBuffer(queue, buf_zeros_, CL_TRUE, 0,
                                   n_faces_ * sizeof(float), zeros.data(),
                                   0, nullptr, nullptr);
        check(err, "zeros(seed=0)");
    }

    buf_emissivity_vis_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                         n_faces_ * sizeof(float), nullptr, &err);
    check(err, "emissivity_vis");
    buf_reflectivity_vis_ = clCreateBuffer(ctx, CL_MEM_READ_ONLY,
                                           n_faces_ * sizeof(float), nullptr, &err);
    check(err, "reflectivity_vis");
    // The residual scratch and its partial-max buffer are allocated in
    // createBuffers() for every solver. The gray path uses segments 0-1, the
    // fused two-band path 0-3.
}

void RadiosityOpenCLSolver::uploadVisibleProperties(
    const std::vector<float>& emissivity_vis,
    const std::vector<float>& reflectivity_vis)
{
    if (!initialized_) {
        throw std::runtime_error("RadiosityOpenCLSolver not initialized");
    }
    // As in uploadRowNorm(), a wrong-length vector would leave some faces with
    // uninitialized properties, so a size mismatch throws.
    if (emissivity_vis.size() != n_faces_ || reflectivity_vis.size() != n_faces_) {
        throw std::runtime_error(
            "uploadVisibleProperties: got " + std::to_string(emissivity_vis.size()) +
            " emissivity and " + std::to_string(reflectivity_vis.size()) +
            " reflectivity entries but the solver was built for " +
            std::to_string(n_faces_) + " faces");
    }

    createTwoBandBuffers();

    cl_command_queue queue = context_->queue();
    cl_int err = clEnqueueWriteBuffer(queue, buf_emissivity_vis_, CL_FALSE, 0,
                                      n_faces_ * sizeof(float), emissivity_vis.data(),
                                      0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("clEnqueueWriteBuffer(emissivity_vis) failed: ") +
                                 clErrorString(err));
    }
    err = clEnqueueWriteBuffer(queue, buf_reflectivity_vis_, CL_TRUE, 0,
                               n_faces_ * sizeof(float), reflectivity_vis.data(),
                               0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("clEnqueueWriteBuffer(reflectivity_vis) failed: ") +
                                 clErrorString(err));
    }

    visible_properties_uploaded_ = true;
}

void RadiosityOpenCLSolver::computeScratchMaxima(int n_segments, double* out)
{
    cl_command_queue queue = context_->queue();
    cl_int err;
    auto checkErr = [](cl_int e, const char* op) {
        if (e != CL_SUCCESS) {
            throw std::runtime_error(std::string(op) + " failed: " + clErrorString(e));
        }
    };

    const size_t local_size = config_.work_group_size;
    const size_t total = static_cast<size_t>(n_segments) * band_segment_;
    const int n_total = static_cast<int>(total);
    const size_t local_mem_size = local_size * sizeof(float);

    err = clSetKernelArg(max_reduction_kernel_, 0, sizeof(cl_mem), &buf_resid_scratch_);
    checkErr(err, "clSetKernelArg(max_reduction,input)");
    err = clSetKernelArg(max_reduction_kernel_, 1, sizeof(cl_mem), &buf_partial_max4_);
    checkErr(err, "clSetKernelArg(max_reduction,partial_max)");
    err = clSetKernelArg(max_reduction_kernel_, 2, sizeof(int), &n_total);
    checkErr(err, "clSetKernelArg(max_reduction,n)");
    err = clSetKernelArg(max_reduction_kernel_, 3, local_mem_size, nullptr);
    checkErr(err, "clSetKernelArg(max_reduction,shared)");

    err = clEnqueueNDRangeKernel(queue, max_reduction_kernel_, 1, nullptr,
                                 &total, &local_size, 0, nullptr, nullptr);
    checkErr(err, "clEnqueueNDRangeKernel(max_reduction)");

    // One blocking read returns every partial maximum this check needs. The
    // final maximum of each segment is taken on the host.
    const size_t n_partials = static_cast<size_t>(n_segments) * n_reduction_groups_;
    std::vector<float> partials(n_partials);
    err = clEnqueueReadBuffer(queue, buf_partial_max4_, CL_TRUE, 0,
                              n_partials * sizeof(float),
                              partials.data(), 0, nullptr, nullptr);
    checkErr(err, "clEnqueueReadBuffer(partial_max)");

    for (int seg = 0; seg < n_segments; ++seg) {
        float m = 0.0f;
        const size_t base = static_cast<size_t>(seg) * n_reduction_groups_;
        for (size_t i = 0; i < n_reduction_groups_; ++i) {
            m = std::max(m, partials[base + i]);
        }
        out[seg] = static_cast<double>(m);
    }
}

namespace {
/**
 * @brief Scoped timer that logs the wall time of one solve when
 *        PTM_LOG_GPU_DISPATCH is on.
 *
 * A solve is many SpMV and Jacobi kernels with host synchronization between
 * them, so the logged time is an upper bound on any single dispatch.
 */
struct RadiositySolveTimer {
    const char* what;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    explicit RadiositySolveTimer(const char* w) : what(w) {}
    ~RadiositySolveTimer() {
        if (!gpu::gpuDispatchLogOn()) return;
        char buf[160];
        std::snprintf(buf, sizeof(buf), "path=radiosity %s_ms=%.3f (one solve = many kernels; upper bound per dispatch)",
                      what, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        gpu::gpuDispatchLog(buf);
    }
};
}  // namespace

void RadiosityOpenCLSolver::solve(
    const std::vector<float>& temperatures,
    const std::vector<float>& solar_flux,
    std::vector<float>& indirect_flux_out)
{
    RadiositySolveTimer solve_timer("solve");
    if (!initialized_) {
        throw std::runtime_error("RadiosityOpenCLSolver not initialized");
    }

    if (!view_factors_uploaded_) {
        throw std::runtime_error("View factors not uploaded to GPU");
    }

    if (!properties_uploaded_) {
        throw std::runtime_error("Face properties not uploaded to GPU");
    }

    auto start = std::chrono::high_resolution_clock::now();
    last_traversals_ = 0;

    cl_command_queue queue = context_->queue();
    int n_faces = static_cast<int>(n_faces_);
    const int seg = static_cast<int>(band_segment_);
    cl_int err;

    // Helper for error checking without CL_CHECK macro (avoids SIGILL issue)
    auto checkErr = [](cl_int e, const char* op) {
        if (e != CL_SUCCESS) {
            throw std::runtime_error(std::string(op) + " failed: " + clErrorString(e));
        }
    };

    // Calculate global/local sizes
    size_t global_size = ((n_faces_ + config_.work_group_size - 1) /
                          config_.work_group_size) * config_.work_group_size;
    size_t local_size = config_.work_group_size;

    // Upload temperatures and solar flux
    err = clEnqueueWriteBuffer(queue, buf_temperatures_, CL_FALSE, 0,
                               temperatures.size() * sizeof(float),
                               temperatures.data(), 0, nullptr, nullptr);
    checkErr(err, "clEnqueueWriteBuffer(temperatures)");

    err = clEnqueueWriteBuffer(queue, buf_solar_flux_, CL_TRUE, 0,
                               solar_flux.size() * sizeof(float),
                               solar_flux.data(), 0, nullptr, nullptr);
    checkErr(err, "clEnqueueWriteBuffer(solar_flux)");

    // Compute thermal emission: E = eps * sigma * T^4
    {
        int arg = 0;
        err = clSetKernelArg(emission_kernel_, arg++, sizeof(cl_mem), &buf_temperatures_);
        checkErr(err, "clSetKernelArg(emission_kernel,temperatures)");
        err = clSetKernelArg(emission_kernel_, arg++, sizeof(cl_mem), &buf_emissivity_);
        checkErr(err, "clSetKernelArg(emission_kernel,emissivity)");
        err = clSetKernelArg(emission_kernel_, arg++, sizeof(cl_mem), &buf_emission_);
        checkErr(err, "clSetKernelArg(emission_kernel,emission)");
        err = clSetKernelArg(emission_kernel_, arg++, sizeof(int), &n_faces);
        checkErr(err, "clSetKernelArg(emission_kernel,n_faces)");

        err = clEnqueueNDRangeKernel(queue, emission_kernel_, 1, nullptr,
                                     &global_size, &local_size, 0, nullptr, nullptr);
        checkErr(err, "clEnqueueNDRangeKernel(emission_kernel)");
    }

    // Compute solar source: rho * Q_solar
    {
        int arg = 0;
        err = clSetKernelArg(solar_source_kernel_, arg++, sizeof(cl_mem), &buf_solar_flux_);
        checkErr(err, "clSetKernelArg(solar_source_kernel,solar_flux)");
        err = clSetKernelArg(solar_source_kernel_, arg++, sizeof(cl_mem), &buf_reflectivity_);
        checkErr(err, "clSetKernelArg(solar_source_kernel,reflectivity)");
        err = clSetKernelArg(solar_source_kernel_, arg++, sizeof(cl_mem), &buf_solar_source_);
        checkErr(err, "clSetKernelArg(solar_source_kernel,solar_source)");
        err = clSetKernelArg(solar_source_kernel_, arg++, sizeof(int), &n_faces);
        checkErr(err, "clSetKernelArg(solar_source_kernel,n_faces)");

        err = clEnqueueNDRangeKernel(queue, solar_source_kernel_, 1, nullptr,
                                     &global_size, &local_size, 0, nullptr, nullptr);
        checkErr(err, "clEnqueueNDRangeKernel(solar_source_kernel)");
    }

    // Starting radiosity: the previous solution when warm starting, else B = E.
    // The CPU solveJacobi() starts from E + rho Q. Here the reflected solar
    // term enters at the first Jacobi update.
    if (!config_.warm_start || !has_previous_solution_) {
        err = clEnqueueCopyBuffer(queue, buf_emission_, buf_radiosity_,
                                  0, 0, n_faces_ * sizeof(float),
                                  0, nullptr, nullptr);
        checkErr(err, "clEnqueueCopyBuffer(emission->radiosity)");
        has_previous_solution_ = true;
    }
    // Warm start: buf_radiosity_ already holds the previous solution.

    // Empty matrix: no exchange, so the indirect flux is zero.
    if (nnz_ == 0) {
        indirect_flux_out.assign(n_faces_, 0.0f);
        last_iterations_ = 0;
        last_residual_ = 0.0;
        converged_ = true;

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        last_solve_time_ms_ = duration.count() / 1000.0f;
        return;
    }

    // Jacobi iteration with a convergence check every resolved interval and at
    // the last iteration (resolveConvergenceCheckInterval()).
    converged_ = false;
    last_residual_ = std::numeric_limits<double>::max();
    // PTM_RAD_GPU_CHECK_INTERVAL, if set, was copied into
    // config_.convergence_check_interval by the constructor and is returned as pinned.
    const int resolved_interval =
        resolveConvergenceCheckInterval(config_.convergence_check_interval, nnz_);

    // Diagnostic per-iteration trace (PTM_RAD_ITER_TRACE set). Forces a check
    // every iteration and prints max|dB|, max|B| and their ratio to stderr.
    // PTM_RAD_ITER_TRACE_FULL=1 also ignores the stopping rule and runs all
    // max_iterations, to show the decay past the normal stop.
    static const bool iter_trace      = (std::getenv("PTM_RAD_ITER_TRACE") != nullptr);
    static const bool iter_trace_full = (std::getenv("PTM_RAD_ITER_TRACE_FULL") != nullptr);
    // Atomic: the multi-GPU pool submits solves on several device threads at once.
    static std::atomic<long> trace_solve_id{0};
    const long this_solve = iter_trace ? trace_solve_id.fetch_add(1) + 1 : 0;
    // The trace checks every iteration, which also moves the stopping point to
    // the iteration that converges, so the override is announced below.
    const int check_interval = iter_trace ? 1 : resolved_interval;

    if (!logged_check_interval_) {
        logged_check_interval_ = true;
        std::cout << "  [Radiosity GPU] convergence check every " << resolved_interval
                  << " Jacobi iteration" << (resolved_interval == 1 ? "" : "s")
                  << " ("
                  << (config_.convergence_check_interval > 0
                          ? "pinned"
                          : (resolved_interval == 1
                                 ? "auto: a traversal of this matrix costs more than a check"
                                 : "auto: a check costs more than a traversal of this matrix"))
                  << "; nnz = " << nnz_ << ")\n";
        if (check_interval != resolved_interval) {
            std::cout << "  [Radiosity GPU] PTM_RAD_ITER_TRACE=1: overriding that to a check "
                         "every iteration, so each solve stops on the iteration it converges "
                         "rather than at a multiple of " << resolved_interval
                      << ". Iteration counts and timings under the trace are NOT shipped cost.\n";
        }
    }

    for (int iter = 0; iter < config_.max_iterations; ++iter) {
        // SpMV: F_B = F * radiosity (single-buffer or chunked)
        enqueueSpMV(buf_radiosity_, buf_F_B_, global_size, local_size);

        // Jacobi update: B_new = E + rho Q + rho N (F B), N = row normalization
        {
            int arg = 0;
            err = clSetKernelArg(jacobi_kernel_, arg++, sizeof(cl_mem), &buf_emission_);
            checkErr(err, "clSetKernelArg(jacobi_kernel,emission)");
            err = clSetKernelArg(jacobi_kernel_, arg++, sizeof(cl_mem), &buf_solar_source_);
            checkErr(err, "clSetKernelArg(jacobi_kernel,solar_source)");
            err = clSetKernelArg(jacobi_kernel_, arg++, sizeof(cl_mem), &buf_reflectivity_);
            checkErr(err, "clSetKernelArg(jacobi_kernel,reflectivity)");
            err = clSetKernelArg(jacobi_kernel_, arg++, sizeof(cl_mem), &buf_F_B_);
            checkErr(err, "clSetKernelArg(jacobi_kernel,F_B)");
            err = clSetKernelArg(jacobi_kernel_, arg++, sizeof(cl_mem), &buf_row_norm_);
            checkErr(err, "clSetKernelArg(jacobi_kernel,row_norm)");
            err = clSetKernelArg(jacobi_kernel_, arg++, sizeof(cl_mem), &buf_radiosity_);
            checkErr(err, "clSetKernelArg(jacobi_kernel,radiosity)");
            err = clSetKernelArg(jacobi_kernel_, arg++, sizeof(cl_mem), &buf_radiosity_new_);
            checkErr(err, "clSetKernelArg(jacobi_kernel,radiosity_new)");
            err = clSetKernelArg(jacobi_kernel_, arg++, sizeof(cl_mem), &buf_resid_scratch_);
            checkErr(err, "clSetKernelArg(jacobi_kernel,resid_scratch)");
            err = clSetKernelArg(jacobi_kernel_, arg++, sizeof(int), &seg);
            checkErr(err, "clSetKernelArg(jacobi_kernel,seg)");
            err = clSetKernelArg(jacobi_kernel_, arg++, sizeof(int), &n_faces);
            checkErr(err, "clSetKernelArg(jacobi_kernel,n_faces)");

            err = clEnqueueNDRangeKernel(queue, jacobi_kernel_, 1, nullptr,
                                         &global_size, &local_size, 0, nullptr, nullptr);
            checkErr(err, "clEnqueueNDRangeKernel(jacobi_kernel)");
        }

        // Swap radiosity buffers
        std::swap(buf_radiosity_, buf_radiosity_new_);

        // Convergence check every check_interval iterations and at the last one
        if ((iter + 1) % check_interval == 0 || iter == config_.max_iterations - 1) {
            // One reduction launch and one read give max|dB| and max|B|.
            double m[2] = {0.0, 0.0};
            computeScratchMaxima(2, m);
            const double max_change = m[0];
            const double max_val = m[1];
            const StopTest st = radiosityStopTest(max_change, max_val,
                                                  config_.convergence_tolerance);

            last_residual_ = st.residual;
            last_iterations_ = iter + 1;

            if (iter_trace) {
                const double rel = (max_val > 1e-10) ? max_change / max_val : max_change;
                std::fprintf(stderr,
                             "[rad-trace] gpu solve=%ld iter=%d dB_abs=%.6e B_max=%.6e rel=%.6e\n",
                             this_solve, iter + 1, max_change, max_val, rel);
            }

            if (st.converged && !iter_trace_full) {
                converged_ = true;
                break;
            }
        }
    }

    // One more traversal gives F B for the final radiosity.
    enqueueSpMV(buf_radiosity_, buf_F_B_, global_size, local_size);

    // Absorbed indirect flux: Q_ind = eps N (F B)
    {
        int arg = 0;
        err = clSetKernelArg(indirect_flux_kernel_, arg++, sizeof(cl_mem), &buf_emissivity_);
        checkErr(err, "clSetKernelArg(indirect_flux_kernel,emissivity)");
        err = clSetKernelArg(indirect_flux_kernel_, arg++, sizeof(cl_mem), &buf_F_B_);
        checkErr(err, "clSetKernelArg(indirect_flux_kernel,F_B)");
        err = clSetKernelArg(indirect_flux_kernel_, arg++, sizeof(cl_mem), &buf_row_norm_);
        checkErr(err, "clSetKernelArg(indirect_flux_kernel,row_norm)");
        err = clSetKernelArg(indirect_flux_kernel_, arg++, sizeof(cl_mem), &buf_indirect_flux_);
        checkErr(err, "clSetKernelArg(indirect_flux_kernel,indirect_flux)");
        err = clSetKernelArg(indirect_flux_kernel_, arg++, sizeof(int), &n_faces);
        checkErr(err, "clSetKernelArg(indirect_flux_kernel,n_faces)");

        err = clEnqueueNDRangeKernel(queue, indirect_flux_kernel_, 1, nullptr,
                                     &global_size, &local_size, 0, nullptr, nullptr);
        checkErr(err, "clEnqueueNDRangeKernel(indirect_flux_kernel)");
    }

    // Download indirect flux
    indirect_flux_out.resize(n_faces_);
    err = clEnqueueReadBuffer(queue, buf_indirect_flux_, CL_TRUE, 0,
                              n_faces_ * sizeof(float),
                              indirect_flux_out.data(), 0, nullptr, nullptr);
    checkErr(err, "clEnqueueReadBuffer(indirect_flux)");

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    last_solve_time_ms_ = duration.count() / 1000.0f;
}

void RadiosityOpenCLSolver::solveTwoBandFused(
    const std::vector<float>& temperatures,
    const std::vector<float>& solar_flux,
    std::vector<float>& indirect_ir_out,
    std::vector<float>& indirect_vis_out)
{
    RadiositySolveTimer solve_timer("solve_two_band");
    if (!initialized_) {
        throw std::runtime_error("RadiosityOpenCLSolver not initialized");
    }
    if (!view_factors_uploaded_) {
        throw std::runtime_error("View factors not uploaded to GPU");
    }
    if (!properties_uploaded_) {
        throw std::runtime_error("Face properties not uploaded to GPU");
    }
    if (!visible_properties_uploaded_) {
        throw std::runtime_error(
            "solveTwoBandFused: visible-band properties were never uploaded "
            "(uploadVisibleProperties). Refusing to run a two-band solve against "
            "the IR albedo on both bands.");
    }

    auto start = std::chrono::high_resolution_clock::now();
    last_traversals_ = 0;

    cl_command_queue queue = context_->queue();
    const int n_faces = static_cast<int>(n_faces_);
    const int seg = static_cast<int>(band_segment_);
    cl_int err;
    auto checkErr = [](cl_int e, const char* op) {
        if (e != CL_SUCCESS) {
            throw std::runtime_error(std::string(op) + " failed: " + clErrorString(e));
        }
    };

    const size_t global_size = ((n_faces_ + config_.work_group_size - 1) /
                                config_.work_group_size) * config_.work_group_size;
    const size_t local_size = config_.work_group_size;

    // Sources. IR band: E = eps sigma T^4 (emission_kernel with the IR
    // emissivity). Visible band: A Q (solar_source_kernel with the visible
    // reflectivity A). The unfused route builds the same two buffers.
    err = clEnqueueWriteBuffer(queue, buf_temperatures_, CL_FALSE, 0,
                               temperatures.size() * sizeof(float),
                               temperatures.data(), 0, nullptr, nullptr);
    checkErr(err, "clEnqueueWriteBuffer(temperatures)");
    err = clEnqueueWriteBuffer(queue, buf_solar_flux_, CL_TRUE, 0,
                               solar_flux.size() * sizeof(float),
                               solar_flux.data(), 0, nullptr, nullptr);
    checkErr(err, "clEnqueueWriteBuffer(solar_flux)");

    {
        int arg = 0;
        err = clSetKernelArg(emission_kernel_, arg++, sizeof(cl_mem), &buf_temperatures_);
        checkErr(err, "clSetKernelArg(emission_kernel,temperatures)");
        err = clSetKernelArg(emission_kernel_, arg++, sizeof(cl_mem), &buf_emissivity_);
        checkErr(err, "clSetKernelArg(emission_kernel,emissivity)");
        err = clSetKernelArg(emission_kernel_, arg++, sizeof(cl_mem), &buf_emission_);
        checkErr(err, "clSetKernelArg(emission_kernel,emission)");
        err = clSetKernelArg(emission_kernel_, arg++, sizeof(int), &n_faces);
        checkErr(err, "clSetKernelArg(emission_kernel,n_faces)");
        err = clEnqueueNDRangeKernel(queue, emission_kernel_, 1, nullptr,
                                     &global_size, &local_size, 0, nullptr, nullptr);
        checkErr(err, "clEnqueueNDRangeKernel(emission_kernel)");
    }
    {
        int arg = 0;
        err = clSetKernelArg(solar_source_kernel_, arg++, sizeof(cl_mem), &buf_solar_flux_);
        checkErr(err, "clSetKernelArg(solar_source_kernel,solar_flux)");
        err = clSetKernelArg(solar_source_kernel_, arg++, sizeof(cl_mem), &buf_reflectivity_vis_);
        checkErr(err, "clSetKernelArg(solar_source_kernel,reflectivity_vis)");
        err = clSetKernelArg(solar_source_kernel_, arg++, sizeof(cl_mem), &buf_solar_source_);
        checkErr(err, "clSetKernelArg(solar_source_kernel,solar_source)");
        err = clSetKernelArg(solar_source_kernel_, arg++, sizeof(int), &n_faces);
        checkErr(err, "clSetKernelArg(solar_source_kernel,n_faces)");
        err = clEnqueueNDRangeKernel(queue, solar_source_kernel_, 1, nullptr,
                                     &global_size, &local_size, 0, nullptr, nullptr);
        checkErr(err, "clEnqueueNDRangeKernel(solar_source_kernel)");
    }

    // Cold start on every call, as in the unfused route with warm_start off
    // (RadiositySolver sets it off for two-band runs). The IR band starts at E.
    // The visible band starts at 0, which is the emission of the unfused
    // visible solve (temperatures 0). A warm start would change results.
    err = clEnqueueCopyBuffer(queue, buf_emission_, buf_radiosity_,
                              0, 0, n_faces_ * sizeof(float), 0, nullptr, nullptr);
    checkErr(err, "clEnqueueCopyBuffer(emission->radiosity_ir)");
    err = clEnqueueCopyBuffer(queue, buf_zeros_, buf_radiosity_vis_,
                              0, 0, n_faces_ * sizeof(float), 0, nullptr, nullptr);
    checkErr(err, "clEnqueueCopyBuffer(zeros->radiosity_vis)");
    has_previous_solution_ = true;

    if (nnz_ == 0) {
        indirect_ir_out.assign(n_faces_, 0.0f);
        indirect_vis_out.assign(n_faces_, 0.0f);
        last_iterations_ = last_iterations_ir_ = last_iterations_vis_ = 0;
        last_residual_ = 0.0;
        converged_ = true;
        last_solve_time_ms_ = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::high_resolution_clock::now() - start).count() / 1000.0f;
        return;
    }

    // Fused Jacobi iteration
    converged_ = false;
    last_residual_ = std::numeric_limits<double>::max();
    const int resolved_interval =
        resolveConvergenceCheckInterval(config_.convergence_check_interval, nnz_);

    static const bool iter_trace      = (std::getenv("PTM_RAD_ITER_TRACE") != nullptr);
    static const bool iter_trace_full = (std::getenv("PTM_RAD_ITER_TRACE_FULL") != nullptr);
    static std::atomic<long> trace_solve_id_2b{0};
    const long this_solve = iter_trace ? trace_solve_id_2b.fetch_add(1) + 1 : 0;
    const int check_interval = iter_trace ? 1 : resolved_interval;

    if (!logged_check_interval_) {
        logged_check_interval_ = true;
        std::cout << "  [Radiosity GPU] convergence check every " << resolved_interval
                  << " Jacobi iteration" << (resolved_interval == 1 ? "" : "s")
                  << " ("
                  << (config_.convergence_check_interval > 0
                          ? "pinned"
                          : (resolved_interval == 1
                                 ? "auto: a traversal of this matrix costs more than a check"
                                 : "auto: a check costs more than a traversal of this matrix"))
                  << "; nnz = " << nnz_ << "); FUSED two-band: one width-2 traversal "
                     "serves both bands while both iterate.\n";
        if (check_interval != resolved_interval) {
            std::cout << "  [Radiosity GPU] PTM_RAD_ITER_TRACE=1: overriding that to a check "
                         "every iteration, so each solve stops on the iteration it converges "
                         "rather than at a multiple of " << resolved_interval
                      << ". Iteration counts and timings under the trace are NOT shipped cost.\n";
        }
    }

    bool conv_ir = false, conv_vis = false;
    int it_ir = 0, it_vis = 0;
    double res_ir = std::numeric_limits<double>::max();
    double res_vis = std::numeric_limits<double>::max();

    for (int iter = 0; iter < config_.max_iterations && !(conv_ir && conv_vis); ++iter) {
        const int mask = (conv_ir ? 0 : 1) | (conv_vis ? 0 : 2);

        if (mask == 3) {
            enqueueSpMV2(buf_radiosity_, buf_radiosity_vis_, buf_F_B_, buf_F_B_vis_);
        } else if (mask == 1) {
            enqueueSpMV(buf_radiosity_, buf_F_B_, global_size, local_size);
        } else {
            enqueueSpMV(buf_radiosity_vis_, buf_F_B_vis_, global_size, local_size);
        }

        {
            int arg = 0;
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(cl_mem), &buf_emission_);
            checkErr(err, "clSetKernelArg(jacobi2,ir_source)");
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(cl_mem), &buf_reflectivity_);
            checkErr(err, "clSetKernelArg(jacobi2,ir_refl)");
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(cl_mem), &buf_F_B_);
            checkErr(err, "clSetKernelArg(jacobi2,ir_F_B)");
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(cl_mem), &buf_solar_source_);
            checkErr(err, "clSetKernelArg(jacobi2,vis_source)");
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(cl_mem), &buf_reflectivity_vis_);
            checkErr(err, "clSetKernelArg(jacobi2,vis_refl)");
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(cl_mem), &buf_F_B_vis_);
            checkErr(err, "clSetKernelArg(jacobi2,vis_F_B)");
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(cl_mem), &buf_row_norm_);
            checkErr(err, "clSetKernelArg(jacobi2,row_norm)");
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(cl_mem), &buf_radiosity_);
            checkErr(err, "clSetKernelArg(jacobi2,B_ir_old)");
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(cl_mem), &buf_radiosity_new_);
            checkErr(err, "clSetKernelArg(jacobi2,B_ir_new)");
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(cl_mem), &buf_radiosity_vis_);
            checkErr(err, "clSetKernelArg(jacobi2,B_vis_old)");
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(cl_mem), &buf_radiosity_vis_new_);
            checkErr(err, "clSetKernelArg(jacobi2,B_vis_new)");
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(cl_mem), &buf_resid_scratch_);
            checkErr(err, "clSetKernelArg(jacobi2,resid_scratch)");
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(int), &seg);
            checkErr(err, "clSetKernelArg(jacobi2,seg)");
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(int), &mask);
            checkErr(err, "clSetKernelArg(jacobi2,active_mask)");
            err = clSetKernelArg(jacobi2_kernel_, arg++, sizeof(int), &n_faces);
            checkErr(err, "clSetKernelArg(jacobi2,n_faces)");
            err = clEnqueueNDRangeKernel(queue, jacobi2_kernel_, 1, nullptr,
                                         &global_size, &local_size, 0, nullptr, nullptr);
            checkErr(err, "clEnqueueNDRangeKernel(jacobi2_kernel)");
        }

        if (!conv_ir)  { std::swap(buf_radiosity_, buf_radiosity_new_);         it_ir  = iter + 1; }
        if (!conv_vis) { std::swap(buf_radiosity_vis_, buf_radiosity_vis_new_); it_vis = iter + 1; }

        if ((iter + 1) % check_interval == 0 || iter == config_.max_iterations - 1) {
            double dB_ir = 0.0, B_ir = 0.0, dB_vis = 0.0, B_vis = 0.0;
            double m[4] = {0.0, 0.0, 0.0, 0.0};
            computeScratchMaxima(4, m);
            dB_ir = m[0]; B_ir = m[1]; dB_vis = m[2]; B_vis = m[3];

            if (iter_trace) {
                const double rel_ir  = (B_ir  > 1e-10) ? dB_ir  / B_ir  : dB_ir;
                const double rel_vis = (B_vis > 1e-10) ? dB_vis / B_vis : dB_vis;
                std::fprintf(stderr,
                             "[rad-trace] gpu-2band-ir solve=%ld iter=%d dB_abs=%.6e "
                             "B_max=%.6e rel=%.6e%s\n",
                             this_solve, iter + 1, dB_ir, B_ir, rel_ir,
                             conv_ir ? " (frozen)" : "");
                std::fprintf(stderr,
                             "[rad-trace] gpu-2band-vis solve=%ld iter=%d dB_abs=%.6e "
                             "B_max=%.6e rel=%.6e%s\n",
                             this_solve, iter + 1, dB_vis, B_vis, rel_vis,
                             conv_vis ? " (frozen)" : "");
            }

            // Stopping test for each band still iterating, as in the CPU fused
            // solver. Each band is scored on its own max|dB| and max|B|, so the
            // dim band's stop does not depend on the bright band's scale. A
            // frozen band is not scored again, because nothing writes its scratch
            // segments after it freezes. It keeps the residual it stopped on.
            const double tol = config_.convergence_tolerance;
            if (!conv_ir) {
                const StopTest st = radiosityStopTest(dB_ir, B_ir, tol);
                res_ir = st.residual;
                if (st.converged && !iter_trace_full) conv_ir = true;
            }
            if (!conv_vis) {
                const StopTest st = radiosityStopTest(dB_vis, B_vis, tol);
                res_vis = st.residual;
                if (st.converged && !iter_trace_full) conv_vis = true;
            }
        }
    }

    last_iterations_ir_  = it_ir;
    last_iterations_vis_ = it_vis;
    // getLastIterations() reports the visible band, the band the unfused route
    // solves last.
    last_iterations_ = it_vis;
    // A two-band solve has converged only when both bands have, and its residual
    // is the larger of the two, as in solveTwoBandJacobiFused().
    converged_ = conv_ir && conv_vis;
    last_residual_ = std::max(res_ir, res_vis);

    // Final width-2 traversal and absorbed flux for both bands
    enqueueSpMV2(buf_radiosity_, buf_radiosity_vis_, buf_F_B_, buf_F_B_vis_);
    {
        int arg = 0;
        err = clSetKernelArg(indirect_flux2_kernel_, arg++, sizeof(cl_mem), &buf_emissivity_);
        checkErr(err, "clSetKernelArg(indirect_flux2,ir_absorb)");
        err = clSetKernelArg(indirect_flux2_kernel_, arg++, sizeof(cl_mem), &buf_F_B_);
        checkErr(err, "clSetKernelArg(indirect_flux2,ir_F_B)");
        err = clSetKernelArg(indirect_flux2_kernel_, arg++, sizeof(cl_mem), &buf_emissivity_vis_);
        checkErr(err, "clSetKernelArg(indirect_flux2,vis_absorb)");
        err = clSetKernelArg(indirect_flux2_kernel_, arg++, sizeof(cl_mem), &buf_F_B_vis_);
        checkErr(err, "clSetKernelArg(indirect_flux2,vis_F_B)");
        err = clSetKernelArg(indirect_flux2_kernel_, arg++, sizeof(cl_mem), &buf_row_norm_);
        checkErr(err, "clSetKernelArg(indirect_flux2,row_norm)");
        err = clSetKernelArg(indirect_flux2_kernel_, arg++, sizeof(cl_mem), &buf_indirect_flux_);
        checkErr(err, "clSetKernelArg(indirect_flux2,ir_out)");
        err = clSetKernelArg(indirect_flux2_kernel_, arg++, sizeof(cl_mem), &buf_indirect_flux_vis_);
        checkErr(err, "clSetKernelArg(indirect_flux2,vis_out)");
        err = clSetKernelArg(indirect_flux2_kernel_, arg++, sizeof(int), &n_faces);
        checkErr(err, "clSetKernelArg(indirect_flux2,n_faces)");
        err = clEnqueueNDRangeKernel(queue, indirect_flux2_kernel_, 1, nullptr,
                                     &global_size, &local_size, 0, nullptr, nullptr);
        checkErr(err, "clEnqueueNDRangeKernel(indirect_flux2_kernel)");
    }

    indirect_ir_out.resize(n_faces_);
    indirect_vis_out.resize(n_faces_);
    err = clEnqueueReadBuffer(queue, buf_indirect_flux_, CL_FALSE, 0,
                              n_faces_ * sizeof(float),
                              indirect_ir_out.data(), 0, nullptr, nullptr);
    checkErr(err, "clEnqueueReadBuffer(indirect_flux_ir)");
    err = clEnqueueReadBuffer(queue, buf_indirect_flux_vis_, CL_TRUE, 0,
                              n_faces_ * sizeof(float),
                              indirect_vis_out.data(), 0, nullptr, nullptr);
    checkErr(err, "clEnqueueReadBuffer(indirect_flux_vis)");

    last_solve_time_ms_ = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - start).count() / 1000.0f;
}

void RadiosityOpenCLSolver::synchronize() {
    if (context_) {
        context_->finish();
    }
}

const OpenCLDeviceInfo& RadiosityOpenCLSolver::getDeviceInfo() const {
    static OpenCLDeviceInfo empty;
    return context_ ? context_->deviceInfo() : empty;
}

void RadiosityOpenCLSolver::release() {
    // Ensure all GPU operations are finished before releasing resources
    if (context_) {
        context_->finish();
    }

    // Release kernels
    if (spmv_kernel_) {
        clReleaseKernel(spmv_kernel_);
        spmv_kernel_ = nullptr;
    }
    if (spmv_vector_kernel_) {
        clReleaseKernel(spmv_vector_kernel_);
        spmv_vector_kernel_ = nullptr;
    }
    if (max_reduction_kernel_) {
        clReleaseKernel(max_reduction_kernel_);
        max_reduction_kernel_ = nullptr;
    }
    if (emission_kernel_) {
        clReleaseKernel(emission_kernel_);
        emission_kernel_ = nullptr;
    }
    if (solar_source_kernel_) {
        clReleaseKernel(solar_source_kernel_);
        solar_source_kernel_ = nullptr;
    }
    if (jacobi_kernel_) {
        clReleaseKernel(jacobi_kernel_);
        jacobi_kernel_ = nullptr;
    }
    if (indirect_flux_kernel_) {
        clReleaseKernel(indirect_flux_kernel_);
        indirect_flux_kernel_ = nullptr;
    }
    if (spmv_chunk_kernel_) {
        clReleaseKernel(spmv_chunk_kernel_);
        spmv_chunk_kernel_ = nullptr;
    }
    if (spmv_vector_chunk_kernel_) {
        clReleaseKernel(spmv_vector_chunk_kernel_);
        spmv_vector_chunk_kernel_ = nullptr;
    }
    if (spmv_vector2_kernel_) {
        clReleaseKernel(spmv_vector2_kernel_);
        spmv_vector2_kernel_ = nullptr;
    }
    if (spmv_vector2_chunk_kernel_) {
        clReleaseKernel(spmv_vector2_chunk_kernel_);
        spmv_vector2_chunk_kernel_ = nullptr;
    }
    if (jacobi2_kernel_) {
        clReleaseKernel(jacobi2_kernel_);
        jacobi2_kernel_ = nullptr;
    }
    if (indirect_flux2_kernel_) {
        clReleaseKernel(indirect_flux2_kernel_);
        indirect_flux2_kernel_ = nullptr;
    }

    // Release program
    if (program_) {
        clReleaseProgram(program_);
        program_ = nullptr;
    }

    // Release CSR buffers
    if (buf_csr_values_) { clReleaseMemObject(buf_csr_values_); buf_csr_values_ = nullptr; }
    if (buf_csr_col_indices_) { clReleaseMemObject(buf_csr_col_indices_); buf_csr_col_indices_ = nullptr; }
    if (buf_csr_row_ptrs_) { clReleaseMemObject(buf_csr_row_ptrs_); buf_csr_row_ptrs_ = nullptr; }

    // Release chunked CSR sub-buffers
    releaseChunkBuffers();

    // Release state buffers
    if (buf_radiosity_) { clReleaseMemObject(buf_radiosity_); buf_radiosity_ = nullptr; }
    if (buf_radiosity_new_) { clReleaseMemObject(buf_radiosity_new_); buf_radiosity_new_ = nullptr; }
    if (buf_F_B_) { clReleaseMemObject(buf_F_B_); buf_F_B_ = nullptr; }

    // Release input/output buffers
    if (buf_temperatures_) { clReleaseMemObject(buf_temperatures_); buf_temperatures_ = nullptr; }
    if (buf_solar_flux_) { clReleaseMemObject(buf_solar_flux_); buf_solar_flux_ = nullptr; }
    if (buf_emission_) { clReleaseMemObject(buf_emission_); buf_emission_ = nullptr; }
    if (buf_solar_source_) { clReleaseMemObject(buf_solar_source_); buf_solar_source_ = nullptr; }
    if (buf_indirect_flux_) { clReleaseMemObject(buf_indirect_flux_); buf_indirect_flux_ = nullptr; }

    // Release property buffers
    if (buf_emissivity_) { clReleaseMemObject(buf_emissivity_); buf_emissivity_ = nullptr; }
    if (buf_reflectivity_) { clReleaseMemObject(buf_reflectivity_); buf_reflectivity_ = nullptr; }
    if (buf_row_norm_) { clReleaseMemObject(buf_row_norm_); buf_row_norm_ = nullptr; }

    // Release the visible band's state (only allocated on a two-band solver)
    if (buf_radiosity_vis_) { clReleaseMemObject(buf_radiosity_vis_); buf_radiosity_vis_ = nullptr; }
    if (buf_radiosity_vis_new_) { clReleaseMemObject(buf_radiosity_vis_new_); buf_radiosity_vis_new_ = nullptr; }
    if (buf_F_B_vis_) { clReleaseMemObject(buf_F_B_vis_); buf_F_B_vis_ = nullptr; }
    if (buf_emissivity_vis_) { clReleaseMemObject(buf_emissivity_vis_); buf_emissivity_vis_ = nullptr; }
    if (buf_reflectivity_vis_) { clReleaseMemObject(buf_reflectivity_vis_); buf_reflectivity_vis_ = nullptr; }
    if (buf_indirect_flux_vis_) { clReleaseMemObject(buf_indirect_flux_vis_); buf_indirect_flux_vis_ = nullptr; }
    if (buf_zeros_) { clReleaseMemObject(buf_zeros_); buf_zeros_ = nullptr; }
    if (buf_partial_max4_) { clReleaseMemObject(buf_partial_max4_); buf_partial_max4_ = nullptr; }
    band_segment_ = 0;
    visible_properties_uploaded_ = false;

    // Release convergence buffer
    if (buf_resid_scratch_) { clReleaseMemObject(buf_resid_scratch_); buf_resid_scratch_ = nullptr; }

    // Release context
    context_.reset();

    initialized_ = false;
    view_factors_uploaded_ = false;
    properties_uploaded_ = false;
    has_previous_solution_ = false;
}

}  // namespace opencl
}  // namespace gpu

#endif  // PTM_GPU_OPENCL
