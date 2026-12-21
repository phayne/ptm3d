/**
 * @file thermal_kernels.cpp
 * @brief HIP and CUDA kernels for the batched 1-D thermal solver.
 *
 * One thread owns one face's depth column in per-thread arrays. Per-node arrays are
 * layer-major (index layer * n_faces + face), so the threads of a block read adjacent
 * addresses. The surface emission is linearized about the start-of-step temperature
 * instead of solved by Newton iteration. Only the HIP and CUDA builds compile this file,
 * so the OpenCL build and the test suite do not exercise it.
 */

#include "thermal_kernels.h"
#include "gpu_config.h"

#if PTM_GPU_ENABLED

#include <cmath>

namespace gpu {
namespace kernels {

/**
 * @brief cp(T) = base + T (coeffs[0] + T (coeffs[1] + ...)) by Horner's rule.
 *
 * @param T        Temperature [K]
 * @param coeffs   Coefficients of T, T^2, ...
 * @param n_coeffs Length of coeffs. 0 returns base.
 * @param base     Constant term cp0 [J kg^-1 K^-1]
 * @return cp [J kg^-1 K^-1]
 */
__device__ __forceinline__
float evalPolynomial(float T, const float* coeffs, int n_coeffs, float base) {
    if (n_coeffs == 0) return base;

    float result = coeffs[n_coeffs - 1];
    for (int j = n_coeffs - 2; j >= 0; --j) {
        result = result * T + coeffs[j];
    }
    return base + T * result;
}

/**
 * @brief k = kc (1 + R350 T^3) with R350 = chi/350^3 (Hayne et al., 2017, Eq. A4).
 *
 * Same law as Profile::update_k (thermal_model.cpp) and the Hayne branch of the
 * OpenCL kernel. This backend is not exercised by the OpenCL build or the tests.
 *
 * @param T    Temperature [K]
 * @param kc   Contact conductivity [W m^-1 K^-1]
 * @param R350 chi/350^3 [K^-3]
 * @return k [W m^-1 K^-1]
 */
__device__ __forceinline__
float computeK(float T, float kc, float R350) {
    float T2 = T * T;
    float T3 = T2 * T;
    return kc * (1.0f + R350 * T3);
}

/**
 * @brief Property update, one thread per node. See launchMaterialUpdateKernel.
 */
__global__
void materialUpdateKernel(
    const float* __restrict__ T,
    float* __restrict__ k,
    float* __restrict__ cp,
    float* __restrict__ kappa,
    const float* __restrict__ rho,
    const float* __restrict__ kc,
    float R350,
    const float* __restrict__ cp_coeffs,
    int n_cp_coeffs,
    float cp0,
    int n_faces,
    int n_layers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_faces * n_layers;

    if (idx >= total) return;

    float Ti = T[idx];

    float ki = computeK(Ti, kc[idx], R350);
    k[idx] = ki;

    float cpi = evalPolynomial(Ti, cp_coeffs, n_cp_coeffs, cp0);
    cp[idx] = cpi;

    float rhoi = rho[idx];
    kappa[idx] = ki / (rhoi * cpi);
}

void launchMaterialUpdateKernel(
    const float* T,
    float* k,
    float* cp,
    float* kappa,
    const float* rho,
    const float* kc,
    float R350,
    const float* cp_coeffs,
    int n_cp_coeffs,
    float cp0,
    int n_faces,
    int n_layers,
    const LaunchParams& params)
{
    int total = n_faces * n_layers;
    int grid = (total + params.block_size - 1) / params.block_size;

    #if PTM_GPU_HIP
    hipLaunchKernelGGL(materialUpdateKernel,
        dim3(grid), dim3(params.block_size), 0, params.stream,
        T, k, cp, kappa, rho, kc, R350, cp_coeffs, n_cp_coeffs, cp0,
        n_faces, n_layers);
    #elif PTM_GPU_CUDA
    materialUpdateKernel<<<grid, params.block_size, 0, params.stream>>>(
        T, k, cp, kappa, rho, kc, R350, cp_coeffs, n_cp_coeffs, cp0,
        n_faces, n_layers);
    #endif
}

/**
 * @brief Explicit surface-node update, one thread per face. See launchSurfaceBCKernel.
 */
__global__
void surfaceBCKernel(
    float* __restrict__ T,
    const float* __restrict__ flux,
    const float* __restrict__ k,
    const float* __restrict__ emissivity,
    float dz0,
    float sigma,
    float dt,
    int n_faces)
{
    int face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= n_faces) return;

    // Layer 0 of this face is at index face
    float T_surf = T[face];
    float k_surf = k[face];
    float eps = emissivity[face];
    float Q_in = flux[face];

    float T2 = T_surf * T_surf;
    float T3 = T2 * T_surf;
    float T4 = T2 * T2;

    float Q_rad = eps * sigma * T4;

    float Q_net = Q_in - Q_rad;

    // Denominator k0/dz0 + 4 eps sigma T0^3 [W m^-2 K^-1]. The increment
    // Q_net dt / denom has units [K s] (see launchSurfaceBCKernel).
    float rad_coeff = 4.0f * eps * sigma * T3;
    float cond_coeff = k_surf / dz0;

    float denom = cond_coeff + rad_coeff;
    if (denom > 1e-10f) {
        float dT = Q_net * dt / denom;
        // Increment clipped to [-10, 10]
        dT = fminf(fmaxf(dT, -10.0f), 10.0f);
        T[face] = T_surf + dT;
    }
}

void launchSurfaceBCKernel(
    float* T,
    const float* flux,
    const float* k,
    const float* emissivity,
    float dz0,
    float sigma,
    float dt,
    int n_faces,
    const LaunchParams& params)
{
    #if PTM_GPU_HIP
    hipLaunchKernelGGL(surfaceBCKernel,
        dim3(params.grid_size), dim3(params.block_size), 0, params.stream,
        T, flux, k, emissivity, dz0, sigma, dt, n_faces);
    #elif PTM_GPU_CUDA
    surfaceBCKernel<<<params.grid_size, params.block_size, 0, params.stream>>>(
        T, flux, k, emissivity, dz0, sigma, dt, n_faces);
    #endif
}

/**
 * @brief Crank-Nicolson column step from precomputed properties, one thread per face.
 *
 * The system is the one documented at launchCombinedThermalKernel (thermal_kernels.h).
 * The column and the tridiagonal coefficients live in per-thread arrays of length
 * MAX_REGISTER_LAYERS, which the compiler may place in registers or in private memory.
 */
__global__
void thermalSolverKernel(
    float* __restrict__ T_global,
    const float* __restrict__ k,
    const float* __restrict__ kappa,
    const float* __restrict__ rho,
    const float* __restrict__ cp,
    const float* __restrict__ flux,
    const float* __restrict__ emissivity,
    const float* __restrict__ z,
    const float* __restrict__ T_deep,
    const float* __restrict__ Qb,
    float sigma,
    float dt,
    int n_faces,
    int n_layers)
{
    int face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= n_faces) return;

    // Columns longer than the per-thread arrays are left unchanged, without an error
    if (n_layers > MAX_REGISTER_LAYERS) return;

    // 1. Load the column. Layer-major indexing makes the reads coalesced.
    float T_local[MAX_REGISTER_LAYERS];
    float kappa_local[MAX_REGISTER_LAYERS];

    #pragma unroll 8
    for (int i = 0; i < n_layers && i < MAX_REGISTER_LAYERS; ++i) {
        int idx = i * n_faces + face;  // SoA layout
        T_local[i] = T_global[idx];
        kappa_local[i] = kappa[idx];
    }

    float T_bot = T_deep[face];
    float Q_bot = Qb[face];
    float eps = emissivity[face];
    float Q_surf = flux[face];

    // 2. Tridiagonal system a[i] T'[i-1] + b[i] T'[i] + c[i] T'[i+1] = d[i] for the new T'

    float a[MAX_REGISTER_LAYERS];  // Lower diagonal
    float b[MAX_REGISTER_LAYERS];  // Main diagonal
    float c[MAX_REGISTER_LAYERS];  // Upper diagonal
    float d[MAX_REGISTER_LAYERS];  // RHS

    // Interior nodes 1 .. n_layers - 2. kappa_i is used for both links of node i.
    #pragma unroll 4
    for (int i = 1; i < n_layers - 1 && i < MAX_REGISTER_LAYERS - 1; ++i) {
        float dz_minus = z[i] - z[i-1];
        float dz_plus = z[i+1] - z[i];
        float dz_avg = 0.5f * (dz_minus + dz_plus);

        // Fourier numbers of the upper and lower links
        float r_minus = kappa_local[i] * dt / (dz_minus * dz_avg);
        float r_plus = kappa_local[i] * dt / (dz_plus * dz_avg);

        // Half of the flux divergence at the new time (left) and half at the old (d)
        a[i] = -0.5f * r_minus;
        c[i] = -0.5f * r_plus;
        b[i] = 1.0f + 0.5f * (r_minus + r_plus);

        d[i] = T_local[i] * (1.0f - 0.5f * (r_minus + r_plus))
             + 0.5f * r_minus * T_local[i-1]
             + 0.5f * r_plus * T_local[i+1];
    }

    // 3. Surface node: a cell of thickness dz0 with heat capacity. Emission is
    // linearized about T0, eps sigma T^4 ~ eps sigma T0^4 + h (T - T0) with
    // h = 4 eps sigma T0^3, and enters in Crank-Nicolson form. Bi r0 = h dt/(rho cp dz0).
    {
        float dz0 = z[1] - z[0];
        float k0 = k[face];  // k at layer 0

        float T0 = T_local[0];
        float T0_3 = T0 * T0 * T0;
        float T0_4 = T0_3 * T0;

        float r0 = kappa_local[0] * dt / (dz0 * dz0);

        float h_rad = 4.0f * eps * sigma * T0_3;  // [W m^-2 K^-1]
        float Bi = h_rad * dz0 / k0;  // Biot number

        a[0] = 0.0f;  // No node above the surface
        c[0] = -0.5f * r0;
        b[0] = 1.0f + 0.5f * r0 + 0.5f * Bi * r0;

        // r0 dz0/k0 = dt/(rho cp dz0). The + h T0 term with the -0.5 Bi r0 T0 above
        // leaves dt/(rho cp dz0) (Q - eps sigma T0^4 + h T0/2) on the right side.
        float Q_rad = eps * sigma * T0_4;
        float Q_net = Q_surf - Q_rad + h_rad * T0;  // Linearization correction
        d[0] = T0 * (1.0f - 0.5f * r0 - 0.5f * Bi * r0)
             + 0.5f * r0 * T_local[1]
             + r0 * dz0 / k0 * Q_net;
    }

    // 4. Bottom node. Where |Qb| > 1e-10, a cell of thickness dz_last heated by Qb.
    // Otherwise T is fixed at T_deep. The CPU solver and the OpenCL persistentThermalKernel
    // use T[n-1] = T[n-2] + Qb dz/k_{n-2} for every Qb.
    {
        int i = n_layers - 1;
        float dz_last = z[i] - z[i-1];

        if (fabsf(Q_bot) > 1e-10f) {
            float r = kappa_local[i] * dt / (dz_last * dz_last);
            a[i] = -0.5f * r;
            c[i] = 0.0f;
            b[i] = 1.0f + 0.5f * r;
            d[i] = T_local[i] * (1.0f - 0.5f * r)
                 + 0.5f * r * T_local[i-1]
                 + dt * Q_bot / (rho[i * n_faces + face] * cp[i * n_faces + face] * dz_last);
        } else {
            a[i] = 0.0f;
            c[i] = 0.0f;
            b[i] = 1.0f;
            d[i] = T_bot;
        }
    }

    // 5. Thomas algorithm, forward elimination (no pivoting)
    #pragma unroll 4
    for (int i = 1; i < n_layers && i < MAX_REGISTER_LAYERS; ++i) {
        float w = a[i] / b[i-1];
        b[i] = b[i] - w * c[i-1];
        d[i] = d[i] - w * d[i-1];
    }

    // 6. Back substitution
    T_local[n_layers - 1] = d[n_layers - 1] / b[n_layers - 1];

    #pragma unroll 4
    for (int i = n_layers - 2; i >= 0; --i) {
        T_local[i] = (d[i] - c[i] * T_local[i+1]) / b[i];
    }

    // 7. Store the column
    #pragma unroll 8
    for (int i = 0; i < n_layers && i < MAX_REGISTER_LAYERS; ++i) {
        int idx = i * n_faces + face;
        T_global[idx] = T_local[i];
    }
}

void launchThermalSolverKernel(
    float* T,
    const float* k,
    const float* kappa,
    const float* rho,
    const float* cp,
    const float* flux,
    const float* emissivity,
    const float* z,
    const float* T_deep,
    const float* Qb,
    float sigma,
    float dt,
    int n_faces,
    int n_layers,
    const LaunchParams& params)
{
    #if PTM_GPU_HIP
    hipLaunchKernelGGL(thermalSolverKernel,
        dim3(params.grid_size), dim3(params.block_size), 0, params.stream,
        T, k, kappa, rho, cp, flux, emissivity, z, T_deep, Qb,
        sigma, dt, n_faces, n_layers);
    #elif PTM_GPU_CUDA
    thermalSolverKernel<<<params.grid_size, params.block_size, 0, params.stream>>>(
        T, k, kappa, rho, cp, flux, emissivity, z, T_deep, Qb,
        sigma, dt, n_faces, n_layers);
    #endif
}

/**
 * @brief Property update and Crank-Nicolson column step, one thread per face.
 *
 * See launchCombinedThermalKernel (thermal_kernels.h) for the system. The assembly
 * repeats thermalSolverKernel, with k, cp, kappa and rho taken from per-thread arrays.
 * Change the two together.
 */
__global__
void combinedThermalKernel(
    float* __restrict__ T_global,
    float* __restrict__ k_global,
    float* __restrict__ cp_global,
    float* __restrict__ kappa_global,
    const float* __restrict__ rho,
    const float* __restrict__ kc,
    const float* __restrict__ flux,
    const float* __restrict__ emissivity,
    const float* __restrict__ z,
    const float* __restrict__ T_deep,
    const float* __restrict__ Qb,
    float R350,
    const float* __restrict__ cp_coeffs,
    int n_cp_coeffs,
    float cp0,
    float sigma,
    float dt,
    int n_faces,
    int n_layers)
{
    int face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= n_faces) return;
    if (n_layers > MAX_REGISTER_LAYERS) return;

    float T_local[MAX_REGISTER_LAYERS];
    float k_local[MAX_REGISTER_LAYERS];
    float cp_local[MAX_REGISTER_LAYERS];
    float kappa_local[MAX_REGISTER_LAYERS];
    float rho_local[MAX_REGISTER_LAYERS];

    // Load the column and evaluate k, cp and kappa at the start-of-step T
    #pragma unroll 8
    for (int i = 0; i < n_layers && i < MAX_REGISTER_LAYERS; ++i) {
        int idx = i * n_faces + face;
        float Ti = T_global[idx];
        T_local[i] = Ti;

        float kc_i = kc[idx];
        float rho_i = rho[idx];
        rho_local[i] = rho_i;

        float ki = computeK(Ti, kc_i, R350);
        k_local[i] = ki;

        float cpi = evalPolynomial(Ti, cp_coeffs, n_cp_coeffs, cp0);
        cp_local[i] = cpi;

        kappa_local[i] = ki / (rho_i * cpi);
    }

    float T_bot = T_deep[face];
    float Q_bot = Qb[face];
    float eps = emissivity[face];
    float Q_surf = flux[face];

    // Tridiagonal system, assembled as in thermalSolverKernel
    float a[MAX_REGISTER_LAYERS];
    float b[MAX_REGISTER_LAYERS];
    float c[MAX_REGISTER_LAYERS];
    float d[MAX_REGISTER_LAYERS];

    // Interior nodes. kappa_i is used for both links of node i.
    #pragma unroll 4
    for (int i = 1; i < n_layers - 1 && i < MAX_REGISTER_LAYERS - 1; ++i) {
        float dz_minus = z[i] - z[i-1];
        float dz_plus = z[i+1] - z[i];
        float dz_avg = 0.5f * (dz_minus + dz_plus);

        float r_minus = kappa_local[i] * dt / (dz_minus * dz_avg);
        float r_plus = kappa_local[i] * dt / (dz_plus * dz_avg);

        a[i] = -0.5f * r_minus;
        c[i] = -0.5f * r_plus;
        b[i] = 1.0f + 0.5f * (r_minus + r_plus);

        d[i] = T_local[i] * (1.0f - 0.5f * (r_minus + r_plus))
             + 0.5f * r_minus * T_local[i-1]
             + 0.5f * r_plus * T_local[i+1];
    }

    // Surface node with linearized emission (see thermalSolverKernel, step 3)
    {
        float dz0 = z[1] - z[0];
        float T0 = T_local[0];
        float T0_3 = T0 * T0 * T0;
        float T0_4 = T0_3 * T0;

        float r0 = kappa_local[0] * dt / (dz0 * dz0);
        float h_rad = 4.0f * eps * sigma * T0_3;
        float Bi = h_rad * dz0 / k_local[0];

        a[0] = 0.0f;
        c[0] = -0.5f * r0;
        b[0] = 1.0f + 0.5f * r0 + 0.5f * Bi * r0;

        float Q_rad = eps * sigma * T0_4;
        float Q_net = Q_surf - Q_rad + h_rad * T0;
        d[0] = T0 * (1.0f - 0.5f * r0 - 0.5f * Bi * r0)
             + 0.5f * r0 * T_local[1]
             + r0 * dz0 / k_local[0] * Q_net;
    }

    // Bottom node: flux cell where |Qb| > 1e-10, otherwise fixed at T_deep
    {
        int i = n_layers - 1;
        float dz_last = z[i] - z[i-1];

        if (fabsf(Q_bot) > 1e-10f) {
            float r = kappa_local[i] * dt / (dz_last * dz_last);
            a[i] = -0.5f * r;
            c[i] = 0.0f;
            b[i] = 1.0f + 0.5f * r;
            d[i] = T_local[i] * (1.0f - 0.5f * r)
                 + 0.5f * r * T_local[i-1]
                 + dt * Q_bot / (rho_local[i] * cp_local[i] * dz_last);
        } else {
            a[i] = 0.0f;
            c[i] = 0.0f;
            b[i] = 1.0f;
            d[i] = T_bot;
        }
    }

    // Thomas algorithm, forward elimination (no pivoting)
    #pragma unroll 4
    for (int i = 1; i < n_layers && i < MAX_REGISTER_LAYERS; ++i) {
        float w = a[i] / b[i-1];
        b[i] = b[i] - w * c[i-1];
        d[i] = d[i] - w * d[i-1];
    }

    // Back substitution
    T_local[n_layers - 1] = d[n_layers - 1] / b[n_layers - 1];

    #pragma unroll 4
    for (int i = n_layers - 2; i >= 0; --i) {
        T_local[i] = (d[i] - c[i] * T_local[i+1]) / b[i];
    }

    // Store T at the new time and k, cp, kappa at the start-of-step T
    #pragma unroll 8
    for (int i = 0; i < n_layers && i < MAX_REGISTER_LAYERS; ++i) {
        int idx = i * n_faces + face;
        T_global[idx] = T_local[i];
        k_global[idx] = k_local[i];
        cp_global[idx] = cp_local[i];
        kappa_global[idx] = kappa_local[i];
    }
}

void launchCombinedThermalKernel(
    float* T,
    float* k,
    float* cp,
    float* kappa,
    const float* rho,
    const float* kc,
    const float* flux,
    const float* emissivity,
    const float* z,
    const float* T_deep,
    const float* Qb,
    float R350,
    const float* cp_coeffs,
    int n_cp_coeffs,
    float cp0,
    float sigma,
    float dt,
    int n_faces,
    int n_layers,
    const LaunchParams& params)
{
    #if PTM_GPU_HIP
    hipLaunchKernelGGL(combinedThermalKernel,
        dim3(params.grid_size), dim3(params.block_size), 0, params.stream,
        T, k, cp, kappa, rho, kc, flux, emissivity, z, T_deep, Qb,
        R350, cp_coeffs, n_cp_coeffs, cp0, sigma, dt, n_faces, n_layers);
    #elif PTM_GPU_CUDA
    combinedThermalKernel<<<params.grid_size, params.block_size, 0, params.stream>>>(
        T, k, cp, kappa, rho, kc, flux, emissivity, z, T_deep, Qb,
        R350, cp_coeffs, n_cp_coeffs, cp0, sigma, dt, n_faces, n_layers);
    #endif
}

}  // namespace kernels
}  // namespace gpu

#endif  // PTM_GPU_ENABLED
