#pragma once

/**
 * @file thermal_kernels.h
 * @brief Launch wrappers for the HIP and CUDA thermal kernels.
 *
 * The kernels are in thermal_kernels.cpp, compiled by hipcc for HIP and copied to
 * thermal_kernels.cu at configure time for CUDA. All arrays are float32 and per-node
 * arrays are layer-major, index layer * n_faces + face.
 */

#include "gpu_config.h"
#include <cstddef>

namespace gpu {
namespace kernels {

/// Largest depth column the column kernels solve. Each thread holds the column in
/// per-thread arrays of this length. A column kernel launched with more layers
/// returns without updating any node.
constexpr int MAX_REGISTER_LAYERS = 64;

/// Launch geometry for one kernel.
struct LaunchParams {
    int block_size = 256;
    int grid_size = 0;       // Blocks, from computeLaunchParams
    size_t shared_mem = 0;   // Not read (every launch passes 0)
#if PTM_GPU_ENABLED
    gpuStream_t stream = nullptr;
#endif
};

/**
 * @brief Launch geometry covering n_faces threads.
 *
 * @param n_faces    Number of threads to cover (faces, or nodes for the material update)
 * @param block_size Threads per block
 * @return grid_size = ceil(n_faces / block_size) blocks of block_size threads.
 */
inline LaunchParams computeLaunchParams(size_t n_faces, int block_size = 256) {
    LaunchParams params;
    params.block_size = block_size;
    params.grid_size = static_cast<int>((n_faces + block_size - 1) / block_size);
    return params;
}

#if PTM_GPU_ENABLED

/**
 * @brief Evaluate k(T), cp(T) and kappa at every node, one thread per node.
 *
 * k = kc (1 + R350 T^3) (Hayne et al., 2017, Eq. A4), cp = cp0 + cp_coeffs[0] T +
 * cp_coeffs[1] T^2 + ..., and kappa = k/(rho cp). The CPU twin is Profile::update_k
 * and Profile::update_cp (thermal_model.cpp) for the Hayne conductivity law. The
 * Martinez and Siegler (2021) law of the CPU and OpenCL paths is not implemented here.
 *
 * @param T           Temperature [K], length n_faces * n_layers
 * @param k           Output conductivity [W m^-1 K^-1], same length
 * @param cp          Output heat capacity [J kg^-1 K^-1], same length
 * @param kappa       Output diffusivity [m^2 s^-1], same length
 * @param rho         Density [kg m^-3], same length
 * @param kc          Contact conductivity [W m^-1 K^-1], same length
 * @param R350        chi/350^3 [K^-3]
 * @param cp_coeffs   Coefficients of T, T^2, ... in cp(T)
 * @param n_cp_coeffs Length of cp_coeffs. 0 gives cp = cp0.
 * @param cp0         Constant term of cp(T) [J kg^-1 K^-1]
 * @param n_faces     Number of faces
 * @param n_layers    Number of depth nodes
 * @param params      Only block_size and stream are read. The grid covers
 *                    n_faces * n_layers threads.
 */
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
    const LaunchParams& params);

/**
 * @brief Explicit update of the surface node alone, one thread per face.
 *
 * T0 += dt (Q - eps sigma T0^4) / (k0/dz0 + 4 eps sigma T0^3), with the increment
 * clipped to [-10, 10], and no update where the denominator is <= 1e-10. Conduction
 * from the node below is not in the numerator.
 *
 * @note No code launches this kernel. The increment is multiplied by dt, so it has
 *       units [K s], not [K]. The surface energy balance of the CPU solver is
 *       solveSurfaceBC (thermal_model.h).
 *
 * @param T          Temperature [K], length n_faces * n_layers. Only layer 0 is updated.
 * @param flux       Absorbed flux [W m^-2], length n_faces
 * @param k          Conductivity [W m^-1 K^-1]. Layer 0 is read.
 * @param emissivity Surface emissivity, length n_faces
 * @param dz0        z[1] - z[0] [m]
 * @param sigma      Stefan-Boltzmann constant [W m^-2 K^-4]
 * @param dt         Step length [s]
 * @param n_faces    Number of faces
 * @param params     Launch geometry
 */
void launchSurfaceBCKernel(
    float* T,
    const float* flux,
    const float* k,
    const float* emissivity,
    float dz0,
    float sigma,
    float dt,
    int n_faces,
    const LaunchParams& params);

/**
 * @brief One Crank-Nicolson step of every column from precomputed k, kappa, rho and cp.
 *
 * One thread per face. The thread loads its column, assembles the tridiagonal system
 * described at launchCombinedThermalKernel, solves it with the Thomas algorithm and
 * writes T back. k and kappa are not refreshed here (see launchMaterialUpdateKernel).
 *
 * @note No code launches this kernel. ThermalGPUSolver uses launchCombinedThermalKernel.
 *
 * @param T          Temperature [K], length n_faces * n_layers, updated in place
 * @param k          Conductivity [W m^-1 K^-1]. Layer 0 is read.
 * @param kappa      Diffusivity [m^2 s^-1], length n_faces * n_layers
 * @param rho        Density [kg m^-3]. The bottom layer is read.
 * @param cp         Heat capacity [J kg^-1 K^-1]. The bottom layer is read.
 * @param flux       Absorbed surface flux [W m^-2], length n_faces
 * @param emissivity Surface emissivity, length n_faces
 * @param z          Node depths [m], length n_layers
 * @param T_deep     Bottom temperature [K], length n_faces, used where |Qb| <= 1e-10
 * @param Qb         Heat flux into the column through the bottom [W m^-2], length n_faces
 * @param sigma      Stefan-Boltzmann constant [W m^-2 K^-4]
 * @param dt         Step length [s]
 * @param n_faces    Number of faces
 * @param n_layers   Number of depth nodes, 2 to MAX_REGISTER_LAYERS
 * @param params     Launch geometry, one thread per face
 */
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
    const LaunchParams& params);

/**
 * @brief Evaluate the properties and take one Crank-Nicolson step of every column.
 *
 * One thread per face. k, cp and kappa are evaluated at the start-of-step
 * temperatures as in launchMaterialUpdateKernel, kept in per-thread arrays, and
 * written back with the new T. The column system, with dz_minus = z[i] - z[i-1],
 * dz_plus = z[i+1] - z[i] and dz_avg = (dz_minus + dz_plus)/2:
 *
 * Interior node i: (1 + (r_m + r_p)/2) T_i' - (r_m/2) T_{i-1}' - (r_p/2) T_{i+1}' =
 * (1 - (r_m + r_p)/2) T_i + (r_m/2) T_{i-1} + (r_p/2) T_{i+1}, where
 * r_m = kappa_i dt/(dz_minus dz_avg) and r_p = kappa_i dt/(dz_plus dz_avg).
 *
 * Surface node: a cell of thickness dz0 = z[1] - z[0] with heat capacity, conduction
 * to node 1, and the emission eps sigma T^4 linearized about T0 with
 * h = 4 eps sigma T0^3, all in Crank-Nicolson form.
 *
 * Bottom node: where |Qb| > 1e-10, a cell of thickness dz_last with conduction from
 * the node above and the source dt Qb/(rho cp dz_last). Otherwise T is fixed at T_deep.
 *
 * @note This discretization differs in three places from the CPU solver (thermal_model.h)
 *       and from persistentThermalKernel, the OpenCL kernel the simulator runs. Those two
 *       use k_{i-1} for the upper link of node i (this kernel uses k_i for both links),
 *       solve the surface energy balance for a node without heat capacity by Newton
 *       iteration, and set the bottom node from T[n-1] = T[n-2] + Qb dz/k_{n-2} for every
 *       Qb, including 0 (Hayne et al., 2017, Eqs. A16-A18, A21-A23 and A30). The OpenCL
 *       combinedThermalKernel, which no simulator path launches, also uses k_{i-1} on the
 *       upper link but, like this kernel, gives the surface node a heat capacity and uses
 *       T_deep at the bottom.
 *
 * @param T           Temperature [K], length n_faces * n_layers, updated in place
 * @param k           Output conductivity at the start-of-step T [W m^-1 K^-1], same length
 * @param cp          Output heat capacity at the start-of-step T [J kg^-1 K^-1], same length
 * @param kappa       Output diffusivity at the start-of-step T [m^2 s^-1], same length
 * @param rho         Density [kg m^-3], same length
 * @param kc          Contact conductivity [W m^-1 K^-1], same length
 * @param flux        Absorbed surface flux [W m^-2], length n_faces
 * @param emissivity  Surface emissivity, length n_faces
 * @param z           Node depths [m], length n_layers
 * @param T_deep      Bottom temperature [K], length n_faces, used where |Qb| <= 1e-10
 * @param Qb          Heat flux into the column through the bottom [W m^-2], length n_faces
 * @param R350        chi/350^3 [K^-3]
 * @param cp_coeffs   Coefficients of T, T^2, ... in cp(T)
 * @param n_cp_coeffs Length of cp_coeffs. 0 gives cp = cp0.
 * @param cp0         Constant term of cp(T) [J kg^-1 K^-1]
 * @param sigma       Stefan-Boltzmann constant [W m^-2 K^-4]
 * @param dt          Step length [s]
 * @param n_faces     Number of faces
 * @param n_layers    Number of depth nodes, 2 to MAX_REGISTER_LAYERS
 * @param params      Launch geometry, one thread per face
 */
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
    const LaunchParams& params);

#endif  // PTM_GPU_ENABLED

}  // namespace kernels
}  // namespace gpu
