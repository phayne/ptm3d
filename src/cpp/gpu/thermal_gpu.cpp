/**
 * @file thermal_gpu.cpp
 * @brief ThermalGPUSolver and runBatchedThermalGPU for the HIP and CUDA backends.
 *
 * The kernels are in thermal_kernels.cpp. Only the HIP and CUDA builds compile this file.
 */

#include "thermal_gpu.h"
#include "thermal_kernels.h"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

namespace gpu {

ThermalGPUSolver::ThermalGPUSolver(size_t n_faces, size_t n_layers,
                                   const ThermalGPUConfig& config)
    : n_faces_(n_faces)
    , n_layers_(n_layers)
    , config_(config)
{
}

ThermalGPUSolver::~ThermalGPUSolver() {
#if PTM_GPU_ENABLED
    for (auto& stream : streams_) {
        if (stream) {
            gpuStreamDestroy(stream);
        }
    }
#endif
}

bool ThermalGPUSolver::initialize(const GPUConfig& gpu_config) {
    if (initialized_) {
        return true;
    }

    bool use_gpu = gpu_config.isAvailable();

    if (use_gpu) {
        // Fall back to host buffers when the estimate exceeds available_memory,
        // which is 0.85 times the total device memory
        size_t required = estimateThermalMemory(n_faces_, n_layers_);
        if (required > gpu_config.available_memory) {
            if (config_.verbose) {
                std::cerr << "Warning: Mesh requires " << (required / (1024*1024))
                          << " MB but only " << (gpu_config.available_memory / (1024*1024))
                          << " MB available. Using CPU fallback." << std::endl;
            }
            use_gpu = false;
        }
    }

    buffers_.allocate(n_faces_, n_layers_, use_gpu);

#if PTM_GPU_ENABLED
    if (use_gpu) {
        streams_.resize(config_.streams);
        for (int i = 0; i < config_.streams; ++i) {
            GPU_CHECK(gpuStreamCreate(&streams_[i]));
        }
    }
#endif

    timer_ = std::make_unique<GPUTimer>();

    initialized_ = true;

    if (config_.verbose) {
        std::cout << "ThermalGPUSolver initialized:"
                  << " faces=" << n_faces_
                  << ", layers=" << n_layers_
                  << ", GPU=" << (use_gpu ? "yes" : "no (CPU fallback)")
                  << ", memory=" << (buffers_.totalBytes() / (1024*1024)) << " MB"
                  << std::endl;
    }

    return true;
}

void ThermalGPUSolver::uploadMeshData(
    const std::vector<float>& z_grid,
    const std::vector<float>& dz,
    const std::vector<float>& g1,
    const std::vector<float>& g2,
    const std::vector<float>& rho,
    const std::vector<float>& kc,
    const std::vector<float>& emissivity,
    const std::vector<float>& albedo,
    const std::vector<float>& T_deep,
    const std::vector<float>& Qb)
{
    if (!initialized_) {
        throw std::runtime_error("ThermalGPUSolver not initialized");
    }

    // Grid. Only z is read by the kernels.
    buffers_.z.copyFromHost(z_grid);
    buffers_.dz.copyFromHost(dz);
    buffers_.g1.copyFromHost(g1);
    buffers_.g2.copyFromHost(g2);

    // Per-node properties, layer-major
    buffers_.rho.copyFromHost(rho);
    buffers_.kc.copyFromHost(kc);

    // Surface properties. albedo is not read by the kernels.
    buffers_.emissivity.copyFromHost(emissivity);
    buffers_.albedo.copyFromHost(albedo);

    // Bottom boundary
    buffers_.T_deep.copyFromHost(T_deep);
    buffers_.Qb.copyFromHost(Qb);
}

void ThermalGPUSolver::setMaterialParams(
    float cp0,
    const std::vector<float>& cp_coeffs,
    float R350,
    float sigma)
{
    buffers_.cp0 = cp0;
    buffers_.R350 = R350;
    buffers_.sigma = sigma;
    buffers_.n_cp_coeffs = static_cast<int>(cp_coeffs.size());

    if (!cp_coeffs.empty()) {
        buffers_.cp_coeffs = DeviceBuffer<float>(cp_coeffs.size(), buffers_.isOnGPU());
        buffers_.cp_coeffs.copyFromHost(cp_coeffs);
    }
}

void ThermalGPUSolver::uploadInitialTemperature(const std::vector<float>& T_initial) {
    if (!initialized_) {
        throw std::runtime_error("ThermalGPUSolver not initialized");
    }
    buffers_.T.copyFromHost(T_initial);
}

void ThermalGPUSolver::uploadFlux(const std::vector<float>& flux) {
    if (!initialized_) {
        throw std::runtime_error("ThermalGPUSolver not initialized");
    }
    buffers_.flux.copyFromHost(flux);
}

void ThermalGPUSolver::advanceTimestep(float dt) {
    if (!initialized_) {
        throw std::runtime_error("ThermalGPUSolver not initialized");
    }

#if PTM_GPU_ENABLED
    if (buffers_.isOnGPU()) {
        timer_->start(streams_[0]);
        launchMaterialUpdateKernel();
        launchThermalKernel(dt);
        timer_->stop(streams_[0]);
        last_kernel_time_ms_ = timer_->elapsedMs();
        return;
    }
#endif

    // Host fallback: no solver runs here, so the temperatures do not change.
    // The CPU solver is thermal::Model (thermal_model.h).
    timer_->start();
    timer_->stop();
    last_kernel_time_ms_ = timer_->elapsedMs();
}

void ThermalGPUSolver::downloadSurfaceTemps(std::vector<float>& T_surface) {
    if (!initialized_) {
        throw std::runtime_error("ThermalGPUSolver not initialized");
    }

    // Layer 0 occupies indices [0, n_faces). The whole state buffer is copied first.
    T_surface.resize(n_faces_);

    std::vector<float> T_all;
    buffers_.T.copyToHost(T_all);

    std::copy(T_all.begin(), T_all.begin() + n_faces_, T_surface.begin());
}

void ThermalGPUSolver::downloadAllTemps(std::vector<float>& T_all) {
    if (!initialized_) {
        throw std::runtime_error("ThermalGPUSolver not initialized");
    }
    buffers_.T.copyToHost(T_all);
}

void ThermalGPUSolver::synchronize() {
#if PTM_GPU_ENABLED
    if (buffers_.isOnGPU()) {
        for (auto& stream : streams_) {
            if (stream) {
                gpuStreamSynchronize(stream);
            }
        }
    }
#endif
}

void ThermalGPUSolver::launchMaterialUpdateKernel() {
#if PTM_GPU_ENABLED
    kernels::LaunchParams params = kernels::computeLaunchParams(
        n_faces_ * n_layers_, config_.block_size);
    params.stream = streams_.empty() ? nullptr : streams_[0];

    kernels::launchMaterialUpdateKernel(
        buffers_.T.data(),
        buffers_.k.data(),
        buffers_.cp.data(),
        buffers_.kappa.data(),
        buffers_.rho.data(),
        buffers_.kc.data(),
        buffers_.R350,
        buffers_.cp_coeffs.data(),
        buffers_.n_cp_coeffs,
        buffers_.cp0,
        static_cast<int>(n_faces_),
        static_cast<int>(n_layers_),
        params);
#endif
}

void ThermalGPUSolver::launchThermalKernel(float dt) {
#if PTM_GPU_ENABLED
    kernels::LaunchParams params = kernels::computeLaunchParams(
        n_faces_, config_.block_size);
    params.stream = streams_.empty() ? nullptr : streams_[0];

    // One thread per face. The combined kernel evaluates k, cp and kappa again
    // before the solve, so it does not depend on launchMaterialUpdateKernel().
    kernels::launchCombinedThermalKernel(
        buffers_.T.data(),
        buffers_.k.data(),
        buffers_.cp.data(),
        buffers_.kappa.data(),
        buffers_.rho.data(),
        buffers_.kc.data(),
        buffers_.flux.data(),
        buffers_.emissivity.data(),
        buffers_.z.data(),
        buffers_.T_deep.data(),
        buffers_.Qb.data(),
        buffers_.R350,
        buffers_.cp_coeffs.data(),
        buffers_.n_cp_coeffs,
        buffers_.cp0,
        buffers_.sigma,
        dt,
        static_cast<int>(n_faces_),
        static_cast<int>(n_layers_),
        params);
#else
    (void)dt;
#endif
}

bool runBatchedThermalGPU(
    size_t n_faces,
    size_t n_layers,
    const std::vector<std::vector<float>>& flux_per_timestep,
    const std::vector<double>& times,
    const std::vector<float>& z_grid,
    const std::vector<float>& rho,
    const std::vector<float>& kc,
    const std::vector<float>& emissivity,
    const std::vector<float>& T_initial,
    float cp0,
    const std::vector<float>& cp_coeffs,
    float R350,
    std::vector<std::vector<float>>& surface_temps_out,
    const ThermalGPUConfig& config)
{
    GPUConfig gpu_config = initializeGPU();

    if (config.verbose) {
        printDeviceInfo(gpu_config);
    }

    ThermalGPUSolver solver(n_faces, n_layers, config);

    if (!solver.initialize(gpu_config)) {
        std::cerr << "Failed to initialize GPU thermal solver" << std::endl;
        return false;
    }

    // Spacing and stencil coefficients g1 = 1/(dz_minus dz_avg), g2 = 1/(dz_plus dz_avg).
    // The kernels recompute these from z and do not read dz, g1 or g2.
    std::vector<float> dz(n_layers > 0 ? n_layers - 1 : 0);
    std::vector<float> g1(n_layers, 0.0f);
    std::vector<float> g2(n_layers, 0.0f);

    for (size_t i = 0; i < n_layers - 1; ++i) {
        dz[i] = z_grid[i + 1] - z_grid[i];
    }

    for (size_t i = 1; i < n_layers - 1; ++i) {
        float dz_minus = z_grid[i] - z_grid[i - 1];
        float dz_plus = z_grid[i + 1] - z_grid[i];
        g1[i] = 2.0f / (dz_minus * (dz_minus + dz_plus));
        g2[i] = 2.0f / (dz_plus * (dz_minus + dz_plus));
    }

    // albedo is not read by the kernels. Qb = 0 selects the fixed-temperature bottom,
    // held at T_initial of the bottom node of face 0 (index n_faces * (n_layers - 1)).
    std::vector<float> albedo(n_faces, 0.0f);  // Not read
    std::vector<float> T_deep(n_faces, T_initial.empty() ? 200.0f : T_initial[n_faces * (n_layers - 1)]);
    std::vector<float> Qb(n_faces, 0.0f);

    solver.uploadMeshData(z_grid, dz, g1, g2, rho, kc, emissivity, albedo, T_deep, Qb);
    solver.setMaterialParams(cp0, cp_coeffs, R350);
    solver.uploadInitialTemperature(T_initial);

    size_t n_timesteps = times.size();
    surface_temps_out.resize(n_timesteps);

    // Entry t holds the surface state after the step from times[t] to times[t+1]
    for (size_t t = 0; t < n_timesteps - 1; ++t) {
        float dt = static_cast<float>(times[t + 1] - times[t]);

        solver.uploadFlux(flux_per_timestep[t]);
        solver.advanceTimestep(dt);
        solver.downloadSurfaceTemps(surface_temps_out[t]);
    }

    // The last entry repeats the final state
    if (n_timesteps > 0) {
        solver.downloadSurfaceTemps(surface_temps_out[n_timesteps - 1]);
    }

    solver.synchronize();

    if (config.verbose) {
        std::cout << "GPU thermal simulation complete" << std::endl;
    }

    return true;
}

}  // namespace gpu
