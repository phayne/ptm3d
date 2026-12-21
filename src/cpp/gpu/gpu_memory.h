#pragma once

/**
 * @file gpu_memory.h
 * @brief Device buffers and the layer-major thermal state layout for the HIP and CUDA backends.
 *
 * Column state is stored layer-major (all faces of layer 0, then layer 1),
 * so threads that handle adjacent faces read adjacent addresses.
 */

#include "gpu_config.h"
#include <algorithm>
#include <cstddef>
#include <vector>
#include <memory>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include "../constants/stefan_boltzmann.h"  // ptm::kStefanBoltzmann

namespace gpu {

/**
 * @brief Owning, move-only array in device memory, or in host memory when no GPU is used.
 *
 * The host copy is used when use_gpu is false or no GPU backend is compiled.
 * Copies longer than the buffer throw std::runtime_error.
 */
template<typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    /**
     * @brief Allocate `count` elements (device contents uninitialized, host contents zero).
     * @param count   Number of elements
     * @param use_gpu If false, allocate on the host instead
     * @throws std::runtime_error if the device allocation fails
     */
    explicit DeviceBuffer(size_t count, bool use_gpu = true)
        : count_(count), use_gpu_(use_gpu && isGPUCompiled()) {
        if (count_ == 0) return;

        if (use_gpu_) {
#if PTM_GPU_ENABLED
            gpuError_t err = gpuMalloc(&device_ptr_, count_ * sizeof(T));
            if (err != gpuSuccess) {
                throw std::runtime_error(
                    std::string("GPU allocation failed: ") + gpuGetErrorString(err));
            }
#endif
        } else {
            host_fallback_.resize(count_);
        }
    }

    ~DeviceBuffer() {
        free();
    }

    // Move semantics
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : device_ptr_(other.device_ptr_)
        , host_fallback_(std::move(other.host_fallback_))
        , count_(other.count_)
        , use_gpu_(other.use_gpu_) {
        other.device_ptr_ = nullptr;
        other.count_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            free();
            device_ptr_ = other.device_ptr_;
            host_fallback_ = std::move(other.host_fallback_);
            count_ = other.count_;
            use_gpu_ = other.use_gpu_;
            other.device_ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    // No copy
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    /**
     * @brief Pointer to the data: a device pointer on the GPU, a host pointer otherwise.
     */
    T* data() {
        if (use_gpu_) {
            return device_ptr_;
        }
        return host_fallback_.data();
    }

    const T* data() const {
        if (use_gpu_) {
            return device_ptr_;
        }
        return host_fallback_.data();
    }

    /**
     * @brief Copy `count` elements from host memory into the buffer (blocking).
     *
     * @param host_data Source, at least count elements
     * @param count     Elements to copy, <= size(). Larger counts throw std::runtime_error.
     */
    void copyFromHost(const T* host_data, size_t count) {
        if (count > count_) {
            throw std::runtime_error("Copy exceeds buffer size");
        }
        if (use_gpu_) {
#if PTM_GPU_ENABLED
            gpuError_t err = gpuMemcpy(device_ptr_, host_data,
                                       count * sizeof(T), gpuMemcpyHostToDevice);
            if (err != gpuSuccess) {
                throw std::runtime_error(
                    std::string("GPU memcpy H2D failed: ") + gpuGetErrorString(err));
            }
#endif
        } else {
            std::memcpy(host_fallback_.data(), host_data, count * sizeof(T));
        }
    }

    void copyFromHost(const std::vector<T>& host_data) {
        copyFromHost(host_data.data(), host_data.size());
    }

    /**
     * @brief Copy the first `count` elements of the buffer into host memory (blocking).
     *
     * @param host_data Destination, at least count elements
     * @param count     Elements to copy, <= size(). Larger counts throw std::runtime_error.
     */
    void copyToHost(T* host_data, size_t count) const {
        if (count > count_) {
            throw std::runtime_error("Copy exceeds buffer size");
        }
        if (use_gpu_) {
#if PTM_GPU_ENABLED
            gpuError_t err = gpuMemcpy(host_data, device_ptr_,
                                       count * sizeof(T), gpuMemcpyDeviceToHost);
            if (err != gpuSuccess) {
                throw std::runtime_error(
                    std::string("GPU memcpy D2H failed: ") + gpuGetErrorString(err));
            }
#endif
        } else {
            std::memcpy(host_data, host_fallback_.data(), count * sizeof(T));
        }
    }

    void copyToHost(std::vector<T>& host_data) const {
        if (host_data.size() < count_) {
            host_data.resize(count_);
        }
        copyToHost(host_data.data(), count_);
    }

    /**
     * @brief Copies on a stream. The host copy path is synchronous.
     */
#if PTM_GPU_ENABLED
    void copyFromHostAsync(const T* host_data, size_t count, gpuStream_t stream) {
        if (count > count_) {
            throw std::runtime_error("Copy exceeds buffer size");
        }
        if (use_gpu_) {
            gpuError_t err = gpuMemcpyAsync(device_ptr_, host_data,
                                            count * sizeof(T),
                                            gpuMemcpyHostToDevice, stream);
            if (err != gpuSuccess) {
                throw std::runtime_error(
                    std::string("GPU async memcpy H2D failed: ") + gpuGetErrorString(err));
            }
        } else {
            std::memcpy(host_fallback_.data(), host_data, count * sizeof(T));
        }
    }

    void copyToHostAsync(T* host_data, size_t count, gpuStream_t stream) const {
        if (count > count_) {
            throw std::runtime_error("Copy exceeds buffer size");
        }
        if (use_gpu_) {
            gpuError_t err = gpuMemcpyAsync(host_data, device_ptr_,
                                            count * sizeof(T),
                                            gpuMemcpyDeviceToHost, stream);
            if (err != gpuSuccess) {
                throw std::runtime_error(
                    std::string("GPU async memcpy D2H failed: ") + gpuGetErrorString(err));
            }
        } else {
            std::memcpy(host_data, host_fallback_.data(), count * sizeof(T));
        }
    }
#endif

    /**
     * @brief Set every byte of the buffer to zero. The device memset is not error-checked.
     */
    void zero() {
        if (use_gpu_) {
#if PTM_GPU_ENABLED
            gpuMemset(device_ptr_, 0, count_ * sizeof(T));
#endif
        } else {
            std::memset(host_fallback_.data(), 0, count_ * sizeof(T));
        }
    }

    size_t size() const { return count_; }
    size_t bytes() const { return count_ * sizeof(T); }
    bool isOnGPU() const { return use_gpu_; }
    bool empty() const { return count_ == 0; }

private:
    void free() {
        if (use_gpu_ && device_ptr_) {
#if PTM_GPU_ENABLED
            gpuFree(device_ptr_);
#endif
            device_ptr_ = nullptr;
        }
        host_fallback_.clear();
        host_fallback_.shrink_to_fit();
    }

    T* device_ptr_ = nullptr;
    std::vector<T> host_fallback_;
    size_t count_ = 0;
    bool use_gpu_ = false;
};

/**
 * @brief Device arrays for the HIP and CUDA thermal solver, layer-major.
 *
 * A per-layer quantity of face f at layer l is element l * n_faces + f.
 * All arrays are float32.
 */
struct ThermalSoABuffers {
    // Dimensions
    size_t n_faces = 0;
    size_t n_layers = 0;

    // Per face and layer [n_faces * n_layers]
    DeviceBuffer<float> T;           // Temperature [K]
    DeviceBuffer<float> k;           // Conductivity [W m^-1 K^-1]
    DeviceBuffer<float> kappa;       // Diffusivity [m^2 s^-1]
    DeviceBuffer<float> cp;          // Heat capacity [J kg^-1 K^-1]
    DeviceBuffer<float> rho;         // Density [kg m^-3]
    DeviceBuffer<float> kc;          // Contact conductivity in k = kc (1 + R350 T^3) [W m^-1 K^-1]

    // Per face [n_faces]
    DeviceBuffer<float> flux;        // Absorbed surface flux [W m^-2]
    DeviceBuffer<float> emissivity;  // Surface emissivity
    DeviceBuffer<float> albedo;      // Surface albedo
    DeviceBuffer<float> T_surface;   // Surface temperature (output) [K]

    // Depth grid shared by all faces [n_layers]
    DeviceBuffer<float> z;           // Node depth [m]
    DeviceBuffer<float> dz;          // Node spacing [m], n_layers - 1 elements
    // g1, g2: second-derivative weights at interior nodes, zero at the ends
    DeviceBuffer<float> g1;          // 2 / (dz_minus (dz_minus + dz_plus)) [m^-2]
    DeviceBuffer<float> g2;          // 2 / (dz_plus (dz_minus + dz_plus)) [m^-2]

    // Bottom boundary [n_faces]
    DeviceBuffer<float> Qb;          // Interior heat flow [W m^-2]
    DeviceBuffer<float> T_deep;      // Deep boundary temperature [K]

    // Material coefficients shared by all faces (cp_coeffs is allocated by setMaterialParams)
    DeviceBuffer<float> cp_coeffs;   // cp polynomial coefficients
    float cp0 = 0.0f;                // Constant term of cp [J kg^-1 K^-1]
    float R350 = 0.0f;               // chi / 350^3 [K^-3]
    int n_cp_coeffs = 0;

    float sigma = static_cast<float>(ptm::kStefanBoltzmann);  // Stefan-Boltzmann [W m^-2 K^-4]

    /**
     * @brief Allocate every array except cp_coeffs (device contents uninitialized, host contents zero).
     *
     * @param faces   Number of mesh faces
     * @param layers  Number of depth layers per face
     * @param use_gpu Allocate on the GPU (true) or on the host (false)
     */
    void allocate(size_t faces, size_t layers, bool use_gpu = true) {
        n_faces = faces;
        n_layers = layers;
        size_t total = faces * layers;

        // State arrays
        T = DeviceBuffer<float>(total, use_gpu);
        k = DeviceBuffer<float>(total, use_gpu);
        kappa = DeviceBuffer<float>(total, use_gpu);
        cp = DeviceBuffer<float>(total, use_gpu);
        rho = DeviceBuffer<float>(total, use_gpu);
        kc = DeviceBuffer<float>(total, use_gpu);

        // Surface arrays
        flux = DeviceBuffer<float>(faces, use_gpu);
        emissivity = DeviceBuffer<float>(faces, use_gpu);
        albedo = DeviceBuffer<float>(faces, use_gpu);
        T_surface = DeviceBuffer<float>(faces, use_gpu);

        // Grid arrays (shared)
        z = DeviceBuffer<float>(layers, use_gpu);
        dz = DeviceBuffer<float>(layers > 0 ? layers - 1 : 0, use_gpu);
        g1 = DeviceBuffer<float>(layers, use_gpu);
        g2 = DeviceBuffer<float>(layers, use_gpu);

        // Bottom boundary
        Qb = DeviceBuffer<float>(faces, use_gpu);
        T_deep = DeviceBuffer<float>(faces, use_gpu);
    }

    /**
     * @brief Linear index of (face, layer): layer * n_faces + face.
     */
    size_t index(size_t face, size_t layer) const {
        return layer * n_faces + face;
    }

    /**
     * @brief Total size of all arrays [bytes].
     */
    size_t totalBytes() const {
        return T.bytes() + k.bytes() + kappa.bytes() + cp.bytes() +
               rho.bytes() + kc.bytes() + flux.bytes() + emissivity.bytes() +
               albedo.bytes() + T_surface.bytes() + z.bytes() + dz.bytes() +
               g1.bytes() + g2.bytes() + Qb.bytes() + T_deep.bytes() +
               cp_coeffs.bytes();
    }

    /**
     * @brief True when the arrays are in device memory.
     */
    bool isOnGPU() const {
        return T.isOnGPU();
    }
};

/**
 * @brief Convert per-face temperature columns to the layer-major float32 layout.
 *
 * Element l * n_faces + f of the output is temps_aos[f][l]. A face with fewer
 * than n_layers values is padded with zeros.
 *
 * @param temps_aos Columns [n_faces][<= n_layers] (float64)
 * @param soa_T     Output, resized to n_faces * n_layers
 * @param n_faces   Number of faces
 * @param n_layers  Number of layers
 */
inline void convertAoStoSoA(
    const std::vector<std::vector<double>>& temps_aos,
    std::vector<float>& soa_T,
    size_t n_faces,
    size_t n_layers)
{
    soa_T.resize(n_faces * n_layers);

    for (size_t f = 0; f < n_faces; ++f) {
        const auto& face_temps = temps_aos[f];
        size_t face_layers = std::min(face_temps.size(), n_layers);
        for (size_t l = 0; l < face_layers; ++l) {
            soa_T[l * n_faces + f] = static_cast<float>(face_temps[l]);
        }
        // Zero-pad if face has fewer layers
        for (size_t l = face_layers; l < n_layers; ++l) {
            soa_T[l * n_faces + f] = 0.0f;
        }
    }
}

/**
 * @brief Convert the layer-major float32 layout back to per-face float64 columns.
 *
 * @param soa_T     Layer-major data [n_layers * n_faces]
 * @param temps_aos Output columns, resized to [n_faces][n_layers]
 * @param n_faces   Number of faces
 * @param n_layers  Number of layers
 */
inline void convertSoAtoAoS(
    const std::vector<float>& soa_T,
    std::vector<std::vector<double>>& temps_aos,
    size_t n_faces,
    size_t n_layers)
{
    temps_aos.resize(n_faces);

    for (size_t f = 0; f < n_faces; ++f) {
        temps_aos[f].resize(n_layers);
        for (size_t l = 0; l < n_layers; ++l) {
            temps_aos[f][l] = static_cast<double>(soa_T[l * n_faces + f]);
        }
    }
}

/**
 * @brief Copy layer 0 (the surface node) of a layer-major temperature array.
 *
 * @param soa_T         Layer-major temperatures [K]
 * @param surface_temps Output, resized to n_faces [K]
 * @param n_faces       Number of faces
 */
inline void extractSurfaceTemps(
    const std::vector<float>& soa_T,
    std::vector<float>& surface_temps,
    size_t n_faces)
{
    surface_temps.resize(n_faces);
    // Layer 0 is at indices [0, n_faces)
    std::memcpy(surface_temps.data(), soa_T.data(), n_faces * sizeof(float));
}

}  // namespace gpu
