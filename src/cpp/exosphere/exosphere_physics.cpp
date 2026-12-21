/**
 * @file exosphere_physics.cpp
 * @brief Sublimation, ballistic transport matrices and products, and the per-face ice budget.
 */

#include "exosphere_physics.h"
#include <algorithm>
#include <numeric>
#include <chrono>
#include <omp.h>
// x86 only: clang's <immintrin.h> is an error on any other target (arm64).
// Every use below is behind __AVX512F__ or __AVX2__, which are never defined
// off x86, so other builds take the scalar branches.
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

// SIMD path of the per-face loops, chosen from the compiler's target flags
#ifdef __AVX512F__
    #define USE_AVX512
#elif defined(__AVX2__)
    #define USE_AVX2
#endif

namespace ptm {
namespace exosphere {

void VaporPressure::calculateVaporPressureVector(const std::vector<double>& temperatures,
                                                std::vector<double>& pressures) {
    pressures.resize(temperatures.size());
    
    #pragma omp parallel for
    for (size_t i = 0; i < temperatures.size(); ++i) {
        pressures[i] = calculateVaporPressure(temperatures[i]);
    }
}

void VaporPressure::calculateSublimationFluxVector(const std::vector<double>& temperatures,
                                                  std::vector<double>& fluxes) {
    fluxes.resize(temperatures.size());
    
    #pragma omp parallel for
    for (size_t i = 0; i < temperatures.size(); ++i) {
        fluxes[i] = calculateSublimationFlux(temperatures[i]);
    }
}

#ifdef AVX2_ENABLED
void VaporPressure::calculateThermalVelocityVectorAVX2(const double* temperatures,
                                                       double* velocities,
                                                       size_t count) {
    // vbar = sqrt(8 k T / (pi m)) for four temperatures at a time
    const __m256d factor = _mm256_set1_pd(8.0 * constants::BOLTZMANN_K / 
                                          (M_PI * constants::WATER_MOLECULAR_MASS));

    size_t i = 0;
    for (; i + 3 < count; i += 4) {
        __m256d T = _mm256_loadu_pd(&temperatures[i]);
        __m256d v_th = _mm256_sqrt_pd(_mm256_mul_pd(factor, T));
        _mm256_storeu_pd(&velocities[i], v_th);
    }

    // Remainder, scalar
    for (; i < count; ++i) {
        velocities[i] = calculateThermalVelocity(temperatures[i]);
    }
}
#endif

// ---------------------------------------------------------------------------
// BallisticTransport
// ---------------------------------------------------------------------------

// Rebuild thresholds of a stored matrix: 5% relative or 2 K absolute change
BallisticTransport::BallisticTransport(double gravity, double radius, double escape_v)
    : gravity_(gravity), body_radius_(radius), escape_velocity_(escape_v),
      cache_valid_(false),
      optimized_cache_(radius),
      optimized_cache_built_(false),
      rebuild_controller_(0.05, 2.0),
      spatial_index_built_(false),
      sinkhorn_cache_valid_(false) {}

double BallisticTransport::calculateEscapeFraction(double temperature_K) const {
    if (temperature_K <= 0.0) return 0.0;
    
    // Jeans parameter lambda = v_esc^2 m / (2 k T)
    double lambda = (escape_velocity_ * escape_velocity_ * constants::WATER_MOLECULAR_MASS) / 
                   (2.0 * constants::BOLTZMANN_K * temperature_K);

    if (lambda > 50.0) {
        return 0.0;
    } else if (lambda < 2.0) {
        return 0.5;
    } else {
        // Jeans flux (Chamberlain, 1963) over n v_esc:
        // (1 + lambda) e^-lambda / (2 sqrt(pi lambda))
        double escape_rate = std::exp(-lambda) * (1.0 + lambda);
        double thermal_rate = 2.0 * std::sqrt(M_PI * lambda);
        return escape_rate / thermal_rate;
    }
}

double BallisticTransport::transportProbabilityIntegrated(double distance_m, 
                                                         double solid_angle,
                                                         double temperature_K) const {
    double p_density = transportProbabilityDensity(distance_m, temperature_K);
    return p_density * solid_angle;
}

double BallisticTransport::calculateSolidAngle(double face_area, double distance) const {
    if (distance <= 0.0) return 0.0;
    return face_area / (distance * distance);
}

void BallisticTransport::verifyMassConservation(const Eigen::SparseMatrix<double>& matrix) const {
    size_t n_faces = matrix.cols();
    
    double max_column_sum = 0.0;
    double min_column_sum = 1.0;
    double avg_column_sum = 0.0;
    
    for (size_t j = 0; j < n_faces; ++j) {
        double col_sum = 0.0;
        for (Eigen::SparseMatrix<double>::InnerIterator it(matrix, j); it; ++it) {
            col_sum += it.value();
        }
        max_column_sum = std::max(max_column_sum, col_sum);
        min_column_sum = std::min(min_column_sum, col_sum);
        avg_column_sum += col_sum;
    }
    avg_column_sum /= n_faces;
    
    std::cout << "Mass conservation check:" << std::endl;
    std::cout << "  Column sums: min=" << std::setprecision(6) << min_column_sum 
              << ", max=" << max_column_sum 
              << ", avg=" << avg_column_sum << std::endl;
    
    if (max_column_sum > 1.0 + 1e-6) {
        std::cerr << "WARNING: Mass conservation violated! Max column sum = " 
                  << max_column_sum << std::endl;
    }
}

void BallisticTransport::buildTransportMatrixOptimized(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<double>& face_areas,
    const std::vector<double>& temperatures,
    Eigen::SparseMatrix<double>& transport_matrix,
    bool use_cache) {
    
    size_t n_faces = face_centers.size();
    
    // Dense N x N great-circle distances. The matrix build below does not read them.
    if (!cache_valid_ || !use_cache) {
        distance_cache_.resize(n_faces);
        
        auto start = std::chrono::high_resolution_clock::now();
        
        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < n_faces; ++i) {
            distance_cache_[i].resize(n_faces);
            for (size_t j = 0; j < n_faces; ++j) {
                if (i != j) {
                    distance_cache_[i][j] = greatCircleDistance(face_centers[i], face_centers[j]);
                } else {
                    distance_cache_[i][j] = 0.0;
                }
            }
        }
        
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        std::cout << "Distance cache computation took " << duration.count() << " ms" << std::endl;
        
        cache_valid_ = true;
    }
    
    transport_matrix = buildTransportMatrix(face_centers, face_areas, temperatures);
}

// ---------------------------------------------------------------------------
// ExosphereModel
// ---------------------------------------------------------------------------

ExosphereModel::ExosphereModel(size_t num_faces) 
    : num_faces_(num_faces),
      transport_matrix_valid_(false),
      time_step_(3600.0),
      convergence_threshold_(1e-6),
      max_iterations_(1000),
      total_mass_sublimated_(0.0),
      total_mass_deposited_(0.0),
      total_mass_escaped_(0.0),
      initial_equatorial_thickness_(1e-4),  // [m]
      initial_polar_thickness_(1e-3) {      // [m]

    state_ = std::make_shared<ExosphereState>(num_faces);
    transport_ = std::make_unique<BallisticTransport>();

    // Uniform 1 mm ice layer on every face
    const double initial_ice_thickness = 1e-3;  // [m]
    const double initial_mass = initial_ice_thickness * constants::ICE_DENSITY;
    
    #ifdef USE_AVX512
        const __m512d ice_mass = _mm512_set1_pd(initial_mass);
        const __m512d ice_thick = _mm512_set1_pd(initial_ice_thickness);
        size_t i = 0;
        for (; i + 8 <= num_faces; i += 8) {
            _mm512_storeu_pd(&state_->accumulated_mass[i], ice_mass);
            _mm512_storeu_pd(&state_->ice_thickness[i], ice_thick);
        }
        for (; i < num_faces; ++i) {
            state_->accumulated_mass[i] = initial_mass;
            state_->ice_thickness[i] = initial_ice_thickness;
        }
    #elif defined(USE_AVX2)
        const __m256d ice_mass = _mm256_set1_pd(initial_mass);
        const __m256d ice_thick = _mm256_set1_pd(initial_ice_thickness);
        size_t i = 0;
        for (; i + 4 <= num_faces; i += 4) {
            _mm256_storeu_pd(&state_->accumulated_mass[i], ice_mass);
            _mm256_storeu_pd(&state_->ice_thickness[i], ice_thick);
        }
        for (; i < num_faces; ++i) {
            state_->accumulated_mass[i] = initial_mass;
            state_->ice_thickness[i] = initial_ice_thickness;
        }
    #else
        for (size_t i = 0; i < num_faces; ++i) {
            state_->accumulated_mass[i] = initial_mass;
            state_->ice_thickness[i] = initial_ice_thickness;
        }
    #endif
}

/**
 * @brief Mean speed, vapor density and emission of n faces, eight at a time (AVX-512).
 *
 * Same quantities as the scalar loop in ExosphereModel::updateTemperatures():
 * vbar = sqrt(8 k T / (pi m)), rho_v = P m / (k T) and E = rho_v vbar / 4 where
 * the face holds ice, else 0. The vapor pressure is an input.
 * @note Neither the vector loop nor its scalar remainder tests T <= 0, which
 *       gives NaN where the scalar path of updateTemperatures() gives 0.
 *
 * @param temperatures      Surface temperature [K]
 * @param accumulated_mass  Ice mass per area [kg m^-2]
 * @param vapor_pressure    Vapor pressure [Pa], computed by the caller
 * @param thermal_velocity  Mean speed [m s^-1] (output)
 * @param vapor_density     Vapor mass density [kg m^-3] (output)
 * @param emission_flux     Sublimation flux [kg m^-2 s^-1] (output)
 * @param n                 Number of faces
 */
#ifdef USE_AVX512
void updateEmissionWithIceCheckAVX512(
    const double* temperatures,
    const double* accumulated_mass,
    double* vapor_pressure,
    double* thermal_velocity,
    double* vapor_density,
    double* emission_flux,
    size_t n) {
    
    const __m512d zero = _mm512_setzero_pd();
    const __m512d quarter = _mm512_set1_pd(0.25);
    const __m512d k_B = _mm512_set1_pd(constants::BOLTZMANN_K);
    const __m512d m_H2O = _mm512_set1_pd(constants::WATER_MOLECULAR_MASS);
    const __m512d pi_val = _mm512_set1_pd(M_PI);
    
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d T = _mm512_loadu_pd(&temperatures[i]);
        __m512d mass = _mm512_loadu_pd(&accumulated_mass[i]);

        __m512d P_vap = _mm512_loadu_pd(&vapor_pressure[i]);

        // vbar = sqrt(8 k T / (pi m))
        __m512d v_th_sq = _mm512_mul_pd(_mm512_set1_pd(8.0), k_B);
        v_th_sq = _mm512_mul_pd(v_th_sq, T);
        v_th_sq = _mm512_div_pd(v_th_sq, _mm512_mul_pd(pi_val, m_H2O));
        __m512d v_th = _mm512_sqrt_pd(v_th_sq);

        // Mass density rho_v = (P / (k T)) m, equal to P M / (R T)
        __m512d rho_v = _mm512_mul_pd(_mm512_div_pd(P_vap, _mm512_mul_pd(k_B, T)), m_H2O);

        // E = rho_v vbar / 4, set to 0 where the face holds no ice
        __m512d emission_theoretical = _mm512_mul_pd(quarter, _mm512_mul_pd(rho_v, v_th));

        __mmask8 ice_available = _mm512_cmp_pd_mask(mass, zero, _CMP_GT_OQ);
        __m512d emission_actual = _mm512_mask_blend_pd(ice_available, zero, emission_theoretical);

        _mm512_storeu_pd(&thermal_velocity[i], v_th);
        _mm512_storeu_pd(&vapor_density[i], rho_v);
        _mm512_storeu_pd(&emission_flux[i], emission_actual);
    }

    // Remainder, scalar
    for (; i < n; ++i) {
        double T = temperatures[i];
        thermal_velocity[i] = std::sqrt(8.0 * constants::BOLTZMANN_K * T /
                                       (M_PI * constants::WATER_MOLECULAR_MASS));
        // Mass density from the ideal gas law, rho_v = P M / (R T)
        vapor_density[i] = vapor_pressure[i] * constants::WATER_MOLAR_MASS /
                          (constants::GAS_CONSTANT_R * T);

        double theoretical_emission = 0.25 * vapor_density[i] * thermal_velocity[i];
        emission_flux[i] = (accumulated_mass[i] > 0.0) ? theoretical_emission : 0.0;
    }
}
#endif

/// updateEmissionWithIceCheckAVX512() four faces at a time (AVX2). The same
/// NaN at T <= 0 applies.
#ifdef USE_AVX2
void updateEmissionWithIceCheckAVX2(
    const double* temperatures,
    const double* accumulated_mass,
    double* vapor_pressure,
    double* thermal_velocity,
    double* vapor_density,
    double* emission_flux,
    size_t n) {
    
    const __m256d zero = _mm256_setzero_pd();
    const __m256d quarter = _mm256_set1_pd(0.25);
    const __m256d k_B = _mm256_set1_pd(constants::BOLTZMANN_K);
    const __m256d m_H2O = _mm256_set1_pd(constants::WATER_MOLECULAR_MASS);
    const __m256d pi_val = _mm256_set1_pd(M_PI);
    
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d T = _mm256_loadu_pd(&temperatures[i]);
        __m256d mass = _mm256_loadu_pd(&accumulated_mass[i]);

        __m256d P_vap = _mm256_loadu_pd(&vapor_pressure[i]);

        // vbar = sqrt(8 k T / (pi m))
        __m256d v_th_sq = _mm256_mul_pd(_mm256_set1_pd(8.0), k_B);
        v_th_sq = _mm256_mul_pd(v_th_sq, T);
        v_th_sq = _mm256_div_pd(v_th_sq, _mm256_mul_pd(pi_val, m_H2O));
        __m256d v_th = _mm256_sqrt_pd(v_th_sq);

        // Mass density rho_v = (P / (k T)) m, equal to P M / (R T)
        __m256d rho_v = _mm256_mul_pd(_mm256_div_pd(P_vap, _mm256_mul_pd(k_B, T)), m_H2O);

        // E = rho_v vbar / 4, set to 0 where the face holds no ice
        __m256d emission_theoretical = _mm256_mul_pd(quarter, _mm256_mul_pd(rho_v, v_th));

        __m256d ice_mask = _mm256_cmp_pd(mass, zero, _CMP_GT_OQ);
        __m256d emission_actual = _mm256_and_pd(emission_theoretical, ice_mask);

        _mm256_storeu_pd(&thermal_velocity[i], v_th);
        _mm256_storeu_pd(&vapor_density[i], rho_v);
        _mm256_storeu_pd(&emission_flux[i], emission_actual);
    }

    // Remainder, scalar
    for (; i < n; ++i) {
        double T = temperatures[i];
        thermal_velocity[i] = std::sqrt(8.0 * constants::BOLTZMANN_K * T /
                                       (M_PI * constants::WATER_MOLECULAR_MASS));
        // Mass density from the ideal gas law, rho_v = P M / (R T)
        vapor_density[i] = vapor_pressure[i] * constants::WATER_MOLAR_MASS /
                          (constants::GAS_CONSTANT_R * T);

        double theoretical_emission = 0.25 * vapor_density[i] * thermal_velocity[i];
        emission_flux[i] = (accumulated_mass[i] > 0.0) ? theoretical_emission : 0.0;
    }
}
#endif

void ExosphereModel::setMeshGeometry(const std::vector<std::array<double, 3>>& face_centers,
                                    const std::vector<double>& face_areas) {
    face_centers_ = face_centers;
    face_areas_ = face_areas;
    transport_matrix_valid_ = false;
    
    calculateFaceCoordinates();
}

void ExosphereModel::calculateFaceCoordinates() {
    face_latitudes_.resize(num_faces_);
    face_longitudes_.resize(num_faces_);
    
    #pragma omp parallel for
    for (size_t i = 0; i < num_faces_; ++i) {
        double x = face_centers_[i][0];
        double y = face_centers_[i][1];
        double z = face_centers_[i][2];
        double r = std::sqrt(x*x + y*y + z*z);
        
        face_latitudes_[i] = std::asin(z / r) * 180.0 / M_PI;
        face_longitudes_[i] = std::atan2(y, x) * 180.0 / M_PI;
    }
}

void ExosphereModel::updateTemperatures(const std::vector<double>& temperatures) {
    if (temperatures.size() != num_faces_) {
        throw std::runtime_error("Temperature array size mismatch");
    }
    
    #pragma omp parallel for
    for (size_t i = 0; i < num_faces_; ++i) {
        state_->vapor_pressure[i] = VaporPressure::calculateVaporPressure(temperatures[i]);
    }

    // Mean speed, vapor density and emission. Faces without ice do not emit.
    #ifdef USE_AVX512
        updateEmissionWithIceCheckAVX512(
            temperatures.data(),
            state_->accumulated_mass.data(),
            state_->vapor_pressure.data(),
            state_->thermal_velocity.data(),
            state_->vapor_density.data(),
            state_->emission_flux.data(),
            num_faces_
        );
    #elif defined(USE_AVX2)
        updateEmissionWithIceCheckAVX2(
            temperatures.data(),
            state_->accumulated_mass.data(),
            state_->vapor_pressure.data(),
            state_->thermal_velocity.data(),
            state_->vapor_density.data(),
            state_->emission_flux.data(),
            num_faces_
        );
    #else
        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            state_->thermal_velocity[i] = VaporPressure::calculateThermalVelocity(temperatures[i]);
            state_->vapor_density[i] = VaporPressure::calculateVaporDensity(
                state_->vapor_pressure[i], temperatures[i]);

            // Hertz-Knudsen flux E = rho_v vbar / 4 [kg m^-2 s^-1]
            double theoretical_emission = state_->vapor_density[i] * state_->thermal_velocity[i] / 4.0;

            if (state_->accumulated_mass[i] > 0.0) {
                state_->emission_flux[i] = theoretical_emission;
            } else {
                state_->emission_flux[i] = 0.0;
            }
        }
    #endif
    
    // Escape flux for the budget. The transport applies its own escape share.
    #pragma omp parallel for
    for (size_t i = 0; i < num_faces_; ++i) {
        double escape_frac = transport_->calculateEscapeFraction(temperatures[i]);
        state_->escape_flux[i] = state_->emission_flux[i] * escape_frac;
    }

    last_temperatures_ = temperatures;

    // evolveTimeStep() uses the matrix-free product. A stored matrix holds every
    // pair within the kernel cutoff, which grows as N^2, so it is built only
    // with EXO_USE_MATRIX=1 (for small meshes).
    {
        bool use_matrix = false;
        if (const char* envp = std::getenv("EXO_USE_MATRIX")) {
            use_matrix = (std::atoi(envp) != 0);
        }
        if (!use_matrix || skip_matrix_rebuild_) {
            return;
        }
    }

    // Builder choice: smooth kernel by default (no shell binning), else the
    // shell builders, cached unless EXO_NO_CACHE is nonzero
    bool use_cached = true;
    if (const char* envp = std::getenv("EXO_NO_CACHE")) {
        use_cached = (std::atoi(envp) == 0);
    }

    bool use_smooth_kernel = true;
    if (const char* envp = std::getenv("EXO_USE_SMOOTH_KERNEL")) {
        use_smooth_kernel = (std::atoi(envp) != 0);
    }

    bool use_adaptive = true;
    if (const char* envp = std::getenv("EXO_NO_ADAPTIVE")) {
        use_adaptive = (std::atoi(envp) == 0);
    }

    // Keep the stored matrix while the temperatures stay within the rebuild thresholds
    bool needs_rebuild = true;
    if (use_adaptive) {
        needs_rebuild = transport_->needsMatrixRebuild(temperatures);
        if (!needs_rebuild) {
            return;
        }
    }

    if (use_smooth_kernel) {
        if (verbose_) {
            std::cout << "Building transport matrix (SMOOTH kernel)..." << std::flush;
        }
        transport_matrix_ = transport_->buildTransportMatrixSmooth(face_centers_, face_areas_, temperatures);
        if (verbose_) {
            std::cout << " done (" << num_faces_ << " faces, "
                      << transport_matrix_.nonZeros() << " non-zeros)" << std::endl;
        }
    } else if (use_cached) {
        transport_matrix_ = transport_->buildTransportMatrixCached(face_centers_, face_areas_, temperatures);
    } else {
        transport_matrix_ = transport_->buildTransportMatrix(face_centers_, face_areas_, temperatures);
    }
    transport_matrix_valid_ = true;
}

/**
 * @brief Explicit Euler update of the ice mass, eight faces at a time (AVX-512).
 *
 * m <- max(0, m + net_flux dt) and ice_thickness = m / ICE_DENSITY, as the
 * scalar loop in ExosphereModel::evolveTimeStep().
 *
 * @param accumulated_mass  Ice mass per area [kg m^-2] (updated)
 * @param ice_thickness     Ice thickness [m] (output)
 * @param net_flux          Deposition minus emission [kg m^-2 s^-1]
 * @param dt                Time step [s]
 * @param n                 Number of faces
 */
#ifdef USE_AVX512
void updateMassAVX512(
    double* accumulated_mass,
    double* ice_thickness,
    const double* net_flux,
    double dt,
    size_t n) {
    
    const __m512d zero = _mm512_setzero_pd();
    const __m512d dt_vec = _mm512_set1_pd(dt);
    const __m512d ice_density_inv = _mm512_set1_pd(1.0 / constants::ICE_DENSITY);
    
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d mass = _mm512_loadu_pd(&accumulated_mass[i]);
        __m512d flux = _mm512_loadu_pd(&net_flux[i]);
        
        __m512d dm = _mm512_mul_pd(flux, dt_vec);
        
        __m512d new_mass = _mm512_add_pd(mass, dm);
        
        // Ice mass cannot go below 0
        new_mass = _mm512_max_pd(new_mass, zero);
        
        __m512d thickness = _mm512_mul_pd(new_mass, ice_density_inv);
        
        _mm512_storeu_pd(&accumulated_mass[i], new_mass);
        _mm512_storeu_pd(&ice_thickness[i], thickness);
    }
    
    // Remainder, scalar
    for (; i < n; ++i) {
        double new_mass = accumulated_mass[i] + net_flux[i] * dt;
        accumulated_mass[i] = std::max(0.0, new_mass);
        ice_thickness[i] = accumulated_mass[i] / constants::ICE_DENSITY;
    }
}
#endif

/// updateMassAVX512() four faces at a time (AVX2).
#ifdef USE_AVX2
void updateMassAVX2(
    double* accumulated_mass,
    double* ice_thickness,
    const double* net_flux,
    double dt,
    size_t n) {
    
    const __m256d zero = _mm256_setzero_pd();
    const __m256d dt_vec = _mm256_set1_pd(dt);
    const __m256d ice_density_inv = _mm256_set1_pd(1.0 / constants::ICE_DENSITY);
    
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d mass = _mm256_loadu_pd(&accumulated_mass[i]);
        __m256d flux = _mm256_loadu_pd(&net_flux[i]);
        
        __m256d dm = _mm256_mul_pd(flux, dt_vec);
        
        __m256d new_mass = _mm256_add_pd(mass, dm);
        
        // Ice mass cannot go below 0
        new_mass = _mm256_max_pd(new_mass, zero);
        
        __m256d thickness = _mm256_mul_pd(new_mass, ice_density_inv);
        
        _mm256_storeu_pd(&accumulated_mass[i], new_mass);
        _mm256_storeu_pd(&ice_thickness[i], thickness);
    }
    
    // Remainder, scalar
    for (; i < n; ++i) {
        double new_mass = accumulated_mass[i] + net_flux[i] * dt;
        accumulated_mass[i] = std::max(0.0, new_mass);
        ice_thickness[i] = accumulated_mass[i] / constants::ICE_DENSITY;
    }
}
#endif

void ExosphereModel::updateTransportMatrix(bool force_rebuild) {
    if (!transport_matrix_valid_ || force_rebuild) {
        std::vector<double> temperatures(num_faces_);
        
        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            double v_th = state_->thermal_velocity[i];
            if (v_th > 0.0) {
                temperatures[i] = (v_th * v_th * M_PI * constants::WATER_MOLECULAR_MASS) / 
                                (8.0 * constants::BOLTZMANN_K);
            } else {
                temperatures[i] = 0.0;
            }
        }
        
        transport_->buildTransportMatrixOptimized(face_centers_, face_areas_, 
                                                 temperatures, transport_matrix_, true);
        transport_matrix_valid_ = true;
    }
}

void ExosphereModel::setLatitudinalIceDistribution(double equatorial_thickness, 
                                                   double polar_thickness) {
    if (equatorial_thickness < 0.0 || polar_thickness < 0.0) {
        throw std::invalid_argument("Ice thickness values must be non-negative");
    }
    
    if (equatorial_thickness == 0.0 && polar_thickness == 0.0) {
        throw std::invalid_argument("At least one thickness value must be positive");
    }
    
    if (face_latitudes_.empty() || face_longitudes_.empty()) {
        calculateFaceCoordinates();
    }
    
    // h(lat) = h_eq + (h_pole - h_eq) sin^2(lat)
    const double thickness_diff = polar_thickness - equatorial_thickness;
    
    double min_thickness = std::numeric_limits<double>::max();
    double max_thickness = 0.0;
    double total_mass_before = getTotalIceMass();
    
#ifdef __AVX512F__
    // AVX-512: sin in scalar (no vector sin without SVML), the rest in vectors
    {
        const __m512d eq_thick = _mm512_set1_pd(equatorial_thickness);
        const __m512d thick_diff = _mm512_set1_pd(thickness_diff);
        const __m512d ice_dens = _mm512_set1_pd(constants::ICE_DENSITY);
        const __m512d pi_180 = _mm512_set1_pd(M_PI / 180.0);
        const __m512d two = _mm512_set1_pd(2.0);
        
        size_t i = 0;
        for (; i + 8 <= num_faces_; i += 8) {
            __m512d lat_deg = _mm512_loadu_pd(&face_latitudes_[i]);
            
            __m512d lat_rad = _mm512_mul_pd(lat_deg, pi_180);
            
            alignas(64) double sin_vals[8];
            for (int j = 0; j < 8; ++j) {
                sin_vals[j] = std::sin(face_latitudes_[i + j] * M_PI / 180.0);
            }
            __m512d sin_lat = _mm512_load_pd(sin_vals);
            
            __m512d abs_sin_lat = _mm512_abs_pd(sin_lat);
            __m512d sin_lat_sq = _mm512_mul_pd(abs_sin_lat, abs_sin_lat);
            
            __m512d thickness = _mm512_fmadd_pd(thick_diff, sin_lat_sq, eq_thick);
            
            __m512d mass = _mm512_mul_pd(thickness, ice_dens);
            
            _mm512_storeu_pd(&state_->ice_thickness[i], thickness);
            _mm512_storeu_pd(&state_->accumulated_mass[i], mass);
            
            for (int j = 0; j < 8 && (i + j) < num_faces_; ++j) {
                min_thickness = std::min(min_thickness, state_->ice_thickness[i + j]);
                max_thickness = std::max(max_thickness, state_->ice_thickness[i + j]);
            }
        }
        
        // Remainder, scalar
        for (; i < num_faces_; ++i) {
            double lat_rad = face_latitudes_[i] * M_PI / 180.0;
            double sin_lat = std::sin(lat_rad);
            double sin_lat_sq = sin_lat * sin_lat;
            
            double thickness = equatorial_thickness + thickness_diff * sin_lat_sq;
            state_->ice_thickness[i] = thickness;
            state_->accumulated_mass[i] = thickness * constants::ICE_DENSITY;
            
            min_thickness = std::min(min_thickness, thickness);
            max_thickness = std::max(max_thickness, thickness);
        }
    }
#elif defined(__AVX2__)
    // AVX2: sin in scalar, four faces stored at a time
    {
        const __m256d ice_dens = _m256_set1_pd(constants::ICE_DENSITY);
        
        #pragma omp parallel for reduction(min:min_thickness) reduction(max:max_thickness)
        for (size_t i = 0; i < num_faces_; i += 4) {
            size_t batch_size = std::min(size_t(4), num_faces_ - i);
            
            alignas(32) double thickness_vals[4];
            alignas(32) double mass_vals[4];
            
            for (size_t j = 0; j < batch_size; ++j) {
                double lat_rad = face_latitudes_[i + j] * M_PI / 180.0;
                double sin_lat = std::sin(lat_rad);
                double sin_lat_sq = sin_lat * sin_lat;
                
                thickness_vals[j] = equatorial_thickness + thickness_diff * sin_lat_sq;
                mass_vals[j] = thickness_vals[j] * constants::ICE_DENSITY;
                
                min_thickness = std::min(min_thickness, thickness_vals[j]);
                max_thickness = std::max(max_thickness, thickness_vals[j]);
            }
            
            if (batch_size == 4) {
                __m256d thickness = _mm256_load_pd(thickness_vals);
                __m256d mass = _mm256_load_pd(mass_vals);
                _mm256_storeu_pd(&state_->ice_thickness[i], thickness);
                _mm256_storeu_pd(&state_->accumulated_mass[i], mass);
            } else {
                for (size_t j = 0; j < batch_size; ++j) {
                    state_->ice_thickness[i + j] = thickness_vals[j];
                    state_->accumulated_mass[i + j] = mass_vals[j];
                }
            }
        }
    }
#else
    {
        #pragma omp parallel for reduction(min:min_thickness) reduction(max:max_thickness)
        for (size_t i = 0; i < num_faces_; ++i) {
            double lat_rad = face_latitudes_[i] * M_PI / 180.0;
            
            double sin_lat = std::sin(lat_rad);
            double sin_lat_sq = sin_lat * sin_lat;
            
            double thickness = equatorial_thickness + thickness_diff * sin_lat_sq;
            
            state_->ice_thickness[i] = thickness;
            state_->accumulated_mass[i] = thickness * constants::ICE_DENSITY;
            
            min_thickness = std::min(min_thickness, thickness);
            max_thickness = std::max(max_thickness, thickness);
        }
    }
#endif
    
    // Ice mass and mean thickness in three latitude zones: |lat| < 30, 30-60 and >= 60 deg
    double total_mass = 0.0;
    double equatorial_mass = 0.0;
    double mid_latitude_mass = 0.0;
    double polar_mass = 0.0;
    
    int equatorial_faces = 0;
    int mid_latitude_faces = 0;
    int polar_faces = 0;
    
    double equatorial_avg_thickness = 0.0;
    double mid_latitude_avg_thickness = 0.0;
    double polar_avg_thickness = 0.0;
    
    #pragma omp parallel for reduction(+:total_mass,equatorial_mass,mid_latitude_mass,polar_mass,\
                                        equatorial_faces,mid_latitude_faces,polar_faces,\
                                        equatorial_avg_thickness,mid_latitude_avg_thickness,polar_avg_thickness)
    for (size_t i = 0; i < num_faces_; ++i) {
        double face_mass = state_->accumulated_mass[i] * face_areas_[i];
        total_mass += face_mass;
        
        double abs_lat = std::abs(face_latitudes_[i]);
        
        if (abs_lat < 30.0) {
            equatorial_mass += face_mass;
            equatorial_avg_thickness += state_->ice_thickness[i];
            equatorial_faces++;
        } else if (abs_lat < 60.0) {
            mid_latitude_mass += face_mass;
            mid_latitude_avg_thickness += state_->ice_thickness[i];
            mid_latitude_faces++;
        } else {
            polar_mass += face_mass;
            polar_avg_thickness += state_->ice_thickness[i];
            polar_faces++;
        }
    }
    
    if (equatorial_faces > 0) {
        equatorial_avg_thickness /= equatorial_faces;
    }
    if (mid_latitude_faces > 0) {
        mid_latitude_avg_thickness /= mid_latitude_faces;
    }
    if (polar_faces > 0) {
        polar_avg_thickness /= polar_faces;
    }
    
    // Northern and southern ice mass. Faces at latitude 0 count as southern.
    double north_mass = 0.0;
    double south_mass = 0.0;
    
    for (size_t i = 0; i < num_faces_; ++i) {
        double face_mass = state_->accumulated_mass[i] * face_areas_[i];
        if (face_latitudes_[i] > 0) {
            north_mass += face_mass;
        } else {
            south_mass += face_mass;
        }
    }
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "Latitudinal Ice Distribution Initialized" << std::endl;
    std::cout << "========================================" << std::endl;
    
    std::cout << "\nInput Parameters:" << std::endl;
    std::cout << "  Equatorial thickness: " << std::fixed << std::setprecision(1) 
              << equatorial_thickness * 1e6 << " μm" << std::endl;
    std::cout << "  Polar thickness: " << polar_thickness * 1e6 << " μm" << std::endl;
    
    std::cout << "\nActual Distribution:" << std::endl;
    std::cout << "  Minimum thickness: " << min_thickness * 1e6 << " μm" << std::endl;
    std::cout << "  Maximum thickness: " << max_thickness * 1e6 << " μm" << std::endl;
    std::cout << "  Ratio (max/min): " << std::fixed << std::setprecision(2) 
              << (max_thickness / std::max(min_thickness, 1e-20)) << std::endl;
    
    std::cout << "\nLatitude Zone Statistics:" << std::endl;
    std::cout << "  Equatorial (|lat| < 30°):" << std::endl;
    std::cout << "    Faces: " << equatorial_faces << std::endl;
    std::cout << "    Avg thickness: " << std::fixed << std::setprecision(1) 
              << equatorial_avg_thickness * 1e6 << " μm" << std::endl;
    std::cout << "    Mass fraction: " << std::fixed << std::setprecision(1) 
              << (equatorial_mass / total_mass * 100.0) << "%" << std::endl;
    
    std::cout << "  Mid-latitude (30° ≤ |lat| < 60°):" << std::endl;
    std::cout << "    Faces: " << mid_latitude_faces << std::endl;
    std::cout << "    Avg thickness: " << mid_latitude_avg_thickness * 1e6 << " μm" << std::endl;
    std::cout << "    Mass fraction: " << (mid_latitude_mass / total_mass * 100.0) << "%" << std::endl;
    
    std::cout << "  Polar (|lat| ≥ 60°):" << std::endl;
    std::cout << "    Faces: " << polar_faces << std::endl;
    std::cout << "    Avg thickness: " << polar_avg_thickness * 1e6 << " μm" << std::endl;
    std::cout << "    Mass fraction: " << (polar_mass / total_mass * 100.0) << "%" << std::endl;
    
    std::cout << "\nHemisphere Balance:" << std::endl;
    std::cout << "  Northern hemisphere: " << std::scientific << std::setprecision(3) 
              << north_mass << " kg (" << std::fixed << std::setprecision(1) 
              << (north_mass / total_mass * 100.0) << "%)" << std::endl;
    std::cout << "  Southern hemisphere: " << std::scientific << std::setprecision(3) 
              << south_mass << " kg (" << std::fixed << std::setprecision(1) 
              << (south_mass / total_mass * 100.0) << "%)" << std::endl;
    std::cout << "  N/S ratio: " << std::fixed << std::setprecision(3) 
              << (north_mass / std::max(south_mass, 1e-20)) << std::endl;
    
    std::cout << "\nGlobal Statistics:" << std::endl;
    std::cout << "  Total ice mass: " << std::scientific << std::setprecision(4) 
              << total_mass << " kg" << std::endl;
    
    if (total_mass_before > 0.0) {
        std::cout << "  Previous mass: " << total_mass_before << " kg" << std::endl;
        std::cout << "  Mass change: " << (total_mass - total_mass_before) << " kg" << std::endl;
    }
    
    // Thickness of a uniform global layer of the same mass, on a sphere of EUROPA_RADIUS
    double global_surface_area = 4.0 * M_PI * constants::EUROPA_RADIUS * constants::EUROPA_RADIUS;
    double equivalent_thickness = total_mass / (constants::ICE_DENSITY * global_surface_area);
    std::cout << "  Equivalent uniform thickness: " << std::fixed << std::setprecision(2) 
              << equivalent_thickness * 1e6 << " μm" << std::endl;
    
    std::cout << "========================================\n" << std::endl;
    
    initial_equatorial_thickness_ = equatorial_thickness;
    initial_polar_thickness_ = polar_thickness;
    
    // Running totals start again from the new ice distribution
    total_mass_sublimated_ = 0.0;
    total_mass_deposited_ = 0.0;
    total_mass_escaped_ = 0.0;
}

void ExosphereModel::setInitialIceDistribution(const std::vector<double>& initial_mass) {
    if (initial_mass.size() != num_faces_) {
        throw std::invalid_argument(
            "Initial mass array size (" + std::to_string(initial_mass.size()) + 
            ") does not match number of faces (" + std::to_string(num_faces_) + ")");
    }
    
    for (size_t i = 0; i < num_faces_; ++i) {
        if (initial_mass[i] < 0.0) {
            throw std::invalid_argument(
                "Negative mass value at face " + std::to_string(i) + 
                ": " + std::to_string(initial_mass[i]) + " kg/m²");
        }
        if (!std::isfinite(initial_mass[i])) {
            throw std::invalid_argument(
                "Non-finite mass value at face " + std::to_string(i));
        }
    }
    
    double total_mass_before = getTotalIceMass();
    
    double min_mass = std::numeric_limits<double>::max();
    double max_mass = 0.0;
    double total_mass_new = 0.0;
    size_t zero_mass_faces = 0;
    size_t nonzero_mass_faces = 0;
    
#ifdef __AVX512F__
    {
        const __m512d ice_density_inv = _mm512_set1_pd(1.0 / constants::ICE_DENSITY);
        const __m512d zero = _mm512_setzero_pd();
        
        size_t i = 0;
        for (; i + 8 <= num_faces_; i += 8) {
            __m512d mass = _mm512_loadu_pd(&initial_mass[i]);
            
            __m512d thickness = _mm512_mul_pd(mass, ice_density_inv);
            
            _mm512_storeu_pd(&state_->accumulated_mass[i], mass);
            _mm512_storeu_pd(&state_->ice_thickness[i], thickness);
            
            __mmask8 zero_mask = _mm512_cmp_pd_mask(mass, zero, _CMP_EQ_OQ);
            zero_mass_faces += __builtin_popcount(zero_mask);
            nonzero_mass_faces += __builtin_popcount(~zero_mask & 0xFF);
            
            for (size_t j = 0; j < 8 && (i + j) < num_faces_; ++j) {
                double m = initial_mass[i + j];
                if (m > 0.0) {
                    min_mass = std::min(min_mass, m);
                    max_mass = std::max(max_mass, m);
                }
                total_mass_new += m * face_areas_[i + j];
            }
        }
        
        // Remainder, scalar
        for (; i < num_faces_; ++i) {
            state_->accumulated_mass[i] = initial_mass[i];
            state_->ice_thickness[i] = initial_mass[i] / constants::ICE_DENSITY;
            
            if (initial_mass[i] == 0.0) {
                zero_mass_faces++;
            } else {
                nonzero_mass_faces++;
                min_mass = std::min(min_mass, initial_mass[i]);
                max_mass = std::max(max_mass, initial_mass[i]);
            }
            total_mass_new += initial_mass[i] * face_areas_[i];
        }
    }
#elif defined(__AVX2__)
    {
        const __m256d ice_density_inv = _mm256_set1_pd(1.0 / constants::ICE_DENSITY);
        const __m256d zero = _mm256_setzero_pd();
        
        size_t i = 0;
        for (; i + 4 <= num_faces_; i += 4) {
            __m256d mass = _mm256_loadu_pd(&initial_mass[i]);
            
            __m256d thickness = _mm256_mul_pd(mass, ice_density_inv);
            
            _mm256_storeu_pd(&state_->accumulated_mass[i], mass);
            _mm256_storeu_pd(&state_->ice_thickness[i], thickness);
            
            for (size_t j = 0; j < 4 && (i + j) < num_faces_; ++j) {
                double m = initial_mass[i + j];
                if (m == 0.0) {
                    zero_mass_faces++;
                } else {
                    nonzero_mass_faces++;
                    min_mass = std::min(min_mass, m);
                    max_mass = std::max(max_mass, m);
                }
                total_mass_new += m * face_areas_[i + j];
            }
        }
        
        // Remainder, scalar
        for (; i < num_faces_; ++i) {
            state_->accumulated_mass[i] = initial_mass[i];
            state_->ice_thickness[i] = initial_mass[i] / constants::ICE_DENSITY;
            
            if (initial_mass[i] == 0.0) {
                zero_mass_faces++;
            } else {
                nonzero_mass_faces++;
                min_mass = std::min(min_mass, initial_mass[i]);
                max_mass = std::max(max_mass, initial_mass[i]);
            }
            total_mass_new += initial_mass[i] * face_areas_[i];
        }
    }
#else
    {
        #pragma omp parallel for reduction(+:total_mass_new,zero_mass_faces,nonzero_mass_faces) \
                                reduction(min:min_mass) reduction(max:max_mass)
        for (size_t i = 0; i < num_faces_; ++i) {
            state_->accumulated_mass[i] = initial_mass[i];
            state_->ice_thickness[i] = initial_mass[i] / constants::ICE_DENSITY;
            
            if (initial_mass[i] == 0.0) {
                zero_mass_faces++;
            } else {
                nonzero_mass_faces++;
                min_mass = std::min(min_mass, initial_mass[i]);
                max_mass = std::max(max_mass, initial_mass[i]);
            }
            
            total_mass_new += initial_mass[i] * face_areas_[i];
        }
    }
#endif
    
    // Mean, standard deviation and median over the faces that hold ice
    double mean_mass = 0.0;
    double std_dev_mass = 0.0;
    double median_mass = 0.0;
    
    if (nonzero_mass_faces > 0) {
        double sum_nonzero = 0.0;
        for (size_t i = 0; i < num_faces_; ++i) {
            if (initial_mass[i] > 0.0) {
                sum_nonzero += initial_mass[i];
            }
        }
        mean_mass = sum_nonzero / nonzero_mass_faces;
        
        double sum_sq_diff = 0.0;
        for (size_t i = 0; i < num_faces_; ++i) {
            if (initial_mass[i] > 0.0) {
                double diff = initial_mass[i] - mean_mass;
                sum_sq_diff += diff * diff;
            }
        }
        std_dev_mass = std::sqrt(sum_sq_diff / nonzero_mass_faces);
        
        // Median: the value of rank n/2 (the upper middle value for even n)
        std::vector<double> nonzero_masses;
        nonzero_masses.reserve(nonzero_mass_faces);
        for (size_t i = 0; i < num_faces_; ++i) {
            if (initial_mass[i] > 0.0) {
                nonzero_masses.push_back(initial_mass[i]);
            }
        }
        if (!nonzero_masses.empty()) {
            size_t median_idx = nonzero_masses.size() / 2;
            std::nth_element(nonzero_masses.begin(), 
                           nonzero_masses.begin() + median_idx, 
                           nonzero_masses.end());
            median_mass = nonzero_masses[median_idx];
        }
    }
    
    // Mass in the three latitude zones, when latitudes have been computed
    double equatorial_mass = 0.0;
    double mid_latitude_mass = 0.0;
    double polar_mass = 0.0;
    bool has_coordinates = !face_latitudes_.empty();
    
    if (has_coordinates) {
        for (size_t i = 0; i < num_faces_; ++i) {
            double face_total_mass = initial_mass[i] * face_areas_[i];
            double abs_lat = std::abs(face_latitudes_[i]);
            
            if (abs_lat < 30.0) {
                equatorial_mass += face_total_mass;
            } else if (abs_lat < 60.0) {
                mid_latitude_mass += face_total_mass;
            } else {
                polar_mass += face_total_mass;
            }
        }
    }
    
    double min_thickness = (min_mass == std::numeric_limits<double>::max()) ? 
                          0.0 : min_mass / constants::ICE_DENSITY;
    double max_thickness = max_mass / constants::ICE_DENSITY;
    double mean_thickness = mean_mass / constants::ICE_DENSITY;
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "Initial Ice Distribution Set" << std::endl;
    std::cout << "========================================" << std::endl;
    
    std::cout << "\nDistribution Statistics:" << std::endl;
    std::cout << "  Total faces: " << num_faces_ << std::endl;
    std::cout << "  Faces with ice: " << nonzero_mass_faces 
              << " (" << std::fixed << std::setprecision(1) 
              << (100.0 * nonzero_mass_faces / num_faces_) << "%)" << std::endl;
    std::cout << "  Faces without ice: " << zero_mass_faces 
              << " (" << (100.0 * zero_mass_faces / num_faces_) << "%)" << std::endl;
    
    if (nonzero_mass_faces > 0) {
        std::cout << "\nIce Coverage (non-zero faces only):" << std::endl;
        std::cout << "  Accumulated Mass (kg/m²):" << std::endl;
        std::cout << "    Minimum: " << std::scientific << std::setprecision(3) 
                  << min_mass << std::endl;
        std::cout << "    Maximum: " << max_mass << std::endl;
        std::cout << "    Mean: " << mean_mass << std::endl;
        std::cout << "    Median: " << median_mass << std::endl;
        std::cout << "    Std Dev: " << std_dev_mass << std::endl;
        std::cout << "    Ratio (max/min): " << std::fixed << std::setprecision(2) 
                  << (max_mass / std::max(min_mass, 1e-20)) << std::endl;
        
        std::cout << "\n  Ice Thickness:" << std::endl;
        std::cout << "    Minimum: " << std::fixed << std::setprecision(1) 
                  << min_thickness * 1e6 << " μm" << std::endl;
        std::cout << "    Maximum: " << max_thickness * 1e6 << " μm" << std::endl;
        std::cout << "    Mean: " << mean_thickness * 1e6 << " μm" << std::endl;
    }
    
    if (has_coordinates && total_mass_new > 0.0) {
        std::cout << "\nLatitudinal Distribution:" << std::endl;
        std::cout << "  Equatorial (|lat| < 30°): " << std::fixed << std::setprecision(1)
                  << (equatorial_mass / total_mass_new * 100.0) << "%" << std::endl;
        std::cout << "  Mid-latitude (30° ≤ |lat| < 60°): " 
                  << (mid_latitude_mass / total_mass_new * 100.0) << "%" << std::endl;
        std::cout << "  Polar (|lat| ≥ 60°): " 
                  << (polar_mass / total_mass_new * 100.0) << "%" << std::endl;
    }
    
    std::cout << "\nGlobal Statistics:" << std::endl;
    std::cout << "  Total ice mass: " << std::scientific << std::setprecision(4) 
              << total_mass_new << " kg" << std::endl;
    
    if (total_mass_before > 0.0) {
        double mass_change = total_mass_new - total_mass_before;
        std::cout << "  Previous mass: " << total_mass_before << " kg" << std::endl;
        std::cout << "  Mass change: " << mass_change << " kg ";
        
        if (std::abs(mass_change) > 1e-10) {
            std::cout << "(" << std::showpos << std::fixed << std::setprecision(1) 
                      << (mass_change / total_mass_before * 100.0) << "%)" << std::noshowpos;
        }
        std::cout << std::endl;
    }
    
    // Thickness of a uniform global layer of the same mass, on a sphere of EUROPA_RADIUS
    double global_surface_area = 4.0 * M_PI * constants::EUROPA_RADIUS * constants::EUROPA_RADIUS;
    double equivalent_thickness = total_mass_new / (constants::ICE_DENSITY * global_surface_area);
    std::cout << "  Equivalent uniform thickness: " << std::fixed << std::setprecision(2) 
              << equivalent_thickness * 1e6 << " μm" << std::endl;
    
    double ice_covered_area = 0.0;
    for (size_t i = 0; i < num_faces_; ++i) {
        if (initial_mass[i] > 0.0) {
            ice_covered_area += face_areas_[i];
        }
    }
    std::cout << "  Ice-covered surface area: " << std::scientific << std::setprecision(3)
              << ice_covered_area / 1e6 << " km² (" << std::fixed << std::setprecision(1)
              << (ice_covered_area / global_surface_area * 100.0) << "%)" << std::endl;
    
    std::cout << "========================================\n" << std::endl;
    
    // Running totals start again from the new ice distribution
    total_mass_sublimated_ = 0.0;
    total_mass_deposited_ = 0.0;
    total_mass_escaped_ = 0.0;
}

void ExosphereModel::setInitialIceDistribution(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open ice distribution file: " + filename);
    }
    
    std::vector<double> initial_mass;
    initial_mass.reserve(num_faces_);
    
    std::string line;
    size_t line_num = 0;
    
    while (std::getline(file, line)) {
        line_num++;
        
        // Lines starting with # are comments
        if (line.empty() || line[0] == '#') {
            continue;
        }
        
        try {
            double mass = std::stod(line);
            initial_mass.push_back(mass);
        } catch (const std::exception& e) {
            throw std::runtime_error("Error parsing line " + std::to_string(line_num) + 
                                   " in file " + filename + ": " + e.what());
        }
        
        if (initial_mass.size() > num_faces_) {
            throw std::runtime_error("Too many values in ice distribution file. Expected " +
                                   std::to_string(num_faces_) + " but file has more.");
        }
    }
    
    if (initial_mass.size() != num_faces_) {
        throw std::runtime_error("Ice distribution file has " + 
                               std::to_string(initial_mass.size()) + 
                               " values but mesh has " + std::to_string(num_faces_) + " faces.");
    }
    
    file.close();
    
    std::cout << "Loading ice distribution from file: " << filename << std::endl;
    setInitialIceDistribution(initial_mass);
}

void ExosphereModel::exportIceDistribution(const std::string& filename) const {
    std::ofstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot create ice distribution file: " + filename);
    }
    
    file << "# Europa Exosphere Model - Ice Distribution\n";
    file << "# Format: accumulated_mass (kg/m²) per face\n";
    file << "# Number of faces: " << num_faces_ << "\n";
    file << "# Total ice mass: " << getTotalIceMass() << " kg\n";
    file << std::scientific << std::setprecision(12);
    
    for (size_t i = 0; i < num_faces_; ++i) {
        file << state_->accumulated_mass[i] << "\n";
    }
    
    file.close();
    std::cout << "Ice distribution exported to: " << filename << std::endl;
}

void ExosphereModel::evolveTimeStep(double dt) {
    // Emission of each face as mass per time, E_i A_i [kg s^-1]
    std::vector<double> emission_vec(num_faces_);
    for (size_t i = 0; i < num_faces_; ++i) {
        emission_vec[i] = state_->emission_flux[i] * face_areas_[i];
    }

    std::vector<double> deposition_vec;
    if (!last_temperatures_.empty()) {
        computeTransportProduct(last_temperatures_, emission_vec, deposition_vec);
    } else {
        // No temperatures stored yet: use the stored matrix
        if (!transport_matrix_valid_) {
            updateTransportMatrix();
        }
        Eigen::VectorXd em(num_faces_);
        for (size_t i = 0; i < num_faces_; ++i) em(i) = emission_vec[i];
        Eigen::VectorXd dep = transport_matrix_ * em;
        deposition_vec.resize(num_faces_);
        for (size_t i = 0; i < num_faces_; ++i) deposition_vec[i] = dep(i);
    }

    // Deposition per area and net flux [kg m^-2 s^-1]
    #pragma omp parallel for
    for (size_t i = 0; i < num_faces_; ++i) {
        state_->deposition_flux[i] = deposition_vec[i] / face_areas_[i];
        state_->net_flux[i] = state_->deposition_flux[i] - state_->emission_flux[i];
    }

    // Explicit Euler step of the ice mass, floored at 0
    #ifdef USE_AVX512
        updateMassAVX512(
            state_->accumulated_mass.data(),
            state_->ice_thickness.data(),
            state_->net_flux.data(),
            dt,
            num_faces_
        );
    #elif defined(USE_AVX2)
        updateMassAVX2(
            state_->accumulated_mass.data(),
            state_->ice_thickness.data(),
            state_->net_flux.data(),
            dt,
            num_faces_
        );
    #else
        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            double new_mass = state_->accumulated_mass[i] + state_->net_flux[i] * dt;
            state_->accumulated_mass[i] = std::max(0.0, new_mass);
            state_->ice_thickness[i] = state_->accumulated_mass[i] / constants::ICE_DENSITY;
        }
    #endif

    // Global rates for the budget [kg s^-1]
    double total_emission = 0.0;
    double total_deposition = 0.0;
    double total_escape = 0.0;

    #pragma omp parallel for reduction(+:total_emission,total_deposition,total_escape)
    for (size_t i = 0; i < num_faces_; ++i) {
        total_emission += emission_vec[i];
        total_deposition += deposition_vec[i];
        total_escape += state_->escape_flux[i] * face_areas_[i];
    }
    
    total_mass_sublimated_ += total_emission * dt;
    total_mass_deposited_ += total_deposition * dt;
    total_mass_escaped_ += total_escape * dt;
    
    // Budget check: emission = deposition + escape. Escape here is the
    // per-face escape flux (calculateEscapeFraction). The transport removes its
    // own escape share, so the two agree only where both are negligible.
    double balance_error = std::abs(total_emission - total_deposition - total_escape) / 
                          std::max(total_emission, 1e-20);
    
    if (balance_error > 1e-3) {
        std::cout << "WARNING: Mass balance error = " << balance_error << std::endl;
    }
}

void ExosphereModel::evolveMultipleSteps(double dt, int n_steps) {
    for (int step = 0; step < n_steps; ++step) {
        evolveTimeStep(dt);
        
        if (step % 10 == 0) {
            std::cout << "Step " << step << "/" << n_steps << " completed" << std::endl;
        }
    }
}

void ExosphereModel::solveSteadyState(int max_iterations, double tolerance) {
    std::cout << "Solving for steady-state exosphere..." << std::endl;
    
    updateTransportMatrix();
    
    // f <- M^T f, starting from the emission flux. No source is added.
    Eigen::VectorXd flux_current(num_faces_);
    Eigen::VectorXd flux_next(num_faces_);
    
    for (size_t i = 0; i < num_faces_; ++i) {
        flux_current(i) = state_->emission_flux[i];
    }
    
    double error = 1.0;
    int iteration = 0;
    
    while (iteration < max_iterations && error > tolerance) {
        flux_next = transport_matrix_.transpose() * flux_current;
        error = (flux_next - flux_current).norm() / flux_current.norm();
        flux_current = flux_next;
        iteration++;
        
        if (iteration % 100 == 0) {
            std::cout << "  Iteration " << iteration << ", error = " << error << std::endl;
        }
    }
    
    for (size_t i = 0; i < num_faces_; ++i) {
        state_->net_flux[i] = flux_current(i) - state_->emission_flux[i];
    }
    
    std::cout << "Steady state " << (error <= tolerance ? "converged" : "did not converge")
              << " after " << iteration << " iterations (error = " << error << ")" << std::endl;
}

void ExosphereModel::solveMatrixEquation(double dt) {
    updateTransportMatrix();
    
    // Solves (I - dt M^T) m_new = m + dt E A, with M stored target row,
    // source column
    
    size_t n = num_faces_;
    
    Eigen::SparseMatrix<double> I(n, n);
    I.setIdentity();
    
    Eigen::SparseMatrix<double> dtFT = dt * transport_matrix_.transpose();
    
    Eigen::SparseMatrix<double> A = I - dtFT;
    
    Eigen::VectorXd b(n);
    for (size_t i = 0; i < n; ++i) {
        b(i) = state_->accumulated_mass[i] + dt * state_->emission_flux[i] * face_areas_[i];
    }
    
    Eigen::BiCGSTAB<Eigen::SparseMatrix<double>> solver;
    solver.setMaxIterations(max_iterations_);
    solver.setTolerance(convergence_threshold_);
    solver.compute(A);
    
    if (solver.info() != Eigen::Success) {
        std::cerr << "Matrix decomposition failed!" << std::endl;
        return;
    }
    
    Eigen::VectorXd m_new = solver.solve(b);
    
    if (solver.info() != Eigen::Success) {
        std::cerr << "Matrix solve failed! Iterations: " << solver.iterations() 
                  << ", Error: " << solver.error() << std::endl;
        return;
    }
    
    for (size_t i = 0; i < n; ++i) {
        state_->net_flux[i] = (m_new(i) - state_->accumulated_mass[i]) / dt / face_areas_[i];
        state_->accumulated_mass[i] = m_new(i);
        state_->ice_thickness[i] = state_->accumulated_mass[i] / constants::ICE_DENSITY;
    }
    
    std::cout << "Matrix equation solved in " << solver.iterations() << " iterations" << std::endl;
}

void ExosphereModel::solveImplicitEuler(double dt) {
    solveMatrixEquation(dt);
}

void ExosphereModel::calculateMassBalance() {
    double total_emission = 0.0;
    double total_deposition = 0.0;
    double total_escape = 0.0;
    double total_accumulated = 0.0;
    
    #pragma omp parallel for reduction(+:total_emission,total_deposition,total_escape,total_accumulated)
    for (size_t i = 0; i < num_faces_; ++i) {
        total_emission += state_->emission_flux[i] * face_areas_[i];
        total_deposition += state_->deposition_flux[i] * face_areas_[i];
        total_escape += state_->escape_flux[i] * face_areas_[i];
        total_accumulated += state_->accumulated_mass[i] * face_areas_[i];
    }
    
    std::cout << "\nMass Balance Summary:" << std::endl;
    std::cout << "  Current emission rate: " << total_emission << " kg/s" << std::endl;
    std::cout << "  Current deposition rate: " << total_deposition << " kg/s" << std::endl;
    std::cout << "  Current escape rate: " << total_escape << " kg/s" << std::endl;
    std::cout << "  Total accumulated mass: " << total_accumulated << " kg" << std::endl;
    std::cout << "  Balance error: " << std::abs(total_emission - total_deposition - total_escape) 
              << " kg/s" << std::endl;
}

void ExosphereModel::calculateLatitudinalDistribution(std::vector<double>& lat_bins,
                                                     std::vector<double>& mass_bins,
                                                     int n_bins) {
    lat_bins.resize(n_bins);
    mass_bins.resize(n_bins, 0.0);
    
    double lat_min = -90.0;
    double lat_max = 90.0;
    double dlat = (lat_max - lat_min) / n_bins;
    
    for (int i = 0; i < n_bins; ++i) {
        lat_bins[i] = lat_min + (i + 0.5) * dlat;
    }
    
    for (size_t i = 0; i < num_faces_; ++i) {
        int bin = static_cast<int>((face_latitudes_[i] - lat_min) / dlat);
        bin = std::max(0, std::min(n_bins - 1, bin));
        mass_bins[bin] += state_->accumulated_mass[i] * face_areas_[i];
    }
}

void ExosphereModel::exportState(const std::string& filename) const {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filename << std::endl;
        return;
    }
    
    file << std::setprecision(12);
    file << "# Europa Exosphere State\n";
    file << "# Face_ID, Lat(deg), Lon(deg), Vapor_Pressure(Pa), Vapor_Density(kg/m3), ";
    file << "Thermal_Velocity(m/s), Emission_Flux(kg/m2/s), Deposition_Flux(kg/m2/s), ";
    file << "Net_Flux(kg/m2/s), Accumulated_Mass(kg/m2), Ice_Thickness(m), Escape_Flux(kg/m2/s)\n";
    
    for (size_t i = 0; i < num_faces_; ++i) {
        file << i << ", "
             << face_latitudes_[i] << ", "
             << face_longitudes_[i] << ", "
             << state_->vapor_pressure[i] << ", "
             << state_->vapor_density[i] << ", "
             << state_->thermal_velocity[i] << ", "
             << state_->emission_flux[i] << ", "
             << state_->deposition_flux[i] << ", "
             << state_->net_flux[i] << ", "
             << state_->accumulated_mass[i] << ", "
             << state_->ice_thickness[i] << ", "
             << state_->escape_flux[i] << "\n";
    }
    
    file.close();
    std::cout << "Exosphere state exported to: " << filename << std::endl;
}

void ExosphereModel::exportTransportMatrix(const std::string& filename) const {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filename << std::endl;
        return;
    }
    
    file << "# Transport Matrix (sparse format)\n";
    file << "# Row(to), Col(from), Value\n";
    
    int count = 0;
    for (int k = 0; k < transport_matrix_.outerSize(); ++k) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(transport_matrix_, k); it; ++it) {
            if (it.value() > 1e-12) {
                file << it.row() << ", " << it.col() << ", " 
                     << std::scientific << std::setprecision(6) << it.value() << "\n";
                count++;
            }
        }
    }
    
    file.close();
    std::cout << "Transport matrix exported (" << count << " non-zeros) to: " << filename << std::endl;
}

void ExosphereModel::exportStatistics(const std::string& filename) const {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filename << std::endl;
        return;
    }
    
    file << "# Europa Exosphere Simulation Statistics\n";
    file << "# Generated at simulation completion\n\n";
    
    file << "Global Statistics:\n";
    file << "  Total mass sublimated: " << total_mass_sublimated_ << " kg\n";
    file << "  Total mass deposited: " << total_mass_deposited_ << " kg\n";
    file << "  Total mass escaped: " << total_mass_escaped_ << " kg\n";
    file << "  Net mass change: " << (total_mass_deposited_ - total_mass_sublimated_) << " kg\n";
    file << "  Escape fraction: " << (total_mass_escaped_ / std::max(total_mass_sublimated_, 1e-20)) << "\n\n";
    
    // Ice mass in three latitude zones (|lat| > 60, 30-60, < 30 deg) and the thickest face
    double polar_mass = 0.0, equatorial_mass = 0.0, mid_lat_mass = 0.0;
    double max_thickness = 0.0;
    size_t max_thickness_face = 0;
    
    for (size_t i = 0; i < num_faces_; ++i) {
        double lat = face_latitudes_[i];
        double mass = state_->accumulated_mass[i] * face_areas_[i];
        
        if (std::abs(lat) > 60.0) {
            polar_mass += mass;
        } else if (std::abs(lat) < 30.0) {
            equatorial_mass += mass;
        } else {
            mid_lat_mass += mass;
        }
        
        if (state_->ice_thickness[i] > max_thickness) {
            max_thickness = state_->ice_thickness[i];
            max_thickness_face = i;
        }
    }
    
    file << "Regional Distribution:\n";
    file << "  Polar mass (|lat| > 60°): " << polar_mass << " kg\n";
    file << "  Mid-latitude mass (30° < |lat| < 60°): " << mid_lat_mass << " kg\n";
    file << "  Equatorial mass (|lat| < 30°): " << equatorial_mass << " kg\n";
    file << "  Polar/Equatorial ratio: " << (polar_mass / std::max(equatorial_mass, 1e-20)) << "\n\n";
    
    file << "Ice Thickness:\n";
    file << "  Maximum thickness: " << max_thickness << " m\n";
    file << "  Location: face " << max_thickness_face 
         << " (lat=" << face_latitudes_[max_thickness_face] 
         << "°, lon=" << face_longitudes_[max_thickness_face] << "°)\n";
    
    file.close();
    std::cout << "Statistics exported to: " << filename << std::endl;
}

namespace {
    /**
     * @brief Integral of the kernel over the sphere divided by pi, by 32-point Gauss-Legendre.
     *
     * Returns pi R^2 sum_k w_k P(R t_k) sin(t_k), with the nodes mapped from
     * [-1, 1] to t in [0, pi] and P as in transportProbabilityDensity. The area
     * integral of P is 2 pi R^2 (pi/2) sum_k w_k P sin(t_k) = pi^2 R^2 sum, so the
     * value is that integral divided by pi. Nodes with xi > 60 are skipped. Not
     * called in the tree.
     *
     * @param T  Launch temperature [K]
     * @return The sum above, or 1 for T <= 0 or a zero sum.
     */
    inline double radialKernelNorm(double T) {
        if (T <= 0.0) return 1.0;
        constexpr int N = 32;
        static const double x[N] = {
            -0.9972638618,-0.9856115115,-0.9647622556,-0.9349060759,-0.8963211558,-0.8493676137,
            -0.7944837959,-0.7321821187,-0.6630442669,-0.5877157572,-0.5068999089,-0.4213512761,
            -0.3318686023,-0.2392873623,-0.1444719616,-0.0483076657, 0.0483076657, 0.1444719616,
             0.2392873623, 0.3318686023, 0.4213512761, 0.5068999089, 0.5877157572, 0.6630442669,
             0.7321821187, 0.7944837959, 0.8493676137, 0.8963211558, 0.9349060759, 0.9647622556,
             0.9856115115, 0.9972638618
        };
        static const double w[N] = {
            0.0070186100,0.0162743947,0.0253920653,0.0342738629,0.0428358980,0.0509980593,
            0.0586840935,0.0658222228,0.0723457941,0.0781938958,0.0833119242,0.0876520930,
            0.0911738787,0.0938443991,0.0956387201,0.0965400885,0.0965400885,0.0956387201,
            0.0938443991,0.0911738787,0.0876520930,0.0833119242,0.0781938958,0.0723457941,
            0.0658222228,0.0586840935,0.0509980593,0.0428358980,0.0342738629,0.0253920653,
            0.0162743947,0.0070186100
        };
        const double R = constants::EUROPA_RADIUS;
        double sigma2 = constants::BOLTZMANN_K * T / constants::WATER_MOLECULAR_MASS;
        if (sigma2 <= 0.0) return 1.0;
        double norm = 0.0;
        for (int k=0;k<N;++k) {
            double t = 0.5*(x[k]+1.0)*M_PI;      // [-1, 1] -> [0, pi]
            double d = R * t;
            double xi = constants::EUROPA_GRAVITY * d / (2.0 * sigma2);
            if (xi > 60.0) continue;
            double pref = constants::EUROPA_GRAVITY * constants::EUROPA_GRAVITY * d /
                          (4.0 * sigma2 * sigma2);
            double K = pref * besselK0(xi);
            if (K <= 0.0) continue;
            norm += w[k] * K * std::sin(t); // sin(t) of the area element
        }
        // pi R^2, where the area element and the Jacobian pi/2 would give pi^2 R^2
        norm *= M_PI * constants::EUROPA_RADIUS * constants::EUROPA_RADIUS;
        return (norm > 0.0) ? norm : 1.0;
    }
}

Eigen::SparseMatrix<double> BallisticTransport::buildTransportMatrix(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<double>& face_areas,
    const std::vector<double>& temperatures,
    double threshold) const
{
    size_t n = face_centers.size();
    const double R = constants::EUROPA_RADIUS;

    // Unit vectors of the face centers
    std::vector<std::array<double,3>> unit(n);
    for (size_t i=0;i<n;++i){
        double invr = 1.0 / std::sqrt(face_centers[i][0]*face_centers[i][0]+
                                      face_centers[i][1]*face_centers[i][1]+
                                      face_centers[i][2]*face_centers[i][2]);
        unit[i] = {face_centers[i][0]*invr, face_centers[i][1]*invr, face_centers[i][2]*invr};
    }

    // Mean angular radius sqrt(A/pi)/R of the faces [rad]
    double mean_theta = 0.0;
    for (double A : face_areas) mean_theta += std::sqrt(std::max(A,0.0)/M_PI)/R;
    mean_theta /= std::max<size_t>(1, face_areas.size());

    // Shell width = EXO_SHELL_WIDTH_FACTOR (0.1-10, default 2.5) mean angular radii
    double shell_factor = 2.5;
    if (const char* envp = std::getenv("EXO_SHELL_WIDTH_FACTOR")) {
        double v = std::atof(envp);
        if (v > 0.1 && v < 10.0) shell_factor = v;
    }
    const double dtheta_base = std::max(1e-6, shell_factor * mean_theta);
    const int max_shells = static_cast<int>(std::ceil(M_PI / dtheta_base)) + 2;

    bool disable_ring_corr = false;
    if (const char* envp = std::getenv("EXO_DISABLE_RING_CORR")) disable_ring_corr = (std::atoi(envp)!=0);

    auto p_density = [&](double d,double T){
        if (d<=0.0||T<=0.0) return 0.0;
        double sigma2 = constants::BOLTZMANN_K*T/constants::WATER_MOLECULAR_MASS;
        double xi = constants::EUROPA_GRAVITY*d/(2.0*sigma2);
        if (xi > 50.0) return 0.0;
        double sigma4 = sigma2*sigma2;
        return (constants::EUROPA_GRAVITY*constants::EUROPA_GRAVITY*d/(4.0*sigma4))*besselK0(xi);
    };

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(n*64);

    #pragma omp parallel
    {
        std::vector<Eigen::Triplet<double>> local;
        local.reserve(8192);

        std::vector<double> shell_disc_area(max_shells);
        std::vector<double> shell_cont_area(max_shells);
        std::vector<std::vector<std::pair<int,double>>> shell_entries(max_shells);

        #pragma omp for schedule(dynamic)
        for (size_t i=0;i<n;++i){
            double T_i = temperatures[i];
            if (T_i <= 0.0){
                local.emplace_back((int)i,(int)i,1.0);
                continue;
            }

            // f_esc = e^-lambda (1 + lambda) / (2 lambda), with lambda = (v_esc / v0)^2 and
            // v0 = sqrt(2 k T / m), set to 0 for lambda >= 25 (T below about 178 K on
            // Europa). This differs from calculateEscapeFraction().
            double vth = std::sqrt(2.0 * constants::BOLTZMANN_K * T_i / constants::WATER_MOLECULAR_MASS);
            double ratio = constants::EUROPA_ESCAPE_VELOCITY / vth;
            double escape_frac = 0.0;
            if (ratio < 5.0) {
                escape_frac = std::exp(-ratio*ratio)*(1.0+ratio*ratio)/(2.0*ratio*ratio);
            }

            // Self weight: P integrated over a spherical cap of the face's area,
            // angular radius sqrt(A/(pi R^2)) capped at 0.25 rad, by 6-point
            // Gauss-Legendre with the area element 2 pi R^2 sin(t) dt
            auto selfCap = [&](double T, double A){
                if (T<=0.0||A<=0.0) return 0.0;
                const int N=6;
                static const double xG[6]={-0.9324695142031520,-0.6612093864662645,-0.2386191860831969,
                                            0.2386191860831969, 0.6612093864662645, 0.9324695142031520};
                static const double wG[6]={0.1713244923791704,0.3607615730481386,0.4679139345726910,
                                            0.4679139345726910,0.3607615730481386,0.1713244923791704};
                double theta_cap = std::sqrt(std::max(A,0.0)/(M_PI*R*R));
                theta_cap = std::min(theta_cap,0.25);
                double a=0,b=theta_cap;
                double integ=0;
                for(int k=0;k<N;++k){
                    double t=0.5*((b-a)*xG[k]+(b+a));
                    double d=R*t;
                    double pd=p_density(d,T);
                    double jac=0.5*(b-a);
                    integ += wG[k]*pd*(2.0*M_PI*R*R*std::sin(t))*jac;
                }
                return integ;
            };
            double self_mass = selfCap(T_i, face_areas[i]);

            std::fill(shell_disc_area.begin(), shell_disc_area.end(), 0.0);
            for (int s=0;s<max_shells;++s) shell_entries[s].clear();
            int used_shells = 0;

            const auto& ui = unit[i];

            // Bin every other face by angle. The last shell takes everything beyond max_shells.
            for (size_t j=0;j<n;++j){
                if (j==i) continue;
                const auto& uj = unit[j];
                double dotp = ui[0]*uj[0]+ui[1]*uj[1]+ui[2]*uj[2];
                dotp = std::max(-1.0,std::min(1.0,dotp));
                double theta = std::acos(dotp);
                int s = (int)std::floor(theta / dtheta_base);
                if (s >= max_shells) s = max_shells - 1;
                shell_disc_area[s] += face_areas[j];
                shell_entries[s].emplace_back((int)j, R * theta);
                if (s+1 > used_shells) used_shells = s+1;
            }

            for (int s=0;s<used_shells;++s){
                double theta_inner = s * dtheta_base;
                double theta_outer = (s+1)*dtheta_base;
                if (theta_outer > M_PI) theta_outer = M_PI;
                shell_cont_area[s] =
                    2.0 * M_PI * R * R * (std::cos(theta_inner) - std::cos(theta_outer));
            }

            double sum_off_raw = 0.0;
            std::vector<std::pair<int,double>> buf;
            buf.reserve(used_shells * 8);

            for (int s=0;s<used_shells;++s){
                if (shell_entries[s].empty()) continue;
                double correction = 1.0;
                if (!disable_ring_corr && shell_disc_area[s] > 0.0 && shell_cont_area[s] > 0.0) {
                    correction = shell_cont_area[s] / shell_disc_area[s];
                }
                for (auto& rec : shell_entries[s]) {
                    int jidx = rec.first;
                    double d = rec.second;
                    double pd = p_density(d, T_i);
                    if (pd <= 0.0) continue;
                    double w_raw = pd * face_areas[jidx] * correction;
                    if (w_raw < threshold) continue;
                    buf.emplace_back(jidx, w_raw);
                    sum_off_raw += w_raw;
                }
            }

            double total_raw = self_mass + sum_off_raw;
            double target = 1.0 - escape_frac;
            if (total_raw <= 0.0){
                local.emplace_back((int)i,(int)i,target);
                continue;
            }
            double scale = target / total_raw;
            local.emplace_back((int)i,(int)i,self_mass*scale);
            for (auto& pr : buf){
                local.emplace_back(pr.first,(int)i, pr.second*scale);
            }
        }

        #pragma omp critical
        {
            triplets.insert(triplets.end(), local.begin(), local.end());
        }
    }

    Eigen::SparseMatrix<double> M(n,n);
    M.setFromTriplets(triplets.begin(), triplets.end());
    M.makeCompressed();
    verifyMassConservation(M);
    return M;
}

Eigen::SparseMatrix<double> BallisticTransport::buildTransportMatrixCached(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<double>& face_areas,
    const std::vector<double>& temperatures,
    double threshold) const
{
    size_t n = face_centers.size();
    const double R = body_radius_;

    auto build_start = std::chrono::high_resolution_clock::now();

    // Pairwise cosines and angles, built once per face count
    if (!optimized_cache_built_ || !optimized_cache_.isValid() ||
        optimized_cache_.numFaces() != n) {
        std::cout << "Building optimized distance cache..." << std::endl;
        optimized_cache_.build(face_centers);
        optimized_cache_built_ = true;
    }

    // Mean angular radius sqrt(A/pi)/R of the faces [rad]
    double mean_theta = 0.0;
    for (double A : face_areas) mean_theta += std::sqrt(std::max(A, 0.0) / M_PI) / R;
    mean_theta /= std::max<size_t>(1, face_areas.size());

    // Shell width = EXO_SHELL_WIDTH_FACTOR (0.1-10, default 2.5) mean angular radii
    double shell_factor = 2.5;
    if (const char* envp = std::getenv("EXO_SHELL_WIDTH_FACTOR")) {
        double v = std::atof(envp);
        if (v > 0.1 && v < 10.0) shell_factor = v;
    }
    const double dtheta_base = std::max(1e-6, shell_factor * mean_theta);
    const int max_shells = static_cast<int>(std::ceil(M_PI / dtheta_base)) + 2;

    bool disable_ring_corr = false;
    if (const char* envp = std::getenv("EXO_DISABLE_RING_CORR")) {
        disable_ring_corr = (std::atoi(envp) != 0);
    }

    // P(d) of transportProbabilityDensity, 0 above xi = 50
    auto p_density = [&](double d, double T) {
        if (d <= 0.0 || T <= 0.0) return 0.0;
        double sigma2 = constants::BOLTZMANN_K * T / constants::WATER_MOLECULAR_MASS;
        double xi = constants::EUROPA_GRAVITY * d / (2.0 * sigma2);
        if (xi > 50.0) return 0.0;
        double sigma4 = sigma2 * sigma2;
        return (constants::EUROPA_GRAVITY * constants::EUROPA_GRAVITY * d / (4.0 * sigma4)) * besselK0(xi);
    };

    // Self weight: P over a spherical cap of the face's area (6-point Gauss-Legendre)
    auto selfCap = [&](double T, double A) {
        if (T <= 0.0 || A <= 0.0) return 0.0;
        constexpr int NG = 6;
        static const double xG[NG] = {-0.9324695142031520, -0.6612093864662645, -0.2386191860831969,
                                       0.2386191860831969,  0.6612093864662645,  0.9324695142031520};
        static const double wG[NG] = {0.1713244923791704, 0.3607615730481386, 0.4679139345726910,
                                      0.4679139345726910, 0.3607615730481386, 0.1713244923791704};
        double theta_cap = std::sqrt(std::max(A, 0.0) / (M_PI * R * R));
        theta_cap = std::min(theta_cap, 0.25);
        double a = 0, b = theta_cap;
        double integ = 0;
        for (int k = 0; k < NG; ++k) {
            double t = 0.5 * ((b - a) * xG[k] + (b + a));
            double d = R * t;
            double pd = p_density(d, T);
            double jac = 0.5 * (b - a);
            integ += wG[k] * pd * (2.0 * M_PI * R * R * std::sin(t)) * jac;
        }
        return integ;
    };

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(n * 64);

    // Pairs with xi = g d / (2 sigma^2) > xi_cutoff are dropped, so a source at T
    // reaches theta_max = 2 sigma^2 xi_cutoff / (g R), sigma^2 = k T / m. At
    // xi = 15, K0 is 2.3e-7 of K0(1), and the weight beyond it is 1.6e-5 of the total.
    double xi_cutoff = 15.0;
    if (const char* envp = std::getenv("EXO_XI_CUTOFF")) {
        double v = std::atof(envp);
        if (v > 1.0 && v < 100.0) xi_cutoff = v;
    }

    // Cutoff angles at the coldest and hottest faces, for the log line
    double T_min = *std::min_element(temperatures.begin(), temperatures.end());
    double T_max = *std::max_element(temperatures.begin(), temperatures.end());
    T_min = std::max(T_min, 10.0);  // [K]
    T_max = std::max(T_max, 10.0);

    auto compute_theta_cutoff = [&](double T) {
        double sigma2 = constants::BOLTZMANN_K * T / constants::WATER_MOLECULAR_MASS;
        return 2.0 * sigma2 * xi_cutoff / (constants::EUROPA_GRAVITY * R);
    };

    double theta_cutoff_min = compute_theta_cutoff(T_min);
    double theta_cutoff_max = compute_theta_cutoff(T_max);

    double cos_cutoff_min = std::cos(theta_cutoff_min);
    double cos_cutoff_max = std::cos(theta_cutoff_max);

    bool use_cutoff = true;
    if (const char* envp = std::getenv("EXO_NO_CUTOFF")) {
        use_cutoff = (std::atoi(envp) == 0);
    }

    std::cout << "Kernel cutoff: xi_max=" << xi_cutoff
              << ", theta_max=[" << (theta_cutoff_min * 180.0 / M_PI) << ", "
              << (theta_cutoff_max * 180.0 / M_PI) << "] deg"
              << ", T=[" << T_min << ", " << T_max << "] K"
              << ", cutoff " << (use_cutoff ? "ENABLED" : "DISABLED") << std::endl;

    size_t total_acos_avoided = 0;
    size_t total_pairs = 0;
    size_t total_pairs_skipped = 0;

    #pragma omp parallel reduction(+:total_acos_avoided,total_pairs,total_pairs_skipped)
    {
        std::vector<Eigen::Triplet<double>> local;
        local.reserve(8192);

        std::vector<double> shell_disc_area(max_shells);
        std::vector<double> shell_cont_area(max_shells);
        std::vector<std::vector<std::pair<int, double>>> shell_entries(max_shells);

        #pragma omp for schedule(dynamic)
        for (size_t i = 0; i < n; ++i) {
            double T_i = temperatures[i];
            if (T_i <= 0.0) {
                local.emplace_back((int)i, (int)i, 1.0);
                continue;
            }

            // f_esc as in buildTransportMatrix, 0 for lambda >= 25
            double vth = std::sqrt(2.0 * constants::BOLTZMANN_K * T_i / constants::WATER_MOLECULAR_MASS);
            double ratio = constants::EUROPA_ESCAPE_VELOCITY / vth;
            double escape_frac = 0.0;
            if (ratio < 5.0) {
                escape_frac = std::exp(-ratio * ratio) * (1.0 + ratio * ratio) / (2.0 * ratio * ratio);
            }

            double self_mass = selfCap(T_i, face_areas[i]);

            // Per-source cutoff. cos is decreasing on [0, pi], so theta <= theta_cutoff
            // where cos(theta) >= cos(theta_cutoff).
            double theta_cutoff_i = compute_theta_cutoff(T_i);
            float cos_cutoff_i = static_cast<float>(std::cos(theta_cutoff_i));

            std::fill(shell_disc_area.begin(), shell_disc_area.end(), 0.0);
            for (int s = 0; s < max_shells; ++s) shell_entries[s].clear();
            int used_shells = 0;

            for (size_t j = 0; j < n; ++j) {
                if (j == i) continue;
                total_pairs++;

                double theta;
                if (use_cutoff) {
                    float cos_theta_ij = optimized_cache_.getCosTheta(i, j);
                    if (cos_theta_ij < cos_cutoff_i) {
                        total_pairs_skipped++;
                        continue;
                    }
                    theta = optimized_cache_.getThetaCached(i, j);
                } else {
                    theta = optimized_cache_.getThetaCached(i, j);
                }
                total_acos_avoided++;

                int s = static_cast<int>(std::floor(theta / dtheta_base));
                if (s >= max_shells) s = max_shells - 1;
                shell_disc_area[s] += face_areas[j];
                shell_entries[s].emplace_back(static_cast<int>(j), R * theta);
                if (s + 1 > used_shells) used_shells = s + 1;
            }

            // Area of each shell on the sphere, 2 pi R^2 (cos theta_in - cos theta_out)
            for (int s = 0; s < used_shells; ++s) {
                double theta_inner = s * dtheta_base;
                double theta_outer = (s + 1) * dtheta_base;
                if (theta_outer > M_PI) theta_outer = M_PI;
                shell_cont_area[s] =
                    2.0 * M_PI * R * R * (std::cos(theta_inner) - std::cos(theta_outer));
            }

            double sum_off_raw = 0.0;
            std::vector<std::pair<int, double>> buf;
            buf.reserve(used_shells * 8);

            for (int s = 0; s < used_shells; ++s) {
                if (shell_entries[s].empty()) continue;
                double correction = 1.0;
                if (!disable_ring_corr && shell_disc_area[s] > 0.0 && shell_cont_area[s] > 0.0) {
                    correction = shell_cont_area[s] / shell_disc_area[s];
                }
                for (auto& rec : shell_entries[s]) {
                    int jidx = rec.first;
                    double d = rec.second;
                    double pd = p_density(d, T_i);
                    if (pd <= 0.0) continue;
                    double w_raw = pd * face_areas[jidx] * correction;
                    if (w_raw < threshold) continue;
                    buf.emplace_back(jidx, w_raw);
                    sum_off_raw += w_raw;
                }
            }

            double total_raw = self_mass + sum_off_raw;
            double target = 1.0 - escape_frac;
            if (total_raw <= 0.0) {
                local.emplace_back((int)i, (int)i, target);
                continue;
            }
            double scale = target / total_raw;
            local.emplace_back((int)i, (int)i, self_mass * scale);
            for (auto& pr : buf) {
                local.emplace_back(pr.first, (int)i, pr.second * scale);
            }
        }

        #pragma omp critical
        {
            triplets.insert(triplets.end(), local.begin(), local.end());
        }
    }

    Eigen::SparseMatrix<double> M(n, n);
    M.setFromTriplets(triplets.begin(), triplets.end());
    M.makeCompressed();

    auto build_end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);

    double skip_ratio = (total_pairs > 0) ?
        (100.0 * static_cast<double>(total_pairs_skipped) / static_cast<double>(total_pairs)) : 0.0;
    size_t pairs_evaluated = total_pairs - total_pairs_skipped;

    std::cout << "Transport matrix (cached) built: " << n << " faces, "
              << M.nonZeros() << " non-zeros, " << duration.count() << " ms" << std::endl;
    std::cout << "  Pair statistics: " << total_pairs << " total, "
              << pairs_evaluated << " evaluated, "
              << total_pairs_skipped << " skipped ("
              << std::fixed << std::setprecision(1) << skip_ratio << "% skip rate)" << std::endl;

    verifyMassConservation(M);
    return M;
}

Eigen::SparseMatrix<double> BallisticTransport::buildTransportMatrixIndexed(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<double>& face_areas,
    const std::vector<double>& temperatures,
    double threshold) const
{
    size_t n = face_centers.size();
    const double R = body_radius_;

    auto build_start = std::chrono::high_resolution_clock::now();

    // Pairs beyond xi_cutoff are dropped (see buildTransportMatrixCached)
    double xi_cutoff = 15.0;
    if (const char* envp = std::getenv("EXO_XI_CUTOFF")) {
        double v = std::atof(envp);
        if (v > 1.0 && v < 100.0) xi_cutoff = v;
    }

    // Cutoff angle of the hottest face, the spatial index query radius
    double T_max = *std::max_element(temperatures.begin(), temperatures.end());
    T_max = std::max(T_max, 10.0);
    double sigma2_max = constants::BOLTZMANN_K * T_max / constants::WATER_MOLECULAR_MASS;
    double theta_max_global = 2.0 * sigma2_max * xi_cutoff / (constants::EUROPA_GRAVITY * R);
    theta_max_global = std::min(theta_max_global, M_PI);

    // Spatial index, built once per face count with 10% margin on the radius
    if (!spatial_index_built_ || spatial_index_.numFaces() != n) {
        std::cout << "Building spatial index (max query radius: "
                  << (theta_max_global * 180.0 / M_PI) << " deg)..." << std::endl;

        // Cells of a third of the query radius, between 2 and 10 deg
        double cell_size_deg = std::min(10.0, theta_max_global * 180.0 / M_PI / 3.0);
        cell_size_deg = std::max(2.0, cell_size_deg);

        spatial_index_.build(face_centers, cell_size_deg, theta_max_global * 1.1);
        spatial_index_query_radius_ = theta_max_global * 1.1;
        spatial_index_built_ = true;
        spatial_index_.printStatistics();
    }

    // Mean angular radius sqrt(A/pi)/R of the faces [rad]
    double mean_theta = 0.0;
    for (double A : face_areas) mean_theta += std::sqrt(std::max(A, 0.0) / M_PI) / R;
    mean_theta /= std::max<size_t>(1, face_areas.size());

    // Shell width = EXO_SHELL_WIDTH_FACTOR (0.1-10, default 2.5) mean angular radii
    double shell_factor = 2.5;
    if (const char* envp = std::getenv("EXO_SHELL_WIDTH_FACTOR")) {
        double v = std::atof(envp);
        if (v > 0.1 && v < 10.0) shell_factor = v;
    }
    const double dtheta_base = std::max(1e-6, shell_factor * mean_theta);
    const int max_shells = static_cast<int>(std::ceil(theta_max_global / dtheta_base)) + 2;

    bool disable_ring_corr = false;
    if (const char* envp = std::getenv("EXO_DISABLE_RING_CORR")) {
        disable_ring_corr = (std::atoi(envp) != 0);
    }

    // P(d) of transportProbabilityDensity, 0 above xi = 50
    auto p_density = [&](double d, double T) {
        if (d <= 0.0 || T <= 0.0) return 0.0;
        double sigma2 = constants::BOLTZMANN_K * T / constants::WATER_MOLECULAR_MASS;
        double xi = constants::EUROPA_GRAVITY * d / (2.0 * sigma2);
        if (xi > 50.0) return 0.0;
        double sigma4 = sigma2 * sigma2;
        return (constants::EUROPA_GRAVITY * constants::EUROPA_GRAVITY * d / (4.0 * sigma4)) * besselK0(xi);
    };

    // theta_cutoff(T) = 2 sigma^2 xi_cutoff / (g R)
    auto compute_theta_cutoff = [&](double T) {
        double sigma2 = constants::BOLTZMANN_K * T / constants::WATER_MOLECULAR_MASS;
        return 2.0 * sigma2 * xi_cutoff / (constants::EUROPA_GRAVITY * R);
    };

    // Self weight: P over a spherical cap of the face's area (6-point Gauss-Legendre)
    auto selfCap = [&](double T, double A) {
        if (T <= 0.0 || A <= 0.0) return 0.0;
        constexpr int NG = 6;
        static const double xG[NG] = {-0.9324695142031520, -0.6612093864662645, -0.2386191860831969,
                                       0.2386191860831969,  0.6612093864662645,  0.9324695142031520};
        static const double wG[NG] = {0.1713244923791704, 0.3607615730481386, 0.4679139345726910,
                                      0.4679139345726910, 0.3607615730481386, 0.1713244923791704};
        double theta_cap = std::sqrt(std::max(A, 0.0) / (M_PI * R * R));
        theta_cap = std::min(theta_cap, 0.25);
        double a = 0, b = theta_cap;
        double integ = 0;
        for (int k = 0; k < NG; ++k) {
            double t = 0.5 * ((b - a) * xG[k] + (b + a));
            double d = R * t;
            double pd = p_density(d, T);
            double jac = 0.5 * (b - a);
            integ += wG[k] * pd * (2.0 * M_PI * R * R * std::sin(t)) * jac;
        }
        return integ;
    };

    std::cout << "Indexed matrix build: xi_cutoff=" << xi_cutoff
              << ", theta_max=" << (theta_max_global * 180.0 / M_PI) << " deg" << std::endl;

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(n * 64);

    size_t total_queries = 0;
    size_t total_neighbors_found = 0;
    size_t total_pairs_evaluated = 0;

    #pragma omp parallel reduction(+:total_queries,total_neighbors_found,total_pairs_evaluated)
    {
        std::vector<Eigen::Triplet<double>> local;
        local.reserve(8192);

        std::vector<std::pair<size_t, float>> neighbors;
        neighbors.reserve(1024);

        std::vector<double> shell_disc_area(max_shells);
        std::vector<double> shell_cont_area(max_shells);
        std::vector<std::vector<std::pair<int, double>>> shell_entries(max_shells);

        #pragma omp for schedule(dynamic)
        for (size_t i = 0; i < n; ++i) {
            double T_i = temperatures[i];
            if (T_i <= 0.0) {
                local.emplace_back((int)i, (int)i, 1.0);
                continue;
            }

            double theta_cutoff_i = compute_theta_cutoff(T_i);
            theta_cutoff_i = std::min(theta_cutoff_i, M_PI);
            float cos_cutoff_i = static_cast<float>(std::cos(theta_cutoff_i));

            // f_esc as in buildTransportMatrix, 0 for lambda >= 25
            double vth = std::sqrt(2.0 * constants::BOLTZMANN_K * T_i / constants::WATER_MOLECULAR_MASS);
            double ratio = constants::EUROPA_ESCAPE_VELOCITY / vth;
            double escape_frac = 0.0;
            if (ratio < 5.0) {
                escape_frac = std::exp(-ratio * ratio) * (1.0 + ratio * ratio) / (2.0 * ratio * ratio);
            }

            double self_mass = selfCap(T_i, face_areas[i]);

            // Neighbors within the source's cutoff angle
            total_queries++;
            spatial_index_.queryNeighborsByCosTheta(i, cos_cutoff_i, neighbors);
            total_neighbors_found += neighbors.size();

            std::fill(shell_disc_area.begin(), shell_disc_area.end(), 0.0);
            for (int s = 0; s < max_shells; ++s) shell_entries[s].clear();
            int used_shells = 0;

            for (const auto& [j, cos_theta] : neighbors) {
                total_pairs_evaluated++;

                double theta = std::acos(static_cast<double>(std::max(-1.0f, std::min(1.0f, cos_theta))));

                int s = static_cast<int>(std::floor(theta / dtheta_base));
                if (s >= max_shells) s = max_shells - 1;
                shell_disc_area[s] += face_areas[j];
                shell_entries[s].emplace_back(static_cast<int>(j), R * theta);
                if (s + 1 > used_shells) used_shells = s + 1;
            }

            // Area of each shell on the sphere, 2 pi R^2 (cos theta_in - cos theta_out)
            for (int s = 0; s < used_shells; ++s) {
                double theta_inner = s * dtheta_base;
                double theta_outer = (s + 1) * dtheta_base;
                if (theta_outer > theta_cutoff_i) theta_outer = theta_cutoff_i;
                if (theta_outer > theta_inner) {
                    shell_cont_area[s] =
                        2.0 * M_PI * R * R * (std::cos(theta_inner) - std::cos(theta_outer));
                } else {
                    shell_cont_area[s] = 0.0;
                }
            }

            double sum_off_raw = 0.0;
            std::vector<std::pair<int, double>> buf;
            buf.reserve(used_shells * 8);

            for (int s = 0; s < used_shells; ++s) {
                if (shell_entries[s].empty()) continue;
                double correction = 1.0;
                if (!disable_ring_corr && shell_disc_area[s] > 0.0 && shell_cont_area[s] > 0.0) {
                    correction = shell_cont_area[s] / shell_disc_area[s];
                }
                for (auto& rec : shell_entries[s]) {
                    int jidx = rec.first;
                    double d = rec.second;
                    double pd = p_density(d, T_i);
                    if (pd <= 0.0) continue;
                    double w_raw = pd * face_areas[jidx] * correction;
                    if (w_raw < threshold) continue;
                    buf.emplace_back(jidx, w_raw);
                    sum_off_raw += w_raw;
                }
            }

            double total_raw = self_mass + sum_off_raw;
            double target = 1.0 - escape_frac;
            if (total_raw <= 0.0) {
                local.emplace_back((int)i, (int)i, target);
                continue;
            }
            double scale = target / total_raw;
            local.emplace_back((int)i, (int)i, self_mass * scale);
            for (auto& pr : buf) {
                local.emplace_back(pr.first, (int)i, pr.second * scale);
            }
        }

        #pragma omp critical
        {
            triplets.insert(triplets.end(), local.begin(), local.end());
        }
    }

    Eigen::SparseMatrix<double> M(n, n);
    M.setFromTriplets(triplets.begin(), triplets.end());
    M.makeCompressed();

    auto build_end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);

    double avg_neighbors = (total_queries > 0) ?
        static_cast<double>(total_neighbors_found) / static_cast<double>(total_queries) : 0.0;

    std::cout << "Transport matrix (indexed) built: " << n << " faces, "
              << M.nonZeros() << " non-zeros, " << duration.count() << " ms" << std::endl;
    std::cout << "  Index queries: " << total_queries
              << ", avg neighbors: " << std::fixed << std::setprecision(1) << avg_neighbors
              << ", pairs evaluated: " << total_pairs_evaluated << std::endl;

    verifyMassConservation(M);
    return M;
}

Eigen::SparseMatrix<double> BallisticTransport::buildTransportMatrixSmooth(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<double>& face_areas,
    const std::vector<double>& temperatures,
    double threshold) const
{
    size_t n = face_centers.size();
    const double R = body_radius_;

    auto build_start = std::chrono::high_resolution_clock::now();

    // Mean face area [m^2], printed in the log line only
    double total_area = 0.0;
    for (size_t i = 0; i < n; ++i) {
        total_area += face_areas[i];
    }
    double mean_area = total_area / n;

    // Pairs beyond xi_cutoff are dropped (see buildTransportMatrixCached)
    double xi_cutoff = 15.0;
    if (const char* envp = std::getenv("EXO_XI_CUTOFF")) {
        double v = std::atof(envp);
        if (v > 1.0 && v < 100.0) xi_cutoff = v;
    }

    // Cutoff angle of the hottest face, the spatial index query radius
    double T_max = *std::max_element(temperatures.begin(), temperatures.end());
    T_max = std::max(T_max, 10.0);
    double sigma2_max = constants::BOLTZMANN_K * T_max / constants::WATER_MOLECULAR_MASS;
    double theta_max_global = 2.0 * sigma2_max * xi_cutoff / (constants::EUROPA_GRAVITY * R);
    theta_max_global = std::min(theta_max_global, M_PI);

    // Spatial index, built once per face count with 10% margin on the radius
    if (!spatial_index_built_ || spatial_index_.numFaces() != n) {
        std::cout << "Building spatial index for smooth kernel (max query radius: "
                  << (theta_max_global * 180.0 / M_PI) << " deg)..." << std::endl;

        double cell_size_deg = std::min(10.0, theta_max_global * 180.0 / M_PI / 3.0);
        cell_size_deg = std::max(2.0, cell_size_deg);

        spatial_index_.build(face_centers, cell_size_deg, theta_max_global * 1.1);
        spatial_index_query_radius_ = theta_max_global * 1.1;
        spatial_index_built_ = true;
    }

    // P(d) = g^2 d / (4 sigma^4) K0(g d / (2 sigma^2)), sigma^2 = k T / m,
    // evaluated at each pair (no angular shells)
    auto p_density = [&](double d, double T) -> double {
        if (d <= 0.0 || T <= 0.0) return 0.0;
        double sigma2 = constants::BOLTZMANN_K * T / constants::WATER_MOLECULAR_MASS;
        double xi = constants::EUROPA_GRAVITY * d / (2.0 * sigma2);
        if (xi > 50.0) return 0.0;
        double sigma4 = sigma2 * sigma2;
        return (constants::EUROPA_GRAVITY * constants::EUROPA_GRAVITY * d / (4.0 * sigma4)) * besselK0(xi);
    };

    // theta_cutoff(T) = 2 sigma^2 xi_cutoff / (g R)
    auto compute_theta_cutoff = [&](double T) -> double {
        double sigma2 = constants::BOLTZMANN_K * T / constants::WATER_MOLECULAR_MASS;
        return 2.0 * sigma2 * xi_cutoff / (constants::EUROPA_GRAVITY * R);
    };

    // Self weight: P integrated over a spherical cap of the source face's own
    // area A, by 6-point Gauss-Legendre
    auto selfCap = [&](double T, double A) -> double {
        if (T <= 0.0 || A <= 0.0) return 0.0;
        constexpr int NG = 6;
        static const double xG[NG] = {-0.9324695142031520, -0.6612093864662645, -0.2386191860831969,
                                       0.2386191860831969,  0.6612093864662645,  0.9324695142031520};
        static const double wG[NG] = {0.1713244923791704, 0.3607615730481386, 0.4679139345726910,
                                      0.4679139345726910, 0.3607615730481386, 0.1713244923791704};
        // Cap of angular radius sqrt(A/(pi R^2)), the flat-disk radius, capped at 0.25 rad
        double theta_cap = std::sqrt(std::max(A, 0.0) / (M_PI * R * R));
        theta_cap = std::min(theta_cap, 0.25);
        double a = 0, b = theta_cap;
        double integ = 0;
        for (int k = 0; k < NG; ++k) {
            double t = 0.5 * ((b - a) * xG[k] + (b + a));
            double d = R * t;
            double pd = p_density(d, T);
            double jac = 0.5 * (b - a);
            // Area element on the sphere, 2 pi R^2 sin(t) dt
            integ += wG[k] * pd * (2.0 * M_PI * R * R * std::sin(t)) * jac;
        }
        return integ;
    };

    std::cout << "Smooth kernel build: xi_cutoff=" << xi_cutoff
              << ", theta_max=" << (theta_max_global * 180.0 / M_PI) << " deg"
              << ", AREA-NORMALIZED (mean=" << mean_area << " m²)" << std::endl;

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(n * 64);

    size_t total_queries = 0;
    size_t total_neighbors_found = 0;

    #pragma omp parallel reduction(+:total_queries,total_neighbors_found)
    {
        std::vector<Eigen::Triplet<double>> local;
        local.reserve(8192);

        std::vector<std::pair<size_t, float>> neighbors;
        neighbors.reserve(1024);

        std::vector<std::pair<int, double>> raw_weights;
        raw_weights.reserve(1024);

        #pragma omp for schedule(dynamic)
        for (size_t i = 0; i < n; ++i) {
            double T_i = temperatures[i];
            if (T_i <= 0.0) {
                local.emplace_back((int)i, (int)i, 1.0);
                continue;
            }

            double theta_cutoff_i = compute_theta_cutoff(T_i);
            theta_cutoff_i = std::min(theta_cutoff_i, M_PI);
            float cos_cutoff_i = static_cast<float>(std::cos(theta_cutoff_i));

            // f_esc as in buildTransportMatrix, 0 for lambda >= 25
            double vth = std::sqrt(2.0 * constants::BOLTZMANN_K * T_i / constants::WATER_MOLECULAR_MASS);
            double ratio = constants::EUROPA_ESCAPE_VELOCITY / vth;
            double escape_frac = 0.0;
            if (ratio < 5.0) {
                escape_frac = std::exp(-ratio * ratio) * (1.0 + ratio * ratio) / (2.0 * ratio * ratio);
            }

            double self_weight = selfCap(T_i, face_areas[i]);

            // Neighbors within the source's cutoff angle
            total_queries++;
            spatial_index_.queryNeighborsByCosTheta(i, cos_cutoff_i, neighbors);
            total_neighbors_found += neighbors.size();

            // Raw weight P(d_ij) A_j of each neighbor. A smaller target face gets a
            // proportionally smaller weight. The area bias this leaves in the row
            // sums is corrected after assembly.
            raw_weights.clear();
            double sum_weights = self_weight;

            for (const auto& [j, cos_theta] : neighbors) {
                double theta = std::acos(static_cast<double>(std::max(-1.0f, std::min(1.0f, cos_theta))));
                double d = R * theta;

                double pd = p_density(d, T_i);
                if (pd <= 0.0) continue;

                double w = pd * face_areas[j];
                if (w < threshold) continue;

                raw_weights.emplace_back(static_cast<int>(j), w);
                sum_weights += w;
            }

            // Column scaled to 1 - f_esc
            double target = 1.0 - escape_frac;
            if (sum_weights <= 0.0) {
                local.emplace_back((int)i, (int)i, target);
                continue;
            }

            double scale = target / sum_weights;

            local.emplace_back((int)i, (int)i, self_weight * scale);

            for (const auto& [jidx, w] : raw_weights) {
                local.emplace_back(jidx, (int)i, w * scale);
            }
        }

        #pragma omp critical
        {
            triplets.insert(triplets.end(), local.begin(), local.end());
        }
    }

    Eigen::SparseMatrix<double> M(n, n);
    M.setFromTriplets(triplets.begin(), triplets.end());
    M.makeCompressed();

    // Area bias. A uniform emission flux deposits uniformly only if
    // sum_i M_ji A_i = A_j for every j. With M_ji = P_ji A_j / norm_i the sum is
    // A_j sum_i P_ji A_i / norm_i, and the factor after A_j differs from 1 on a
    // nonuniform mesh. An area-weighted Sinkhorn iteration rescales rows toward
    // sum_i M_ji A_i = A_j and columns toward sum_j M_ji = 1 - f_esc,i.

    // Column targets 1 - f_esc
    std::vector<double> target_col_sums(n);
    for (size_t i = 0; i < n; ++i) {
        double vth = std::sqrt(2.0 * constants::BOLTZMANN_K * temperatures[i] / constants::WATER_MOLECULAR_MASS);
        double ratio = constants::EUROPA_ESCAPE_VELOCITY / vth;
        double escape_frac = 0.0;
        if (temperatures[i] > 0 && ratio < 5.0) {
            escape_frac = std::exp(-ratio * ratio) * (1.0 + ratio * ratio) / (2.0 * ratio * ratio);
        }
        target_col_sums[i] = 1.0 - escape_frac;
    }

    Eigen::VectorXd area_weighted_row_sum(n);
    area_weighted_row_sum.setZero();
    for (int k = 0; k < M.outerSize(); ++k) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(M, k); it; ++it) {
            area_weighted_row_sum(it.row()) += it.value() * face_areas[it.col()];
        }
    }

    // Spread of the bias sum_i M_ji A_i / A_j over all faces
    double max_bias = 0.0, min_bias = 1e10;
    for (size_t j = 0; j < n; ++j) {
        double bias = area_weighted_row_sum(j) / face_areas[j];
        max_bias = std::max(max_bias, bias);
        min_bias = std::min(min_bias, bias);
    }

    double bias_range = (max_bias - min_bias);

    // Corrected only when the spread exceeds 0.02
    if (skip_sinkhorn_) {
        std::cout << "  Area bias range=" << std::fixed << std::setprecision(4)
                  << (bias_range * 100.0) << "% (Sinkhorn SKIPPED)" << std::endl;
    } else if (bias_range > 0.02) {
        std::cout << "  Area bias detected: range=" << std::fixed << std::setprecision(4)
                  << (bias_range * 100.0) << "%, applying area-weighted Sinkhorn..." << std::endl;

        // Sinkhorn scaling M_ji <- r_j M_ji c_i in float32. Row target
        // sum_i M_ji A_i = A_j, column target sum_j M_ji = 1 - f_esc,i.

        const int max_sinkhorn_iters = 50;
        const float sinkhorn_tol = 1e-4f;   // largest change of a scale factor
        const float bias_target = 0.005f;   // stop when the bias spread is below this

        std::vector<float> row_scale_f(n, 1.0f);
        std::vector<float> col_scale_f(n, 1.0f);
        std::vector<float> col_area_scale_f(n);
        std::vector<float> areas_f(n);
        std::vector<float> target_cols_f(n);

        for (size_t i = 0; i < n; ++i) {
            areas_f[i] = static_cast<float>(face_areas[i]);
            target_cols_f[i] = static_cast<float>(target_col_sums[i]);
            col_area_scale_f[i] = col_scale_f[i] * areas_f[i];
        }

        // Start from the scale factors of the previous build when the size matches
        if (sinkhorn_cache_valid_ &&
            sinkhorn_row_scale_cache_.size() == n &&
            sinkhorn_col_scale_cache_.size() == n) {
            for (size_t i = 0; i < n; ++i) {
                row_scale_f[i] = static_cast<float>(sinkhorn_row_scale_cache_(i));
                col_scale_f[i] = static_cast<float>(sinkhorn_col_scale_cache_(i));
                col_area_scale_f[i] = col_scale_f[i] * areas_f[i];
            }
        }

        float* row_scale = row_scale_f.data();
        float* col_scale = col_scale_f.data();
        const float* areas = areas_f.data();
        const float* target_cols = target_cols_f.data();

        int converged_iter = max_sinkhorn_iters;

        std::vector<float> current_aw_row_sums(n);
        std::vector<float> current_col_sums(n);

        for (int iter = 0; iter < max_sinkhorn_iters; ++iter) {
            // Row step: r_j <- r_j A_j / sum_i r_j M_ji c_i A_i
            std::fill(current_aw_row_sums.begin(), current_aw_row_sums.end(), 0.0f);

            #pragma omp parallel
            {
                std::vector<float> local_row_sums(n, 0.0f);

                #pragma omp for nowait schedule(dynamic, 128)
                for (int k = 0; k < M.outerSize(); ++k) {
                    const float cas_k = col_area_scale_f[k];
                    for (Eigen::SparseMatrix<double>::InnerIterator it(M, k); it; ++it) {
                        local_row_sums[it.row()] += static_cast<float>(it.value()) * row_scale[it.row()] * cas_k;
                    }
                }

                #pragma omp critical
                {
                    for (size_t i = 0; i < n; ++i) {
                        current_aw_row_sums[i] += local_row_sums[i];
                    }
                }
            }

            float row_err = 0.0f;
            #pragma omp parallel for reduction(max:row_err)
            for (size_t j = 0; j < n; ++j) {
                if (current_aw_row_sums[j] > 1e-10f) {
                    float new_scale = areas[j] / current_aw_row_sums[j];
                    row_err = std::max(row_err, std::abs(new_scale - 1.0f));
                    row_scale[j] *= new_scale;
                }
            }

            // Column step: c_i <- c_i (1 - f_esc,i) / sum_j r_j M_ji c_i
            std::fill(current_col_sums.begin(), current_col_sums.end(), 0.0f);

            #pragma omp parallel
            {
                std::vector<float> local_col_sums(n, 0.0f);

                #pragma omp for nowait schedule(dynamic, 128)
                for (int k = 0; k < M.outerSize(); ++k) {
                    float col_sum = 0.0f;
                    const float cs_k = col_scale[k];
                    for (Eigen::SparseMatrix<double>::InnerIterator it(M, k); it; ++it) {
                        col_sum += static_cast<float>(it.value()) * row_scale[it.row()] * cs_k;
                    }
                    local_col_sums[k] = col_sum;
                }

                #pragma omp critical
                {
                    for (size_t i = 0; i < n; ++i) {
                        current_col_sums[i] += local_col_sums[i];
                    }
                }
            }

            float col_err = 0.0f;
            #pragma omp parallel for reduction(max:col_err)
            for (size_t i = 0; i < n; ++i) {
                if (current_col_sums[i] > 1e-10f) {
                    float new_scale = target_cols[i] / current_col_sums[i];
                    col_err = std::max(col_err, std::abs(new_scale - 1.0f));
                    col_scale[i] *= new_scale;
                    col_area_scale_f[i] = col_scale[i] * areas[i];
                }
            }

            // Every 5 iterations, or when both scale changes are below tolerance,
            // test the bias spread of the row sums of this iteration
            if ((iter + 1) % 5 == 0 || (row_err < sinkhorn_tol && col_err < sinkhorn_tol)) {
                float max_b = 0.0f, min_b = 1e10f;
                #pragma omp parallel for reduction(max:max_b) reduction(min:min_b)
                for (size_t j = 0; j < n; ++j) {
                    float bias = current_aw_row_sums[j] / areas[j];
                    max_b = std::max(max_b, bias);
                    min_b = std::min(min_b, bias);
                }
                float current_bias = max_b - min_b;

                if (current_bias < bias_target || (row_err < sinkhorn_tol && col_err < sinkhorn_tol)) {
                    converged_iter = iter + 1;
                    break;
                }
            }
        }

        // Keep the scale factors for the next build
        sinkhorn_row_scale_cache_.resize(n);
        sinkhorn_col_scale_cache_.resize(n);
        for (size_t i = 0; i < n; ++i) {
            sinkhorn_row_scale_cache_(i) = static_cast<double>(row_scale[i]);
            sinkhorn_col_scale_cache_(i) = static_cast<double>(col_scale[i]);
        }
        sinkhorn_cache_valid_ = true;

        std::cout << "  Sinkhorn converged in " << converged_iter << " iterations" << std::endl;

        // Scaled entries in double precision. Entries at or below 1e-15 are dropped.
        std::vector<Eigen::Triplet<double>> scaled_triplets;
        scaled_triplets.reserve(M.nonZeros());

        for (int k = 0; k < M.outerSize(); ++k) {
            const double cs_k = static_cast<double>(col_scale[k]);
            for (Eigen::SparseMatrix<double>::InnerIterator it(M, k); it; ++it) {
                double scaled_val = it.value() * static_cast<double>(row_scale[it.row()]) * cs_k;
                if (scaled_val > 1e-15) {
                    scaled_triplets.emplace_back(it.row(), it.col(), scaled_val);
                }
            }
        }

        M.setZero();
        M.setFromTriplets(scaled_triplets.begin(), scaled_triplets.end());
        M.makeCompressed();
    }

    auto build_end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);

    double avg_neighbors = (total_queries > 0) ?
        static_cast<double>(total_neighbors_found) / static_cast<double>(total_queries) : 0.0;

    std::cout << "Transport matrix (smooth) built: " << n << " faces, "
              << M.nonZeros() << " non-zeros, " << duration.count() << " ms" << std::endl;
    std::cout << "  Index queries: " << total_queries
              << ", avg neighbors: " << std::fixed << std::setprecision(1) << avg_neighbors
              << std::endl;

    verifyMassConservation(M);
    return M;
}

void BallisticTransport::computeTransportProduct(
    const std::vector<std::array<double, 3>>& face_centers,
    const std::vector<double>& face_areas,
    const std::vector<double>& temperatures,
    const std::vector<double>& emission,
    std::vector<double>& deposition,
    double threshold,
    const TransportCallOptions& options,
    TransportTotals* totals) const
{
    size_t n = face_centers.size();
    const double R = body_radius_;

    auto start = std::chrono::high_resolution_clock::now();

    // Kernel cutoff xi_cutoff = 15 (EXO_XI_CUTOFF), where K0 is 9.8e-8 and the
    // weight beyond it is 1.6e-5 of the total. At 135 K on Europa it reaches
    // 52 deg (28 deg at xi = 8). A smaller cutoff leaves a visible edge in the
    // deposition around each source.
    double xi_cutoff = 15.0;
    if (const char* envp = std::getenv("EXO_XI_CUTOFF")) {
        double v = std::atof(envp);
        if (v > 1.0 && v < 100.0) xi_cutoff = v;
    }

    double T_max = *std::max_element(temperatures.begin(), temperatures.end());
    T_max = std::max(T_max, 10.0);
    double sigma2_max = constants::BOLTZMANN_K * T_max / constants::WATER_MOLECULAR_MASS;
    double theta_max_global = 2.0 * sigma2_max * xi_cutoff / (constants::EUROPA_GRAVITY * R);
    theta_max_global = std::min(theta_max_global, M_PI);

    // Persistent spatial index, built on the first call for this face count
    if (!spatial_index_built_ || spatial_index_.numFaces() != n) {
        double cell_size_deg = std::min(10.0, theta_max_global * 180.0 / M_PI / 3.0);
        cell_size_deg = std::max(2.0, cell_size_deg);
        spatial_index_.build(face_centers, cell_size_deg, theta_max_global * 1.1);
        spatial_index_query_radius_ = theta_max_global * 1.1;
        spatial_index_built_ = true;
    }
    // The persistent index keeps the query radius of its first build. A later
    // call with hotter sources would have its kernels truncated at that radius.
    // Callers that set private_index_if_needed get a call-local index, the
    // others a warning, and the persistent index is left unchanged.
    const SphericalSpatialIndex* index = &spatial_index_;
    SphericalSpatialIndex local_index;
    if (theta_max_global > spatial_index_query_radius_ * (1.0 + 1e-12)) {
        if (options.private_index_if_needed) {
            double cell_size_deg = std::min(10.0, theta_max_global * 180.0 / M_PI / 3.0);
            cell_size_deg = std::max(2.0, cell_size_deg);
            local_index.build(face_centers, cell_size_deg, theta_max_global * 1.1);
            index = &local_index;
        } else {
            std::cerr << "WARNING: transport kernel cutoff " << std::fixed << std::setprecision(1)
                      << (theta_max_global * 180.0 / M_PI) << " deg (T_max " << T_max
                      << " K) exceeds the spatial index query radius "
                      << (spatial_index_query_radius_ * 180.0 / M_PI)
                      << " deg built on the first call; kernels of the hottest sources are truncated "
                      << "(each source still conserves mass)" << std::endl;
        }
    }

    // P(d) with sigma^2 = k T / m of the source computed once per source
    auto p_density_fast = [&](double d, double sigma2, double sigma4) -> double {
        if (d <= 0.0) return 0.0;
        double xi = constants::EUROPA_GRAVITY * d / (2.0 * sigma2);
        if (xi > 50.0) return 0.0;
        return (constants::EUROPA_GRAVITY * constants::EUROPA_GRAVITY * d / (4.0 * sigma4)) * besselK0(xi);
    };

    // P(d, T), for the self weight
    auto p_density = [&](double d, double T) -> double {
        if (d <= 0.0 || T <= 0.0) return 0.0;
        double sigma2 = constants::BOLTZMANN_K * T / constants::WATER_MOLECULAR_MASS;
        double xi = constants::EUROPA_GRAVITY * d / (2.0 * sigma2);
        if (xi > 50.0) return 0.0;
        double sigma4 = sigma2 * sigma2;
        return (constants::EUROPA_GRAVITY * constants::EUROPA_GRAVITY * d / (4.0 * sigma4)) * besselK0(xi);
    };

    // Self weight: P over a spherical cap of the face's area (6-point Gauss-Legendre)
    auto selfCap = [&](double T, double A) -> double {
        if (T <= 0.0 || A <= 0.0) return 0.0;
        constexpr int NG = 6;
        static const double xG[NG] = {-0.9324695142031520, -0.6612093864662645, -0.2386191860831969,
                                       0.2386191860831969,  0.6612093864662645,  0.9324695142031520};
        static const double wG[NG] = {0.1713244923791704, 0.3607615730481386, 0.4679139345726910,
                                      0.4679139345726910, 0.3607615730481386, 0.1713244923791704};
        double theta_cap = std::sqrt(std::max(A, 0.0) / (M_PI * R * R));
        theta_cap = std::min(theta_cap, 0.25);
        double a = 0, b = theta_cap;
        double integ = 0;
        for (int k = 0; k < NG; ++k) {
            double t = 0.5 * ((b - a) * xG[k] + (b + a));
            double d = R * t;
            double pd = p_density(d, T);
            double jac = 0.5 * (b - a);
            integ += wG[k] * pd * (2.0 * M_PI * R * R * std::sin(t)) * jac;
        }
        return integ;
    };

    // One pass over sources. Each source computes its neighbor weights once,
    // scales them to sum to 1 - f_esc with its self weight, and scatters both its
    // emission and the calibration emission A_i.

    int num_threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        num_threads = omp_get_num_threads();
    }

    const std::vector<char>* mask = options.source_mask;
    if (mask && mask->size() != n) {
        throw std::invalid_argument("computeTransportProduct: source_mask size mismatch");
    }
    const bool want_cal = !options.raw || options.calibration_out != nullptr;

    // Thread-local deposition and calibration arrays, n doubles each per thread.
    // The calibration is the deposition of a uniform emission e_i = A_i, from
    // which the row-bias correction below is computed.
    std::vector<std::vector<double>> thread_dep(num_threads, std::vector<double>(n, 0.0));
    std::vector<std::vector<double>> thread_cal(num_threads, std::vector<double>(n, 0.0));

    size_t total_scatter_ops = 0;
    double jeans_escaped_total = 0.0, unscattered_total = 0.0;

    #pragma omp parallel reduction(+:total_scatter_ops,jeans_escaped_total,unscattered_total)
    {
        int tid = omp_get_thread_num();
        auto& local_dep = thread_dep[tid];
        auto& local_cal = thread_cal[tid];

        std::vector<std::pair<size_t, float>> neighbors;
        neighbors.reserve(1024);

        // Neighbor weights of the current source
        std::vector<std::pair<size_t, double>> cached_weights;
        cached_weights.reserve(65536);

        #pragma omp for schedule(dynamic)
        for (size_t i = 0; i < n; ++i) {
            if (mask && !(*mask)[i]) continue;
            double e_i = emission[i];
            double T_i = temperatures[i];
            if (!want_cal && !(e_i > 0.0)) continue;  // raw call, no calibration: nothing to do

            // A source with T <= 0 is not launched. Its emission is counted as unscattered.
            if (T_i <= 0.0) {
                if (e_i > 0.0) unscattered_total += e_i;
                continue;
            }

            double sigma2_i = constants::BOLTZMANN_K * T_i / constants::WATER_MOLECULAR_MASS;
            double sigma4_i = sigma2_i * sigma2_i;

            // f_esc = e^-lambda (1 + lambda) / (2 lambda), lambda = (v_esc / v0)^2,
            // v0 = sqrt(2 sigma^2), 0 for lambda >= 25 (as in buildTransportMatrix)
            double vth = std::sqrt(2.0 * sigma2_i);
            double ratio = constants::EUROPA_ESCAPE_VELOCITY / vth;
            double escape_frac = 0.0;
            if (options.apply_jeans_escape && ratio < 5.0) {
                escape_frac = std::exp(-ratio * ratio) * (1.0 + ratio * ratio) / (2.0 * ratio * ratio);
            }

            double self_weight = selfCap(T_i, face_areas[i]);

            // Neighbors within the source's cutoff angle
            double theta_cutoff_i = std::min(2.0 * sigma2_i * xi_cutoff / (constants::EUROPA_GRAVITY * R), M_PI);
            float cos_cutoff_i = static_cast<float>(std::cos(theta_cutoff_i));

            index->queryNeighborsByCosTheta(i, cos_cutoff_i, neighbors);

            // Weights P(d) A_j taper(xi), dropped below the threshold
            cached_weights.clear();

            const double xi_taper_start = 0.8 * xi_cutoff;
            const double xi_taper_range = xi_cutoff - xi_taper_start;

            for (const auto& [j, cos_theta] : neighbors) {
                double theta = FastAcos::evaluate(static_cast<double>(std::max(-1.0f, std::min(1.0f, cos_theta))));
                double d = R * theta;
                double pd = p_density_fast(d, sigma2_i, sigma4_i);
                if (pd <= 0.0) continue;

                // Cosine taper from 1 at 0.8 xi_cutoff to 0 at xi_cutoff, so the kernel
                // ends without a step
                double xi = constants::EUROPA_GRAVITY * d / (2.0 * sigma2_i);
                double taper = 1.0;
                if (xi > xi_taper_start) {
                    taper = 0.5 * (1.0 + std::cos(M_PI * (xi - xi_taper_start) / xi_taper_range));
                }

                double w = pd * face_areas[j] * taper;
                if (w < threshold) continue;
                cached_weights.emplace_back(j, w);
            }

            // Each source scatters 1 - f_esc of its emission. Differences in local
            // face density are left to the row-bias correction below.
            double sum_weights = self_weight;
            for (const auto& [j_w, w] : cached_weights) {
                sum_weights += w;
            }

            double target = 1.0 - escape_frac;
            double norm_i = (sum_weights > 0.0) ? target / sum_weights : 0.0;

            double scaled_a = face_areas[i] * norm_i;

            // Self term. The emission is scattered only if positive, the calibration always.
            if (want_cal) local_cal[i] += self_weight * scaled_a;
            if (e_i > 0.0) {
                if (norm_i == 0.0) unscattered_total += e_i;
                else jeans_escaped_total += e_i * escape_frac;
                double scaled_e = e_i * norm_i;
                local_dep[i] += self_weight * scaled_e;
                total_scatter_ops++;

                for (const auto& [j, w] : cached_weights) {
                    local_dep[j] += w * scaled_e;
                    total_scatter_ops++;
                }
            }

            if (want_cal) {
                for (const auto& [j, w] : cached_weights) {
                    local_cal[j] += w * scaled_a;
                }
            }
        }
    }

    // Sum the thread-local arrays
    std::vector<double> calibration(n, 0.0);
    deposition.assign(n, 0.0);
    for (int t = 0; t < num_threads; ++t) {
        const auto& td = thread_dep[t];
        const auto& tc = thread_cal[t];
        #pragma omp parallel for
        for (size_t j = 0; j < n; ++j) {
            deposition[j] += td[j];
            calibration[j] += tc[j];
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    (void)ms;
    if (options.raw_out) *options.raw_out = deposition;
    if (options.calibration_out) *options.calibration_out = calibration;
    if (options.raw) {
        if (totals) {
            double src = 0.0, dep = 0.0;
            for (size_t i = 0; i < n; ++i) {
                if (!mask || (*mask)[i]) src += emission[i];
                dep += deposition[i];
            }
            totals->source = src;
            totals->deposited = dep;
            totals->jeans_escaped = jeans_escaped_total;
            totals->unscattered = unscattered_total;
        }
        return;  // raw sums only, and no log line
    }

    // Totals before the correction, used for the final mass fix
    double total_emission = 0.0, total_deposition = 0.0;
    #pragma omp parallel for reduction(+:total_emission,total_deposition)
    for (size_t i = 0; i < n; ++i) {
        total_emission += emission[i];
        total_deposition += deposition[i];
    }

    // Row-bias correction. cal_j is the deposition at face j for a uniform
    // emission flux. On an ideal mesh with uniform escape it is A_j (1 - f_esc).
    // Where the local face density differs (around icosahedron vertices), the
    // factor A_j / cal_j corrects it. cal_j sums over every source within reach
    // of face j, so the correction depends on the mesh and the temperatures but
    // does not remove the kernel's shape from a nonuniform emission.
    bool disable_bias_correction = false;
    if (const char* envp = std::getenv("EXO_DISABLE_BIAS_CORR")) {
        disable_bias_correction = (std::atoi(envp) != 0);
    }

    std::vector<double> bias(n, 1.0);
    double max_bias = 0.0;
    #pragma omp parallel for reduction(max:max_bias)
    for (size_t j = 0; j < n; ++j) {
        if (calibration[j] > 1e-30) {
            bias[j] = face_areas[j] / calibration[j];
            max_bias = std::max(max_bias, std::abs(bias[j] - 1.0));
        }
    }

    double max_residual_bias = max_bias;

    if (!disable_bias_correction && max_bias > 0.01) {
        // Exact for a uniform emission flux, approximate otherwise
        #pragma omp parallel for
        for (size_t j = 0; j < n; ++j) {
            deposition[j] *= bias[j];
        }
        max_residual_bias = 0.0;
    }

    // Optional spatial smoothing, off by default (spatialSmoothingRadiusRad())
    const double smooth_radius = spatialSmoothingRadiusRad();
    const double smooth_radius_deg = smooth_radius * 180.0 / M_PI;
    if (smooth_radius > 0.0) {
        if (smooth_radius > spatial_index_query_radius_) {
            throw std::invalid_argument("EXO_DEP_SMOOTH_DEG exceeds the spatial index query radius ("
                + std::to_string(spatial_index_query_radius_ * 180.0 / M_PI) + " deg)");
        }
        float cos_smooth = static_cast<float>(std::cos(smooth_radius));
        std::vector<double> dep_smooth(n);

        #pragma omp parallel
        {
            std::vector<std::pair<size_t, float>> smooth_neighbors;
            smooth_neighbors.reserve(512);

            #pragma omp for schedule(dynamic)
            for (size_t j = 0; j < n; ++j) {
                spatial_index_.queryNeighborsByCosTheta(j, cos_smooth, smooth_neighbors);

                double wsum = face_areas[j];
                double dep_sum = deposition[j] * face_areas[j];
                for (const auto& [k, cos_theta] : smooth_neighbors) {
                    dep_sum += deposition[k] * face_areas[k];
                    wsum += face_areas[k];
                }
                dep_smooth[j] = dep_sum / wsum;
            }
        }
        deposition = std::move(dep_smooth);
    }

    // Rescale to the total before correction, so the correction moves mass but does not create it
    double total_dep_corrected = 0.0;
    #pragma omp parallel for reduction(+:total_dep_corrected)
    for (size_t j = 0; j < n; ++j) {
        total_dep_corrected += deposition[j];
    }
    if (total_dep_corrected > 1e-30 && total_deposition > 1e-30) {
        double mass_fix = total_deposition / total_dep_corrected;
        #pragma omp parallel for
        for (size_t j = 0; j < n; ++j) {
            deposition[j] *= mass_fix;
        }
    }

    double total_dep_final = 0.0;
    #pragma omp parallel for reduction(+:total_dep_final)
    for (size_t j = 0; j < n; ++j) {
        total_dep_final += deposition[j];
    }
    double conservation_ratio = (total_emission > 0.0) ? total_dep_final / total_emission : 1.0;
    if (totals) {
        totals->source = total_emission;
        totals->deposited = total_dep_final;
        totals->jeans_escaped = jeans_escaped_total;
        totals->unscattered = unscattered_total;
    }

    auto end2 = std::chrono::high_resolution_clock::now();
    auto ms_total = std::chrono::duration_cast<std::chrono::milliseconds>(end2 - start);

    std::cout << "Matrix-free transport: " << n << " faces, "
              << total_scatter_ops << " scatter ops, " << ms_total.count() << " ms"
              << ", conservation=" << std::fixed << std::setprecision(4)
              << (conservation_ratio * 100.0) << "%"
              << ", area-bias=" << std::setprecision(1) << (max_bias * 100.0) << "%"
              << (disable_bias_correction ? " (uncorrected)" : " (row-corrected)")
              << ", smoothing="
              << (smooth_radius > 0.0 ? std::to_string(smooth_radius_deg) + " deg" : std::string("off"))
              << std::endl;
}

double BallisticTransport::finalizeTransport(const std::vector<double>& face_areas,
                                             const std::vector<double>& raw,
                                             const std::vector<double>& calibration,
                                             std::vector<double>& deposition) {
    // Same steps as the correction in computeTransportProduct, without smoothing
    if (spatialSmoothingRadiusRad() > 0.0) {
        throw std::invalid_argument("finalizeTransport: the face-local refresh does not support "
                                    "EXO_DEP_SMOOTH_DEG spatial smoothing");
    }
    const size_t n = raw.size();
    bool disable_bias_correction = false;
    if (const char* envp = std::getenv("EXO_DISABLE_BIAS_CORR")) {
        disable_bias_correction = (std::atoi(envp) != 0);
    }
    std::vector<double> bias(n, 1.0);
    double max_bias = 0.0;
    for (size_t j = 0; j < n; ++j) {
        if (calibration[j] > 1e-30) {
            bias[j] = face_areas[j] / calibration[j];
            max_bias = std::max(max_bias, std::abs(bias[j] - 1.0));
        }
    }
    deposition = raw;
    double total_deposition = 0.0;
    for (size_t j = 0; j < n; ++j) total_deposition += raw[j];
    if (!disable_bias_correction && max_bias > 0.01) {
        for (size_t j = 0; j < n; ++j) deposition[j] *= bias[j];
    }
    double total_dep_corrected = 0.0;
    for (size_t j = 0; j < n; ++j) total_dep_corrected += deposition[j];
    if (total_dep_corrected > 1e-30 && total_deposition > 1e-30) {
        const double mass_fix = total_deposition / total_dep_corrected;
        for (size_t j = 0; j < n; ++j) deposition[j] *= mass_fix;
    }
    return max_bias;
}

void ExosphereModel::computeTransportProduct(
    const std::vector<double>& temperatures,
    const std::vector<double>& emission,
    std::vector<double>& deposition,
    const TransportCallOptions& options,
    TransportTotals* totals)
{
    transport_->computeTransportProduct(
        face_centers_, face_areas_, temperatures, emission, deposition, 1e-10, options, totals);
}

// ---------------------------------------------------------------------------
// FixedKernelTransportOperator
//
// The kernel, self-cap and escape expressions below repeat those of
// BallisticTransport::computeTransportProduct, which is the
// --no-sputter-operator-cache path and is kept separate so that its compiled
// code does not change. test_sputter_operator compares the two. Change both
// together.
// ---------------------------------------------------------------------------

double FixedKernelTransportOperator::currentXiCutoff() {
    double xi_cutoff = 15.0;
    if (const char* envp = std::getenv("EXO_XI_CUTOFF")) {
        double v = std::atof(envp);
        if (v > 1.0 && v < 100.0) xi_cutoff = v;
    }
    return xi_cutoff;
}

inline double FixedKernelTransportOperator::kernelAt(float c) const {
    // Branch-free so the pair loops vectorize. The angle is FastAcos::evaluate
    // of the clamped float cosine, with the same table and arithmetic (at c = 1
    // the last cell with frac = 1 gives tbl[A - 1] + (0 - tbl[A - 1]) = 0, as
    // FastAcos's early return does). Pairs below the cosine cutoff get 0.
    constexpr int A = kAcosCells;
    const double x = static_cast<double>(std::max(-1.0f, std::min(1.0f, c)));
    const double idx_f = (x + 1.0) * (A * 0.5);
    const int ia = std::min(static_cast<int>(idx_f), A - 1);
    const double fa = idx_f - ia;
    const double* at = acos_tbl_.data();
    const double theta = at[ia] + fa * (at[ia + 1] - at[ia]);
    const double y = theta * inv_h_;
    const int ik = std::min(static_cast<int>(y), table_cells_ - 1);
    const double fk = y - ik;
    const double* kt = table_.data();
    const double kv = kt[ik] + fk * (kt[ik + 1] - kt[ik]);
    return (c >= cos_cutoff_) ? kv : 0.0;
}

void FixedKernelTransportOperator::build(const std::vector<std::array<double, 3>>& face_centers,
                                         const std::vector<double>& face_areas,
                                         double temperature_K, bool apply_jeans_escape,
                                         double body_radius, double threshold) {
    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = face_centers.size();
    if (n == 0 || face_areas.size() != n) {
        throw std::invalid_argument("FixedKernelTransportOperator: empty mesh or area size mismatch");
    }
    if (!(temperature_K > 0.0)) {
        throw std::invalid_argument("FixedKernelTransportOperator: the launch temperature must be > 0 K");
    }
    const double R = body_radius;
    const double g = constants::EUROPA_GRAVITY;
    temperature_K_ = temperature_K;
    apply_jeans_ = apply_jeans_escape;
    threshold_ = threshold;
    xi_cutoff_ = currentXiCutoff();

    const double sigma2 = constants::BOLTZMANN_K * temperature_K / constants::WATER_MOLECULAR_MASS;
    const double sigma4 = sigma2 * sigma2;
    const double theta_cutoff = std::min(2.0 * sigma2 * xi_cutoff_ / (g * R), M_PI);
    cos_cutoff_ = static_cast<float>(std::cos(theta_cutoff));

    const double vth = std::sqrt(2.0 * sigma2);
    const double ratio = constants::EUROPA_ESCAPE_VELOCITY / vth;
    escape_frac_ = 0.0;
    if (apply_jeans_ && ratio < 5.0) {
        escape_frac_ = std::exp(-ratio * ratio) * (1.0 + ratio * ratio) / (2.0 * ratio * ratio);
    }

    // Kernel P(R theta) times the taper, as a function of the pair angle only
    const double xi_taper_start = 0.8 * xi_cutoff_;
    const double xi_taper_range = xi_cutoff_ - xi_taper_start;
    auto kernel_exact = [&](double theta) -> double {
        const double d = R * theta;
        if (d <= 0.0) return 0.0;
        const double xi = g * d / (2.0 * sigma2);
        if (xi > 50.0) return 0.0;
        const double pd = (g * g * d / (4.0 * sigma4)) * besselK0(xi);
        if (pd <= 0.0) return 0.0;
        double taper = 1.0;
        if (xi > xi_taper_start) {
            taper = 0.5 * (1.0 + std::cos(M_PI * (xi - xi_taper_start) / xi_taper_range));
        }
        return pd * taper;
    };
    // Self weight: P over a spherical cap of the face's area (6-point Gauss-Legendre)
    auto self_cap = [&](double A) -> double {
        if (A <= 0.0) return 0.0;
        constexpr int NG = 6;
        static const double xG[NG] = {-0.9324695142031520, -0.6612093864662645, -0.2386191860831969,
                                       0.2386191860831969,  0.6612093864662645,  0.9324695142031520};
        static const double wG[NG] = {0.1713244923791704, 0.3607615730481386, 0.4679139345726910,
                                      0.4679139345726910, 0.3607615730481386, 0.1713244923791704};
        double theta_cap = std::sqrt(std::max(A, 0.0) / (M_PI * R * R));
        theta_cap = std::min(theta_cap, 0.25);
        const double a = 0, b = theta_cap;
        double integ = 0;
        for (int k = 0; k < NG; ++k) {
            const double t = 0.5 * ((b - a) * xG[k] + (b + a));
            const double d = R * t;
            double pd = 0.0;
            const double xi = g * d / (2.0 * sigma2);
            if (d > 0.0 && xi <= 50.0) pd = (g * g * d / (4.0 * sigma4)) * besselK0(xi);
            integ += wG[k] * pd * (2.0 * M_PI * R * R * std::sin(t)) * (0.5 * (b - a));
        }
        return integ;
    };

    // Table on a uniform angle grid over [0, pi], 2^18 cells. FastAcos can return
    // angles a little beyond the cutoff, and the cosine test drops those pairs.
    constexpr size_t M = size_t(1) << 18;
    table_cells_ = static_cast<int>(M);
    inv_h_ = static_cast<double>(M) / M_PI;
    table_.assign(M + 1, 0.0);
    // FastAcos's table, rebuilt with the same formula (it is private there)
    acos_tbl_.resize(kAcosCells + 1);
    for (int i = 0; i <= kAcosCells; ++i) {
        const double x = -1.0 + 2.0 * i / kAcosCells;
        acos_tbl_[i] = std::acos(std::max(-1.0, std::min(1.0, x)));
    }
    for (size_t k = 0; k <= M; ++k) table_[k] = kernel_exact(static_cast<double>(k) / inv_h_);
    // Interpolation error at the cell midpoints, where it peaks, over the angles
    // real pairs can have (>= a quarter of the mean face spacing) and where the
    // kernel is >= 1e-6 of its peak.
    {
        double peak = 0.0;
        for (double v : table_) peak = std::max(peak, v);
        const double theta_lo = 0.25 * std::sqrt(4.0 * M_PI / static_cast<double>(n));
        double worst = 0.0;
        for (size_t k = 0; k < M; ++k) {
            const double th = (static_cast<double>(k) + 0.5) / inv_h_;
            if (th < theta_lo || th > theta_cutoff) continue;
            const double ex = kernel_exact(th);
            if (!(ex >= 1e-6 * peak)) continue;
            const double ip = 0.5 * (table_[k] + table_[k + 1]);
            worst = std::max(worst, std::abs(ip - ex) / ex);
        }
        table_max_rel_err_ = worst;
    }

    n_ = n;
    ux_.resize(n); uy_.resize(n); uz_.resize(n);
    for (size_t i = 0; i < n; ++i) {  // as SphericalSpatialIndex::build
        const auto& fc = face_centers[i];
        const double r = std::sqrt(fc[0]*fc[0] + fc[1]*fc[1] + fc[2]*fc[2]);
        if (r > 0.0) {
            const double inv_r = 1.0 / r;
            ux_[i] = static_cast<float>(fc[0] * inv_r);
            uy_[i] = static_cast<float>(fc[1] * inv_r);
            uz_[i] = static_cast<float>(fc[2] * inv_r);
        } else {
            ux_[i] = 0.0f; uy_[i] = 0.0f; uz_[i] = 1.0f;
        }
    }
    area_ = face_areas;
    self_w_.resize(n);
    for (size_t i = 0; i < n; ++i) self_w_[i] = self_cap(area_[i]);

    // Normalization: each source scatters 1 - f_esc of its emission
    norm_.assign(n, 0.0);
    const double target = 1.0 - escape_frac_;
    #pragma omp parallel for schedule(dynamic, 64)
    for (size_t i = 0; i < n; ++i) {
        const float xi_ = ux_[i], yi = uy_[i], zi = uz_[i];
        double sum = self_w_[i];
        const float* X = ux_.data(); const float* Y = uy_.data(); const float* Z = uz_.data();
        const double* Ar = area_.data();
        const double thr = threshold_;
        auto row = [&](size_t j0, size_t j1) {
            double acc = 0.0;
            #pragma clang loop vectorize_width(8) interleave_count(2)
            for (size_t j = j0; j < j1; ++j) {
                const double k = kernelAt(xi_ * X[j] + yi * Y[j] + zi * Z[j]);
                const double w = k * Ar[j];
                acc += (k > 0.0 && w >= thr) ? w : 0.0;
            }
            sum += acc;
        };
        row(0, i);
        row(i + 1, n);
        norm_[i] = (sum > 0.0) ? target / sum : 0.0;
    }

    // Calibration: the raw deposition of a uniform emission flux (e_i = A_i)
    applyRaw(area_, nullptr, calibration_, nullptr);
    applications_ = 0;
    build_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void FixedKernelTransportOperator::applyRaw(const std::vector<double>& emission, const std::vector<char>* mask,
                                            std::vector<double>& raw, TransportTotals* totals) const {
    const size_t n = n_;
    if (emission.size() != n || (mask && mask->size() != n)) {
        throw std::invalid_argument("FixedKernelTransportOperator::applyRaw: size mismatch");
    }
    ++applications_;
    // Selected sources with a nonzero scaled emission, in index order
    std::vector<size_t> idx;
    std::vector<float> sx, sy, sz;
    std::vector<double> s;
    std::vector<double> s_self(n, 0.0);
    double src = 0.0, jeans = 0.0, unscattered = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (mask && !(*mask)[i]) continue;
        const double e = emission[i];
        src += e;
        if (e > 0.0) {
            if (norm_[i] == 0.0) unscattered += e;
            else jeans += e * escape_frac_;
        }
        const double si = e * norm_[i];
        if (si == 0.0) continue;
        idx.push_back(i);
        sx.push_back(ux_[i]); sy.push_back(uy_[i]); sz.push_back(uz_[i]);
        s.push_back(si);
        s_self[i] = si;
    }
    raw.assign(n, 0.0);
    const size_t m = idx.size();
    if (m > 0) {
        const float* X = sx.data(); const float* Y = sy.data(); const float* Z = sz.data();
        const double* S = s.data();
        const double thr = threshold_;
        // Per target: each output is a sum over sources in a fixed order, so the
        // product does not depend on the thread count
        #pragma omp parallel for schedule(static)
        for (size_t j = 0; j < n; ++j) {
            const float xj = ux_[j], yj = uy_[j], zj = uz_[j];
            const double aj = area_[j];
            // The target itself is skipped. Its self term is the cap quadrature.
            const size_t split = static_cast<size_t>(std::lower_bound(idx.begin(), idx.end(), j) - idx.begin());
            const size_t resume = (split < m && idx[split] == j) ? split + 1 : split;
            double acc = 0.0;
            auto part = [&](size_t k0, size_t k1) {
                double a = 0.0;
                #pragma clang loop vectorize_width(8) interleave_count(2)
                for (size_t k = k0; k < k1; ++k) {
                    const double kv = kernelAt(X[k] * xj + Y[k] * yj + Z[k] * zj);
                    const double w = kv * aj;
                    a += (kv > 0.0 && w >= thr) ? w * S[k] : 0.0;
                }
                acc += a;
            };
            part(0, split);
            part(resume, m);
            raw[j] = acc + self_w_[j] * s_self[j];
        }
    }
    if (totals) {
        double dep = 0.0;
        for (size_t j = 0; j < n; ++j) dep += raw[j];
        totals->source = src;
        totals->deposited = dep;
        totals->jeans_escaped = jeans;
        totals->unscattered = unscattered;
    }
}

size_t FixedKernelTransportOperator::memoryBytes() const {
    return (table_.capacity() + acos_tbl_.capacity()) * sizeof(double) +
           (ux_.capacity() + uy_.capacity() + uz_.capacity()) * sizeof(float) +
           (area_.capacity() + self_w_.capacity() + norm_.capacity() + calibration_.capacity()) * sizeof(double);
}

const FixedKernelTransportOperator& ExosphereModel::fixedKernelOperator(double temperature_K, bool apply_jeans_escape) {
    if (!fixed_op_) fixed_op_ = std::make_unique<FixedKernelTransportOperator>();
    if (!fixed_op_->matches(face_centers_.size(), temperature_K, apply_jeans_escape)) {
        if (fixed_op_->built()) {
            std::cerr << "WARNING: fixed-temperature transport operator rebuilt: it was built for "
                      << fixed_op_->temperatureK() << " K and is now requested at " << temperature_K
                      << " K (or EXO_XI_CUTOFF / the Jeans option changed)" << std::endl;
        }
        fixed_op_->build(face_centers_, face_areas_, temperature_K, apply_jeans_escape,
                         transport_->bodyRadius(), 1e-10);
        std::cout << "  [sputter-operator] fixed-temperature transport operator built once: " << face_centers_.size()
                  << " faces at " << std::fixed << std::setprecision(1) << temperature_K << " K in "
                  << fixed_op_->buildSeconds() << " s (normalization + calibration sweeps), " << std::setprecision(2)
                  << (fixed_op_->memoryBytes() / 1048576.0) << " MB; kernel table " << fixed_op_->tableNodes()
                  << " nodes, max interpolation error " << std::scientific << std::setprecision(2)
                  << fixed_op_->tableMaxRelError() << " relative" << std::fixed << std::endl;
    }
    return *fixed_op_;
}

void BallisticTransport::smoothField(
    const std::vector<double>& face_areas,
    const std::vector<double>& input,
    std::vector<double>& output,
    double smooth_radius_rad) const
{
    size_t n = input.size();
    if (!spatial_index_built_ || n == 0 || smooth_radius_rad <= 0.0) {
        output = input;  // smoothing off
        return;
    }
    if (smooth_radius_rad > spatial_index_query_radius_) {
        throw std::invalid_argument("smoothField radius exceeds the spatial index query radius ("
            + std::to_string(spatial_index_query_radius_ * 180.0 / M_PI) + " deg)");
    }

    float cos_smooth = static_cast<float>(std::cos(smooth_radius_rad));
    output.resize(n);

    #pragma omp parallel
    {
        std::vector<std::pair<size_t, float>> neighbors;
        neighbors.reserve(512);

        #pragma omp for schedule(dynamic)
        for (size_t j = 0; j < n; ++j) {
            spatial_index_.queryNeighborsByCosTheta(j, cos_smooth, neighbors);

            double wsum = face_areas[j];
            double vsum = input[j] * face_areas[j];
            for (const auto& [k, cos_theta] : neighbors) {
                vsum += input[k] * face_areas[k];
                wsum += face_areas[k];
            }
            output[j] = vsum / wsum;
        }
    }
}

void ExosphereModel::smoothField(
    const std::vector<double>& input,
    std::vector<double>& output,
    double smooth_radius_rad)
{
    if (transport_) {
        transport_->smoothField(face_areas_, input, output, smooth_radius_rad);
    } else {
        output = input;
    }
}

} // namespace exosphere
} // namespace ptm