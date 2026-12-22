/**
 * @file exosphere_physics.h
 * @brief Water-ice sublimation, ballistic transport and Jeans escape on a faceted body.
 *
 * Each facet sublimates at the free-surface (Hertz-Knudsen) rate of its
 * temperature. Molecules travel on collisionless ballistic hops and stick where
 * they land, so the emitted mass of every facet is redistributed over its
 * neighbors by a K0 kernel in the hop distance, less the share that escapes.
 * The deposit returns to the gas only by sublimating at a later step. Constants
 * are those of Europa.
 */

#ifndef EXOSPHERE_PHYSICS_H
#define EXOSPHERE_PHYSICS_H

#include <vector>
#include <array>
#include <cmath>
#include <memory>
#include <limits>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <Eigen/Sparse>
#include <Eigen/IterativeLinearSolvers>

#include "distance_cache.h"
#include "spherical_index.h"

// AVX2_ENABLED and AVX512_ENABLED come from the exosphere build. On macOS the
// SIMD code uses arithmetic intrinsics only (no vector transcendental
// functions) and AVX512_ENABLED is cleared. The .cpp file selects its AVX-512
// and AVX2 paths from the compiler macros __AVX512F__ and __AVX2__ instead,
// so an x86 Mac built for AVX-512 still runs them.
#ifdef __APPLE__
    #ifdef AVX2_ENABLED
        #include <immintrin.h>
        #define AVX2_BASIC_ONLY
    #endif
    #undef AVX512_ENABLED
#else
    #ifdef AVX2_ENABLED
        #include <immintrin.h>
    #endif
    #ifdef AVX512_ENABLED
        #include <immintrin.h>
    #endif
#endif

namespace ptm {
namespace exosphere {

/// Physical constants (SI). The Europa values are the defaults of the transport.
namespace constants {
    constexpr double BOLTZMANN_K = 1.380649e-23;          // [J K^-1]
    constexpr double WATER_MOLECULAR_MASS = 2.99151e-26;  // mass of one H2O molecule [kg]
    constexpr double WATER_MOLAR_MASS = 0.01801528;       // [kg mol^-1]
    constexpr double GAS_CONSTANT_R = 8.314462618;        // [J mol^-1 K^-1]
    constexpr double EUROPA_RADIUS = 1.5608e6;            // [m]
    constexpr double EUROPA_GRAVITY = 1.314;              // surface gravity [m s^-2]
    constexpr double EUROPA_ESCAPE_VELOCITY = 2025.0;     // sqrt(2 g R) [m s^-1]
    constexpr double ICE_DENSITY = 917.0;                 // [kg m^-3]
    constexpr double MIN_ICE_THICKNESS = 1e-9;            // [m]
}

/**
 * @brief Modified Bessel function of the second kind, order zero, K0(x).
 *
 * For x <= 2 the power series of Abramowitz and Stegun (1964), Eq. 9.6.13
 * with n = 0: K0(x) = -(ln(x/2) + gamma) I0(x) + sum_{k>=1} H_k (x^2/4)^k / (k!)^2,
 * with I0(x) = sum_{k>=0} (x^2/4)^k / (k!)^2 and H_k = 1 + 1/2 + ... + 1/k.
 * With x^2/4 <= 1 the terms beyond k = 12 are below 1e-18 relative, so 12 terms
 * reach double precision. For x > 2 the polynomial in 2/x of Eq. 9.8.6, whose
 * error in sqrt(x) e^x K0(x) is below 1.9e-7.
 *
 * @param x  Argument, > 0
 * @return K0(x), or +infinity for x <= 0 (logarithmic singularity at 0).
 * @note All exosphere transport kernels and ptm_exosphere_main call this
 *       function. test_bessel_k0_and_areas checks both branches against
 *       reference values and the continuity at x = 2.
 */
inline double besselK0(double x) {
    if (x <= 0.0) {
        return std::numeric_limits<double>::infinity();  // log singularity at 0
    }
    if (x <= 2.0) {
        constexpr double EULER_GAMMA = 0.57721566490153286061;
        const double q = 0.25 * x * x;   // (x/2)^2, in (0, 1]
        double term = 1.0;               // (x^2/4)^k / (k!)^2
        double harmonic = 0.0;           // H_k
        double i0 = 1.0;
        double tail = 0.0;
        for (int k = 1; k <= 12; ++k) {
            term *= q / (static_cast<double>(k) * static_cast<double>(k));
            harmonic += 1.0 / static_cast<double>(k);
            i0 += term;
            tail += harmonic * term;
        }
        return -(std::log(0.5 * x) + EULER_GAMMA) * i0 + tail;
    } else {
        double y = 2.0 / x;
        double ak = 1.25331414 + y * (-0.07832358 + y * (0.02189568 + y * (-0.01062446 + 
                    y * (0.00587872 + y * (-0.00251540 + y * 0.00053208)))));
        return std::exp(-x) / std::sqrt(x) * ak;
    }
}

/**
 * @brief Modified Bessel function of the second kind, order one, K1(x).
 *
 * For x <= 2 the power series of Abramowitz and Stegun (1964), Eq. 9.6.11
 * with n = 1: K1(x) = 1/x + ln(x/2) I1(x) - (x/4) sum_{k>=0} [psi(k+1) + psi(k+2)] (x^2/4)^k / (k! (k+1)!),
 * with I1(x) = (x/2) sum_{k>=0} (x^2/4)^k / (k! (k+1)!), psi(1) = -gamma and
 * psi(k+1) = H_k - gamma. Twelve terms reach double precision. For x > 2 the
 * polynomial in 2/x of Eq. 9.8.8, whose error in sqrt(x) e^x K1(x) is below 2.2e-7.
 *
 * @param x  Argument, > 0
 * @return K1(x), or +infinity for x <= 0 (pole at 0).
 * @note test_hop_kernel checks both branches against reference values and the
 *       continuity at x = 2.
 */
inline double besselK1(double x) {
    if (x <= 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    if (x <= 2.0) {
        constexpr double EULER_GAMMA = 0.57721566490153286061;
        const double q = 0.25 * x * x;
        double term = 1.0;                  // (x^2/4)^k / (k! (k+1)!)
        double psi_k1 = -EULER_GAMMA;       // psi(k+1)
        double psi_k2 = 1.0 - EULER_GAMMA;  // psi(k+2)
        double i1 = 1.0;                    // I1(x) / (x/2)
        double tail = psi_k1 + psi_k2;
        for (int k = 1; k <= 12; ++k) {
            term *= q / (static_cast<double>(k) * static_cast<double>(k + 1));
            psi_k1 += 1.0 / static_cast<double>(k);
            psi_k2 += 1.0 / static_cast<double>(k + 1);
            i1 += term;
            tail += (psi_k1 + psi_k2) * term;
        }
        return 1.0 / x + std::log(0.5 * x) * (0.5 * x * i1) - 0.25 * x * tail;
    } else {
        const double y = 2.0 / x;
        const double ak = 1.25331414 + y * (0.23498619 + y * (-0.03655620 + y * (0.01504268 +
                          y * (-0.00780353 + y * (0.00325614 + y * (-0.00068245))))));
        return std::exp(-x) / std::sqrt(x) * ak;
    }
}

/**
 * @brief Probability per unit area that a ballistic hop lands at distance d [m^-2].
 *
 * A molecule leaves flat ground with the flux of a Maxwellian (speed density
 * proportional to v^3 exp(-v^2 / 2 sigma^2), cosine law in direction, sigma^2 = k T / m)
 * and lands at range d = v^2 sin(2 theta) / g. With the hop scale
 * L = 2 sigma^2 / g, the range x = d / L has the density x K0(x) over the line,
 * and the landing point has the density per unit area
 *     n(d) = K0(d / L) / (2 pi L^2) = g^2 K0(d / L) / (8 pi sigma^4).
 * The integral of n over the plane is 1, the mean hop is (pi/2) L and the rms
 * hop is 2 L. A target face of area A_j at distance d receives the share
 * n(d) A_j of the source's hops. Every transport path uses this weight.
 *
 * @param d        Hop distance [m], the great-circle distance between facet centers
 * @param sigma2   k T / m of the launch temperature [m^2 s^-2]
 * @param gravity  Surface gravity [m s^-2]
 * @return n(d) [m^-2]. 0 for d <= 0 (the source face is hopSelfFraction) and above d / L = 50.
 * @note The kernel is flat-ground ballistics at the great-circle distance. On a
 *       sphere of radius R the curvature of the trajectories lengthens the hops
 *       by a relative amount of order L / R, which is not modeled.
 */
inline double hopAreaDensity(double d, double sigma2, double gravity) {
    if (d <= 0.0 || sigma2 <= 0.0) return 0.0;
    const double xi = gravity * d / (2.0 * sigma2);
    if (xi > 50.0) return 0.0;
    return gravity * gravity / (8.0 * M_PI * sigma2 * sigma2) * besselK0(xi);
}

/**
 * @brief Share of a source's hops that land on the source face itself.
 *
 * The face is taken as a disk of equal area, of geodesic radius r = R theta_cap
 * with theta_cap = sqrt(A / (pi R^2)), capped at 0.25 rad. The share is the
 * integral of hopAreaDensity over the disk,
 *     int_0^r K0(d / L) / (2 pi L^2) 2 pi d dd = 1 - (r / L) K1(r / L),
 * from d K0(d) = -d(d K1(d))/dd and x K1(x) -> 1 as x -> 0.
 *
 * @param area         Area of the source face [m^2]
 * @param sigma2       k T / m of the launch temperature [m^2 s^-2]
 * @param gravity      Surface gravity [m s^-2]
 * @param body_radius  Body radius [m]
 * @return Self share in [0, 1]. 0 for area <= 0 or sigma2 <= 0.
 */
inline double hopSelfFraction(double area, double sigma2, double gravity, double body_radius) {
    if (!(area > 0.0) || sigma2 <= 0.0) return 0.0;
    double theta_cap = std::sqrt(area / (M_PI * body_radius * body_radius));
    theta_cap = std::min(theta_cap, 0.25);
    const double x = gravity * body_radius * theta_cap / (2.0 * sigma2);
    if (x > 50.0) return 1.0;
    return 1.0 - x * besselK1(x);
}

/**
 * @brief Radius of the optional spatial smoothing of the transport fields [rad].
 *
 * One radius serves the deposition field (BallisticTransport::computeTransportProduct)
 * and the sublimation and sputtering fields (PTMExosphereIntegration::computeDiurnalAverages),
 * so that their difference stays at one resolution. Smoothing is off by default.
 * An area-weighted top-hat average over a cap reduces mesh-topology (pentagon)
 * artifacts but adds an artifact of its own at the cap edge, larger than the
 * topology bias that the K0 kernel leaves on an icosphere.
 *
 * @return EXO_DEP_SMOOTH_DEG converted to radians, or 0 when it is unset, empty or "0".
 * @throws std::invalid_argument if EXO_DEP_SMOOTH_DEG is not a number in [0, 30) degrees.
 */
inline double spatialSmoothingRadiusRad() {
    const char* envp = std::getenv("EXO_DEP_SMOOTH_DEG");
    if (envp == nullptr || *envp == '\0') return 0.0;
    char* end = nullptr;
    const double deg = std::strtod(envp, &end);
    if (end == envp || *end != '\0' || !std::isfinite(deg) || deg < 0.0 || deg >= 30.0) {
        throw std::invalid_argument(std::string("EXO_DEP_SMOOTH_DEG='") + envp +
                                    "' is invalid: expected degrees in [0, 30) (0 = off)");
    }
    return deg * M_PI / 180.0;
}

/**
 * @brief Saturation vapor pressure of water ice and the free-sublimation flux.
 *
 * The vapor pressure follows Marti and Mauersberger (1993),
 * log10(P [Pa]) = -2663.5/T + 12.537, fitted to measurements at 170-250 K and
 * extrapolated outside that range. The sublimation flux into vacuum is the
 * Hertz-Knudsen rate with an evaporation coefficient of 1,
 * E = rho_v vbar / 4 = P sqrt(m / (2 pi k T)) [kg m^-2 s^-1].
 */
class VaporPressure {
    // P(T) tabulated at 0.01 K spacing over [T_MIN, T_MAX] and interpolated
    // linearly, which avoids a call to exp per evaluation.
    static constexpr double T_MIN = 10.0;   // [K]
    static constexpr double T_MAX = 300.0;  // [K]
    static constexpr int TABLE_SIZE = 29001;  // 0.01 K spacing
    static constexpr double T_STEP = (T_MAX - T_MIN) / (TABLE_SIZE - 1);
    static constexpr double INV_T_STEP = (TABLE_SIZE - 1) / (T_MAX - T_MIN);

    struct LookupTable {
        double values[TABLE_SIZE];
        LookupTable() {
            // 10^y evaluated as exp(y ln 10)
            constexpr double LN10 = 2.302585092994046;
            for (int i = 0; i < TABLE_SIZE; ++i) {
                double T = T_MIN + i * T_STEP;
                double log10_p = -2663.5 / T + 12.537;
                values[i] = std::exp(LN10 * log10_p);
            }
        }
    };

    static const LookupTable& getTable() {
        static const LookupTable table;
        return table;
    }

public:
    /**
     * @brief Saturation vapor pressure of water ice (Marti and Mauersberger, 1993).
     *
     * Linear interpolation in the 0.01 K table. Its relative error is below
     * 1e-5 above 83 K and grows toward low temperature (3e-3 at 20 K, 5e-2 at
     * 10 K), where P is below 1e-19 Pa. At or above T_MAX the formula is
     * evaluated directly. Below T_MIN the value at T_MIN is returned.
     *
     * @param temperature_K  Ice temperature [K]
     * @return Vapor pressure [Pa], 0 for T <= 0.
     */
    static inline double calculateVaporPressure(double temperature_K) {
        if (temperature_K <= 0.0) return 0.0;

        if (temperature_K >= T_MAX) {
            double log10_p = -2663.5 / temperature_K + 12.537;
            return std::exp(2.302585092994046 * log10_p);
        }
        if (temperature_K <= T_MIN) {
            return getTable().values[0];
        }

        double idx_f = (temperature_K - T_MIN) * INV_T_STEP;
        int idx = static_cast<int>(idx_f);
        double frac = idx_f - idx;

        const auto& tbl = getTable().values;
        return tbl[idx] + frac * (tbl[idx + 1] - tbl[idx]);
    }

    /// Vapor mass density from the ideal gas law, rho_v = P M / (R T) [kg m^-3].
    /// pressure_Pa [Pa], temperature_K [K]. Returns 0 if either is <= 0.
    static inline double calculateVaporDensity(double pressure_Pa, double temperature_K) {
        if (temperature_K <= 0.0 || pressure_Pa <= 0.0) return 0.0;
        return pressure_Pa * constants::WATER_MOLAR_MASS / 
               (constants::GAS_CONSTANT_R * temperature_K);
    }

    /// Mean molecular speed of a Maxwellian, vbar = sqrt(8 k T / (pi m)) [m s^-1].
    /// Returns 0 for T <= 0.
    static inline double calculateThermalVelocity(double temperature_K) {
        if (temperature_K <= 0.0) return 0.0;
        return std::sqrt(8.0 * constants::BOLTZMANN_K * temperature_K / 
                        (M_PI * constants::WATER_MOLECULAR_MASS));
    }

    /// Free-sublimation mass flux E = rho_v vbar / 4 = P sqrt(m / (2 pi k T))
    /// (Hertz-Knudsen, evaporation coefficient 1) [kg m^-2 s^-1]. Returns 0 for T <= 0.
    static inline double calculateSublimationFlux(double temperature_K) {
        if (temperature_K <= 0.0) return 0.0;
        
        double vapor_pressure = calculateVaporPressure(temperature_K);
        double vapor_density = calculateVaporDensity(vapor_pressure, temperature_K);
        double thermal_velocity = calculateThermalVelocity(temperature_K);
        
        return vapor_density * thermal_velocity / 4.0;
    }
    
    /// calculateVaporPressure() for each element, in parallel. Resizes `pressures` [Pa].
    static void calculateVaporPressureVector(const std::vector<double>& temperatures,
                                            std::vector<double>& pressures);
    /// calculateSublimationFlux() for each element, in parallel. Resizes `fluxes` [kg m^-2 s^-1].
    static void calculateSublimationFluxVector(const std::vector<double>& temperatures,
                                              std::vector<double>& fluxes);

    /// calculateThermalVelocity() for `count` temperatures, four at a time with AVX2.
    /// The vector lanes do not test T <= 0.
#ifdef AVX2_ENABLED
    static void calculateThermalVelocityVectorAVX2(const double* temperatures,
                                                   double* velocities,
                                                   size_t count);
#endif
};

/**
 * @brief Table lookup for acos, used for the pair angles in the transport kernel.
 *
 * acos is tabulated at 65,537 equally spaced points on [-1, 1] and interpolated
 * linearly. FixedKernelTransportOperator rebuilds the same table and must give
 * the same angles, so change both together.
 */
class FastAcos {
    static constexpr int TABLE_SIZE = 65536;
    static constexpr double INV_HALF_SIZE = TABLE_SIZE * 0.5;

    struct LookupTable {
        double values[TABLE_SIZE + 1];
        LookupTable() {
            for (int i = 0; i <= TABLE_SIZE; ++i) {
                double x = -1.0 + 2.0 * i / TABLE_SIZE;
                values[i] = std::acos(std::max(-1.0, std::min(1.0, x)));
            }
        }
    };

    static const LookupTable& getTable() {
        static const LookupTable table;
        return table;
    }

public:
    /**
     * @brief acos(x) by linear interpolation in the table.
     *
     * The error is about 4e-8 rad at most for |x| <= 0.99. It grows toward |x| = 1,
     * where acos has infinite slope: 6e-5 rad (0.5%) at an angle of 0.012 rad. Angles
     * below 0.0078 rad from 0 or pi fall in the last table cell, where the result is
     * nearly linear in 1 - |x| instead of its square root: the absolute error is
     * at most 2e-3 rad, but the relative error is about 20% at 0.0062 rad and 60% at
     * 0.0031 rad, the nearest-neighbor spacings of ico7 and ico8 meshes.
     *
     * @param x  Cosine, in [-1, 1]
     * @return Angle [rad] in [0, pi]. Returns pi below the table and 0 at or above x = 1.
     */
    static inline double evaluate(double x) {
        double idx_f = (x + 1.0) * INV_HALF_SIZE;
        int idx = static_cast<int>(idx_f);
        if (idx < 0) return M_PI;
        if (idx >= TABLE_SIZE) return 0.0;
        double frac = idx_f - idx;
        const auto& tbl = getTable().values;
        return tbl[idx] + frac * (tbl[idx + 1] - tbl[idx]);
    }
};

/**
 * @brief Per-call options for BallisticTransport::computeTransportProduct.
 *
 * The product is linear in each source up to the row-bias correction and the
 * final mass fix, and those depend only on the summed raw deposition and
 * calibration (see finalizeTransport). The last four options expose the raw
 * sums so that a caller can update them source by source.
 */
struct TransportCallOptions {
    /// Remove the Jeans-escaping share of each source. Set false for a source
    /// that is already a bound population (for example the non-escaping
    /// sputtered H2O), so that it does not escape twice.
    bool apply_jeans_escape = true;
    /// When the persistent spatial index (built on the first call) has a query
    /// radius smaller than this call's cutoff, build a call-local index instead.
    /// The persistent index is left unchanged, so the sublimation transport
    /// that built it gives the same result on every call.
    bool private_index_if_needed = false;

    /// Process only sources with (*source_mask)[i] != 0, in both the emission
    /// and the calibration scatter. Size must equal the face count.
    const std::vector<char>* source_mask = nullptr;
    /// Return the raw deposition, with no bias correction, smoothing or mass fix.
    bool raw = false;
    /// Receives the raw deposition (full or raw calls).
    std::vector<double>* raw_out = nullptr;
    /// Receives the calibration sums (full or raw calls). A raw call without it
    /// skips the calibration scatter.
    std::vector<double>* calibration_out = nullptr;
};

/**
 * @brief Global mass totals of one transport call.
 *
 * Totals are in the units of the emission vector, [kg s^-1] for a flux times
 * an area. For non-negative emission, source = deposited + jeans_escaped +
 * unscattered to rounding. A full call with a source mask counts every face in
 * source but deposits only the selected ones. unscattered is emission from
 * sources that could not be launched (T <= 0 or no kernel weight) and is
 * normally 0.
 */
struct TransportTotals {
    double source = 0.0;
    double deposited = 0.0;
    double jeans_escaped = 0.0;
    double unscattered = 0.0;
};

/**
 * @brief Collisionless ballistic transport of sublimated water between facets.
 *
 * A molecule leaves a facet at temperature T with the speed and direction
 * distribution of the flux from a Maxwellian (cosine in direction) and lands at
 * flat-surface range d = v^2 sin(2 theta) / g. The landing point has the
 * density per unit area n(d) = K0(xi) / (2 pi L^2), with L = 2 sigma^2 / g,
 * sigma^2 = k T / m and xi = d / L (hopAreaDensity). Each source i gives target
 * j the weight n(d_ij) A_j, with d_ij the great-circle distance between facet
 * centers, and itself the integral of n over a disk of its own area,
 * 1 - (r/L) K1(r/L) (hopSelfFraction). The weights of each source are scaled
 * so that they sum to 1 - f_esc, its non-escaping share. The deposition at
 * face j is then sum_i M_ji e_i for an emission e_i in mass per time. Weights
 * are shares of the source's emission, so a threshold of 1e-10 drops pairs
 * that would receive less than 1e-10 of it.
 *
 * The builders and products set the kernel to 0 above xi = 50. The cached, indexed and
 * smooth builders, computeTransportProduct and FixedKernelTransportOperator
 * also drop pairs beyond xi_cutoff (EXO_XI_CUTOFF, default 15). The matrix
 * builders store M. computeTransportProduct and FixedKernelTransportOperator
 * apply it without storing it.
 * @note Every builder and computeTransportProduct use constants::EUROPA_GRAVITY
 *       and EUROPA_ESCAPE_VELOCITY, not the constructor arguments.
 *       buildTransportMatrix also uses EUROPA_RADIUS.
 * @note The weight must be the density per unit area n(d), not the density of
 *       the hop length P(d) = 2 pi d n(d) of transportProbabilityDensity. P(d) A_j
 *       counts the ring circumference twice and moves the mean hop of the
 *       transported mass from (pi/2) L to (8/pi) L.
 */
class BallisticTransport {
private:
    double gravity_;          // [m s^-2], read only by transportProbabilityDensity
    double body_radius_;      // [m]
    double escape_velocity_;  // [m s^-1], read only by calculateEscapeFraction

    // Dense N x N table of great-circle distances [m], written by
    // buildTransportMatrixOptimized and not read.
    mutable std::vector<std::vector<double>> distance_cache_;
    mutable bool cache_valid_;

    // Pairwise cosines and angles for buildTransportMatrixCached (O(N^2) memory)
    mutable DistanceCache optimized_cache_;
    mutable bool optimized_cache_built_;

    // Rebuild test: whether the temperatures have changed enough to rebuild a stored matrix
    mutable AdaptiveRebuildController rebuild_controller_;

    // Cell index on the sphere for neighbor queries within a cutoff angle
    mutable SphericalSpatialIndex spatial_index_;
    mutable bool spatial_index_built_;
    // Largest angular query radius [rad] the spatial index was built for.
    // Queries beyond it return only the faces inside it, so callers compare
    // their radius against it.
    mutable double spatial_index_query_radius_ = 0.0;

    // Sinkhorn scale factors of the last buildTransportMatrixSmooth, used as
    // the starting point of the next one
    mutable Eigen::VectorXd sinkhorn_row_scale_cache_;
    mutable Eigen::VectorXd sinkhorn_col_scale_cache_;
    mutable bool sinkhorn_cache_valid_;

    // Skip the Sinkhorn area-bias correction in buildTransportMatrixSmooth
    bool skip_sinkhorn_ = false;

    // Print the minimum, maximum and mean column sum of a transport matrix
    // (the retained fraction of each source) and warn if any exceeds 1 + 1e-6.
    void verifyMassConservation(const Eigen::SparseMatrix<double>& matrix) const;

public:
    /**
     * @param gravity   Surface gravity [m s^-2]
     * @param radius    Body radius [m]
     * @param escape_v  Escape velocity [m s^-1]
     */
    BallisticTransport(double gravity = constants::EUROPA_GRAVITY,
                      double radius = constants::EUROPA_RADIUS,
                      double escape_v = constants::EUROPA_ESCAPE_VELOCITY);

    ~BallisticTransport() = default;

    /// Great-circle distance between the directions of pos1 and pos2 on a
    /// sphere of the body radius [m]. Positions in any length unit, 0 if either is at the origin.
    inline double greatCircleDistance(const std::array<double, 3>& pos1,
                                     const std::array<double, 3>& pos2) const {
        double r1 = std::sqrt(pos1[0]*pos1[0] + pos1[1]*pos1[1] + pos1[2]*pos1[2]);
        double r2 = std::sqrt(pos2[0]*pos2[0] + pos2[1]*pos2[1] + pos2[2]*pos2[2]);
        if (r1 <= 0.0 || r2 <= 0.0) return 0.0;
        std::array<double, 3> n1 = {pos1[0]/r1, pos1[1]/r1, pos1[2]/r1};
        std::array<double, 3> n2 = {pos2[0]/r2, pos2[1]/r2, pos2[2]/r2};
        double dot = n1[0]*n2[0] + n1[1]*n2[1] + n1[2]*n2[2];
        dot = std::max(-1.0, std::min(1.0, dot));
        double angle = std::acos(dot);
        return body_radius_ * angle;
    }
    
    /**
     * @brief Jeans escape share used for the per-face escape flux.
     *
     * With the Jeans parameter lambda = v_esc^2 m / (2 k T), returns
     * e^-lambda (1 + lambda) / (2 sqrt(pi lambda)) for 2 <= lambda <= 50. This is
     * the Jeans flux of Chamberlain (1963), n v0 (1 + lambda) e^-lambda / (2 sqrt(pi)),
     * divided by n v_esc, with v0 = sqrt(2 k T / m). It is not the fraction of the
     * emitted (upward) flux faster than v_esc, which is (1 + lambda) e^-lambda, larger
     * by 2 sqrt(pi lambda) (21 at 130 K). Returns 0 for lambda > 50 (T below about
     * 89 K for H2O on Europa) and 0.5 for lambda < 2.
     * @note The transport kernels use a third expression for their escape share
     *       (see computeTransportProduct). On Europa all three are below 1e-8 below 200 K.
     *
     * @param temperature_K  Surface temperature [K]
     * @return Escape share, 0 for T <= 0.
     */
    double calculateEscapeFraction(double temperature_K) const;

    /**
     * @brief Probability density of the hop distance d [m^-1].
     *
     * P(d) = g^2 d / (4 sigma^4) K0(xi), with sigma^2 = k T / m and
     * xi = g d / (2 sigma^2). This is the distribution of the flat-surface range
     * d = v^2 sin(2 theta) / g for molecules leaving with the flux of a Maxwellian
     * (cosine in direction). Its integral over d from 0 to infinity is 1, and its
     * mean is (pi/2) (2 sigma^2 / g). It equals 2 pi d hopAreaDensity(d). The
     * transport weights use hopAreaDensity, not this function. Returns 0 above
     * xi = 10.
     *
     * @param distance_m     Hop distance [m]
     * @param temperature_K  Launch temperature [K]
     * @return P(d) [m^-1], 0 for d <= 0 or T <= 0.
     */
    inline double transportProbabilityDensity(double distance_m, double temperature_K) const {
        if (distance_m <= 0.0 || temperature_K <= 0.0) return 0.0;
        double sigma2 = constants::BOLTZMANN_K * temperature_K / constants::WATER_MOLECULAR_MASS;
        double sigma4 = sigma2 * sigma2;
        double xi = gravity_ * distance_m / (2.0 * sigma2);
        if (xi > 10.0) return 0.0;
        double prefactor = gravity_ * gravity_ * distance_m / (4.0 * sigma4);
        return prefactor * besselK0(xi);
    }
    
    /// P(d) times solid_angle (transportProbabilityDensity). Not a landing
    /// probability, which is hopAreaDensity(d) A. Not called in the tree.
    double transportProbabilityIntegrated(double distance_m, double solid_angle, double temperature_K) const;
    /// Flat-surface solid angle A / d^2 [sr] of a face of area A [m^2] at distance d [m],
    /// 0 for d <= 0. Not called in the tree.
    double calculateSolidAngle(double face_area, double distance) const;

    /// Fill the dense distance table (distance_cache_) unless it is valid and
    /// use_cache is true, then return buildTransportMatrix() in transport_matrix.
    void buildTransportMatrixOptimized(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<double>& face_areas,
        const std::vector<double>& temperatures,
        Eigen::SparseMatrix<double>& transport_matrix,
        bool use_cache);

    /**
     * @brief Transport matrix M (target row, source column) by angular shells, over all pairs.
     *
     * Each source bins every other face into shells of width
     * EXO_SHELL_WIDTH_FACTOR (default 2.5, accepted 0.1-10) times the mean
     * angular radius sqrt(A/pi)/R of the faces. A target's weight n(d) A_j is
     * multiplied by the continuous shell area over the summed face area in its
     * shell (ring-density correction), unless EXO_DISABLE_RING_CORR is nonzero.
     * Columns are scaled to sum to 1 - f_esc. A source with T <= 0 keeps all of
     * its mass (M_ii = 1). Uses constants::EUROPA_RADIUS.
     *
     * @param face_centers  Facet centers [m], body center at the origin
     * @param face_areas    Facet areas [m^2]
     * @param temperatures  Launch temperature of each facet [K]
     * @param threshold     Weights below it are dropped (before column scaling)
     * @return Sparse M, column sums printed by verifyMassConservation().
     */
    Eigen::SparseMatrix<double> buildTransportMatrix(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<double>& face_areas,
        const std::vector<double>& temperatures,
        double threshold = 1e-10) const;

    /// buildTransportMatrix() with pair angles from the pairwise DistanceCache
    /// (built on first use, O(N^2) memory) and, unless EXO_NO_CUTOFF is nonzero,
    /// sources skipping targets beyond their own xi_cutoff angle.
    Eigen::SparseMatrix<double> buildTransportMatrixCached(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<double>& face_areas,
        const std::vector<double>& temperatures,
        double threshold = 1e-10) const;

    /// True when the temperatures changed by more than the relative (default 5%)
    /// or absolute (default 2 K) threshold since the last rebuild, or on the first call.
    /// A true result records `temperatures` as the new reference.
    bool needsMatrixRebuild(const std::vector<double>& temperatures) const {
        return rebuild_controller_.needsRebuild(temperatures);
    }

    /// Make the next needsMatrixRebuild() return true.
    void forceMatrixRebuild() const { rebuild_controller_.forceRebuild(); }

    /// Print the rebuild and skip counts.
    void printRebuildStats() const { rebuild_controller_.printStats(); }

    /// Set the rebuild thresholds: relative change (fraction) and absolute change [K].
    void setRebuildThresholds(double relative, double absolute) {
        rebuild_controller_.setRelativeThreshold(relative);
        rebuild_controller_.setAbsoluteThreshold(absolute);
    }

    /// True when the pairwise DistanceCache has been built.
    bool isDistanceCacheBuilt() const { return optimized_cache_built_ && optimized_cache_.isValid(); }

    /// Memory held by the pairwise DistanceCache [bytes].
    size_t getDistanceCacheMemory() const { return optimized_cache_.memoryUsage(); }

    /// buildTransportMatrix() with neighbors from the spatial index within each
    /// source's xi_cutoff angle, so the cost is O(N k) for k neighbors per face.
    /// The last shell is cut at the cutoff angle in the ring-density correction.
    Eigen::SparseMatrix<double> buildTransportMatrixIndexed(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<double>& face_areas,
        const std::vector<double>& temperatures,
        double threshold = 1e-10) const;

    /**
     * @brief Transport matrix from the kernel at each pair, without angular shells.
     *
     * Neighbors within each source's xi_cutoff angle come from the spatial index.
     * Weights are n(d) A_j (hopAreaDensity) and each column is scaled to 1 - f_esc. If the
     * area-weighted row sums sum_i M_ji A_i / A_j spread by more than 0.02, an
     * area-weighted Sinkhorn iteration in float32 rescales rows and columns
     * toward sum_i M_ji A_i = A_j and column sums 1 - f_esc_i (at most 50
     * iterations, stopping when the spread is below 0.005 or both scale changes
     * are below 1e-4). The scale factors start from those of the previous build.
     * Entries below 1e-15 are dropped after scaling.
     *
     * @param face_centers  Facet centers [m], body center at the origin
     * @param face_areas    Facet areas [m^2]
     * @param temperatures  Launch temperature of each facet [K]
     * @param threshold     Weights below it are dropped (before column scaling)
     * @return Sparse M, target row and source column.
     */
    Eigen::SparseMatrix<double> buildTransportMatrixSmooth(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<double>& face_areas,
        const std::vector<double>& temperatures,
        double threshold = 1e-10) const;

    /// Skip the Sinkhorn area-bias correction in buildTransportMatrixSmooth.
    void setSkipSinkhorn(bool skip) { skip_sinkhorn_ = skip; }

    /**
     * @brief Deposition = M emission, without storing M.
     *
     * One pass over sources. Each source with T > 0 evaluates the kernel
     * n(d) A_j (hopAreaDensity) for its neighbors within the xi_cutoff angle (with a cosine
     * taper from 0.8 xi_cutoff to xi_cutoff) and its own disk weight, scales them
     * to sum to 1 - f_esc and scatters its emission into thread-local arrays.
     * It scatters a uniform emission e_i = A_i alongside (the calibration). The
     * deposition at face j is then multiplied by A_j / cal_j when any face
     * departs from 1 by more than 0.01 (row-bias correction, off with
     * EXO_DISABLE_BIAS_CORR=1), optionally smoothed (spatialSmoothingRadiusRad())
     * and rescaled to the total before correction. Memory is O(N) per thread.
     *
     * @param face_centers  Facet centers [m], body center at the origin
     * @param face_areas    Facet areas [m^2]
     * @param temperatures  Launch temperature of each facet [K]
     * @param emission      Emitted mass per time of each facet, usually [kg s^-1]
     * @param deposition    Deposited mass per time of each facet, same units (resized)
     * @param threshold     Weights n(d) A_j below it are dropped
     * @param options       Per-call options. The defaults give the full product.
     * @param totals        Optional mass totals of the call
     * @throws std::invalid_argument on a source mask of the wrong size, or a
     *         smoothing radius beyond the spatial index query radius.
     * @note The spatial index keeps the query radius of its first build. A
     *       later call with hotter sources is truncated at that radius (with a
     *       warning) unless options.private_index_if_needed is set.
     */
    void computeTransportProduct(
        const std::vector<std::array<double, 3>>& face_centers,
        const std::vector<double>& face_areas,
        const std::vector<double>& temperatures,
        const std::vector<double>& emission,
        std::vector<double>& deposition,
        double threshold = 1e-10,
        const TransportCallOptions& options = TransportCallOptions(),
        TransportTotals* totals = nullptr) const;

    /**
     * @brief The correction step of computeTransportProduct applied to raw sums.
     *
     * Row-bias correction from the calibration sums, then the global mass fix.
     * Must match the correction in computeTransportProduct.
     *
     * @param face_areas   Facet areas [m^2]
     * @param raw          Raw deposition
     * @param calibration  Calibration sums of the same call or operator
     * @param deposition   Corrected deposition (overwritten)
     * @return max_j |A_j / cal_j - 1|.
     * @throws std::invalid_argument if spatial smoothing is on.
     */
    static double finalizeTransport(const std::vector<double>& face_areas,
                                    const std::vector<double>& raw,
                                    const std::vector<double>& calibration,
                                    std::vector<double>& deposition);

    /**
     * @brief Area-weighted average of a per-face scalar over a cap.
     *
     * output_j = sum_k x_k A_k / sum_k A_k over face j and the faces within
     * smooth_radius_rad of it (spatial-index neighbors). Callers pass
     * spatialSmoothingRadiusRad(), which is 0 unless EXO_DEP_SMOOTH_DEG is set.
     *
     * @param face_areas         Facet areas [m^2]
     * @param input              Per-face values
     * @param output             Smoothed values (resized). A copy of input when the
     *                           radius is <= 0 or the spatial index is not built.
     * @param smooth_radius_rad  Cap radius [rad]
     * @throws std::invalid_argument if the radius exceeds the spatial index query radius.
     */
    void smoothField(
        const std::vector<double>& face_areas,
        const std::vector<double>& input,
        std::vector<double>& output,
        double smooth_radius_rad = 0.0) const;

    /// True when the spatial index has been built.
    bool isSpatialIndexBuilt() const { return spatial_index_built_; }

    /// Memory held by the spatial index [bytes].
    size_t getSpatialIndexMemory() const { return spatial_index_.memoryUsage(); }

    /// Print the spatial index cell statistics.
    void printSpatialIndexStats() const { spatial_index_.printStatistics(); }

    /// Body radius [m].
    double bodyRadius() const { return body_radius_; }
};

/**
 * @brief Ballistic transport operator for one uniform launch temperature.
 *
 * The sputtered H2O is launched from every source at the same temperature on
 * fixed geometry, so everything computeTransportProduct derives from the
 * kernel is the same for the whole run: each source's normalization
 * (1 - f_esc over the sum of its weights), its self weight, and the calibration
 * sums behind the row-bias correction. This class computes them once and
 * replaces the per-pair kernel evaluation and spatial-index query by a lookup
 * in a table of the same kernel on a uniform angle grid. Only the source vector
 * changes between applications.
 *
 * At the same temperature for every source it matches computeTransportProduct
 * in the neighbor set (every j != i with float cos(theta_ij) >= float
 * cos(theta_cutoff), from the same float unit vectors), the angle (FastAcos of
 * the same float cosine), the self weight (hopSelfFraction), the
 * escape share, the threshold, the normalization and the calibration. The one
 * approximation is linear interpolation of n(R theta) times the taper in theta.
 * Its largest relative error against direct evaluation is computed at build
 * (tableMaxRelError()). Each source still scatters 1 - f_esc of its emission,
 * because its normalization comes from the same tabulated weights. The caller
 * applies the row-bias correction and the global mass fix (finalizeTransport)
 * to the raw sums, as for a direct call.
 *
 * Products are evaluated per target face, each output a sum over sources in a
 * fixed order, so the result does not depend on the thread count. Memory is
 * O(N) plus the table.
 */
class FixedKernelTransportOperator {
public:
    /**
     * @brief Build the operator for one launch temperature.
     *
     * @param face_centers        Facet centers [m], body center at the origin
     * @param face_areas          Facet areas [m^2]
     * @param temperature_K       Launch temperature of every source [K], > 0
     * @param apply_jeans_escape  Remove the escaping share (see TransportCallOptions)
     * @param body_radius         Body radius of the transport [m]
     * @param threshold           Per-pair weight floor of computeTransportProduct
     *                            (1e-10 through ExosphereModel)
     * @throws std::invalid_argument on an empty mesh, an area size mismatch or T <= 0.
     */
    void build(const std::vector<std::array<double, 3>>& face_centers,
               const std::vector<double>& face_areas,
               double temperature_K, bool apply_jeans_escape,
               double body_radius, double threshold);

    /// True after a successful build().
    bool built() const { return n_ > 0; }
    /// True when the operator was built for this face count, temperature, Jeans
    /// option and the current EXO_XI_CUTOFF.
    bool matches(size_t n, double temperature_K, bool apply_jeans_escape) const {
        return n_ == n && temperature_K_ == temperature_K && apply_jeans_ == apply_jeans_escape &&
               xi_cutoff_ == currentXiCutoff();
    }

    /**
     * @brief Raw (uncorrected) deposition, as computeTransportProduct with options.raw.
     *
     * raw_j = sum over selected sources i != j of e_i norm_i K(theta_ij) A_j,
     * plus e_j norm_j self_j when j is selected.
     *
     * @param emission  Emission per face. May be negative (a difference of two source fields).
     * @param mask      Optional source selection, (*mask)[i] != 0 selects source i
     * @param raw       Raw deposition per face (resized)
     * @param totals    Optional totals, with the conventions of computeTransportProduct for e_i > 0
     * @throws std::invalid_argument on a size mismatch.
     */
    void applyRaw(const std::vector<double>& emission, const std::vector<char>* mask,
                  std::vector<double>& raw, TransportTotals* totals = nullptr) const;

    /// Calibration sums: the raw deposition of a uniform emission e_i = A_i.
    const std::vector<double>& calibration() const { return calibration_; }

    /// Memory held by the tables and per-face arrays [bytes].
    size_t memoryBytes() const;
    /// Wall time of the last build [s].
    double buildSeconds() const { return build_seconds_; }
    /// Largest relative interpolation error of the kernel table (see build()).
    double tableMaxRelError() const { return table_max_rel_err_; }
    /// Number of kernel table nodes.
    size_t tableNodes() const { return table_.size(); }
    /// Launch temperature of the build [K].
    double temperatureK() const { return temperature_K_; }
    /// Number of applyRaw() calls since the build.
    long long applications() const { return applications_; }

    /// EXO_XI_CUTOFF in (1, 100), else 15, parsed as computeTransportProduct parses it.
    static double currentXiCutoff();

private:
    // Tabulated kernel weight at float cosine c, without the target's area.
    // 0 where computeTransportProduct skips the pair on the kernel alone.
    inline double kernelAt(float c) const;

    size_t n_ = 0;
    double temperature_K_ = 0.0;                // [K]
    bool apply_jeans_ = false;
    double xi_cutoff_ = 0.0;
    double threshold_ = 0.0;
    double escape_frac_ = 0.0;
    float cos_cutoff_ = -1.0f;
    static constexpr int kAcosCells = 65536;    // FastAcos::TABLE_SIZE
    std::vector<double> acos_tbl_;              // FastAcos's values
    int table_cells_ = 0;
    double inv_h_ = 0.0;                        // table nodes per radian
    std::vector<double> table_;                 // kernel at theta_k = k / inv_h_
    std::vector<float> ux_, uy_, uz_;           // unit face centers, as in the spatial index
    // Per face: area [m^2], self (cap) weight, and (1 - f_esc) over the sum of weights
    std::vector<double> area_, self_w_, norm_;
    std::vector<double> calibration_;
    double build_seconds_ = 0.0;
    double table_max_rel_err_ = 0.0;
    mutable long long applications_ = 0;
};

/// Per-face state of the exosphere model. All vectors have one entry per face.
struct ExosphereState {
    std::vector<double> vapor_pressure;      // saturation vapor pressure [Pa]
    std::vector<double> vapor_density;       // saturation vapor mass density [kg m^-3]
    std::vector<double> thermal_velocity;    // mean molecular speed [m s^-1]
    std::vector<double> emission_flux;       // sublimation, 0 where no ice [kg m^-2 s^-1]
    std::vector<double> deposition_flux;     // [kg m^-2 s^-1]
    std::vector<double> net_flux;           // deposition minus emission [kg m^-2 s^-1]
    std::vector<double> accumulated_mass;    // ice mass per area [kg m^-2]
    std::vector<double> ice_thickness;      // accumulated_mass / ICE_DENSITY [m]
    std::vector<double> escape_flux;        // emission x escape share [kg m^-2 s^-1]

    explicit ExosphereState(size_t num_faces) {
        vapor_pressure.resize(num_faces, 0.0);
        vapor_density.resize(num_faces, 0.0);
        thermal_velocity.resize(num_faces, 0.0);
        emission_flux.resize(num_faces, 0.0);
        deposition_flux.resize(num_faces, 0.0);
        net_flux.resize(num_faces, 0.0);
        accumulated_mass.resize(num_faces, 0.0);
        ice_thickness.resize(num_faces, 0.0);
        escape_flux.resize(num_faces, 0.0);
    }

    /// ice_thickness = accumulated_mass / ICE_DENSITY.
    void updateIceThickness() {
        for (size_t i = 0; i < ice_thickness.size(); ++i) {
            ice_thickness[i] = accumulated_mass[i] / constants::ICE_DENSITY;
        }
    }
};

/**
 * @brief Per-face water-ice budget: sublimation, ballistic transport, escape.
 *
 * Each step, updateTemperatures() sets the emission E_i of every face that
 * holds ice and its escape flux. evolveTimeStep() transports E_i A_i with
 * BallisticTransport, sets the deposition flux D_i, and advances the ice mass
 * per area by explicit Euler, m_i <- max(0, m_i + (D_i - E_i) dt).
 */
class ExosphereModel {
private:
    size_t num_faces_;
    std::shared_ptr<ExosphereState> state_;
    std::unique_ptr<BallisticTransport> transport_;

    std::vector<std::array<double, 3>> face_centers_;  // [m]
    std::vector<double> face_areas_;                   // [m^2]
    std::unique_ptr<FixedKernelTransportOperator> fixed_op_;  // cached sputter operator
    std::vector<double> face_latitudes_;               // [deg]
    std::vector<double> face_longitudes_;              // [deg], atan2(y, x)

    Eigen::SparseMatrix<double> transport_matrix_;     // target row, source column
    bool transport_matrix_valid_;

    // Settings of the implicit solvers. time_step_ is not read.
    double time_step_;              // [s]
    double convergence_threshold_;
    int max_iterations_;

    // Running totals [kg] since the last initialization of the ice
    double total_mass_sublimated_;
    double total_mass_deposited_;
    double total_mass_escaped_;
    // Last arguments of setLatitudinalIceDistribution [m]. Not read.
    double initial_equatorial_thickness_;
    double initial_polar_thickness_;

    bool verbose_ = true;
    // Skip the transport matrix build in updateTemperatures()
    bool skip_matrix_rebuild_ = false;

    // Temperatures of the last updateTemperatures() call [K], used by the
    // matrix-free transport in evolveTimeStep()
    std::vector<double> last_temperatures_;

public:
    /// Model for num_faces faces, each with a uniform 1 mm ice layer
    /// (0.917 kg m^-2). Call setMeshGeometry() before any transport.
    explicit ExosphereModel(size_t num_faces);
    ~ExosphereModel() = default;

    /// Set the ice mass per area of every face [kg m^-2] and print statistics.
    /// Resets the running totals.
    /// @throws std::invalid_argument on a size mismatch or a negative or non-finite value.
    void setInitialIceDistribution(const std::vector<double>& initial_mass);
    /// Ice thickness h_eq + (h_pole - h_eq) sin^2(latitude) [m], then mass
    /// h ICE_DENSITY, with statistics printed. Resets the running totals.
    /// @throws std::invalid_argument if either thickness is negative or both are 0.
    void setLatitudinalIceDistribution(double equatorial_thickness = 1e-4, 
                                       double polar_thickness = 1e-3);

    /// Read one ice mass per area [kg m^-2] per line (lines starting with '#'
    /// are skipped) and apply it with setInitialIceDistribution().
    /// @throws std::runtime_error if the file cannot be read or has the wrong count.
    void setInitialIceDistribution(const std::string& filename);
    /// Write the ice mass per area of every face [kg m^-2] in the format read
    /// by setInitialIceDistribution(const std::string&).
    void exportIceDistribution(const std::string& filename) const;

    /// Set facet centers [m] (body center at the origin) and areas [m^2], and
    /// compute latitudes and longitudes.
    void setMeshGeometry(const std::vector<std::array<double, 3>>& face_centers,
                        const std::vector<double>& face_areas);
    /// Planetocentric latitude asin(z/r) and longitude atan2(y, x) of each
    /// face center [deg].
    void calculateFaceCoordinates();

    /**
     * @brief Set the sublimation and escape fluxes for new surface temperatures.
     *
     * For every face: vapor pressure, vapor density and mean speed, emission
     * E = rho_v vbar / 4 where accumulated_mass > 0 (else 0), and escape flux
     * E calculateEscapeFraction(T). The temperatures are kept for evolveTimeStep().
     * A transport matrix is built only with EXO_USE_MATRIX=1, since its storage
     * grows as N^2, and not when skip_matrix_rebuild_ is set. The build then
     * uses buildTransportMatrixSmooth (EXO_USE_SMOOTH_KERNEL=0 selects the
     * shell builders, EXO_NO_CACHE=1 the uncached one) and is skipped while the
     * temperatures change less than the rebuild thresholds (EXO_NO_ADAPTIVE=1
     * rebuilds every time).
     *
     * @param temperatures  Surface temperature of every face [K]
     * @throws std::runtime_error on a size mismatch.
     */
    void updateTemperatures(const std::vector<double>& temperatures);
    /// Build the matrix with buildTransportMatrixOptimized() if it is not valid
    /// or force_rebuild is true. Temperatures are recovered from the stored
    /// mean speeds, T = pi m vbar^2 / (8 k).
    void updateTransportMatrix(bool force_rebuild = false);

    /**
     * @brief Advance the ice mass by one explicit Euler step.
     *
     * Transports E_i A_i with computeTransportProduct (or, before any
     * updateTemperatures() call, with the stored matrix), sets
     * D_i = deposition_i / A_i and net = D_i - E_i, and updates
     * m_i <- max(0, m_i + net dt). Adds the step's emission, deposition and
     * escape to the running totals and warns when |E - D - X| / E > 1e-3 over
     * the whole body, with X the summed escape flux.
     *
     * @param dt  Time step [s]
     * @note The floor at 0 is applied after the emission has been transported,
     *       so a face that emits more than it holds adds mass to the total.
     */
    void evolveTimeStep(double dt);
    /// evolveTimeStep() n_steps times, with a progress line every 10 steps.
    void evolveMultipleSteps(double dt, int n_steps);

    /// Iterate f <- M^T f from f = emission_flux until the relative change is
    /// below tolerance, then set net_flux = f - emission_flux. Not called in the tree.
    void solveSteadyState(int max_iterations = 1000, double tolerance = 1e-6);
    /// Solve (I - dt M^T) m_new = m + dt E A with BiCGSTAB, then set
    /// net_flux = (m_new - m) / (dt A) and accumulated_mass = m_new. Not called in the tree.
    void solveMatrixEquation(double dt);
    /// Calls solveMatrixEquation(). Not called in the tree.
    void solveImplicitEuler(double dt);

    /// Print the current global emission, deposition and escape rates [kg s^-1],
    /// the total ice mass [kg] and |E - D - X|.
    void calculateMassBalance();
    /// Ice mass [kg] in n_bins equal latitude bins from -90 to 90 deg.
    /// lat_bins receives the bin centers [deg].
    void calculateLatitudinalDistribution(std::vector<double>& lat_bins,
                                         std::vector<double>& mass_bins,
                                         int n_bins = 18);

    /// Write the per-face state as comma-separated text, one face per line.
    void exportState(const std::string& filename) const;
    /// Write the transport matrix entries above 1e-12 as (row, column, value) text.
    void exportTransportMatrix(const std::string& filename) const;
    /// Write the running totals and the polar, mid-latitude and equatorial ice mass.
    void exportStatistics(const std::string& filename) const;

    const ExosphereState& getState() const { return *state_; }
    ExosphereState& getMutableState() { return *state_; }
    const Eigen::SparseMatrix<double>& getTransportMatrix() const { return transport_matrix_; }
    
    /// Time step [s] (stored, not read).
    void setTimeStep(double dt) { time_step_ = dt; }
    /// Relative tolerance of the BiCGSTAB solve in solveMatrixEquation().
    void setConvergenceThreshold(double tol) { convergence_threshold_ = tol; }
    /// Iteration cap of the BiCGSTAB solve in solveMatrixEquation().
    void setMaxIterations(int max_iter) { max_iterations_ = max_iter; }

    /// Running totals since the last ice initialization [kg].
    double getTotalMassSublimated() const { return total_mass_sublimated_; }
    double getTotalMassDeposited() const { return total_mass_deposited_; }
    double getTotalMassEscaped() const { return total_mass_escaped_; }

    /// Print the transport matrix build messages in updateTemperatures().
    void setVerbose(bool verbose) { verbose_ = verbose; }
    bool isVerbose() const { return verbose_; }

    /// Skip the transport matrix build in updateTemperatures(), for callers
    /// that need only the fluxes.
    void setSkipMatrixRebuild(bool skip) { skip_matrix_rebuild_ = skip; }
    bool isSkipMatrixRebuild() const { return skip_matrix_rebuild_; }

    /// Skip the Sinkhorn area-bias correction in buildTransportMatrixSmooth.
    void setSkipSinkhorn(bool skip) { if (transport_) transport_->setSkipSinkhorn(skip); }

    /// BallisticTransport::computeTransportProduct on this model's mesh, with a
    /// weight threshold of 1e-10.
    void computeTransportProduct(
        const std::vector<double>& temperatures,
        const std::vector<double>& emission,
        std::vector<double>& deposition,
        const TransportCallOptions& options = TransportCallOptions(),
        TransportTotals* totals = nullptr);

    /**
     * @brief The fixed-temperature transport operator of the sputtered H2O.
     *
     * Built on first use and reused while the temperature, the Jeans option and
     * EXO_XI_CUTOFF are unchanged. A change rebuilds it with a warning.
     *
     * @param temperature_K       Launch temperature [K]
     * @param apply_jeans_escape  Remove the escaping share
     * @return The operator, owned by this model. A later call with another
     *         temperature, Jeans option or EXO_XI_CUTOFF rebuilds it in place.
     */
    const FixedKernelTransportOperator& fixedKernelOperator(double temperature_K, bool apply_jeans_escape);
    /// The operator if it has been built, else nullptr. Never builds.
    const FixedKernelTransportOperator* builtFixedKernelOperator() const {
        return (fixed_op_ && fixed_op_->built()) ? fixed_op_.get() : nullptr;
    }

    /// BallisticTransport::finalizeTransport with this model's face areas.
    double finalizeTransport(const std::vector<double>& raw, const std::vector<double>& calibration,
                             std::vector<double>& deposition) const {
        return BallisticTransport::finalizeTransport(face_areas_, raw, calibration, deposition);
    }

    /// BallisticTransport::smoothField with this model's face areas and the
    /// transport's spatial index. Copies input to output if there is no transport.
    void smoothField(
        const std::vector<double>& input,
        std::vector<double>& output,
        double smooth_radius_rad = 0.0);

    /// True for each face with accumulated_mass > 0.
    std::vector<bool> getIcePresenceMask() const {
        std::vector<bool> mask(num_faces_);
        for (size_t i = 0; i < num_faces_; ++i) {
            mask[i] = (state_->accumulated_mass[i] > 0.0);
        }
        return mask;
    }
    
    /// Total ice mass on the surface, sum_i m_i A_i [kg].
    double getTotalIceMass() const {
        double total = 0.0;
        for (size_t i = 0; i < num_faces_; ++i) {
            total += state_->accumulated_mass[i] * face_areas_[i];
        }
        return total;
    }
};

} // namespace exosphere
} // namespace ptm

#endif // EXOSPHERE_PHYSICS_H