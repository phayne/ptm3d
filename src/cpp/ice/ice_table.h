/**
 * @file ice_table.h
 * @brief Ice-stability depth from the time-mean sublimation rate at each depth
 *        (flux criterion), and an older solver from mean and maximum surface
 *        temperatures.
 *
 * Water ice sublimates at the Hertz-Knudsen number flux
 * E(T) = p_v(T) / sqrt(2 pi mu k_B T) [m^-2 s^-1], with the vapor pressure from
 * the Clausius-Clapeyron relation at constant latent heat,
 * p_v = p_t exp(-(L mu / k_B)(1/T - 1/T_t)), p_t = 611.657 Pa, T_t = 273.16 K.
 * mu E is the mass flux [kg m^-2 s^-1].
 */
#ifndef ICE_TABLE_H
#define ICE_TABLE_H

#include <vector>
#include <cstddef>
#include <string>

namespace ice {

/**
 * @brief Per-face, per-layer sums of the sublimation rate E(T(z, t)) over the
 *        integration window.
 *
 * The thermal solvers add E at every node of every face at each sample time.
 * <E(z)> = sum_E / n_samples is then the time mean of the rate, not the rate
 * at the mean temperature. Terms whose exponential factor is below the
 * smallest normal float32 (T below about 55.9 K) are not added, so a node
 * colder than that through the whole window has a sum of 0. The layout
 * is layer-major, sum_E[layer * n_faces + face], the coalesced write order of
 * the OpenCL kernel.
 */
struct IceStabilityAccumulator {
    // Sums of E [m^-2 s^-1], float32 as in the GPU buffer. Allocated only when
    // the ice products are requested (about 1 GB for 4.8 million faces and 50 layers).
    std::vector<float>  sum_E;
    int                 n_faces  = 0;
    int                 n_layers = 0;
    // Number of samples in each sum, set by the host after the integration
    int                 n_samples = 0;
    // Node depths of the thermal grid [m], copied from the thermal Profile after the solve
    std::vector<double> z;

    /// Size and zero the sums and the depth grid
    void allocate(int faces, int layers) {
        n_faces  = faces;
        n_layers = layers;
        sum_E.assign(static_cast<std::size_t>(faces) * layers, 0.0f);
        z.assign(layers, 0.0);
        n_samples = 0;
    }
    /// True when the sums hold samples and the sizes agree
    bool ready() const {
        return !sum_E.empty() && n_samples > 0
            && static_cast<std::size_t>(n_faces) * n_layers == sum_E.size()
            && static_cast<int>(z.size()) == n_layers;
    }
};

/**
 * @brief Ice-stability depth of each face from a finalized accumulator (flux criterion).
 *
 * A face is stable at the surface (depth 0) when the free sublimation of
 * exposed ice, time-averaged over the window, is at most J0: mu <E(0)> <= J0.
 * Otherwise its stability depth is the smallest z at which the vapor loss
 * through the dry layer above, J(z) = mu ell <E(z)> / (2 z), falls to J0
 * (Schorghofer and Taylor, 2007, Eq. 11). Between nodes <E> is interpolated
 * linearly in log <E> and the crossing is found by bisection. J(z) holds only
 * for z much larger than ell and diverges as z -> 0, which is why the surface
 * is decided by the separate test. When no node satisfies the criterion the
 * depth is z_cap (right-censored: deeper than the column, or absent).
 *
 * J0 = 3e-14 kg m^-2 s^-1 is 947 kg m^-2 Gyr^-1, about 1 m of ice per Gyr at
 * 917 kg m^-3, the free sublimation of bare ice at 114.4 K. The criterion of
 * Schorghofer and Taylor (2007) and Paige et al. (2010) is
 * 1 kg m^-2 Gyr^-1 = 3.17e-17 kg m^-2 s^-1, about 1 mm of ice per Gyr, bare
 * ice at 101.3 K (see iceThresholdSummary()).
 *
 * @param acc         Accumulator with n_samples > 0
 * @param J0_kgm2s    Loss threshold J0 [kg m^-2 s^-1], > 0
 * @param l_m         Transport length ell, the grain hop length or pore size [m], > 0
 * @param z_max_m     Largest depth returned [m]. <= 0 uses the deepest node of acc.z.
 * @param use_openmp  Parallelize over faces when built with OpenMP
 * @return Depth per face [m], 0 at the surface and z_cap where not stable in
 *         the column. Empty when acc is not ready or J0 or l_m is not positive
 *         and finite. Callers treat an empty result as fatal.
 */
std::vector<float>
computeIceStabilityDepths(const IceStabilityAccumulator& acc,
                          double J0_kgm2s = 3.0e-14,
                          double l_m      = 75.0e-6,
                          double z_max_m  = -1.0,
                          bool   use_openmp = true);

/**
 * @brief Free-sublimation mass flux mu E(T) of bare water ice [kg m^-2 s^-1].
 *
 * Uses the constants of the solvers' accumulators (the sublimation-rate
 * accumulator of thermal_kernels.cl), in double precision. 0 for T <= 0.
 *
 * @param T_K  Temperature [K]
 */
double sublimationMassFlux(double T_K);

/// Temperature [K] at which bare ice sublimates at J0_kgm2s, by bisection on [10, 400] K.
/// NaN for J0 <= 0.
double surfaceStabilityTemperature(double J0_kgm2s);

/// One line stating J0 in physical units for logs and provenance, e.g. "J0 = 3e-14 kg m^-2 s^-1 =
/// 947 kg m^-2 Gyr^-1 (1.03 m of ice per Gyr at 917 kg m^-3, bare ice at 114.4 K)"
std::string iceThresholdSummary(double J0_kgm2s);

constexpr double kWaterMoleculeMassKg = 2.99e-26;   // Water molecule mass mu [kg], as in the accumulators
constexpr double kSecondsPerGyr = 1.0e9 * 365.25 * 86400.0;  // 1 Gyr of Julian years [s]
constexpr double kIceDensity    = 917.0;   // Ice density [kg m^-3], to state losses as a thickness

/**
 * @brief Ice-stability depth from mean and maximum surface temperatures.
 *
 * The temperature at depth is modeled as T(z) = Tavg + (Tmax - Tavg) exp(-z/zs)
 * + (Q/k) z, and Newton iteration finds the depth at which
 * mu l E(T(z)) / (2 z) = J0. Not called by the engine. It follows the Python
 * module ptm_ice/ice_table_vectorized.py.
 *
 * @param Tavg, Tmax  Mean and maximum surface temperature per element [K], equal lengths
 * @param J0          Loss threshold [kg m^-2 s^-1]
 * @param delta       Convergence tolerance on the Newton step [m]
 * @param z0          Starting depth [m]
 * @param l           Transport length [m]
 * @param zs          e-folding depth of the temperature amplitude [m]
 * @param Q           Interior heat flow [W m^-2]
 * @param k           Thermal conductivity [W m^-1 K^-1]
 * @param max_iter    Iteration limit
 * @param z_min, z_max  Bounds applied to each iterate [m]
 * @param iterations  If not null, receives the iteration count per element
 * @param use_openmp  Parallelize when built with OpenMP
 * @return Depth per element [m]. NaN where Tavg > Tmax, where T(z) is not
 *         positive, where the derivative vanishes or where the iteration does
 *         not converge. Empty when the input lengths differ.
 */
std::vector<double> computeIceDepths(const std::vector<double>& Tavg,
                                     const std::vector<double>& Tmax,
                                     double J0,
                                     double delta = 1e-4,
                                     double z0 = 0.0,
                                     double l = 100e-6,
                                     double zs = 0.1,
                                     double Q = 0.02,
                                     double k = 1e-3,
                                     int    max_iter = 200,
                                     double z_min = 0.0,
                                     double z_max = 5.0,
                                     std::vector<int>* iterations = nullptr,
                                     bool   use_openmp = true);

/**
 * @brief computeIceDepths() on raw arrays of length N, writing the depths to depths_out.
 *
 * @param Tavg, Tmax      Mean and maximum surface temperature per element [K], N values each
 * @param N               Number of elements
 * @param J0              Loss threshold [kg m^-2 s^-1]
 * @param depths_out      Receives N depths [m], NaN where computeIceDepths() gives NaN
 * @param iterations_out  If not null, receives N iteration counts
 * @param delta, z0, l, zs, Q, k, max_iter, z_min, z_max, use_openmp  As for computeIceDepths()
 * @return 1 if Tavg, Tmax or depths_out is null, otherwise 0.
 */
int computeIceDepthsRaw(const double* Tavg,
                        const double* Tmax,
                        std::size_t N,
                        double J0,
                        double* depths_out,
                        int* iterations_out = nullptr,
                        double delta = 1e-4,
                        double z0 = 0.0,
                        double l = 100e-6,
                        double zs = 0.1,
                        double Q = 0.02,
                        double k = 1e-3,
                        int    max_iter = 200,
                        double z_min = 0.0,
                        double z_max = 5.0,
                        bool   use_openmp = true);

} // namespace ice

#endif // ICE_TABLE_H
