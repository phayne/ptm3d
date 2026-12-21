/**
 * @file ice_table.cpp
 * @brief Ice-stability depth solvers and the sublimation flux of bare ice.
 */

#include "ice_table.h"
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ice {

namespace {
    // Constants of computeIceDepths, the same as in ptm_ice/ice_table_vectorized.py
    constexpr double MU  = kWaterMoleculeMassKg;  // Mass of a water molecule [kg]
    constexpr double KB  = 1.38e-23;      // Boltzmann constant [J K^-1], rounded
    constexpr double TT  = 273.16;        // Triple-point temperature [K]
    constexpr double PT  = 611.657;       // Triple-point pressure [Pa]
    constexpr double L   = 2.834e6;       // Latent heat of sublimation [J kg^-1]
    constexpr double A   = 6.21e23;       // (2 pi k_B mu)^(-1/2) [kg^-1 m^-1 s K^1/2]

    /// Saturation vapor pressure of water ice [Pa] at T [K]
    inline double water_psat(double T) {
        // Clausius-Clapeyron at constant L, L mu / k_B = 6140.3 K [Pa]
        return PT * std::exp(-L * MU / KB * (1.0 / T - 1.0 / TT));
    }
}

int computeIceDepthsRaw(const double* Tavg,
                        const double* Tmax,
                        std::size_t N,
                        double J0,
                        double* depths_out,
                        int* iterations_out,
                        double delta,
                        double z0,
                        double l,
                        double zs,
                        double Q,
                        double k,
                        int    max_iter,
                        double z_min,
                        double z_max,
                        bool   use_openmp) {
    if(!Tavg || !Tmax || !depths_out) return 1;
    if(N == 0) return 0;

    const double nanv = std::numeric_limits<double>::quiet_NaN();

    // Newton iteration on f(z) = 2 z J0 / (mu l) - E(T(z)), whose root is
    // mu l E / (2 z) = J0. The OpenMP and serial loops are the same.
    #ifdef _OPENMP
    if(use_openmp) {
        #pragma omp parallel for schedule(static)
        for(std::size_t i = 0; i < N; ++i) {
            double Ta = Tavg[i];
            double Tx = Tmax[i];
            if(Ta > Tx) {
                depths_out[i] = nanv;
                if(iterations_out) iterations_out[i] = 0;
                continue;
            }
            double z = z0;
            double dT = Tx - Ta;
            int iter = 0;
            double dz = delta * 10.0;
            while(std::fabs(dz) > delta && iter < max_iter) {
                // T(z) = Tavg + (Tmax - Tavg) exp(-z/zs) + (Q/k) z
                double T = Ta + dT * std::exp(-z / zs) + (Q / k) * z;
                if(!(T > 0.0) || std::isnan(T)) { z = nanv; break; }
                double pv = water_psat(T);
                double f  = 2.0 * z * J0 / (MU * l) - A * pv * std::pow(T, -0.5);
                double F4 = -dT / zs * std::exp(-z / zs) + Q / k; // dT/dz
                double F3 = L * MU / KB * std::pow(T, -2.0) * pv * F4; // dp_v/dz
                double fp = 2.0 * J0 / (MU * l)
                          - A * std::pow(T, -0.5) * F3
                          - 0.5 * pv * A * std::pow(T, -1.5) * F4;
                if(std::fabs(fp) < 1e-14) { z = nanv; break; }
                dz = -f / fp;
                z += dz;
                if(z < z_min) z = z_min;
                if(z > z_max) z = z_max;
                ++iter;
            }
            if(std::fabs(dz) > delta) {
                z = nanv; // no convergence in max_iter steps
            }
            depths_out[i] = z;
            if(iterations_out) iterations_out[i] = iter;
        }
        return 0;
    }
    #endif

    // Serial loop, as above
    for(std::size_t i = 0; i < N; ++i) {
        double Ta = Tavg[i];
        double Tx = Tmax[i];
        if(Ta > Tx) {
            depths_out[i] = nanv;
            if(iterations_out) iterations_out[i] = 0;
            continue;
        }
        double z = z0;
        double dT = Tx - Ta;
        int iter = 0;
        double dz = delta * 10.0;
        while(std::fabs(dz) > delta && iter < max_iter) {
            double T = Ta + dT * std::exp(-z / zs) + (Q / k) * z;
            if(!(T > 0.0) || std::isnan(T)) { z = nanv; break; }
            double pv = water_psat(T);
            double f  = 2.0 * z * J0 / (MU * l) - A * pv * std::pow(T, -0.5);
            double F4 = -dT / zs * std::exp(-z / zs) + Q / k;
            double F3 = L * MU / KB * std::pow(T, -2.0) * pv * F4;
            double fp = 2.0 * J0 / (MU * l)
                      - A * std::pow(T, -0.5) * F3
                      - 0.5 * pv * A * std::pow(T, -1.5) * F4;
            if(std::fabs(fp) < 1e-14) { z = nanv; break; }
            dz = -f / fp;
            z += dz;
            if(z < z_min) z = z_min;
            if(z > z_max) z = z_max;
            ++iter;
        }
        if(std::fabs(dz) > delta) {
            z = nanv;
        }
        depths_out[i] = z;
        if(iterations_out) iterations_out[i] = iter;
    }
    return 0;
}

std::vector<double> computeIceDepths(const std::vector<double>& Tavg,
                                     const std::vector<double>& Tmax,
                                     double J0,
                                     double delta,
                                     double z0,
                                     double l,
                                     double zs,
                                     double Q,
                                     double k,
                                     int    max_iter,
                                     double z_min,
                                     double z_max,
                                     std::vector<int>* iterations,
                                     bool   use_openmp) {
    if(Tavg.size() != Tmax.size()) {
        return std::vector<double>();
    }
    std::size_t N = Tavg.size();
    std::vector<double> depths(N);
    int* it_ptr = nullptr;
    if(iterations) {
        iterations->assign(N, 0);
        it_ptr = iterations->data();
    }
    computeIceDepthsRaw(Tavg.data(), Tmax.data(), N, J0, depths.data(), it_ptr,
                        delta, z0, l, zs, Q, k, max_iter, z_min, z_max, use_openmp);
    return depths;
}

std::vector<float>
computeIceStabilityDepths(const IceStabilityAccumulator& acc,
                          double J0_kgm2s,
                          double l_m,
                          double z_max_m,
                          bool   use_openmp) {
    std::vector<float> out;
    if (!acc.ready()) return out;
    if (!(J0_kgm2s > 0.0) || !std::isfinite(J0_kgm2s) || !(l_m > 0.0) || !std::isfinite(l_m))
        return out;
    const int F = acc.n_faces;
    const int L = acc.n_layers;
    const double inv_N = 1.0 / static_cast<double>(acc.n_samples);
    const double prefactor = 0.5 * MU * l_m / J0_kgm2s;  // J(z) = J0 at z = (mu l / (2 J0)) <E(z)>
    const double z_cap = (z_max_m > 0.0) ? z_max_m : acc.z.back();
    out.assign(static_cast<std::size_t>(F), 0.0f);

    auto solve_face = [&](int f) {
        // The depth is the smallest z with g(z) = z - (mu l / (2 J0)) <E(z)> >= 0.
        // Nodes are walked from the surface down and the first node with
        // g >= 0 brackets the crossing with the node above it. g is not
        // monotonic where the mean temperature rises with depth, and then only
        // this first crossing is found.

        // Surface test: exposed ice is stable when mu <E(0)> <= J0. The
        // overburden flux diverges as z -> 0 and cannot decide the surface.
        double E0 = acc.sum_E[0 * F + f] * inv_N;
        if (!(E0 > 0.0) || MU * E0 <= J0_kgm2s) { out[f] = 0.0f; return; }
        double rhs0 = prefactor * E0;          // Depth that balances the surface rate
        if (rhs0 <= acc.z[0]) {
            out[f] = static_cast<float>(acc.z[0]);
            return;
        }
        for (int i = 1; i < L; ++i) {
            double Ei = acc.sum_E[static_cast<std::size_t>(i) * F + f] * inv_N;
            double rhs_i = (Ei > 0.0) ? prefactor * Ei : 0.0;
            // g(z_i) >= 0
            if (acc.z[i] >= rhs_i) {
                // Crossing between nodes i-1 and i. log <E> is linear in z there.
                double zlo = acc.z[i-1], zhi = acc.z[i];
                double Elo = acc.sum_E[static_cast<std::size_t>(i-1) * F + f] * inv_N;
                double Ehi = Ei;
                // 8 bisections leave an interval of 1/256 of the node spacing
                for (int k = 0; k < 8; ++k) {
                    double zmid = 0.5 * (zlo + zhi);
                    double t = (zmid - acc.z[i-1]) / std::max(1e-30, acc.z[i] - acc.z[i-1]);
                    double logE_lo = std::log(std::max(1e-300, Elo));
                    double logE_hi = std::log(std::max(1e-300, Ehi));
                    double logE = logE_lo + t * (logE_hi - logE_lo);
                    double Em = std::exp(logE);
                    double rhs_m = prefactor * Em;
                    if (zmid >= rhs_m) zhi = zmid;
                    else               zlo = zmid;
                }
                double zsol = 0.5 * (zlo + zhi);
                if (zsol < 0.0)        zsol = 0.0;
                if (zsol > z_cap)      zsol = z_cap;
                out[f] = static_cast<float>(zsol);
                return;
            }
        }
        // No crossing in the column: not stable within it
        out[f] = static_cast<float>(z_cap);
    };

    #ifdef _OPENMP
    if (use_openmp) {
        #pragma omp parallel for schedule(static)
        for (int f = 0; f < F; ++f) solve_face(f);
        return out;
    }
    #endif
    for (int f = 0; f < F; ++f) solve_face(f);
    return out;
}

double sublimationMassFlux(double T_K) {
    if (!(T_K > 0.0)) return 0.0;
    // mu E = mu A p_v / sqrt(T). The accumulators (GPU kernel and CPU
    // iceAccumulateBatchColumn) use L mu / k_B = 6139.06 K, and the constants
    // above give 6140.3 K. This function follows the accumulators, the source of <E>.
    return MU * A * PT * std::exp(-6139.06 * (1.0 / T_K - 1.0 / TT)) / std::sqrt(T_K);
}

double surfaceStabilityTemperature(double J0_kgm2s) {
    if (!(J0_kgm2s > 0.0) || !std::isfinite(J0_kgm2s))
        return std::numeric_limits<double>::quiet_NaN();
    double lo = 10.0, hi = 400.0;           // mu E increases with T
    for (int k = 0; k < 200; ++k) {
        const double mid = 0.5 * (lo + hi);
        if (sublimationMassFlux(mid) < J0_kgm2s) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

std::string iceThresholdSummary(double J0_kgm2s) {
    const double per_gyr = J0_kgm2s * kSecondsPerGyr;          // [kg m^-2 Gyr^-1]
    const double thick_m = per_gyr / kIceDensity;               // Ice thickness per Gyr [m]
    char buf[256];
    if (thick_m >= 1.0)
        std::snprintf(buf, sizeof buf, "J0 = %.3g kg m^-2 s^-1 = %.3g kg m^-2 Gyr^-1 "
                      "(%.3g m of ice per Gyr at %.0f kg m^-3; bare ice at %.1f K)",
                      J0_kgm2s, per_gyr, thick_m, kIceDensity,
                      surfaceStabilityTemperature(J0_kgm2s));
    else
        std::snprintf(buf, sizeof buf, "J0 = %.3g kg m^-2 s^-1 = %.3g kg m^-2 Gyr^-1 "
                      "(%.3g mm of ice per Gyr at %.0f kg m^-3; bare ice at %.1f K)",
                      J0_kgm2s, per_gyr, thick_m * 1e3, kIceDensity,
                      surfaceStabilityTemperature(J0_kgm2s));
    return buf;
}

} // namespace ice
