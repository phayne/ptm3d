/**
 * @file thermal_utils.h
 * @brief Factory for the adaptive time steppers.
 *
 * @note Not included by any file. It includes thermal_adaptive.h and
 *       thermal_adaptive_optimized.h, which are not in the repository, so it does
 *       not compile as it stands.
 */
#ifndef THERMAL_UTILS_H
#define THERMAL_UTILS_H

#include "thermal_model.h"
#include "thermal_adaptive.h"
#include "thermal_adaptive_optimized.h"
#include <memory>
#include <vector>
#include <iostream>

namespace thermal {

/// Options of the adaptive stepper. Only use_optimized and show_performance change
/// what createAdaptiveStepper() does. The others are printed or not read.
struct AdaptiveConfig {
    bool use_optimized = true;        // OptimizedAdaptiveStepper if true, else AdaptiveStepper
    bool use_wavelets = true;         // printed only
    bool use_ml_predictor = true;     // printed only
    bool enable_work_stealing = true; // printed only
    int max_zones = 20;               // printed only
    double stability_factor = 0.95;   // not read
    bool show_performance = false;    // print the configuration
    int report_interval = 1000;       // not read
};

/// Adaptive stepper for profile, of the kind selected by config.use_optimized.
std::unique_ptr<AdaptiveStepper> createAdaptiveStepper(
    const Profile& profile,
    const AdaptiveConfig& config = AdaptiveConfig()) {
    
    if (config.use_optimized) {
        auto stepper = std::make_unique<OptimizedAdaptiveStepper>(profile);
        
        if (config.show_performance) {
            std::cout << "Using OPTIMIZED adaptive thermal model with:" << std::endl;
            std::cout << "  - Wavelet analysis: " << (config.use_wavelets ? "ON" : "OFF") << std::endl;
            std::cout << "  - ML predictor: " << (config.use_ml_predictor ? "ON" : "OFF") << std::endl;
            std::cout << "  - Work stealing: " << (config.enable_work_stealing ? "ON" : "OFF") << std::endl;
            std::cout << "  - Max zones: " << config.max_zones << std::endl;
#ifdef AVX512_ENABLED
            std::cout << "  - AVX-512: ENABLED" << std::endl;
#elif defined(AVX2_ENABLED)
            std::cout << "  - AVX2: ENABLED" << std::endl;
#else
            std::cout << "  - SIMD: Scalar fallback" << std::endl;
#endif
        }
        
        return stepper;
    } else {
        if (config.show_performance) {
            std::cout << "Using STANDARD adaptive thermal model" << std::endl;
        }
        return std::make_unique<AdaptiveStepper>(profile);
    }
}

} // namespace thermal

#endif // THERMAL_UTILS_H