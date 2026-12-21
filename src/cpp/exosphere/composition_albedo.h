/**
 * @file composition_albedo.h
 * @brief Surface Bond albedo from the non-ice concentration of the ice layer.
 *
 * The default map is linear between a pure-ice and a non-ice endmember,
 *
 *     A(c) = A_ice (1 - c) + A_nonice c,    c = nonice_concentration, 0-1
 *
 * with the endmembers set by --albedo-ice and --albedo-nonice (or a per-facet non-ice map).
 * In the coupled model, sublimation raises c, A(c) falls, and the absorbed solar flux and
 * temperature of the facet rise, which raises sublimation again. This file computes only
 * the albedo term of that loop.
 *
 * With --ice-fraction-from-albedo=hapke-intimate the forward model is the intimate Hapke
 * mixture that initialized the concentrations (hapke_mixing.h),
 * phi = 1 - c, f = phi/(phi + r (1 - phi)), A = A_B(mixture(f)), so the albedo of the
 * initial composition reproduces the observed map. The linear rule does not, and would
 * change the albedo on the first coupling step with no change in composition.
 */

#ifndef COMPOSITION_ALBEDO_H
#define COMPOSITION_ALBEDO_H

#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include "hapke_mixing.h"

namespace ptm {
namespace exosphere {

/// Parameters of the composition-to-albedo map.
struct CompositionAlbedoConfig {
    // Bond albedo of pure ice (c = 0)
    double albedo_ice = 0.65;

    // Bond albedo of the non-ice lag (c = 1)
    double albedo_nonice = 0.10;

    // Albedo change that triggers a temperature update
    double albedo_update_threshold = 0.01;

    // Use the Hapke intimate mixture (hapke-intimate mode only, off by default). When
    // true, albedo_ice, albedo_nonice and any per-facet non-ice map are not used.
    bool hapke_intimate = false;
    hapke::IntimateMixture hapke_mixture;   // endmember w, g
    double grain_ratio = 10.0;              // r = D_ice / D_nonice

    CompositionAlbedoConfig() = default;

    CompositionAlbedoConfig(double a_ice, double a_nonice, double threshold = 0.01)
        : albedo_ice(a_ice), albedo_nonice(a_nonice), albedo_update_threshold(threshold) {}

    /// Print the forward model and its parameters.
    void print() const {
        std::cout << "\n=== Composition-Albedo Coupling Configuration ===" << std::endl;
        if (hapke_intimate) {
            std::cout << "  Forward model: Hapke intimate mixture (same as initialization)" << std::endl;
            std::cout << "  w_ice = " << hapke_mixture.w_ice << ", g_ice = " << hapke_mixture.g_ice
                      << "; w_nonice = " << hapke_mixture.w_non << ", g_nonice = " << hapke_mixture.g_non
                      << "; grain ratio r = " << grain_ratio << std::endl;
        } else {
            std::cout << "  Ice albedo (endmember): " << albedo_ice << std::endl;
            std::cout << "  Non-ice albedo (endmember): " << albedo_nonice << std::endl;
        }
        std::cout << "  Update threshold: " << albedo_update_threshold << std::endl;
    }
};

/**
 * @brief Bond albedo per facet from the non-ice concentration, by linear or Hapke intimate mixing.
 */
class CompositionAlbedoMapper {
private:
    CompositionAlbedoConfig config_;
    std::vector<double> nonice_endmember_map_;  // Optional per-facet non-ice albedo

public:
    CompositionAlbedoMapper() = default;

    explicit CompositionAlbedoMapper(const CompositionAlbedoConfig& config)
        : config_(config) {}

    /**
     * @brief Set a per-facet non-ice albedo endmember.
     *
     * The linear map then uses A(c, f) = A_ice (1 - c) + A_map[f] c in place of the
     * uniform albedo_nonice. Not used in hapke-intimate mode.
     *
     * @param map  Non-ice Bond albedo per facet
     */
    void setNoniceEndmemberMap(const std::vector<double>& map) {
        nonice_endmember_map_ = map;
    }

    /** True if a per-facet non-ice endmember map is set. */
    bool hasNoniceMap() const { return !nonice_endmember_map_.empty(); }

    /**
     * @brief Bond albedo of one facet from its non-ice concentration.
     *
     * @param nonice_concentration  Non-ice volume fraction c, limited to 0-1
     * @param face_idx              Facet index into the per-facet non-ice map, if set
     * @return Bond albedo.
     */
    double computeAlbedo(double nonice_concentration, size_t face_idx = 0) const {
        double c = std::clamp(nonice_concentration, 0.0, 1.0);
        if (config_.hapke_intimate) {
            const double f = hapke::exposedAreaFromVolume(1.0 - c, config_.grain_ratio);
            return config_.hapke_mixture.bond(f);
        }
        double a_nonice = (!nonice_endmember_map_.empty() && face_idx < nonice_endmember_map_.size())
            ? nonice_endmember_map_[face_idx]
            : config_.albedo_nonice;
        return config_.albedo_ice * (1.0 - c) + a_nonice * c;
    }

    /**
     * @brief Bond albedo of a facet covered by a non-ice lag (IceLayerModel::enableLagBarrier).
     *
     * A lag of thickness d over the mixture moves the albedo toward the non-ice endmember,
     *
     *     A = A_lag + (A_mix - A_lag) exp(-d/delta_opt)
     *
     * with A_mix = computeAlbedo(c) and A_lag = computeAlbedo(1) (in hapke-intimate mode
     * the mixture at f = 0, the non-ice endmember). It is evaluated as
     * A_mix - (A_mix - A_lag)(1 - exp(-d/delta_opt)) with expm1, and d <= 0 returns A_mix.
     *
     * @param nonice_concentration  Non-ice volume fraction c of the mixture below the lag
     * @param lag_thickness         Lag thickness d [m]
     * @param delta_opt             Optical e-folding depth of the lag [m], > 0
     * @param face_idx              Facet index into the per-facet non-ice map, if set
     * @return Bond albedo.
     */
    double computeAlbedoWithLag(double nonice_concentration, double lag_thickness, double delta_opt,
                                size_t face_idx = 0) const {
        const double a_mix = computeAlbedo(nonice_concentration, face_idx);
        if (!(lag_thickness > 0.0)) return a_mix;
        const double a_lag = computeAlbedo(1.0, face_idx);
        return a_mix - (a_mix - a_lag) * (-std::expm1(-lag_thickness / delta_opt));
    }

    /// computeAlbedoWithLag() for every facet. albedos_out is resized to the input.
    void computeAlbedosWithLag(const std::vector<double>& nonice_concentration,
                               const std::vector<double>& lag_thickness, double delta_opt,
                               std::vector<double>& albedos_out) const {
        albedos_out.resize(nonice_concentration.size());
        #pragma omp parallel for
        for (size_t i = 0; i < nonice_concentration.size(); ++i) {
            albedos_out[i] = computeAlbedoWithLag(nonice_concentration[i], lag_thickness[i], delta_opt, i);
        }
    }

    /**
     * @brief computeAlbedo() for every facet.
     *
     * @param nonice_concentration  Non-ice concentration per facet, 0-1
     * @param albedos_out           Albedo per facet, resized to the input
     */
    void computeAlbedos(const std::vector<double>& nonice_concentration,
                        std::vector<double>& albedos_out) const {
        albedos_out.resize(nonice_concentration.size());

        #pragma omp parallel for
        for (size_t i = 0; i < nonice_concentration.size(); ++i) {
            albedos_out[i] = computeAlbedo(nonice_concentration[i], i);
        }
    }

    /**
     * @brief Largest per-facet albedo change, max_i |new_i - old_i|.
     *
     * @param old_albedos  Previous albedo per facet
     * @param new_albedos  Current albedo per facet, at least as long as old_albedos
     * @return Largest absolute change.
     */
    static double maxAlbedoChange(const std::vector<double>& old_albedos,
                                  const std::vector<double>& new_albedos) {
        double max_change = 0.0;
        for (size_t i = 0; i < old_albedos.size(); ++i) {
            max_change = std::max(max_change, std::abs(new_albedos[i] - old_albedos[i]));
        }
        return max_change;
    }

    /**
     * @brief Non-ice concentration per facet from an observed Bond albedo map, by percentile scaling.
     *
     * c = (A_high - A_obs)/(A_high - A_low), limited to 0-1, where A_low and A_high are the
     * percentile_low and percentile_high values of the map (linear interpolation between
     * sorted values). Facets at or above A_high get c = 0 (pure ice), and facets at or below
     * A_low get c = 1. If A_high - A_low < 1e-10, every facet gets c = 0.5 with a warning.
     *
     * @param observed_albedos    Observed Bond albedo per facet
     * @param percentile_low      Lower percentile, 0-100 (5: the darkest 5% get c = 1)
     * @param percentile_high     Upper percentile, 0-100 (95: the brightest 5% get c = 0)
     * @param concentrations_out  Non-ice concentration per facet, 0-1, resized to the input
     */
    static void computeConcentrationsFromAlbedoMap(
        const std::vector<double>& observed_albedos,
        double percentile_low,
        double percentile_high,
        std::vector<double>& concentrations_out)
    {
        size_t n = observed_albedos.size();
        concentrations_out.resize(n);

        if (n == 0) return;

        // Percentiles from a sorted copy
        std::vector<double> sorted_albedos(observed_albedos);
        std::sort(sorted_albedos.begin(), sorted_albedos.end());

        // Fractional ranks, interpolated linearly between neighbors
        double idx_low = (percentile_low / 100.0) * (n - 1);
        double idx_high = (percentile_high / 100.0) * (n - 1);

        size_t i_low = static_cast<size_t>(idx_low);
        size_t i_high = static_cast<size_t>(idx_high);
        double frac_low = idx_low - i_low;
        double frac_high = idx_high - i_high;

        double A_low = sorted_albedos[i_low] * (1.0 - frac_low)
                      + sorted_albedos[std::min(i_low + 1, n - 1)] * frac_low;
        double A_high = sorted_albedos[i_high] * (1.0 - frac_high)
                       + sorted_albedos[std::min(i_high + 1, n - 1)] * frac_high;

        double range = A_high - A_low;
        if (range < 1e-10) {
            // Degenerate case: all albedos similar
            std::fill(concentrations_out.begin(), concentrations_out.end(), 0.5);
            std::cout << "  Warning: albedo range too small for percentile mapping" << std::endl;
            return;
        }

        // Bright facets map to c = 0 (ice), dark facets to c = 1 (no ice)
        double sum = 0.0;
        size_t n_at_zero = 0, n_at_one = 0;
        #pragma omp parallel for reduction(+:sum,n_at_zero,n_at_one)
        for (size_t i = 0; i < n; ++i) {
            double c = (A_high - observed_albedos[i]) / range;
            c = std::clamp(c, 0.0, 1.0);
            concentrations_out[i] = c;
            sum += c;
            if (c <= 0.0) n_at_zero++;
            if (c >= 1.0) n_at_one++;
        }

        std::cout << "\n=== Albedo-to-Concentration Mapping ===" << std::endl;
        std::cout << "  Percentile bounds: P" << percentile_low << " = " << A_low
                  << ", P" << percentile_high << " = " << A_high << std::endl;
        std::cout << "  Concentration: mean=" << std::fixed << std::setprecision(4)
                  << (sum / n * 100.0) << "%, min="
                  << (*std::min_element(concentrations_out.begin(), concentrations_out.end()) * 100.0)
                  << "%, max="
                  << (*std::max_element(concentrations_out.begin(), concentrations_out.end()) * 100.0)
                  << "%" << std::endl;
        std::cout << "  Faces at c=0 (pure ice): " << n_at_zero
                  << ", faces at c=1 (no ice): " << n_at_one << std::endl;
    }

    const CompositionAlbedoConfig& getConfig() const { return config_; }
    void setConfig(const CompositionAlbedoConfig& config) { config_ = config; }
};

} // namespace exosphere
} // namespace ptm

#endif // COMPOSITION_ALBEDO_H
