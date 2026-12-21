/**
 * @file albedo_refresh.h
 * @brief Bookkeeping for rescaling surface temperatures when the albedo changes (--albedo-coupling).
 *
 * The exosphere does not re-solve the thermal model when the surface albedo changes.
 * With --albedo-response rescale it multiplies the thermal-run temperatures by the
 * radiative-equilibrium factor T_new = T_ref ((1 - A_new)/(1 - A_ref))^(1/4), which holds
 * for a surface in instantaneous radiative equilibrium with sunlight. The default,
 * --albedo-response diurnal, supplies its own law through updateWith(). In both cases
 * A_ref must be the albedo the current temperature array corresponds to: the thermal
 * run's own per-facet albedo until the first refresh, and the albedo of the last refresh
 * after that.
 *
 * AlbedoRefreshTracker keeps that per-facet baseline. A refresh fires when
 * max_f |A_current(f) - A_ref(f)| exceeds the threshold. The deviation is taken against
 * the baseline, not the previous pass, so slow drift accumulates until it fires. When it
 * fires, every facet with a nonzero deviation is rescaled from its own baseline and the
 * baseline moves to the current albedo, so drift below the threshold is not lost.
 * The code is header-only so that the unit test runs the same code as the engine.
 */

#ifndef PTM_EXOSPHERE_ALBEDO_REFRESH_H
#define PTM_EXOSPHERE_ALBEDO_REFRESH_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <ostream>
#include <string>
#include <vector>

namespace ptm {
namespace exosphere {

/** Result of one AlbedoRefreshTracker::update() call. */
struct AlbedoRefreshResult {
    bool fired = false;            // threshold exceeded, temperatures rescaled
    double max_deviation = 0.0;    // max_f |A_current - A_ref| before the update
    size_t worst_face = 0;         // face attaining max_deviation
    size_t faces_rescaled = 0;     // faces whose temperatures were multiplied
    size_t faces_singular = 0;     // faces skipped because 1 - A_ref ~ 0 (baseline kept)
};

/// Per-facet albedo baseline of the current temperatures, and the refresh that rescales them.
class AlbedoRefreshTracker {
public:
    /** Radiative-equilibrium temperature factor from A_ref to A_new, ((1 - A_new)/(1 - A_ref))^(1/4). */
    static double scaleFactor(double a_ref, double a_new) {
        return std::pow((1.0 - a_new) / (1.0 - a_ref), 0.25);
    }

    /** Seed the baseline with the albedo the temperature array was computed with. */
    void seed(const std::vector<double>& albedo_of_temperatures) {
        baseline_ = albedo_of_temperatures;
    }

    bool seeded() const { return !baseline_.empty(); }
    const std::vector<double>& baseline() const { return baseline_; }

    /** max_f |current(f) - baseline(f)| over the facets both arrays hold, and the facet attaining it. */
    double maxDeviation(const std::vector<double>& current, size_t* worst_face = nullptr) const {
        double dmax = 0.0;
        size_t imax = 0;
        const size_t n = std::min(current.size(), baseline_.size());
        for (size_t f = 0; f < n; ++f) {
            const double d = std::abs(current[f] - baseline_[f]);
            if (d > dmax) { dmax = d; imax = f; }
        }
        if (worst_face) *worst_face = imax;
        return dmax;
    }

    /**
     * @brief Rescale temperatures by the radiative-equilibrium factor if the albedo has drifted.
     *
     * If maxDeviation(current) > threshold, every facet with a deviation above rescale_min
     * (0: any nonzero deviation) has temperatures[f][*] multiplied by
     * scaleFactor(baseline[f], current[f]) and its baseline set to current[f]. Otherwise
     * nothing changes and the deviation keeps accumulating. A facet with
     * 1 - baseline < 1e-10 cannot be rescaled. It keeps its baseline and is counted in
     * faces_singular, which the caller reports.
     *
     * @param current       Current albedo per facet
     * @param temperatures  Temperature series per facet [K], rescaled in place
     * @param threshold     Largest deviation that does not trigger a refresh
     * @param rescale_min   Smallest per-facet deviation rescaled once triggered, >= 0
     * @return Trigger result and facet counts.
     */
    AlbedoRefreshResult update(const std::vector<double>& current,
                               std::vector<std::vector<double>>& temperatures,
                               double threshold, double rescale_min = 0.0) {
        AlbedoRefreshResult r;
        r.max_deviation = maxDeviation(current, &r.worst_face);
        if (!(r.max_deviation > threshold)) return r;
        r.fired = true;
        const size_t n = std::min({current.size(), baseline_.size(), temperatures.size()});
        size_t rescaled = 0, singular = 0;
        #pragma omp parallel for reduction(+:rescaled,singular)
        for (size_t f = 0; f < n; ++f) {
            if (current[f] == baseline_[f]) continue;
            // Facets at or below rescale_min keep their baseline
            if (rescale_min > 0.0 && !(std::abs(current[f] - baseline_[f]) > rescale_min)) continue;
            if (1.0 - baseline_[f] < 1e-10) { ++singular; continue; }
            const double s = scaleFactor(baseline_[f], current[f]);
            for (double& T : temperatures[f]) T *= s;
            baseline_[f] = current[f];
            ++rescaled;
        }
        r.faces_rescaled = rescaled;
        r.faces_singular = singular;
        return r;
    }

    /**
     * @brief update() with a temperature law supplied by the caller.
     *
     * Used by --albedo-response diurnal (diurnal_albedo_response.h). The trigger, facet
     * selection and baseline bookkeeping are those of update(). For each selected facet,
     * apply(f, current[f]) recomputes that facet's temperatures and returns false if it
     * cannot, in which case the facet keeps its baseline and counts as singular. update()
     * is kept as a separate function so the rescale law is unchanged.
     *
     * @param current      Current albedo per facet
     * @param n_faces      Number of facets the caller holds temperatures for
     * @param threshold    Largest deviation that does not trigger a refresh
     * @param rescale_min  Smallest per-facet deviation rescaled once triggered, >= 0
     * @param apply        Callable bool(size_t facet, double albedo)
     * @return Trigger result and facet counts.
     */
    template <class Apply>
    AlbedoRefreshResult updateWith(const std::vector<double>& current, size_t n_faces,
                                   double threshold, double rescale_min, Apply&& apply) {
        AlbedoRefreshResult r;
        r.max_deviation = maxDeviation(current, &r.worst_face);
        if (!(r.max_deviation > threshold)) return r;
        r.fired = true;
        const size_t n = std::min({current.size(), baseline_.size(), n_faces});
        size_t rescaled = 0, singular = 0;
        #pragma omp parallel for reduction(+:rescaled,singular)
        for (size_t f = 0; f < n; ++f) {
            if (current[f] == baseline_[f]) continue;
            if (rescale_min > 0.0 && !(std::abs(current[f] - baseline_[f]) > rescale_min)) continue;
            if (!apply(f, current[f])) { ++singular; continue; }
            baseline_[f] = current[f];
            ++rescaled;
        }
        r.faces_rescaled = rescaled;
        r.faces_singular = singular;
        return r;
    }

private:
    std::vector<double> baseline_;
};

/** Per-facet comparison of the thermal-run albedo with the t = 0 composition albedo. */
struct AlbedoMismatchReport {
    size_t n_faces = 0;
    size_t n_over = 0;            // facets with |A_comp - A_thermal| > tolerance
    double max_abs = 0.0;
    double mean_signed = 0.0;     // mean of (A_comp - A_thermal) over the compared faces
    size_t worst_face = 0;
    double worst_thermal = 0.0;
    double worst_composition = 0.0;
};

/**
 * @brief Compare two per-facet albedo arrays.
 *
 * @param thermal      Albedo the thermal run used
 * @param composition  Albedo from the surface composition at t = 0 (or another source)
 * @param tolerance    Per-facet difference counted in n_over
 * @param exclude      Optional per-facet flags, nonzero to skip the facet
 * @return Counts, largest and mean signed difference (composition - thermal).
 */
inline AlbedoMismatchReport compareThermalAndCompositionAlbedo(
    const std::vector<double>& thermal, const std::vector<double>& composition,
    double tolerance, const std::vector<char>* exclude = nullptr) {
    AlbedoMismatchReport rep;
    const size_t n = std::min(thermal.size(), composition.size());
    double sum = 0.0;
    for (size_t f = 0; f < n; ++f) {
        if (exclude && f < exclude->size() && (*exclude)[f]) continue;
        const double d = composition[f] - thermal[f];
        ++rep.n_faces;
        sum += d;
        if (std::abs(d) > tolerance) ++rep.n_over;
        if (std::abs(d) > rep.max_abs) {
            rep.max_abs = std::abs(d);
            rep.worst_face = f;
            rep.worst_thermal = thermal[f];
            rep.worst_composition = composition[f];
        }
    }
    rep.mean_signed = rep.n_faces ? sum / static_cast<double>(rep.n_faces) : 0.0;
    return rep;
}

/**
 * @brief Print a boxed warning if any facet differs by more than the tolerance.
 *
 * @param rep          Result of compareThermalAndCompositionAlbedo()
 * @param tolerance    Tolerance used for rep
 * @param what         Context named in the warning
 * @param consequence  What the engine does about it, as newline-terminated lines
 * @param os           Output stream
 * @param other_name   Name of the compared albedo source
 * @return True if the warning was printed.
 */
inline bool warnThermalCompositionMismatch(const AlbedoMismatchReport& rep, double tolerance,
                                           const std::string& what, const std::string& consequence,
                                           std::ostream& os,
                                           const std::string& other_name = "composition") {
    if (rep.n_over == 0) return false;
    const std::ios_base::fmtflags flags = os.flags();
    const std::streamsize prec = os.precision();
    os << std::defaultfloat << "\n********************************************************************************\n"
       << "WARNING: t = 0 albedo MISMATCH (" << what << "): the " << other_name << " albedo\n"
       << "  differs from the albedo the thermal run used by more than " << tolerance << " on "
       << rep.n_over << " of " << rep.n_faces << " faces.\n"
       << std::setprecision(6)
       << "  max |A_" << other_name << " - A_thermal| = " << rep.max_abs << " at face " << rep.worst_face
       << " (thermal " << rep.worst_thermal << ", " << other_name << " " << rep.worst_composition << ")\n"
       << "  mean (A_" << other_name << " - A_thermal) = " << rep.mean_signed << "\n"
       << consequence
       << "********************************************************************************\n";
    os.flags(flags);
    os.precision(prec);
    return true;
}

}  // namespace exosphere
}  // namespace ptm

#endif  // PTM_EXOSPHERE_ALBEDO_REFRESH_H
