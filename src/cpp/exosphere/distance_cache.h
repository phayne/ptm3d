/**
 * @file distance_cache.h
 * @brief Angular distances between all pairs of facets, and the rule for rebuilding
 *        the transport matrix when temperatures change.
 */

#ifndef DISTANCE_CACHE_H
#define DISTANCE_CACHE_H

#include <vector>
#include <array>
#include <cmath>
#include <stdexcept>
#include <iostream>
#include <chrono>

namespace ptm {
namespace exosphere {

/**
 * @brief cos(theta) and theta for every pair of facet centers, theta the angle between them.
 *
 * Both are computed once by build() and stored in float32 in packed upper-triangular
 * order, N (N - 1)/2 entries each. Memory is 8 bytes per pair, so build() is O(N^2) in
 * time and memory. Since cos(theta) decreases on [0, pi], cutoff tests compare cosines
 * and need no acos.
 */
class DistanceCache {
private:
    size_t num_faces_;
    double body_radius_;  // [m]

    std::vector<float> cos_theta_upper_;  // cos(theta) of pair (i, j), i < j

    std::vector<float> theta_upper_;      // theta [rad] of pair (i, j), i < j
    bool theta_cached_;

    std::vector<std::array<float, 3>> unit_centers_;  // Unit vector of each facet center

    bool is_valid_;

    /// Offset of pair (i, j), i < j: rows 0 to i-1 hold i N - i (i + 1)/2 entries.
    inline size_t triangularIndex(size_t i, size_t j) const {
        return i * num_faces_ - (i * (i + 1)) / 2 + (j - i - 1);
    }

public:
    DistanceCache() : num_faces_(0), body_radius_(0), theta_cached_(false), is_valid_(false) {}

    /// @param body_radius  Radius used by getDistance() [m]
    explicit DistanceCache(double body_radius)
        : num_faces_(0), body_radius_(body_radius), theta_cached_(false), is_valid_(false) {}

    /**
     * @brief Fill both pair tables from facet centers.
     *
     * A center at the origin is placed at the north pole. Prints the build time.
     *
     * @param face_centers  Facet centers, any length unit
     */
    void build(const std::vector<std::array<double, 3>>& face_centers) {
        auto start = std::chrono::high_resolution_clock::now();

        num_faces_ = face_centers.size();
        if (num_faces_ == 0) {
            is_valid_ = false;
            return;
        }

        size_t upper_size = (num_faces_ * (num_faces_ - 1)) / 2;
        cos_theta_upper_.resize(upper_size);
        theta_upper_.resize(upper_size);
        unit_centers_.resize(num_faces_);

        // Unit vectors in float32
        #pragma omp parallel for
        for (size_t i = 0; i < num_faces_; ++i) {
            const auto& fc = face_centers[i];
            double r = std::sqrt(fc[0]*fc[0] + fc[1]*fc[1] + fc[2]*fc[2]);
            if (r > 0.0) {
                double inv_r = 1.0 / r;
                unit_centers_[i] = {
                    static_cast<float>(fc[0] * inv_r),
                    static_cast<float>(fc[1] * inv_r),
                    static_cast<float>(fc[2] * inv_r)
                };
            } else {
                unit_centers_[i] = {0.0f, 0.0f, 1.0f};
            }
        }

        // One row of pairs per iteration. Rows shorten with i, hence the dynamic schedule.
        #pragma omp parallel for schedule(dynamic, 64)
        for (size_t i = 0; i < num_faces_ - 1; ++i) {
            const auto& ui = unit_centers_[i];
            for (size_t j = i + 1; j < num_faces_; ++j) {
                const auto& uj = unit_centers_[j];
                float cos_t = ui[0]*uj[0] + ui[1]*uj[1] + ui[2]*uj[2];
                // Round-off can put the float32 dot product outside [-1, 1]
                cos_t = std::max(-1.0f, std::min(1.0f, cos_t));
                size_t idx = triangularIndex(i, j);
                cos_theta_upper_[idx] = cos_t;
                theta_upper_[idx] = std::acos(cos_t);
            }
        }

        is_valid_ = true;
        theta_cached_ = true;

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        std::cout << "Distance cache built: " << num_faces_ << " faces, "
                  << upper_size << " pairs, " << duration.count() << " ms, "
                  << (upper_size * sizeof(float)) / (1024.0 * 1024.0) << " MB" << std::endl;
    }

    /// cos(theta) between facets i and j (1 for i == j).
    inline float getCosTheta(size_t i, size_t j) const {
        if (i == j) return 1.0f;  // Same face, theta = 0
        if (i > j) std::swap(i, j);  // Ensure i < j
        return cos_theta_upper_[triangularIndex(i, j)];
    }

    /// theta [rad] between facets i and j from the table (0 for i == j).
    inline float getThetaCached(size_t i, size_t j) const {
        if (i == j) return 0.0f;  // Same face, theta = 0
        if (i > j) std::swap(i, j);  // Ensure i < j
        return theta_upper_[triangularIndex(i, j)];
    }

    /// theta [rad] between facets i and j, from acos(cos(theta)) if theta is not cached.
    inline double getTheta(size_t i, size_t j) const {
        if (theta_cached_) {
            return static_cast<double>(getThetaCached(i, j));
        }
        return std::acos(static_cast<double>(getCosTheta(i, j)));
    }

    /// Great-circle distance [m] on a sphere of radius bodyRadius().
    inline double getDistance(size_t i, size_t j) const {
        return body_radius_ * getTheta(i, j);
    }

    /// True if theta < theta_max [rad], tested as cos(theta) > cos(theta_max) in float32.
    inline bool isWithinAngle(size_t i, size_t j, double theta_max) const {
        float cos_max = static_cast<float>(std::cos(theta_max));
        return getCosTheta(i, j) > cos_max;
    }

    /// Unit vector of facet i's center (float32).
    inline const std::array<float, 3>& getUnitCenter(size_t i) const {
        return unit_centers_[i];
    }

    bool isValid() const { return is_valid_; }
    size_t numFaces() const { return num_faces_; }
    double bodyRadius() const { return body_radius_; }

    /// Heap memory of the tables and unit vectors [bytes].
    size_t memoryUsage() const {
        return cos_theta_upper_.size() * sizeof(float) +
               theta_upper_.size() * sizeof(float) +
               unit_centers_.size() * sizeof(std::array<float, 3>);
    }

    /// True once build() has filled the theta table.
    bool isThetaCached() const { return theta_cached_; }

    /// Mark the cache stale, for example after a mesh change. The data are kept.
    void invalidate() { is_valid_ = false; }

    /// Release all data and mark the cache invalid.
    void clear() {
        cos_theta_upper_.clear();
        theta_upper_.clear();
        unit_centers_.clear();
        num_faces_ = 0;
        is_valid_ = false;
        theta_cached_ = false;
    }
};

/**
 * @brief Decide when the transport matrix must be rebuilt for new surface temperatures.
 *
 * A rebuild is due on the first call, after forceRebuild(), when the number of facets
 * changes, and when any facet's temperature differs from its value at the last rebuild
 * by more than relative_threshold times that value or by more than absolute_threshold.
 * The reference temperatures are replaced only at a rebuild, so slow drifts accumulate
 * until they trigger one.
 */
class AdaptiveRebuildController {
private:
    std::vector<double> last_temperatures_;
    double relative_threshold_;
    double absolute_threshold_;
    int rebuild_count_;
    int skip_count_;
    bool force_next_rebuild_;

public:
    /**
     * @param rel_thresh  Largest relative temperature change without a rebuild
     * @param abs_thresh  Largest absolute temperature change without a rebuild [K]
     */
    AdaptiveRebuildController(double rel_thresh = 0.05, double abs_thresh = 2.0)
        : relative_threshold_(rel_thresh),
          absolute_threshold_(abs_thresh),
          rebuild_count_(0),
          skip_count_(0),
          force_next_rebuild_(true) {}

    /**
     * @brief Whether the matrix must be rebuilt for these temperatures. Counts the outcome.
     *
     * @param temperatures  Surface temperature of each facet [K]
     * @return true if a rebuild is due. The temperatures then become the reference.
     */
    bool needsRebuild(const std::vector<double>& temperatures) {
        if (force_next_rebuild_) {
            force_next_rebuild_ = false;
            rebuild_count_++;
            last_temperatures_ = temperatures;
            return true;
        }

        if (last_temperatures_.empty() ||
            last_temperatures_.size() != temperatures.size()) {
            rebuild_count_++;
            last_temperatures_ = temperatures;
            return true;
        }

        // Largest relative and absolute changes. Facets with a reference T <= 0 have no relative test.
        double max_rel_change = 0.0;
        double max_abs_change = 0.0;

        #pragma omp parallel for reduction(max:max_rel_change,max_abs_change)
        for (size_t i = 0; i < temperatures.size(); ++i) {
            double T_old = last_temperatures_[i];
            double T_new = temperatures[i];

            if (T_old > 0.0) {
                double rel = std::abs(T_new - T_old) / T_old;
                max_rel_change = std::max(max_rel_change, rel);
            }
            double abs_diff = std::abs(T_new - T_old);
            max_abs_change = std::max(max_abs_change, abs_diff);
        }

        bool needs_rebuild = (max_rel_change > relative_threshold_) ||
                            (max_abs_change > absolute_threshold_);

        if (needs_rebuild) {
            rebuild_count_++;
            last_temperatures_ = temperatures;
        } else {
            skip_count_++;
        }

        return needs_rebuild;
    }

    /// Make the next needsRebuild() call return true.
    void forceRebuild() { force_next_rebuild_ = true; }

    int getRebuildCount() const { return rebuild_count_; }
    int getSkipCount() const { return skip_count_; }
    /// Fraction of needsRebuild() calls that returned false.
    double getSkipRatio() const {
        int total = rebuild_count_ + skip_count_;
        return total > 0 ? static_cast<double>(skip_count_) / total : 0.0;
    }

    void setRelativeThreshold(double thresh) { relative_threshold_ = thresh; }
    void setAbsoluteThreshold(double thresh) { absolute_threshold_ = thresh; }
    double getRelativeThreshold() const { return relative_threshold_; }
    double getAbsoluteThreshold() const { return absolute_threshold_; }

    /// Print the rebuild and skip counts.
    void printStats() const {
        std::cout << "Adaptive rebuild stats: "
                  << rebuild_count_ << " rebuilds, "
                  << skip_count_ << " skipped ("
                  << std::fixed << std::setprecision(1)
                  << (getSkipRatio() * 100.0) << "% skip rate)" << std::endl;
    }
};

} // namespace exosphere
} // namespace ptm

#endif // DISTANCE_CACHE_H
