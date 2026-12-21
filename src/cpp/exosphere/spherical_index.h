/**
 * @file spherical_index.h
 * @brief Grid of latitude bands on the unit sphere for neighbor queries between facets.
 *
 * Facet centers are binned into cells of one width s in colatitude. A band at
 * colatitude theta holds about (2 pi / s) sin(theta) cells, so cells have roughly
 * equal area. The grid has one level. Each cell keeps a list of the cells that can
 * hold facets within the largest query radius, so a query tests only the facets of
 * those cells. Building the lists costs O(C^2) for C cells.
 * Queries are const and may run concurrently once build() has returned.
 */

#ifndef SPHERICAL_INDEX_H
#define SPHERICAL_INDEX_H

#include <vector>
#include <array>
#include <cmath>
#include <algorithm>
#include <unordered_map>
#include <iostream>
#include <chrono>

namespace ptm {
namespace exosphere {

/// One cell of the grid and the facets whose centers fall in it.
struct SphericalCell {
    int cell_id;            // band * (n_phi_base + 1) + index within the band
    double theta_center;    // Colatitude of the cell center [rad], (band + 0.5) s, may exceed pi
    double phi_center;      // Longitude of the cell center [rad], in [0, 2 pi)
    double angular_radius;  // Assumed angular radius of the cell [rad]
    std::vector<size_t> face_indices;  // Facets in this cell

    /// Unit vector of the cell center
    std::array<double, 3> getUnitCenter() const {
        return {
            std::sin(theta_center) * std::cos(phi_center),
            std::sin(theta_center) * std::sin(phi_center),
            std::cos(theta_center)
        };
    }
};

/**
 * @brief Grid index of facet centers on the sphere, queried by angular distance.
 *
 * Facet centers are reduced to float32 unit vectors, so any length unit may be used.
 * A query is complete only up to the max_query_radius given to build(): the neighbor
 * list of a cell holds every cell whose center lies within that radius plus the
 * assumed radii of both cells.
 */
class SphericalSpatialIndex {
private:
    // Grid parameters
    int n_theta_bands_;      // Number of latitude bands, ceil(pi / s)
    int n_phi_base_;         // ceil(2 pi / s). A band holds max(1, floor(n_phi_base sin(theta))) cells
    double cell_angular_size_;  // Band width s [rad]

    // Cell storage
    std::vector<SphericalCell> cells_;
    std::unordered_map<int, size_t> cell_id_to_index_;

    // Facet data
    std::vector<std::array<float, 3>> unit_centers_;  // Unit vector of each facet center
    size_t num_faces_;

    // Ids of the cells that can hold facets within the query radius, per cell (same order as cells_)
    std::vector<std::vector<int>> cell_neighbors_;

    /// Cell id of colatitude theta [rad] and longitude phi [rad].
    int getCellId(double theta, double phi) const {
        theta = std::max(0.0, std::min(M_PI, theta));

        int band = static_cast<int>(theta / cell_angular_size_);
        band = std::min(band, n_theta_bands_ - 1);

        // Fewer cells per band toward the poles
        double band_theta = (band + 0.5) * cell_angular_size_;
        int n_phi = std::max(1, static_cast<int>(n_phi_base_ * std::sin(band_theta)));

        while (phi < 0) phi += 2.0 * M_PI;
        while (phi >= 2.0 * M_PI) phi -= 2.0 * M_PI;
        int phi_idx = static_cast<int>(phi / (2.0 * M_PI) * n_phi);
        phi_idx = std::min(phi_idx, n_phi - 1);

        // Unique, since a band has at most n_phi_base cells
        return band * (n_phi_base_ + 1) + phi_idx;
    }

    /// Cell id of a unit vector.
    int getCellIdFromUnitVector(const std::array<float, 3>& u) const {
        double theta = std::acos(std::max(-1.0f, std::min(1.0f, u[2])));
        double phi = std::atan2(u[1], u[0]);
        if (phi < 0) phi += 2.0 * M_PI;
        return getCellId(theta, phi);
    }

    /// Fill cell_neighbors_ for queries up to max_query_radius [rad]. O(C^2) in the number of cells.
    void buildCellNeighborList(double max_query_radius) {
        cell_neighbors_.resize(cells_.size());

        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < cells_.size(); ++i) {
            const auto& cell_i = cells_[i];
            auto center_i = cell_i.getUnitCenter();

            std::vector<int> neighbors;
            neighbors.reserve(32);

            for (size_t j = 0; j < cells_.size(); ++j) {
                const auto& cell_j = cells_[j];
                auto center_j = cell_j.getUnitCenter();

                // Angular distance between cell centers
                double dot = center_i[0]*center_j[0] + center_i[1]*center_j[1] + center_i[2]*center_j[2];
                dot = std::max(-1.0, std::min(1.0, dot));
                double dist = std::acos(dot);

                // Cell j can hold facets within max_query_radius of a facet in cell i
                // if the centers are closer than that radius plus both cell radii
                if (dist <= max_query_radius + cell_i.angular_radius + cell_j.angular_radius) {
                    neighbors.push_back(cell_j.cell_id);
                }
            }

            cell_neighbors_[i] = std::move(neighbors);
        }
    }

public:
    SphericalSpatialIndex() : n_theta_bands_(0), n_phi_base_(0), cell_angular_size_(0), num_faces_(0) {}

    /**
     * @brief Bin facet centers into cells and precompute the neighbor lists.
     *
     * A center at the origin is placed at the north pole. Prints the cell counts
     * and the build time.
     *
     * @param face_centers       Facet centers, any length unit
     * @param cell_size_degrees  Band width s [deg]
     * @param max_query_radius   Largest angular radius later queries may use [rad]
     */
    void build(const std::vector<std::array<double, 3>>& face_centers,
               double cell_size_degrees = 10.0,
               double max_query_radius = M_PI / 3.0) {

        auto start = std::chrono::high_resolution_clock::now();

        num_faces_ = face_centers.size();
        if (num_faces_ == 0) return;

        cell_angular_size_ = cell_size_degrees * M_PI / 180.0;

        n_theta_bands_ = static_cast<int>(std::ceil(M_PI / cell_angular_size_));
        n_phi_base_ = static_cast<int>(std::ceil(2.0 * M_PI / cell_angular_size_));

        // Unit vectors in float32
        unit_centers_.resize(num_faces_);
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

        // Assign facets to cells
        std::unordered_map<int, std::vector<size_t>> cell_faces;
        for (size_t i = 0; i < num_faces_; ++i) {
            int cell_id = getCellIdFromUnitVector(unit_centers_[i]);
            cell_faces[cell_id].push_back(i);
        }

        // One cell object for each occupied cell
        cells_.clear();
        cells_.reserve(cell_faces.size());
        cell_id_to_index_.clear();

        for (const auto& [cell_id, faces] : cell_faces) {
            SphericalCell cell;
            cell.cell_id = cell_id;
            cell.face_indices = faces;
            // Half the diagonal of a square cell is 0.71 s. This is not an upper bound:
            // cells near the poles reach about 0.87 s from their centers, and up to
            // about 1.1 s when 180 deg is not a multiple of s.
            cell.angular_radius = cell_angular_size_ * 0.75;

            // Cell center from the id, as in getCellId()
            int band = cell_id / (n_phi_base_ + 1);
            int phi_idx = cell_id % (n_phi_base_ + 1);
            cell.theta_center = (band + 0.5) * cell_angular_size_;

            double band_theta = cell.theta_center;
            int n_phi = std::max(1, static_cast<int>(n_phi_base_ * std::sin(band_theta)));
            cell.phi_center = (phi_idx + 0.5) * 2.0 * M_PI / n_phi;

            cell_id_to_index_[cell_id] = cells_.size();
            cells_.push_back(std::move(cell));
        }

        buildCellNeighborList(max_query_radius);

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

        std::cout << "Spherical index built: " << num_faces_ << " faces, "
                  << cells_.size() << " cells, "
                  << n_theta_bands_ << " bands x " << n_phi_base_ << " base phi, "
                  << duration.count() << " ms" << std::endl;
    }

    /**
     * @brief Facets whose centers lie within angular distance theta_max of facet face_i.
     *
     * Complete only for theta_max up to the max_query_radius given to build(). The
     * test cos(theta) >= cos(theta_max) is made in float32.
     *
     * @param face_i     Query facet, excluded from the results
     * @param theta_max  Angular radius [rad]
     * @param results    Cleared, then filled with (facet index, cos(theta)) pairs.
     *                   Empty if face_i is out of range or the index is empty.
     */
    void queryNeighbors(size_t face_i, double theta_max,
                       std::vector<std::pair<size_t, float>>& results) const {
        results.clear();
        if (face_i >= num_faces_ || cells_.empty()) return;

        const auto& u_i = unit_centers_[face_i];
        float cos_theta_max = static_cast<float>(std::cos(theta_max));

        // Cell of the query facet
        int cell_id = getCellIdFromUnitVector(u_i);
        auto it = cell_id_to_index_.find(cell_id);
        if (it == cell_id_to_index_.end()) return;

        size_t cell_idx = it->second;
        const auto& neighbor_cell_ids = cell_neighbors_[cell_idx];

        // Test every facet of the neighbor cells
        for (int neighbor_id : neighbor_cell_ids) {
            auto nit = cell_id_to_index_.find(neighbor_id);
            if (nit == cell_id_to_index_.end()) continue;

            const SphericalCell& neighbor_cell = cells_[nit->second];
            for (size_t face_j : neighbor_cell.face_indices) {
                if (face_j == face_i) continue;

                const auto& u_j = unit_centers_[face_j];
                float cos_theta = u_i[0]*u_j[0] + u_i[1]*u_j[1] + u_i[2]*u_j[2];

                if (cos_theta >= cos_theta_max) {
                    results.emplace_back(face_j, cos_theta);
                }
            }
        }
    }

    /// Same as queryNeighbors(), with the threshold given as cos(theta_max).
    void queryNeighborsByCosTheta(size_t face_i, float cos_theta_max,
                                  std::vector<std::pair<size_t, float>>& results) const {
        results.clear();
        if (face_i >= num_faces_ || cells_.empty()) return;

        const auto& u_i = unit_centers_[face_i];

        // Cell of the query facet
        int cell_id = getCellIdFromUnitVector(u_i);
        auto it = cell_id_to_index_.find(cell_id);
        if (it == cell_id_to_index_.end()) return;

        size_t cell_idx = it->second;
        const auto& neighbor_cell_ids = cell_neighbors_[cell_idx];

        // Test every facet of the neighbor cells
        for (int neighbor_id : neighbor_cell_ids) {
            auto nit = cell_id_to_index_.find(neighbor_id);
            if (nit == cell_id_to_index_.end()) continue;

            const SphericalCell& neighbor_cell = cells_[nit->second];
            for (size_t face_j : neighbor_cell.face_indices) {
                if (face_j == face_i) continue;

                const auto& u_j = unit_centers_[face_j];
                float cos_theta = u_i[0]*u_j[0] + u_i[1]*u_j[1] + u_i[2]*u_j[2];

                if (cos_theta >= cos_theta_max) {
                    results.emplace_back(face_j, cos_theta);
                }
            }
        }
    }

    /// Unit vector of facet i's center (float32)
    const std::array<float, 3>& getUnitCenter(size_t i) const {
        return unit_centers_[i];
    }

    size_t numFaces() const { return num_faces_; }
    size_t numCells() const { return cells_.size(); }  // occupied cells only
    double cellAngularSize() const { return cell_angular_size_; }  // band width [rad]

    /// Print the number of cells and the minimum, maximum and mean facets and neighbor cells per cell.
    void printStatistics() const {
        if (cells_.empty()) {
            std::cout << "Spherical index is empty" << std::endl;
            return;
        }

        size_t min_faces = cells_[0].face_indices.size();
        size_t max_faces = cells_[0].face_indices.size();
        size_t total_faces = 0;

        size_t min_neighbors = cell_neighbors_[0].size();
        size_t max_neighbors = cell_neighbors_[0].size();
        size_t total_neighbors = 0;

        for (size_t i = 0; i < cells_.size(); ++i) {
            size_t n = cells_[i].face_indices.size();
            min_faces = std::min(min_faces, n);
            max_faces = std::max(max_faces, n);
            total_faces += n;

            size_t m = cell_neighbors_[i].size();
            min_neighbors = std::min(min_neighbors, m);
            max_neighbors = std::max(max_neighbors, m);
            total_neighbors += m;
        }

        std::cout << "Spherical index statistics:" << std::endl;
        std::cout << "  Cells: " << cells_.size() << std::endl;
        std::cout << "  Faces per cell: min=" << min_faces
                  << ", max=" << max_faces
                  << ", avg=" << (double)total_faces / cells_.size() << std::endl;
        std::cout << "  Neighbor cells: min=" << min_neighbors
                  << ", max=" << max_neighbors
                  << ", avg=" << (double)total_neighbors / cells_.size() << std::endl;
    }

    /// Approximate heap memory [bytes], without the id-to-cell map.
    size_t memoryUsage() const {
        size_t mem = unit_centers_.size() * sizeof(std::array<float, 3>);
        mem += cells_.size() * sizeof(SphericalCell);
        for (const auto& cell : cells_) {
            mem += cell.face_indices.size() * sizeof(size_t);
        }
        for (const auto& neighbors : cell_neighbors_) {
            mem += neighbors.size() * sizeof(int);
        }
        return mem;
    }

    /// Release all data. build() must be called again before a query.
    void clear() {
        cells_.clear();
        cell_id_to_index_.clear();
        unit_centers_.clear();
        cell_neighbors_.clear();
        num_faces_ = 0;
    }
};

} // namespace exosphere
} // namespace ptm

#endif // SPHERICAL_INDEX_H
