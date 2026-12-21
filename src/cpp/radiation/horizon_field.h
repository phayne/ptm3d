/**
 * @file horizon_field.h
 * @brief Visibility and Sun shadowing from a height grid of facet centers.
 *
 * Facet centers are projected onto a local frame with a single up vector, and
 * each horizontal grid cell keeps the greatest height of the centers that fall
 * in it. Cells with no center are empty and are skipped. A target is hidden
 * when terrain nearer than the target rises above the sightline, which is the
 * horizon test of a gridded elevation model. The frame is planar, so the patch
 * must be small enough for curvature to be negligible.
 *
 * Two optional tests use it, both off by default: facet-to-facet occlusion in
 * the H-matrix view factors (PTM_HMATRIX_HORIZON_VIS), in place of one ray
 * between facet centers, and a direct-Sun shadow test in the illumination
 * model (PTM_ILLUM_HORIZON_CULL). Header only, double precision.
 */
#ifndef PTM_HORIZON_FIELD_H
#define PTM_HORIZON_FIELD_H

#include <vector>
#include <array>
#include <cmath>
#include <algorithm>
#include <cstddef>

namespace radiation {

/// Height grid of facet centers with a horizon visibility test (see file header).
class HorizonField {
public:
    HorizonField() = default;

    /**
     * @brief Build the height grid.
     *
     * If the grid would exceed 2e8 cells (1.6 GB of double), the cell size is
     * enlarged so the grid holds about 1.5e8 cells.
     *
     * @param pts   Facet centers, in any frame used consistently with the queries [m]
     * @param up    Local up direction, radial for a planetary patch. Normalized here.
     * @param cell  Horizontal cell size [m], about the facet spacing. 1 m if <= 0.
     */
    void build(const std::vector<std::array<double, 3>>& pts,
               const std::array<double, 3>& up, double cell) {
        up_ = normalize(up);
        // two horizontal basis vectors orthogonal to up
        std::array<double, 3> ref = (std::fabs(up_[2]) < 0.9)
            ? std::array<double, 3>{{0, 0, 1}} : std::array<double, 3>{{1, 0, 0}};
        e_ = normalize(cross(up_, ref));
        n_ = cross(up_, e_);
        cell_ = (cell > 0) ? cell : 1.0;
        inv_cell_ = 1.0 / cell_;

        const size_t N = pts.size();
        double emin = 1e300, emax = -1e300, nmin = 1e300, nmax = -1e300;
        eproj_.resize(N); nproj_.resize(N); uproj_.resize(N);
        for (size_t i = 0; i < N; ++i) {
            double ex = dot(pts[i], e_), nx = dot(pts[i], n_), ux = dot(pts[i], up_);
            eproj_[i] = ex; nproj_[i] = nx; uproj_[i] = ux;
            emin = std::min(emin, ex); emax = std::max(emax, ex);
            nmin = std::min(nmin, nx); nmax = std::max(nmax, nx);
        }
        emin_ = emin; nmin_ = nmin;
        hmax_ = N ? *std::max_element(uproj_.begin(), uproj_.end()) : 0.0;
        ne_ = static_cast<int>((emax - emin) * inv_cell_) + 2;
        nn_ = static_cast<int>((nmax - nmin) * inv_cell_) + 2;
        // Coarsen a grid that would not fit in memory
        if ((long long)ne_ * nn_ > 200000000LL) {  // more than 1.6 GB of double
            double scale = std::sqrt((double)ne_ * nn_ / 1.5e8);
            cell_ *= scale; inv_cell_ = 1.0 / cell_;
            ne_ = static_cast<int>((emax - emin) * inv_cell_) + 2;
            nn_ = static_cast<int>((nmax - nmin) * inv_cell_) + 2;
        }
        hgrid_.assign((size_t)ne_ * nn_, -1e300);
        for (size_t i = 0; i < N; ++i) {
            int ie = (int)((eproj_[i] - emin_) * inv_cell_);
            int in = (int)((nproj_[i] - nmin_) * inv_cell_);
            double& h = hgrid_[(size_t)ie * nn_ + in];
            if (uproj_[i] > h) h = uproj_[i];
        }
        built_ = true;
    }

    /// True once build() has run.
    bool built() const { return built_; }

    /**
     * @brief True if facet j is hidden from facet i by terrain.
     *
     * Marches from i toward j in steps of one cell and stops half a cell short
     * of j. j is hidden if the greatest elevation angle of terrain on the way
     * exceeds the elevation of the sightline to j by more than 0.25 deg. Pairs
     * less than one cell apart horizontally are visible.
     *
     * @param i, j  Indices into the pts array given to build()
     * @return True if j is hidden from i.
     * @note The 0.25 deg slack here is fixed. setSlackDeg() applies only to
     *       sunBelowLocalHorizon().
     */
    bool occluded(int i, int j) const {
        const double ei = eproj_[i], ni = nproj_[i], ui = uproj_[i];
        const double dej = eproj_[j] - ei, dnj = nproj_[j] - ni, duj = uproj_[j] - ui;
        const double hd = std::sqrt(dej * dej + dnj * dnj);
        if (hd < cell_) return false;                       // closer than one cell: visible
        const double theta_j = std::atan2(duj, hd);         // sightline elevation to j
        const double dirx = dej / hd, diry = dnj / hd;      // horizontal march direction
        // Greatest terrain elevation angle seen from i before reaching j
        const double step = cell_;
        const double margin = 0.5 * cell_;                  // stop just short of j
        double running_max = -M_PI;
        for (double s = step; s < hd - margin; s += step) {
            double ex = ei + s * dirx, nx = ni + s * diry;
            int ie = (int)((ex - emin_) * inv_cell_);
            int in = (int)((nx - nmin_) * inv_cell_);
            if (ie < 0 || ie >= ne_ || in < 0 || in >= nn_) continue;
            double h = hgrid_[(size_t)ie * nn_ + in];
            if (h < -1e299) continue;                        // empty cell
            double ang = std::atan2(h - ui, s);
            if (ang > running_max) running_max = ang;
        }
        // Hidden if nearer terrain rises above the sightline by more than the slack
        static const double slack = 0.25 * M_PI / 180.0;
        return running_max > theta_j + slack;
    }

    /**
     * @brief Set the slack of sunBelowLocalHorizon() [deg], default 0.25.
     *
     * The Sun is shadowed when terrain rises above sun_elev + slack. A larger
     * slack shadows fewer points. A smaller one shadows more, and with it more
     * lit points that the grid shows behind their own surface (shadow acne).
     */
    void setSlackDeg(double deg) { slack_rad_ = deg * M_PI / 180.0; }

    /**
     * @brief True if the Sun is below the local terrain horizon at point p.
     *
     * Marches from p toward the Sun's azimuth only, not over all azimuths, so a
     * point with an open view toward the Sun stays lit. The march ends at the
     * distance (hmax - u_p)/tan(sun_elev), beyond which no grid height can rise
     * above the Sun, at the first cell above sun_elev + slack, or at the edge
     * of the grid (lit).
     *
     * @param p        Position, in the frame given to build() [m]
     * @param sun_dir  Unit vector toward the Sun, same frame
     * @return True if shadowed. True if the Sun is at or below the local
     *         horizontal plane, false if build() has not run or the Sun is at the zenith.
     */
    bool sunBelowLocalHorizon(const std::array<double, 3>& p,
                              const std::array<double, 3>& sun_dir) const {
        if (!built_) return false;
        const double up_p = dot(p, up_);
        const double su   = dot(sun_dir, up_);
        const double sun_elev = std::asin(std::max(-1.0, std::min(1.0, su)));
        if (sun_elev <= 0.0) return true;                       // Sun at/below the local plane
        const double se = dot(sun_dir, e_), sn = dot(sun_dir, n_);
        const double sh = std::sqrt(se * se + sn * sn);
        if (sh < 1e-12) return false;                           // Sun at zenith -> lit
        const double dirx = se / sh, diry = sn / sh;            // march azimuth (toward the Sun)
        const double cap  = (hmax_ - up_p) / std::tan(sun_elev);// farthest possible occluder
        if (cap <= cell_) return false;                         // nothing tall enough within reach
        const double ep = dot(p, e_), np = dot(p, n_);
        const double thresh = sun_elev + slack_rad_;
        for (double sdist = cell_; sdist < cap; sdist += cell_) {
            const double ex = ep + sdist * dirx, nx = np + sdist * diry;
            const int ie = static_cast<int>((ex - emin_) * inv_cell_);
            const int in = static_cast<int>((nx - nmin_) * inv_cell_);
            if (ie < 0 || ie >= ne_ || in < 0 || in >= nn_) break;   // marched off patch -> lit
            const double h = hgrid_[(size_t)ie * nn_ + in];
            if (h < -1e299) continue;                                // empty cell
            if (std::atan2(h - up_p, sdist) > thresh) return true;   // occluder above Sun -> blocked
        }
        return false;                                                // clear line to the Sun -> lit
    }

private:
    static double dot(const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }
    static std::array<double, 3> cross(const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return {{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}};
    }
    static std::array<double, 3> normalize(const std::array<double, 3>& a) {
        double L = std::sqrt(dot(a, a)); return (L > 0) ? std::array<double, 3>{{a[0] / L, a[1] / L, a[2] / L}} : a;
    }

    bool built_ = false;
    std::array<double, 3> up_{{0, 0, 1}}, e_{{1, 0, 0}}, n_{{0, 1, 0}};
    double cell_ = 1.0, inv_cell_ = 1.0, emin_ = 0, nmin_ = 0;
    double hmax_ = 0.0;                          // greatest facet-center height along up [m]
    double slack_rad_ = 0.25 * M_PI / 180.0;     // direct-sun skyline slack (setSlackDeg)
    int ne_ = 0, nn_ = 0;
    std::vector<double> hgrid_;
    std::vector<double> eproj_, nproj_, uproj_;
};

}  // namespace radiation

#endif  // PTM_HORIZON_FIELD_H
