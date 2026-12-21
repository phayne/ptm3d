/**
 * @file eq_extrapolation.h
 * @brief Reduced rank extrapolation (RRE) of the GPU equilibration state.
 *
 * The GPU equilibration phase replays one uploaded forcing block several times,
 * so the map S_{k+1} = Phi(S_k) from the temperature field at the start of one
 * pass to the next is autonomous for every facet, however seasonal the forcing
 * within the block. RRE of order p over the last p+1 states estimates the fixed
 * point of that map (Mesina, 1977; Eddy, 1979; Sidi, 2017). Order p here is
 * k = p - 1 in Sidi's notation:
 *
 *     u_j = X_{j+1} - X_j,  j = 0..p-1
 *     min || sum_j gamma_j u_j ||_2  subject to  sum_j gamma_j = 1
 *     T* = sum_{j=0}^{p-1} gamma_j X_j
 *
 * The stride is one pass, not one diurnal cycle. Within a pass the forcing
 * differs from cycle to cycle, so a one-cycle map is not autonomous. A body
 * that wants a one-cycle stride sets equilibration_orbits: 1.
 *
 * The pass after extrapolation is run anyway and is the delivered state, so
 * the per-facet error estimate costs no extra time:
 *
 *     rhat  = clamp(||S_{N-1} - S_{N-2}||_2 / ||S_{N-2} - S_{N-3}||_2, 1e-6, kRCap)
 *     T_out = Phi(T*)
 *     ehat  = kSafety ||T_out - T*||_inf rhat/(1 - rhat)
 *
 * rhat and ehat are evaluated in three depth blocks (blockOf()) and ehat is the
 * largest. A facet with ehat > tol_K still receives T_out, which is one more
 * contraction step, and is counted in Stats::cert_refused.
 *
 * Off by default (thermal.eq_extrapolation.method: off), and then nothing here
 * is called. The file is header-only so that it builds the same with and
 * without PTM_ENABLE_GPU.
 */
#ifndef PTM_THERMAL_EQ_EXTRAPOLATION_H
#define PTM_THERMAL_EQ_EXTRAPOLATION_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace ptm {
namespace eqextrap {

// Relative singular-value cutoff of the least-squares solve. Singular values
// <= kRcond sigma_max are treated as zero, as in numpy.linalg.lstsq. The
// acceptance thresholds of the method were set with this value.
constexpr double kRcond = 1e-12;

// Smallest order accepted. At p = 2 the error is larger than with no
// extrapolation: the offset of the seed lies outside the linear regime, and a
// degree-1 polynomial cannot remove it. A smaller order is an error, not
// raised to 3.
constexpr int kMinOrderP = 3;
// Largest validated order. Higher orders run with a warning.
constexpr int kMaxValidatedOrderP = 4;
// Largest number of least-squares columns (p - 1) for minNormLstsq()
constexpr int kMaxCols = 8;

// Default layer hold threshold [K per pass] (see level2Hold())
constexpr double kHoldKDefault = 1e-3;

// Safety factor in ehat. The error estimate was validated with this value
// (no missed detection at tol_K = 0.1 and 0.5 K). Changing it voids that check.
constexpr double kSafety = 3.0;
// Upper clamp on rhat, so ehat stays finite when the sequence stalls
// (rhat -> 1). Typical rhat at pass stride is 0.3-0.6.
constexpr double kRCap   = 0.9995;

/// Settings of thermal.eq_extrapolation.
struct Options {
    bool   enabled  = false;   // method: rre
    int    order_p  = 4;       // RRE order p, >= kMinOrderP
    double tol_K    = 0.5;     // ehat above which a facet is counted cert_refused [K]
    double hold_K   = kHoldKDefault;  // layer hold threshold [K per pass]
    // Radiation-coupling iteration of this equilibration phase. Not read by
    // the current code. Snapshots never span two coupling iterations, because
    // the snapshot ring buffer is local to each equilibration call. From the
    // second iteration on the forcing includes the indirect flux, so the fixed
    // point moves between iterations.
    int    coupling_iteration = 0;
};

// RRE fits one set of weights gamma per column by minimizing a column-wide
// norm. A layer whose differences are at the float32 noise floor adds nothing
// to the fit but receives the same weights, so the weights can displace a
// converged layer. Layers that have stopped moving are therefore held at the
// newest state (level2Hold()). The alternatives fail: weights per layer
// diverge, and extrapolating only above the deepest active layer assumes
// activity decreases with depth, which is false where a dark surface sits over
// a deep column that is still relaxing.
constexpr double kHeldDispTol  = 1e-4;  // bound on |T* - S_last| of held layers before the polish pass [K]. Not used.
constexpr double kHeldPostTol  = 1e-2;  // warning threshold on |Phi(T*) - S_last| of held layers [K]
constexpr int    kNBlocks     = 3;      // depth blocks for rhat and ehat: layers [0,15), [15,30), [30,n)
/// Depth block (0, 1 or 2) of a layer index, for the error estimate
inline int blockOf(int layer) {
    return (layer < 15) ? 0 : (layer < 30 ? 1 : 2);
}

/**
 * @brief True if a layer is held at the newest state instead of extrapolated.
 *
 * The test statistic is the last difference s_z = |S_{N-1}(z) - S_{N-2}(z)|.
 * Differences that include the seed are excluded, because the seed can be
 * several kelvin from a layer that has not moved since the first pass. The
 * test leans toward holding. A converged layer that is extrapolated is moved
 * by gamma_0 times its seed error, while an active layer that is held only
 * converges at the unaccelerated rate.
 *
 * @param s_layer  Last-pass increment s_z of the layer [K]
 * @param hold_K   Threshold [K per pass], > 0
 */
inline bool level2Hold(double s_layer, double hold_K) {
    return s_layer <= hold_K;
}

/**
 * @brief True if the weight on the seed could move a converged layer by more than tol_K.
 *
 * The test is |gamma_0| max_z |S_0(z) - S_last(z)| > tol_K. It flags columns
 * whose upper layers are still active, so the fit gives the seed a nonzero
 * weight, while deeper layers have converged far from the seed. The result is
 * counted in Stats::near_degenerate and changes nothing else.
 *
 * @param gamma0         Weight on the seed
 * @param seed_distance  max_z |S_0(z) - S_last(z)| [K]
 * @param tol_K          Tolerance [K]
 */
inline bool nearDegenerateWindow(double gamma0, double seed_distance, double tol_K) {
    return std::fabs(gamma0) * seed_distance > tol_K;
}

/// Per-run counts and distributions of the extrapolation, summed over calls by merge().
struct Stats {
    long long certified        = 0;  // facets with ehat <= tol_K
    long long cert_refused     = 0;  // facets with ehat > tol_K (state still delivered)
    long long budget_exhausted = 0;  // facets that never had p+1 passes
    long long faces_seen       = 0;
    int       passes_spent     = 0;
    long long solve_failed     = 0;  // least-squares solve not finite, newest state used
    long long converged_window  = 0; // facets with every layer held
    long long near_degenerate   = 0; // facets flagged by nearDegenerateWindow()
    long long layers_held       = 0; // layers held by level2Hold()
    long long faces_partly_held = 0; // facets with some but not all layers held
    double    d_held_max        = 0.0;  // largest |T* - S_last| over held layers [K], 0 when holding works
    long long layers_total      = 0;    // denominator of the held-layer fraction
    std::vector<float> d_held_post;     // per facet, largest |Phi(T*) - S_last| over held layers [K]
    std::vector<float> ehat;            // per extrapolated facet, largest over depth blocks [K]

    void merge(const Stats& o) {
        certified        += o.certified;
        cert_refused     += o.cert_refused;
        budget_exhausted += o.budget_exhausted;
        faces_seen       += o.faces_seen;
        solve_failed     += o.solve_failed;
        converged_window += o.converged_window;
        near_degenerate  += o.near_degenerate;
        layers_held      += o.layers_held;
        faces_partly_held += o.faces_partly_held;
        d_held_max        = std::max(d_held_max, o.d_held_max);
        layers_total     += o.layers_total;
        d_held_post.insert(d_held_post.end(), o.d_held_post.begin(), o.d_held_post.end());
        passes_spent      = std::max(passes_spent, o.passes_spent);
        ehat.insert(ehat.end(), o.ehat.begin(), o.ehat.end());
    }
};

/**
 * @brief Minimum-norm least-squares solution of a tall, thin system by one-sided Jacobi SVD.
 *
 * Rank deficiency is expected (a column with fewer than p active modes), and the
 * minimum-norm solution keeps the weights small on the deficient subspace
 * instead of amplifying noise. Normal equations would not. The result matches
 * numpy.linalg.lstsq with the same rcond.
 *
 * @param A         m x n matrix, column-major. Overwritten with U Sigma.
 * @param m         Rows
 * @param n         Columns, 1 to kMaxCols
 * @param b         Right-hand side, m values
 * @param x         Solution, n values (output)
 * @param rcond     Relative cutoff on singular values
 * @param cond_out  If not null, receives sigma_max/sigma_min
 * @return Numerical rank.
 */
inline int minNormLstsq(double* A, int m, int n, const double* b, double* x,
                        double rcond, double* cond_out) {
    if (n <= 0 || n > kMaxCols || m <= 0) {
        if (cond_out) *cond_out = HUGE_VAL;
        return 0;
    }
    double V[kMaxCols * kMaxCols];
    for (int j = 0; j < n; ++j)
        for (int k = 0; k < n; ++k) V[j * n + k] = (j == k) ? 1.0 : 0.0;

    // One-sided Jacobi sweeps: rotate column pairs until all are orthogonal
    for (int sweep = 0; sweep < 30; ++sweep) {
        bool rotated = false;
        for (int i = 0; i < n - 1; ++i) {
            for (int j = i + 1; j < n; ++j) {
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                const double* Ai = A + static_cast<size_t>(i) * m;
                const double* Aj = A + static_cast<size_t>(j) * m;
                for (int r = 0; r < m; ++r) {
                    alpha += Ai[r] * Ai[r];
                    beta  += Aj[r] * Aj[r];
                    gamma += Ai[r] * Aj[r];
                }
                if (gamma == 0.0) continue;
                if (std::fabs(gamma) <= 1e-15 * std::sqrt(alpha * beta)) continue;
                // With the update A_i <- c A_i - s A_j, A_j <- s A_i + c A_j
                // the new inner product is c s (alpha - beta) + (c^2 - s^2) gamma.
                // It vanishes for t = s/c solving t^2 + 2 zeta t - 1 = 0 with
                // zeta = (beta - alpha)/(2 gamma). The root of smaller magnitude
                // is taken, so |t| <= 1 and the rotation is at most 45 degrees.
                // The sign of zeta matters: with (alpha - beta) the result is
                // still finite but wrong.
                const double zeta = (beta - alpha) / (2.0 * gamma);
                const double t    = (zeta >= 0.0 ? 1.0 : -1.0)
                                  / (std::fabs(zeta) + std::sqrt(1.0 + zeta * zeta));
                const double c   = 1.0 / std::sqrt(1.0 + t * t);
                const double s   = c * t;
                double* Aim = A + static_cast<size_t>(i) * m;
                double* Ajm = A + static_cast<size_t>(j) * m;
                for (int r = 0; r < m; ++r) {
                    const double ai = Aim[r], aj = Ajm[r];
                    Aim[r] = c * ai - s * aj;
                    Ajm[r] = s * ai + c * aj;
                }
                for (int r = 0; r < n; ++r) {
                    const double vi = V[static_cast<size_t>(i) * n + r];
                    const double vj = V[static_cast<size_t>(j) * n + r];
                    V[static_cast<size_t>(i) * n + r] = c * vi - s * vj;
                    V[static_cast<size_t>(j) * n + r] = s * vi + c * vj;
                }
                rotated = true;
            }
        }
        if (!rotated) break;
    }

    double sigma[kMaxCols];
    double smax = 0.0;
    for (int j = 0; j < n; ++j) {
        double sq = 0.0;
        const double* Aj = A + static_cast<size_t>(j) * m;
        for (int r = 0; r < m; ++r) sq += Aj[r] * Aj[r];
        sigma[j] = std::sqrt(sq);
        smax = std::max(smax, sigma[j]);
    }
    double smin = HUGE_VAL;
    for (int j = 0; j < n; ++j) smin = std::min(smin, sigma[j]);
    if (cond_out) *cond_out = (smin > 0.0) ? (smax / smin) : HUGE_VAL;

    const double cutoff = rcond * smax;
    double y[kMaxCols];
    int rank = 0;
    for (int j = 0; j < n; ++j) {
        if (sigma[j] > cutoff && sigma[j] > 0.0) {
            double ub = 0.0;
            const double* Aj = A + static_cast<size_t>(j) * m;
            for (int r = 0; r < m; ++r) ub += Aj[r] * b[r];
            y[j] = ub / (sigma[j] * sigma[j]);   // (u_j^T b)/sigma_j, with u_j = A_j/sigma_j
            ++rank;
        } else {
            y[j] = 0.0;
        }
    }
    // x = V y
    for (int k = 0; k < n; ++k) {
        double acc = 0.0;
        for (int j = 0; j < n; ++j) acc += V[static_cast<size_t>(j) * n + k] * y[j];
        x[k] = acc;
    }
    return rank;
}

/**
 * @brief RRE of order p over the p+1 states of one facet's column.
 *
 * The constraint sum gamma_j = 1 is removed by writing gamma_0 = 1 - sum_{j>=1} beta_j,
 * which leaves min_beta || u_0 + sum_{j>=1} beta_j (u_j - u_0) ||, solved by
 * minNormLstsq(). For a layer converged since the first pass (S_0 = a,
 * S_1 = S_2 = ... = b), T* = b + gamma_0 (a - b), so the displacement of that
 * layer is gamma_0 times its seed error.
 *
 * @param X            States, (p+1) x n_layers, row-major by state: X[s n_layers + l].
 *                     X[0] is the oldest (the seed) and X[p] the newest.
 * @param p            Order, 2 to kMaxCols + 1 (callers use >= kMinOrderP)
 * @param n_layers     Layers in the column
 * @param out          Extrapolated state T*, n_layers values (output)
 * @param cond_out     If not null, receives the condition number of the solve
 * @param rcond        Relative singular-value cutoff
 * @param gamma0_out   If not null, receives gamma_0, the weight on the seed
 * @param s_layer_out  If not null, receives the last difference |X[p] - X[p-1]|
 *                     of each layer, the statistic level2Hold() tests
 * @return False if the solve is not usable. out then holds X[p], so it is
 *         always a valid state.
 */
inline bool rreColumn(const double* X, int p, int n_layers, double* out,
                      double* cond_out, double rcond = kRcond,
                      double* gamma0_out = nullptr,
                      double* s_layer_out = nullptr) {
    const double* newest = X + static_cast<size_t>(p) * n_layers;
    if (s_layer_out) {
        // LAST difference only: |S_{N-1} - S_{N-2}| = |X[p] - X[p-1]|.
        const double* sl  = X + static_cast<size_t>(p)     * n_layers;
        const double* sl1 = X + static_cast<size_t>(p - 1) * n_layers;
        for (int l = 0; l < n_layers; ++l) s_layer_out[l] = std::fabs(sl[l] - sl1[l]);
    }
    auto fallback = [&]() {
        for (int l = 0; l < n_layers; ++l) out[l] = newest[l];
        if (cond_out) *cond_out = HUGE_VAL;
        if (gamma0_out) *gamma0_out = HUGE_VAL;
        return false;
    };
    if (p < 2 || n_layers <= 0 || p - 1 > kMaxCols) return fallback();

    // u_j = X_{j+1} - X_j. A is n_layers x (p-1), column-major, with column
    // j - 1 equal to u_j - u_0, and b = -u_0.
    std::vector<double> A(static_cast<size_t>(n_layers) * (p - 1));
    std::vector<double> b(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        const double u0 = X[static_cast<size_t>(1) * n_layers + l] - X[l];
        b[l] = -u0;
        for (int j = 1; j <= p - 1; ++j) {
            const double uj = X[static_cast<size_t>(j + 1) * n_layers + l]
                            - X[static_cast<size_t>(j) * n_layers + l];
            A[static_cast<size_t>(j - 1) * n_layers + l] = uj - u0;
        }
    }
    double beta[kMaxCols];
    minNormLstsq(A.data(), n_layers, p - 1, b.data(), beta, rcond, cond_out);

    double gam[kMaxCols + 1];
    double bsum = 0.0;
    for (int j = 0; j < p - 1; ++j) {
        if (!std::isfinite(beta[j])) return fallback();
        gam[j + 1] = beta[j];
        bsum += beta[j];
    }
    gam[0] = 1.0 - bsum;
    if (!std::isfinite(gam[0])) return fallback();

    if (gamma0_out) *gamma0_out = gam[0];

    // T* = sum_{j=0}^{p-1} gamma_j X_j. X_p enters only through u_{p-1}.
    for (int l = 0; l < n_layers; ++l) {
        double acc = 0.0;
        for (int j = 0; j < p; ++j) acc += gam[j] * X[static_cast<size_t>(j) * n_layers + l];
        out[l] = acc;
    }
    for (int l = 0; l < n_layers; ++l) {
        if (!std::isfinite(out[l])) return fallback();
    }
    return true;
}

/**
 * @brief Ring-buffer slot of the s-th snapshot, oldest first, at pass newest_cycle.
 *
 * Snapshot S_k is stored in slot k mod depth, so the p+1 snapshots in use are
 * in slots (newest_cycle - p + s) mod depth, s = 0..p, with depth = p+1.
 * An error here gives RRE a rotated sequence, whose result is finite and
 * plausible but wrong. The unit test calls this function for that reason.
 */
inline int ringSlot(int newest_cycle, int p, int s, int depth) {
    const int k = newest_cycle - p + s;
    return ((k % depth) + depth) % depth;
}

/// Contraction ratio num/den clamped to [1e-6, r_cap]. Returns r_cap if the
/// ratio is not finite or den <= 0.
inline double clampRhat(double num, double den, double r_cap) {
    if (!(den > 0.0) || !std::isfinite(num) || !std::isfinite(den)) return r_cap;
    double r = num / den;
    if (!std::isfinite(r)) return r_cap;
    return std::min(r_cap, std::max(1e-6, r));
}

/// Nearest-rank percentile q (0-1) of v. Reorders v. Returns 0 for an empty v.
inline double percentile(std::vector<float>& v, double q) {
    if (v.empty()) return 0.0;
    const size_t k = static_cast<size_t>(q * (v.size() - 1) + 0.5);
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return static_cast<double>(v[k]);
}

}  // namespace eqextrap
}  // namespace ptm

#endif  // PTM_THERMAL_EQ_EXTRAPOLATION_H
