/**
 * @file lateral_conduction.h
 * @brief Lateral heat conduction between neighboring facet columns.
 *
 * For one depth node k of the column grid, face i has heat capacity
 * C_i = (rho cp)_ik A_i h_k, with h_k the control-volume thickness of node k.
 * Neighbors i and j exchange heat through the conductance
 * G_ij = l_ij h_k / (d_i/k_i + d_j/k_j), a two-point flux in series through the
 * midpoint of the shared edge of length l_ij, with d_i the distance from the
 * centroid of face i to that midpoint. With L the graph Laplacian of G,
 * backwardEulerStep() solves (C + dt L) x = C T_old (backward Euler) or the two
 * stages of TR-BDF2 by Jacobi-preconditioned conjugate gradients. The thermal
 * engine does not call it. It uses Network, whose lateral term is backward Euler,
 * either solved together with the vertical Crank-Nicolson step (implicitCoupled,
 * the default thermal.lateral_scheme: monolithic) or split from it
 * (explicitIncrement and implicitBE, thermal.lateral_scheme: balanced). The
 * temperature is then advanced in flux form, Q_i = -dt sum_j G_ij (x_i - x_j) and
 * T_i += Q_i / C_i. G_ij = G_ji and the pair terms are antisymmetric, so
 * sum_i Q_i = 0 to round-off at any solver tolerance.
 *
 * The surface node (no heat capacity) and the bottom node (interior heat flow
 * condition) are not lateral nodes. The caller passes interior nodes 1..n-2 and
 * re-applies the bottom condition after a lateral step.
 */
#pragma once
#include <cstdint>
#include <vector>

#include "../mesh/lateral_adjacency.h"

namespace ptm {
namespace lateral {

/// Time integration of the lateral term. TR-BDF2 is L-stable and second order.
enum class Scheme { BackwardEuler, TRBDF2 };

/// Options for one lateral step.
struct SolverOptions {
    Scheme scheme = Scheme::TRBDF2;   // default for backwardEulerStep(). BackwardEuler is first order
    double rel_tol = 1e-8;   // ||b - A x||_2 / ||b||_2, per linear solve
    int    max_iter = 2000;   // set per run with iterationCap(Fo_max)
};

/// Iteration cap of the conjugate-gradient solve, max(200, ceil(50 sqrt(1 + 4 Fo_max))),
/// with Fo_max from maxFourier().
int iterationCap(double Fo_max);
/// Largest lateral Fourier number of one node layer, max_i dt sum_j G_ij / C_i,
/// for step dt [s]. Faces with C_i <= 0 are skipped.
double maxFourier(const Adjacency& adj, const std::vector<double>& G, const std::vector<double>& C, double dt);

/// Diagnostics of one lateral step.
struct StepStats {
    int    iterations = 0;          // conjugate-gradient iterations, summed over stages
    double rel_residual = 0.0;      // largest relative residual of the stages
    bool   capped = false;          // a solve stopped above rel_tol (iteration cap or breakdown)
    double sum_Q = 0.0;             // sum_i C_i dT_i, energy exchanged in total, zero to round-off
    double sum_abs_Q = 0.0;         // sum_i |C_i dT_i|, the scale for sum_Q
    double max_abs_dT = 0.0;        // largest temperature change [K]
    double Fo_max = 0.0;            // max_i dt sum_j G_ij / C_i for this step
    int64_t worst_face = -1;        // face with the largest |residual| when capped
};

struct Workspace {                  // reused across calls to avoid allocation per step
    std::vector<double> G, C, diag, b, x, r, z, p, Ap;
};

/// Conductance of each edge slot for node thickness h [m]:
/// G[3i+e] = l h / (d_i/k_i + d_j/k_j) on an active edge, else 0. k is the
/// conductivity of each face at this node [W m^-1 K^-1]. edge_active may be null
/// (all coupled edges active). G[3i+e] and the matching slot of face j are equal bit
/// for bit, which lateral energy conservation relies on.
void assembleConductance(const Adjacency& adj, const uint8_t* edge_active,
                         const double* k, double h, std::vector<double>& G);

/**
 * @brief One lateral step of length dt [s] on one depth node, in flux form.
 *
 * The scheme is opt.scheme (TR-BDF2 by default). Faces with no active edge or
 * zero capacity are left unchanged.
 *
 * @param adj          Face adjacency
 * @param edge_active  Active flag per edge slot, or null for all coupled edges
 * @param T            Temperature per face [K], updated in place
 * @param k            Conductivity per face [W m^-1 K^-1]
 * @param rhocp        Volumetric heat capacity per face [J m^-3 K^-1]
 * @param h            Node thickness [m]
 * @param dt           Step [s]
 * @param opt          Scheme and solver tolerance
 * @param ws           Scratch space reused across calls
 * @return Iterations, residual, energy sums and the capped flag.
 *
 * @note If st.capped is set, T is unchanged and the caller must stop the run.
 *       An unconverged iterate applied in flux form still conserves energy, but
 *       the update T_old - (dt/C) L x acts as an explicit step on the solver
 *       error and grows without bound.
 */
StepStats backwardEulerStep(const Adjacency& adj, const uint8_t* edge_active,
                            double* T, const double* k, const double* rhocp,
                            double h, double dt, const SolverOptions& opt, Workspace& ws);

/**
 * @brief Explicit stage of the balanced split: the lateral increment over tau [s].
 *
 * inc_i = tau sum_j G_ij (T_j - T_i) / C_i [K], with C_i = rhocp_i A_i h, at the
 * state at the start of the substep. The caller adds it as a source to the
 * vertical Crank-Nicolson step and removes it again before the implicit
 * backward-Euler correction. Faces with zero capacity get 0. Both sums are the
 * same for any thread count.
 *
 * @param adj        Face adjacency
 * @param G          Conductance per edge slot from assembleConductance() [W K^-1]
 * @param T          Temperature per face [K]
 * @param rhocp      Volumetric heat capacity per face [J m^-3 K^-1]
 * @param h          Node thickness [m]
 * @param tau        Substep [s]
 * @param inc        Receives the increment per face [K]
 * @param sum_q      Receives sum_i C_i inc_i, zero to round-off (may be null)
 * @param sum_abs_q  Receives sum_i |C_i inc_i| (may be null)
 */
void explicitIncrement(const Adjacency& adj, const std::vector<double>& G, const double* T,
                       const double* rhocp, double h, double tau, double* inc,
                       double* sum_q, double* sum_abs_q);

/// Lateral conduction length D* = 8 k / (pi h_eff) [m], with
/// h_eff = 4 eps sigma T^3 + sqrt(k rho cp) sqrt(omega) [W m^-2 K^-1]
/// (from Hayne et al., 2021, Methods E: the lateral flux into a disk of diameter D,
/// 2 D k dT, equals the vertical loss h_eff dT pi D^2/4 at D = D*).
/// k [W m^-1 K^-1], rho [kg m^-3], cp [J kg^-1 K^-1], T [K], omega the diurnal
/// angular frequency [rad s^-1].
double conductionLength(double k, double rho, double cp, double emissivity, double T, double omega);

/// Edge activation: edge (i, j) is active if min(l_i, l_j) < c max(D*_i, D*_j),
/// with l the facet size (mean edge length) and D* from conductionLength() at each
/// face's reference temperature. Returns 0 or 1 per edge slot [3 n_faces]. The test
/// is symmetric in i and j, so both slots of an edge agree. n_active_edges receives
/// the number of active edges, each counted once.
std::vector<uint8_t> edgeActivation(const Adjacency& adj, const std::vector<double>& Dstar,
                                    double c, int64_t* n_active_edges);

/**
 * @brief Balanced-split and coupled lateral stages on all capacitive node layers at once.
 *
 * Arrays are layer-major, [layer * n_faces + face]. Each kernel is one parallel
 * region over blocks of (layer, 8192-face chunk), which avoids the overhead of
 * one parallel region per layer.
 *
 * Per layer, every value is computed by the same expressions as the single-layer
 * functions above (assembleConductance, explicitIncrement, backwardEulerStep with
 * Scheme::BackwardEuler, iterationCap, maxFourier). Every reduction that feeds
 * the state uses fixed 8192-element chunks, each summed in index order, with the
 * chunk partials summed serially. Results are therefore the same bit for bit for
 * any thread count (test_lateral_network N1). Against the single-layer functions
 * they agree to round-off but not bit for bit, because libthermal is compiled with
 * -ffast-math and the compiler may contract the two loop shapes differently. The
 * energy closure diagnostic (sum Q / sum |Q|) is also chunked, so its last digits
 * differ from a serial sum. It does not feed the state.
 */
class Network {
public:
    struct Stats {
        int     iterations = 0;          // PCG iterations summed over layers
        double  fo_max = 0.0;            // max over layers of max_i dt sum_j G_ij / C_i
        double  closure_worst = 0.0;     // max over layers of |sum_i Q_i| / sum_i |Q_i|
        bool    capped = false;          // some layer hit its iteration cap (or CG broke down)
        int     capped_layer = -1;       // first such layer (0-based node-layer index)
        int     cap = 0;                 // that layer's iteration cap
        int     capped_iterations = 0;
        double  capped_rel_residual = 0.0;
        int64_t worst_face = -1;         // that layer's largest-|residual| face
        double  capped_fo = 0.0;
    };

    /// Set up for adjacency adj and node thicknesses h [m], one per layer. adj and
    /// edge_active (null: every coupled edge) must outlive the network.
    /// n_threads <= 0 uses the OpenMP default.
    void init(const Adjacency* adj, const uint8_t* edge_active, std::vector<double> h, int n_threads);
    int     layers() const { return n_layers_; }
    int64_t faces() const { return nf_; }

    /// Conductances G of all layers from K [W m^-1 K^-1], and capacities
    /// C = RC area h from RC = rho cp [J m^-3 K^-1], both at the state at the start
    /// of the substep. Must precede each of the stages below.
    void assemble(const double* K, const double* RC);
    /// Explicit stage: inc = tau sum_j G_ij (T_j - T_i) / C_i [K], 0 where C_i <= 0.
    /// Returns the largest per-layer energy closure |sum q| / sum |q| (round-off).
    double explicitIncrement(const double* T, double tau, double* inc);
    /// Implicit backward-Euler stage. Per layer, solves (C + tau L) x = C T by
    /// Jacobi-preconditioned conjugate gradients from x = T, with cap
    /// iterationCap(Fo) for that layer, then sets T += Q / C with Q the flux form of x.
    /// @note If Stats.capped is set, no layer is changed and the caller must stop the run.
    Stats implicitBE(double* T, double tau, double rel_tol);

    /**
     * @brief Vertical Crank-Nicolson and backward-Euler lateral conduction solved as one system.
     *
     * Per face and layer l the rows are
     *
     *     a x[l-1] + b x[l] + c x[l+1] + (tau / C_l) sum_j G_lj (x_l - x_j) = d
     *
     * with no operator splitting. A, B, Cc, D [n_layers * nf] are the row-normalized
     * Crank-Nicolson coefficients of the interior nodes as
     * thermal::buildTridiagonalSystemBatch leaves them: the surface and bottom values are
     * folded into d, and A of the top row and Cc of the bottom row are 0. Scaling each
     * row by C/tau makes the operator symmetric positive definite, because
     * h p = 1/dz_up and h q = 1/dz_down, where p and q are the factors of
     * Hayne et al. (2017, Eq. A18) (g1 and g2 in the code), dz_up and dz_down are the
     * spacings to the shallower and deeper neighbor nodes, and h = (dz_up + dz_down)/2 is
     * the node thickness used in C. Each off-diagonal is then -(area/2) K/dz, the same in
     * both rows it couples. The system is solved by conjugate gradients with an exact tridiagonal
     * (Thomas) solve of each column as preconditioner. The lateral flux of the
     * converged iterate, antisymmetric and summing to zero to round-off, is then applied
     * as a source and each column is solved exactly, T_out = tridiag^-1 (D + src), so
     * lateral energy is conserved to round-off. The backward-Euler lateral term is
     * L-stable, with no lateral overshoot at any Fourier number.
     *
     * @param A, B, Cc, D  Row-normalized Crank-Nicolson coefficients and right-hand side,
     *                     n_layers * nf, layer-major
     * @param tau          Substep [s]
     * @param rel_tol      Relative residual tolerance of the solve
     * @param T_out        Receives the new interior temperatures [K]
     * @return Iteration, closure and capped diagnostics.
     *
     * @note assemble(K, RC) at the state at the start of the substep must precede this.
     *       If Stats.capped is set, T_out is not written.
     */
    Stats implicitCoupled(const double* A, const double* B, const double* Cc, const double* D,
                          double tau, double rel_tol, double* T_out);

private:
    const Adjacency* adj_ = nullptr;
    const uint8_t* act_ = nullptr;
    std::vector<double> h_;
    int n_layers_ = 0, nt_ = 0;
    int64_t nf_ = 0, nc_ = 0;                       // faces, chunks per layer
    std::vector<double> G_, C_;                     // [L * 3nf], [L * nf]
    std::vector<double> diag_, x_, r_, z_, p_, Ap_, rhs_;   // [L * nf]
    std::vector<double> part_;                      // [L * nc] chunk partials
    // Starting guess of the coupled solve: the uncoupled column solve plus the lateral
    // correction (x_converged - x_column) of the previous converged solve. It changes
    // only where the iteration starts. With zero coupling the final column solve uses D
    // alone, so T_out does not depend on it.
    std::vector<double> corr_, x0_;                 // [L * nf]
    bool have_corr_ = false;
};

}  // namespace lateral
}  // namespace ptm
