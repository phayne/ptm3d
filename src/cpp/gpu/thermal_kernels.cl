
// Embedded OpenCL kernel source for PTM thermal solver
#define MAX_LAYERS 64

// Stefan-Boltzmann. OpenCL cannot include constants/stefan_boltzmann.h, so this
// literal is checked against ptm::kStefanBoltzmann by the static_assert below
// getEmbeddedKernelSource(); the two cannot drift.
#ifndef SIGMA
#define SIGMA 5.670374419e-8f
#endif

// --------------------------------------------------------------------------
// Regolith conductivity laws. DEVICE MIRROR of
// src/cpp/thermal/conductivity_model.h -- keep the two in step; both are
// checked against the paper's published values by
// src/cpp/tools/test_conductivity_model.cpp.
//
//   cond_model == 0 : Hayne et al. (2017)      k = kc*(1 + R350*T^3)   [DEFAULT]
//   cond_model == 1 : Martinez & Siegler (2021) JGR Planets 126, e2021JE006829
//                     Eq. 10: k = (A1*rho-A2)*k_am(T) + (B1*rho-B2)*T^3
//                     Eq.  9: k_am(T) = Ac + Bc/T^4 + Cc/T^3 + Dc/T^2 + Ec/T
//                                     + Fc*T + Gc*T^2 + Hc*T^3 + Ic*T^4
//
// `rho` is already a per-node buffer on this path (see the kernels below), so
// Martinez needs NO new device buffer. The T floor of 2.7 K is PTM3D's own
// ABSOLUTE_ZERO_K: Eq. 9 diverges negative as T -> 0 and the solver never lets
// a node below the CMB, so the clamp is a domain restriction, not a fudge.
// --------------------------------------------------------------------------
#define PTM_MARTINEZ_TMIN 2.7f

// Eq. 9 without the domain clamp; callers pass t >= PTM_MARTINEZ_TMIN. Split
// out so martinez_k does not re-clamp a value it has already clamped, in a
// loop that runs per node, per substep, per timestep.
inline float martinez_kam_at_or_above(float t) {
    float it = 1.0f / t;
    float it2 = it * it;
    float it3 = it2 * it;
    float it4 = it2 * it2;
    float t2 = t * t;
    float t3 = t2 * t;
    float t4 = t2 * t2;
    return -0.203297f
         + (-11.472f)     * it4
         + ( 22.5793f)    * it3
         + (-14.3084f)    * it2
         + (  3.41742f)   * it
         + (  0.01101f)   * t
         + ( -2.8049e-5f) * t2
         + (  3.35837e-8f)* t3
         + (-1.40021e-11f)* t4;
}

inline float martinez_k(float T, float rho) {
    float t = fmax(T, PTM_MARTINEZ_TMIN);
    float a = 5.0821e-6f  * rho - 5.1e-3f;
    float b = 2.0022e-13f * rho - 1.953e-10f;
    return a * martinez_kam_at_or_above(t) + b * (t * t * t);
}

// cond_model==0 reproduces the historical `kc * (1 + R350*T^3)` expression
// exactly (same operations, same order), so the default path is unchanged.
inline float compute_k_model(float T, float kc, float rho, float R350, int cond_model) {
    if (cond_model == 1) return martinez_k(T, rho);
    float T3 = T * T * T;
    return kc * (1.0f + R350 * T3);
}

inline float compute_cp(float T, float cp0, __constant float* cp_coeffs, int n_coeffs) {
    // Polynomial: cp = cp0 + T * (c0 + T * (c1 + T * (c2 + ...)))
    // Horner form for coefficients: result = c[n-1]; then result = result*T + c[i] for i=n-2..0
    // Final: cp = cp0 + T * result
    if (n_coeffs == 0) return cp0;
    float result = cp_coeffs[n_coeffs - 1];
    for (int i = n_coeffs - 2; i >= 0; --i) {
        result = result * T + cp_coeffs[i];
    }
    // IMPORTANT: cp = cp0 + T * result, NOT cp0 * result!
    return cp0 + T * result;
}

__kernel void materialUpdateKernel(
    __global const float* T,
    __global float* k,
    __global float* cp,
    __global float* kappa,
    __global const float* rho,
    __global const float* kc,
    float R350,
    __constant float* cp_coeffs,
    int n_cp_coeffs,
    float cp0,
    int n_faces,
    int n_layers,
    int cond_model)          // 0 = Hayne 2017 (default), 1 = Martinez 2021
{
    int idx = get_global_id(0);
    int total = n_faces * n_layers;
    if (idx >= total) return;

    float T_val = T[idx];
    float kc_val = kc[idx];
    float rho_val = rho[idx];

    float k_val = compute_k_model(T_val, kc_val, rho_val, R350, cond_model);
    float cp_val = compute_cp(T_val, cp0, cp_coeffs, n_cp_coeffs);
    if (cp_val <= 0.0f) cp_val = 800.0f;

    k[idx] = k_val;
    cp[idx] = cp_val;
    kappa[idx] = k_val / (rho_val * cp_val);
}

__kernel void combinedThermalKernel(
    __global float* T_global,
    __global float* k_global,
    __global float* cp_global,
    __global float* kappa_global,
    __global const float* rho,
    __global const float* kc,
    __global const float* flux,
    __global const float* emissivity,
    __global const float* z,
    __global const float* T_deep,
    __global const float* Qb,
    float R350,
    __constant float* cp_coeffs,
    int n_cp_coeffs,
    float cp0,
    float sigma,
    float dt,
    int n_faces,
    int n_layers,
    int cond_model)          // 0 = Hayne 2017 (default), 1 = Martinez 2021
{
    int face = get_global_id(0);
    if (face >= n_faces) return;
    if (n_layers > MAX_LAYERS) return;

    float T_local[MAX_LAYERS];
    float k_local[MAX_LAYERS];
    float cp_local[MAX_LAYERS];
    float kappa_local[MAX_LAYERS];
    float a[MAX_LAYERS];
    float b[MAX_LAYERS];
    float c[MAX_LAYERS];
    float d[MAX_LAYERS];

    // Load and compute material properties
    for (int i = 0; i < n_layers; ++i) {
        int idx = i * n_faces + face;
        float T_val = T_global[idx];
        float kc_val = kc[idx];
        float rho_val = rho[idx];

        T_local[i] = T_val;
        k_local[i] = compute_k_model(T_val, kc_val, rho_val, R350, cond_model);
        cp_local[i] = compute_cp(T_val, cp0, cp_coeffs, n_cp_coeffs);
        if (cp_local[i] <= 0.0f) cp_local[i] = 800.0f;
        kappa_local[i] = k_local[i] / (rho_val * cp_local[i]);
    }

    float eps = emissivity[face];
    float Q_surf = flux[face];
    float T_bottom = T_deep[face];
    float Q_bottom = Qb[face];

    // Surface layer
    {
        float dz = z[1] - z[0];
        float dz2 = dz * dz;
        float Fo = kappa_local[0] * dt / dz2;
        float T3 = T_local[0] * T_local[0] * T_local[0];
        float rad = 4.0f * eps * sigma * T3 * dz / k_local[0];

        a[0] = 0.0f;
        b[0] = 1.0f + Fo + 0.5f * rad;
        c[0] = -Fo;

        float Q_rad_old = eps * sigma * T_local[0] * T3;
        float rho_0 = rho[face];
        d[0] = (1.0f - Fo) * T_local[0] + Fo * T_local[1]
             + dt * (Q_surf - Q_rad_old) / (rho_0 * cp_local[0] * dz);
    }

    // Interior layers - flux-based formulation matching CPU code
    for (int i = 1; i < n_layers - 1; ++i) {
        float dz_minus = z[i] - z[i - 1];
        float dz_plus = z[i + 1] - z[i];
        float dz_avg = 0.5f * (dz_minus + dz_plus);

        // Grid coefficients (matching CPU g1, g2 formulation)
        float g1 = 1.0f / (dz_minus * dz_avg);  // coupling to i-1
        float g2 = 1.0f / (dz_plus * dz_avg);   // coupling to i+1

        // Flux-based: use k[i-1] for lower interface, k[i] for upper
        float alpha = g1 * k_local[i - 1];
        float beta = g2 * k_local[i];
        float inv_rhocp = dt / (rho[i * n_faces + face] * cp_local[i]);

        a[i] = -0.5f * inv_rhocp * alpha;
        b[i] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
        c[i] = -0.5f * inv_rhocp * beta;

        // RHS: Crank-Nicolson explicit part
        d[i] = T_local[i] + 0.5f * inv_rhocp * (
            alpha * T_local[i - 1]
            - (alpha + beta) * T_local[i]
            + beta * T_local[i + 1]);
    }

    // Bottom layer
    {
        int i = n_layers - 1;
        int idx = i * n_faces + face;
        float dz = z[i] - z[i - 1];
        float dz2 = dz * dz;
        float Fo = kappa_local[i] * dt / dz2;

        a[i] = -0.5f * Fo;
        b[i] = 1.0f + 0.5f * Fo;
        c[i] = 0.0f;

        d[i] = 0.5f * Fo * T_local[i - 1]
             + (1.0f - 0.5f * Fo) * T_local[i]
             + 0.5f * Fo * T_bottom;

        if (Q_bottom != 0.0f) {
            float rho_n = rho[idx];
            d[i] += dt * Q_bottom / (rho_n * cp_local[i] * dz);
        }
    }

    // Thomas algorithm
    for (int i = 1; i < n_layers; ++i) {
        float m = a[i] / b[i - 1];
        b[i] = b[i] - m * c[i - 1];
        d[i] = d[i] - m * d[i - 1];
    }

    T_local[n_layers - 1] = d[n_layers - 1] / b[n_layers - 1];
    for (int i = n_layers - 2; i >= 0; --i) {
        T_local[i] = (d[i] - c[i] * T_local[i + 1]) / b[i];
    }

    // Write back
    for (int i = 0; i < n_layers; ++i) {
        int idx = i * n_faces + face;
        T_global[idx] = T_local[i];
        k_global[idx] = k_local[i];
        cp_global[idx] = cp_local[i];
        kappa_global[idx] = kappa_local[i];
    }
}

// Persistent thermal kernel - processes ALL timesteps on GPU
// Uses internal sub-stepping to maintain numerical stability when output dt is large
// Surface energy balance Newton, shared by the trajectory solve and the
// read-only output-frame solve of persistentThermalKernel (PTM-808). The body
// is the kernel's former inline block, verbatim; see the kernel for the
// specification it mirrors (the CPU solveSurfaceBC()).
inline float surface_newton(float Q_surf, float T1, float k0, float dz,
                            float eps, float sigma,
                            float* f_out, float* h_rad_out, int* iter_out) {
    // Initial guess: the UPPER end of the root bracket.
    //
    // f(T) = Qs + k0*(T1 - T)/dz - eps*sigma*T^4 is strictly
    // decreasing, and f(T_eq)*f(T1) <= 0 for T_eq = (Qs/(eps*sigma))^0.25
    // (f(T_eq) = k0*(T1-T_eq)/dz, f(T1) = eps*sigma*(T_eq^4 - T1^4)),
    // so the unique root is ALWAYS bracketed by [min(T_eq,T1), max(T_eq,T1)].
    // Starting at the upper end also puts Newton on the side where the
    // concave f (f'' = -12*eps*sigma*T^2 < 0) converges monotonically.
    //
    // PTM-115: starting at T_eq unconditionally when Qs > 0 is the
    // defect. As Qs -> 0+, T_eq -> 0, while the step limiter below
    // caps growth at 1.5x per iteration over max_iter=10 -> the
    // iterate can travel at most 1.5^10 = 57.665x from the guess.
    // Any face with 0 < Qs < eps*sigma*(T_root/57.665)^4 (~5e-7 W/m^2
    // for a 100 K root) therefore returned an under-converged,
    // spuriously COLD surface temperature, exactly 1.5^10 * T_eq.
    // Sunlit faces have T_eq >= T1 and are bit-unchanged.
    float T_surf = T1;
    if (Q_surf > 0.0f) {
        // Equilibrium temperature (sqrt(sqrt(x)) = x^0.25, more accurate)
        float x = Q_surf / (eps * sigma);
        float T_eq = native_sqrt(native_sqrt(x));
        if (T_eq > T_surf) T_surf = T_eq;
    }

    // Exit when the RADIATIVELY NORMALIZED residual is small:
    //   |f| <= max(tol_K*4*eps*sigma*T0^3, 2*|df|*FLT_EPSILON*T0)
    // with omega = 1.0 and max_iter = 10.
    //
    // THE SECOND TERM IS LOAD-BEARING ON THIS PATH. In float32 the
    // residual test's own round-off noise is 1.08e-4 K at 24 K on
    // the moon3d grid -- i.e. AT tol_K -- so without the floor a
    // fully converged iterate cannot certify convergence and spins
    // to the iteration cap on essentially every cold face. The
    // achieved residual is written out per face below so a run that
    // is limited by that floor rather than by tol_K says so.
    float f = 0.0f;
    float h_rad = 0.0f;
    int   iter = 0;
    for (; iter < 10; ++iter) {
        float T0 = T_surf;
        float T3 = T0 * T0 * T0;

        // f = Qs + k*(T1 - T0)/dz - eps*sigma*T0^4
        f = Q_surf + k0 * (T1 - T0) / dz - eps * sigma * T3 * T0;

        // df/dT0 = -k/dz - 4*eps*sigma*T0^3
        float df = -k0 / dz - 4.0f * eps * sigma * T3;

        if (fabs(df) < 1e-10f) df = -1e-10f;

        h_rad = 4.0f * eps * sigma * T3;

        // MIN_ITER = 1: testing before the first step turns a
        // Qb = 0 column into a continuum of accepted states of
        // width tol_K, so it stops wherever it happens to be.
        if (iter > 0) {
            float tol_res = 1.0e-4f * h_rad;
            float tol_ulp = 2.0f * fabs(df) * FLT_EPSILON * T0;
            if (fabs(f) <= tol_res || fabs(f) <= tol_ulp) break;
        }

        float dT_nr = f / df;   // relaxation omega = 1.0

        // Robust-Newton step limiter (globalization, NOT an output
        // clamp). For very cold, low-conductivity faces (PSR floors)
        // df = -k/dz - 4 eps sigma T^3 -> 0 as both terms vanish, so
        // an unguarded Newton step overshoots past the unique
        // positive root of the monotonic f(T) into NEGATIVE T,
        // collapsing the column. Capping the COOLING step at 0.5*T0
        // keeps every iterate strictly positive. The GROWTH side is
        // 4*T0 rather than 0.5*T0, which at 1.5x/iteration imposed a
        // factor-57.7 ceiling over 10 iterations; that ceiling is
        // unreachable from the max(T_eq, T1) seed, and widening it
        // means the code does not silently depend on that premise.
        // The final temperature is still set by physics (the root of
        // f), not bounded to a fixed range.
        float cool_cap   = 0.5f * T0;
        float growth_cap = 4.0f * T0;
        if (dT_nr >  cool_cap)   dT_nr =  cool_cap;
        if (dT_nr < -growth_cap) dT_nr = -growth_cap;
        T_surf = T0 - dT_nr;
    }
    *f_out = f;
    *h_rad_out = h_rad;
    *iter_out = iter;
    return T_surf;
}

#ifdef PTM_COLUMN_MIDPOINT
// PTM-846 / PTM-855 (midpoint step only). The surface a frame reports: the
// massless surface solved with flux Q against the interior node T1, with
// k0 = k(T0) iterated to self-consistency. DEVICE MIRROR of the
// output_surface_self_consistent_k0 branch of thermal::outputSurfaceTempBatch:
// on the midpoint step the stored layer 0 (T0_stored, the k0 seed) is the
// step's MIDPOINT surface, half a substep stale, so k0 taken from it is an
// O(dt) error in an otherwise second-order step. The CPU stops at
// |dT| < 1e-9 K in double; float32 stops at 2 ulp (or the CPU's 8 passes).
// Every solve feeds the surface-BC certificate, as the legacy frame solve does.
inline float midpoint_frame_surface(float Q, float T0_stored, float T1,
                                    float kc0, float rho0, float R350, int cond_model,
                                    float dz0, float eps, float sigma,
                                    __global float* surf_resid_K,
                                    __global int* surf_iters, int face) {
    float f = 0.0f, h = 0.0f;
    int it = 0;
    float k0 = compute_k_model(T0_stored, kc0, rho0, R350, cond_model);
    float T = surface_newton(Q, T1, k0, dz0, eps, sigma, &f, &h, &it);
    float r = (h > 0.0f) ? fabs(f) / h : fabs(f);
    if (r > surf_resid_K[face]) surf_resid_K[face] = r;
    if (it > surf_iters[face]) surf_iters[face] = it;
    for (int pass = 0; pass < 8; ++pass) {
        k0 = compute_k_model(T, kc0, rho0, R350, cond_model);
        float Ti = surface_newton(Q, T1, k0, dz0, eps, sigma, &f, &h, &it);
        r = (h > 0.0f) ? fabs(f) / h : fabs(f);
        if (r > surf_resid_K[face]) surf_resid_K[face] = r;
        if (it > surf_iters[face]) surf_iters[face] = it;
        const int done = fabs(Ti - T) <= 2.0f * FLT_EPSILON * T;
        T = Ti;
        if (done) break;
    }
    return T;
}
#endif

#ifdef PTM_COLUMN_COMPENSATED
// --------------------------------------------------------------------------
// PTM-1058 (thermal.gpu_column_precision: compensated). FLOAT32 STAGNATION.
// The column state is float32 and every substep adds an increment to it. Deep
// in the column that increment is a few 1e-6 K, below half the float32 spacing
// of a 100-250 K temperature (ulp/2 = 3.8e-6 K at 64-128 K, 7.6e-6 K at
// 128-256 K), so the add rounds it away: the node freezes, or (increments of
// about one ulp) keeps a biased fraction of the change. The compensated program
// holds each interior node as T_local + T_lo (two float32, the pair carrying
// about 48 bits), forms the Crank-Nicolson right-hand side from neighbor
// DIFFERENCES of both parts, solves for the INCREMENT and adds it with
// comp_add. The scheme is the legacy (or midpoint) scheme exactly; only the
// rounding of the state changes. The surface node is re-solved every substep
// and carries no compensation.
//
// comp_add: (*hi, *lo) <- (*hi, *lo) + inc, Fast2Sum (Dekker 1971): exact when
// |*hi| >= |inc + *lo|, which holds for a temperature (> T_geo, ~24 K) and its
// per-substep change. The program is built with -cl-fast-relaxed-math, which
// PERMITS reassociation; a compiler that folded y - (t - hi) to 0 would turn
// this back into a plain float32 sum without a sound. compensationProbeKernel
// below runs the SAME function at program build, and the host refuses to run
// if the compensation did not survive (thermal_opencl.cpp, buildKernels).
inline void comp_add(float* hi, float* lo, float inc) {
    const float y = inc + *lo;
    const float t = *hi + y;
    *lo = y - (t - *hi);
    *hi = t;
}

// Build-time self-test of comp_add on this device, with this program's
// options. out[0..1] = (hi, lo) after n adds of inc to 150 K; out[2] = the
// plain float32 sum. The host checks hi + lo against the exact sum.
__kernel void compensationProbeKernel(__global float* out, int n, float inc) {
    if (get_global_id(0) != 0) return;
    float hi = 150.0f, lo = 0.0f, plain = 150.0f;
    for (int i = 0; i < n; ++i) {
        comp_add(&hi, &lo, inc);
        plain = plain + inc;
    }
    out[0] = hi;
    out[1] = lo;
    out[2] = plain;
}
#endif

__kernel void persistentThermalKernel(
    __global float* T_global,
    __global float* k_global,
    __global float* cp_global,
    __global float* kappa_global,
    __global const float* rho,
    __global const float* kc,
    __global const float* flux_all,
    __global float* output_temps,
    __global const float* emissivity,
    __global const float* z,
    __global const float* T_deep,
    __global const float* Qb,
    float R350,
    __constant float* cp_coeffs,
    int n_cp_coeffs,
    float cp0,
    float sigma,
    float dt_output,  // OUTPUT timestep (may be large, e.g., hours)
    int n_faces,
    int n_layers,
    int n_timesteps,
    // Schorghofer & Taylor (2007) ice-stability accumulator (optional).
    // When do_accumulate != 0, ⟨E(T(z,t))⟩ is summed per face × layer
    // for every output timestep in [accum_start, accum_end).
    __global float* avg_E_accum,
    int do_accumulate,
    int accum_start,   // first GLOBAL output timestep at which to accumulate
    int accum_end,     // one past last GLOBAL output timestep to accumulate
    // Phase R (R2): global timestep offset for in-solver dispatch
    // self-chunking. A logical session of N output timesteps may be split by
    // the host into sub-dispatches [0,s),[s,2s),... with a clFinish between
    // them to keep each command buffer under the machine watchdog ceiling.
    // Each sub-dispatch runs a LOCAL loop t in [0,n_timesteps) but reads flux
    // from / writes output to the GLOBAL slot (t_offset + t), continuing the
    // T(z) profile it inherits in T_global. t_offset == 0 (the un-chunked
    // case) makes every indexed expression textually identical to pre-R2.
    int t_offset,
    // Phase R (R2 fix, PORT-R2-01): per-face frozen von-Neumann substep count.
    // Written on the first sub-dispatch of a session (t_offset==0), read on the
    // rest, so a self-chunked session integrates with the SAME substep count as
    // the un-chunked dispatch would. Re-derived at each cycle entry.
    __global int* n_substeps_frozen,
    // Regolith conductivity law: 0 = Hayne 2017 (default), 1 = Martinez &
    // Siegler 2021. Appended LAST on purpose so the hard-coded arg indices
    // kArgNTimesteps(20) / kArgTOffset(25) above stay valid.
    int cond_model,
    // Per-face surface-BC certificate: max over this session's substeps of the
    // achieved |f| / (4 eps sigma T^3) [K] from the surface Newton. Appended
    // after cond_model for the same reason cond_model was appended last.
    __global float* surf_resid_K,
    // Companion: max Newton steps this face took in any substep. Without it the
    // round-off floor's COST is invisible from outside the kernel -- the
    // residual alone cannot distinguish "exited in 2 steps at the precision
    // limit" from "spun to the 10-step cap and ended at the same place".
    __global int* surf_iters,
    // Subsurface temperature-map accumulator (optional). DEVICE MIRROR of
    // thermal::depthmap::Accumulator::addColumn (src/cpp/thermal/
    // depth_map_plan.h) -- keep the two in step; the CPU-vs-GPU agreement gate
    // is what holds them together, not inspection.
    //
    // Each buffer is n_depths x n_faces, depth-major, and every work item owns
    // its own face column, so no atomics are required -- the same property the
    // Schorghofer accumulator above relies on.
    //
    // The sample is taken at exactly the instant output_temps[tg] is stored,
    // with node 0 replaced by the value stored there. Nothing else reproduces
    // statistics/temperature_*.bin at z = 0: T_local[0] at any other point in
    // the interval carries a different epoch's flux, and the T_geo floor is
    // applied to the frame but not to the raw iterate.
    __global float* depth_sum,        // running sum of T(z_d) over the window
    __global float* depth_max,
    __global float* depth_min,
    __global const int*   depth_j,    // lower bracketing node, per depth
    __global const float* depth_w,    // weight on node j+1, per depth
    int n_depths,
    int do_depth_accum,
    int depth_accum_start,            // first GLOBAL output step to fold in
    int depth_accum_end,              // one past the last
    // PTM-808: surface forcing WITHIN an output interval. The CPU solvers
    // interpolate the flux linearly across [times[tg], times[tg+1]] at each
    // substep midpoint, alpha = (s + 0.5)/n_sub; this kernel held flux[tg]
    // over the whole interval, which puts the forcing half an interval early
    // on average and is what moved GPU T_max off the CPU's (MEASURED: up to
    // 21.9 K on a 4990-face crater at 6 h cadence, 2026-11-03). Appended LAST so every
    // hard-coded arg index above stays valid.
    //   flux_mode 0: hold flux[tg] (pre-PTM-808, kept for reproduction only)
    //   flux_mode 1: interpolate; the interval after the session's last frame
    //                uses flux_next (the host supplies the next epoch's flux)
    //   flux_mode 2: interpolate; no next frame exists, so the session's last
    //                interval holds (the host says so once per run)
    // Frame tg itself is unchanged in meaning: the surface re-solved with
    // flux[tg] against the interior at times[tg], read-only.
    int n_session,                    // frames in flux_all (the session length)
    __global const float* flux_next,  // n_faces: flux one interval past the last frame
    int flux_mode,
    // GPU watchdog substep cap (N_SUBSTEPS_MAX below): set to 1 for every face
    // whose Fo-limited substep count the cap shortened, so the host can report
    // it instead of the cap binding silently. Output only; no computed value
    // reads it. Appended LAST, like every arg above.
    __global int* substep_cap_hit,
    // PTM-846 (OPT-IN, thermal.column_step: midpoint). Read only when the
    // program is built with -DPTM_COLUMN_MIDPOINT (the legacy program ignores
    // both): the number of midpoint passes (2 = the scheme) and the host's
    // substep count per output interval, n_sub = max(8, ceil(dt_out/(P/1024))),
    // the CPU's rule, computed once on the host in double.
    int midpoint_passes,
    int midpoint_n_sub
#ifdef PTM_COLUMN_COMPENSATED
    // PTM-1058 (compensated program only; arg 45): the low float32 part of the
    // column state, same layout as T_global. Read at entry, written at exit, so
    // it persists across sub-dispatches, cycles and calls exactly as T_global
    // does. A zero T_lo is an exactly representable state (no compensation).
    , __global float* T_lo_global
#endif
    )
{
    int face = get_global_id(0);
    if (face >= n_faces) return;
    if (n_layers > MAX_LAYERS) return;

    float T_local[MAX_LAYERS];
    float k_local[MAX_LAYERS];
    float cp_local[MAX_LAYERS];
    float kappa_local[MAX_LAYERS];
    float a[MAX_LAYERS];
    float b[MAX_LAYERS];
    float c_coef[MAX_LAYERS];
    float d[MAX_LAYERS];
    float kc_local[MAX_LAYERS];
    float rho_local[MAX_LAYERS];
#ifdef PTM_COLUMN_MIDPOINT
    float Tn[MAX_LAYERS];   // PTM-846: start-of-step column (private, +MAX_LAYERS floats)
#endif
#ifdef PTM_COLUMN_COMPENSATED
    float T_lo[MAX_LAYERS];  // PTM-1058: low part of the state (T = T_local + T_lo)
    float dT[MAX_LAYERS];    // PTM-1058: the solved per-substep increment
#endif

    // Load initial state
    for (int i = 0; i < n_layers; ++i) {
        int idx = i * n_faces + face;
        T_local[i] = T_global[idx];
        kc_local[i] = kc[idx];
        rho_local[i] = rho[idx];
#ifdef PTM_COLUMN_COMPENSATED
        T_lo[i] = T_lo_global[idx];
#endif
    }

    float eps = emissivity[face];
    float Q_bottom = Qb[face];  // Interior heat flux (W/m²)

    // Geothermal-equilibrium temperature: the coldest a surface radiating
    // against the interior heat flux Qb can sustain in steady darkness,
    // T_geo = (Qb/(eps*sigma))^0.25 (all of Qb exits at the surface as
    // radiation). Used as a physics-based low-side floor at the end of each
    // substep; 0 (disabled) when Qb <= 0.
    float T_geo = (Q_bottom > 0.0f)
        ? native_sqrt(native_sqrt(Q_bottom / (eps * sigma))) : 0.0f;

    // Sub-step count per output interval. Phase R (R2 fix, PORT-R2-01): the
    // von-Neumann count depends on the session-ENTRY T (kappa falls as the
    // surface warms), so a self-chunked session MUST reuse one count across its
    // sub-dispatches or the integration drifts (~0.02 K, ceiling-dependent =>
    // fails bit-identity). Derive-and-FREEZE on the first sub-dispatch
    // (t_offset==0), reuse on the rest. Because t_offset resets to 0 at each
    // cycle's entry, each cycle re-derives from ITS entry T — identical to the
    // pre-R2 single-dispatch-per-cycle behavior (this is what keeps multi-cycle
    // unsplit==pre-R2). The frozen value is the INT; dt is recomputed from the
    // SAME int below (bit-exact), never cached as a float.
    int n_substeps;
#ifdef PTM_COLUMN_MIDPOINT
    // PTM-846: the midpoint step's substep count is the CPU rule, a pure
    // function of dt_out and the body's day, so it is the same for every face
    // and every cycle; the host computed it (and checked it against the
    // watchdog cap and the P/384 accuracy guard) before the launch. The Fo
    // count below does not apply: the scheme is unconditionally stable and its
    // accuracy is set by dt/P, not by the top cell's Fourier number.
    n_substeps = midpoint_n_sub;
    if (t_offset == 0) n_substeps_frozen[face] = n_substeps;
#else
    if (t_offset == 0) {
        // Compute stable timestep based on von Neumann criterion (Fo < 0.5)
        // Need to compute kappa first to get stable dt
        // Use initial temperature to estimate kappa
        float max_kappa = 0.0f;
        float min_dz2 = 1e10f;
        for (int i = 0; i < n_layers; ++i) {
            float k_val = compute_k_model(T_local[i], kc_local[i], rho_local[i], R350, cond_model);
            float cp_val = compute_cp(T_local[i], cp0, cp_coeffs, n_cp_coeffs);
            if (cp_val <= 0.0f) cp_val = 800.0f;
            float kappa_val = k_val / (rho_local[i] * cp_val);
            if (kappa_val > max_kappa) max_kappa = kappa_val;

            if (i > 0) {
                float dz = z[i] - z[i-1];
                float dz2 = dz * dz;
                if (dz2 < min_dz2) min_dz2 = dz2;
            }
        }

        // Stable dt: Fo = kappa * dt / dz^2 < 0.49
        float dt_stable = 0.49f * min_dz2 / max_kappa;

        // Clamp dt_stable to reasonable range. The lower bound is the
        // larger of:
        //   - 1 second (legacy floor for fine-event resolution), and
        //   - dt_output / N_SUBSTEPS_MAX, which caps per-output-step
        //     substeps to a value that keeps the persistent kernel below
        //     the macOS GPU-watchdog timeout (~5–10 s default).
        // Without this second floor, very cold checkpoint states (24 K
        // PSR floors) yield tiny cp(T), large kappa = k/(rho·cp), tiny
        // dt_stable per the CFL criterion, and worst-case work-items
        // accumulate enough substeps that the kernel never finishes
        // within the watchdog window — causing the AMD driver to abort
        // with gpusKillClientExt.
        const int N_SUBSTEPS_MAX = 200;  // 432 s / step at dt_output = 86400 s
        float min_dt_stable = dt_output / (float)N_SUBSTEPS_MAX;
        if (min_dt_stable < 1.0f) min_dt_stable = 1.0f;
        // Report, never bind silently: the floor (the watchdog cap, or the 1 s
        // floor) lengthened this face's substep beyond what Fo < 0.49 asked.
        // A comparison only; dt_stable is unchanged by it.
        if (dt_stable < min_dt_stable) substep_cap_hit[face] = 1;
        dt_stable = fmax(min_dt_stable, fmin(dt_stable, dt_output));

        // Number of sub-steps per output interval (capped above by the
        // dt_stable floor)
        n_substeps = (int)ceil(dt_output / dt_stable);
        n_substeps_frozen[face] = n_substeps;   // FREEZE for later sub-dispatches
    } else {
        n_substeps = n_substeps_frozen[face];    // reuse this session's frozen count
    }
#endif
    float dt = dt_output / (float)n_substeps;  // Actual sub-step size (bit-exact)

    // ROW 0 IS THE ONE FRAME STORED BEFORE ANY SOLVE: it is the initial
    // condition, verbatim, surface node included. Every other frame reports
    // the surface re-solved at its own epoch (see the note in the substep loop
    // below), but two shipped gates assert this convention at index 0 --
    // check_output_time_alignment.py's checkpoint and seed anchors, and the
    // warm-start G1 gate -- and it is a convention question rather than a
    // measurement one. Row 0 is only EXPORTED as output index 0 when there is
    // no equilibration prefix; with a prefix it is an equilibration step
    // nobody sees. Hoisted out of the loop so the loop carries no per-step
    // branch for a case that fires once.
    if (t_offset == 0 && n_timesteps > 0) {
        output_temps[face] = T_local[0];
        // The depth product folds in the SAME frame, from the same column, at
        // the same index. Row 0 is the only frame whose surface node is the
        // stored one verbatim, so there is no override to apply here.
        if (do_depth_accum != 0 && 0 >= depth_accum_start && 0 < depth_accum_end) {
            for (int d = 0; d < n_depths; ++d) {
                int   jd = depth_j[d];
                float wd = depth_w[d];
                float a  = T_local[jd];
                float b  = T_local[jd + 1];
                float v  = (wd == 0.0f) ? a
                         : ((wd == 1.0f) ? b : (1.0f - wd) * a + wd * b);
                int idx = d * n_faces + face;
                depth_sum[idx] += v;
                depth_max[idx] = fmax(depth_max[idx], v);
                depth_min[idx] = fmin(depth_min[idx], v);
            }
        }
    }

    // Process ALL output timesteps
    for (int t = 0; t < n_timesteps; ++t) {
        int tg = t_offset + t;   // GLOBAL timestep (== t when un-chunked)

        // OUTPUT TIME ALIGNMENT. output_temps[tg] is the surface state AT
        // times[tg] -- the same convention as the CPU paths
        // (thermal_model.cpp Model::run, and the SIMD batch driver in
        // ptm_thermal_sim.cpp), and the same convention the illumination
        // frames written alongside it already use: direct_solar[f,tg] is the
        // instantaneous flux at times[tg].
        //
        // So the state is stored BEFORE the interval is integrated, not after.
        // Storing it after (which this kernel did until fix/output-time-
        // alignment) put the state at times[tg+1] under index tg: at index 0
        // the frame showed a column that had already absorbed a full output
        // interval of flux[0] even though zero time has elapsed at times[0],
        // and every later frame was one output step early with respect to its
        // own epoch and its own illumination frame.
        //
        // The integration is UNCHANGED: this loop still advances n_timesteps
        // intervals, so buf_T_ still ends on the state at times[t_offset +
        // n_timesteps] and downloadAllTemps() still hands the chunk runner the
        // same checkpoint it always did. Only the index the frame is filed
        // under moves. The last interval's result is therefore no longer
        // exported as a frame -- it is the checkpoint the NEXT chunk writes at
        // its own index 0 -- so a chunked run still tiles the epochs exactly
        // once, with no gap and no duplicate.
        //
        // FORCING EPOCH (fix/frame-forcing-epoch). The frame is NOT stored
        // here. T_local[0] at this point is the surface the PREVIOUS interval
        // solved at its last substep, i.e. it carries that substep's flux,
        // not flux_all[tg]. The interior T_local[1..] IS the state at
        // times[tg] and stays so through the surface solve, so the frame is
        // stored a few lines into substep 0, from a surface energy balance
        // solved with flux_all[tg] against that interior. In hold mode that
        // solve is the trajectory's own substep-0 solve; when interpolating
        // (PTM-808) it is a separate read-only solve, as on the CPU, whose
        // frame re-evaluates the massless surface with flux[t+1] after the
        // interval. Either way the frame's epoch convention is unchanged.

        // Forcing at the two ends of this interval (PTM-808). Q_b == Q_a in
        // hold mode, and on the session's last interval when no next frame
        // exists.
        float Q_a = flux_all[tg * n_faces + face];
        float Q_b = Q_a;
        if (flux_mode != 0) {
            if (tg + 1 < n_session)  Q_b = flux_all[(tg + 1) * n_faces + face];
            else if (flux_mode == 1) Q_b = flux_next[face];
        }

        // Sub-stepping loop for numerical stability
        for (int substep = 0; substep < n_substeps; ++substep) {
            // Substep forcing: the CPU's linear interpolation at the substep
            // midpoint (ptm_thermal_sim.cpp, the SIMD main loop), in float.
            float Q_surf = Q_a;
            if (flux_mode != 0) {
                float alpha = ((float)substep + 0.5f) / (float)n_substeps;
                Q_surf = (1.0f - alpha) * Q_a + alpha * Q_b;
            }
#ifdef PTM_COLUMN_MIDPOINT
            // ---- PTM-846: the implicit-midpoint column step (OPT-IN) ----------
            // DEVICE MIRROR of ThermalBatchSoA::advanceTimestepMidpoint
            // (src/cpp/thermal/thermal_model.cpp) -- keep the two in step; the
            // GPU-vs-CPU gate at a matched substep count is what holds them
            // together. Differences from the legacy body below, all deliberate:
            //   * properties, surface and its slope beta are re-linearized at the
            //     step midpoint (passes 1..midpoint_passes), rows always on T^n;
            //   * the surface enters BOTH CN halves as T0_eff = T0L + beta
            //     ((T1^n + T1^{n+1})/2 - T1L), via the row-1 patch;
            //   * no post-Newton k0/cp0 refresh (the midpoint pass replaces it);
            //   * the bottom BC is applied AFTER each solve, from the new
            //     T_{N-2} and the pass's k_{N-2}, as on the CPU (the legacy GPU
            //     body applies it before the solve, from the old T_{N-2});
            //   * the frame is always a separate read-only solve with a
            //     self-consistent k0 (midpoint_frame_surface).
            {
                const float dz0 = z[1] - z[0];

                // OUTPUT FRAME for index tg: flux_all[tg] against the interior
                // AT times[tg] (T_local[1..] has not moved yet). See the legacy
                // body's note for the epoch convention, which is unchanged.
                if (substep == 0 && tg > 0) {
                    float T_fr = midpoint_frame_surface(Q_a, T_local[0], T_local[1],
                                                        kc_local[0], rho_local[0], R350,
                                                        cond_model, dz0, eps, sigma,
                                                        surf_resid_K, surf_iters, face);
                    float T0_out = (T_geo > 0.0f) ? fmax(T_fr, T_geo) : T_fr;
                    output_temps[tg * n_faces + face] = T0_out;
                    if (do_depth_accum != 0 && tg >= depth_accum_start &&
                        tg < depth_accum_end) {
                        for (int dd = 0; dd < n_depths; ++dd) {
                            int   jd = depth_j[dd];
                            float wd = depth_w[dd];
                            float va = (jd == 0) ? T0_out : T_local[jd];
                            float vb = T_local[jd + 1];
                            float v  = (wd == 0.0f) ? va
                                     : ((wd == 1.0f) ? vb : (1.0f - wd) * va + wd * vb);
                            int idx = dd * n_faces + face;
                            depth_sum[idx] += v;
                            depth_max[idx] = fmax(depth_max[idx], v);
                            depth_min[idx] = fmin(depth_min[idx], v);
                        }
                    }
                }

                // Private copy of the start-of-step column T^n (the rows are
                // always built on it; the passes only move the linearization).
                for (int i = 0; i < n_layers; ++i) Tn[i] = T_local[i];

                const int nb = n_layers - 1;   // bottom node
                const float dz_bottom = z[nb] - z[nb - 1];
                for (int pass = 0; pass <= midpoint_passes; ++pass) {
                    // Linearization state: T^n on pass 0; on pass p the midpoint
                    // (T^n + T*)/2 of pass p-1, with layer 0 = that pass's T0_eff.
                    if (pass > 0) {
                        for (int i = 1; i < n_layers; ++i)
                            T_local[i] = 0.5f * (Tn[i] + T_local[i]);
                    }
                    for (int i = 0; i < n_layers; ++i) {
                        float T_val = T_local[i];
                        k_local[i] = compute_k_model(T_val, kc_local[i], rho_local[i], R350, cond_model);
                        cp_local[i] = compute_cp(T_val, cp0, cp_coeffs, n_cp_coeffs);
                        if (cp_local[i] <= 0.0f || !isfinite(cp_local[i])) {
                            cp_local[i] = 800.0f;
                        }
                        kappa_local[i] = k_local[i] / (rho_local[i] * cp_local[i]);
                    }
                    const float T1L = T_local[1];
                    if (pass > 0) {
                        for (int i = 1; i < n_layers; ++i) T_local[i] = Tn[i];
                    }

                    // Surface solved at the linearization point T1L, and its
                    // slope dT0/dT1 there.
                    const float k0 = k_local[0];
                    float f_s = 0.0f, h_s = 0.0f;
                    int it_s = 0;
                    const float T0L = surface_newton(Q_surf, T1L, k0, dz0, eps, sigma,
                                                     &f_s, &h_s, &it_s);
                    {
                        float resid = (h_s > 0.0f) ? fabs(f_s) / h_s : fabs(f_s);
                        if (resid > surf_resid_K[face]) surf_resid_K[face] = resid;
                        if (it_s > surf_iters[face]) surf_iters[face] = it_s;
                    }
                    const float T03 = T0L * T0L * T0L;
                    const float beta_s = (k0 / dz0) / (k0 / dz0 + 4.0f * eps * sigma * T03);
                    T_local[0] = T0L;

#ifdef PTM_COLUMN_COMPENSATED
                    // PTM-1058: the same rows in INCREMENT form. a, b, c are the
                    // legacy coefficients; d is d - b T^n - a T^n_{i-1} - c T^n_{i+1}
                    // (an exact rearrangement), built from neighbor differences
                    // of the compensated T^n (Tn + T_lo), and the solve returns
                    // the increment dT. Row 1 with the patch:
                    //   d1 = ir alpha (T0L - T1) + ir beta (T2 - T1) - 2 a0 beta (T1 - T1L).
                    // The bottom node is held at T^n_{N-1} through the solve
                    // (zero increment), as the legacy fold holds it.
                    {
                        float dz_minus = z[1] - z[0];
                        float dz_plus = z[2] - z[1];
                        float dz_avg = 0.5f * (dz_minus + dz_plus);
                        float g1 = 1.0f / (dz_minus * dz_avg);
                        float g2 = 1.0f / (dz_plus * dz_avg);
                        float alpha = g1 * k_local[0];
                        float beta = g2 * k_local[1];
                        float inv_rhocp = dt / (rho_local[1] * cp_local[1]);
                        a[1] = 0.0f;
                        b[1] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                        c_coef[1] = -0.5f * inv_rhocp * beta;
                        const float a0 = -0.5f * inv_rhocp * alpha;
                        b[1] += a0 * beta_s;
                        const float d01 = (T0L - Tn[1]) - T_lo[1];
                        const float d21 = (Tn[2] - Tn[1]) + (T_lo[2] - T_lo[1]);
                        const float d1L = (Tn[1] - T1L) + T_lo[1];
                        d[1] = inv_rhocp * (alpha * d01 + beta * d21) - 2.0f * a0 * beta_s * d1L;
                    }
                    for (int i = 2; i < n_layers - 1; ++i) {
                        float dz_minus = z[i] - z[i - 1];
                        float dz_plus = z[i + 1] - z[i];
                        float dz_avg = 0.5f * (dz_minus + dz_plus);
                        float g1 = 1.0f / (dz_minus * dz_avg);
                        float g2 = 1.0f / (dz_plus * dz_avg);
                        float alpha = g1 * k_local[i - 1];
                        float beta = g2 * k_local[i];
                        float inv_rhocp = dt / (rho_local[i] * cp_local[i]);
                        a[i] = -0.5f * inv_rhocp * alpha;
                        b[i] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                        c_coef[i] = -0.5f * inv_rhocp * beta;
                        const float dm = (Tn[i - 1] - Tn[i]) + (T_lo[i - 1] - T_lo[i]);
                        const float dp = (Tn[i + 1] - Tn[i]) + (T_lo[i + 1] - T_lo[i]);
                        d[i] = inv_rhocp * (alpha * dm + beta * dp);
                    }
                    c_coef[n_layers - 2] = 0.0f;   // bottom held: nothing to fold
                    for (int i = 2; i < n_layers - 1; ++i) {
                        float m = a[i] / b[i - 1];
                        b[i] = b[i] - m * c_coef[i - 1];
                        d[i] = d[i] - m * d[i - 1];
                    }
                    {
                        int last_int = n_layers - 2;
                        dT[last_int] = d[last_int] / b[last_int];
                        for (int i = last_int - 1; i >= 1; --i) {
                            dT[i] = (d[i] - c_coef[i] * dT[i + 1]) / b[i];
                        }
                    }
                    const float q_bottom = Q_bottom * dz_bottom / k_local[nb - 1];
                    if (pass == midpoint_passes) {
                        // The step's result: compensated T^n + dT, and the bottom
                        // BC from the new T_{N-2} with its rounding kept in T_lo.
                        for (int i = 1; i < n_layers - 1; ++i) {
                            T_local[i] = Tn[i];
                            comp_add(&T_local[i], &T_lo[i], dT[i]);
                        }
                        T_local[nb] = T_local[nb - 1];
                        T_lo[nb] = T_lo[nb - 1];
                        comp_add(&T_local[nb], &T_lo[nb], q_bottom);
                    } else {
                        // An intermediate pass only sets the next linearization
                        // point; plain float32 is ample for that.
                        for (int i = 1; i < n_layers - 1; ++i) T_local[i] = Tn[i] + dT[i];
                        T_local[nb] = T_local[nb - 1] + q_bottom;
                    }
                    T_local[0] = T0L + beta_s * (0.5f * (Tn[1] + T_local[1]) - T1L);
#else
                    // Rows on T^n, surface held at T0L in both halves (the legacy
                    // row expressions), then the row-1 patch that turns T0L into
                    // T0_eff: b1 += a0 beta, d1 += -a0 beta (T1^n - 2 T1L).
                    {
                        float dz_minus = z[1] - z[0];
                        float dz_plus = z[2] - z[1];
                        float dz_avg = 0.5f * (dz_minus + dz_plus);
                        float g1 = 1.0f / (dz_minus * dz_avg);
                        float g2 = 1.0f / (dz_plus * dz_avg);
                        float alpha = g1 * k_local[0];
                        float beta = g2 * k_local[1];
                        float inv_rhocp = dt / (rho_local[1] * cp_local[1]);
                        a[1] = 0.0f;
                        b[1] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                        c_coef[1] = -0.5f * inv_rhocp * beta;
                        d[1] = T_local[1] + inv_rhocp * alpha * T_local[0]
                             - 0.5f * inv_rhocp * (alpha + beta) * T_local[1]
                             + 0.5f * inv_rhocp * beta * T_local[2];
                        const float a0 = -0.5f * inv_rhocp * alpha;
                        b[1] += a0 * beta_s;
                        d[1] += -a0 * beta_s * (Tn[1] - 2.0f * T1L);
                    }
                    for (int i = 2; i < n_layers - 1; ++i) {
                        float dz_minus = z[i] - z[i - 1];
                        float dz_plus = z[i + 1] - z[i];
                        float dz_avg = 0.5f * (dz_minus + dz_plus);
                        float g1 = 1.0f / (dz_minus * dz_avg);
                        float g2 = 1.0f / (dz_plus * dz_avg);
                        float alpha = g1 * k_local[i - 1];
                        float beta = g2 * k_local[i];
                        float inv_rhocp = dt / (rho_local[i] * cp_local[i]);
                        a[i] = -0.5f * inv_rhocp * alpha;
                        b[i] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                        c_coef[i] = -0.5f * inv_rhocp * beta;
                        d[i] = T_local[i] + 0.5f * inv_rhocp * (
                            alpha * T_local[i - 1]
                            - (alpha + beta) * T_local[i]
                            + beta * T_local[i + 1]);
                    }
                    // Bottom fold with the start-of-step bottom node (the CPU
                    // folds T[N-1] as it stands when the rows are built).
                    {
                        int last_int = n_layers - 2;
                        d[last_int] -= c_coef[last_int] * T_local[nb];
                        c_coef[last_int] = 0.0f;
                    }
                    for (int i = 2; i < n_layers - 1; ++i) {
                        float m = a[i] / b[i - 1];
                        b[i] = b[i] - m * c_coef[i - 1];
                        d[i] = d[i] - m * d[i - 1];
                    }
                    {
                        int last_int = n_layers - 2;
                        T_local[last_int] = d[last_int] / b[last_int];
                        for (int i = last_int - 1; i >= 1; --i) {
                            T_local[i] = (d[i] - c_coef[i] * T_local[i + 1]) / b[i];
                        }
                    }
                    // Bottom BC after the solve (CPU applyBottomBCBatch): the
                    // bottom link's k, k_{N-2} (PTM-853), at this pass's state.
                    T_local[nb] = T_local[nb - 1] + Q_bottom * dz_bottom / k_local[nb - 1];
                    // Stored layer 0: the effective midpoint surface the column
                    // was coupled to.
                    T_local[0] = T0L + beta_s * (0.5f * (Tn[1] + T_local[1]) - T1L);
#endif  // PTM_COLUMN_COMPENSATED (midpoint rows)
                }

                for (int i = 0; i < n_layers; ++i) {
                    if (!isfinite(T_local[i])) {
                        T_local[i] = 200.0f;  // last-resort recovery, should never fire
#ifdef PTM_COLUMN_COMPENSATED
                        T_lo[i] = 0.0f;
#endif
                    }
                }
                // Geothermal-equilibrium floor, as in the legacy body and the CPU.
                if (T_geo > 0.0f) {
                    for (int i = 0; i < n_layers; ++i) {
#ifdef PTM_COLUMN_COMPENSATED
                        // The floor applies to the compensated value hi + lo.
                        if (T_local[i] < T_geo || (T_local[i] == T_geo && T_lo[i] < 0.0f)) {
                            T_local[i] = T_geo;
                            T_lo[i] = 0.0f;
                        }
#else
                        T_local[i] = fmax(T_local[i], T_geo);
#endif
                    }
                }
#ifdef PTM_COLUMN_COMPENSATED
                T_lo[0] = 0.0f;   // the stored surface is a float32 solve, not a sum
#endif
            }
#else
            // Material properties (updated each sub-step)
            for (int i = 0; i < n_layers; ++i) {
                float T_val = T_local[i];
                k_local[i] = compute_k_model(T_val, kc_local[i], rho_local[i], R350, cond_model);
                cp_local[i] = compute_cp(T_val, cp0, cp_coeffs, n_cp_coeffs);
                // Guard against invalid cp values (e.g., negative from polynomial at extreme T)
                if (cp_local[i] <= 0.0f || !isfinite(cp_local[i])) {
                    cp_local[i] = 800.0f;  // Fallback to reasonable value
                }
                kappa_local[i] = k_local[i] / (rho_local[i] * cp_local[i]);
            }

            // Step 1: the surface energy balance.
            //
            // THIS IS THE SAME SPECIFICATION AS THE CPU solveSurfaceBC()
            // (src/cpp/thermal/thermal_model.h), evaluated in float32. Seed,
            // relaxation, exit criterion, ulp floor, step limiter and
            // max_iter are identical; the derivation lives in that header and
            // is not repeated here. A change to one MUST be made to the other.
            // Energy balance at surface: Qs + k*(T1-T0)/dz = eps*sigma*T0^4
            {
                float dz = z[1] - z[0];
                float k0 = k_local[0];
                float T1 = T_local[1];

                // The read-only frame solve (PTM-808, interpolating modes only):
                // flux[tg] against the interior at times[tg], with the same
                // materials, the same Newton and the same certificate as the
                // trajectory solve. Hold mode does not need it, because there
                // the trajectory's own substep-0 solve already uses flux[tg].
                float T_frame = 0.0f;
                if (flux_mode != 0 && substep == 0 && tg > 0) {
                    float f_fr = 0.0f, h_fr = 0.0f;
                    int it_fr = 0;
                    T_frame = surface_newton(Q_a, T1, k0, dz, eps, sigma, &f_fr, &h_fr, &it_fr);
                    float resid_fr = (h_fr > 0.0f) ? fabs(f_fr) / h_fr : fabs(f_fr);
                    if (resid_fr > surf_resid_K[face]) surf_resid_K[face] = resid_fr;
                    if (it_fr > surf_iters[face]) surf_iters[face] = it_fr;
                }

                float f = 0.0f;
                float h_rad = 0.0f;
                int   iter = 0;
                float T_surf = surface_newton(Q_surf, T1, k0, dz, eps, sigma, &f, &h_rad, &iter);

                // Per-face surface-BC certificate: the worst achieved
                // |f| / (4 eps sigma T^3) [K] over every substep this face
                // takes. Each work-item owns its own element, so there is no
                // race. The host reduces it to a per-run maximum and prints it;
                // that is what keeps the float32 round-off floor from binding
                // silently.
                {
                    float resid = (h_rad > 0.0f) ? fabs(f) / h_rad : fabs(f);
                    if (resid > surf_resid_K[face]) surf_resid_K[face] = resid;
                    if (iter > surf_iters[face]) surf_iters[face] = iter;
                }

                T_local[0] = T_surf;
#ifdef PTM_COLUMN_COMPENSATED
                T_lo[0] = 0.0f;   // the surface is a float32 solve, not a sum
#endif

                // OUTPUT FRAME for index tg (fix/frame-forcing-epoch). Both
                // epochs are right here and nowhere else in the interval: the
                // frame value is the surface solved with flux_all[tg], the flux
                // AT times[tg], against T_local[1] which is still the interior
                // AT times[tg] (the Crank-Nicolson interior solve is below).
                // In hold mode that is T_surf itself; when interpolating it is
                // T_frame, because T_surf now carries the substep-midpoint flux.
                // The T_geo floor is the one applied to the column at the end
                // of every substep, so the reported number cannot sit under a
                // floor the integrator enforces.
                if (substep == 0 && tg > 0) {
                    float T_fr   = (flux_mode != 0) ? T_frame : T_surf;
                    float T0_out = (T_geo > 0.0f) ? fmax(T_fr, T_geo) : T_fr;
                    output_temps[tg * n_faces + face] = T0_out;
                    // Depth product, same instant, same column. Node 0 is
                    // T0_out and not T_local[0]: the two differ by the T_geo
                    // floor, and a z = 0 map that used the unfloored iterate
                    // would fail to reproduce temperature_min.bin on exactly
                    // the cold faces the floor exists for.
                    if (do_depth_accum != 0 && tg >= depth_accum_start &&
                        tg < depth_accum_end) {
                        for (int d = 0; d < n_depths; ++d) {
                            int   jd = depth_j[d];
                            float wd = depth_w[d];
                            float a  = (jd == 0) ? T0_out : T_local[jd];
                            float b  = T_local[jd + 1];
                            float v  = (wd == 0.0f) ? a
                                     : ((wd == 1.0f) ? b : (1.0f - wd) * a + wd * b);
                            int idx = d * n_faces + face;
                            depth_sum[idx] += v;
                            depth_max[idx] = fmax(depth_max[idx], v);
                            depth_min[idx] = fmin(depth_min[idx], v);
                        }
                    }
                }

                // CRITICAL: Recompute surface material properties using NEW surface temperature
                // This matches CPU order: surfTemp() → material refresh → Thomas solve
                // Without this, k_local[0] would use OLD T[0] and the coupling between
                // layers 0 and 1 in the tridiagonal system would be wrong.
                k_local[0] = compute_k_model(T_surf, kc_local[0], rho_local[0], R350, cond_model);
                cp_local[0] = compute_cp(T_surf, cp0, cp_coeffs, n_cp_coeffs);
                if (cp_local[0] <= 0.0f || !isfinite(cp_local[0])) {
                    cp_local[0] = 800.0f;
                }
                kappa_local[0] = k_local[0] / (rho_local[0] * cp_local[0]);
            }

            // Step 2: Apply bottom flux boundary condition (matches CPU botTemp)
            // CPU does: T[n] = T[n-1] + Qb * dz / k_{n-1}
            // This is applied BEFORE the interior solve, using OLD T[n-1]
            // PTM-853: k of the bottom LINK, k_local[n-1] (the stencil's conductance for that link),
            // so the link conducts exactly Qb; k_local[n] admitted Qb k_{n-1}/k_n.
            {
                int n = n_layers - 1;
                float dz_bottom = z[n] - z[n - 1];
                float k_bottom = k_local[n - 1];
                // Flux BC: ensures heat flux at bottom equals Qb (interior heat flux)
#ifdef PTM_COLUMN_COMPENSATED
                // PTM-1058: from the compensated T[n-1], keeping the add's rounding.
                T_local[n] = T_local[n - 1];
                T_lo[n] = T_lo[n - 1];
                comp_add(&T_local[n], &T_lo[n], Q_bottom * dz_bottom / k_bottom);
#else
                T_local[n] = T_local[n - 1] + Q_bottom * dz_bottom / k_bottom;
#endif
            }

            // Step 3: Interior diffusion using Crank-Nicolson (excluding surface and bottom)
            // Build tridiagonal system for layers 1 to n_layers-2

            // Layer 1 (next to surface) - surface T[0] is known from Newton-Raphson
            // IMPORTANT: CPU code copies T AFTER surfTemp(), so T_old[0] = T_new[0]
            // We must use T_local[0] (new surface temp) for BOTH explicit and implicit parts
            int n_int = n_layers - 2;  // Interior node count (excluding surface and bottom)

#ifdef PTM_COLUMN_COMPENSATED
            // PTM-1058: the SAME rows in INCREMENT form. a, b, c are the legacy
            // coefficients; the right-hand side is d - b T - a T_{i-1} - c T_{i+1}
            // (an exact rearrangement of the legacy row), built from neighbor
            // differences of the compensated state, so a sub-ulp change is not
            // lost when it is formed. Row 1 (surface known in both halves):
            //   d1 = ir alpha (T0 - T1) + ir beta (T2 - T1);
            // rows i >= 2: d_i = ir (alpha (T_{i-1} - T_i) + beta (T_{i+1} - T_i)).
            // The bottom node is already at its new BC value and is held through
            // the solve (zero increment), exactly as the legacy fold holds it.
            if (n_layers > 2) {
                float dz_minus = z[1] - z[0];
                float dz_plus = z[2] - z[1];
                float dz_avg = 0.5f * (dz_minus + dz_plus);
                float g1 = 1.0f / (dz_minus * dz_avg);
                float g2 = 1.0f / (dz_plus * dz_avg);
                float alpha = g1 * k_local[0];
                float beta = g2 * k_local[1];
                float inv_rhocp = dt / (rho_local[1] * cp_local[1]);
                a[1] = 0.0f;
                b[1] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                c_coef[1] = -0.5f * inv_rhocp * beta;
                const float d01 = (T_local[0] - T_local[1]) - T_lo[1];
                const float d21 = (T_local[2] - T_local[1]) + (T_lo[2] - T_lo[1]);
                d[1] = inv_rhocp * (alpha * d01 + beta * d21);
            }
            for (int i = 2; i < n_layers - 1; ++i) {
                float dz_minus = z[i] - z[i - 1];
                float dz_plus = z[i + 1] - z[i];
                float dz_avg = 0.5f * (dz_minus + dz_plus);
                float g1 = 1.0f / (dz_minus * dz_avg);
                float g2 = 1.0f / (dz_plus * dz_avg);
                float alpha = g1 * k_local[i - 1];
                float beta = g2 * k_local[i];
                float inv_rhocp = dt / (rho_local[i] * cp_local[i]);
                a[i] = -0.5f * inv_rhocp * alpha;
                b[i] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                c_coef[i] = -0.5f * inv_rhocp * beta;
                const float dm = (T_local[i - 1] - T_local[i]) + (T_lo[i - 1] - T_lo[i]);
                const float dp = (T_local[i + 1] - T_local[i]) + (T_lo[i + 1] - T_lo[i]);
                d[i] = inv_rhocp * (alpha * dm + beta * dp);
            }
            if (n_int > 0) c_coef[n_layers - 2] = 0.0f;   // bottom held: nothing to fold
            for (int i = 2; i < n_layers - 1; ++i) {
                float m = a[i] / b[i - 1];
                b[i] = b[i] - m * c_coef[i - 1];
                d[i] = d[i] - m * d[i - 1];
            }
            if (n_int > 0) {
                int last_int = n_layers - 2;
                dT[last_int] = d[last_int] / b[last_int];
                for (int i = last_int - 1; i >= 1; --i) {
                    dT[i] = (d[i] - c_coef[i] * dT[i + 1]) / b[i];
                }
                for (int i = 1; i <= last_int; ++i) {
                    comp_add(&T_local[i], &T_lo[i], dT[i]);
                }
            }
#else
            if (n_layers > 2) {
                float dz_minus = z[1] - z[0];
                float dz_plus = z[2] - z[1];
                float dz_avg = 0.5f * (dz_minus + dz_plus);

                float g1 = 1.0f / (dz_minus * dz_avg);
                float g2 = 1.0f / (dz_plus * dz_avg);

                float alpha = g1 * k_local[0];
                float beta = g2 * k_local[1];
                float inv_rhocp = dt / (rho_local[1] * cp_local[1]);

                // a[1] couples to T[0] which is now known - move to RHS
                a[1] = 0.0f;
                b[1] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                c_coef[1] = -0.5f * inv_rhocp * beta;

                // RHS: Matches CPU exactly - both explicit and implicit use NEW surface temp
                // CPU does: d[0] = T_old[i] + 0.5*inv_rhocp*(alpha*T_old[i-1] - ...)
                // then:     d[0] -= a[0] * Tptr[0]  which adds +0.5*inv_rhocp*alpha*Tptr[0]
                // Since T_old[0] = Tptr[0] = T_new (surfTemp called before copy), total = inv_rhocp*alpha*T0_new
                d[1] = T_local[1] + inv_rhocp * alpha * T_local[0]
                     - 0.5f * inv_rhocp * (alpha + beta) * T_local[1]
                     + 0.5f * inv_rhocp * beta * T_local[2];
            }

            // Interior layers 2 to n_layers-2 (EXCLUDING bottom layer)
            for (int i = 2; i < n_layers - 1; ++i) {
                float dz_minus = z[i] - z[i - 1];
                float dz_plus = z[i + 1] - z[i];
                float dz_avg = 0.5f * (dz_minus + dz_plus);

                float g1 = 1.0f / (dz_minus * dz_avg);
                float g2 = 1.0f / (dz_plus * dz_avg);

                float alpha = g1 * k_local[i - 1];
                float beta = g2 * k_local[i];
                float inv_rhocp = dt / (rho_local[i] * cp_local[i]);

                a[i] = -0.5f * inv_rhocp * alpha;
                b[i] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                c_coef[i] = -0.5f * inv_rhocp * beta;

                d[i] = T_local[i] + 0.5f * inv_rhocp * (
                    alpha * T_local[i - 1]
                    - (alpha + beta) * T_local[i]
                    + beta * T_local[i + 1]);
            }

            // Fold bottom boundary into last interior node's RHS
            // CPU does: d[n_int-1] -= c[n_int-1] * Tptr[n_tot - 1]
            // Our last interior node is at layer n_layers-2
            // T[n_layers-1] was set by flux BC above
            if (n_int > 0) {
                int last_int = n_layers - 2;  // Last interior layer
                d[last_int] -= c_coef[last_int] * T_local[n_layers - 1];
                c_coef[last_int] = 0.0f;  // No longer couples upward
            }

            // Thomas algorithm for interior only (layers 1 to n_layers-2)
            // Layer 0 is already solved via Newton-Raphson
            // Layer n_layers-1 is set by flux BC (computed from T[n_layers-2])
            for (int i = 2; i < n_layers - 1; ++i) {
                float m = a[i] / b[i - 1];
                b[i] = b[i] - m * c_coef[i - 1];
                d[i] = d[i] - m * d[i - 1];
            }

            // Back substitution for interior only (layers 1 to n_layers-2)
            // Start from last interior node, not the bottom boundary
            if (n_int > 0) {
                int last_int = n_layers - 2;
                T_local[last_int] = d[last_int] / b[last_int];
                for (int i = last_int - 1; i >= 1; --i) {
                    T_local[i] = (d[i] - c_coef[i] * T_local[i + 1]) / b[i];
                }
            }

            // Note: Bottom layer T[n_layers-1] was already set by flux BC before solve
            // and remains unchanged during interior solve (not part of tridiagonal system)
#endif  // PTM_COLUMN_COMPENSATED (legacy rows)

            // NaN/Inf guard only (NOT a temperature clamp): the implicit
            // Crank-Nicolson conduction update is unconditionally stable, so
            // valid temperatures are left untouched and set by physics. This
            // recovers solely from a non-finite value (e.g. a degenerate cell),
            // which correct physics never produces, so the sim isn't corrupted.
            for (int i = 0; i < n_layers; ++i) {
                if (!isfinite(T_local[i])) {
                    T_local[i] = 200.0f;  // last-resort recovery, should never fire
#ifdef PTM_COLUMN_COMPENSATED
                    T_lo[i] = 0.0f;
#endif
                }
            }

            // Geothermal-equilibrium floor (physics-based, NOT an arbitrary
            // upper clamp; there is none anywhere in the engine as of
            // 2026-08-26). The substep dt is fixed from the initial
            // column and capped at N_SUBSTEPS_MAX for the GPU watchdog, so it
            // under-resolves the ~minute surface skin response. At a sharp
            // sunlit->shadow flux drop on a low-inertia face the upper column
            // cools faster than the under-resolved conduction can resupply
            // heat from below, drifting numerically below the physical night
            // floor (recorded as spurious ~5-24 K minima on faces that are
            // otherwise sunlit, Tavg~100 K). The interior heat flux Qb sets a
            // hard lower bound: in steady darkness the surface radiates Qb, so
            // no node can sustain a temperature below T_geo = (Qb/(eps*sigma))
            // ^0.25 (~24 K here). Real PSR floors converge to T_geo from
            // ABOVE, so this is a no-op for them; only the sub-floor numerical
            // undershoot is corrected. Per-face and physics-set, so it does
            // not bound results to a fixed range or perturb the bulk solution.
            if (T_geo > 0.0f) {
                for (int i = 0; i < n_layers; ++i) {
#ifdef PTM_COLUMN_COMPENSATED
                    // The floor applies to the compensated value hi + lo.
                    if (T_local[i] < T_geo || (T_local[i] == T_geo && T_lo[i] < 0.0f)) {
                        T_local[i] = T_geo;
                        T_lo[i] = 0.0f;
                    }
#else
                    T_local[i] = fmax(T_local[i], T_geo);
#endif
                }
            }
#endif  // PTM_COLUMN_MIDPOINT
        }  // End of sub-stepping loop

        // (The surface temperature for index tg was stored at the TOP of this
        // loop, before the interval was integrated -- see the note there.)

        // Schorghofer & Taylor (2007) sublimation-rate accumulator (optional).
        // This one is deliberately left sampling the END of interval tg. It is
        // not a per-step frame with an epoch to be aligned to: it is a
        // quadrature of <E(z)> over the whole accumulation window, reduced to
        // the per-face scalar in ice_depth.bin. Interval-end sampling makes it
        // a right-rectangle rule over [accum_start, accum_end); moving it would
        // only swap that for a left-rectangle rule and shift ice_depth.bin by
        // one sample out of n_samples for no gain in correctness.
        // Constants match src/cpp/ice/ice_table.cpp:
        //   PT      = 611.657 Pa  (triple-point pressure)
        //   L_MU/KB = 6139.06 K   (latent heat × molecular mass / Boltzmann)
        //   1/TT    = 1/273.16 K
        //   A       = 6.21e23     ((2π·KB·MU)^-0.5 prefactor)
        // Each face owns its column → no atomics required.
        if (do_accumulate != 0 && tg >= accum_start && tg < accum_end) {
#ifdef PTM_COLUMN_MIDPOINT
            // PTM-846 (CPU fix (c), iceAccumulateBatchColumn surf0): on the
            // midpoint step the stored layer 0 is the last substep's MIDPOINT
            // surface, half a substep before the interval end. Node 0 here is
            // the surface AT the interval end instead: Q_b against the final
            // interior, self-consistent k0, T_geo floor -- the value the next
            // frame reports. (On the session's last interval in mode 2, Q_b is
            // the held Q_a, the same hold the trajectory used.)
            float ice_T0 = midpoint_frame_surface(Q_b, T_local[0], T_local[1],
                                                  kc_local[0], rho_local[0], R350,
                                                  cond_model, z[1] - z[0], eps, sigma,
                                                  surf_resid_K, surf_iters, face);
            if (T_geo > 0.0f) ice_T0 = fmax(ice_T0, T_geo);
#endif
            for (int i = 0; i < n_layers; ++i) {
                float Ti = T_local[i];
#ifdef PTM_COLUMN_MIDPOINT
                if (i == 0) Ti = ice_T0;
#endif
                if (Ti > 30.0f) {
                    float arg = -6139.06f * (1.0f / Ti - 1.0f / 273.16f);
                    float pv  = 611.657f * native_exp(arg);
                    float E   = 6.21e23f * pv * native_rsqrt(Ti);
                    avg_E_accum[i * n_faces + face] += E;
                }
            }
        }
    }  // End of output timestep loop

    // Write final state back
    for (int i = 0; i < n_layers; ++i) {
        int idx = i * n_faces + face;
        T_global[idx] = T_local[i];
        k_global[idx] = k_local[i];
        cp_global[idx] = cp_local[i];
        kappa_global[idx] = kappa_local[i];
#ifdef PTM_COLUMN_COMPENSATED
        T_lo_global[idx] = T_lo[i];
#endif
    }
}
