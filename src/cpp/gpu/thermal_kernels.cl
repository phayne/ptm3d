
// OpenCL C kernels of the GPU thermal solver. One work item integrates one facet
// column in float32. Node values are stored layer-major, value[layer * n_faces +
// face], with layer 0 the surface. thermal_kernels.cl is a generated copy of
// this text.
//
// MAX_LAYERS sizes the private column arrays. The host reads its value from this
// text, and a column kernel launched with n_layers > MAX_LAYERS returns without
// integrating.
#define MAX_LAYERS 64

// Stefan-Boltzmann constant [W m^-2 K^-4]. The host compares this literal with
// ptm::kStefanBoltzmann when it builds the program. No kernel uses SIGMA. The
// kernels take sigma as an argument.
#ifndef SIGMA
#define SIGMA 5.670374419e-8f
#endif

// Regolith conductivity laws [W m^-1 K^-1], selected by cond_model:
//   0  Hayne et al. (2017, Eq. A4): k = kc (1 + R350 T^3), the default
//   1  Martinez and Siegler (2021, JGR Planets 126, e2021JE006829, Eq. 10):
//      k = (A1 rho - A2) k_am(T) + (B1 rho - B2) T^3, with the amorphous
//      endmember k_am(T) = Ac + Bc/T^4 + Cc/T^3 + Dc/T^2 + Ec/T
//      + Fc T + Gc T^2 + Hc T^3 + Ic T^4 (Eq. 9)
// Eq. 9 diverges as T -> 0, so it is evaluated at T >= 2.7 K, the solver's lower
// bound on node temperature (ABSOLUTE_ZERO_K).
// @note Same laws and coefficients as thermal/conductivity_model.h, in float32.
//       Change both together.
#define PTM_MARTINEZ_TMIN 2.7f

/**
 * @brief Martinez and Siegler (2021) Eq. 9, k_am(t), without the lower clamp.
 * @param t  Temperature [K], >= PTM_MARTINEZ_TMIN
 * @return k_am [W m^-1 K^-1]
 */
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

/**
 * @brief Martinez and Siegler (2021) Eq. 10 conductivity.
 * @param T    Temperature [K], clamped below at PTM_MARTINEZ_TMIN
 * @param rho  Bulk density [kg m^-3]
 * @return k [W m^-1 K^-1]
 */
inline float martinez_k(float T, float rho) {
    float t = fmax(T, PTM_MARTINEZ_TMIN);
    float a = 5.0821e-6f  * rho - 5.1e-3f;
    float b = 2.0022e-13f * rho - 1.953e-10f;
    return a * martinez_kam_at_or_above(t) + b * (t * t * t);
}

/**
 * @brief Conductivity of one node under the selected law.
 *
 * The Hayne branch evaluates kc (1 + R350 T^3) with T^3 formed as T * T * T, so
 * changing its operation order can change the last bit of default-law results.
 *
 * @param T           Temperature [K]
 * @param kc          Contact conductivity [W m^-1 K^-1] (Hayne law only)
 * @param rho         Bulk density [kg m^-3] (Martinez law only)
 * @param R350        chi / 350^3 [K^-3] (Hayne law only)
 * @param cond_model  0 = Hayne et al. (2017), 1 = Martinez and Siegler (2021)
 * @return k [W m^-1 K^-1]
 */
inline float compute_k_model(float T, float kc, float rho, float R350, int cond_model) {
    if (cond_model == 1) return martinez_k(T, rho);
    float T3 = T * T * T;
    return kc * (1.0f + R350 * T3);
}

/**
 * @brief Heat capacity polynomial cp(T) (Hayne et al., 2017, Eq. A6).
 *
 * cp = cp0 + c[0] T + c[1] T^2 + ..., evaluated by Horner's rule as
 * cp0 + T (c[0] + T (c[1] + ...)).
 *
 * @param T          Temperature [K]
 * @param cp0        Constant term [J kg^-1 K^-1]
 * @param cp_coeffs  c[j], the coefficient of T^(j+1) [J kg^-1 K^-(j+2)]
 * @param n_coeffs   Number of coefficients, 0 gives cp = cp0
 * @return cp [J kg^-1 K^-1]. Each caller replaces a value <= 0 by
 *         800 J kg^-1 K^-1, without a report.
 */
inline float compute_cp(float T, float cp0, __constant float* cp_coeffs, int n_coeffs) {
    if (n_coeffs == 0) return cp0;
    float result = cp_coeffs[n_coeffs - 1];
    for (int i = n_coeffs - 2; i >= 0; --i) {
        result = result * T + cp_coeffs[i];
    }
    return cp0 + T * result;
}

/**
 * @brief Conductivity, heat capacity and diffusivity of every node.
 *
 * One work item per node. kappa = k / (rho cp). The host creates this kernel
 * but does not launch it.
 *
 * @param T            Temperature [K], n_layers x n_faces, layer-major
 * @param k            Output conductivity [W m^-1 K^-1], same layout
 * @param cp           Output heat capacity [J kg^-1 K^-1], same layout
 * @param kappa        Output diffusivity [m^2 s^-1], same layout
 * @param rho          Bulk density [kg m^-3], same layout
 * @param kc           Contact conductivity [W m^-1 K^-1], same layout
 * @param R350         chi / 350^3 [K^-3]
 * @param cp_coeffs    Heat-capacity polynomial coefficients (compute_cp)
 * @param n_cp_coeffs  Number of cp_coeffs
 * @param cp0          Constant term of cp [J kg^-1 K^-1]
 * @param n_faces      Facet columns, the layer stride
 * @param n_layers     Nodes per column
 * @param cond_model   0 = Hayne et al. (2017), 1 = Martinez and Siegler (2021)
 */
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

/**
 * @brief One time step of dt for every column, as a single tridiagonal solve.
 *
 * Properties are evaluated at the start of the step. The surface node has heat
 * capacity here. Absorbed flux and emission eps sigma T0^4 enter its row
 * explicitly. Its diagonal gains 0.5 rad, with rad = 4 eps sigma T0^3 dz / k0.
 * Interior rows are Crank-Nicolson as in persistentThermalKernel. The
 * bottom row adds 0.5 Fo T_deep and the heat flow Qb to its right-hand side. This
 * discretization differs from persistentThermalKernel, whose surface node is
 * massless and solved by Newton iteration.
 *
 * @note A column in radiative equilibrium does not stay fixed under this
 *       surface row. The diagonal term 0.5 rad has no matching right-hand-side
 *       term and lacks the factor Fo, so with Q = eps sigma T0^4 and T1 = T0 the
 *       step returns T0 / (1 + 0.5 rad). No current executable launches this kernel.
 *
 * @param T_global      Temperature [K], n_layers x n_faces, layer-major, updated
 * @param k_global      Output conductivity at the start of the step [W m^-1 K^-1]
 * @param cp_global     Output heat capacity at the start of the step [J kg^-1 K^-1]
 * @param kappa_global  Output diffusivity at the start of the step [m^2 s^-1]
 * @param rho           Bulk density [kg m^-3], layer-major
 * @param kc            Contact conductivity [W m^-1 K^-1], layer-major
 * @param flux          Absorbed surface flux [W m^-2], per face
 * @param emissivity    Infrared emissivity, per face
 * @param z             Node depths [m], n_layers, shared by every column
 * @param T_deep        Temperature below the last node [K], per face
 * @param Qb            Interior heat flow [W m^-2], per face
 * @param R350          chi / 350^3 [K^-3]
 * @param cp_coeffs     Heat-capacity polynomial coefficients (compute_cp)
 * @param n_cp_coeffs   Number of cp_coeffs
 * @param cp0           Constant term of cp [J kg^-1 K^-1]
 * @param sigma         Stefan-Boltzmann constant [W m^-2 K^-4]
 * @param dt            Time step [s]
 * @param n_faces       Facet columns, the layer stride
 * @param n_layers      Nodes per column, <= MAX_LAYERS
 * @param cond_model    0 = Hayne et al. (2017), 1 = Martinez and Siegler (2021)
 */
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

    // Properties at the start of the step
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

    // Surface row (see the @note above)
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

    // Interior Crank-Nicolson rows: the flux divergence of Hayne et al. (2017,
    // Eqs. A16-A17), half at the old and half at the new time. g1 and g2 are the
    // nonuniform-grid weights p and q of Eq. A18. Each link takes k at its
    // shallower node, as in the CPU solvers.
    for (int i = 1; i < n_layers - 1; ++i) {
        float dz_minus = z[i] - z[i - 1];
        float dz_plus = z[i + 1] - z[i];
        float dz_avg = 0.5f * (dz_minus + dz_plus);

        float g1 = 1.0f / (dz_minus * dz_avg);  // coupling to i-1
        float g2 = 1.0f / (dz_plus * dz_avg);   // coupling to i+1

        float alpha = g1 * k_local[i - 1];
        float beta = g2 * k_local[i];
        float inv_rhocp = dt / (rho[i * n_faces + face] * cp_local[i]);

        a[i] = -0.5f * inv_rhocp * alpha;
        b[i] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
        c[i] = -0.5f * inv_rhocp * beta;

        d[i] = T_local[i] + 0.5f * inv_rhocp * (
            alpha * T_local[i - 1]
            - (alpha + beta) * T_local[i]
            + beta * T_local[i + 1]);
    }

    // Bottom row, with T_deep and Qb on the right-hand side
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

    // Thomas algorithm over the whole column
    for (int i = 1; i < n_layers; ++i) {
        float m = a[i] / b[i - 1];
        b[i] = b[i] - m * c[i - 1];
        d[i] = d[i] - m * d[i - 1];
    }

    T_local[n_layers - 1] = d[n_layers - 1] / b[n_layers - 1];
    for (int i = n_layers - 2; i >= 0; --i) {
        T_local[i] = (d[i] - c[i] * T_local[i + 1]) / b[i];
    }

    for (int i = 0; i < n_layers; ++i) {
        int idx = i * n_faces + face;
        T_global[idx] = T_local[i];
        k_global[idx] = k_local[i];
        cp_global[idx] = cp_local[i];
        kappa_global[idx] = kappa_local[i];
    }
}

/**
 * @brief Solve the surface energy balance for the massless surface node.
 *
 * Newton iteration on f(T) = Qs + k0 (T1 - T)/dz - eps sigma T^4 = 0 (Hayne et
 * al., 2017, Eq. A7, with a two-point difference for the conductive flux). f is
 * decreasing and concave for T > 0, and the seed max(T_eq, T1),
 * T_eq = (Qs/(eps sigma))^(1/4), lies at or above the root, so the iterates
 * fall monotonically to the root. At most 10 steps.
 *
 * @param Q_surf     Absorbed flux [W m^-2], >= 0
 * @param T1         Temperature of the first interior node [K]
 * @param k0         Conductivity at the surface node [W m^-1 K^-1]
 * @param dz         Spacing between the surface and node 1 [m], > 0
 * @param eps        Infrared emissivity
 * @param sigma      Stefan-Boltzmann constant [W m^-2 K^-4]
 * @param f_out      Residual f at the last tested iterate [W m^-2]
 * @param h_rad_out  4 eps sigma T^3 at that iterate [W m^-2 K^-1]
 * @param iter_out   Newton steps taken
 * @return Surface temperature [K].
 * @note Same algorithm and constants as the CPU solveSurfaceBC() in
 *       thermal/thermal_model.h, in float32, except that tol_K is fixed here at
 *       1e-4 K and the PTM_SURFACE_BC_TOLK override does not reach the kernel.
 *       Change both together.
 */
inline float surface_newton(float Q_surf, float T1, float k0, float dz,
                            float eps, float sigma,
                            float* f_out, float* h_rad_out, int* iter_out) {
    // Seed at the upper end of the bracket [min(T_eq, T1), max(T_eq, T1)]. The
    // root lies in it because f(T_eq) = k0 (T1 - T_eq)/dz and
    // f(T1) = eps sigma (T_eq^4 - T1^4) have opposite signs or vanish.
    float T_surf = T1;
    if (Q_surf > 0.0f) {
        float x = Q_surf / (eps * sigma);
        float T_eq = native_sqrt(native_sqrt(x));
        if (T_eq > T_surf) T_surf = T_eq;
    }

    // Exit when |f| <= max(tol_K 4 eps sigma T0^3, 2 |df| FLT_EPSILON T0), with
    // tol_K = 1e-4 K. In float32 the round-off in f near 24 K, divided by
    // 4 eps sigma T0^3, is comparable to tol_K, so the second term accepts a
    // residual at the round-off floor. The caller records the achieved residual
    // in kelvin for every face.
    float f = 0.0f;
    float h_rad = 0.0f;
    int   iter = 0;
    for (; iter < 10; ++iter) {
        float T0 = T_surf;
        float T3 = T0 * T0 * T0;

        f = Q_surf + k0 * (T1 - T0) / dz - eps * sigma * T3 * T0;

        float df = -k0 / dz - 4.0f * eps * sigma * T3;

        if (fabs(df) < 1e-10f) df = -1e-10f;

        h_rad = 4.0f * eps * sigma * T3;

        // Always take at least one Newton step. Testing before the first step
        // would accept any seed within tol_K of the root, and a slowly drifting
        // column with Qb = 0 would stop short by up to tol_K.
        if (iter > 0) {
            float tol_res = 1.0e-4f * h_rad;
            float tol_ulp = 2.0f * fabs(df) * FLT_EPSILON * T0;
            if (fabs(f) <= tol_res || fabs(f) <= tol_ulp) break;
        }

        float dT_nr = f / df;   // full Newton step (no relaxation)

        // Step limits, not bounds on the result. A cooling step of at most
        // 0.5 T0 keeps every iterate positive when round-off or the df floor
        // above corrupts the step on a cold, poorly conducting surface. The
        // warming limit of 4 T0 is never reached, because from the seed above
        // the iterates only fall.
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
/**
 * @brief Reported surface temperature on the midpoint step.
 *
 * The massless surface is solved with flux Q against node 1, and k0 = k(T0)
 * is iterated to self-consistency. Under the midpoint step the stored layer 0 is
 * the midpoint surface, half a substep away from the reported instant, so k0
 * taken from it would add a first-order error to a second-order step. The
 * iteration stops when T changes by at most 2 FLT_EPSILON T, or after 8 passes.
 * Every solve updates the surface-balance diagnostics of the face.
 *
 * @param Q             Absorbed flux at the reported instant [W m^-2]
 * @param T0_stored     Stored layer 0 [K], the seed for k0
 * @param T1            Node 1 [K]
 * @param kc0           Contact conductivity of the surface node [W m^-1 K^-1]
 * @param rho0          Density of the surface node [kg m^-3]
 * @param R350          chi / 350^3 [K^-3]
 * @param cond_model    0 = Hayne et al. (2017), 1 = Martinez and Siegler (2021)
 * @param dz0           Spacing between the surface and node 1 [m]
 * @param eps           Infrared emissivity
 * @param sigma         Stefan-Boltzmann constant [W m^-2 K^-4]
 * @param surf_resid_K  Per-face maximum residual [K], updated
 * @param surf_iters    Per-face maximum Newton steps, updated
 * @param face          Index of this face
 * @return Surface temperature [K], before the T_geo floor.
 * @note The CPU twin is the output_surface_self_consistent_k0 branch of
 *       thermal::outputSurfaceTempBatch, which stops at |dT| < 1e-9 K in
 *       float64 or after 8 passes. Change both together.
 */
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
// Compensated column state (thermal.gpu_column_precision: compensated). Deep in
// the column a substep changes T by a few 1e-6 K, below half the float32 spacing
// of a 100-250 K temperature (3.8e-6 K at 64-128 K, 7.6e-6 K at 128-256 K), so a
// plain float32 add loses all or part of the change. This program holds each
// interior and bottom node as T_local + T_lo, a pair of float32 values, forms the
// Crank-Nicolson right-hand side from neighbor differences of both parts, solves
// for the increment and adds it with comp_add. The scheme is unchanged, only the
// rounding of the state. The surface node is solved every substep and carries
// no low part.

/**
 * @brief (*hi, *lo) <- (*hi, *lo) + inc by Fast2Sum (Dekker, 1971).
 *
 * The sum y = inc + *lo is rounded, with an error of at most half an ulp of y.
 * The step from (*hi, y) to the new pair is then exact when |*hi| >= |y|, which
 * holds for a temperature and its per-substep change. The program is built with
 * -cl-fast-relaxed-math, which permits reassociation, and a compiler that folded
 * y - (t - hi) to 0 would reduce this to a plain float32 sum.
 * compensationProbeKernel runs this function when the program is built, and the
 * host stops if the compensation is lost.
 *
 * @param hi   High part [K], updated
 * @param lo   Low part [K], updated
 * @param inc  Increment [K]
 */
inline void comp_add(float* hi, float* lo, float inc) {
    const float y = inc + *lo;
    const float t = *hi + y;
    *lo = y - (t - *hi);
    *hi = t;
}

/**
 * @brief Self-test of comp_add on this device with this program's build options.
 *
 * Adds inc to 150 K n times, compensated and plain. One work item. The host
 * compares out[0] + out[1] with the exact sum.
 *
 * @param out  Output, 3 floats: hi, lo, and the plain float32 sum [K]
 * @param n    Number of additions
 * @param inc  Increment [K]
 */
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

/**
 * @brief Integrate every facet column over n_timesteps output steps in one launch.
 *
 * Each output step of dt_output is split into n_substeps equal substeps. A
 * substep solves the massless surface node by Newton iteration (Hayne et al.,
 * 2017, Eq. A7), sets the bottom node from the interior heat flow,
 * dT/dz = Qb/k (Eq. A12), and advances nodes 1..N-2 by Crank-Nicolson, the
 * implicit form of Eq. A17. Where Qb > 0, every node is then held at or above
 * T_geo = (Qb/(eps sigma))^(1/4). Frame tg of output_temps is the surface at
 * times[tg], the epoch of frame tg, held by the host. The program is built in
 * three forms: legacy (default), -DPTM_COLUMN_MIDPOINT (implicit-midpoint column
 * step) and -DPTM_COLUMN_COMPENSATED (state held as a float32 pair, with either
 * step).
 *
 * The host may split a session of output steps into several launches. Each
 * launch continues the column in T_global and indexes flux and frames from
 * t_offset, and the substep count is fixed at t_offset = 0, so a split session
 * gives the same result as one launch.
 *
 * Per-face arrays have n_faces entries. Column arrays are n_layers x n_faces,
 * layer-major (index layer * n_faces + face). Frame arrays are n_session x
 * n_faces, frame-major (index tg * n_faces + face).
 *
 * @param T_global           Column temperature [K], read at entry, written at exit
 * @param k_global           Output conductivity of the last substep [W m^-1 K^-1]
 * @param cp_global          Output heat capacity of the last substep [J kg^-1 K^-1]
 * @param kappa_global       Output diffusivity of the last substep [m^2 s^-1]
 * @param rho                Bulk density [kg m^-3], column array
 * @param kc                 Contact conductivity [W m^-1 K^-1], column array
 * @param flux_all           Absorbed surface flux at times[tg] [W m^-2], frame array
 * @param output_temps       Output surface temperature at times[tg] [K], frame array
 * @param emissivity         Infrared emissivity, per face
 * @param z                  Node depths [m], n_layers, shared by every column
 * @param T_deep             Not read by this kernel
 * @param Qb                 Interior heat flow [W m^-2], per face
 * @param R350               chi / 350^3 [K^-3]
 * @param cp_coeffs          Heat-capacity polynomial coefficients (compute_cp)
 * @param n_cp_coeffs        Number of cp_coeffs
 * @param cp0                Constant term of cp [J kg^-1 K^-1]
 * @param sigma              Stefan-Boltzmann constant [W m^-2 K^-4]
 * @param dt_output          Output step [s]
 * @param n_faces            Facet columns, the stride of every array
 * @param n_layers           Nodes per column, <= MAX_LAYERS
 * @param n_timesteps        Output steps integrated by this launch
 * @param avg_E_accum        Sum over output steps of the sublimation rate E per
 *                           node [molecules m^-2 s^-1] for the ice-stability
 *                           depth (Schorghofer and Taylor, 2007), column array
 * @param do_accumulate      Nonzero to add to avg_E_accum
 * @param accum_start        First global output step added to avg_E_accum
 * @param accum_end          One past the last
 * @param t_offset           Global index of this launch's first output step
 * @param n_substeps_frozen  Substep count per face, written at t_offset = 0 and
 *                           read by the later launches of the session
 * @param cond_model         0 = Hayne et al. (2017), 1 = Martinez and Siegler (2021)
 * @param surf_resid_K       Per-face maximum surface-balance residual
 *                           |f| / (4 eps sigma T^3) [K], updated
 * @param surf_iters         Per-face maximum Newton steps, updated
 * @param depth_sum          Sum of T at each map depth [K], n_depths x n_faces,
 *                           depth-major, added to
 * @param depth_max          Maximum of T at each map depth [K], same layout
 * @param depth_min          Minimum of T at each map depth [K], same layout
 * @param depth_j            Shallower bracketing node of each map depth, n_depths
 * @param depth_w            Weight on node depth_j + 1, n_depths, in [0, 1]
 * @param n_depths           Number of map depths
 * @param do_depth_accum     Nonzero to add frames to the depth maps
 * @param depth_accum_start  First global output step added to the depth maps
 * @param depth_accum_end    One past the last
 * @param n_session          Frames in flux_all
 * @param flux_next          Flux one output step after the last frame [W m^-2],
 *                           per face, read in flux_mode 1
 * @param flux_mode          0 holds flux_all[tg] over step tg
 *                           (thermal.gpu_flux_forcing: hold, which the CPU
 *                           solvers do not use), placing the forcing half a step
 *                           early relative to them. 1 and 2 interpolate linearly
 *                           toward the next frame (the default). After the last
 *                           frame, mode 1 interpolates toward flux_next and mode
 *                           2 holds.
 * @param substep_cap_hit    Per face, set to 1 when the floor on the legacy
 *                           substep lengthened it beyond the Fo limit. Output only
 * @param midpoint_passes    Midpoint re-linearizations per substep (2 = the
 *                           scheme). Read only by the midpoint program
 * @param midpoint_n_sub     Substeps per output step on the midpoint program,
 *                           min(max(8, ceil(dt_output / (P/1024))), 200) for a
 *                           solar day P, from the host
 * @param T_lo_global        Low part of the column state [K], column array, read
 *                           at entry and written at exit. Compensated program only
 * @note The host sets arguments by hard-coded index (the kArg* constants in
 *       thermal_opencl.cpp), so new arguments go at the end of the list.
 * @note The depth-map sampling is the same as
 *       thermal::depthmap::Accumulator::addColumn (thermal/depth_map_plan.h).
 *       Change both together.
 */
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
    float dt_output,  // output step [s]
    int n_faces,
    int n_layers,
    int n_timesteps,
    __global float* avg_E_accum,
    int do_accumulate,
    int accum_start,   // first global output step added
    int accum_end,     // one past the last
    int t_offset,
    __global int* n_substeps_frozen,
    int cond_model,
    __global float* surf_resid_K,
    __global int* surf_iters,
    __global float* depth_sum,        // sum of T at each map depth over the window
    __global float* depth_max,
    __global float* depth_min,
    __global const int*   depth_j,    // shallower bracketing node, per depth
    __global const float* depth_w,    // weight on node j+1, per depth
    int n_depths,
    int do_depth_accum,
    int depth_accum_start,            // first global output step added
    int depth_accum_end,              // one past the last
    int n_session,                    // frames in flux_all (the session length)
    __global const float* flux_next,  // n_faces: flux one interval past the last frame
    int flux_mode,
    __global int* substep_cap_hit,
    int midpoint_passes,
    int midpoint_n_sub
#ifdef PTM_COLUMN_COMPENSATED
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
    float Tn[MAX_LAYERS];   // start-of-step column T^n
#endif
#ifdef PTM_COLUMN_COMPENSATED
    float T_lo[MAX_LAYERS];  // low part of the state, T = T_local + T_lo
    float dT[MAX_LAYERS];    // solved increment of the substep
#endif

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
    float Q_bottom = Qb[face];  // interior heat flow [W m^-2]

    // Geothermal floor T_geo = (Qb/(eps sigma))^(1/4), the temperature at which a
    // surface in steady darkness radiates the interior heat flow. Applied to
    // every node at the end of each substep. 0 (no floor) when Qb <= 0.
    float T_geo = (Q_bottom > 0.0f)
        ? native_sqrt(native_sqrt(Q_bottom / (eps * sigma))) : 0.0f;

    // Substeps per output step. The count is set at the start of a session
    // (t_offset = 0) and reused by its later launches, so a split session
    // integrates as one launch would. The stored value is the integer, and dt
    // is recomputed from it.
    int n_substeps;
#ifdef PTM_COLUMN_MIDPOINT
    // Midpoint step: the host's count, a function of dt_output and the solar
    // day only, the same for every face. The host stops with an error before a
    // launch whose capped substep is longer than P/768. The Fo limit below does
    // not apply, because the accuracy of this step is set by dt/P.
    n_substeps = midpoint_n_sub;
    if (t_offset == 0) n_substeps_frozen[face] = n_substeps;
#else
    if (t_offset == 0) {
        // Legacy step: Fo = kappa dt / dz^2 <= 0.49, with the largest kappa and
        // the smallest spacing of the column at the start of the session. The
        // interior Crank-Nicolson rows are stable at any Fo. The limit sets the
        // accuracy of the step, including the explicit coupling of the surface
        // to node 1.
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

        float dt_stable = 0.49f * min_dz2 / max_kappa;

        // The substep is at least max(1 s, dt_output / N_SUBSTEPS_MAX) and at
        // most dt_output. The second floor bounds the work of one launch, which
        // the macOS GPU watchdog terminates if it runs too long. A cold column
        // has a small cp(T), hence a large kappa and a short Fo-limited substep.
        const int N_SUBSTEPS_MAX = 200;  // 432 s / step at dt_output = 86400 s
        float min_dt_stable = dt_output / (float)N_SUBSTEPS_MAX;
        if (min_dt_stable < 1.0f) min_dt_stable = 1.0f;
        // Flag the face when either floor lengthened its substep beyond the Fo
        // limit. The host reports the count.
        if (dt_stable < min_dt_stable) substep_cap_hit[face] = 1;
        dt_stable = fmax(min_dt_stable, fmin(dt_stable, dt_output));

        // Nominally at most N_SUBSTEPS_MAX. Rounding of the float32 quotient
        // can raise the ceiling by one.
        n_substeps = (int)ceil(dt_output / dt_stable);
        n_substeps_frozen[face] = n_substeps;   // reused by the later launches
    } else {
        n_substeps = n_substeps_frozen[face];    // count set at t_offset = 0
    }
#endif
    float dt = dt_output / (float)n_substeps;  // substep [s]

    // Frame 0 is the initial condition, surface node included, stored before
    // any solve and not re-solved at times[0]. Output-alignment tests assert
    // this. On a warm start the CPU solvers re-solve it, so a chunked GPU series
    // differs from the unchunked run at each seam frame (the host prints a
    // warning). Under the midpoint step the stored node is the midpoint surface.
    // Later frames are stored in substep 0 of their step (below).
    if (t_offset == 0 && n_timesteps > 0) {
        output_temps[face] = T_local[0];
        // Depth maps sample the same column, with the stored surface node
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

    for (int t = 0; t < n_timesteps; ++t) {
        int tg = t_offset + t;   // global output step

        // Frame tg is the surface at times[tg], the convention of the CPU
        // solvers and of the illumination frames. The interior T_local[1..] is
        // the state at times[tg] until the interior solve of substep 0, so the
        // frame is the surface balance with flux_all[tg] against it, stored in
        // substep 0. The column after the last step of a launch is the end
        // state written to T_global, not a frame. A chunked run therefore covers
        // each epoch once.
        //
        // Q_a and Q_b are the fluxes at the two ends of step tg. They are equal
        // in flux_mode 0 and on the session's last step in flux_mode 2.
        float Q_a = flux_all[tg * n_faces + face];
        float Q_b = Q_a;
        if (flux_mode != 0) {
            if (tg + 1 < n_session)  Q_b = flux_all[(tg + 1) * n_faces + face];
            else if (flux_mode == 1) Q_b = flux_next[face];
        }

        for (int substep = 0; substep < n_substeps; ++substep) {
            // Flux interpolated linearly to the substep midpoint, as in the CPU
            // SIMD driver (ptm_thermal_sim.cpp)
            float Q_surf = Q_a;
            if (flux_mode != 0) {
                float alpha = ((float)substep + 0.5f) / (float)n_substeps;
                Q_surf = (1.0f - alpha) * Q_a + alpha * Q_b;
            }
#ifdef PTM_COLUMN_MIDPOINT
            // Implicit-midpoint column step (thermal.column_step: midpoint).
            // Pass 0 linearizes at T^n. Each later pass re-evaluates properties,
            // the surface and its slope beta = dT0/dT1 at the midpoint of the
            // previous pass, and the rows are always built on T^n. The surface
            // enters both Crank-Nicolson halves as
            // T0_eff = T0L + beta ((T1^n + T1^{n+1})/2 - T1L) through a patch of
            // row 1. The bottom condition is applied after each solve, from the
            // new T[N-2]. Unlike the legacy step, k0 and cp0 are not refreshed
            // after the surface solve, because the passes replace that refresh.
            // The frame is always a separate solve with a self-consistent k0
            // (midpoint_frame_surface).
            // @note Same step as ThermalBatchSoA::advanceTimestepMidpoint
            //       (thermal/thermal_model.cpp). Change both together.
            {
                const float dz0 = z[1] - z[0];

                // Frame tg: flux_all[tg] against the interior at times[tg]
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

                // Start-of-step column T^n. The rows are always built on it, and
                // the passes move only the linearization point.
                for (int i = 0; i < n_layers; ++i) Tn[i] = T_local[i];

                const int nb = n_layers - 1;   // bottom node
                const float dz_bottom = z[nb] - z[nb - 1];
                for (int pass = 0; pass <= midpoint_passes; ++pass) {
                    // Linearization point: T^n on pass 0. On pass p, the midpoint
                    // (T^n + T*)/2 of the result T* of pass p-1, with layer 0 that
                    // pass's T0_eff.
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
                    // The same rows in increment form. a, b, c are unchanged, and
                    // the right-hand side is d - b T^n_i - a T^n_{i-1} - c T^n_{i+1},
                    // formed from neighbor differences of the compensated T^n
                    // (Tn + T_lo). The solve returns the increment dT. Row 1 with
                    // the patch, ir = dt / (rho cp):
                    //   d1 = ir alpha (T0L - T1) + ir beta (T2 - T1) - 2 a0 beta (T1 - T1L)
                    // The bottom node has zero increment through the solve, as in
                    // the plain rows below.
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
                    c_coef[n_layers - 2] = 0.0f;   // bottom increment is zero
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
                        // Result of the step: compensated T^n + dT, then the bottom
                        // condition from the new T[N-2], with its rounding kept in T_lo
                        for (int i = 1; i < n_layers - 1; ++i) {
                            T_local[i] = Tn[i];
                            comp_add(&T_local[i], &T_lo[i], dT[i]);
                        }
                        T_local[nb] = T_local[nb - 1];
                        T_lo[nb] = T_lo[nb - 1];
                        comp_add(&T_local[nb], &T_lo[nb], q_bottom);
                    } else {
                        // An intermediate pass sets only the next linearization
                        // point, so plain float32 sums suffice
                        for (int i = 1; i < n_layers - 1; ++i) T_local[i] = Tn[i] + dT[i];
                        T_local[nb] = T_local[nb - 1] + q_bottom;
                    }
                    T_local[0] = T0L + beta_s * (0.5f * (Tn[1] + T_local[1]) - T1L);
#else
                    // Rows on T^n with the surface held at T0L in both halves, as in
                    // the legacy step, then the row-1 patch that replaces T0L by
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
                    // Fold the start-of-step bottom node into the last interior
                    // row, as the CPU does when it builds the rows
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
                    // Bottom condition after the solve, as in applyBottomBCBatch:
                    // dT/dz = Qb/k with k of the bottom link, k[N-2], of this pass
                    T_local[nb] = T_local[nb - 1] + Q_bottom * dz_bottom / k_local[nb - 1];
                    // Layer 0 keeps the midpoint surface T0_eff
                    T_local[0] = T0L + beta_s * (0.5f * (Tn[1] + T_local[1]) - T1L);
#endif  // PTM_COLUMN_COMPENSATED (midpoint rows)
                }

                for (int i = 0; i < n_layers; ++i) {
                    if (!isfinite(T_local[i])) {
                        T_local[i] = 200.0f;  // replaces a non-finite node, without a report
#ifdef PTM_COLUMN_COMPENSATED
                        T_lo[i] = 0.0f;
#endif
                    }
                }
                // Geothermal floor, as in the legacy step and the CPU
                if (T_geo > 0.0f) {
                    for (int i = 0; i < n_layers; ++i) {
#ifdef PTM_COLUMN_COMPENSATED
                        // The floor applies to the compensated value hi + lo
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
                T_lo[0] = 0.0f;   // the surface is a float32 solve, not a sum
#endif
            }
#else
            // Legacy step. Properties at the start of the substep.
            for (int i = 0; i < n_layers; ++i) {
                float T_val = T_local[i];
                k_local[i] = compute_k_model(T_val, kc_local[i], rho_local[i], R350, cond_model);
                cp_local[i] = compute_cp(T_val, cp0, cp_coeffs, n_cp_coeffs);
                if (cp_local[i] <= 0.0f || !isfinite(cp_local[i])) {
                    cp_local[i] = 800.0f;  // [J kg^-1 K^-1], without a report
                }
                kappa_local[i] = k_local[i] / (rho_local[i] * cp_local[i]);
            }

            // Step 1: surface energy balance Qs + k0 (T1 - T0)/dz = eps sigma T0^4
            // (surface_newton, the float32 twin of the CPU solveSurfaceBC)
            {
                float dz = z[1] - z[0];
                float k0 = k_local[0];
                float T1 = T_local[1];

                // Frame solve, flux_mode 1 and 2 only: flux_all[tg] against the
                // interior at times[tg], with the same properties and Newton as
                // the substep solve. It does not change the column. In flux_mode 0
                // the substep-0 solve already uses flux_all[tg].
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

                // Largest residual |f| / (4 eps sigma T^3) [K] and Newton step
                // count of this face. Each work item writes only its own face.
                // The host reports the maximum over the run.
                {
                    float resid = (h_rad > 0.0f) ? fabs(f) / h_rad : fabs(f);
                    if (resid > surf_resid_K[face]) surf_resid_K[face] = resid;
                    if (iter > surf_iters[face]) surf_iters[face] = iter;
                }

                T_local[0] = T_surf;
#ifdef PTM_COLUMN_COMPENSATED
                T_lo[0] = 0.0f;   // the surface is a float32 solve, not a sum
#endif

                // Frame tg: the surface with flux_all[tg] against the interior
                // at times[tg]. That is T_surf in flux_mode 0 and T_frame when
                // the substep flux is interpolated. The frame is held at or above
                // T_geo, the floor the column receives at the end of each substep.
                if (substep == 0 && tg > 0) {
                    float T_fr   = (flux_mode != 0) ? T_frame : T_surf;
                    float T0_out = (T_geo > 0.0f) ? fmax(T_fr, T_geo) : T_fr;
                    output_temps[tg * n_faces + face] = T0_out;
                    // Depth maps at the same instant, with node 0 replaced by the
                    // reported frame T0_out, so a map at z = 0 equals the frames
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

                // Surface properties at the new surface temperature, before the
                // rows are built. This is the order of the CPU Profile::update_T.
                // ThermalBatchSoA::advanceTimestep keeps k0 from the start of
                // the substep.
                k_local[0] = compute_k_model(T_surf, kc_local[0], rho_local[0], R350, cond_model);
                cp_local[0] = compute_cp(T_surf, cp0, cp_coeffs, n_cp_coeffs);
                if (cp_local[0] <= 0.0f || !isfinite(cp_local[0])) {
                    cp_local[0] = 800.0f;
                }
                kappa_local[0] = k_local[0] / (rho_local[0] * cp_local[0]);
            }

            // Step 2: bottom condition dT/dz = Qb/k (Hayne et al., 2017, Eq. A12),
            // T[N-1] = T[N-2] + Qb dz / k[N-2], from T[N-2] before the interior
            // solve, as in the CPU botTemp() of Profile::update_T. k is that of
            // the bottom link, k[N-2], the conductance the interior rows give
            // the link, so the link carries Qb at the start of the substep.
            // ThermalBatchSoA::advanceTimestep applies the condition after the
            // solve, from the new T[N-2].
            {
                int n = n_layers - 1;
                float dz_bottom = z[n] - z[n - 1];
                float k_bottom = k_local[n - 1];
#ifdef PTM_COLUMN_COMPENSATED
                // From the compensated T[N-2], keeping the rounding of the add
                T_local[n] = T_local[n - 1];
                T_lo[n] = T_lo[n - 1];
                comp_add(&T_local[n], &T_lo[n], Q_bottom * dz_bottom / k_bottom);
#else
                T_local[n] = T_local[n - 1] + Q_bottom * dz_bottom / k_bottom;
#endif
            }

            // Step 3: Crank-Nicolson for the interior nodes 1..N-2 (the implicit
            // form of Hayne et al., 2017, Eq. A17), with the surface and bottom
            // nodes as known values.
            // The new surface temperature enters both halves of row 1, as in the
            // CPU solvers.
            int n_int = n_layers - 2;  // interior nodes

#ifdef PTM_COLUMN_COMPENSATED
            // The same rows in increment form. a, b, c are unchanged, and the
            // right-hand side is d - b T_i - a T_{i-1} - c T_{i+1}, formed from
            // neighbor differences of the compensated state so that a change
            // below one ulp of T is kept. With ir = dt / (rho cp):
            //   row 1:       d1 = ir alpha (T0 - T1) + ir beta (T2 - T1)
            //   rows i >= 2: d_i = ir (alpha (T_{i-1} - T_i) + beta (T_{i+1} - T_i))
            // The bottom node already holds its new value and has zero increment
            // through the solve, as in the plain rows below.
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
            if (n_int > 0) c_coef[n_layers - 2] = 0.0f;   // bottom increment is zero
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

                // T0 is known, so its coupling moves to the right-hand side
                a[1] = 0.0f;
                b[1] = 1.0f + 0.5f * inv_rhocp * (alpha + beta);
                c_coef[1] = -0.5f * inv_rhocp * beta;

                // The new T0 appears in both halves, hence inv_rhocp alpha T0
                d[1] = T_local[1] + inv_rhocp * alpha * T_local[0]
                     - 0.5f * inv_rhocp * (alpha + beta) * T_local[1]
                     + 0.5f * inv_rhocp * beta * T_local[2];
            }

            // Rows 2..N-2 (Crank-Nicolson form of Hayne et al., 2017, Eqs. A17
            // and A18)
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

            // Fold the bottom node, already at its new value, into row N-2
            if (n_int > 0) {
                int last_int = n_layers - 2;  // last interior node
                d[last_int] -= c_coef[last_int] * T_local[n_layers - 1];
                c_coef[last_int] = 0.0f;  // coupling to the bottom node is on the right-hand side
            }

            // Thomas algorithm on rows 1..N-2
            for (int i = 2; i < n_layers - 1; ++i) {
                float m = a[i] / b[i - 1];
                b[i] = b[i] - m * c_coef[i - 1];
                d[i] = d[i] - m * d[i - 1];
            }

            if (n_int > 0) {
                int last_int = n_layers - 2;
                T_local[last_int] = d[last_int] / b[last_int];
                for (int i = last_int - 1; i >= 1; --i) {
                    T_local[i] = (d[i] - c_coef[i] * T_local[i + 1]) / b[i];
                }
            }
#endif  // PTM_COLUMN_COMPENSATED (legacy rows)

            // A non-finite node is replaced by 200 K. Finite values are not
            // bounded above.
            for (int i = 0; i < n_layers; ++i) {
                if (!isfinite(T_local[i])) {
                    T_local[i] = 200.0f;  // replaces a non-finite node, without a report
#ifdef PTM_COLUMN_COMPENSATED
                    T_lo[i] = 0.0f;
#endif
                }
            }

            // Geothermal floor T_geo = (Qb/(eps sigma))^(1/4). In steady darkness
            // the surface radiates the interior heat flow, so a steady column
            // lies at or above T_geo. The floor removes numerical undershoot
            // after a sharp sunlit-to-shadow transition, which the substep,
            // fixed at the start of the session, does not resolve. A dark column
            // approaches T_geo from above, so there the floor has no effect.
            if (T_geo > 0.0f) {
                for (int i = 0; i < n_layers; ++i) {
#ifdef PTM_COLUMN_COMPENSATED
                    // The floor applies to the compensated value hi + lo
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
        }  // end of substep loop

        // Sublimation-rate sum for the ice-stability depth (Schorghofer and
        // Taylor, 2007). E = A p_v(T) / sqrt(T) [molecules m^-2 s^-1], with
        // p_v = PT exp(-(L mu / k_B)(1/T - 1/TT)), PT = 611.657 Pa, TT = 273.16 K,
        // L mu / k_B = 6139.06 K and A = (2 pi k_B mu)^(-1/2) = 6.21e23 in SI
        // units. Nodes at or below 30 K are skipped. The column is sampled at
        // the end of step tg, a right-rectangle rule over
        // [accum_start, accum_end). Each work item writes only its own face.
        // @note Same constants and sampling as the CPU iceAccumulateBatchColumn
        //       (ptm_thermal_sim.cpp), including the flush to zero of a subnormal
        //       exp() factor of p_v (below about 56 K). Change both together.
        if (do_accumulate != 0 && tg >= accum_start && tg < accum_end) {
#ifdef PTM_COLUMN_MIDPOINT
            // Under the midpoint step the stored layer 0 is the midpoint surface
            // of the last substep. Node 0 here is the surface at the end of the
            // step instead, Q_b against the final interior with a self-consistent
            // k0 and the T_geo floor, as the CPU passes through surf0.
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
    }  // end of output step loop

    // End state of the launch, read by the next launch or the checkpoint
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
