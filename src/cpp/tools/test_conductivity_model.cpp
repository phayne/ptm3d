/**
 * @file test_conductivity_model.cpp
 * @brief Reference values for the regolith conductivity laws in conductivity_model.h.
 *
 * Section A compares the Martinez and Siegler (2021) law, Eq. 9 k_am(T) and Eq. 10
 * k(T, rho), with values computed independently in Python from the published
 * coefficients (docs/martinez-conductivity-model.md), from 10 K to 400 K, to a
 * relative error of 1e-12. It also checks the domain limits: the sign-change density
 * A2/A1 = 1003.5221660337263 kg m^-3 to 1e-6, k > 0 for T = 2.7-500 K and
 * rho = 1100-1800 kg m^-3, k(T < 2.7 K) equal to k(2.7 K), and rejection of densities
 * of 900 and 1000 kg m^-3. Section B compares a float copy of the OpenCL functions
 * martinez_kam_at_or_above and martinez_k with the double-precision host law, to a
 * relative error of 1e-4 for T = 3-420 K and rho = 1100-1800 kg m^-3. It checks the
 * algebra only, without an OpenCL device. Section C requires
 * conductivityK(Hayne2017, ...) to equal kc (1 + R350 T^3) (Hayne et al., 2017,
 * Eq. A4) bit for bit. The CPU column solvers write that expression inline rather
 * than calling conductivityK, so C covers the library function, not their loops.
 * Section D checks that parseConductivityModel accepts the valid names and rejects
 * unknown ones. Each check prints PASS or FAIL, and the program exits 1 if any fails.
 */

#include "../thermal/conductivity_model.h"

#include <cmath>
#include <cstdio>
#include <string>

using thermal::ConductivityModel;

static int g_failures = 0;
static int g_checks   = 0;

/// Pass if |got - expect| / |expect| <= rtol (relative to 1 when expect is 0).
static void check_rel(const char* what, double got, double expect, double rtol) {
    ++g_checks;
    const double denom = (std::abs(expect) > 0.0) ? std::abs(expect) : 1.0;
    const double rel   = std::abs(got - expect) / denom;
    const bool ok = (rel <= rtol);
    if (!ok) ++g_failures;
    std::printf("  [%s] %-42s got %.10g  expect %.10g  rel %.3e (tol %.1e)\n",
                ok ? "PASS" : "FAIL", what, got, expect, rel, rtol);
}

/// Pass if got equals expect exactly.
static void check_exact(const char* what, double got, double expect) {
    ++g_checks;
    const bool ok = (got == expect);
    if (!ok) ++g_failures;
    std::printf("  [%s] %-42s got %.17g  expect %.17g  %s\n",
                ok ? "PASS" : "FAIL", what, got, expect,
                ok ? "(bit-identical)" : "(DIFFERS)");
}

// Copy of the OpenCL functions martinez_kam_at_or_above and martinez_k (in
// gpu/thermal_kernels.cl and the kernel source embedded in gpu/thermal_opencl.cpp),
// in float so that it rounds as the device does. Change these together with them.
#define PTM_MARTINEZ_TMIN 2.7f
/// Eq. 9 k_am(t) in float [W m^-1 K^-1], for t >= 2.7 K.
static float device_martinez_kam_at_or_above(float t) {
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
/// Eq. 10 k(T, rho) in float [W m^-1 K^-1], with T held at or above 2.7 K.
static float device_martinez_k(float T, float rho) {
    float t = std::fmax(T, PTM_MARTINEZ_TMIN);
    float a = 5.0821e-6f  * rho - 5.1e-3f;
    float b = 2.0022e-13f * rho - 1.953e-10f;
    return a * device_martinez_kam_at_or_above(t) + b * (t * t * t);
}

int main() {
    std::printf("=== PTM3D conductivity-model anchor tests ===\n\n");

    // -----------------------------------------------------------------------
    // A1. Martinez and Siegler (2021) Eq. 9, amorphous endmember k_am(T)
    //     [W m^-1 K^-1]. Relative tolerance 1e-12.
    // -----------------------------------------------------------------------
    std::printf("A1. Martinez & Siegler (2021) Eq. 9  k_am(T)\n");
    struct KamRef { double T, k; };
    // References from 40-digit decimal arithmetic on the published coefficients
    // (Python decimal), so the tolerance tests this code's evaluation, not the
    // reference's rounding
    const KamRef kam_ref[] = {
        {  10.0, 0.124121643679      },  // fit accuracy 15% below 10 K
        {  30.0, 0.2014922033841852  },  // cold-trap floor
        {  60.0, 0.4164853050395556  },  // shadowed wall or slope
        { 100.0, 0.68216231458       },  // cold-trap threshold region
        { 150.0, 0.9455104629883333  },
        { 200.0, 1.1397414452425     },  // fit accuracy 3% from 200 K up
        { 250.0, 1.279632297113368   },
        { 300.0, 1.379869142631852   },  // amorphous SiO2, about 1.4 W m^-1 K^-1
        { 350.0, 1.453630404118973   },
        { 400.0, 1.512220514853438   },  // lunar noon
    };
    for (const auto& r : kam_ref) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "k_am(%.0f K)", r.T);
        check_rel(buf, thermal::martinezKam(r.T), r.k, 1e-12);
    }

    // -----------------------------------------------------------------------
    // A2. Martinez and Siegler (2021) Eq. 10, k(T, rho) [W m^-1 K^-1], at the
    //     lunar surface and deep densities (1100 and 1800 kg m^-3) and at
    //     1300 kg m^-3, the density of their Figures 1 and 3. Relative
    //     tolerance 1e-12.
    // -----------------------------------------------------------------------
    std::printf("\nA2. Martinez & Siegler (2021) Eq. 10  k_eff(T, rho)\n");
    struct KRef { double T, rho, k; };
    const KRef k_ref[] = {
        {  30.0, 1100.0, 9.946707624129984e-05},   // lunar surface density
        { 100.0, 1100.0, 0.0003594130044617198},
        { 250.0, 1100.0, 0.001017135261597655 },
        {  30.0, 1300.0, 0.0003053489696050534},
        { 100.0, 1300.0, 0.001092820424247123 },
        { 250.0, 1300.0, 0.002943466621029625 },
        { 300.0, 1300.0, 0.00383371223327769  },  // Fig. 3 "New 1300"
        { 400.0, 1300.0, 0.00643761201634512  },  // Fig. 3 "New 1300", right edge
        {  30.0, 1800.0, 0.0008200537030144371},  // lunar deep density
        { 100.0, 1800.0, 0.002926338973710632 },
        { 250.0, 1800.0, 0.007759295019609549 },
    };
    for (const auto& r : k_ref) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "k(%.0f K, %.0f kg/m3)", r.T, r.rho);
        check_rel(buf, thermal::martinezK(r.T, r.rho), r.k, 1e-12);
    }

    // -----------------------------------------------------------------------
    // A3. Domain limits
    // -----------------------------------------------------------------------
    std::printf("\nA3. Domain guards\n");
    ++g_checks;
    {
        const bool ok = (std::abs(thermal::kMartinezRhoMin - 1003.5221660337263) < 1e-6);
        if (!ok) ++g_failures;
        std::printf("  [%s] %-42s %.10f kg/m3\n", ok ? "PASS" : "FAIL",
                    "Eq.10 solid-term sign flip density", thermal::kMartinezRhoMin);
    }
    ++g_checks;
    {
        // k > 0 from the engine's lower temperature bound, ABSOLUTE_ZERO_K =
        // 2.7 K, to 500 K over the lunar density range
        bool ok = true;
        double worst_T = 0, worst_k = 1e30;
        for (double rho = 1100.0; rho <= 1800.0 + 1e-9; rho += 25.0) {
            for (double T = 2.7; T <= 500.0; T += 0.1) {
                const double k = thermal::martinezK(T, rho);
                if (k < worst_k) { worst_k = k; worst_T = T; }
                if (!(k > 0.0) || !std::isfinite(k)) ok = false;
            }
        }
        if (!ok) ++g_failures;
        std::printf("  [%s] %-42s min k = %.6e at T = %.1f K\n", ok ? "PASS" : "FAIL",
                    "k > 0 over T in [2.7,500], rho 1100-1800", worst_k, worst_T);
    }
    ++g_checks;
    {
        // Below kMartinezTMin = 2.7 K the law returns its value at 2.7 K exactly
        const bool ok = (thermal::martinezK(1.0, 1300.0) ==
                         thermal::martinezK(thermal::kMartinezTMin, 1300.0));
        if (!ok) ++g_failures;
        std::printf("  [%s] %-42s\n", ok ? "PASS" : "FAIL",
                    "T < 2.7 K clamps to the T=2.7 K value");
    }
    ++g_checks;
    {
        const bool ok = !thermal::martinezDensityIsValid(900.0) &&
                        !thermal::martinezDensityIsValid(1000.0) &&
                         thermal::martinezDensityIsValid(1100.0);
        if (!ok) ++g_failures;
        std::printf("  [%s] %-42s\n", ok ? "PASS" : "FAIL",
                    "density validity gate rejects rho < 1003.5");
    }

    // -----------------------------------------------------------------------
    // B. Host law (double) against the copy of the OpenCL functions (float)
    // -----------------------------------------------------------------------
    std::printf("\nB. Host double vs OpenCL float32 device mirror\n");
    {
        double worst = 0.0, worst_T = 0.0, worst_rho = 0.0;
        for (double rho = 1100.0; rho <= 1800.0 + 1e-9; rho += 50.0) {
            for (double T = 3.0; T <= 420.0; T += 0.5) {
                const double h = thermal::martinezK(T, rho);
                const double d = static_cast<double>(
                    device_martinez_k(static_cast<float>(T), static_cast<float>(rho)));
                const double rel = std::abs(d - h) / std::abs(h);
                if (rel > worst) { worst = rel; worst_T = T; worst_rho = rho; }
            }
        }
        ++g_checks;
        // The terms of Eq. 9 sum in magnitude to about 8 times the result at
        // 400 K, so float cancellation needs room. A change in the algebra
        // gives a far larger difference than 1e-4.
        const bool ok = (worst <= 1e-4);
        if (!ok) ++g_failures;
        std::printf("  [%s] %-42s worst rel %.3e at T=%.1f K, rho=%.0f\n",
                    ok ? "PASS" : "FAIL", "device mirror matches host",
                    worst, worst_T, worst_rho);
    }

    // -----------------------------------------------------------------------
    // C. conductivityK(Hayne2017) equals kc (1 + R350 T^3) bit for bit, with
    //    R350 = chi/350^3 and chi = 2.7
    // -----------------------------------------------------------------------
    std::printf("\nC. Hayne 2017 default path bit-identity\n");
    {
        const double R350 = 2.7 / (350.0 * 350.0 * 350.0);
        for (double T : {30.0, 100.0, 250.0, 400.0}) {
            for (double kc : {7.4e-4, 1.5e-3, 3.4e-3}) {
                const double legacy = kc * (1.0 + R350 * (T * T * T));
                char buf[64];
                std::snprintf(buf, sizeof buf, "k(%.0f K, kc=%.1e)", T, kc);
                check_exact(buf,
                            thermal::conductivityK(ConductivityModel::Hayne2017,
                                                   T, kc, /*rho=*/1300.0, R350),
                            legacy);
            }
        }
    }

    // -----------------------------------------------------------------------
    // D. thermophysical.conductivity_model names. Case, '_', '-' and spaces are
    //    ignored, and the empty string gives the default. An unknown name must
    //    return false rather than fall back to the default law.
    // -----------------------------------------------------------------------
    std::printf("\nD. conductivity_model string parsing\n");
    {
        ConductivityModel m;
        struct Case { const char* s; bool ok; ConductivityModel want; };
        const Case cases[] = {
            {"",              true,  ConductivityModel::Hayne2017},
            {"hayne2017",     true,  ConductivityModel::Hayne2017},
            {"Hayne_2017",    true,  ConductivityModel::Hayne2017},
            {"martinez2021",  true,  ConductivityModel::Martinez2021},
            {"Martinez-2021", true,  ConductivityModel::Martinez2021},
            {"MARTINEZ 2021", true,  ConductivityModel::Martinez2021},
            {"martinez2019",  false, ConductivityModel::Hayne2017},
            {"woodsrobinson", false, ConductivityModel::Hayne2017},
            {"true",          false, ConductivityModel::Hayne2017},
        };
        for (const auto& c : cases) {
            m = ConductivityModel::Martinez2021;   // so an accepted Hayne name must overwrite it
            const bool got = thermal::parseConductivityModel(c.s, m);
            ++g_checks;
            const bool ok = (got == c.ok) && (!c.ok || m == c.want);
            if (!ok) ++g_failures;
            std::printf("  [%s] parse(\"%s\") -> %s%s\n", ok ? "PASS" : "FAIL", c.s,
                        got ? "accepted " : "REJECTED",
                        got ? thermal::conductivityModelName(m) : "");
        }
    }

    std::printf("\n=== %d checks, %d failures ===\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
