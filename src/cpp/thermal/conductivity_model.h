/**
 * @file conductivity_model.h
 * @brief Regolith thermal conductivity laws k(T, rho).
 *
 * The default law is that of Hayne et al. (2017, Eq. A4):
 * k = kc(z) (1 + chi (T/350)^3), a contact term plus a radiative T^3 term.
 * The alternative is Martinez and Siegler (2021, JGR Planets 126, e2021JE006829):
 *
 *     Eq. 10:  k(T, rho) = (A1 rho - A2) k_am(T) + (B1 rho - B2) T^3
 *     Eq.  9:  k_am(T)   = Ac + Bc T^-4 + Cc T^-3 + Dc T^-2 + Ec T^-1
 *                             + Fc T + Gc T^2 + Hc T^3 + Ic T^4
 *
 * with k in [W m^-1 K^-1], rho in [kg m^-3] and T in [K]. The Hayne law has the
 * form k = A + B T^3 (Whipple, 1950), with Ks, Kd and chi fitted to Diviner
 * observations (Hayne et al., 2017, Table A1). Laboratory data constrain it
 * poorly below about 150 K (Martinez and Siegler, 2021), so at the temperatures
 * of permanently shadowed regions it is an extrapolation.
 *
 * Only the conductivity law of Martinez and Siegler is implemented. Their
 * density scale height H = 0.056 m is not applied, nor are the bolometric
 * albedo and the conductivities ks = 8.0e-4 and kd = 3.8e-3 W m^-1 K^-1 of
 * Feng et al. (2020). Each is a separate setting, so a reproduction of their
 * Figures 4-11 also needs thermophysical.H: 0.056. Their heat capacity is that
 * of Hayne et al. (2017), which is the one used here.
 *
 * Under Eq. 10, k depends on the local density rho(z) only, and ks and kd do
 * not enter. At rho = 1100 kg m^-3 it is 0.61-0.69 times the Hayne conductivity
 * over 150-400 K, as in their Figure 3, so this law also changes daytime
 * thermal inertia. The two laws cross at densities of about 1,300-1,600 kg m^-3
 * for T = 150-350 K.
 *
 * Validity. The k_am fit matches amorphous SiO2 (Touloukian and Ho, 1970) to
 * 3% over 200-500 K, 8% at 50 K and 900 K, and 15% below 10 K. The density fit
 * rests on laboratory data at 15-205 K (Zhong et al., 2016, NU-LHT-2M), scaled
 * over 1100-1800 kg m^-3. The published coefficients also imply three limits.
 * (A1 rho - A2) changes sign at rho = 1003.52 kg m^-3 and (B1 rho - B2) at
 * 975.43 kg m^-3, so k < 0 below about 1004 kg m^-3 (see
 * martinezDensityIsValid). k_am -> -inf as T -> 0 because Bc < 0. It is positive
 * above 0.99 K, k_am(2.7 K) = 0.0605, and kMartinezTMin keeps the argument at or
 * above 2.7 K. k_am has a local maximum of 0.1300 at 6.5 K and a local minimum of
 * 0.1228 at 11.9 K, a dip of 5.5% inside the 15% error band. k stays positive
 * there, so the fit is used as published.
 *
 * @note The OpenCL kernel source in gpu/thermal_opencl.cpp
 *       (getEmbeddedKernelSource) implements the same functions. Change both
 *       together. tools/test_conductivity_model.cpp checks both against the
 *       published values.
 */

#ifndef PTM_THERMAL_CONDUCTIVITY_MODEL_H
#define PTM_THERMAL_CONDUCTIVITY_MODEL_H

#include <cctype>
#include <string>

namespace thermal {

/// Conductivity law, set by thermophysical.conductivity_model. Hayne2017 is the
/// default, and existing results depend on it staying so.
enum class ConductivityModel : int {
    Hayne2017    = 0,  ///< k = kc(z) (1 + chi (T/350)^3) (default)
    Martinez2021 = 1   ///< k = (A1 rho - A2) k_am(T) + (B1 rho - B2) T^3
};

// Martinez and Siegler (2021) Eq. 9 coefficients, amorphous endmember k_am(T).
// Units make each term [W m^-1 K^-1] with T in [K].
constexpr double kMartinezAc = -0.203297;
constexpr double kMartinezBc = -11.472;
constexpr double kMartinezCc =  22.5793;
constexpr double kMartinezDc = -14.3084;
constexpr double kMartinezEc =   3.41742;
constexpr double kMartinezFc =   0.01101;
constexpr double kMartinezGc =  -2.8049e-5;
constexpr double kMartinezHc =   3.35837e-8;
constexpr double kMartinezIc =  -1.40021e-11;

// Martinez and Siegler (2021) Eq. 10 density coefficients. A1 [m^3 kg^-1],
// A2 dimensionless, B1 [W m^2 kg^-1 K^-4], B2 [W m^-1 K^-4].
constexpr double kMartinezA1 = 5.0821e-6;
constexpr double kMartinezA2 = 5.1e-3;
constexpr double kMartinezB1 = 2.0022e-13;
constexpr double kMartinezB2 = 1.953e-10;

/// Lowest temperature at which Eq. 9 is evaluated [K]. Equal to the solver's
/// lower bound on node temperature (ABSOLUTE_ZERO_K), and it keeps the fit away
/// from its divergence at T -> 0.
constexpr double kMartinezTMin = 2.7;

/// Densities below this make Eq. 10's solid coefficient (A1*rho - A2) negative.
constexpr double kMartinezRhoMin = kMartinezA2 / kMartinezA1;  // 1003.52 [kg m^-3]

/// True if both density coefficients of Eq. 10 are positive at rho [kg m^-3], so
/// that k > 0. A configuration that fails this would integrate a negative
/// diffusivity and should be stopped with an error.
inline bool martinezDensityIsValid(double rho) {
    return (kMartinezA1 * rho - kMartinezA2) > 0.0 &&
           (kMartinezB1 * rho - kMartinezB2) > 0.0;
}

/// Eq. 9, k_am(t) [W m^-1 K^-1], without the lower bound on t. The caller must
/// pass t >= kMartinezTMin [K]. martinezK() applies the bound once and calls this.
inline double martinezKamAtOrAbove(double t) {
    const double it = 1.0 / t;
    const double it2 = it * it;
    const double it3 = it2 * it;
    const double it4 = it2 * it2;
    const double t2 = t * t;
    const double t3 = t2 * t;
    const double t4 = t2 * t2;
    return kMartinezAc
         + kMartinezBc * it4
         + kMartinezCc * it3
         + kMartinezDc * it2
         + kMartinezEc * it
         + kMartinezFc * t
         + kMartinezGc * t2
         + kMartinezHc * t3
         + kMartinezIc * t4;
}

/// Martinez & Siegler (2021) Eq. 9: amorphous-endmember solid conductivity
/// k_am(T) [W m^-1 K^-1], evaluated at max(T, kMartinezTMin).
inline double martinezKam(double T) {
    return martinezKamAtOrAbove((T < kMartinezTMin) ? kMartinezTMin : T);
}

/// Martinez & Siegler (2021) Eq. 10: effective conductivity [W m^-1 K^-1] at
/// temperature T [K] and local bulk density rho [kg m^-3].
inline double martinezK(double T, double rho) {
    const double t  = (T < kMartinezTMin) ? kMartinezTMin : T;
    const double a  = kMartinezA1 * rho - kMartinezA2;
    const double b  = kMartinezB1 * rho - kMartinezB2;
    return a * martinezKamAtOrAbove(t) + b * (t * t * t);
}

/// Hayne et al. (2017, Eq. A4): k = kc (1 + R350 T^3) [W m^-1 K^-1], with contact
/// conductivity kc [W m^-1 K^-1], T [K] and R350 = chi/350^3 [K^-3].
inline double hayneK(double T, double kc, double R350) {
    return kc * (1.0 + R350 * (T * T * T));
}

/// Conductivity [W m^-1 K^-1] under either law, as one expression.
///
/// The column solvers do not call this. They choose the law outside their inner
/// loops so that the Hayne path keeps its vectorized form.
/// test_conductivity_model.cpp checks that the Hayne branch equals
/// kc * (1 + R350*T^3) bit for bit.
inline double conductivityK(ConductivityModel model,
                            double T, double kc, double rho, double R350) {
    return (model == ConductivityModel::Martinez2021) ? martinezK(T, rho)
                                                      : hayneK(T, kc, R350);
}

/// Parse the thermophysical.conductivity_model setting. Case, '_', '-' and spaces
/// are ignored. Returns false and leaves out unchanged for an unknown name, so
/// the caller can stop with an error instead of running the default law.
inline bool parseConductivityModel(const std::string& s, ConductivityModel& out) {
    std::string v;
    v.reserve(s.size());
    for (char c : s) {
        if (c == '_' || c == '-' || c == ' ') continue;
        v.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (v.empty() || v == "hayne" || v == "hayne2017" || v == "default") {
        out = ConductivityModel::Hayne2017;
        return true;
    }
    if (v == "martinez" || v == "martinez2021" || v == "martinezsiegler2021") {
        out = ConductivityModel::Martinez2021;
        return true;
    }
    return false;
}

/// Canonical name of a conductivity law, as written in configuration and logs.
inline const char* conductivityModelName(ConductivityModel m) {
    return (m == ConductivityModel::Martinez2021) ? "martinez2021" : "hayne2017";
}

}  // namespace thermal

#endif  // PTM_THERMAL_CONDUCTIVITY_MODEL_H
