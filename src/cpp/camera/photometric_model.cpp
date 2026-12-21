/**
 * @file photometric_model.cpp
 * @brief Reflectance laws, Planck radiance and thermal emission for the camera simulator.
 */
#include "photometric_model.h"
#include <algorithm>
#include <cmath>
#include "../constants/stefan_boltzmann.h"  // ptm::kStefanBoltzmann

namespace ptm {

// Physical constants (exact SI values for h, c and k_B)
static constexpr double STEFAN_BOLTZMANN = ptm::kStefanBoltzmann;  // [W m^-2 K^-4]
static constexpr double PLANCK_H = 6.62607015e-34;          // [J s]
static constexpr double SPEED_C = 2.99792458e8;             // [m s^-1]
static constexpr double BOLTZMANN_K = 1.380649e-23;         // [J K^-1]

PhotometricModel::PhotometricModel()
    : type_(ReflectanceType::LOMMEL_SEELIGER), params_() {}

PhotometricModel::PhotometricModel(ReflectanceType type, const Params& params)
    : type_(type), params_(params) {}

std::string PhotometricModel::reflectanceTypeName(ReflectanceType t) {
    switch (t) {
        case ReflectanceType::LAMBERTIAN: return "Lambertian";
        case ReflectanceType::LOMMEL_SEELIGER: return "Lommel-Seeliger";
        case ReflectanceType::MINNAERT: return "Minnaert";
        case ReflectanceType::HAPKE: return "Hapke";
    }
    return "Unknown";
}

// Reflected radiance

double PhotometricModel::reflectedRadiance(double cos_i, double cos_e,
                                            double alpha_rad,
                                            double solar_flux) const {
    if (cos_i <= 0.0 || cos_e <= 0.0) return 0.0;

    double r = 0.0;
    switch (type_) {
        case ReflectanceType::LAMBERTIAN:
            r = lambertian(cos_i, cos_e);
            break;
        case ReflectanceType::LOMMEL_SEELIGER:
            r = lommelSeeliger(cos_i, cos_e);
            break;
        case ReflectanceType::MINNAERT:
            r = minnaert(cos_i, cos_e);
            break;
        case ReflectanceType::HAPKE:
            r = hapke(cos_i, cos_e, alpha_rad);
            break;
    }

    // L = f cos(i) F. Every law returns the BRDF f, without the cos(i) factor.
    // For the Lambert law L = (A/pi) cos(i) F.
    return r * cos_i * solar_flux;
}

double PhotometricModel::reflectedRadiance(double cos_i, double cos_e,
                                            double alpha_rad,
                                            double solar_flux,
                                            double face_albedo) const {
    if (cos_i <= 0.0 || cos_e <= 0.0) return 0.0;

    // Scale by face_albedo / A_ref, with A_ref the albedo parameter of the
    // active law (ls_w, hapke_w, or albedo for Lambert and Minnaert)
    double ref_albedo = params_.albedo;
    switch (type_) {
        case ReflectanceType::LOMMEL_SEELIGER: ref_albedo = params_.ls_w; break;
        case ReflectanceType::HAPKE: ref_albedo = params_.hapke_w; break;
        default: break;
    }

    double scale = (ref_albedo > 0.0) ? (face_albedo / ref_albedo) : 1.0;
    return reflectedRadiance(cos_i, cos_e, alpha_rad, solar_flux) * scale;
}

double PhotometricModel::reflectedIF(double cos_i, double cos_e,
                                      double alpha_rad) const {
    if (cos_i <= 0.0 || cos_e <= 0.0) return 0.0;

    double r = 0.0;
    switch (type_) {
        case ReflectanceType::LAMBERTIAN:
            r = lambertian(cos_i, cos_e);
            break;
        case ReflectanceType::LOMMEL_SEELIGER:
            r = lommelSeeliger(cos_i, cos_e);
            break;
        case ReflectanceType::MINNAERT:
            r = minnaert(cos_i, cos_e);
            break;
        case ReflectanceType::HAPKE:
            r = hapke(cos_i, cos_e, alpha_rad);
            break;
    }

    // I/F = pi f cos(i), which is A cos(i) for the Lambert law
    return M_PI * r * cos_i;
}

double PhotometricModel::geometricAlbedoFromW(double w) {
    // p = w/8 + 0.49 r0 + 0.196 r0^2. The r0 terms already contain single
    // scattering, so w/8 adds the surge of B0 = 1 (see the header).
    double ww = std::max(0.0, std::min(1.0, w));
    double gamma = std::sqrt(std::max(0.0, 1.0 - ww));
    double r0 = (1.0 - gamma) / (1.0 + gamma);
    return ww / 8.0 + 0.49 * r0 + 0.196 * r0 * r0;
}

double PhotometricModel::geometricAlbedo() const {
    return geometricAlbedoFromW(params_.hapke_w);
}

// Reflectance laws, each returning the BRDF f [sr^-1]

double PhotometricModel::lambertian(double /*cos_i*/, double /*cos_e*/) const {
    // f = A/pi
    return params_.albedo / M_PI;
}

double PhotometricModel::lommelSeeliger(double cos_i, double cos_e) const {
    // f = (w/(4 pi)) / (cos i + cos e): single isotropic scattering in a
    // semi-infinite particulate medium
    double denom = cos_i + cos_e;
    if (denom < 1e-10) return 0.0;
    return (params_.ls_w / (4.0 * M_PI)) / denom;
}

double PhotometricModel::minnaert(double cos_i, double cos_e) const {
    // f = (A/pi) cos(i)^(k-1) cos(e)^(k-1), so L = (A/pi) cos(i)^k cos(e)^(k-1) F.
    // k = 1 gives the Lambert law.
    double k = params_.minnaert_k;
    return (params_.albedo / M_PI) * std::pow(cos_i, k - 1.0) * std::pow(cos_e, k - 1.0);
}

double PhotometricModel::hapke(double cos_i, double cos_e, double alpha_rad) const {
    // Hapke (1993) with isotropic multiple scattering and no roughness correction:
    // f = (w/(4 pi)) [(1 + B(alpha)) P(alpha) + H(cos i) H(cos e) - 1] / (cos i + cos e)
    double w = params_.hapke_w;
    double denom = cos_i + cos_e;
    if (denom < 1e-10) return 0.0;

    double cos_alpha = std::cos(alpha_rad);
    double P = henyeyGreenstein(cos_alpha);
    double B = oppositionSurge(alpha_rad);
    double Hi = chandrasekharH(cos_i, w);
    double He = chandrasekharH(cos_e, w);

    double bracket = (1.0 + B) * P + Hi * He - 1.0;
    return (w / (4.0 * M_PI)) * bracket / denom;
}

double PhotometricModel::henyeyGreenstein(double cos_alpha) const {
    // Henyey-Greenstein phase function in terms of the phase angle,
    // P(alpha) = (1 - g^2) / (1 + 2 g cos(alpha) + g^2)^(3/2), backscattering for g < 0
    double g = params_.hapke_g;
    double g2 = g * g;
    double denom = 1.0 + 2.0 * g * cos_alpha + g2;
    if (denom <= 0.0) return 1.0;
    return (1.0 - g2) / std::pow(denom, 1.5);
}

double PhotometricModel::oppositionSurge(double alpha_rad) const {
    // Shadow-hiding opposition surge, B(alpha) = B0 / (1 + tan(alpha/2)/h)
    double B0 = params_.hapke_B0;
    double h = params_.hapke_h;
    if (h <= 0.0) return 0.0;

    double half_alpha = alpha_rad / 2.0;
    // B is near 0 as alpha approaches pi, where tan(alpha/2) diverges
    if (half_alpha >= M_PI / 2.0 - 0.01) return 0.0;
    double tan_half = std::tan(half_alpha);
    return B0 / (1.0 + tan_half / h);
}

double PhotometricModel::chandrasekharH(double x, double w) const {
    // Approximation to the Chandrasekhar H-function for isotropic scatterers
    // (Hapke, 1981), H(x) = (1 + 2x) / (1 + 2x sqrt(1 - w))
    double gamma = std::sqrt(std::max(0.0, 1.0 - w));
    return (1.0 + 2.0 * x) / (1.0 + 2.0 * x * gamma);
}

// Thermal emission

double PhotometricModel::emissionPhase(double cos_e) const {
    switch (params_.emission_phase) {
        case EmissionPhaseType::LAMBERTIAN:
            return std::max(0.0, cos_e);
        case EmissionPhaseType::FLAT:
            return (cos_e > 0.0) ? 1.0 : 0.0;
        case EmissionPhaseType::POLYNOMIAL: {
            if (cos_e <= 0.0) return 0.0;
            double result = 0.0;
            double cos_power = 1.0;
            for (double coeff : params_.emission_poly_coeffs) {
                result += coeff * cos_power;
                cos_power *= cos_e;
            }
            return std::max(0.0, result);
        }
    }
    return std::max(0.0, cos_e);
}

double PhotometricModel::planckFunction(double lambda_m, double T) {
    // B(lambda, T) = (2 h c^2 / lambda^5) / (exp(h c / (lambda k_B T)) - 1)
    // [W m^-2 sr^-1 m^-1]
    if (T <= 0.0 || lambda_m <= 0.0) return 0.0;
    double c1 = 2.0 * PLANCK_H * SPEED_C * SPEED_C;  // 2hc^2
    double c2 = PLANCK_H * SPEED_C / BOLTZMANN_K;     // hc/k_B
    double exponent = c2 / (lambda_m * T);
    // Beyond this B is below 1e-217 of its prefactor, and exp would overflow near 710
    if (exponent > 500.0) return 0.0;
    double lambda5 = lambda_m * lambda_m * lambda_m * lambda_m * lambda_m;
    return c1 / (lambda5 * (std::exp(exponent) - 1.0));
}

double PhotometricModel::thermalSpectralRadiance(double T_kelvin, double cos_e,
                                                  double lambda_um) const {
    if (T_kelvin <= 0.0 || cos_e <= 0.0) return 0.0;
    double lambda_m = lambda_um * 1e-6;
    double B = planckFunction(lambda_m, T_kelvin);
    // Per meter to per micrometer
    B *= 1e-6;
    // The radiance of a Lambertian gray emitter does not depend on the
    // emission angle, so there is no cos(e) factor. The cos(e) weighting
    // belongs to the flux leaving the surface, not to the radiance a pixel sees.
    return params_.emissivity * B;
}

double PhotometricModel::thermalBroadbandRadiance(double T_kelvin, double cos_e) const {
    // L = eps sigma T^4 / pi, times the factor of emissionPhase()
    if (T_kelvin <= 0.0 || cos_e <= 0.0) return 0.0;
    double T4 = T_kelvin * T_kelvin * T_kelvin * T_kelvin;
    double L = params_.emissivity * STEFAN_BOLTZMANN * T4 / M_PI;
    return L * emissionPhase(cos_e);
}

} // namespace ptm
