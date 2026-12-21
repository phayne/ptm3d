/**
 * @file photometric_model.h
 * @brief Reflected sunlight and thermal emission seen by a camera pixel.
 *
 * Reflectance laws (Lambert, Lommel-Seeliger, Minnaert, Hapke) give the radiance
 * of a surface element lit by the Sun. Thermal emission is the Planck radiance
 * of a gray emitter at one wavelength.
 */
#pragma once

#include <cmath>
#include <vector>
#include <string>

namespace ptm {

/**
 * @brief Photometric functions of a surface for the camera simulator.
 *
 * Each reflectance law returns the bidirectional reflectance distribution
 * function f [sr^-1], the reflected radiance per unit incident irradiance, so
 * that L = f cos(i) F for a solar flux F at normal incidence. Angles: i is the
 * incidence angle, e the emission angle, alpha the phase angle.
 */
class PhotometricModel {
public:
    enum class ReflectanceType { LAMBERTIAN, LOMMEL_SEELIGER, MINNAERT, HAPKE };
    /// Angular factor of thermalBroadbandRadiance(): cos e, 1, or a polynomial in cos e
    enum class EmissionPhaseType { LAMBERTIAN, FLAT, POLYNOMIAL };

    struct Params {
        // Albedo A of the Lambert and Minnaert laws
        double albedo = 0.12;

        // Lommel-Seeliger
        double ls_w = 0.25;  // Single-scattering albedo

        // Minnaert
        double minnaert_k = 0.5;  // Exponent k, 1 for the Lambert law

        // Hapke, isotropic multiple scattering with an opposition surge
        double hapke_w = 0.25;       // Single-scattering albedo
        double hapke_B0 = 1.0;       // Opposition surge amplitude
        double hapke_h = 0.05;       // Opposition surge angular width
        double hapke_g = -0.3;       // Henyey-Greenstein asymmetry, < 0 for backscattering
        // Mean slope angle [deg]. Not used: no roughness correction is applied.
        double hapke_theta_bar = 20.0;

        // Thermal emission
        double emissivity = 0.95;
        double thermal_wavelength_um = 10.0;  // Wavelength of thermalSpectralRadiance() [um]

        // Used only by thermalBroadbandRadiance()
        EmissionPhaseType emission_phase = EmissionPhaseType::LAMBERTIAN;
        std::vector<double> emission_poly_coeffs;  // c0, c1, ... of sum c_n cos(e)^n
    };

    /// Lommel-Seeliger law with default parameters
    PhotometricModel();
    /// Model with the given reflectance law and parameters
    PhotometricModel(ReflectanceType type, const Params& params);

    /**
     * @brief Reflected radiance of a surface element, L = f(i, e, alpha) cos(i) F.
     *
     * @param cos_i       Cosine of the incidence angle
     * @param cos_e       Cosine of the emission angle
     * @param alpha_rad   Phase angle [rad]
     * @param solar_flux  Solar irradiance at normal incidence, F [W m^-2]
     * @return Radiance [W m^-2 sr^-1], 0 if cos_i <= 0 or cos_e <= 0.
     */
    double reflectedRadiance(double cos_i, double cos_e, double alpha_rad,
                             double solar_flux) const;

    /**
     * @brief Reflected radiance with the albedo of one facet.
     *
     * The radiance of the overload above is scaled by face_albedo / A_ref, with
     * A_ref = hapke_w for the Hapke law, ls_w for Lommel-Seeliger and albedo for
     * Lambert and Minnaert. The angular shape of the law is unchanged. With
     * A_ref <= 0 no scaling is done.
     *
     * @param cos_i, cos_e, alpha_rad, solar_flux  As for the overload above
     * @param face_albedo  Albedo of the facet, on the same scale as A_ref
     * @return Radiance [W m^-2 sr^-1].
     */
    double reflectedRadiance(double cos_i, double cos_e, double alpha_rad,
                             double solar_flux, double face_albedo) const;

    /// Radiance factor I/F = pi f cos(i), with F the solar irradiance at normal incidence
    double reflectedIF(double cos_i, double cos_e, double alpha_rad) const;

    /**
     * @brief Geometric albedo p of a sphere from the Hapke single-scattering albedo.
     *
     * p = w/8 + 0.49 r0 + 0.196 r0^2, with r0 = (1 - gamma)/(1 + gamma) and
     * gamma = sqrt(1 - w). The term 0.49 r0 + 0.196 r0^2 approximates the
     * zero-phase disk integral of hapke() for an isotropic phase function and
     * B0 = 0, single scattering included (within about 3% for any w). The
     * extra w/8 is the opposition surge of B0 = 1, so p is the geometric albedo
     * of an isotropic scatterer with B0 = 1, not one with the surge excluded.
     * The asymmetry g is not used.
     *
     * @param w  Single-scattering albedo, clamped to [0, 1]
     */
    static double geometricAlbedoFromW(double w);

    /// geometricAlbedoFromW() for the configured hapke_w
    double geometricAlbedo() const;

    /**
     * @brief Thermal spectral radiance of a gray Lambertian emitter, L = eps B(lambda, T).
     *
     * @param T_kelvin   Surface temperature [K]
     * @param cos_e      Cosine of the emission angle. Only its sign is used.
     * @param lambda_um  Wavelength [um]
     * @return Spectral radiance [W m^-2 sr^-1 um^-1], 0 if T <= 0 or cos_e <= 0.
     */
    double thermalSpectralRadiance(double T_kelvin, double cos_e, double lambda_um) const;

    /**
     * @brief Thermal bolometric radiance, (eps sigma T^4 / pi) times the emission phase factor.
     *
     * @param T_kelvin  Surface temperature [K]
     * @param cos_e     Cosine of the emission angle
     * @return Radiance [W m^-2 sr^-1].
     * @note With the default LAMBERTIAN phase factor cos(e) this is not the
     *       radiance of a Lambertian emitter, which does not depend on e
     *       (FLAT gives that). The camera renders with thermalSpectralRadiance().
     */
    double thermalBroadbandRadiance(double T_kelvin, double cos_e) const;

    ReflectanceType reflectanceType() const { return type_; }
    const Params& params() const { return params_; }

    /// Display name of a reflectance law
    static std::string reflectanceTypeName(ReflectanceType t);

private:
    ReflectanceType type_;
    Params params_;

    // Reflectance laws, each returning the BRDF f [sr^-1]
    double lambertian(double cos_i, double cos_e) const;
    double lommelSeeliger(double cos_i, double cos_e) const;
    double minnaert(double cos_i, double cos_e) const;
    double hapke(double cos_i, double cos_e, double alpha_rad) const;

    // Parts of the Hapke law
    double henyeyGreenstein(double cos_alpha) const;
    double oppositionSurge(double alpha_rad) const;
    double chandrasekharH(double x, double w) const;

    // Angular factor of thermalBroadbandRadiance(), set by Params::emission_phase
    double emissionPhase(double cos_e) const;

    /// Planck spectral radiance B(lambda, T) [W m^-2 sr^-1 m^-1]
    static double planckFunction(double lambda_m, double T);
};

} // namespace ptm
