/**
 * @file radiosity_reconstruction.h
 * @brief Outgoing radiosity of each facet recovered from its absorbed fluxes.
 *
 * The radiosity solver (RadiositySolver::solveTwoBand) keeps the absorbed
 * indirect fluxes of each band but not the converged radiosities B. With
 * R = 1 - eps the infrared reflectance and A the diffuse visible albedo, it
 * computes
 *
 *     Q_ir  = eps (B_ir - eps sigma T^4) / (1 - eps)
 *     Q_vis = (1 - A) (B_vis - A_src Q_dir) / A
 *
 * where A_src Q_dir is the first scattering of the direct beam. Inverting these
 * gives
 *
 *     B_ir  = eps sigma T^4 + (1 - eps) Q_ir / eps
 *     B_vis = A_src Q_dir + A Q_vis / (1 - A)
 *
 * B is the outgoing radiosity (emitted plus reflected) [W m^-2], the quantity a
 * view-factor row is multiplied by to give the flux arriving at a passive
 * target. test_flux_cube_identity checks that these functions reproduce the
 * solver's own B to 1e-12 relative.
 */
#ifndef PTM_RADIOSITY_RECONSTRUCTION_H
#define PTM_RADIOSITY_RECONSTRUCTION_H

#include <cstddef>
#include <string>
#include <vector>

namespace radiation {

// Stefan-Boltzmann constant [W m^-2 K^-4], equal to ptm::kStefanBoltzmann, which
// the solver uses for the emission
constexpr double kReconSigmaSB = 5.670374419e-8;

// Limits for the inversion. As eps -> 0 or A -> 1 the facet absorbs nothing in
// that band, so the absorbed flux cannot determine the reflected part of B,
// and the factors (1 - eps)/eps and A/(1 - A) amplify its round-off.
constexpr double kReconMinEmissivity = 1e-3;   // eps must exceed this
constexpr double kReconMaxAlbedo     = 1.0 - 1e-3;  // A must stay below this

/**
 * @brief Outgoing thermal infrared radiosity of one facet [W m^-2].
 *
 * B_ir = eps sigma T^4 + (1 - eps) Q_ir / eps.
 *
 * @param eps       Emissivity the solver used for the facet, > kReconMinEmissivity
 * @param T         Surface temperature [K]
 * @param q_ind_ir  Absorbed indirect infrared flux, lastIndirectIR() [W m^-2]
 * @return B_ir [W m^-2].
 */
inline double reconstructBIR(double eps, double T, double q_ind_ir) {
    const double T2 = T * T;
    const double emission = eps * kReconSigmaSB * T2 * T2;
    return emission + (1.0 - eps) * (q_ind_ir / eps);
}

/**
 * @brief Outgoing visible radiosity of one facet [W m^-2].
 *
 * B_vis = A_src Q_dir + A Q_vis / (1 - A).
 *
 * @param a_src      Albedo for the direct beam at its incidence angle, as used
 *                   by the solver in this step (RadiositySolver::setSolarSourceAlbedo)
 * @param q_dir      Direct solar flux on the facet [W m^-2]
 * @param a_bond     Diffuse (Bond) albedo, the reflectance of the scattering
 *                   operator, < kReconMaxAlbedo
 * @param q_ind_vis  Absorbed indirect visible flux, lastIndirectVisible() [W m^-2]
 * @return B_vis [W m^-2].
 * @note a_src and a_bond differ in general. Passing the Bond albedo for a_src
 *       gives a wrong B_vis whenever the albedo depends on incidence.
 */
inline double reconstructBVis(double a_src, double q_dir,
                              double a_bond, double q_ind_vis) {
    return a_src * q_dir + a_bond * (q_ind_vis / (1.0 - a_bond));
}

/**
 * @brief Check that every facet is within the limits of the inversion.
 *
 * @param emissivity   Emissivity per facet
 * @param bond_albedo  Diffuse (Bond) albedo per facet
 * @param reason       Receives the first failing facet and its value, or is
 *                     cleared if all pass
 * @return True if every facet has eps > kReconMinEmissivity and
 *         A < kReconMaxAlbedo.
 * @note The caller stops with an error on false. No approximate value is
 *       substituted.
 */
inline bool checkReconstructible(const std::vector<double>& emissivity,
                                 const std::vector<double>& bond_albedo,
                                 std::string& reason) {
    for (size_t i = 0; i < emissivity.size(); ++i) {
        if (!(emissivity[i] > kReconMinEmissivity)) {
            reason = "face " + std::to_string(i) + " has emissivity " +
                     std::to_string(emissivity[i]) + " <= " +
                     std::to_string(kReconMinEmissivity) +
                     "; the IR radiosity inversion divides by emissivity and the "
                     "solver's own REFL_GUARD fallback is not observable from the host";
            return false;
        }
    }
    for (size_t i = 0; i < bond_albedo.size(); ++i) {
        if (!(bond_albedo[i] < kReconMaxAlbedo)) {
            reason = "face " + std::to_string(i) + " has Bond albedo " +
                     std::to_string(bond_albedo[i]) + " >= " +
                     std::to_string(kReconMaxAlbedo) +
                     "; the visible radiosity inversion divides by (1 - albedo)";
            return false;
        }
    }
    reason.clear();
    return true;
}

}  // namespace radiation

#endif  // PTM_RADIOSITY_RECONSTRUCTION_H
