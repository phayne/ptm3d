#ifndef PTM_STEFAN_BOLTZMANN_H
#define PTM_STEFAN_BOLTZMANN_H

/**
 * @file stefan_boltzmann.h
 * @brief The Stefan-Boltzmann constant, one definition for the whole engine.
 *
 * sigma = 2 pi^5 k_B^4 / (15 h^3 c^2). With k_B, h and c exact in the SI, sigma
 * is exact as well, 5.670374419...e-8 W m^-2 K^-4 (CODATA 2018).
 *
 * @note OpenCL kernels cannot include this header. Their kernel text defines
 * the same value in single precision, and static_asserts in
 * gpu/thermal_opencl.cpp and gpu/radiosity_opencl.cpp fail the build if this
 * constant changes without them. Change them together.
 */
namespace ptm {

inline constexpr double kStefanBoltzmann = 5.670374419e-8;  // [W m^-2 K^-4]

}  // namespace ptm

#endif  // PTM_STEFAN_BOLTZMANN_H
