/**
 * @file eigen_config.h
 * @brief Includes Eigen/Dense with Eigen assertions off and one clang warning suppressed.
 *
 * @note Include this before any other Eigen header, so that EIGEN_NO_DEBUG takes effect.
 */
#ifndef PTM_THERMAL_EIGEN_CONFIG_H
#define PTM_THERMAL_EIGEN_CONFIG_H

#ifndef EIGEN_NO_DEBUG
#define EIGEN_NO_DEBUG // disables Eigen assertions, some of which use infinity
#endif

// Large finite values for use in place of infinity. Not used by any file.
#define EIGEN_SAFE_INFINITY_FLOAT 1.0e30f
#define EIGEN_SAFE_INFINITY_DOUBLE 1.0e30

// Eigen headers use infinity, which clang warns about when finite-math options
// such as -ffast-math are on (-Wnan-infinity-disabled). The warning is suppressed
// for the Eigen headers only.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnan-infinity-disabled"
#endif

#include <Eigen/Dense>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#endif // PTM_THERMAL_EIGEN_CONFIG_H