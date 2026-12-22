/**
 * @file physics_constants.h
 * @brief Alias ptm::constants for ptm_thermal::constants.
 */
#pragma once

#include "constants.h"

// An alias, not a second namespace, so each constant has one definition
namespace ptm { namespace constants = ptm_thermal::constants; }