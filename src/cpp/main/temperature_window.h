/**
 * @file temperature_window.h
 * @brief Check that a run has a surface temperature for every facet at every step it exports.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

namespace ptm {

/**
 * @brief Check that every face has a surface temperature at every step of a window.
 *
 * A series shorter than the window, or a value that is not finite or not above
 * 0 K, is a temperature the thermal solve did not produce. No product may show
 * a substitute for it, so the caller stops the run.
 *
 * @param temps  Surface temperature [face][absolute step] [K]
 * @param first  First absolute step of the window
 * @param end    One past the last absolute step of the window
 * @param what   Products that read the window, for the message
 * @return false, with a message naming the first missing value, if any is missing.
 */
inline bool temperatureWindowComplete(const std::vector<std::vector<double>>& temps,
                                      int first, int end, const std::string& what) {
    size_t short_faces = 0, bad_values = 0;
    long long first_face = -1;
    int first_step = -1;
    for (size_t f = 0; f < temps.size(); ++f) {
        const auto& T = temps[f];
        if (static_cast<int>(T.size()) < end) {
            ++short_faces;
            if (first_face < 0) { first_face = static_cast<long long>(f); first_step = static_cast<int>(T.size()); }
        }
        const int stop = std::min(end, static_cast<int>(T.size()));
        for (int t = std::max(first, 0); t < stop; ++t) {
            if (!(std::isfinite(T[t]) && T[t] > 0.0)) {
                ++bad_values;
                if (first_face < 0) { first_face = static_cast<long long>(f); first_step = t; }
            }
        }
    }
    if (short_faces == 0 && bad_values == 0) return true;
    std::cerr << "ERROR: the surface temperatures needed for " << what << " (steps " << first
              << " to " << end - 1 << ") are incomplete: " << short_faces
              << " face(s) have a series that ends early and " << bad_values
              << " value(s) are not finite or not above 0 K. The first is face " << first_face
              << " at step " << first_step << ". No product is written with a substitute "
                 "temperature, so the run stops." << std::endl;
    return false;
}

}  // namespace ptm
