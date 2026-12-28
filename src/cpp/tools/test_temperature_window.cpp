/**
 * @file test_temperature_window.cpp
 * @brief The export check refuses a missing or invalid surface temperature instead of letting a placeholder through.
 *
 * temperatureWindowComplete() runs before the frames and statistics are written.
 * Every case that once reached the products as a substitute value must fail it:
 * 0 K (a GPU solve that did not complete), NaN (a missing value), a negative
 * value, and a series that ends inside the window (the old 50 K padding). A
 * complete window passes, and values outside the window are not read. Pass:
 * the line "test_temperature_window: PASS" and exit 0.
 */

#include "main/temperature_window.h"

#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::cout << (ok ? "PASS " : "FAIL ") << what << "\n";
    if (!ok) ++g_failures;
}

/// n_faces facets with n_steps plausible temperatures each [K]
std::vector<std::vector<double>> field(std::size_t n_faces, int n_steps) {
    std::vector<std::vector<double>> T(n_faces, std::vector<double>(n_steps));
    for (std::size_t f = 0; f < n_faces; ++f)
        for (int t = 0; t < n_steps; ++t) T[f][t] = 100.0 + f + 0.5 * t;
    return T;
}

}  // namespace

int main() {
    using ptm::temperatureWindowComplete;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    auto T = field(4, 10);
    check(temperatureWindowComplete(T, 2, 10, "test"), "a complete window passes");

    auto Z = T; Z[1][5] = 0.0;
    check(!temperatureWindowComplete(Z, 2, 10, "test"), "a 0 K value fails");

    auto N = T; N[3][9] = nan;
    check(!temperatureWindowComplete(N, 2, 10, "test"), "a NaN value fails");

    auto I = T; I[0][2] = std::numeric_limits<double>::infinity();
    check(!temperatureWindowComplete(I, 2, 10, "test"), "an infinite value fails");

    auto G = T; G[2][4] = -3.0;
    check(!temperatureWindowComplete(G, 2, 10, "test"), "a negative value fails");

    auto S = T; S[2].resize(7);
    check(!temperatureWindowComplete(S, 2, 10, "test"), "a series that ends inside the window fails");

    auto O = T; O[1][0] = 0.0; O[1][1] = nan;
    check(temperatureWindowComplete(O, 2, 10, "test"), "values before the window are not read");

    check(temperatureWindowComplete(T, 2, 8, "test") && !temperatureWindowComplete(T, 2, 11, "test"),
          "the window end is exclusive, and one step past the series fails");

    std::cout << (g_failures == 0 ? "test_temperature_window: PASS" : "test_temperature_window: FAIL")
              << "\n";
    return g_failures == 0 ? 0 : 1;
}
