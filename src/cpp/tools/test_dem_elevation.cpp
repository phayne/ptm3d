/**
 * @file test_dem_elevation.cpp
 * @brief Test of the DEM elevation rule (dem_elevation.h) against the shared case tables.
 *
 * Runs ptm::dem::resolve on every row of scripts/dem_elevation_cases.tsv and
 * ptm::dem::pdsNumberFromJson on every row of scripts/dem_elevation_pds_cases.tsv,
 * the tables src/python/tests/test_dem_elevation_rule.py runs through
 * scripts/dem_elevation.py. A case passes when an expected error is thrown, or
 * when the scale and offset (or the keyword value) agree with the table to a
 * relative tolerance of 1e-9 (absolute 1e-9 below magnitude 1). No GDAL is needed.
 *
 *   ./build/bin/test_dem_elevation [dem_elevation_cases.tsv [dem_elevation_pds_cases.tsv]]
 *
 * Exit 0 when every case passes. Exit 1 on any failure, a malformed row, a
 * missing table, or a table with no cases.
 */
#include "dem_elevation.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#ifndef PTM_DEM_ELEVATION_CASES
#define PTM_DEM_ELEVATION_CASES "scripts/dem_elevation_cases.tsv"
#endif
#ifndef PTM_DEM_ELEVATION_PDS_CASES
#define PTM_DEM_ELEVATION_PDS_CASES "scripts/dem_elevation_pds_cases.tsv"
#endif

namespace {
/// A table cell as a number, or std::nullopt for "-" (absent).
std::optional<double> opt(const std::string& s) {
    if (s == "-") return std::nullopt;
    return std::stod(s);
}
/// a equals b within 1e-9 max(1, |b|).
bool close(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(1.0, std::abs(b)); }
}  // namespace

/**
 * @brief Run both case tables and print one line per case and a summary.
 * @param argc, argv Optional paths to the rule table and the PDS keyword table
 * @return 0 if every case passes, 1 otherwise.
 */
int main(int argc, char** argv) {
    // Rule cases: name, meta_scale, meta_offset, meta_unit, is_integer,
    // user_scale, user_offset, body_radius_m, expect (OK or ERROR), scale, offset.
    const std::string path = argc > 1 ? argv[1] : PTM_DEM_ELEVATION_CASES;
    std::ifstream in(path);
    if (!in) {
        std::cerr << "test_dem_elevation: cannot open " << path << "\n";
        return 1;
    }
    int n = 0, fails = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> c;
        std::stringstream ss(line);
        std::string f;
        while (std::getline(ss, f, '\t')) c.push_back(f);
        if (c.size() != 11) {
            std::cerr << "FAIL: malformed case line: " << line << "\n";
            ++fails;
            continue;
        }
        ++n;
        const std::string unit = c[3] == "-" ? "" : c[3];
        std::string got;
        bool ok = false;
        try {
            auto t = ptm::dem::resolve(opt(c[1]), opt(c[2]), unit, c[4] == "1", opt(c[5]),
                                       opt(c[6]), std::stod(c[7]));
            got = "OK scale " + ptm::dem::fmt(t.scale) + " offset " + ptm::dem::fmt(t.offset);
            ok = c[8] == "OK" && close(t.scale, std::stod(c[9])) && close(t.offset, std::stod(c[10]));
        } catch (const ptm::dem::DemElevationError& e) {
            got = std::string("ERROR ") + e.what();
            ok = c[8] == "ERROR";
        }
        std::cout << (ok ? "ok:   " : "FAIL: ") << c[0] << ": " << got << "\n";
        if (!ok) ++fails;
    }
    if (n == 0) {
        std::cerr << "FAIL: no cases read from " << path << "\n";
        return 1;
    }

    // PDS label keywords read from GDAL's json:PDS text (dem_elevation_pds_cases.tsv).
    const std::string pds_path = argc > 2 ? argv[2] : PTM_DEM_ELEVATION_PDS_CASES;
    std::ifstream pin(pds_path);
    if (!pin) {
        std::cerr << "test_dem_elevation: cannot open " << pds_path << "\n";
        return 1;
    }
    int np = 0;
    while (std::getline(pin, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> c;
        std::stringstream ss(line);
        std::string f;
        while (std::getline(ss, f, '\t')) c.push_back(f);
        if (c.size() != 4) {
            std::cerr << "FAIL: malformed PDS case line: " << line << "\n";
            ++fails;
            continue;
        }
        ++np;
        std::string got;
        bool ok = false;
        try {
            auto v = ptm::dem::pdsNumberFromJson(c[2].c_str(), c[1]);
            got = v ? ptm::dem::fmt(*v) : "NONE";
            ok = v ? (c[3] != "NONE" && c[3] != "ERROR" && close(*v, std::stod(c[3]))) : c[3] == "NONE";
        } catch (const ptm::dem::DemElevationError& e) {
            got = std::string("ERROR ") + e.what();
            ok = c[3] == "ERROR";
        }
        std::cout << (ok ? "ok:   " : "FAIL: ") << c[0] << ": " << got << "\n";
        if (!ok) ++fails;
    }
    if (np == 0) {
        std::cerr << "FAIL: no cases read from " << pds_path << "\n";
        return 1;
    }
    n += np;
    std::cout << (fails ? std::to_string(fails) + " FAILURE(S)" : "PASS") << " (" << n << " cases)\n";
    return fails ? 1 : 0;
}
