/**
 * @file test_epoch_parse.cpp
 * @brief Test of orbital::parseEpochJdTdb, the parser of generic_body epoch strings.
 *
 * Every accepted form is read on the TDB scale. "2000-01-01T12:00:00", the spelling of J2000 in the
 * shipped configurations, must give JD 2451545.0 with bitwise equality. Calendar forms, an explicit
 * TDB suffix and Julian dates in [1e6, 1e7) are accepted, each with the exact expected JD (tolerance
 * 0 days, 1e-9 days for a fractional second). Other time scales (UTC, Z, TT), invalid dates, bad
 * time-of-day fields, bare years and compact YYYYMMDD numbers must be refused with a message that
 * contains a given phrase. Passes when every check holds (exit 0), otherwise exit 1.
 *
 * Run: ./build/bin/test_epoch_parse
 */

#include "../orbital/epoch_parse.h"

#include <cmath>
#include <iostream>
#include <string>

namespace {
int g_checks = 0, g_failed = 0;

/// Count one check and print it as ok or FAIL.
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::cout << (ok ? "  ok    " : "  FAIL  ") << what << "\n";
    if (!ok) ++g_failed;
}

/// Check that `s` parses to Julian date `want` within `tol` [days].
void accepts(const std::string& s, double want, double tol = 0.0) {
    double jd = -1.0; std::string err;
    const bool ok = orbital::parseEpochJdTdb(s, jd, err);
    check(ok && std::fabs(jd - want) <= tol,
          "'" + s + "' -> JD " + std::to_string(want) + (ok ? "" : "  [refused: " + err + "]"));
}

/// Check that `s` is refused and that the error message contains `must_mention`.
void refuses(const std::string& s, const std::string& must_mention) {
    double jd = -1.0; std::string err;
    const bool ok = orbital::parseEpochJdTdb(s, jd, err);
    check(!ok && err.find(must_mention) != std::string::npos,
          "'" + s + "' refused (" + (ok ? "ACCEPTED as " + std::to_string(jd) : err) + ")");
}
}  // namespace

int main() {
    std::cout << "=== test_epoch_parse ===\n";
    // The J2000 spelling of the shipped configurations must give JD 2451545.0 exactly, so that
    // runs written with it keep the same epoch
    {
        double jd = 0; std::string err;
        orbital::parseEpochJdTdb("2000-01-01T12:00:00", jd, err);
        check(jd == 2451545.0, "'2000-01-01T12:00:00' == 2451545.0 EXACTLY (bitwise)");
    }
    accepts("2000-01-01 12:00:00", 2451545.0);
    accepts("2000-01-01T12:00:00 TDB", 2451545.0);
    accepts("  2000-01-01T12:00:00tdb  ", 2451545.0);
    accepts("2000-01-01", 2451544.5);
    accepts("2000-01-01T00:00", 2451544.5);
    accepts("1984-07-01T06:00:00", 2445882.75);
    accepts("2034-10-30T00:00:00.5", 2464265.5 + 0.5 / 86400.0, 1e-9);
    accepts("2024-02-29T18:00:00", 2460370.25);       // leap day
    accepts("JD 2445918.0", 2445918.0);                // a DAMIT shape-model reference epoch JD0
    accepts("jd2451545", 2451545.0);
    accepts("2451545.25", 2451545.25);
    refuses("2000-01-01T12:00:00 UTC", "time scale other than TDB");
    refuses("2000-01-01T12:00:00Z", "time scale other than TDB");
    refuses("2000-01-01T12:00:00 TT", "time scale other than TDB");
    refuses("2026", "outside the Julian-date range");
    refuses("20260924", "outside the Julian-date range");      // compact YYYYMMDD
    refuses("JD 20260924", "outside the Julian-date range");
    refuses("JD", "must be followed by a number");
    refuses("2023-02-29", "not a valid calendar date");
    refuses("2023-13-01", "not a valid calendar date");
    refuses("2023-1-5", "is not YYYY-MM-DD");
    refuses("2023-01-05T7:00", "HH:MM");
    refuses("2023-01-05T24:00:00", "out of range");
    refuses("2023-01-05T12:00:xx", "seconds");
    refuses("", "empty");
    std::cout << (g_failed ? "FAIL" : "PASS") << ": " << (g_checks - g_failed) << "/"
              << g_checks << " checks\n";
    return g_failed ? 1 : 0;
}
