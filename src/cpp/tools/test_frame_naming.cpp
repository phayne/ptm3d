/**
 * @file test_frame_naming.cpp
 * @brief Test of the per-step frame file names <prefix>_<index>.bin (fileio/frame_naming.h).
 *
 * The writer pads every index of a run to the width max(6, digits(n_frames - 1)). The checks are
 * (1) the width rule and the padded strings, (2) lexicographic order equal to numeric order within
 * one run, for runs of 12,345 and 1,000,002 frames, with a control on 4-digit legacy names, (3) resolveFrameFile finds 6- and 7-digit names, legacy 4-digit names
 * and the 5-digit legacy name of frame 10000, and returns "" for a missing frame or another field,
 * and (4) removeOtherWidthFrames removes the 3 frames of another width and keeps this run's frames,
 * non-frame files and other fields. Passes when every check holds (exit 0), otherwise exit 1.
 * Exit 2 if the scratch directory under /tmp cannot be created.
 *
 * Run: ./build/bin/test_frame_naming
 */

#include "../fileio/frame_naming.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

int g_checks = 0;
int g_failed = 0;

/// Count one check and print it as ok or FAIL.
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::cout << (ok ? "  ok    " : "  FAIL  ") << what << "\n";
    if (!ok) ++g_failed;
}

/// Create a small file at `p`.
void touch(const std::string& p) { std::ofstream(p) << "x"; }

}  // namespace

int main() {
    std::cout << "=== test_frame_naming ===\n";

    // 1. Width rule.
    check(ptm::frameIndexWidth(0) == 6, "width(0 frames) = 6");
    check(ptm::frameIndexWidth(1) == 6, "width(1 frame) = 6");
    check(ptm::frameIndexWidth(10000) == 6, "width(10,000 frames) = 6");
    check(ptm::frameIndexWidth(161694) == 6, "width(161,694 frames: Justitia Case 4) = 6");
    check(ptm::frameIndexWidth(1000000) == 6, "width(1,000,000 frames; last index 999999) = 6");
    check(ptm::frameIndexWidth(1000001) == 7, "width(1,000,001 frames; last index 1000000) = 7");
    check(ptm::frameIndexString(7, 192) == "000007", "frame 7 of 192 -> 000007");
    check(ptm::frameIndexString(10000, 20000) == "010000", "frame 10000 of 20000 -> 010000");
    check(ptm::frameIndexString(3, 2000000) == "0000003", "frame 3 of 2,000,000 -> 0000003");

    // 2. Lexicographic order equals numeric order within one run, for a run past 10,000 frames
    //    (where 4-digit names roll over to 5) and one past 10^6 (where the width grows to 7).
    for (long long n : {12345LL, 1000002LL}) {
        std::vector<std::string> names;
        for (long long k : {0LL, 1LL, 999LL, 1000LL, 1001LL, 9999LL, 10000LL, 10001LL,
                            n - 2, n - 1}) {
            names.push_back("temperature_" + ptm::frameIndexString(k, n) + ".bin");
        }
        std::vector<std::string> sorted = names;
        std::sort(sorted.begin(), sorted.end());
        check(sorted == names, "lexicographic order == numeric order for a " +
                                   std::to_string(n) + "-frame run");
        // Control: a lexicographic sort reorders the 4-digit minimum-width names of frames
        // 0, 9999, 10000 and 1001 (listed in that order).
        std::vector<std::string> legacy;
        for (long long k : {0LL, 9999LL, 10000LL, 1001LL}) {
            char b[32]; std::snprintf(b, sizeof b, "%04lld", k);
            legacy.push_back(std::string("temperature_") + b + ".bin");
        }
        std::vector<std::string> ls = legacy;
        std::sort(ls.begin(), ls.end());
        check(ls != legacy, "legacy 4-digit names do NOT sort numerically (control)");
    }

    // 3. Lookup by index across the current and legacy name widths.
    char tmpl[] = "/tmp/ptm_frame_naming_XXXXXX";   // scratch directory, removed at the end
    const char* d = mkdtemp(tmpl);
    if (!d) { std::cerr << "mkdtemp failed\n"; return 2; }
    const std::string dir(d);
    touch(dir + "/temperature_000012.bin");        // new
    touch(dir + "/temperature_0013.bin");          // legacy
    touch(dir + "/temperature_10000.bin");         // legacy rollover (width 5)
    touch(dir + "/temperature_1234567.bin");       // new, 7 digits
    check(ptm::resolveFrameFile(dir, "temperature", 12) == dir + "/temperature_000012.bin",
          "resolves a new 6-digit frame");
    check(ptm::resolveFrameFile(dir, "temperature", 13) == dir + "/temperature_0013.bin",
          "resolves a legacy 4-digit frame");
    check(ptm::resolveFrameFile(dir, "temperature", 10000) == dir + "/temperature_10000.bin",
          "resolves a legacy run's frame 10000 (written 5 digits wide)");
    check(ptm::resolveFrameFile(dir, "temperature", 1234567) == dir + "/temperature_1234567.bin",
          "resolves a 7-digit frame");
    check(ptm::resolveFrameFile(dir, "temperature", 14).empty(),
          "a missing frame resolves to \"\" (no silent substitute)");
    check(ptm::resolveFrameFile(dir, "direct_solar", 12).empty(),
          "a different field prefix does not match");
    // 4. Frames of another width are removed. Frames of this run's width, files whose index
    //    part is not all digits, and other fields are kept.
    touch(dir + "/temperature_000013.bin");
    touch(dir + "/temperature_z0p05m_max.bin");
    touch(dir + "/direct_solar_0013.bin");
    const long long removed = ptm::removeOtherWidthFrames(dir, "temperature", 6);
    auto exists = [](const std::string& p) { std::ifstream f(p); return f.good(); };
    check(removed == 3, "removeOtherWidthFrames removed the 3 other-width temperature frames "
                        "(0013, 10000, 1234567), got " + std::to_string(removed));
    check(exists(dir + "/temperature_000012.bin") && exists(dir + "/temperature_000013.bin"),
          "this run's 6-digit frames are kept");
    check(exists(dir + "/temperature_z0p05m_max.bin"), "a non-frame companion is kept");
    check(exists(dir + "/direct_solar_0013.bin"), "another field's frames are kept");
    check(ptm::removeOtherWidthFrames(dir + "/nope", "temperature", 6) == 0,
          "a missing directory removes nothing");

    std::string cmd = "rm -rf '" + dir + "'";
    if (std::system(cmd.c_str()) != 0) std::cerr << "warning: could not remove " << dir << "\n";

    std::cout << (g_failed ? "FAIL" : "PASS") << ": " << (g_checks - g_failed) << "/"
              << g_checks << " checks\n";
    return g_failed ? 1 : 0;
}
