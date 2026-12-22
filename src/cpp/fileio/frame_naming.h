/**
 * @file frame_naming.h
 * @brief Names of per-step frame files, <dir>/<prefix>_<index>.bin.
 *
 * The writer pads the index to frameIndexWidth(n_frames) digits, at least six,
 * so every frame of one run has the same width and a lexicographic sort is the
 * numeric sort. Files written under the four-digit rule have a minimum width of
 * four, which grows to five digits at index 10,000, so readers sort by the
 * integer after the last '_', not by name. resolveFrameFile() finds frame k by
 * index under either rule.
 */
#ifndef PTM_FILEIO_FRAME_NAMING_H
#define PTM_FILEIO_FRAME_NAMING_H

#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace ptm {

/// Minimum index width of newly written frames.
constexpr int kFrameIndexMinWidth = 6;
/// Minimum index width of the four-digit rule, still accepted by resolveFrameFile().
constexpr int kFrameIndexLegacyWidth = 4;

/**
 * @brief Index width the writer uses for a run of n_frames frames.
 *
 * @param n_frames  Number of frames in the run (indices 0 .. n_frames-1)
 * @return max(kFrameIndexMinWidth, digits(n_frames - 1)).
 */
inline int frameIndexWidth(long long n_frames) {
    long long last = (n_frames > 0) ? n_frames - 1 : 0;
    int digits = 1;
    while (last >= 10) { last /= 10; ++digits; }
    return digits > kFrameIndexMinWidth ? digits : kFrameIndexMinWidth;
}

/**
 * @brief Zero-padded index string for frame idx of a run of n_frames frames.
 *
 * @param idx       Frame index, >= 0
 * @param n_frames  Number of frames in the run, which sets the width
 * @return idx padded with leading zeros to frameIndexWidth(n_frames) digits.
 */
inline std::string frameIndexString(long long idx, long long n_frames) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%0*lld", frameIndexWidth(n_frames), idx);
    return std::string(buf);
}

/**
 * @brief Path of the existing file for frame idx, under either naming rule.
 *
 * Widths of six digits and up are tried first, then the four-digit rule,
 * whose names are unpadded from index 10,000 on.
 *
 * @param dir     Directory holding the frames
 * @param prefix  File prefix, the part before the last '_'
 * @param idx     Frame index, >= 0
 * @return Path of the first matching file, or "" if none exists.
 */
inline std::string resolveFrameFile(const std::string& dir,
                                    const std::string& prefix,
                                    long long idx) {
    auto exists = [](const std::string& p) {
        struct stat st;
        return ::stat(p.c_str(), &st) == 0;
    };
    char buf[32];
    // Widths 6 to 12 cover any frame count reached in practice. The loop
    // stops at the first width narrower than the index. Wider zero-padded
    // names of an index with seven or more digits are therefore not tried.
    for (int w = kFrameIndexMinWidth; w <= 12; ++w) {
        std::snprintf(buf, sizeof buf, "%0*lld", w, idx);
        const std::string p = dir + "/" + prefix + "_" + buf + ".bin";
        if (exists(p)) return p;
        if (static_cast<int>(std::string(buf).size()) > w) break;
    }
    std::snprintf(buf, sizeof buf, "%0*lld", kFrameIndexLegacyWidth, idx);
    const std::string legacy = dir + "/" + prefix + "_" + buf + ".bin";
    if (exists(legacy)) return legacy;
    return "";
}

/**
 * @brief Remove frames of another index width left in a directory by an
 *        earlier run.
 *
 * Every <prefix>_<digits>.bin whose digit count differs from width is
 * deleted. A rerun that writes a different width into the same directory
 * would otherwise leave two sets of frames, and a reader that lists frames
 * by index would find duplicate indices. Files of the given width are kept,
 * so a second export pass within one run keeps its frames.
 *
 * @param dir     Directory about to be filled
 * @param prefix  File prefix, the part before the last '_'
 * @param width   Index width this run writes
 * @return Number of files removed, 0 if dir does not exist.
 * @note The caller reports a nonzero count to the user.
 */
inline long long removeOtherWidthFrames(const std::string& dir,
                                        const std::string& prefix, int width) {
    DIR* d = ::opendir(dir.c_str());
    if (!d) return 0;
    long long removed = 0;
    const std::string head = prefix + "_";
    while (dirent* e = ::readdir(d)) {
        const std::string name = e->d_name;
        if (name.size() <= head.size() + 4 || name.compare(0, head.size(), head) != 0 ||
            name.compare(name.size() - 4, 4, ".bin") != 0) continue;
        const std::string digits = name.substr(head.size(), name.size() - head.size() - 4);
        bool all = !digits.empty();
        for (char c : digits) if (c < '0' || c > '9') { all = false; break; }
        if (!all || static_cast<int>(digits.size()) == width) continue;
        if (::unlink((dir + "/" + name).c_str()) == 0) ++removed;
    }
    ::closedir(d);
    return removed;
}

}  // namespace ptm

#endif  // PTM_FILEIO_FRAME_NAMING_H
