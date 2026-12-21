/**
 * @file thermal_state_io.h
 * @brief Thermal-state checkpoint (PTMT) reader, writer and restore checks.
 *
 * Version 1 is a 12-byte header and a float32 layer-major temperature block.
 * Versions 2 and 3 append a CRC-checked trailer that records the depth grid,
 * epoch and run identity. The byte layout is documented at kMagic.
 */

#ifndef PTM_THERMAL_STATE_IO_H
#define PTM_THERMAL_STATE_IO_H

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace thermal {
namespace state_io {

/**
 * File layout, PTMT versions 1-3.
 *
 * Fields are written one at a time in native byte order (little-endian on
 * x86-64 and arm64), with no padding.
 *
 * Version 1, the base file:
 *
 *     uint32   magic      0x50544D54 ('PTMT' as a constant, the bytes 'TMTP' on disk)
 *     uint32   n_faces
 *     uint32   n_layers
 *     float32  T[n_layers * n_faces]   [K], layer-major, index l * n_faces + f
 *
 * Temperatures are float32 on every path. A float64 CPU column is rounded to
 * float32 once, at the write, and a read returns the float32 values bit for bit as
 * written.
 *
 * Version 2 appends a trailer after the version 1 body, which is unchanged. A
 * file longer than 12 + 4 n_faces n_layers bytes has a trailer. The trailer is
 * 184 + 8 n_layers bytes:
 *
 *     uint32   trailer_magic    0x50544D58 ('PTMX' as a constant)
 *     uint32   version          2, or 3 with T_lo
 *     uint32   trailer_bytes    whole trailer, magic through crc32
 *     uint32   n_layers         equals the header's n_layers
 *     float64  z[n_layers]      depth grid [m]
 *     float64  et_seconds       ephemeris time at which the column is valid [s]
 *     float64  output_cadence_s cadence of the writing run [s]
 *     float64  refgrid_H        [m]
 *     int32    grid_m, grid_n, grid_b, reserved0
 *     float64  mesh_geomhash
 *     float64  w0_mean, w0_p05, w0_p95   reserved, written as NaN
 *     uint64   config_identity_hash      thermal/state_identity.h
 *     char[32] body_name        NUL-padded
 *     char[48] engine_git_sha   NUL-padded
 *     uint32   flags            namespace flag
 *     uint32   crc32            over every preceding byte of the file
 *
 * Version 3 is written only by a run with a compensated GPU column
 * (thermal.gpu_column_precision: compensated). Before crc32 it adds
 *
 *     uint32   lo_count         n_faces * n_layers
 *     float32  T_lo[lo_count]   [K], layer-major like T
 *
 * The state is T + T_lo with |T_lo| <= ulp(T)/2. A reader that ignores T_lo
 * restores T, the state rounded once to float32. A version 1 or 2 file loaded
 * into a compensated run starts from T_lo = 0, which is exact.
 *
 * Later versions keep the version 2 fields as a prefix, append new fields
 * before crc32, and keep crc32 last. A reader given a newer version reads the
 * prefix it knows and reports the version.
 *
 * A float64 field set to NaN, a grid integer set to -1, a zero hash or an
 * empty string means "not recorded". The w0 fields are reserved for the
 * surface swing <T^4> - <T>^4. The output-window surface series is not
 * available at the write on every solver path, so they are NaN on all paths.
 */
constexpr std::uint32_t kMagic = 0x50544D54u;          // 'PTMT' as a constant
// Trailer magic, distinct from the file's, so that bytes past the body are
// recognized as a trailer and not as unrelated appended data
constexpr std::uint32_t kTrailerMagic   = 0x50544D58u;  // 'PTMX' as a constant
// Newest trailer version this build reads. Writers write 2, or 3 when the
// trailer carries T_lo.
constexpr std::uint32_t kTrailerVersion   = 3u;
constexpr std::uint32_t kTrailerVersionV2 = 2u;
constexpr std::uint32_t kTrailerVersionLo = 3u;

// Trailer bytes that do not depend on n_layers or T_lo: 184
constexpr std::uint32_t kTrailerFixedBytes =
    4 + 4 + 4 + 4        // magic, version, trailer_bytes, n_layers
  + 8 + 8 + 8            // et_seconds, output_cadence_s, refgrid_H
  + 4 + 4 + 4 + 4        // grid_m, grid_n, grid_b, reserved0
  + 8                    // mesh_geomhash
  + 8 + 8 + 8            // w0_mean, w0_p05, w0_p95
  + 8                    // config_identity_hash
  + 32 + 48              // body_name, engine_git_sha
  + 4 + 4;               // flags, crc32

constexpr std::size_t kBodyNameBytes = 32;
constexpr std::size_t kGitShaBytes   = 48;

/// Bits of the trailer's flags field.
namespace flag {
// The column is the one after radiation coupling. Clear means the uncoupled
// column of the first iteration.
constexpr std::uint32_t kPostCouplingComplete = 1u << 0;
// Every face carries the coupled column. Clear with bit 0 set means only the
// faces selected for re-integration after coupling carry it, and the rest keep
// the first iteration's column.
constexpr std::uint32_t kAllFacesPatched = 1u << 1;
// The writing run had a positive radiation.coupling_select_dt, so the re-integration
// selector could leave a face with nonzero indirect flux at its first-iteration
// column. checkRestore() warns.
constexpr std::uint32_t kCouplingSelectDtPositive = 1u << 2;
// Reserved for batch-completion partials. Nothing writes it, and checkRestore()
// refuses it with no override, so a partial can never load as a whole-mesh state.
constexpr std::uint32_t kBatchCompletionPartial = 1u << 3;
}  // namespace flag

/// Value of a float64 trailer field that was not recorded
constexpr double kNotRecorded = std::numeric_limits<double>::quiet_NaN();

/**
 * @brief Lookup table for CRC32 (IEEE 802.3, reflected polynomial 0xEDB88320).
 *
 * This is the CRC32 of zlib and PNG, so other tools can check a value. It
 * covers the whole file because a cloud-storage placeholder can have the right
 * length and a valid first block with zeros after it. The table is built in
 * the initializer of a function-local static, which C++11 makes thread-safe.
 */
inline const std::uint32_t* crc32Table() {
    static const std::vector<std::uint32_t> t = [] {
        std::vector<std::uint32_t> v(256);
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            v[i] = c;
        }
        return v;
    }();
    return t.data();
}

/// Running CRC32: start with crc32Init(), pass the data through crc32Update()
/// in any number of pieces, and finish with crc32Final().
constexpr std::uint32_t crc32Init() { return 0xFFFFFFFFu; }

/// Fold `n` bytes at `buf` into the running CRC.
inline std::uint32_t crc32Update(std::uint32_t crc, const void* buf,
                                 std::size_t n) {
    const std::uint32_t* t = crc32Table();
    const unsigned char* p = static_cast<const unsigned char*>(buf);
    for (std::size_t i = 0; i < n; ++i)
        crc = t[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    return crc;
}

/// Final CRC32 value of a running CRC.
inline std::uint32_t crc32Final(std::uint32_t crc) { return crc ^ 0xFFFFFFFFu; }

/// The trailer (versions 2 and 3), in memory.
struct Trailer {
    std::vector<double> z;                    // depth grid [m], n_layers long
    double et_seconds       = kNotRecorded;   // ephemeris time at which the column is valid [s]
    double output_cadence_s = kNotRecorded;   // cadence of the writing run [s]
    double refgrid_H        = kNotRecorded;   // [m]
    int    grid_m = -1, grid_n = -1, grid_b = -1;
    double mesh_geomhash = kNotRecorded;
    double w0_mean = kNotRecorded, w0_p05 = kNotRecorded, w0_p95 = kNotRecorded;  // reserved
    std::uint64_t config_identity_hash = 0;
    std::string body_name;
    std::string engine_git_sha;
    std::uint32_t flags = 0;                  // bits from namespace flag
    // Low part of a compensated column [K], n_faces * n_layers, layer-major.
    // Empty means version 2 is written. readTrailer() fills it from a
    // version 3 file.
    std::vector<float> T_lo;

    // Set by readTrailer() and ignored by write(), which computes the CRC
    // from the bytes it writes
    std::uint32_t crc32_stored = 0;
    std::uint32_t version_read = 0;
    std::uint32_t bytes_read   = 0;

    /// Trailer size in bytes, magic through crc32.
    std::uint32_t sizeBytes() const {
        return kTrailerFixedBytes +
               static_cast<std::uint32_t>(z.size() * sizeof(double)) +
               (T_lo.empty() ? 0u
                             : static_cast<std::uint32_t>(4 + T_lo.size() * sizeof(float)));
    }
    /// 3 if T_lo is present, otherwise 2.
    std::uint32_t versionToWrite() const {
        return T_lo.empty() ? kTrailerVersionV2 : kTrailerVersionLo;
    }
};

/// One-line summary of a depth grid: n_layers, z[0], dz[0] = z[1] - z[0] and
/// z_max, all in meters. Logged at the write and the restore so the two can be
/// compared when the file has no trailer.
inline std::string gridFingerprint(const double* z, std::size_t n) {
    std::ostringstream os;
    if (!z || n == 0) { os << "n_layers=0"; return os.str(); }
    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "n_layers=%zu z[0]=%.9g dz[0]=%.9g z_max=%.9g",
                  n, z[0], (n > 1 ? z[1] - z[0] : 0.0), z[n - 1]);
    os << buf;
    return os.str();
}

/**
 * @brief Read the temperature block of a checkpoint and check its shape.
 *
 * Reads the 12-byte header and the float32 body. Bytes past the body are not
 * read here and the CRC is not checked. readTrailer() does both.
 *
 * @param path      Checkpoint file
 * @param n_faces   Faces in the live run, must equal the file's
 * @param n_layers  Layers in the live run, must equal the file's
 * @param out       Temperatures [K], n_layers * n_faces, layer-major
 * @param err       Reason for a false return
 * @return False on a missing file, wrong magic, shape mismatch or short body.
 */
inline bool read(const std::string& path,
                 std::size_t n_faces,
                 std::size_t n_layers,
                 std::vector<float>& out,
                 std::string& err) {
    err.clear();
    std::ifstream is(path, std::ios::binary);
    if (!is) {
        err = "cannot open '" + path + "' for reading";
        return false;
    }
    std::uint32_t magic = 0, file_faces = 0, file_layers = 0;
    is.read(reinterpret_cast<char*>(&magic),       sizeof(std::uint32_t));
    is.read(reinterpret_cast<char*>(&file_faces),  sizeof(std::uint32_t));
    is.read(reinterpret_cast<char*>(&file_layers), sizeof(std::uint32_t));
    if (!is) {
        err = "'" + path + "' is shorter than the 12-byte PTMT header";
        return false;
    }
    if (magic != kMagic) {
        char buf[128];
        std::snprintf(buf, sizeof(buf),
                      "bad magic 0x%08X (expected 0x%08X, 'PTMT')",
                      magic, kMagic);
        err = std::string(buf) + " in '" + path + "'";
        return false;
    }
    if (file_faces != static_cast<std::uint32_t>(n_faces) ||
        file_layers != static_cast<std::uint32_t>(n_layers)) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "shape mismatch: file is %u faces x %u layers, this run "
                      "is %zu x %zu",
                      file_faces, file_layers, n_faces, n_layers);
        err = std::string(buf) + " ('" + path + "')";
        return false;
    }
    const std::size_t count = static_cast<std::size_t>(file_faces) * file_layers;
    out.resize(count);
    is.read(reinterpret_cast<char*>(out.data()),
            static_cast<std::streamsize>(count * sizeof(float)));
    if (!is) {
        err = "short read on '" + path + "' (header promised " +
              std::to_string(count) + " float32 values)";
        out.clear();
        return false;
    }
    return true;
}

namespace detail {

/// Write all `n` bytes to `fd`, retrying after short writes and EINTR.
/// ::write() can return a short count on a regular file at a full disk or an
/// RLIMIT_FSIZE limit.
inline bool writeAll(int fd, const void* buf, std::size_t n, std::string& err) {
    const char* p = static_cast<const char*>(buf);
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            err = std::string("write failed: ") + std::strerror(errno);
            return false;
        }
        if (w == 0) {
            err = "write made no progress with " + std::to_string(n) +
                  " bytes still to go";
            return false;
        }
        p += w;
        n -= static_cast<std::size_t>(w);
    }
    return true;
}

// Append one field in native byte order. Fields are written one at a time, not
// as a struct, so compiler padding never reaches the file.
inline void putU32(std::vector<unsigned char>& b, std::uint32_t v) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(&v);
    b.insert(b.end(), p, p + 4);
}
inline void putI32(std::vector<unsigned char>& b, std::int32_t v) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(&v);
    b.insert(b.end(), p, p + 4);
}
inline void putU64(std::vector<unsigned char>& b, std::uint64_t v) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(&v);
    b.insert(b.end(), p, p + 8);
}
inline void putF64(std::vector<unsigned char>& b, double v) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(&v);
    b.insert(b.end(), p, p + 8);
}
inline void putStr(std::vector<unsigned char>& b, const std::string& s,
                   std::size_t width) {
    // Fixed-width, NUL-padded field. A longer string is cut to width - 1
    // characters so at least one NUL remains.
    const std::size_t n = (s.size() < width) ? s.size() : (width - 1);
    b.insert(b.end(), s.begin(), s.begin() + static_cast<long>(n));
    b.insert(b.end(), width - n, static_cast<unsigned char>(0));
}

/// Bounds-checked reader over a byte buffer. `off` advances with each read.
/// `ok` becomes false at the first overrun and stays false. take() then copies
/// nothing and the typed reads return zero, so the caller checks `ok` once
/// after a group of reads.
struct Cursor {
    const unsigned char* p = nullptr;
    std::size_t n = 0, off = 0;
    bool ok = true;
    bool take(void* dst, std::size_t k) {
        if (!ok || off + k > n) { ok = false; return false; }
        std::memcpy(dst, p + off, k);
        off += k;
        return true;
    }
    std::uint32_t u32() { std::uint32_t v = 0; take(&v, 4); return v; }
    std::int32_t  i32() { std::int32_t  v = 0; take(&v, 4); return v; }
    std::uint64_t u64() { std::uint64_t v = 0; take(&v, 8); return v; }
    double        f64() { double v = 0;        take(&v, 8); return v; }
    std::string   str(std::size_t width) {
        std::vector<char> tmp(width, '\0');
        if (!take(tmp.data(), width)) return std::string();
        // The string ends at the first NUL, or at the field width if there is none
        std::size_t len = 0;
        while (len < width && tmp[len] != '\0') ++len;
        return std::string(tmp.data(), len);
    }
};

/// Trailer bytes from trailer_magic through T_lo, without crc32. The caller
/// folds them into the running CRC and then appends it.
inline std::vector<unsigned char> serializeTrailerPrefix(const Trailer& t) {
    std::vector<unsigned char> b;
    b.reserve(t.sizeBytes());
    putU32(b, kTrailerMagic);
    putU32(b, t.versionToWrite());
    putU32(b, t.sizeBytes());
    putU32(b, static_cast<std::uint32_t>(t.z.size()));
    for (double z : t.z) putF64(b, z);
    putF64(b, t.et_seconds);
    putF64(b, t.output_cadence_s);
    putF64(b, t.refgrid_H);
    putI32(b, t.grid_m);
    putI32(b, t.grid_n);
    putI32(b, t.grid_b);
    putI32(b, 0);                       // reserved0
    putF64(b, t.mesh_geomhash);
    putF64(b, t.w0_mean);
    putF64(b, t.w0_p05);
    putF64(b, t.w0_p95);
    putU64(b, t.config_identity_hash);
    putStr(b, t.body_name,      kBodyNameBytes);
    putStr(b, t.engine_git_sha, kGitShaBytes);
    putU32(b, t.flags);
    if (!t.T_lo.empty()) {               // version 3
        putU32(b, static_cast<std::uint32_t>(t.T_lo.size()));
        const std::size_t at = b.size();
        b.resize(at + t.T_lo.size() * sizeof(float));
        std::memcpy(b.data() + at, t.T_lo.data(), t.T_lo.size() * sizeof(float));
    }
    return b;                            // crc32 not yet appended
}

}  // namespace detail

/**
 * @brief Write a checkpoint atomically.
 *
 * write() is atomic. It writes `<path>.tmp-<pid>` in the same directory,
 * fsyncs it and renames it onto `path`, so `path` never holds a partly
 * written file. The directory is not fsync'd, so after a
 * machine crash either complete file may remain. On macOS fsync() does not
 * flush the drive's write cache (F_FULLFSYNC does). A process killed between
 * the open and the rename leaves the temporary file behind. Its name does not
 * end in .bin, so the chunk runner's file patterns do not match it.
 *
 * @param path      Destination file
 * @param n_faces   Faces
 * @param n_layers  Layers
 * @param data      Temperatures [K], n_layers * n_faces, layer-major
 * @param trailer   Trailer to append, or null for a version 1 file (header and body only).
 *                  The argument has no default so that every caller decides,
 *                  and a rewrite of an existing file does not drop its trailer by accident.
 * @param err       Reason for a false return
 * @return False if a size disagrees with the shape, the trailer would exceed
 *         the uint32 trailer_bytes field, or any file operation fails. On
 *         failure the file at `path` is unchanged.
 */
inline bool write(const std::string& path,
                  std::size_t n_faces,
                  std::size_t n_layers,
                  const std::vector<float>& data,
                  const Trailer* trailer,
                  std::string& err) {
    err.clear();
    if (data.size() != n_faces * n_layers) {
        err = "refusing to write '" + path + "': buffer holds " +
              std::to_string(data.size()) + " values, header would claim " +
              std::to_string(n_faces * n_layers);
        return false;
    }
    if (trailer && trailer->z.size() != n_layers) {
        err = "refusing to write '" + path + "': the v2 trailer carries " +
              std::to_string(trailer->z.size()) +
              " depth nodes but the header would claim " +
              std::to_string(n_layers) +
              " layers. A trailer that disagrees with its own header is worse "
              "than no trailer.";
        return false;
    }
    if (trailer && !trailer->T_lo.empty()) {
        if (trailer->T_lo.size() != n_faces * n_layers) {
            err = "refusing to write '" + path + "': the v3 trailer carries " +
                  std::to_string(trailer->T_lo.size()) + " T_lo values but the header would claim " +
                  std::to_string(n_faces * n_layers) + " (n_faces x n_layers).";
            return false;
        }
        const double bytes = kTrailerFixedBytes + 8.0 * n_layers + 4.0 + 4.0 * trailer->T_lo.size();
        if (bytes > 4294967295.0) {
            err = "refusing to write '" + path + "': a v3 trailer of " + std::to_string(bytes) +
                  " bytes does not fit the format's uint32 trailer_bytes field.";
            return false;
        }
    }

    // The temporary file is in the destination's directory, so rename(2) stays
    // within one filesystem and is atomic. O_EXCL never reuses a temporary
    // file left by a killed process.
    std::string tmp;
    int fd = -1;
    const long pid = static_cast<long>(::getpid());
    for (int attempt = 0; attempt < 1024; ++attempt) {
        tmp = path + ".tmp-" + std::to_string(pid);
        if (attempt > 0) tmp += "-" + std::to_string(attempt);
        fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0666);
        if (fd >= 0) break;
        if (errno != EEXIST) {
            err = "cannot create the temporary file '" + tmp + "' for '" +
                  path + "': " + std::strerror(errno);
            return false;
        }
    }
    if (fd < 0) {
        err = "cannot create a temporary file beside '" + path +
              "': 1024 candidate names all exist (leftovers from killed "
              "writers?)";
        return false;
    }

    // From here on a failure removes the temporary file and leaves the
    // destination untouched
    auto fail = [&](const std::string& what) -> bool {
        err = what + " (writing '" + path + "' via '" + tmp + "')";
        ::close(fd);
        ::unlink(tmp.c_str());
        return false;
    };

    const std::uint32_t hdr[3] = {
        kMagic,
        static_cast<std::uint32_t>(n_faces),
        static_cast<std::uint32_t>(n_layers)
    };
    std::string w_err;
    // The CRC is accumulated as the bytes are written
    std::uint32_t crc = crc32Init();
    if (!detail::writeAll(fd, hdr, sizeof(hdr), w_err))
        return fail("header " + w_err);
    crc = crc32Update(crc, hdr, sizeof(hdr));
    if (!data.empty()) {
        if (!detail::writeAll(fd, data.data(), data.size() * sizeof(float),
                              w_err))
            return fail("body " + w_err);
        crc = crc32Update(crc, data.data(), data.size() * sizeof(float));
    }
    if (trailer) {
        std::vector<unsigned char> tb = detail::serializeTrailerPrefix(*trailer);
        crc = crc32Update(crc, tb.data(), tb.size());
        const std::uint32_t crc_final = crc32Final(crc);
        detail::putU32(tb, crc_final);
        if (tb.size() != trailer->sizeBytes())
            return fail("internal: trailer serialized to " +
                        std::to_string(tb.size()) + " bytes, sizeBytes() says " +
                        std::to_string(trailer->sizeBytes()));
        if (!detail::writeAll(fd, tb.data(), tb.size(), w_err))
            return fail("trailer " + w_err);
    }

    // fsync before the rename, so the new name never points at unwritten
    // blocks. ENOSPC and EIO often appear here rather than at write().
    while (::fsync(fd) != 0) {
        if (errno == EINTR) continue;
        return fail(std::string("fsync failed: ") + std::strerror(errno));
    }
    // close() can report a deferred write error
    if (::close(fd) != 0) {
        const std::string why = std::strerror(errno);
        fd = -1;
        err = "close failed: " + why + " (writing '" + path + "' via '" +
              tmp + "')";
        ::unlink(tmp.c_str());
        return false;
    }
    fd = -1;

    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        const std::string why = std::strerror(errno);
        ::unlink(tmp.c_str());
        err = "cannot rename '" + tmp + "' onto '" + path + "': " + why +
              " -- the previous checkpoint at that path is UNCHANGED";
        return false;
    }
    return true;
}

/// Shape and length of a checkpoint file, from probe().
struct FileInfo {
    std::uint32_t magic    = 0;
    std::uint32_t n_faces  = 0;
    std::uint32_t n_layers = 0;
    std::uint64_t values   = 0;         // n_faces * n_layers
    std::uint64_t bytes_expected = 0;   // 12 + 4 values, the version 1 length
    std::uint64_t bytes_actual   = 0;
    std::uint64_t bytes_extra    = 0;   // bytes past the version 1 length (the trailer)
};

/**
 * @brief Read a checkpoint's header and length without knowing its shape.
 *
 * For callers that do not know the shape in advance, such as
 * tools/ptm_state_info.cpp. Bytes past the version 1 length are reported in
 * bytes_extra and not interpreted. readTrailer() interprets them.
 *
 * @param path  Checkpoint file
 * @param out   Shape and length
 * @param err   Reason for a false return
 * @return False on a missing file, wrong magic, zero faces or layers, or a
 *         file shorter than its header requires.
 */
inline bool probe(const std::string& path, FileInfo& out, std::string& err) {
    err.clear();
    out = FileInfo();

    std::ifstream is(path, std::ios::binary);
    if (!is) {
        err = "cannot open '" + path + "' for reading";
        return false;
    }
    is.read(reinterpret_cast<char*>(&out.magic),    sizeof(std::uint32_t));
    is.read(reinterpret_cast<char*>(&out.n_faces),  sizeof(std::uint32_t));
    is.read(reinterpret_cast<char*>(&out.n_layers), sizeof(std::uint32_t));
    if (!is) {
        err = "'" + path + "' is shorter than the 12-byte PTMT header";
        return false;
    }
    if (out.magic != kMagic) {
        char buf[128];
        std::snprintf(buf, sizeof(buf),
                      "bad magic 0x%08X (expected 0x%08X, 'PTMT')",
                      out.magic, kMagic);
        err = std::string(buf) + " in '" + path + "'";
        return false;
    }
    if (out.n_faces == 0 || out.n_layers == 0) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "degenerate shape %u faces x %u layers: a checkpoint "
                      "with no faces or no layers carries no state",
                      out.n_faces, out.n_layers);
        err = std::string(buf) + " in '" + path + "'";
        return false;
    }

    out.values = static_cast<std::uint64_t>(out.n_faces) * out.n_layers;
    out.bytes_expected = 12ull + out.values * sizeof(float);

    is.seekg(0, std::ios::end);
    if (!is) {
        err = "cannot measure the length of '" + path + "'";
        return false;
    }
    out.bytes_actual = static_cast<std::uint64_t>(is.tellg());

    if (out.bytes_actual < out.bytes_expected) {
        err = "'" + path + "' is TRUNCATED: the header promises " +
              std::to_string(out.bytes_expected) + " bytes (" +
              std::to_string(out.n_faces) + " faces x " +
              std::to_string(out.n_layers) + " layers) and the file holds " +
              std::to_string(out.bytes_actual);
        return false;
    }
    out.bytes_extra = out.bytes_actual - out.bytes_expected;
    return true;
}

/// Result of readTrailer(). A version 1 file (Absent) loads with warnings. A
/// malformed trailer is treated as corruption and refused.
enum class TrailerStatus {
    Absent,      // version 1: the length its header implies
    Ok,          // a well-formed trailer whose CRC32 matches
    Malformed    // bytes past the body that are not a trailer, or a trailer that
                 // fails its magic, version, size, layer count or CRC
};

/**
 * @brief Read and verify a checkpoint's trailer.
 *
 * Reads the whole file once to check the CRC, which catches a placeholder file
 * of the right length that passes probe(). The CRC is taken from the last four
 * bytes of the trailer, so a newer version that appends fields still verifies.
 *
 * @param path  Checkpoint file
 * @param out   Trailer fields, valid when Ok is returned
 * @param err   Reason for Malformed. Also set, with Ok returned, when the
 *              trailer version is newer than this build reads. The caller must
 *              print it in that case.
 * @return Absent (version 1 file), Ok or Malformed.
 */
inline TrailerStatus readTrailer(const std::string& path, Trailer& out,
                                 std::string& err) {
    err.clear();
    out = Trailer();

    FileInfo info;
    if (!probe(path, info, err)) return TrailerStatus::Malformed;
    if (info.bytes_extra == 0) return TrailerStatus::Absent;

    if (info.bytes_extra < kTrailerFixedBytes) {
        err = "'" + path + "' has " + std::to_string(info.bytes_extra) +
              " bytes past the v1 body, which is less than the " +
              std::to_string(kTrailerFixedBytes) +
              "-byte fixed part of a PTMT v2 trailer. Those bytes are not a "
              "trailer this reader can interpret.";
        return TrailerStatus::Malformed;
    }

    std::ifstream is(path, std::ios::binary);
    if (!is) { err = "cannot re-open '" + path + "'"; return TrailerStatus::Malformed; }

    // Stream the header and body into the CRC, then read the trailer whole
    std::uint32_t crc = crc32Init();
    std::vector<char> buf(1u << 20);
    std::uint64_t left = info.bytes_expected;
    while (left > 0) {
        const std::size_t want =
            static_cast<std::size_t>(left < buf.size() ? left : buf.size());
        is.read(buf.data(), static_cast<std::streamsize>(want));
        if (static_cast<std::size_t>(is.gcount()) != want) {
            err = "short read while checksumming '" + path + "'";
            return TrailerStatus::Malformed;
        }
        crc = crc32Update(crc, buf.data(), want);
        left -= want;
    }

    std::vector<unsigned char> tb(static_cast<std::size_t>(info.bytes_extra));
    is.read(reinterpret_cast<char*>(tb.data()),
            static_cast<std::streamsize>(tb.size()));
    if (static_cast<std::size_t>(is.gcount()) != tb.size()) {
        err = "short read on the trailer of '" + path + "'";
        return TrailerStatus::Malformed;
    }

    detail::Cursor c{tb.data(), tb.size(), 0, true};
    const std::uint32_t tmagic = c.u32();
    if (tmagic != kTrailerMagic) {
        char b2[160];
        std::snprintf(b2, sizeof(b2),
                      "the %llu bytes past the v1 body start with 0x%08X, not "
                      "the PTMT v2 trailer magic 0x%08X ('PTMX')",
                      (unsigned long long)info.bytes_extra, tmagic,
                      kTrailerMagic);
        err = std::string(b2) + " in '" + path + "'";
        return TrailerStatus::Malformed;
    }
    out.version_read = c.u32();
    out.bytes_read   = c.u32();
    const std::uint32_t t_layers = c.u32();

    if (out.version_read < kTrailerVersionV2) {
        err = "'" + path + "' carries a PTMT trailer version " +
              std::to_string(out.version_read) + "; this build reads versions " +
              std::to_string(kTrailerVersionV2) + ".." + std::to_string(kTrailerVersion) +
              " and will not guess at an older layout.";
        return TrailerStatus::Malformed;
    }
    if (out.bytes_read != info.bytes_extra) {
        err = "'" + path + "' trailer claims " + std::to_string(out.bytes_read) +
              " bytes but " + std::to_string(info.bytes_extra) +
              " bytes follow the v1 body";
        return TrailerStatus::Malformed;
    }
    if (t_layers != info.n_layers) {
        err = "'" + path + "' trailer describes " + std::to_string(t_layers) +
              " depth nodes but the v1 header claims " +
              std::to_string(info.n_layers) + " layers";
        return TrailerStatus::Malformed;
    }
    // A newer version is read as its known prefix, with a message. The message
    // depends on the version alone, not on the size, because a newer version
    // could keep the layout and redefine a field.
    if (out.version_read > kTrailerVersion) {
        err = "'" + path + "' was written by a NEWER PTMT trailer version " +
              std::to_string(out.version_read) + " (" +
              std::to_string(out.bytes_read) +
              " bytes); reading the version-" +
              std::to_string(kTrailerVersion) + " prefix only. Fields this "
              "build knows may have been redefined.";
        // Not fatal. The caller prints err.
    } else {
        const std::uint64_t v2_bytes =
            kTrailerFixedBytes + static_cast<std::uint64_t>(t_layers) * sizeof(double);
        const std::uint64_t want = (out.version_read == kTrailerVersionLo)
            ? v2_bytes + 4 + info.values * sizeof(float) : v2_bytes;
        if (out.bytes_read != want) {
            err = "'" + path + "' trailer is " + std::to_string(out.bytes_read) +
                  " bytes; version " + std::to_string(out.version_read) +
                  " with " + std::to_string(t_layers) + " layers" +
                  (out.version_read == kTrailerVersionLo
                       ? " and " + std::to_string(info.values) + " T_lo values" : std::string()) +
                  " must be " + std::to_string(want) + ".";
            return TrailerStatus::Malformed;
        }
    }

    out.z.resize(t_layers);
    for (std::uint32_t i = 0; i < t_layers; ++i) out.z[i] = c.f64();
    out.et_seconds       = c.f64();
    out.output_cadence_s = c.f64();
    out.refgrid_H        = c.f64();
    out.grid_m           = c.i32();
    out.grid_n           = c.i32();
    out.grid_b           = c.i32();
    (void)c.i32();                        // reserved0
    out.mesh_geomhash    = c.f64();
    out.w0_mean          = c.f64();
    out.w0_p05           = c.f64();
    out.w0_p95           = c.f64();
    out.config_identity_hash = c.u64();
    out.body_name        = c.str(kBodyNameBytes);
    out.engine_git_sha   = c.str(kGitShaBytes);
    out.flags            = c.u32();
    if (out.version_read == kTrailerVersionLo) {   // version 3: T_lo
        const std::uint32_t lo_count = c.u32();
        if (lo_count != info.values) {
            err = "'" + path + "' v3 trailer carries " + std::to_string(lo_count) +
                  " T_lo values but the header describes " + std::to_string(info.values);
            return TrailerStatus::Malformed;
        }
        out.T_lo.resize(lo_count);
        c.take(out.T_lo.data(), static_cast<std::size_t>(lo_count) * sizeof(float));
    }
    if (!c.ok) {
        err = "'" + path + "' trailer ended mid-field";
        return TrailerStatus::Malformed;
    }

    // The CRC is the last four bytes of the trailer, not the four after the
    // fields this build knows. A newer version appends fields before it.
    std::memcpy(&out.crc32_stored, tb.data() + (tb.size() - 4), 4);
    crc = crc32Update(crc, tb.data(), tb.size() - 4);
    const std::uint32_t crc_computed = crc32Final(crc);
    if (crc_computed != out.crc32_stored) {
        char b2[224];
        std::snprintf(b2, sizeof(b2),
                      "CRC32 MISMATCH: the file checksums to 0x%08X, its own "
                      "trailer records 0x%08X. The bytes on disk are not the "
                      "bytes that were written (truncation, a partial "
                      "cloud-sync fetch, or edit-in-place)",
                      crc_computed, out.crc32_stored);
        err = std::string(b2) + " -- '" + path + "'";
        return TrailerStatus::Malformed;
    }
    return TrailerStatus::Ok;
}

/**
 * @brief The live run's side of a restore, compared by checkRestore() with the trailer.
 *
 * A field left at its sentinel (NaN, -1, 0 or empty) on either side is not
 * compared. Only some skipped comparisons are listed as unverified (see
 * checkRestore()).
 */
struct Identity {
    std::vector<double> z;                    // depth grid [m]
    double et_first         = kNotRecorded;   // ephemeris time of the run's first integrated step [s]
    double output_cadence_s = kNotRecorded;   // [s]
    double refgrid_H        = kNotRecorded;   // [m]
    int    grid_m = -1, grid_n = -1, grid_b = -1;
    double mesh_geomhash = kNotRecorded;
    std::uint64_t config_identity_hash = 0;
    std::string body_name;
    // True when the run couples radiation, so that a column from before
    // coupling (flag bit 0 clear) starts the radiation-fed faces uncoupled
    bool coupled_run = false;
};

/// Outcome of checkRestore().
struct RestoreVerdict {
    std::vector<std::string> refusals;    // any entry stops the run
    std::vector<std::string> warnings;    // printed, the run continues
    std::vector<std::string> unverified;  // quantities the file could not confirm
    bool ok() const { return refusals.empty(); }
};

namespace detail {

// |a - b| <= rel max(|a|, |b|), or <= rel when both are zero. False if either
// value is not finite.
inline bool relEqual(double a, double b, double rel) {
    if (!(std::isfinite(a) && std::isfinite(b))) return false;
    const double scale = (std::fabs(a) > std::fabs(b) ? std::fabs(a)
                                                      : std::fabs(b));
    return std::fabs(a - b) <= rel * (scale > 0.0 ? scale : 1.0);
}

// True if `key` is in `allow`
inline bool named(const std::vector<std::string>& allow, const char* key) {
    for (const std::string& s : allow) if (s == key) return true;
    return false;
}

}  // namespace detail

/**
 * @brief Decide whether a checkpoint may be restored into the live run.
 *
 * With no trailer, every identity quantity is listed as unverified and nothing
 * is refused. With a trailer, the clauses are: depth grid (relative 1e-12 per
 * node), mesh hash, body name, configuration hash, grid_m, grid_n, grid_b,
 * refgrid_H and epoch. The depth grid, mesh, configuration and epoch are listed
 * as unverified when either side lacks them, except that a depth grid missing
 * only from the run is skipped without a note. Body name, the grid integers
 * and refgrid_H are skipped without a note when either side lacks them.
 *
 * Epoch, with gap = et_first - et_seconds: |gap| <= 1e-3 s passes (the states
 * tile). 0 < gap <= one output cadence warns (a hand-off written without
 * thermal.checkpoint_lookahead_steps: 1, one step stale). A larger positive
 * gap, or any positive gap when the run's cadence is unknown, is refused, since
 * the restored column never existed at this epoch. A
 * negative gap is refused as an overlap, since the run would integrate a span the
 * column has already passed through.
 *
 * Flag bit 2 and a column from before coupling restored into a coupled run
 * give warnings.
 *
 * A version 1 file records only its shape. Two grids with the same layer count
 * load each other's columns, and the epoch is unknown. checkRestore() lists
 * each quantity such a file cannot confirm, and gridFingerprint() logs the
 * grid at the write and the restore.
 *
 * @param t               Trailer, or null when there is none
 * @param status          readTrailer() result
 * @param run             Live run identity
 * @param allow_mismatch  Clause keys whose refusal becomes a warning: "depth_grid",
 *                        "mesh", "config", "body", "grid_m", "grid_n", "grid_b",
 *                        "refgrid_H", "epoch". There is no option that lifts all clauses at once.
 * @param v               Verdict, reset on entry
 * @note Flag bit 3 (kBatchCompletionPartial) is always refused, whatever allow_mismatch holds.
 *       The engine passes null unless status is Ok, and refuses a Malformed
 *       trailer itself, after this call.
 */
inline void checkRestore(const Trailer* t, TrailerStatus status,
                         const Identity& run,
                         const std::vector<std::string>& allow_mismatch,
                         RestoreVerdict& v) {
    v = RestoreVerdict();

    auto fail = [&](const char* key, const std::string& msg) {
        if (detail::named(allow_mismatch, key))
            v.warnings.push_back(std::string(msg) +
                                 "  [downgraded to a warning by "
                                 "thermal.state_restore_allow_mismatch: [" +
                                 key + "]]");
        else
            v.refusals.push_back(std::string(msg) +
                                 "  [to override this ONE field: "
                                 "thermal.state_restore_allow_mismatch: [" +
                                 key + "]]");
    };

    if (status == TrailerStatus::Absent || t == nullptr) {
        v.unverified.push_back(
            "depth grid z[]      -- a restore onto a DIFFERENT grid with the "
            "same layer count is accepted in silence");
        v.unverified.push_back(
            "epoch               -- the epoch this column belongs to is not in "
            "the file, so a cross-window or cross-season restore cannot be "
            "detected");
        v.unverified.push_back(
            "body + properties   -- the physics the column was integrated with");
        v.unverified.push_back(
            "mesh identity       -- whether these faces are this mesh's faces");
        v.unverified.push_back(
            "radiation coupling  -- whether the column is pre- or "
            "post-coupling ");
        return;
    }

    // A batch-completion partial is not a whole-mesh state
    if (t->flags & flag::kBatchCompletionPartial) {
        v.refusals.push_back(
            "this checkpoint is a BATCH-COMPLETION PARTIAL (trailer flag bit3): "
            "it covers only the faces one device had finished, and the rest of "
            "the column block is not a solved state. It can never be promoted "
            "to a whole-mesh checkpoint. This refusal is NOT overridable.");
    }

    // Depth grid and mesh. A mismatch in either would put the restored values
    // on the wrong depths or the wrong faces.
    if (!t->z.empty() && !run.z.empty()) {
        if (t->z.size() != run.z.size()) {
            fail("depth_grid",
                 "depth grid: the checkpoint carries " +
                 std::to_string(t->z.size()) + " nodes, this run builds " +
                 std::to_string(run.z.size()));
        } else {
            std::size_t bad = t->z.size();
            for (std::size_t i = 0; i < t->z.size(); ++i) {
                if (!detail::relEqual(t->z[i], run.z[i], 1e-12)) { bad = i; break; }
            }
            if (bad < t->z.size()) {
                char b2[224];
                std::snprintf(b2, sizeof(b2),
                              "depth grid: node %zu is %.17g m in the "
                              "checkpoint and %.17g m in this run (first of "
                              "possibly several). The column would be "
                              "reinterpreted onto the wrong depths",
                              bad, t->z[bad], run.z[bad]);
                fail("depth_grid", b2);
            }
        }
    } else if (t->z.empty()) {
        v.unverified.push_back("depth grid z[]      -- absent from the trailer");
    }

    if (std::isfinite(t->mesh_geomhash) && std::isfinite(run.mesh_geomhash)) {
        if (!detail::relEqual(t->mesh_geomhash, run.mesh_geomhash, 1e-12)) {
            char b2[224];
            std::snprintf(b2, sizeof(b2),
                          "mesh: geometry hash %.17g in the checkpoint, %.17g "
                          "in this run. These faces are not those faces",
                          t->mesh_geomhash, run.mesh_geomhash);
            fail("mesh", b2);
        }
    } else {
        v.unverified.push_back("mesh identity       -- not recorded");
    }

    // Body and thermophysical configuration
    if (!t->body_name.empty() && !run.body_name.empty() &&
        t->body_name != run.body_name) {
        fail("body", "body: the checkpoint was integrated on '" + t->body_name +
                     "', this run is '" + run.body_name + "'");
    }
    if (t->config_identity_hash != 0 && run.config_identity_hash != 0) {
        if (t->config_identity_hash != run.config_identity_hash) {
            char b2[224];
            std::snprintf(b2, sizeof(b2),
                          "physics: config identity hash 0x%016llX in the "
                          "checkpoint, 0x%016llX in this run. See "
                          "thermal/state_identity.h for exactly which "
                          "quantities that covers -- and which it does not",
                          (unsigned long long)t->config_identity_hash,
                          (unsigned long long)run.config_identity_hash);
            fail("config", b2);
        }
    } else {
        v.unverified.push_back(
            "thermophysics       -- config identity hash not recorded");
    }

    // Grid parameters, compared one by one although z[] covers them, so the
    // message names the setting that differs. The clause keys for
    // allow_mismatch are grid_m, grid_n and grid_b. The messages name the YAML
    // keys thermal.thermal_m, thermal_n and thermal_b, which config_parser.cpp
    // reads into the C++ fields thermal.grid_m, grid_n and grid_b. The C++
    // field names are not configuration keys.
    if (t->grid_m >= 0 && run.grid_m >= 0 && t->grid_m != run.grid_m)
        fail("grid_m", "thermal.thermal_m: " + std::to_string(t->grid_m) +
                       " in the checkpoint, " + std::to_string(run.grid_m) +
                       " in this run");
    if (t->grid_n >= 0 && run.grid_n >= 0 && t->grid_n != run.grid_n)
        fail("grid_n", "thermal.thermal_n: " + std::to_string(t->grid_n) +
                       " in the checkpoint, " + std::to_string(run.grid_n) +
                       " in this run");
    if (t->grid_b >= 0 && run.grid_b >= 0 && t->grid_b != run.grid_b)
        fail("grid_b", "thermal.thermal_b: " + std::to_string(t->grid_b) +
                       " in the checkpoint, " + std::to_string(run.grid_b) +
                       " in this run");
    if (std::isfinite(t->refgrid_H) && std::isfinite(run.refgrid_H) &&
        !detail::relEqual(t->refgrid_H, run.refgrid_H, 1e-12)) {
        char b2[192];
        std::snprintf(b2, sizeof(b2),
                      "refgrid_H: %.17g m in the checkpoint, %.17g m in this "
                      "run (the median H every solver path builds its shared "
                      "grid on)", t->refgrid_H, run.refgrid_H);
        fail("refgrid_H", b2);
    }

    // Epoch. This clause separates a chunk hand-off from a warm start. The gap
    // d = et_first - et_seconds is signed. |d| within the tolerance: the
    // states tile and the restore passes. 0 < d <= one output cadence: a
    // hand-off written with thermal.checkpoint_lookahead_steps of 0, one step
    // stale, which warns. Larger d: the state never existed at this epoch and
    // is refused. d < 0: the windows overlap, and the restore is refused with
    // its own message.
    if (std::isfinite(t->et_seconds) && std::isfinite(run.et_first)) {
        const double d = run.et_first - t->et_seconds;
        const double ad = std::fabs(d);
        const double cadence = std::isfinite(run.output_cadence_s)
                                   ? std::fabs(run.output_cadence_s)
                                   : 0.0;
        // Tolerance [s]: far below any output cadence and far above the
        // float64 resolution of ephemeris time near J2000 + 1e9 s (about 1e-7 s)
        const double tol = 1e-3;
        if (ad > tol) {
            char b2[512];
            if (d < 0.0) {
                // The checkpoint is later than the run's first epoch. The run
                // would integrate again a span the column has passed through
                // and count it twice in merged statistics. The look-ahead
                // advice for a stale hand-off does not apply here.
                std::snprintf(b2, sizeof(b2),
                              "epoch: the checkpoint is at ET %.6f, which is "
                              "%.6f s (%.4f days) AFTER this run's first epoch "
                              "ET %.6f. The run would re-integrate a span the "
                              "banked column has already passed, so the two "
                              "windows OVERLAP rather than tile. This is a "
                              "chunk index or a start_time_offset_seconds that "
                              "was not advanced, not a look-ahead problem.",
                              t->et_seconds, -d, -d / 86400.0, run.et_first);
                fail("epoch", b2);
            } else if (cadence > 0.0 && ad <= cadence * (1.0 + 1e-9)) {
                std::snprintf(b2, sizeof(b2),
                              "epoch: the checkpoint is at ET %.6f and this run "
                              "starts at ET %.6f -- %.6f s apart, which is one "
                              "output cadence (%.6f s). That is a hand-off "
                              "written WITHOUT thermal.checkpoint_lookahead_"
                              "steps: 1, so the restored column is one step "
                              "stale. The run continues; set the look-ahead in "
                              "the writing chunk to remove the seam.",
                              t->et_seconds, run.et_first, d, cadence);
                v.warnings.push_back(b2);
            } else {
                std::snprintf(b2, sizeof(b2),
                              "epoch: the checkpoint is at ET %.6f and this run "
                              "starts at ET %.6f -- %.6f s apart (%.4f days). "
                              "The banked column is a state that never existed "
                              "at this run's epoch, so restoring it reports an "
                              "unintegrated gap as physics. Chaining is "
                              "admissible only where the states TILE the "
                              "timeline (scripts/run_chunked_simulation.py); "
                              "across windows or seasons it is not.",
                              t->et_seconds, run.et_first, d, d / 86400.0);
                fail("epoch", b2);
            }
        }
    } else {
        v.unverified.push_back(
            "epoch               -- not recorded by one side; a cross-window "
            "restore cannot be detected");
    }

    // Radiation-coupling state of the column
    if (t->flags & flag::kCouplingSelectDtPositive) {
        v.warnings.push_back(
            "the writing run had a positive radiation coupling_select_dt, so "
            "its re-thermal selector could leave a face with nonzero indirect "
            "flux frozen at its iter-0 column . Treat this "
            "checkpoint as provisional.");
    }
    if (run.coupled_run && !(t->flags & flag::kPostCouplingComplete)) {
        v.warnings.push_back(
            "this checkpoint is the PRE-coupling (iter-0) column and this run "
            "couples radiation: the faces radiation feeds resume from an "
            "un-coupled state. That is a known limitation.");
    } else if ((t->flags & flag::kPostCouplingComplete) &&
               !(t->flags & flag::kAllFacesPatched)) {
        v.warnings.push_back(
            "this checkpoint is post-coupling, but only the re-thermal'd "
            "selection carries the coupled column; the rest keep iter-0's. "
            "That is the intended behavior at default settings -- recorded "
            "here so it is never inferred.");
    }
}

}  // namespace state_io
}  // namespace thermal

#endif  // PTM_THERMAL_STATE_IO_H
