/**
 * @file batch_checkpoint.h
 * @brief Batch-completion partials (PTMB) that let a restarted run skip finished face batches.
 *
 * The thermal solvers integrate one face batch over the whole window before
 * starting the next, so at a batch boundary a known set of faces is finished
 * for the window. A partial banks those faces, and a restart integrates only
 * the batches not yet banked. A run that dies inside a batch loses that
 * batch's whole integration. The runner's process-level chunk split
 * (scripts/run_chunked_simulation.py) bounds the loss more finely.
 */

#ifndef PTM_THERMAL_BATCH_CHECKPOINT_H
#define PTM_THERMAL_BATCH_CHECKPOINT_H

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <ostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "thermal_state_io.h"

namespace thermal {
namespace batchckpt {

/**
 * File layout, PTMB version 1. Fields are written one at a time in native
 * byte order (little-endian on x86-64 and arm64), with no padding.
 *
 *     uint32   magic             0x424D5450, the bytes 'PTMB' on disk
 *     uint32   version           1
 *     uint32   header_bytes      offset of the record table, 200 + 8 n_layers
 *     uint32   flags             sections present in the body (namespace part)
 *     uint64   run_identity      Identity::hash() of the identity fields
 *     uint32   n_records         batches in this file
 *     uint32   n_faces_total
 *     uint32   n_layers
 *     uint32   n_time_steps      length of one surface series
 *     uint32   n_depths          depth-map depths, 0 when that product is off
 *     uint32   batch_size        faces per batch
 *     float64  z[n_layers]       depth grid [m]
 *     float64  et_seconds        ephemeris time of the window's first output step [s]
 *     float64  output_cadence_s  [s]
 *     float64  refgrid_H         [m]
 *     int32    grid_m, grid_n, grid_b, reserved0
 *     float64  mesh_geomhash
 *     uint64   config_identity_hash
 *     uint64   depth_plan_hash
 *     int32    depth_win_start, depth_win_end
 *     char[32] body_name         NUL-padded
 *     char[48] engine_git_sha    NUL-padded
 *
 *     Record table: n_records entries of 16 bytes, in ascending batch_idx.
 *     uint32   batch_idx, batch_n, input_digest, reserved1
 *
 *     Body: records in table order. A section is present only if its flag is set.
 *     bit0 kSurfaceSeries  float64[batch_n * n_time_steps], index f * n_time_steps + t
 *     bit1 kFinalColumn    float32[batch_n * n_layers], index f * n_layers + l
 *     bit2 kDepthAccum     float64 sum, max and min, each [n_depths * batch_n],
 *                          index d * batch_n + f, then uint32 count[batch_n]
 *
 *     uint32   crc32             over every preceding byte of the file
 *
 * The CRC covers the whole file because a cloud-storage placeholder can have
 * the right length and a valid first block.
 */
constexpr std::uint32_t kMagic   = 0x424D5450u;  // the bytes 'PTMB' in little-endian order
constexpr std::uint32_t kVersion = 1u;

constexpr std::size_t kBodyNameBytes = state_io::kBodyNameBytes;  // 32
constexpr std::size_t kGitShaBytes   = state_io::kGitShaBytes;    // 48

/// Body sections, as bits of the flags field. A resume refuses a partial
/// whose section set differs from the run's, since a missing section would
/// restore that product as zeros.
///
/// A partial is not a thermal state. It has its own magic, so a PTMT reader
/// rejects it at the first four bytes, and it carries each banked face's
/// surface time series and depth-map accumulator as well as its final column.
/// state_io::flag::kBatchCompletionPartial stays reserved and refused. Nothing
/// here writes a PTMT file.
namespace part {
constexpr std::uint32_t kSurfaceSeries = 1u << 0;
constexpr std::uint32_t kFinalColumn   = 1u << 1;
constexpr std::uint32_t kDepthAccum    = 1u << 2;
}  // namespace part

/**
 * @brief Identity shared by every partial of one run.
 *
 * Partials whose Identity differs in any field belong to different
 * computations and are never combined. The engine build (engine_git_sha) is
 * part of the identity, so a partial is reused only by the same build.
 */
struct Identity {
    std::vector<double> z;                       // depth grid [m]
    double et_seconds       = std::numeric_limits<double>::quiet_NaN();  // ephemeris time of the first output step [s]
    double output_cadence_s = std::numeric_limits<double>::quiet_NaN();  // [s]
    double refgrid_H        = std::numeric_limits<double>::quiet_NaN();  // [m]
    int    grid_m = -1, grid_n = -1, grid_b = -1;
    double mesh_geomhash = std::numeric_limits<double>::quiet_NaN();
    std::uint64_t config_identity_hash = 0;      // thermal/state_identity.h
    std::string body_name;
    std::string engine_git_sha;

    std::uint32_t n_faces_total = 0;
    std::uint32_t n_layers      = 0;
    std::uint32_t n_time_steps  = 0;
    std::uint32_t n_depths      = 0;
    std::uint32_t batch_size    = 0;
    std::uint32_t sections      = 0;   // bits from namespace part

    // Identity of the depth product. Neither config_identity_hash nor
    // input_digest changes when the requested depths or the accumulation
    // window change, and n_depths alone does not distinguish two depth lists
    // of the same length. Without these fields a resume could combine
    // restored batches for one depth list with new batches for another.
    std::uint64_t depth_plan_hash = 0;   // 0 when no depth product is requested
    std::int32_t  depth_win_start = -1;  // accumulation window, in output steps
    std::int32_t  depth_win_end   = -1;

    /// 64-bit FNV-1a hash of the text form of every field above. NaN hashes by
    /// its printed form, so an unrecorded value hashes the same way every time.
    std::uint64_t hash() const {
        std::ostringstream os;
        os.precision(17);
        os << "z=";
        for (double v : z) os << v << ',';
        os << ";et=" << et_seconds
           << ";cad=" << output_cadence_s
           << ";H=" << refgrid_H
           << ";m=" << grid_m << ";n=" << grid_n << ";b=" << grid_b
           << ";geom=" << mesh_geomhash
           << ";cfg=" << config_identity_hash
           << ";body=" << body_name
           << ";sha=" << engine_git_sha
           << ";F=" << n_faces_total
           << ";L=" << n_layers
           << ";T=" << n_time_steps
           << ";D=" << n_depths
           << ";BS=" << batch_size
           << ";sec=" << sections
           << ";dplan=" << depth_plan_hash
           << ";dwin=" << depth_win_start << ',' << depth_win_end;
        const std::string s = os.str();
        std::uint64_t h = 1469598103934665603ull;
        for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
        return h;
    }

    /// Empty when the two agree, otherwise one line per differing field.
    /// `other` is the file's identity and `*this` is the run's.
    std::string describeMismatch(const Identity& other) const {
        std::ostringstream os;
        auto cmpD = [&](const char* name, double a, double b) {
            const bool both_nan = (a != a) && (b != b);
            if (!both_nan && !(a == b))
                os << "    " << name << ": file " << b << ", run " << a << "\n";
        };
        auto cmpU = [&](const char* name, unsigned long long a,
                        unsigned long long b) {
            if (a != b)
                os << "    " << name << ": file " << b << ", run " << a << "\n";
        };
        auto cmpS = [&](const char* name, const std::string& a,
                        const std::string& b) {
            if (a != b)
                os << "    " << name << ": file '" << b << "', run '" << a
                   << "'\n";
        };
        os.precision(17);
        if (z.size() != other.z.size()) {
            os << "    z[]: file has " << other.z.size() << " nodes, run has "
               << z.size() << "\n";
        } else {
            for (std::size_t i = 0; i < z.size(); ++i) {
                if (z[i] != other.z[i]) {
                    os << "    z[" << i << "]: file " << other.z[i] << ", run "
                       << z[i] << "  (the depth grid moved -- restoring onto it "
                       << "would reinterpret every column)\n";
                    break;
                }
            }
        }
        cmpD("et_seconds", et_seconds, other.et_seconds);
        cmpD("output_cadence_s", output_cadence_s, other.output_cadence_s);
        cmpD("refgrid_H", refgrid_H, other.refgrid_H);
        cmpU("grid_m", static_cast<unsigned long long>(grid_m),
             static_cast<unsigned long long>(other.grid_m));
        cmpU("grid_n", static_cast<unsigned long long>(grid_n),
             static_cast<unsigned long long>(other.grid_n));
        cmpU("grid_b", static_cast<unsigned long long>(grid_b),
             static_cast<unsigned long long>(other.grid_b));
        cmpD("mesh_geomhash", mesh_geomhash, other.mesh_geomhash);
        cmpU("config_identity_hash", config_identity_hash,
             other.config_identity_hash);
        cmpS("body_name", body_name, other.body_name);
        cmpS("engine_git_sha", engine_git_sha, other.engine_git_sha);
        cmpU("n_faces_total", n_faces_total, other.n_faces_total);
        cmpU("n_layers", n_layers, other.n_layers);
        cmpU("n_time_steps", n_time_steps, other.n_time_steps);
        cmpU("n_depths", n_depths, other.n_depths);
        cmpU("batch_size", batch_size, other.batch_size);
        cmpU("sections", sections, other.sections);
        if (depth_plan_hash != other.depth_plan_hash)
            os << "    depth_plan_hash: file " << other.depth_plan_hash
               << ", run " << depth_plan_hash
               << "  (the requested depths, or the grid nodes they resolved "
                  "onto, are not the same product)\n";
        cmpU("depth_win_start", static_cast<unsigned long long>(depth_win_start),
             static_cast<unsigned long long>(other.depth_win_start));
        cmpU("depth_win_end", static_cast<unsigned long long>(depth_win_end),
             static_cast<unsigned long long>(other.depth_win_end));
        return os.str();
    }
};

/// One completed batch, in memory. Unselected sections are empty.
struct Record {
    std::uint32_t batch_idx    = 0;
    std::uint32_t batch_n      = 0;  // faces in this batch, <= batch_size
    std::uint32_t input_digest = 0;  // inputDigest() of the batch's inputs

    std::vector<double>        surface;      // [K], batch_n * n_time_steps, index f * n_time_steps + t
    std::vector<float>         column;       // [K], batch_n * n_layers, index f * n_layers + l
    std::vector<double>        depth_sum;    // [K], n_depths * batch_n, index d * batch_n + f
    std::vector<double>        depth_max;    // [K], same layout
    std::vector<double>        depth_min;    // [K], same layout
    std::vector<std::uint32_t> depth_count;  // samples folded in, per face
};

/**
 * @brief CRC32 over the inputs one batch integrates.
 *
 * Folds, in order, the absorbed-flux rows, the seeded column and the interior
 * heat flow. Only the first batch_n entries of each row are folded. Entries
 * past batch_n belong to other faces or are SIMD padding lanes, which can hold
 * values left by the previous batch. Folding them would make two identical
 * runs disagree. The writer and the resume must call this with the same
 * arguments.
 *
 * Each record carries this digest as input_digest. A resume recomputes it from
 * its own inputs, and a record that disagrees is refused. The digest catches
 * any change that alters the absorbed flux, the seeded column or the interior
 * heat flow, such as a per-face map, which config_identity_hash does not cover
 * (state_identity.h).
 *
 * @param flux          Absorbed flux [W m^-2], read as flux[t * flux_stride + f]
 * @param flux_stride   n_faces_total in array mode (base offset applied), or batch_size in streamed mode
 * @param n_time_steps  Rows of flux
 * @param batch_n       Faces in the batch
 * @param seed_column   Initial column [K] in float64, read as seed_column[l * seed_stride + f].
 *                      This is the SIMD batch's own array, so the digest sees the values the solver integrates.
 * @param seed_stride   Distance between layers in seed_column
 * @param n_layers      Layers in the column
 * @param face_qb       Interior heat flow per face [W m^-2], or null
 * @return CRC32 (IEEE 802.3) of the folded bytes.
 */
inline std::uint32_t inputDigest(const double* flux,
                                 std::size_t flux_stride,
                                 std::size_t n_time_steps,
                                 std::size_t batch_n,
                                 const double* seed_column,
                                 std::size_t seed_stride,
                                 std::size_t n_layers,
                                 const double* face_qb) {   // may be null
    std::uint32_t crc = state_io::crc32Init();
    if (flux) {
        for (std::size_t t = 0; t < n_time_steps; ++t)
            crc = state_io::crc32Update(crc, flux + t * flux_stride,
                                        batch_n * sizeof(double));
    }
    if (seed_column) {
        for (std::size_t l = 0; l < n_layers; ++l)
            crc = state_io::crc32Update(crc, seed_column + l * seed_stride,
                                        batch_n * sizeof(double));
    }
    if (face_qb)
        crc = state_io::crc32Update(crc, face_qb, batch_n * sizeof(double));
    return state_io::crc32Final(crc);
}

/// Body bytes per face for the selected sections: 8 n_time_steps (surface
/// series), 4 n_layers (column) and 24 n_depths + 4 (depth sum, max, min and
/// count). File headers and record tables are not included.
inline std::uint64_t bytesPerFace(const Identity& id) {
    std::uint64_t b = 0;
    if (id.sections & part::kSurfaceSeries)
        b += static_cast<std::uint64_t>(id.n_time_steps) * 8u;
    if (id.sections & part::kFinalColumn)
        b += static_cast<std::uint64_t>(id.n_layers) * 4u;
    if (id.sections & part::kDepthAccum)
        b += static_cast<std::uint64_t>(id.n_depths) * 24u + 4u;
    return b;
}

/// Body bytes of the complete partial set for the run. This is also the
/// extra memory a resume holds while restoring.
inline std::uint64_t estimateBytes(const Identity& id) {
    return bytesPerFace(id) * static_cast<std::uint64_t>(id.n_faces_total);
}

/// Byte count in binary units, e.g. "1.50 MiB".
inline std::string humanBytes(std::uint64_t b) {
    const char* u[] = {"B", "kiB", "MiB", "GiB", "TiB"};
    double v = static_cast<double>(b);
    int i = 0;
    while (v >= 1024.0 && i < 4) { v /= 1024.0; ++i; }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.2f %s", v, u[i]);
    return buf;
}

namespace detail {

/// Append the file header (magic through engine_git_sha) to `b`.
inline void putIdentity(std::vector<unsigned char>& b, const Identity& id,
                        std::uint32_t n_records, std::uint32_t header_bytes) {
    using namespace state_io::detail;
    putU32(b, kMagic);
    putU32(b, kVersion);
    putU32(b, header_bytes);
    putU32(b, id.sections);
    putU64(b, id.hash());
    putU32(b, n_records);
    putU32(b, id.n_faces_total);
    putU32(b, id.n_layers);
    putU32(b, id.n_time_steps);
    putU32(b, id.n_depths);
    putU32(b, id.batch_size);
    for (double v : id.z) putF64(b, v);
    putF64(b, id.et_seconds);
    putF64(b, id.output_cadence_s);
    putF64(b, id.refgrid_H);
    putI32(b, id.grid_m);
    putI32(b, id.grid_n);
    putI32(b, id.grid_b);
    putI32(b, 0);
    putF64(b, id.mesh_geomhash);
    putU64(b, id.config_identity_hash);
    putU64(b, id.depth_plan_hash);
    putI32(b, id.depth_win_start);
    putI32(b, id.depth_win_end);
    putStr(b, id.body_name, kBodyNameBytes);
    putStr(b, id.engine_git_sha, kGitShaBytes);
}

/// Bytes from magic through engine_git_sha, the offset of the record table:
/// 200 + 8 n_layers. serialize() and read() both check the header against it.
inline std::uint32_t headerBytes(std::size_t n_layers) {
    return static_cast<std::uint32_t>(
        4 * 4                       // magic, version, header_bytes, flags
        + 8                         // run_identity
        + 4 * 6                     // n_records..batch_size
        + n_layers * 8              // z[]
        + 8 * 3                     // et, cadence, refgrid_H
        + 4 * 4                     // grid_m/n/b/reserved
        + 8                         // mesh_geomhash
        + 8                         // config_identity_hash
        + 8                         // depth_plan_hash
        + 4 + 4                     // depth_win_start, depth_win_end
        + kBodyNameBytes + kGitShaBytes);
}

}  // namespace detail

/**
 * @brief Serialize a complete partial file into memory, CRC last.
 *
 * Every selected section of every record must have the shape the identity
 * gives, and every unselected section must be empty.
 *
 * @param id    Run identity
 * @param recs  Records, written in the given order
 * @param out   File bytes
 * @param err   Reason for a false return
 * @return False if z, a batch_n or a section size disagrees with the identity.
 */
inline bool serialize(const Identity& id, const std::vector<Record>& recs,
                      std::vector<unsigned char>& out, std::string& err) {
    err.clear();
    out.clear();
    if (id.z.size() != id.n_layers) {
        err = "identity carries " + std::to_string(id.z.size()) +
              " depth nodes but claims n_layers=" + std::to_string(id.n_layers);
        return false;
    }
    for (const Record& r : recs) {
        const std::size_t bn = r.batch_n;
        if (bn == 0 || bn > id.batch_size) {
            err = "record for batch " + std::to_string(r.batch_idx) +
                  " claims batch_n=" + std::to_string(bn) +
                  ", which is not in [1," + std::to_string(id.batch_size) + "]";
            return false;
        }
        auto need = [&](const char* what, std::size_t have, std::size_t want) {
            if (have == want) return true;
            err = std::string("record for batch ") +
                  std::to_string(r.batch_idx) + " section " + what + " holds " +
                  std::to_string(have) + " values, shape needs " +
                  std::to_string(want);
            return false;
        };
        // An unselected section must be empty. Otherwise its data would be
        // dropped at the write and restored as zeros, and the file's length and
        // CRC would still agree.
        if (id.sections & part::kSurfaceSeries) {
            if (!need("surface", r.surface.size(), bn * id.n_time_steps))
                return false;
        } else if (!need("surface (not selected, must be empty)",
                         r.surface.size(), 0)) {
            return false;
        }
        if (id.sections & part::kFinalColumn) {
            if (!need("column", r.column.size(), bn * id.n_layers))
                return false;
        } else if (!need("column (not selected, must be empty)",
                         r.column.size(), 0)) {
            return false;
        }
        if (id.sections & part::kDepthAccum) {
            if (!need("depth_sum", r.depth_sum.size(), bn * id.n_depths) ||
                !need("depth_max", r.depth_max.size(), bn * id.n_depths) ||
                !need("depth_min", r.depth_min.size(), bn * id.n_depths) ||
                !need("depth_count", r.depth_count.size(), bn))
                return false;
        } else if (!need("depth_sum (not selected, must be empty)",
                         r.depth_sum.size(), 0) ||
                   !need("depth_max (not selected, must be empty)",
                         r.depth_max.size(), 0) ||
                   !need("depth_min (not selected, must be empty)",
                         r.depth_min.size(), 0) ||
                   !need("depth_count (not selected, must be empty)",
                         r.depth_count.size(), 0)) {
            return false;
        }
    }

    const std::uint32_t hb = detail::headerBytes(id.n_layers);
    detail::putIdentity(out, id, static_cast<std::uint32_t>(recs.size()), hb);
    if (out.size() != hb) {
        err = "internal: header serialized to " + std::to_string(out.size()) +
              " bytes, headerBytes() says " + std::to_string(hb);
        return false;
    }
    for (const Record& r : recs) {
        state_io::detail::putU32(out, r.batch_idx);
        state_io::detail::putU32(out, r.batch_n);
        state_io::detail::putU32(out, r.input_digest);
        state_io::detail::putU32(out, 0u);
    }
    auto blob = [&](const void* p, std::size_t n) {
        const unsigned char* c = static_cast<const unsigned char*>(p);
        out.insert(out.end(), c, c + n);
    };
    for (const Record& r : recs) {
        if (id.sections & part::kSurfaceSeries)
            blob(r.surface.data(), r.surface.size() * sizeof(double));
        if (id.sections & part::kFinalColumn)
            blob(r.column.data(), r.column.size() * sizeof(float));
        if (id.sections & part::kDepthAccum) {
            blob(r.depth_sum.data(), r.depth_sum.size() * sizeof(double));
            blob(r.depth_max.data(), r.depth_max.size() * sizeof(double));
            blob(r.depth_min.data(), r.depth_min.size() * sizeof(double));
            blob(r.depth_count.data(),
                 r.depth_count.size() * sizeof(std::uint32_t));
        }
    }
    const std::uint32_t crc =
        state_io::crc32Final(state_io::crc32Update(state_io::crc32Init(),
                                                   out.data(), out.size()));
    state_io::detail::putU32(out, crc);
    return true;
}

/**
 * @brief Write a partial file atomically.
 *
 * The file is written to `<path>.tmp-<pid>` in the same directory, fsync'd and
 * renamed onto `path`, as in state_io::write(). A writer killed part way
 * leaves either the previous file or no file at `path`, never a truncated one.
 *
 * @param path  Destination file
 * @param id    Run identity
 * @param recs  Records, in table order
 * @param err   Reason for a false return
 * @return False with `err` set on any failure. The temporary file is removed.
 */
inline bool write(const std::string& path, const Identity& id,
                  const std::vector<Record>& recs, std::string& err) {
    std::vector<unsigned char> buf;
    if (!serialize(id, recs, buf, err)) return false;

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
        err = "cannot create a temporary file beside '" + path + "'";
        return false;
    }
    auto fail = [&](const std::string& what) -> bool {
        err = what + " (writing '" + path + "' via '" + tmp + "')";
        if (fd >= 0) ::close(fd);
        ::unlink(tmp.c_str());
        return false;
    };
    std::string w_err;
    if (!state_io::detail::writeAll(fd, buf.data(), buf.size(), w_err))
        return fail(w_err);
    while (::fsync(fd) != 0) {
        if (errno == EINTR) continue;
        return fail(std::string("fsync failed: ") + std::strerror(errno));
    }
    if (::close(fd) != 0) {
        const std::string why = std::strerror(errno);
        fd = -1;
        return fail("close failed: " + why);
    }
    fd = -1;
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        const std::string why = std::strerror(errno);
        ::unlink(tmp.c_str());
        err = "cannot rename '" + tmp + "' onto '" + path + "': " + why;
        return false;
    }
    return true;
}

/**
 * @brief Read and verify a partial file.
 *
 * Checks, in order: magic, version, header_bytes against n_layers, the
 * run_identity hash against the identity fields, the record table size
 * against the file size, each batch_n against batch_size, the total length,
 * and the CRC. Any failure rejects the whole file. On a false return `id` and
 * `recs` may be partly filled and must not be used.
 *
 * @param path  File to read
 * @param id    Identity read from the file
 * @param recs  Records read from the file
 * @param err   Reason for a false return
 * @return False if any check fails.
 */
inline bool read(const std::string& path, Identity& id,
                 std::vector<Record>& recs, std::string& err) {
    err.clear();
    recs.clear();
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open '" + path + "'"; return false; }
    std::vector<unsigned char> buf((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
    if (buf.size() < 4 + detail::headerBytes(0)) {
        err = "'" + path + "' is " + std::to_string(buf.size()) +
              " bytes, too short to be a PTMB partial";
        return false;
    }
    state_io::detail::Cursor c{buf.data(), buf.size(), 0, true};
    std::uint32_t magic = 0, version = 0, header_bytes = 0, sections = 0;
    std::uint64_t run_identity = 0;
    std::uint32_t n_records = 0;
    c.take(&magic, 4);
    if (!c.ok || magic != kMagic) {
        char got[32];
        std::snprintf(got, sizeof(got), "0x%08X", magic);
        err = "'" + path + "' is not a PTMB batch partial (magic " + got +
              ", expected 0x424D5450). A thermal STATE checkpoint is PTMT and "
              "is a different format on purpose.";
        return false;
    }
    c.take(&version, 4);
    c.take(&header_bytes, 4);
    c.take(&sections, 4);
    c.take(&run_identity, 8);
    c.take(&n_records, 4);
    if (!c.ok) { err = "'" + path + "': truncated header"; return false; }
    if (version != kVersion) {
        err = "'" + path + "' is PTMB version " + std::to_string(version) +
              "; this engine reads version " + std::to_string(kVersion) +
              " only. Refusing rather than guessing at a layout.";
        return false;
    }
    id = Identity{};
    id.sections = sections;
    c.take(&id.n_faces_total, 4);
    c.take(&id.n_layers, 4);
    c.take(&id.n_time_steps, 4);
    c.take(&id.n_depths, 4);
    c.take(&id.batch_size, 4);
    if (!c.ok) { err = "'" + path + "': truncated shape block"; return false; }
    if (header_bytes != detail::headerBytes(id.n_layers)) {
        err = "'" + path + "': header_bytes=" + std::to_string(header_bytes) +
              " disagrees with the " + std::to_string(id.n_layers) +
              "-layer layout (" +
              std::to_string(detail::headerBytes(id.n_layers)) + ")";
        return false;
    }
    id.z.resize(id.n_layers);
    for (std::uint32_t i = 0; i < id.n_layers; ++i) c.take(&id.z[i], 8);
    c.take(&id.et_seconds, 8);
    c.take(&id.output_cadence_s, 8);
    c.take(&id.refgrid_H, 8);
    std::int32_t reserved0 = 0;
    c.take(&id.grid_m, 4);
    c.take(&id.grid_n, 4);
    c.take(&id.grid_b, 4);
    c.take(&reserved0, 4);
    c.take(&id.mesh_geomhash, 8);
    c.take(&id.config_identity_hash, 8);
    c.take(&id.depth_plan_hash, 8);
    c.take(&id.depth_win_start, 4);
    c.take(&id.depth_win_end, 4);
    char body[kBodyNameBytes + 1] = {0};
    char sha[kGitShaBytes + 1]    = {0};
    c.take(body, kBodyNameBytes);
    c.take(sha, kGitShaBytes);
    if (!c.ok) { err = "'" + path + "': truncated identity block"; return false; }
    id.body_name      = body;
    id.engine_git_sha = sha;

    if (id.hash() != run_identity) {
        err = "'" + path + "': the recorded run-identity fold does not match "
              "the identity fields in the same file. The file is internally "
              "inconsistent -- refusing.";
        return false;
    }

    // Bound n_records by the file size before allocating. n_records is not in
    // the identity hash, and the CRC is checked only after the body is parsed,
    // so a corrupt count would otherwise allocate up to 2^32 records.
    const std::uint64_t need_table =
        static_cast<std::uint64_t>(header_bytes) +
        static_cast<std::uint64_t>(n_records) * 16ull + 4ull;
    if (need_table > buf.size()) {
        err = "'" + path + "': the record table claims " +
              std::to_string(n_records) + " batches, which needs " +
              std::to_string(need_table) + " bytes before any payload, but the "
              "file is only " + std::to_string(buf.size()) +
              ". Refusing rather than allocating for a corrupt count.";
        return false;
    }
    recs.resize(n_records);
    for (std::uint32_t i = 0; i < n_records; ++i) {
        std::uint32_t reserved1 = 0;
        c.take(&recs[i].batch_idx, 4);
        c.take(&recs[i].batch_n, 4);
        c.take(&recs[i].input_digest, 4);
        c.take(&reserved1, 4);
    }
    if (!c.ok) { err = "'" + path + "': truncated record table"; return false; }

    for (std::uint32_t i = 0; i < n_records; ++i) {
        Record& r = recs[i];
        if (r.batch_n == 0 || r.batch_n > id.batch_size) {
            err = "'" + path + "': record " + std::to_string(i) +
                  " claims batch_n=" + std::to_string(r.batch_n) +
                  ", outside [1," + std::to_string(id.batch_size) + "]";
            return false;
        }
        if (id.sections & part::kSurfaceSeries) {
            r.surface.resize(static_cast<std::size_t>(r.batch_n) *
                             id.n_time_steps);
            c.take(r.surface.data(), r.surface.size() * sizeof(double));
        }
        if (id.sections & part::kFinalColumn) {
            r.column.resize(static_cast<std::size_t>(r.batch_n) * id.n_layers);
            c.take(r.column.data(), r.column.size() * sizeof(float));
        }
        if (id.sections & part::kDepthAccum) {
            const std::size_t nd =
                static_cast<std::size_t>(r.batch_n) * id.n_depths;
            r.depth_sum.resize(nd);
            r.depth_max.resize(nd);
            r.depth_min.resize(nd);
            r.depth_count.resize(r.batch_n);
            c.take(r.depth_sum.data(), nd * sizeof(double));
            c.take(r.depth_max.data(), nd * sizeof(double));
            c.take(r.depth_min.data(), nd * sizeof(double));
            c.take(r.depth_count.data(), r.batch_n * sizeof(std::uint32_t));
        }
    }
    if (!c.ok) { err = "'" + path + "': truncated body"; return false; }

    std::uint32_t crc_stored = 0;
    if (c.off + 4 != buf.size()) {
        err = "'" + path + "': " + std::to_string(buf.size()) +
              " bytes on disk, the layout accounts for " +
              std::to_string(c.off + 4) +
              ". A partial of the wrong LENGTH is refused, not truncated to fit.";
        return false;
    }
    c.take(&crc_stored, 4);
    const std::uint32_t crc_calc = state_io::crc32Final(
        state_io::crc32Update(state_io::crc32Init(), buf.data(),
                              buf.size() - 4));
    if (crc_calc != crc_stored) {
        char a[32], b[32];
        std::snprintf(a, sizeof(a), "0x%08X", crc_calc);
        std::snprintf(b, sizeof(b), "0x%08X", crc_stored);
        err = "'" + path + "': CRC32 " + std::string(a) + " does not match the "
              "recorded " + b + ". The file is corrupt, truncated, or a "
              "cloud-storage placeholder.";
        return false;
    }
    return true;
}

/**
 * @brief Batches and faces covered by the records that passed read().
 *
 * Completeness is the count of covered faces compared with n_faces_total,
 * computed from validated records and never taken from the manifest.
 */
struct Coverage {
    std::map<std::uint32_t, std::uint32_t> batch_to_digest;  // batch_idx -> input_digest
    std::map<std::uint32_t, std::string>   batch_to_file;
    std::uint64_t faces_covered = 0;
    std::vector<std::string> duplicates;   // batches claimed by two files

    /// True if a validated record covers batch_idx.
    bool has(std::uint32_t batch_idx) const {
        return batch_to_digest.find(batch_idx) != batch_to_digest.end();
    }
    /// Add one file's records. The first claim on a batch counts. A later
    /// claim is listed in `duplicates`, marked when its digest differs.
    /// Session::open() refuses a differing digest and tolerates a matching one
    /// (a flush repeated across a crash).
    void add(const std::string& file, const Identity& id,
             const std::vector<Record>& recs) {
        for (const Record& r : recs) {
            auto it = batch_to_digest.find(r.batch_idx);
            if (it != batch_to_digest.end()) {
                std::ostringstream os;
                os << "batch " << r.batch_idx << " appears in '"
                   << batch_to_file[r.batch_idx] << "' and in '" << file << "'"
                   << (it->second == r.input_digest
                           ? " with the same input digest"
                           : " WITH DIFFERENT INPUT DIGESTS");
                duplicates.push_back(os.str());
                continue;
            }
            batch_to_digest[r.batch_idx] = r.input_digest;
            batch_to_file[r.batch_idx]   = file;
            faces_covered += r.batch_n;
        }
        (void)id;
    }
    /// True when the covered face count equals n_faces_total.
    bool complete(std::uint64_t n_faces_total) const {
        return faces_covered == n_faces_total;
    }
};

/**
 * @brief Run-time side of batch checkpointing: scan, validate, skip, stage, flush.
 *
 * The session knows files, records and coverage only, with no mesh, solver or
 * OpenCL, so the restart protocol can be tested without a run.
 *
 * manifest.json in the partial directory is an index. Completeness is taken
 * from the partials that validate. A manifest that names a file that is
 * missing, corrupt or from another run makes open() fail. A manifest that
 * lists fewer files than validate is the normal result of a crash between a
 * flush and the manifest rewrite, and is reported.
 */
class Session {
  public:
    /// True once open() has been called, whether or not it succeeded.
    bool enabled() const { return enabled_; }
    /// Partial directory given to open().
    const std::string& dir() const { return dir_; }
    /// Faces covered by validated records, restored by open() or flushed since.
    std::uint64_t restoredFaces() const { return cov_.faces_covered; }
    /// Batches covered by validated records, restored by open() or flushed since.
    std::size_t restoredBatches() const { return cov_.batch_to_digest.size(); }
    /// Partial files known to the session, restored by open() or flushed since.
    std::size_t filesWritten() const { return files_.size(); }

    /**
     * @brief Open the partial directory for run `id` and load what it holds.
     *
     * Creates the directory if needed, reads and validates every `*.ptmb`
     * file, compares each file's identity with `id`, and cross-checks the
     * manifest. Afterward banked() and takeRecord() answer for the restored
     * batches.
     *
     * @param dir        Partial directory
     * @param id         Identity of the live run
     * @param max_gib    Ceiling on estimateBytes(id) [GiB], or <= 0 for none
     * @param flush_mib  Staged bytes per flush [MiB], or 0 to derive it
     * @param log        Progress and resume messages
     * @param err        Reason for a false return
     * @return False if the projected size exceeds max_gib, the directory
     *         cannot be created or listed, any file fails to validate or
     *         belongs to another run, the manifest names a file that did not
     *         validate, or two files hold different digests for one batch.
     */
    bool open(const std::string& dir, const Identity& id, double max_gib,
              double flush_mib, std::ostream& log, std::string& err) {
        err.clear();
        dir_ = dir;
        id_  = id;
        enabled_ = true;

        const std::uint64_t projected = estimateBytes(id);
        // The derived flush size is 1/16 of the projected set, clamped to
        // 1-64 MiB. A crash loses the staged records, at most about one flush,
        // plus the batches in flight. For a projected set between 16 MiB and
        // 1 GiB that is about 1/16 of the run. Below 16 MiB the 1 MiB floor makes
        // it a larger fraction. A fixed size larger than a small run's whole set
        // would write nothing until the end.
        if (flush_mib > 0.0) {
            flush_bytes_ = static_cast<std::uint64_t>(flush_mib * 1024.0 *
                                                      1024.0);
            if (flush_bytes_ == 0) flush_bytes_ = 1;
        } else {
            const std::uint64_t derived = projected / 16u;
            const std::uint64_t lo = 1ull * 1024 * 1024;
            const std::uint64_t hi = 64ull * 1024 * 1024;
            flush_bytes_ = derived < lo ? lo : (derived > hi ? hi : derived);
        }
        const std::uint64_t faces_per_flush =
            bytesPerFace(id) ? (flush_bytes_ / bytesPerFace(id)) : 0;

        log << "[batch-ckpt] ENABLED. Partials: " << dir_ << "\n"
            << "[batch-ckpt] projected partial-set size: "
            << humanBytes(projected) << " (" << bytesPerFace(id)
            << " B/face x " << id.n_faces_total << " faces)\n"
            << "[batch-ckpt] a RESUME holds the restored payload in memory "
               "until the solver consumes it, so that same\n"
               "             figure is also the peak extra RSS of a resume -- "
               "on top of surface_temps, not instead of it.\n"
            << "[batch-ckpt] flush every " << humanBytes(flush_bytes_)
            << " (~" << faces_per_flush << " faces), so an abrupt kill costs "
               "at most that much\n"
            << "             completed work plus whatever was in flight.\n"
            << "[batch-ckpt] granularity is ONE FACE BATCH (" << id.batch_size
            << " faces). A run that dies INSIDE a batch loses that batch's\n"
            << "             whole time integration -- for finer bounding use "
               "the runner's chunk split.\n";
        if (max_gib > 0.0) {
            const double gib = static_cast<double>(projected) /
                               (1024.0 * 1024.0 * 1024.0);
            if (gib > max_gib) {
                std::ostringstream os;
                os.precision(3);
                os << "thermal.batch_checkpoint would write " << std::fixed
                   << gib << " GiB of partials (" << humanBytes(projected)
                   << "), over the thermal.batch_checkpoint_max_gib ceiling of "
                   << max_gib << " GiB. That figure bounds BOTH the disk the "
                      "partials occupy AND the peak memory a resume holds "
                      "while restoring them. Refusing rather than filling "
                      "either quietly. Raise the ceiling deliberately, or "
                      "leave blast-radius bounding to the runner's chunk "
                      "split.";
                err = os.str();
                return false;
            }
        }

        if (!ensureDir(dir_, err)) return false;

        std::vector<std::string> found;
        if (!listPartials(dir_, found, err)) return false;
        std::sort(found.begin(), found.end());

        std::set<std::string> validated;
        for (const std::string& name : found) {
            const std::string path = dir_ + "/" + name;
            Identity fid;
            std::vector<Record> recs;
            std::string rerr;
            if (!read(path, fid, recs, rerr)) {
                err = "REFUSING to resume: " + rerr +
                      "\n  A partial that cannot be fully verified would "
                      "restore un-solved or wrong faces into a finished "
                      "product, which nothing downstream can detect. Delete "
                      "the partial directory to start the window over.";
                return false;
            }
            const std::string mm = id_.describeMismatch(fid);
            if (!mm.empty()) {
                err = "REFUSING to resume: '" + path +
                      "' was written by a DIFFERENT computation:\n" + mm +
                      "  A partial is only reusable by a run with the same "
                      "mesh, grid, epoch, window and physics.";
                return false;
            }
            gen_ = std::max(gen_, generationOf(name));
            cov_.add(name, fid, recs);
            for (Record& r : recs)
                loaded_[r.batch_idx] = std::move(r);
            validated.insert(name);
        }
        ++gen_;

        // Every file the manifest names must have validated. Validated files
        // missing from the manifest are allowed and reported.
        std::vector<std::string> claimed;
        if (readManifestFiles(manifestPath(), claimed)) {
            for (const std::string& c : claimed) {
                if (validated.find(c) == validated.end()) {
                    err = "REFUSING to resume: the completeness manifest '" +
                          manifestPath() + "' names '" + c +
                          "', which is not present or did not validate. The "
                          "manifest is an INDEX; when it disagrees with the "
                          "partials on disk, the partials are the truth and "
                          "the disagreement is the failure.";
                    return false;
                }
            }
            if (claimed.size() < validated.size()) {
                log << "[batch-ckpt] the manifest lists " << claimed.size()
                    << " partial(s) but " << validated.size()
                    << " validated on disk -- the extra file(s) are a crash "
                       "tail (a flush landed, the manifest rewrite did not). "
                       "Using them.\n";
            }
        } else if (!found.empty()) {
            log << "[batch-ckpt] no readable manifest beside " << found.size()
                << " validated partial(s); rebuilding it from the files.\n";
        }

        for (const std::string& d : cov_.duplicates)
            log << "[batch-ckpt] duplicate: " << d << "\n";
        for (const std::string& d : cov_.duplicates) {
            if (d.find("DIFFERENT INPUT DIGESTS") != std::string::npos) {
                err = "REFUSING to resume: " + d +
                      ". Two different integrations of one face batch cannot "
                      "both be right, and nothing here can say which is.";
                return false;
            }
        }

        if (!found.empty()) {
            log << "[batch-ckpt] RESUMING: " << cov_.batch_to_digest.size()
                << " batch(es) / " << cov_.faces_covered << " face(s) of "
                << id.n_faces_total << " restored from "
                << validated.size() << " partial(s); the rest will be "
                   "integrated.\n";
        } else {
            // A mistyped directory also lands here, so the cold start is logged.
            log << "[batch-ckpt] COLD START: no partials found at " << dir_
                << " -- integrating every batch. If you expected to resume, "
                   "this is the\n"
                   "             wrong directory.\n";
        }
        for (const std::string& n : validated) files_.push_back(n);
        return true;
    }

    /**
     * @brief True if the batch is covered, with its recorded input digest.
     *
     * @param batch_idx   Batch index
     * @param digest_out  Receives the recorded input digest, or null
     * @return True if the batch is covered.
     * @note The caller must compare `*digest_out` with the digest of its own
     *       inputs before using the payload. Solver threads call this while
     *       flush() inserts into the same maps, so it takes the lock.
     */
    bool banked(std::uint32_t batch_idx, std::uint32_t* digest_out) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = cov_.batch_to_digest.find(batch_idx);
        if (it == cov_.batch_to_digest.end()) return false;
        if (digest_out) *digest_out = it->second;
        return true;
    }

    /// Partial file holding the batch, or an empty string. Thread-safe.
    std::string fileFor(std::uint32_t batch_idx) const {
        std::lock_guard<std::mutex> lk(mu_);
        static const std::string none;
        auto it = cov_.batch_to_file.find(batch_idx);
        return (it == cov_.batch_to_file.end()) ? none : it->second;
    }

    /// Move a restored record out of the session, so a resume does not hold
    /// two copies. Thread-safe. False if the batch was not restored or was
    /// already taken.
    bool takeRecord(std::uint32_t batch_idx, Record& out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = loaded_.find(batch_idx);
        if (it == loaded_.end()) return false;
        out = std::move(it->second);
        loaded_.erase(it);
        return true;
    }

    /// Bank a completed batch. Thread-safe. When the staged bytes reach the
    /// flush size, the staged records are written as one partial file, outside
    /// the lock so solver threads do not wait on I/O.
    bool stage(Record&& rec, std::string& err) {
        std::vector<Record> to_write;
        {
            std::lock_guard<std::mutex> lk(mu_);
            staged_bytes_ += recordBytes(rec);
            staged_.push_back(std::move(rec));
            if (staged_bytes_ < flush_bytes_) return true;
            to_write.swap(staged_);
            staged_bytes_ = 0;
        }
        return flush(to_write, err);
    }

    /// Flush what is staged and check that the covered face count, from
    /// restored and newly written batches, equals n_faces_total. The check runs
    /// on uninterrupted runs too. False with `err` set if coverage is incomplete.
    bool finish(std::ostream& log, std::string& err) {
        std::vector<Record> to_write;
        {
            std::lock_guard<std::mutex> lk(mu_);
            to_write.swap(staged_);
            staged_bytes_ = 0;
        }
        if (!to_write.empty() && !flush(to_write, err)) return false;
        if (!cov_.complete(id_.n_faces_total)) {
            std::ostringstream os;
            os << "batch-checkpoint coverage is INCOMPLETE at the end of the "
                  "solve: " << cov_.faces_covered << " of "
               << id_.n_faces_total << " faces are accounted for across "
               << cov_.batch_to_digest.size() << " batch(es). Every face must "
                  "be covered exactly once or the partial set cannot be "
                  "trusted to reconstruct the run.";
            err = os.str();
            return false;
        }
        log << "[batch-ckpt] complete: " << cov_.batch_to_digest.size()
            << " batch(es), " << cov_.faces_covered << "/"
            << id_.n_faces_total << " faces, " << files_.size()
            << " partial file(s) in " << dir_ << "\n";
        return true;
    }

    // Restored batches need no call here. open() already added them to the
    // coverage.

    /// Override the flush size [bytes].
    void setFlushBytes(std::uint64_t b) { flush_bytes_ = b; }

  private:
    // Payload bytes of one record plus its 16-byte table entry
    static std::uint64_t recordBytes(const Record& r) {
        return r.surface.size() * 8 + r.column.size() * 4 +
               (r.depth_sum.size() + r.depth_max.size() + r.depth_min.size()) *
                   8 +
               r.depth_count.size() * 4 + 16;
    }

    std::string manifestPath() const { return dir_ + "/manifest.json"; }

    // Write `recs` as the next file of this generation, part_gGGGG_sSSSSSS.ptmb,
    // add it to the coverage, and rewrite the manifest. The generation is one
    // more than the highest found by open(), so a resumed run never reuses a name.
    bool flush(std::vector<Record>& recs, std::string& err) {
        std::sort(recs.begin(), recs.end(),
                  [](const Record& a, const Record& b) {
                      return a.batch_idx < b.batch_idx;
                  });
        char name[64];
        const unsigned seq = seq_.fetch_add(1u);
        std::snprintf(name, sizeof(name), "part_g%04u_s%06u.ptmb", gen_, seq);
        const std::string path = dir_ + "/" + name;
        if (!write(path, id_, recs, err)) return false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cov_.add(name, id_, recs);
            files_.push_back(name);
        }
        std::string merr;
        if (!writeManifest(merr)) {
            // The partial is on disk and stays there. The error reports that
            // only the manifest is stale.
            err = "the partial '" + path +
                  "' was written but the manifest could not be refreshed: " +
                  merr;
            return false;
        }
        return true;
    }

    // Rewrite manifest.json atomically from a snapshot of the coverage.
    bool writeManifest(std::string& err) {
        std::ostringstream os;
        std::vector<std::string> snapshot;
        std::uint64_t faces = 0;
        std::size_t batches = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            snapshot = files_;
            faces = cov_.faces_covered;
            batches = cov_.batch_to_digest.size();
        }
        os << "{\n  \"schema\": \"ptm3d-batch-partial-manifest/1\",\n";
        os << "  \"note\": \"An INDEX, not the authority. Completeness is "
              "recomputed from the partials themselves on every resume; a "
              "manifest that names a file which does not validate REFUSES the "
              "resume, and a manifest that is merely behind the scan is a "
              "crash tail.\",\n";
        os << "  \"n_faces_total\": " << id_.n_faces_total << ",\n";
        os << "  \"batch_size\": " << id_.batch_size << ",\n";
        os << "  \"n_layers\": " << id_.n_layers << ",\n";
        os << "  \"n_time_steps\": " << id_.n_time_steps << ",\n";
        os << "  \"n_depths\": " << id_.n_depths << ",\n";
        os << "  \"sections\": " << id_.sections << ",\n";
        os << "  \"run_identity\": " << id_.hash() << ",\n";
        os << "  \"batches_banked\": " << batches << ",\n";
        os << "  \"faces_banked\": " << faces << ",\n";
        os << "  \"complete\": "
           << ((faces == id_.n_faces_total) ? "true" : "false") << ",\n";
        os << "  \"files\": [";
        for (std::size_t i = 0; i < snapshot.size(); ++i)
            os << (i ? ", " : "") << "\"" << snapshot[i] << "\"";
        os << "]\n}\n";
        const std::string body = os.str();

        const std::string path = manifestPath();
        // flush() runs outside the lock, so two manifest rewrites can overlap.
        // Each takes its own temporary name (pid and call number) and opens it
        // with O_EXCL, so neither can truncate the other's file before the rename.
        std::string tmp;
        int fd = -1;
        const unsigned tag = manifest_seq_.fetch_add(1u);
        for (int attempt = 0; attempt < 1024; ++attempt) {
            tmp = path + ".tmp-" +
                  std::to_string(static_cast<long>(::getpid())) + "-" +
                  std::to_string(tag);
            if (attempt > 0) tmp += "-" + std::to_string(attempt);
            fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0666);
            if (fd >= 0) break;
            if (errno != EEXIST) break;
        }
        if (fd < 0) {
            err = std::string("cannot create '") + tmp + "': " +
                  std::strerror(errno);
            return false;
        }
        std::string werr;
        if (!state_io::detail::writeAll(fd, body.data(), body.size(), werr)) {
            ::close(fd);
            ::unlink(tmp.c_str());
            err = werr;
            return false;
        }
        while (::fsync(fd) != 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlink(tmp.c_str());
            err = std::string("fsync failed: ") + std::strerror(errno);
            return false;
        }
        ::close(fd);
        if (::rename(tmp.c_str(), path.c_str()) != 0) {
            err = std::string("cannot rename onto '") + path + "': " +
                  std::strerror(errno);
            ::unlink(tmp.c_str());
            return false;
        }
        return true;
    }

    // File names in the manifest's "files" array. A plain scan for the array,
    // which keeps a JSON library out of the thermal library. False if the
    // manifest is missing or has no "files" array.
    static bool readManifestFiles(const std::string& path,
                                  std::vector<std::string>& out) {
        out.clear();
        std::ifstream in(path);
        if (!in) return false;
        std::string all((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
        const std::size_t k = all.find("\"files\"");
        if (k == std::string::npos) return false;
        const std::size_t lb = all.find('[', k);
        const std::size_t rb = all.find(']', lb == std::string::npos ? k : lb);
        if (lb == std::string::npos || rb == std::string::npos) return false;
        std::size_t i = lb + 1;
        while (i < rb) {
            const std::size_t q1 = all.find('"', i);
            if (q1 == std::string::npos || q1 > rb) break;
            const std::size_t q2 = all.find('"', q1 + 1);
            if (q2 == std::string::npos || q2 > rb) break;
            out.push_back(all.substr(q1 + 1, q2 - q1 - 1));
            i = q2 + 1;
        }
        return true;
    }

    // Generation number GGGG of a file named part_gGGGG_sSSSSSS.ptmb, or 0
    static unsigned generationOf(const std::string& name) {
        const std::size_t k = name.find("_g");
        if (k == std::string::npos) return 0u;
        return static_cast<unsigned>(std::strtoul(name.c_str() + k + 2,
                                                  nullptr, 10));
    }

    // Create the directory and any missing parents. EEXIST counts as success.
    static bool ensureDir(const std::string& d, std::string& err) {
        std::string acc;
        for (std::size_t i = 0; i <= d.size(); ++i) {
            if (i == d.size() || d[i] == '/') {
                if (!acc.empty() && ::mkdir(acc.c_str(), 0777) != 0 &&
                    errno != EEXIST) {
                    err = "cannot create the partial directory '" + acc +
                          "': " + std::strerror(errno);
                    return false;
                }
            }
            if (i < d.size()) acc += d[i];
        }
        return true;
    }

    // Names of the *.ptmb files in the directory
    static bool listPartials(const std::string& d,
                             std::vector<std::string>& out, std::string& err) {
        out.clear();
        DIR* dp = ::opendir(d.c_str());
        if (!dp) {
            err = "cannot read the partial directory '" + d +
                  "': " + std::strerror(errno);
            return false;
        }
        while (struct dirent* e = ::readdir(dp)) {
            const std::string n = e->d_name;
            if (n.size() > 5 && n.compare(n.size() - 5, 5, ".ptmb") == 0)
                out.push_back(n);
        }
        ::closedir(dp);
        return true;
    }

    bool enabled_ = false;
    std::string dir_;
    Identity id_;
    Coverage cov_;
    std::map<std::uint32_t, Record> loaded_;
    std::vector<std::string> files_;
    std::vector<Record> staged_;
    std::uint64_t staged_bytes_ = 0;
    std::uint64_t flush_bytes_ = 64ull * 1024 * 1024;
    unsigned gen_ = 0;
    std::atomic<unsigned> seq_{0};
    std::atomic<unsigned> manifest_seq_{0};
    mutable std::mutex mu_;
};

}  // namespace batchckpt
}  // namespace thermal

#endif  // PTM_THERMAL_BATCH_CHECKPOINT_H
