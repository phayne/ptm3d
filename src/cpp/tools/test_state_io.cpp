/**
 * @file test_state_io.cpp
 * @brief Tests of the PTMT thermal-state checkpoint and of Model state restore and capture.
 *
 * The reader and writer are in thermal/thermal_state_io.h. Model::restoreState and
 * Model::captureState are tested too. Runs on the CPU only. The checks run in the order of the
 * code.
 *
 * Round trip. A 37-face, 30-layer float32 block, layer-major (index l n_faces + f), reads back with
 * bitwise equality. Two writes give the same bytes, and the version 1 file is the 12-byte header
 * plus 4 n_faces n_layers bytes.
 *
 * Float32 rounding. Against the float64 source, the only loss is one rounding at the write, |dT| <=
 * (0.5 + 1e-12) |T| FLT_EPSILON, and widening back to float64 is exact.
 *
 * Refusals of read() and write(). A missing file, bad magic, wrong face or layer count, truncated
 * body, short header, and a buffer whose size disagrees with the shape each return false with a
 * message.
 *
 * Atomic write. A writer killed by SIGXFSZ part way (RLIMIT_FSIZE = 64 KiB, file 524,300 bytes)
 * leaves the previous file with the same bytes and values and one temporary file. A write that
 * fails with EFBIG returns false, leaves the destination unchanged and removes its temporary file.
 * A destination in a missing directory is refused.
 *
 * probe(). Shape and length are read without knowing the shape, trailing bytes are counted, and
 * truncated, zero-face and missing files are refused.
 *
 * Trailer (version 2). Every field reads back and the version 1 prefix is unchanged. A flipped bit
 * in the body or the trailer, a zero-filled body, junk without the 'PTMX' magic and a truncated
 * trailer are Malformed, and a version 1 file is Absent. write() returns false for a z[] of the
 * wrong length. A newer version (appended fields or the same size) reads as Ok with a message
 * containing "NEWER", and the CRC32 does not depend on how the bytes are chunked.
 *
 * checkRestore(). A matching hand-off passes with no warning. A different mesh, configuration,
 * body, depth grid or thermal_b setting is refused by its own clause, and a warm start 165 days
 * later by the epoch clause. A hand-off one output cadence stale warns, and 1.5 cadences or an
 * overlap is refused. A batch-completion partial is refused whatever allow_mismatch names, and
 * allow_mismatch downgrades only the clause it names. A version 1 file loads with at least 5
 * unverified quantities, and the coupling flags give their warnings.
 *
 * Model::restoreState and captureState. A column is installed exactly, k, cp and kappa are finite
 * with cp > 0, restore then capture returns the same floats, and wrong sizes or a null column are
 * refused.
 *
 * Passes when every check holds (exit 0), otherwise exit 1. Scratch files are written under /tmp.
 */

#include "../thermal/thermal_state_io.h"
#include "../thermal/thermal_model.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <csignal>
#include <dirent.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

int g_checks = 0;
int g_failed = 0;

/// Count one check and print it as ok or FAIL.
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::cout << "  FAIL  " << what << std::endl;
    } else {
        std::cout << "  ok    " << what << std::endl;
    }
}

/// Scratch file /tmp/ptm_test_state_io_<stem>.ptmt, removed by the check that uses it.
std::string tmpPath(const char* stem) {
    return std::string("/tmp/ptm_test_state_io_") + stem + ".ptmt";
}

/// Whole file as bytes (empty if it cannot be opened).
std::vector<char> readAllBytes(const std::string& p) {
    std::ifstream is(p, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(is)),
                             std::istreambuf_iterator<char>());
}

/// Paths in `dir` whose names start with `stem` and are longer than it, sorted.
/// Used to count the temporary files of the atomic write.
std::vector<std::string> namesStartingWith(const std::string& dir,
                                           const std::string& stem) {
    std::vector<std::string> hits;
    DIR* d = ::opendir(dir.c_str());
    if (!d) return hits;
    while (struct dirent* e = ::readdir(d)) {
        const std::string n(e->d_name);
        if (n.size() > stem.size() && n.compare(0, stem.size(), stem) == 0)
            hits.push_back(dir + "/" + n);
    }
    ::closedir(d);
    std::sort(hits.begin(), hits.end());
    return hits;
}

}  // namespace

int main() {
    std::cout << "=== test_state_io: thermal-state checkpoint format ==="
              << std::endl;

    const std::size_t NF = 37;    // not a multiple of a SIMD width
    const std::size_t NL = 30;

    // T = 20 + 0.5 f + 3.25 l + 1/3 [K] varies with both indices, so a
    // transposition of layers and faces cannot pass. The 1/3 makes the values
    // inexact in float32.
    std::vector<double> src64(NF * NL);
    for (std::size_t l = 0; l < NL; ++l)
        for (std::size_t f = 0; f < NF; ++f)
            src64[l * NF + f] = 20.0 + 0.5 * f + 3.25 * l + 1.0 / 3.0;

    std::vector<float> src32(NF * NL);
    for (std::size_t i = 0; i < src32.size(); ++i)
        src32[i] = static_cast<float>(src64[i]);

    // ---- Round trip with bitwise equality -------------------------------
    {
        const std::string p = tmpPath("roundtrip");
        std::string err;
        check(thermal::state_io::write(p, NF, NL, src32, nullptr, err),
              "write() succeeds (" + err + ")");

        std::vector<float> back;
        check(thermal::state_io::read(p, NF, NL, back, err),
              "read() succeeds (" + err + ")");
        check(back.size() == src32.size(), "read() returns n_faces*n_layers values");

        bool bit_identical = (back.size() == src32.size());
        for (std::size_t i = 0; i < back.size() && bit_identical; ++i)
            bit_identical = (std::memcmp(&back[i], &src32[i], sizeof(float)) == 0);
        check(bit_identical, "G1: restored column is BIT-IDENTICAL to what was written");

        // Two writes of one buffer give the same bytes, so the file holds no
        // timestamp or uninitialized padding
        const std::string p2 = tmpPath("roundtrip2");
        thermal::state_io::write(p2, NF, NL, src32, nullptr, err);
        check(readAllBytes(p) == readAllBytes(p2),
              "G1: two writes of the same buffer produce identical bytes");

        // Version 1 length: 12-byte header and float32 body
        check(readAllBytes(p).size() == 12 + NF * NL * sizeof(float),
              "G1: file size == 12-byte header + n_faces*n_layers float32");

        std::remove(p.c_str());
        std::remove(p2.c_str());
    }

    // ---- Float32 rounding at the write ----------------------------------
    {
        const std::string p = tmpPath("f32");
        std::string err;
        thermal::state_io::write(p, NF, NL, src32, nullptr, err);
        std::vector<float> back;
        thermal::state_io::read(p, NF, NL, back, err);

        double max_abs = 0.0, max_rel_ulp = 0.0;
        for (std::size_t i = 0; i < back.size(); ++i) {
            const double d = std::fabs(static_cast<double>(back[i]) - src64[i]);
            if (d > max_abs) max_abs = d;
            const double ulp = std::fabs(src64[i]) *
                               std::numeric_limits<float>::epsilon();
            if (ulp > 0.0 && d / ulp > max_rel_ulp) max_rel_ulp = d / ulp;
        }
        std::cout << "        float64 source vs restored: max |dT| = " << max_abs
                  << " K, max " << max_rel_ulp << " float32 ulp" << std::endl;
        // One rounding to nearest gives at most 0.5 |T| FLT_EPSILON. This bounds
        // the format, not the solver.
        check(max_rel_ulp <= 0.5 + 1e-12,
              "G2: the ONLY loss is a single float32 rounding at the write "
              "(<= 0.5 ulp)");

        // The restored float32 widens to float64 exactly
        bool exact_widen = true;
        for (std::size_t i = 0; i < back.size() && exact_widen; ++i)
            exact_widen = (static_cast<double>(back[i]) ==
                           static_cast<double>(src32[i]));
        check(exact_widen, "G2: float32 -> float64 widening on restore is exact");

        std::remove(p.c_str());
    }

    // ---- Refusals of read() and write(), each with a message ------------
    {
        std::string err;
        std::vector<float> back;

        check(!thermal::state_io::read("/tmp/ptm_no_such_state_file.ptmt",
                                       NF, NL, back, err) && !err.empty(),
              "G4: missing file refuses -- \"" + err + "\"");

        // Bad magic.
        const std::string pbad = tmpPath("badmagic");
        {
            std::ofstream os(pbad, std::ios::binary);
            const std::uint32_t junk = 0xDEADBEEFu;
            const std::uint32_t nf = static_cast<std::uint32_t>(NF);
            const std::uint32_t nl = static_cast<std::uint32_t>(NL);
            os.write(reinterpret_cast<const char*>(&junk), 4);
            os.write(reinterpret_cast<const char*>(&nf), 4);
            os.write(reinterpret_cast<const char*>(&nl), 4);
            std::vector<float> body(NF * NL, 100.0f);
            os.write(reinterpret_cast<const char*>(body.data()),
                     static_cast<std::streamsize>(body.size() * sizeof(float)));
        }
        check(!thermal::state_io::read(pbad, NF, NL, back, err) && !err.empty(),
              "G4: bad magic refuses -- \"" + err + "\"");
        std::remove(pbad.c_str());

        // Wrong face count and wrong layer count.
        const std::string pgood = tmpPath("shape");
        thermal::state_io::write(pgood, NF, NL, src32, nullptr, err);
        check(!thermal::state_io::read(pgood, NF + 1, NL, back, err) && !err.empty(),
              "G4: wrong face count refuses -- \"" + err + "\"");
        check(!thermal::state_io::read(pgood, NF, NL + 1, back, err) && !err.empty(),
              "G4: wrong layer count refuses -- \"" + err + "\"");

        // Truncated body.
        const std::string ptrunc = tmpPath("trunc");
        {
            std::vector<char> bytes = readAllBytes(pgood);
            bytes.resize(bytes.size() - 4 * sizeof(float));
            std::ofstream os(ptrunc, std::ios::binary);
            os.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        check(!thermal::state_io::read(ptrunc, NF, NL, back, err) && !err.empty(),
              "G4: truncated body refuses -- \"" + err + "\"");
        std::remove(ptrunc.c_str());

        // A header shorter than 12 bytes.
        const std::string pshort = tmpPath("shorthdr");
        { std::ofstream os(pshort, std::ios::binary); os.write("PTM", 3); }
        check(!thermal::state_io::read(pshort, NF, NL, back, err) && !err.empty(),
              "G4: short header refuses -- \"" + err + "\"");
        std::remove(pshort.c_str());

        // write() returns false for a buffer whose size disagrees with the header
        std::vector<float> wrong(NF * NL - 1, 0.0f);
        check(!thermal::state_io::write(tmpPath("badbuf"), NF, NL, wrong, nullptr, err) &&
                  !err.empty(),
              "G4: write() refuses a mis-sized buffer -- \"" + err + "\"");

        std::remove(pgood.c_str());
    }

    // ---- Atomic write ----------------------------------------------------
    //
    // write() fills <path>.tmp-<pid> and renames it onto the path. A writer
    // that truncated the destination in place would fail every check below.
    {
        // 4096 faces x 32 layers: 12 + 524,288 = 524,300 bytes, far above the
        // 64 KiB file-size limit that interrupts the write
        const std::size_t AF = 4096, AL = 32;
        const std::string p = tmpPath("atomic");
        const std::string dir = "/tmp";
        const std::string stem = "ptm_test_state_io_atomic.ptmt.tmp-";

        std::vector<float> A(AF * AL), B(AF * AL);
        for (std::size_t i = 0; i < A.size(); ++i) {
            A[i] = 111.0f + static_cast<float>(i % 977);   // the banked state
            B[i] = -1.0f  - static_cast<float>(i % 977);   // the replacement
        }

        std::string err;
        check(thermal::state_io::write(p, AF, AL, A, nullptr, err),
              "G5: banked a prior checkpoint to interrupt over (" + err + ")");
        const std::vector<char> bytes_A = readAllBytes(p);

        // A completed write leaves no temporary file
        check(namesStartingWith(dir, stem).empty(),
              "G5: a COMPLETED write leaves no temporary file behind");

        // --- Writer killed part way ------------------------------------------
        // A child process sets RLIMIT_FSIZE to 64 KiB, so the kernel sends
        // SIGXFSZ when the temporary file would pass that size, after the
        // header and before the end of the body. The kill does not depend on
        // timing.
        const rlim_t kLimit = 65536;
        int wstatus = 0;
        const pid_t kid = ::fork();
        if (kid == 0) {
            // Child. It uses no iostreams and ends with _exit(), so it does not
            // flush the parent's buffers.
            ::signal(SIGXFSZ, SIG_DFL);
            struct rlimit rl;
            rl.rlim_cur = kLimit;
            rl.rlim_max = kLimit;
            if (::setrlimit(RLIMIT_FSIZE, &rl) != 0) _exit(97);
            std::string cerr_unused;
            const bool ok = thermal::state_io::write(p, AF, AL, B, nullptr, cerr_unused);
            // Reached only if the limit did not stop the write. The exit code
            // tells the parent which way (98 completed, 99 refused, 97 setrlimit
            // failed).
            _exit(ok ? 98 : 99);
        }
        check(kid > 0, "G5a: forked a writer to interrupt");
        if (kid > 0) {
            while (::waitpid(kid, &wstatus, 0) < 0 && errno == EINTR) {}

            // The checks below mean something only if the child was killed by
            // SIGXFSZ
            const bool killed = WIFSIGNALED(wstatus) &&
                                WTERMSIG(wstatus) == SIGXFSZ;
            if (!killed) {
                std::cout << "        child status: "
                          << (WIFEXITED(wstatus)
                                  ? ("exited " + std::to_string(WEXITSTATUS(wstatus)))
                                  : ("signal " + std::to_string(WTERMSIG(wstatus))))
                          << " (98 = the write COMPLETED, 99 = it refused, "
                             "97 = setrlimit failed)" << std::endl;
            }
            check(killed,
                  "G5a: the writer really was killed MID-WRITE by SIGXFSZ "
                  "(without this the arm below is vacuous)");

            // The previous checkpoint keeps its bytes and still loads
            check(readAllBytes(p) == bytes_A,
                  "G5a: the PRIOR checkpoint survives the killed write "
                  "BYTE-IDENTICALLY");
            std::vector<float> back;
            const bool loaded =
                thermal::state_io::read(p, AF, AL, back, err);
            check(loaded, "G5a: the prior checkpoint still LOADS (" + err + ")");
            bool same = loaded && back.size() == A.size();
            for (std::size_t i = 0; i < A.size() && same; ++i)
                same = (std::memcmp(&back[i], &A[i], sizeof(float)) == 0);
            check(same, "G5a: and it restores the ORIGINAL values, not the "
                        "half-written replacement");

            // A killed writer cannot remove its temporary file, so exactly one
            // remains. It also shows that the kill came between the open and
            // the rename.
            const std::vector<std::string> orphans = namesStartingWith(dir, stem);
            check(orphans.size() == 1,
                  "G5a: exactly one '" + stem + "<pid>' orphan remains (a "
                  "killed writer cannot unlink its own temp) -- found " +
                  std::to_string(orphans.size()));
            for (const auto& o : orphans) std::remove(o.c_str());
        }

        // --- Write that fails --------------------------------------------------
        // The same limit in this process, with SIGXFSZ ignored, so ::write
        // returns EFBIG. write() must return false, leave the destination
        // unchanged and remove its temporary file. The limit and the handler
        // are restored afterward.
        {
            struct rlimit saved;
            const bool have_saved = (::getrlimit(RLIMIT_FSIZE, &saved) == 0);
            void (*saved_h)(int) = ::signal(SIGXFSZ, SIG_IGN);
            struct rlimit rl;
            rl.rlim_cur = kLimit;
            rl.rlim_max = have_saved ? saved.rlim_max : kLimit;
            const bool set_ok = (::setrlimit(RLIMIT_FSIZE, &rl) == 0);
            check(set_ok, "G5b: armed a forced write failure (RLIMIT_FSIZE)");

            std::string ferr;
            const bool wrote = set_ok
                ? thermal::state_io::write(p, AF, AL, B, nullptr, ferr) : true;

            if (have_saved) ::setrlimit(RLIMIT_FSIZE, &saved);
            ::signal(SIGXFSZ, saved_h);

            check(!wrote && !ferr.empty(),
                  "G5b: a write that cannot complete REFUSES -- \"" + ferr + "\"");
            check(readAllBytes(p) == bytes_A,
                  "G5b: the destination is untouched after the failed write");
            check(namesStartingWith(dir, stem).empty(),
                  "G5b: the failed write removed its own temporary file");
        }

        // --- Destination in a missing directory is refused ------------------
        {
            std::string derr;
            check(!thermal::state_io::write(
                      "/tmp/ptm_no_such_dir_for_state_io/x.ptmt", AF, AL, A, nullptr, derr) &&
                      !derr.empty(),
                  "G5c: an unreachable destination refuses -- \"" + derr + "\"");
        }

        std::remove(p.c_str());
    }

    // ---- probe(): shape and length without knowing the shape ------------
    {
        const std::string p = tmpPath("probe");
        std::string err;
        thermal::state_io::write(p, NF, NL, src32, nullptr, err);

        thermal::state_io::FileInfo fi;
        check(thermal::state_io::probe(p, fi, err),
              "G6: probe() reads a valid checkpoint (" + err + ")");
        check(fi.magic == thermal::state_io::kMagic, "G6: probe() reports the magic");
        check(fi.n_faces == NF && fi.n_layers == NL,
              "G6: probe() recovers the shape WITHOUT being told it");
        check(fi.bytes_expected == 12 + NF * NL * sizeof(float),
              "G6: probe() computes the v1 length rule");
        check(fi.bytes_actual == fi.bytes_expected && fi.bytes_extra == 0,
              "G6: an exact-length v1 file reports zero trailing bytes");

        // Bytes past the version 1 length, where a trailer would be, are
        // reported in bytes_extra
        const std::string plong = tmpPath("probelong");
        {
            std::vector<char> bytes = readAllBytes(p);
            bytes.resize(bytes.size() + 64, '\x7f');
            std::ofstream os(plong, std::ios::binary);
            os.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        check(thermal::state_io::probe(plong, fi, err) && fi.bytes_extra == 64,
              "G6: a file LONGER than the v1 length reports its 64 trailing bytes");
        std::remove(plong.c_str());

        // Refusals: a truncated file, zero faces, a missing file
        const std::string ptrunc = tmpPath("probetrunc");
        {
            std::vector<char> bytes = readAllBytes(p);
            bytes.resize(bytes.size() - 8);
            std::ofstream os(ptrunc, std::ios::binary);
            os.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        check(!thermal::state_io::probe(ptrunc, fi, err) && !err.empty(),
              "G6: probe() refuses a truncated file -- \"" + err + "\"");
        std::remove(ptrunc.c_str());

        const std::string pzero = tmpPath("probezero");
        {
            std::ofstream os(pzero, std::ios::binary);
            const std::uint32_t m = thermal::state_io::kMagic, z = 0, l = 30;
            os.write(reinterpret_cast<const char*>(&m), 4);
            os.write(reinterpret_cast<const char*>(&z), 4);
            os.write(reinterpret_cast<const char*>(&l), 4);
        }
        check(!thermal::state_io::probe(pzero, fi, err) && !err.empty(),
              "G6: probe() refuses a degenerate shape -- \"" + err + "\"");
        std::remove(pzero.c_str());

        check(!thermal::state_io::probe("/tmp/ptm_no_such_state_file.ptmt", fi, err) &&
                  !err.empty(),
              "G6: probe() refuses a missing file -- \"" + err + "\"");

        std::remove(p.c_str());
    }

    // ======================================================================
    // Trailer (version 2)
    // ======================================================================
    namespace sio = thermal::state_io;
    // One more than the newest version this build reads (kTrailerVersion)
    const std::uint32_t kFutureVersion = sio::kTrailerVersion + 1u;
    // Reference trailer for the trailer and checkRestore() checks. The values
    // differ from each other and from the defaults, so a field read into the
    // wrong slot cannot pass.
    auto refTrailer = [&]() {
        sio::Trailer t;
        t.z.resize(NL);
        for (std::size_t l = 0; l < NL; ++l) t.z[l] = 0.001 * (l + 1) * (l + 1);
        t.et_seconds       = 1.1046816e9;      // about 2035-01-01 [s past J2000]
        t.output_cadence_s = 1800.0;
        t.refgrid_H        = 0.06;
        t.grid_m = 10; t.grid_n = 15; t.grid_b = 15;
        t.mesh_geomhash    = 123456.789012345;
        t.config_identity_hash = 0xFEEDFACECAFEBEEDull;
        t.body_name        = "Moon";
        t.engine_git_sha   = "0123456789abcdef0123456789abcdef01234567";
        t.flags            = 0;
        return t;
    };

    {
        const std::string p = tmpPath("v2roundtrip");
        std::string err;
        const sio::Trailer w = refTrailer();
        check(sio::write(p, NF, NL, src32, &w, err),
              "G7: write() with a v2 trailer succeeds (" + err + ")");

        // The first 12 + 4 n_faces n_layers bytes of a version 2 file equal
        // the version 1 file, which version 1 readers rely on
        const std::string p1 = tmpPath("v2prefix_v1");
        sio::write(p1, NF, NL, src32, nullptr, err);
        {
            const std::vector<char> b2 = readAllBytes(p);
            const std::vector<char> b1 = readAllBytes(p1);
            check(b2.size() > b1.size() &&
                      std::equal(b1.begin(), b1.end(), b2.begin()),
                  "G7: the v2 file's first " + std::to_string(b1.size()) +
                      " bytes are BYTE-IDENTICAL to the v1 file's");
            check(b2.size() - b1.size() == w.sizeBytes(),
                  "G7: the trailer is exactly sizeBytes() = " +
                      std::to_string(w.sizeBytes()) + " bytes long");
        }

        // read() ignores the trailer
        std::vector<float> back;
        check(sio::read(p, NF, NL, back, err) && back == src32,
              "G7: read() recovers the body from a v2 file, ignoring the trailer");

        sio::Trailer r;
        std::string terr;
        check(sio::readTrailer(p, r, terr) == sio::TrailerStatus::Ok,
              "G7: readTrailer() accepts the file and verifies its CRC32 (" +
                  terr + ")");
        check(r.z == w.z, "G7: z[] round-trips exactly");
        check(r.et_seconds == w.et_seconds, "G7: et_seconds round-trips exactly");
        check(r.output_cadence_s == w.output_cadence_s,
              "G7: output_cadence_s round-trips");
        check(r.refgrid_H == w.refgrid_H, "G7: refgrid_H round-trips");
        check(r.grid_m == w.grid_m && r.grid_n == w.grid_n &&
                  r.grid_b == w.grid_b,
              "G7: grid m/n/b round-trip");
        check(r.mesh_geomhash == w.mesh_geomhash, "G7: mesh_geomhash round-trips");
        check(r.config_identity_hash == w.config_identity_hash,
              "G7: config_identity_hash round-trips");
        check(r.body_name == w.body_name, "G7: body_name round-trips");
        check(r.engine_git_sha == w.engine_git_sha,
              "G7: engine_git_sha round-trips (40-char SHA fits the field)");
        check(!std::isfinite(r.w0_mean) && !std::isfinite(r.w0_p05) &&
                  !std::isfinite(r.w0_p95),
              "G7: w0_* read back as NaN -- 'not recorded', not zero");

        // One flipped bit in the body: length and magic still pass probe(), and
        // only the CRC32 over the whole file catches it
        const std::string pbody = tmpPath("v2bodyflip");
        {
            std::vector<char> bytes = readAllBytes(p);
            bytes[12 + 4 * (NF * NL / 2)] ^= 0x01;   // one bit, deep in the body
            std::ofstream os(pbody, std::ios::binary);
            os.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        {
            sio::FileInfo fi;
            std::string perr;
            check(sio::probe(pbody, fi, perr),
                  "G7: probe() still ACCEPTS the body-flipped file -- length and "
                  "magic cannot see it");
            sio::Trailer bad_t;
            std::string berr;
            check(sio::readTrailer(pbody, bad_t, berr) == sio::TrailerStatus::Malformed &&
                      berr.find("CRC32") != std::string::npos,
                  "G7: ONE flipped body bit is caught by the CRC32 -- \"" +
                      berr.substr(0, 80) + "...\"");
        }
        std::remove(pbody.c_str());

        // A zero-filled body of the right length, as a cloud-storage
        // placeholder can present it
        const std::string pzf = tmpPath("v2zerofill");
        {
            std::vector<char> bytes = readAllBytes(p);
            std::fill(bytes.begin() + 12,
                      bytes.begin() + 12 + static_cast<long>(NF * NL * 4), '\0');
            std::ofstream os(pzf, std::ios::binary);
            os.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        {
            sio::Trailer bad_t;
            std::string berr;
            check(sio::readTrailer(pzf, bad_t, berr) == sio::TrailerStatus::Malformed,
                  "G7: a length-correct ZERO-FILLED body is refused by the CRC32");
        }
        std::remove(pzf.c_str());

        // A flipped bit inside the trailer (in engine_git_sha)
        const std::string ptf = tmpPath("v2trailerflip");
        {
            std::vector<char> bytes = readAllBytes(p);
            bytes[bytes.size() - 20] ^= 0x02;
            std::ofstream os(ptf, std::ios::binary);
            os.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        {
            sio::Trailer bad_t;
            std::string berr;
            check(sio::readTrailer(ptf, bad_t, berr) == sio::TrailerStatus::Malformed,
                  "G7: a flipped bit INSIDE the trailer is caught too");
        }
        std::remove(ptf.c_str());

        // Extra bytes of trailer length that do not start with the 'PTMX' magic
        const std::string pjunk = tmpPath("v2junk");
        {
            std::vector<char> bytes = readAllBytes(p1);
            bytes.resize(bytes.size() + sio::kTrailerFixedBytes + NL * 8, '\x5a');
            std::ofstream os(pjunk, std::ios::binary);
            os.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        {
            sio::Trailer bad_t;
            std::string berr;
            check(sio::readTrailer(pjunk, bad_t, berr) == sio::TrailerStatus::Malformed &&
                      berr.find("PTMX") != std::string::npos,
                  "G7: trailing junk with no 'PTMX' magic refuses, naming the "
                  "magic it wanted");
        }
        std::remove(pjunk.c_str());

        // A trailer cut by 16 bytes, so its trailer_bytes field disagrees with
        // the bytes that follow the body
        const std::string pshortt = tmpPath("v2shorttrailer");
        {
            std::vector<char> bytes = readAllBytes(p);
            bytes.resize(bytes.size() - 16);
            std::ofstream os(pshortt, std::ios::binary);
            os.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        {
            sio::Trailer bad_t;
            std::string berr;
            check(sio::readTrailer(pshortt, bad_t, berr) == sio::TrailerStatus::Malformed,
                  "G7: a truncated trailer refuses rather than reading short "
                  "fields as sentinels");
        }
        std::remove(pshortt.c_str());

        // A version 1 file is Absent, not Malformed, so it still loads
        {
            sio::Trailer none;
            std::string nerr;
            check(sio::readTrailer(p1, none, nerr) == sio::TrailerStatus::Absent,
                  "G7: a v1 file reports Absent (it LOADS; it is not corrupt)");
        }

        // write() returns false for a trailer whose z[] length differs from n_layers
        {
            sio::Trailer wrong = refTrailer();
            wrong.z.pop_back();
            std::string werr;
            check(!sio::write(tmpPath("v2badtrailer"), NF, NL, src32, &wrong, werr) &&
                      !werr.empty(),
                  "G7: write() REFUSES a trailer whose z[] length disagrees with "
                  "n_layers -- \"" + werr.substr(0, 70) + "...\"");
        }

        // --- Newer trailer versions ----------------------------------------
        // A newer writer appends fields before the final crc32. readTrailer()
        // must take the CRC from the last four bytes of the trailer, read the
        // prefix it knows and report the newer version.
        {
            const std::string pv3 = tmpPath("v2future");
            std::vector<char> bytes = readAllBytes(p);
            const std::size_t t0 = bytes.size() - w.sizeBytes();
            // Version field (offset 4 in the trailer) set to kTrailerVersion + 1
            const std::uint32_t v3 = kFutureVersion;
            std::memcpy(bytes.data() + t0 + 4, &v3, 4);
            // 16 unknown bytes before the crc32, then trailer_bytes (offset 8)
            // and the CRC32 rewritten to match
            bytes.insert(bytes.end() - 4, 16, '\x11');
            const std::uint32_t new_bytes =
                static_cast<std::uint32_t>(bytes.size() - t0);
            std::memcpy(bytes.data() + t0 + 8, &new_bytes, 4);
            std::uint32_t c = sio::crc32Init();
            c = sio::crc32Update(c, bytes.data(), bytes.size() - 4);
            const std::uint32_t cf = sio::crc32Final(c);
            std::memcpy(bytes.data() + bytes.size() - 4, &cf, 4);
            std::ofstream os(pv3, std::ios::binary);
            os.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            os.close();

            sio::Trailer fut;
            std::string ferr2;
            const auto st = sio::readTrailer(pv3, fut, ferr2);
            check(st == sio::TrailerStatus::Ok,
                  "G7: a NEWER trailer version with appended fields still "
                  "verifies (" + ferr2.substr(0, 60) + ")");
            check(ferr2.find("NEWER") != std::string::npos,
                  "G7: and it SAYS the file is newer rather than reading it as "
                  "if it were understood");
            check(fut.et_seconds == w.et_seconds && fut.z == w.z &&
                      fut.config_identity_hash == w.config_identity_hash,
                  "G7: the version-2 prefix of a newer file reads correctly");
            std::remove(pv3.c_str());
        }

        // A newer version with the same size (a redefined field rather than an
        // appended one) must also be reported
        {
            const std::string pv3s = tmpPath("v2futuresamesize");
            std::vector<char> bytes = readAllBytes(p);
            const std::size_t t0 = bytes.size() - w.sizeBytes();
            const std::uint32_t v3 = kFutureVersion;
            std::memcpy(bytes.data() + t0 + 4, &v3, 4);
            std::uint32_t c = sio::crc32Init();
            c = sio::crc32Update(c, bytes.data(), bytes.size() - 4);
            const std::uint32_t cf = sio::crc32Final(c);
            std::memcpy(bytes.data() + bytes.size() - 4, &cf, 4);
            std::ofstream os(pv3s, std::ios::binary);
            os.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            os.close();

            sio::Trailer fut;
            std::string ferr3;
            check(sio::readTrailer(pv3s, fut, ferr3) == sio::TrailerStatus::Ok &&
                      ferr3.find("NEWER") != std::string::npos,
                  "G7: a newer version at the SAME size is still disclosed, not "
                  "read as if it were understood");
            std::remove(pv3s.c_str());
        }

        // The CRC32 fed in 7-byte pieces equals the CRC32 fed at once and the
        // stored value
        {
            const std::vector<char> bytes = readAllBytes(p);
            std::uint32_t c1 = sio::crc32Init();
            c1 = sio::crc32Update(c1, bytes.data(), bytes.size() - 4);
            std::uint32_t c2 = sio::crc32Init();
            for (std::size_t i = 0; i + 4 < bytes.size(); i += 7)
                c2 = sio::crc32Update(
                    c2, bytes.data() + i,
                    std::min<std::size_t>(7, bytes.size() - 4 - i));
            check(sio::crc32Final(c1) == sio::crc32Final(c2) &&
                      sio::crc32Final(c1) == r.crc32_stored,
                  "G7: CRC32 is chunk-invariant and reproduces the stored value");
        }

        std::remove(p.c_str());
        std::remove(p1.c_str());
    }

    // ======================================================================
    // checkRestore(): whether a checkpoint may be restored into a run
    // ======================================================================
    {
        const sio::Trailer file = refTrailer();
        // A run identity that matches the file. et_first, the epoch of the
        // next chunk's first step, equals the checkpoint epoch when the
        // previous chunk ran with thermal.checkpoint_lookahead_steps: 1.
        auto matchingRun = [&]() {
            sio::Identity r;
            r.z = file.z;
            r.et_first         = file.et_seconds;
            r.output_cadence_s = file.output_cadence_s;
            r.refgrid_H        = file.refgrid_H;
            r.grid_m = file.grid_m; r.grid_n = file.grid_n; r.grid_b = file.grid_b;
            r.mesh_geomhash    = file.mesh_geomhash;
            r.config_identity_hash = file.config_identity_hash;
            r.body_name        = file.body_name;
            return r;
        };
        const std::vector<std::string> no_allow;
        sio::RestoreVerdict v;

        // --- Hand-off where the chunks tile: no refusal, warning or gap ------
        sio::checkRestore(&file, sio::TrailerStatus::Ok, matchingRun(), no_allow, v);
        check(v.ok() && v.warnings.empty() && v.unverified.empty(),
              "G8: a TILING chunk hand-off passes clean -- no refusal, no "
              "warning, nothing unverified");

        // --- Different mesh: geometry hash changed by a relative 1e-7 ------
        {
            sio::Identity r = matchingRun();
            r.mesh_geomhash *= 1.0000001;      // a different mesh, same face count
            sio::checkRestore(&file, sio::TrailerStatus::Ok, r, no_allow, v);
            check(!v.ok() && v.refusals.size() == 1 &&
                      v.refusals[0].find("mesh") != std::string::npos,
                  "G8: WRONG MESH refuses, and only that clause fires");
        }

        // --- Different configuration hash ----------------------------------
        {
            sio::Identity r = matchingRun();
            r.config_identity_hash ^= 1ull;
            sio::checkRestore(&file, sio::TrailerStatus::Ok, r, no_allow, v);
            check(!v.ok() && v.refusals.size() == 1 &&
                      v.refusals[0].find("physics") != std::string::npos,
                  "G8: WRONG CONFIG (physics hash) refuses");
        }

        // --- Different body --------------------------------------------------
        {
            sio::Identity r = matchingRun();
            r.body_name = "Europa";
            sio::checkRestore(&file, sio::TrailerStatus::Ok, r, no_allow, v);
            check(!v.ok() && v.refusals.size() == 1 &&
                      v.refusals[0].find("Europa") != std::string::npos,
                  "G8: WRONG BODY refuses, naming both bodies");
        }

        // --- Different depth grid with the same layer count ----------------
        {
            sio::Identity r = matchingRun();
            r.z[NL / 2] *= 1.001;              // same count, different depths
            sio::checkRestore(&file, sio::TrailerStatus::Ok, r, no_allow, v);
            check(!v.ok() && v.refusals.size() == 1 &&
                      v.refusals[0].find("depth grid") != std::string::npos &&
                      v.refusals[0].find("node " + std::to_string(NL / 2)) !=
                          std::string::npos,
                  "G8: a DIFFERENT depth grid with the SAME layer count refuses, "
                  "naming the first node that differs (unchecked depth grid)");
        }

        // --- Different grid_b -------------------------------------------------
        // The refusal must name the YAML key thermal.thermal_b, not the C++
        // field thermal.grid_b, which the parser does not read. The clause key
        // for thermal.state_restore_allow_mismatch stays grid_b. Both the
        // presence of the key and the absence of the field name are checked.
        {
            sio::Identity r = matchingRun();
            r.grid_b = 32;
            sio::checkRestore(&file, sio::TrailerStatus::Ok, r, no_allow, v);
            bool named_b = false, named_field = false;
            for (const auto& s : v.refusals) {
                if (s.find("thermal.thermal_b") != std::string::npos) named_b = true;
                if (s.find("thermal.grid_b") != std::string::npos) named_field = true;
            }
            check(!v.ok() && named_b,
                  "G8: a different bottom-depth setting refuses BY NAME, naming "
                  "the YAML key thermal.thermal_b, not just a depth-grid "
                  "difference");
            check(!named_field,
                  "G8: ...and does NOT name thermal.grid_b, which is the C++ "
                  "field and not a config key");
            // allow_mismatch [grid_b] downgrades the refusal to a warning that
            // names thermal.thermal_b
            sio::checkRestore(&file, sio::TrailerStatus::Ok, r, {"grid_b"}, v);
            bool warned_b = false;
            for (const auto& s : v.warnings)
                if (s.find("thermal.thermal_b") != std::string::npos) warned_b = true;
            check(v.ok() && warned_b,
                  "G8: state_restore_allow_mismatch [grid_b] still downgrades "
                  "this clause -- the CLAUSE name did not change with the "
                  "message");
        }

        // --- Checkpoint one output cadence behind the run: one warning ------
        // A chunk chain written without thermal.checkpoint_lookahead_steps: 1
        // hands off one step stale. checkRestore() warns and continues.
        {
            sio::Identity r = matchingRun();
            r.et_first = file.et_seconds + file.output_cadence_s;
            sio::checkRestore(&file, sio::TrailerStatus::Ok, r, no_allow, v);
            check(v.ok() && v.warnings.size() == 1 &&
                      v.warnings[0].find("one output cadence") != std::string::npos,
                  "G8: a ONE-CADENCE-stale hand-off WARNS and continues");
        }

        // --- 1.5 cadences behind: refused ------------------------------------
        {
            sio::Identity r = matchingRun();
            r.et_first = file.et_seconds + file.output_cadence_s * 1.5;
            sio::checkRestore(&file, sio::TrailerStatus::Ok, r, no_allow, v);
            check(!v.ok() && v.refusals.size() == 1 &&
                      v.refusals[0].find("epoch") != std::string::npos,
                  "G8: just PAST one cadence refuses -- the boundary is a "
                  "boundary, not a slope");
        }

        // --- Checkpoint one cadence ahead of the run: an overlap ------------
        // The gap is signed. The message must say OVERLAP and that it is not a
        // look-ahead problem, since a larger look-ahead would widen the overlap.
        {
            sio::Identity r = matchingRun();
            r.et_first = file.et_seconds - file.output_cadence_s;
            sio::checkRestore(&file, sio::TrailerStatus::Ok, r, no_allow, v);
            check(!v.ok() && v.refusals.size() == 1 &&
                      v.refusals[0].find("OVERLAP") != std::string::npos &&
                      v.refusals[0].find("look-ahead") != std::string::npos,
                  "G8: a checkpoint AHEAD of the run refuses as an OVERLAP, and "
                  "says it is not a look-ahead problem");
        }

        // --- Warm start 165 days later, from another season: refused -------
        // The message prints the gap in days.
        {
            sio::Identity r = matchingRun();
            r.et_first = file.et_seconds + 165.0 * 86400.0;
            sio::checkRestore(&file, sio::TrailerStatus::Ok, r, no_allow, v);
            check(!v.ok() && v.refusals.size() == 1 &&
                      v.refusals[0].find("165.0") != std::string::npos,
                  "G8: a CROSS-SEASON warm start refuses, printing the gap in "
                  "days (D13)");
        }

        // --- Batch-completion partial flag: refused, not overridable --------
        {
            sio::Trailer partial = file;
            partial.flags |= sio::flag::kBatchCompletionPartial;
            sio::checkRestore(&partial, sio::TrailerStatus::Ok, matchingRun(),
                              no_allow, v);
            check(!v.ok() && v.refusals.size() == 1 &&
                      v.refusals[0].find("NOT overridable") != std::string::npos,
                  "G8: a BATCH-COMPLETION PARTIAL refuses");
            // Every clause key and three other words in allow_mismatch at once
            const std::vector<std::string> everything = {
                "depth_grid", "mesh", "config", "body", "grid_m", "grid_n",
                "grid_b", "refgrid_H", "epoch", "partial", "force", "all"};
            sio::checkRestore(&partial, sio::TrailerStatus::Ok, matchingRun(),
                              everything, v);
            check(!v.ok(),
                  "G8: state_restore_allow_mismatch CANNOT downgrade the "
                  "partial-state refusal, whatever it names");
        }

        // --- allow_mismatch [epoch] downgrades only the epoch clause --------
        {
            sio::Identity r = matchingRun();
            r.et_first = file.et_seconds + 165.0 * 86400.0;
            r.mesh_geomhash *= 1.0000001;
            sio::checkRestore(&file, sio::TrailerStatus::Ok, r, {"epoch"}, v);
            check(!v.ok() && v.refusals.size() == 1 &&
                      v.refusals[0].find("mesh") != std::string::npos &&
                      v.warnings.size() == 1 &&
                      v.warnings[0].find("epoch") != std::string::npos,
                  "G8: allow_mismatch [epoch] downgrades ONLY the epoch clause; "
                  "the mesh clause still refuses");
        }

        // --- No trailer (version 1): loads, unverified quantities listed ----
        {
            sio::checkRestore(nullptr, sio::TrailerStatus::Absent, matchingRun(),
                              no_allow, v);
            check(v.ok() && v.refusals.empty() && v.unverified.size() >= 5,
                  "G8: a v1 file LOADS and reports " +
                      std::to_string(v.unverified.size()) +
                      " unverified quantities by name");
            bool names_grid = false, names_epoch = false;
            for (const auto& u : v.unverified) {
                if (u.find("depth grid z[]") != std::string::npos &&
                    u.find("accepted in silence") != std::string::npos) names_grid = true;
                if (u.rfind("epoch", 0) == 0 &&
                    u.find("cannot be") != std::string::npos) names_epoch = true;
            }
            check(names_grid && names_epoch,
                  "G8: the v1 report names the unchecked depth grid and the "
                  "unrecorded epoch explicitly");
        }

        // --- Radiation-coupling flags into a coupled run ------------------------
        {
            sio::Identity r = matchingRun();
            r.coupled_run = true;
            sio::checkRestore(&file, sio::TrailerStatus::Ok, r, no_allow, v);
            check(v.ok() && v.warnings.size() == 1 &&
                      v.warnings[0].find("PRE-coupling") != std::string::npos,
                  "G8: a PRE-coupling checkpoint into a coupled run warns, "
                  "saying so");

            sio::Trailer post = file;
            post.flags |= sio::flag::kPostCouplingComplete;
            sio::checkRestore(&post, sio::TrailerStatus::Ok, r, no_allow, v);
            check(v.ok() && v.warnings.size() == 1 &&
                      v.warnings[0].find("re-thermal'd selection") != std::string::npos,
                  "G8: post-coupling WITHOUT all_faces_patched says so");

            post.flags |= sio::flag::kAllFacesPatched;
            sio::checkRestore(&post, sio::TrailerStatus::Ok, r, no_allow, v);
            check(v.ok() && v.warnings.empty(),
                  "G8: post-coupling with every face patched is silent");
        }

        // --- Flag for a positive coupling_select_dt: a warning -------------
        {
            sio::Trailer sel = file;
            sel.flags |= sio::flag::kCouplingSelectDtPositive;
            sio::checkRestore(&sel, sio::TrailerStatus::Ok, matchingRun(),
                              no_allow, v);
            bool named = false;
            for (const auto& w : v.warnings)
                if (w.find("coupling_select_dt") != std::string::npos) named = true;
            check(named, "G8: coupling_select_dt > 0 in the writing run is "
                         "reported to the restore");
        }
    }

    // ---- Model::restoreState / captureState ------------------------------
    {
        thermal::Planet moon("Moon");
        thermal::Config cfg;
        std::vector<double> times;
        const double day = moon.day;
        for (int i = 0; i < 8; ++i) times.push_back(i * day / 8.0);
        Eigen::MatrixXd flux(2, static_cast<int>(times.size()));
        for (int i = 0; i < static_cast<int>(times.size()); ++i) {
            flux(0, i) = times[i];
            flux(1, i) = 100.0;
        }
        thermal::Model model(moon, 0.0, times, flux, cfg, false);
        const int nz = model.N_z;
        check(nz > 1, "reference Model has a usable depth grid (N_z=" +
                          std::to_string(nz) + ")");

        std::vector<float> col(nz);
        for (int i = 0; i < nz; ++i) col[i] = 111.5f + 0.25f * i;

        check(model.restoreState(col.data(), nz),
              "restoreState accepts a matching column");
        check(model.warm_started,
              "restoreState marks the model warm-started (pre-conditioner is "
              "then skipped in run())");

        bool exact = true;
        for (int i = 0; i < nz && exact; ++i)
            exact = (model.profile.T()[i] == static_cast<double>(col[i]));
        check(exact, "restoreState installs the column exactly (no rounding)");

        // k, cp and kappa are recomputed from the restored temperatures
        bool props_ok = true;
        for (int i = 0; i < nz && props_ok; ++i)
            props_ok = std::isfinite(model.profile.k()[i]) &&
                       std::isfinite(model.profile.cp()[i]) &&
                       std::isfinite(model.profile.kappa()[i]) &&
                       model.profile.cp()[i] > 0.0;
        check(props_ok, "restoreState recomputes k, cp and kappa consistently");

        std::vector<float> outcol(nz, 0.0f);
        check(model.captureState(outcol.data(), nz),
              "captureState accepts a matching column");
        bool rt = true;
        for (int i = 0; i < nz && rt; ++i) rt = (outcol[i] == col[i]);
        check(rt, "G1: restore -> capture with no integration is bit-identical");

        // Wrong sizes and a null column are refused
        check(!model.restoreState(col.data(), nz - 1),
              "G4: restoreState REFUSES a column with the wrong layer count");
        check(!model.restoreState(nullptr, nz),
              "G4: restoreState REFUSES a null column");
        check(!model.captureState(outcol.data(), nz + 1),
              "G4: captureState REFUSES a mismatched destination");
    }

    std::cout << "=== " << (g_checks - g_failed) << "/" << g_checks
              << " checks passed ===" << std::endl;
    return (g_failed == 0) ? 0 : 1;
}
