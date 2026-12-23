#!/usr/bin/env python3
"""Build, locate and check the mc_ref_pp view-factor referee binary.

tools/vf_referee/mc_ref_pp is an untracked compiled file that no build step
keeps in step with mc_ref_pp.cpp, so callers resolve the binary here instead.
resolve_current() compiles the current source, cached under
tools/vf_referee/.mc_ref_pp_cache in a directory named by a hash of the source,
the shared face_orientation.h header and the compile command.
find_or_build_mc_ref_pp() serves the tests: it takes an explicit --mc-ref-pp
path (fatal if unusable), else $PTM_MC_REF_PP, else the fixed path, else a fresh
build. Every binary returned has passed smoke_test() on a closed-form geometry.
$PTM_EMBREE_ROOT (or $EMBREE_ROOT) selects the Embree install prefix, and $CXX
the compiler.

usage: ensure_mc_ref_pp.py [--replace | --check-only | --self-test]
  (no option)   build or reuse a current binary, compare the fixed path
                tools/vf_referee/mc_ref_pp with it if that file exists (exit 1
                on a mismatch), and print only the resolved path on stdout
  --replace     copy the current binary over the fixed path instead of comparing
  --check-only  as without options, but print no path
  --self-test   build twice without the cache, smoke-test both, and require equal
                digests with LC_UUID masked (exit 0 on PASS)
All diagnostics go to stderr. Every failure exits 1.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MC_SRC = HERE / "mc_ref_pp.cpp"
# Local headers mc_ref_pp.cpp #includes: part of the source, so part of the cache key.
MC_HEADERS = [HERE.parent.parent / "src" / "cpp" / "mesh" / "face_orientation.h"]
LEGACY_BIN = HERE / "mc_ref_pp"
CACHE_ROOT = HERE / ".mc_ref_pp_cache"


def _log(*args):
    """Print to stderr, so stdout carries only the resolved path."""
    print(*args, file=sys.stderr)


def _compiler():
    """C++ compiler: $CXX, else the CommandLineTools clang++ when present, else c++."""
    cxx = os.environ.get("CXX")
    if cxx:
        return cxx
    # On macOS /usr/bin/c++ can be a non-working shim, so the CommandLineTools clang++ is
    # preferred where it exists. Linux falls back to c++.
    for cand in ("/Library/Developer/CommandLineTools/usr/bin/clang++", "c++"):
        if cand == "c++" or Path(cand).is_file():
            return cand
    return "c++"


def _embree_root():
    """Embree install prefix from $PTM_EMBREE_ROOT or $EMBREE_ROOT (the name CMake reads).

    Returns
    -------
    Path or None
        The prefix, or None when neither variable is set (pkg-config and the
        usual prefixes are searched instead).

    Raises
    ------
    SystemExit
        When the prefix has no include/embree4/rtcore.h. Another Embree is not
        substituted, since it could have a different instruction set.
    """
    raw = os.environ.get("PTM_EMBREE_ROOT") or os.environ.get("EMBREE_ROOT")
    if not raw:
        return None
    root = Path(raw).expanduser()
    if not (root / "include" / "embree4" / "rtcore.h").is_file():
        raise SystemExit(f"FATAL: Embree root {root} has no include/embree4/rtcore.h "
                         "(from $PTM_EMBREE_ROOT/$EMBREE_ROOT). Refusing to fall back.")
    return root


def _build_command(out_path, cxx):
    """Compile command for mc_ref_pp.cpp, one translation unit against Embree 4 (no CMake).

    Embree is taken from _embree_root() when set, else from pkg-config, else from
    /usr/local, /opt/homebrew or /usr.

    Parameters
    ----------
    out_path : str or Path
        Output binary.
    cxx : str
        Compiler.

    Returns
    -------
    list of str
        The command.
    """
    cmd = [cxx, "-O3", "-std=c++17"]
    if sys.platform == "darwin":
        sdk = subprocess.run(["/usr/bin/xcrun", "--show-sdk-path"],
                              capture_output=True, text=True).stdout.strip()
        if sdk:
            cmd += ["-isysroot", sdk]
        # Do not add -Wl,-no_uuid: dyld does not load a binary without an LC_UUID load
        # command. content_digest() masks the UUID when comparing builds instead.
    embree_root = _embree_root()
    if embree_root is not None:
        # The install name of the Embree dylib is @rpath-relative, so the binary needs the
        # rpath to load
        cmd += ["-I" + str(embree_root / "include"), str(MC_SRC),
                "-L" + str(embree_root / "lib"), "-Wl,-rpath," + str(embree_root / "lib"),
                "-lembree4", "-o", str(out_path)]
        return cmd
    pkg_c, pkg_l = [], []
    for probe, sink in ((["--cflags"], pkg_c), (["--libs"], pkg_l)):
        r = subprocess.run(["pkg-config"] + probe + ["embree4"], capture_output=True, text=True)
        if r.returncode == 0:
            sink.extend(r.stdout.split())
    if pkg_c:
        cmd += pkg_c
    else:
        for inc in ("/usr/local/include", "/opt/homebrew/include", "/usr/include"):
            if (Path(inc) / "embree4" / "rtcore.h").is_file():
                cmd += ["-I" + inc]
                break
    cmd += [str(MC_SRC)]
    if pkg_l:
        cmd += pkg_l
    else:
        for lib in ("/usr/local/lib", "/opt/homebrew/lib"):
            if Path(lib).is_dir():
                cmd += ["-L" + lib]
        cmd += ["-lembree4"]
    cmd += ["-o", str(out_path)]
    return cmd


def build_mc_ref_pp(out_path):
    """Compile mc_ref_pp.cpp and smoke-test the result.

    Parameters
    ----------
    out_path : str or Path
        Output binary.

    Returns
    -------
    str
        out_path.

    Raises
    ------
    SystemExit
        When the compile fails (the compiler output is printed first) or the
        smoke test fails.
    """
    cmd = _build_command(out_path, _compiler())
    _log("  mc_ref_pp: building --", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not Path(out_path).is_file():
        sys.stderr.write(r.stdout + r.stderr)
        raise SystemExit("FATAL: could not build mc_ref_pp. Install Embree 4 (headers in "
                          "<prefix>/include/embree4) or pass --mc-ref-pp /path/to/mc_ref_pp.")
    smoke_test(out_path)
    return str(out_path)


# ---- smoke test: the binary must load and run, not only link ----
# Geometry: a small launch triangle at z = 0 (normal +z, centroid at the origin) under a 2 x 2
# square at height 1 (two triangles, normal -z). Rays leave from the launch-face centroid, so
# the row sum estimates the view factor from a point to a parallel rectangle, here four 1 x 1
# rectangles each with a corner above the point:
#   F = 4 (1/(2 pi)) [A/sqrt(1+A^2) atan(B/sqrt(1+A^2)) + B/sqrt(1+B^2) atan(A/sqrt(1+B^2))]
# with A = B = 1, F = 0.55413.
SMOKE_NRAYS = 20000
SMOKE_TOL = 2e-3      # absolute tolerance on SumF


def _smoke_expected():
    """Closed-form view factor of the smoke geometry (about 0.55413)."""
    import math
    A = B = 1.0
    q = (A / math.sqrt(1 + A * A) * math.atan(B / math.sqrt(1 + A * A))
         + B / math.sqrt(1 + B * B) * math.atan(A / math.sqrt(1 + B * B))) / (2 * math.pi)
    return 4 * q


def _write_smoke_inputs(work):
    """Write the smoke mesh, a tmax.bin of 100 K and a face list holding face 0.

    Parameters
    ----------
    work : str or Path
        Directory for the files.

    Returns
    -------
    ply, tmax, fl : Path
        smoke.ply (binary PLY, double vertices, 3 faces), smoke_tmax.bin and
        smoke_faces.txt.
    """
    import struct
    V = [(-0.01, -0.01, 0.0), (0.02, -0.01, 0.0), (-0.01, 0.02, 0.0),
         (-1.0, -1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0)]
    F = [(0, 1, 2), (3, 5, 4), (3, 6, 5)]
    hdr = ("ply\nformat binary_little_endian 1.0\n"
           f"element vertex {len(V)}\nproperty double x\nproperty double y\nproperty double z\n"
           f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
    ply = Path(work) / "smoke.ply"
    with open(ply, "wb") as fh:
        fh.write(hdr.encode())
        for v in V:
            fh.write(struct.pack("<3d", *v))
        for f in F:
            fh.write(struct.pack("<B3i", 3, *f))
    tmax = Path(work) / "smoke_tmax.bin"
    tmax.write_bytes(struct.pack("<i", len(F)) + struct.pack(f"<{len(F)}f", *([100.0] * len(F))))
    fl = Path(work) / "smoke_faces.txt"
    fl.write_text("0\n")
    return ply, tmax, fl


def smoke_test(binary):
    """Run a referee binary on the closed-form geometry and check its output.

    The run uses 20,000 rays, offset 1e-4 m, keps 0.2 and min_hits 1. It must
    exit 0, print one row for face 0 with |SumF - F| <= 2e-3 and
    |SumF + F_sky - 1| <= 2e-4, report zero back-face hits with the cull on, and
    write one 24-byte record for face 0 with partners 1 and 2 whose values sum to
    SumF within 2e-4.

    Parameters
    ----------
    binary : str or Path
        Binary under test.

    Returns
    -------
    float
        SumF of face 0.

    Raises
    ------
    SystemExit
        When any check fails (the tail of the binary's output is printed first).
    """
    import struct
    import tempfile
    with tempfile.TemporaryDirectory(prefix="mc_ref_pp_smoke_") as work:
        ply, tmax, fl = _write_smoke_inputs(work)
        outb = Path(work) / "smoke_out.bin"
        # The two facing plates are in a local frame, wound to face each other, so the
        # engine's orientation rule does not apply. The raw winding is traced, and
        # test_mc_ref_pp_orientation.py checks the orientation instead.
        env = dict(os.environ, PTM_PP_ORIENT="raw")
        r = subprocess.run([str(binary), str(ply), str(tmax), str(fl), str(SMOKE_NRAYS),
                            "1e-4", "0.2", "1", str(outb)],
                           capture_output=True, text=True, timeout=120, env=env)
        why = None
        if r.returncode != 0:
            why = f"exit status {r.returncode} (a dyld load failure exits before main)"
        rows = [ln.split() for ln in r.stdout.splitlines() if ln and not ln.startswith("#")]
        if why is None and (len(rows) != 1 or rows[0][0] != "0"):
            why = f"expected one stdout row for face 0, got {rows!r}"
        if why is None:
            sumf, fsky = float(rows[0][1]), float(rows[0][2])
            want = _smoke_expected()
            if abs(sumf - want) > SMOKE_TOL:
                why = f"SumF {sumf:.5f} vs closed form {want:.5f} (tol {SMOKE_TOL})"
            elif abs(sumf + fsky - 1.0) > 2e-4:
                why = f"SumF + F_sky = {sumf + fsky:.5f}, expected 1 (no occluders here)"
            elif "BACKFACE summary: cull=ON  0 back-side hits" not in r.stderr:
                why = "back-face hits reported on a correctly wound mesh"
        if why is None:
            raw = outb.read_bytes() if outb.is_file() else b""
            if len(raw) != 8 + 2 * 8:
                why = f"output record is {len(raw)} B, expected 24 (src, nnz=2, 2 partners)"
            else:
                src, nnz = struct.unpack("<2i", raw[:8])
                parts = [struct.unpack("<if", raw[8 + 8 * k:16 + 8 * k]) for k in range(2)]
                ids = sorted(p[0] for p in parts)
                fsum = sum(p[1] for p in parts)
                if src != 0 or nnz != 2 or ids != [1, 2] or abs(fsum - sumf) > 2e-4:
                    why = (f"output record src={src} nnz={nnz} partners={ids} "
                           f"sum={fsum:.5f} vs SumF {sumf:.5f}")
        if why is not None:
            sys.stderr.write(r.stdout[-2000:] + r.stderr[-2000:])
            raise SystemExit(f"FATAL: mc_ref_pp smoke test failed for {binary}: {why}. "
                             "This binary must not be used (dyld-load regression check).")
    _log(f"  mc_ref_pp: smoke test PASS ({binary}): SumF {sumf:.5f} vs closed form "
         f"{want:.5f}, |err| {abs(sumf - want):.2e}")
    return sumf


def find_or_build_mc_ref_pp(explicit, work):
    """Referee binary for the tests: an explicit one, an existing one, or a fresh build.

    Candidates in order: explicit, $PTM_MC_REF_PP, the fixed path
    tools/vf_referee/mc_ref_pp. The first that is an executable file is
    smoke-tested and returned. A binary at the fixed path is used even if it is
    older than the source, so callers that need the current source use
    resolve_current(). Without a candidate the source is compiled into work.

    Parameters
    ----------
    explicit : str or None
        Path given with --mc-ref-pp.
    work : str or Path
        Directory for a fresh build.

    Returns
    -------
    str
        Path of the binary.

    Raises
    ------
    SystemExit
        When explicit is given but is not an executable file (no other binary
        is substituted), or a build or smoke test fails. An unusable
        $PTM_MC_REF_PP is skipped without a message.
    """
    if explicit and not (Path(explicit).is_file() and os.access(str(explicit), os.X_OK)):
        raise SystemExit(f"FATAL: --mc-ref-pp {explicit} is missing or not executable. "
                          "Refusing to substitute a different binary.")
    for cand in (explicit, os.environ.get("PTM_MC_REF_PP"), LEGACY_BIN):
        if cand and Path(cand).is_file() and os.access(str(cand), os.X_OK):
            _log(f"  mc_ref_pp: using existing {cand}")
            smoke_test(cand)   # an existing file can still be unloadable
            return str(cand)
    return build_mc_ref_pp(Path(work) / "mc_ref_pp")


def _source_key():
    """Cache key: the first 16 hex digits of a sha256 over the source, its local headers and the compile command.

    A change of source, header, flags or Embree location (through the command)
    gives a new key and so a new build.

    Raises
    ------
    SystemExit
        When a listed header is missing.
    """
    h = hashlib.sha256()
    h.update(MC_SRC.read_bytes())
    for hdr in MC_HEADERS:
        if not hdr.is_file():
            raise SystemExit(f"FATAL: mc_ref_pp header {hdr} is missing")
        h.update(hdr.read_bytes())
    h.update(" ".join(_build_command("<out>", _compiler())).encode())
    return h.hexdigest()[:16]


def resolve_current(cache_root=None):
    """Binary compiled from the current mc_ref_pp.cpp, built or taken from the cache.

    The cache directory is named by _source_key(), so a source or command change
    always builds anew. A cached binary is smoke-tested on every call, since a
    library it links can move or change. A new build goes to a file with the
    process id in its name and is renamed into place, so concurrent callers never
    see a partly written binary.

    Parameters
    ----------
    cache_root : str or Path, optional
        Cache directory. Default tools/vf_referee/.mc_ref_pp_cache.

    Returns
    -------
    str
        Path of the binary.

    Raises
    ------
    SystemExit
        When the build or the smoke test fails.
    """
    cache_root = Path(cache_root) if cache_root else CACHE_ROOT
    out_dir = cache_root / _source_key()
    out_path = out_dir / "mc_ref_pp"
    if out_path.is_file() and os.access(str(out_path), os.X_OK):
        # Smoke-test on every call: a cached binary stops loading if a library it links
        # (Embree, libc++) moves or changes
        smoke_test(out_path)
        return str(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_dir / f".mc_ref_pp.tmp-{os.getpid()}"
    build_mc_ref_pp(tmp_path)
    os.replace(tmp_path, out_path)   # atomic on the same filesystem
    return str(out_path)


def _md5(path):
    """md5 hex digest of a file."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


LC_UUID = 0x1b              # Mach-O load command numbers
LC_CODE_SIGNATURE = 0x1d


def content_digest(path):
    """md5 of a binary with its link-time identity bytes masked.

    The macOS linker writes a 16-byte LC_UUID that differs between two links of
    the same source and command to different output paths, so it is zeroed. On a
    signed Mach-O the code signature covers the UUID, so the signature's offset
    and size fields are zeroed and the file is cut at the signature. A file that
    is not a thin 64-bit little-endian Mach-O (for example ELF) is hashed as is.

    Parameters
    ----------
    path : str or Path
        Binary.

    Returns
    -------
    str
        md5 hex digest.
    """
    import struct
    data = bytearray(Path(path).read_bytes())
    if len(data) >= 32 and struct.unpack_from("<I", data, 0)[0] == 0xFEEDFACF:
        ncmds = struct.unpack_from("<I", data, 16)[0]
        off = 32
        sig_off = None
        for _ in range(ncmds):
            cmd, size = struct.unpack_from("<II", data, off)
            if cmd == LC_UUID:
                data[off + 8:off + 24] = b"\0" * 16
            elif cmd == LC_CODE_SIGNATURE:
                sig_off = struct.unpack_from("<I", data, off + 8)[0]
                data[off + 8:off + 16] = b"\0" * 8
            off += size
        if sig_off:
            del data[sig_off:]
    return hashlib.md5(bytes(data)).hexdigest()


def verify_or_refuse(candidate=None, fresh=None):
    """Check that an existing binary matches a build of the current source.

    Parameters
    ----------
    candidate : str or Path, optional
        Binary to check. Default the fixed path tools/vf_referee/mc_ref_pp.
    fresh : str, optional
        Current build. Default resolve_current().

    Raises
    ------
    SystemExit
        When candidate exists and its content_digest() differs from that of the
        current build. The message names both files and the --replace command.
        A missing candidate passes.
    """
    candidate = Path(candidate) if candidate else LEGACY_BIN
    if not candidate.is_file():
        return
    fresh = fresh or resolve_current()
    if content_digest(candidate) == content_digest(fresh):
        return
    raise SystemExit(
        f"FATAL: {candidate} does not match a fresh compile of {MC_SRC.name}.\n"
        f"  stale on-disk binary : content md5 {content_digest(candidate)}  ({candidate})\n"
        f"  fresh compile        : content md5 {content_digest(fresh)}  ({fresh})\n"
        "This binary predates a merged source fix and MUST NOT be used for a "
        "production sweep. Rebuild it with:\n"
        f"  python3 {Path(__file__).resolve()} --replace\n"
        "or delete it -- every caller in this repository now resolves a "
        "guaranteed-fresh binary through this module and does not need the "
        "fixed path to exist."
    )


def main():
    """Command-line entry: resolve, compare or replace the binary, or run the self-test."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replace", action="store_true",
                     help="overwrite the legacy fixed path (tools/vf_referee/mc_ref_pp) "
                          "with the fresh binary, after building/verifying it")
    ap.add_argument("--check-only", action="store_true",
                     help="exit 0/1 only; do not print the resolved path")
    ap.add_argument("--self-test", action="store_true",
                     help="dyld-load regression check: build into two fresh directories, run "
                          "the closed-form smoke test on both, and require equal content "
                          "digests (LC_UUID masked). Uses no cache; exit 0 on PASS.")
    a = ap.parse_args()

    if a.self_test:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="mc_ref_pp_selftest_") as work:
            bins = []
            for k in (1, 2):
                d = Path(work) / f"build{k}"
                d.mkdir()
                bins.append(build_mc_ref_pp(d / f"mc_ref_pp_{k}"))   # smoke-tests each
            raw = [_md5(b) for b in bins]
            cd = [content_digest(b) for b in bins]
            _log(f"  self-test: raw md5 {raw[0]} / {raw[1]} "
                 f"({'equal' if raw[0] == raw[1] else 'DIFFER (LC_UUID only, expected)'})")
            _log(f"  self-test: content md5 {cd[0]} / {cd[1]}")
            if cd[0] != cd[1]:
                raise SystemExit("FATAL: two compiles of the same source differ beyond "
                                 "LC_UUID; the staleness guard would cry wolf.")
            otool = subprocess.run(["otool", "-L", bins[0]], capture_output=True, text=True) \
                if sys.platform == "darwin" else None
            if otool is not None:
                emb = [ln.strip() for ln in otool.stdout.splitlines() if "embree" in ln]
                _log(f"  self-test: links {emb}")
        _log("  self-test: PASS")
        return

    fresh = resolve_current()
    if a.replace:
        old_md5 = _md5(LEGACY_BIN) if LEGACY_BIN.is_file() else None
        shutil.copy2(fresh, LEGACY_BIN)
        os.chmod(LEGACY_BIN, 0o755)
        _log(f"  mc_ref_pp: replaced {LEGACY_BIN} "
             f"(was {old_md5 or 'absent'}, now {_md5(LEGACY_BIN)})")
    else:
        verify_or_refuse(fresh=fresh)

    if not a.check_only:
        print(fresh)


if __name__ == "__main__":
    main()
