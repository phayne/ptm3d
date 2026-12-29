#!/usr/bin/env python3
"""Bank and verify PTM3D validation baselines by exact byte comparison.

The suite runs a set of arms (configurations defined in
scripts/validation_arms.json) and compares the md5 of every file under each
run's statistics/ directory with a banked reference. There is no tolerance:
one differing byte is a mismatch. The procedure is described in
docs/dev/validation-baselines.md.

Subcommands:
  run          run the arms into a run root, building the shared view-factor
               inputs first if absent, and check each arm's log for the
               dispatch path the arm exists to cover
  bank         digest finished runs into a manifest that also records the
               engine commit, binary md5, CMake flags, linked libraries,
               thread counts, config md5s and each arm's recipe. With
               --bank-dir the output bytes are copied into a protected bank.
  verify       re-run the banked arms (--rerun) or take named run
               directories (--arm NAME=RUNDIR), report provenance differences,
               then compare bytes with the manifest. A banked run directory is
               rejected, since it always matches its own manifest. A reference
               config that changed counts as a mismatch.
  equivalence  compare the statistics of two finished runs

Exit codes: 0 = every compared file matches, 1 = a mismatch, a failed arm, or
a missing input or run directory, 2 = a usage error or a rejected request (for
example a run directory inside a bank).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

# Every file under `statistics/` is compared, including the `_raw/`
# subdirectory written by output.write_raw_stats, except these names, whose
# bytes vary from run to run.
SKIP_NAMES = {
    "provenance.txt",   # records wall-clock time and the invoking command
    "manifest.json",    # written afterwards by ptm_qa.py
    ".DS_Store",
}

#: Manifest schema. Version 2 added `binaries[*].build_flags`, version 3
#: `arms[*].recipe` and the top-level `inputs`, which `verify --rerun` needs.
MANIFEST_SCHEMA = "ptm3d-validation-baseline/3"
SUITE_SCHEMA = "ptm3d-validation-suite/1"

#: Marker file written into every bank this tool creates. A directory holding
#: it (with DO_NOT_DELETE_MARKER in its text) is a bank. `run` and
#: `verify --rerun` exit with an error rather than write runs or inputs
#: inside it, and `verify` rejects a run directory inside it.
DO_NOT_DELETE = "DO-NOT-DELETE.md"
DO_NOT_DELETE_MARKER = "PTM3D VALIDATION BASELINE BANK"


class SuiteError(RuntimeError):
    """An arm did not run correctly, or its inputs are absent or wrong.

    Exits 1, while a ValueError (a usage error or a rejected request) exits 2,
    so that a failed suite is not read as a mistyped command.
    """


def md5_file(path: str) -> str:
    """MD5 hex digest of a file."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_run(run_dir: str, subdir: str = "statistics") -> dict:
    """Digest every comparable file under one subdirectory of a run.

    The walk is recursive, so ``statistics/_raw/`` is included. Files named in
    SKIP_NAMES are left out.

    Parameters
    ----------
    run_dir : str
        Run output directory.
    subdir : str, optional
        Subdirectory to digest. Default ``"statistics"``.

    Returns
    -------
    dict
        ``{path relative to run_dir: {"md5": str, "bytes": int}}``.

    Raises
    ------
    FileNotFoundError
        If the subdirectory is absent or holds no comparable file.
    """
    root = os.path.join(run_dir, subdir)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"no '{subdir}/' directory under {run_dir}")
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            if name in SKIP_NAMES:
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, run_dir)
            out[rel] = {"md5": md5_file(full), "bytes": os.path.getsize(full)}
    if not out:
        raise FileNotFoundError(f"{root} contains no comparable files")
    return out


def build_flags(binary: str) -> dict:
    """CMake cache variables of the build that produced a binary.

    These settings change the generated code without any source change.
    ``PTM_ARCH_NATIVE`` alone changes output bytes, so a byte comparison
    across builds configured differently is no test of the source. The
    values are read from ``CMakeCache.txt`` in the parent of the binary's
    directory (``<build>/bin/<exe>`` gives ``<build>/CMakeCache.txt``).

    Parameters
    ----------
    binary : str
        Engine executable.

    Returns
    -------
    dict
        ``{"_cmake_cache": path, VAR: value, ...}`` for CMAKE_BUILD_TYPE,
        PTM_ARCH_NATIVE, PTM_ENABLE_GPU, GPU_BACKEND, PTM_USE_VTK_READER,
        BUILD_SHARED_LIBS, CMAKE_CXX_COMPILER and CMAKE_CXX_FLAGS. Variables
        not in the cache are listed under ``_absent_from_cache``. A cache that
        is absent or unreadable gives an ``_error`` entry.
    """
    # <build>/bin/ptm_thermal_sim -> <build>/CMakeCache.txt
    build_dir = os.path.dirname(os.path.dirname(os.path.abspath(binary)))
    cache = os.path.join(build_dir, "CMakeCache.txt")
    wanted = ("CMAKE_BUILD_TYPE", "PTM_ARCH_NATIVE", "PTM_ENABLE_GPU",
              "GPU_BACKEND", "PTM_USE_VTK_READER", "BUILD_SHARED_LIBS",
              "CMAKE_CXX_COMPILER", "CMAKE_CXX_FLAGS")
    out = {"_cmake_cache": cache}
    if not os.path.exists(cache):
        out["_error"] = ("no CMakeCache.txt beside the binary; build flags are "
                         "UNRECORDED for this arm")
        return out
    try:
        with open(cache, errors="replace") as fh:
            for line in fh:
                name, sep, rest = line.partition(":")
                if not sep or "=" not in rest:
                    continue
                if name in wanted:
                    out[name] = rest.split("=", 1)[1].strip()
    except OSError as exc:
        out["_error"] = f"could not read {cache}: {exc}"
    missing = [k for k in wanted if k not in out]
    if missing:
        out["_absent_from_cache"] = missing
    return out


def rpath_dirs(binary: str) -> list:
    """LC_RPATH search paths stored in a binary, with loader paths expanded.

    ``otool -L`` lists the project's own libraries as ``@rpath/<name>``, and
    these paths are needed to find them. With ``BUILD_SHARED_LIBS=ON`` most of
    the engine lives in such libraries, so a change confined to one leaves the
    executable's md5 unchanged.

    Parameters
    ----------
    binary : str
        Mach-O executable.

    Returns
    -------
    list of str
        Directories, with ``@loader_path`` and ``@executable_path`` replaced
        by the binary's directory. Empty if ``otool -l`` fails.
    """
    dirs = []
    try:
        out = subprocess.run(["otool", "-l", binary], capture_output=True,
                             text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return dirs
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if "LC_RPATH" not in line:
            continue
        for j in range(i, min(i + 6, len(lines))):
            m = re.search(r"path (.+?) \(offset", lines[j])
            if not m:
                continue
            p = m.group(1)
            p = p.replace("@loader_path", os.path.dirname(os.path.abspath(binary)))
            p = p.replace("@executable_path", os.path.dirname(os.path.abspath(binary)))
            dirs.append(p)
            break
    return dirs


def text_digest(path: str) -> str:
    """MD5 of a library's ``__TEXT,__text`` section, the executable code.

    Two builds of the same source in different directories give libraries
    that differ in the LC_UUID and in an LC_RPATH holding the build directory.
    The code section does not depend on the build directory, so this digest
    separates "same code built elsewhere" from "different code". The
    whole-file md5 is recorded beside it.

    Parameters
    ----------
    path : str
        Mach-O library.

    Returns
    -------
    str
        Hex digest of the section bytes as listed by ``otool -s``, or ``""``
        when otool fails or lists no bytes.
    """
    try:
        out = subprocess.run(["otool", "-s", "__TEXT", "__text", path],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return ""
    h = hashlib.md5()
    n = 0
    for line in out.splitlines():
        parts = line.split()
        # Lines read "<address> <byte> <byte> ...". The address column moves
        # with the section layout, not with the code, so it is dropped.
        if len(parts) < 2 or not re.fullmatch(r"[0-9a-f]{8,16}", parts[0]):
            continue
        body = parts[1:]
        if not all(re.fullmatch(r"[0-9a-f]{2}", p) for p in body):
            continue
        h.update("".join(body).encode())
        n += 1
    # md5("") would compare equal between two libraries that could not be read.
    return h.hexdigest() if n else ""


def linked_libraries(binary: str) -> dict:
    """Digest every dynamic library a binary links.

    A dynamic library can change results while the engine binary stays the
    same. A different Embree build, for example, moves lunar temperatures by
    about 0.009 K. Libraries listed as ``@rpath/...`` are found through the
    binary's LC_RPATH entries (`rpath_dirs`).

    Parameters
    ----------
    binary : str
        Engine executable.

    Returns
    -------
    dict
        ``{name as listed by otool -L: {"resolved": path, "md5": str or None,
        "bytes": int, "text_md5": str}}``. ``md5`` is None, with no other
        digest, for a library that cannot be found (system frameworks among
        them). ``{"_error": message}`` if ``otool -L`` fails.
    """
    libs = {}
    try:
        out = subprocess.run(["otool", "-L", binary], capture_output=True,
                             text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"_error": f"otool failed: {exc}"}
    search = rpath_dirs(binary)
    for line in out.splitlines()[1:]:
        path = line.strip().split(" (compatibility")[0].strip()
        if not path:
            continue
        real = os.path.realpath(path)
        if not os.path.exists(real) and path.startswith("@rpath/"):
            leaf = path[len("@rpath/"):]
            for d in search:
                cand = os.path.join(d, leaf)
                if os.path.exists(cand):
                    real = os.path.realpath(cand)
                    break
        entry = {"resolved": real}
        if os.path.exists(real):
            entry["md5"] = md5_file(real)
            entry["bytes"] = os.path.getsize(real)
            entry["text_md5"] = text_digest(real)
        else:
            # Framework entries, and any @rpath the LC_RPATH list cannot reach.
            entry["md5"] = None
        libs[path] = entry
    return libs


def engine_sha_from_runs(run_dirs) -> str:
    """Engine commit recorded in the runs' ``provenance.txt`` files.

    The commit is set when the engine is built (``PTM_BUILD_GIT_SHA``), so it
    names the code that produced the runs, which the repository HEAD at
    banking time may not.

    Parameters
    ----------
    run_dirs : iterable of str
        Run directories. Those without ``provenance.txt`` are skipped.

    Returns
    -------
    str
        The ``engine_git_sha`` value, or ``""`` when no run records one.

    Raises
    ------
    ValueError
        If the runs record different commits.
    """
    seen = {}
    for run_dir in run_dirs:
        prov = os.path.join(run_dir, "provenance.txt")
        if not os.path.exists(prov):
            continue
        for line in open(prov, errors="replace"):
            if line.startswith("engine_git_sha="):
                seen.setdefault(line.split("=", 1)[1].strip(), []).append(run_dir)
    if not seen:
        return ""
    if len(seen) > 1:
        raise ValueError(
            "the arms were not all produced by one engine -- provenance.txt "
            f"reports {', '.join(f'{k} ({len(v)} arm(s))' for k, v in seen.items())}. "
            "Re-run them on a single binary; a mixed manifest blesses nothing.")
    return next(iter(seen))


def run_threads(run_dir: str) -> dict:
    """Thread count a run executed with, from its ``provenance.txt``.

    Several OpenMP reductions in the solver and in the statistics sum in
    thread-partition order, so the same binary and config write different
    bytes at different thread counts.

    Parameters
    ----------
    run_dir : str
        Run output directory.

    Returns
    -------
    dict
        ``omp_max_threads`` and ``omp_num_threads_env`` as recorded (strings),
        or ``{}`` without ``provenance.txt``.
    """
    prov = os.path.join(run_dir, "provenance.txt")
    out = {}
    if not os.path.exists(prov):
        return out
    for line in open(prov, errors="replace"):
        for key in ("omp_max_threads", "omp_num_threads_env"):
            if line.startswith(key + "="):
                out[key] = line.split("=", 1)[1].strip()
    return out


def git_sha(repo: str) -> str:
    """HEAD commit of a repository, or ``"unknown"`` if git fails."""
    git = "/Library/Developer/CommandLineTools/usr/bin/git"
    git = git if os.path.exists(git) else "git"
    try:
        return subprocess.run([git, "-C", repo, "rev-parse", "HEAD"],
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _binary_records(paths) -> dict:
    """Provenance records of the engine binaries, keyed by build directory.

    The key is the name of the binary's grandparent directory
    (``build_gpu/bin/ptm_thermal_sim`` gives ``build_gpu``). Warns when the
    build flags cannot be read.

    Parameters
    ----------
    paths : list of str
        Engine executables.

    Returns
    -------
    dict
        ``{key: {"path", "md5", "build_flags", "libraries"}}``.

    Raises
    ------
    ValueError
        If two binaries give the same key, so that one record would replace
        the other.
    """
    out = {}
    for path in paths:
        key = os.path.basename(os.path.dirname(os.path.dirname(path))) or path
        if key in out:
            raise ValueError(
                f"two --binary arguments both key to {key!r} "
                f"({out[key]['path']} and {path}); rename a build directory or "
                f"the manifest would silently record only one of them")
        flags = build_flags(path)
        if "_error" in flags:
            print(f"  WARNING: {key}: {flags['_error']}. A later verify cannot "
                  f"tell an ISA/build-configuration change from a physics "
                  f"change; PTM_ARCH_NATIVE alone moves bytes.")
        out[key] = {"path": path, "md5": md5_file(path),
                    "build_flags": flags,
                    "libraries": linked_libraries(path)}
    return out


# ---------------------------------------------------------------------------
# Running the arms, from the tracked suite file.
# ---------------------------------------------------------------------------

def bank_root_of(path: str):
    """Bank directory that contains a path, or None.

    A bank is a directory holding DO_NOT_DELETE whose text contains
    DO_NOT_DELETE_MARKER. The path and each of its parents are tested.

    Parameters
    ----------
    path : str
        Path to test. Symlinks are resolved first.

    Returns
    -------
    str or None
        The bank directory, or None if the path is not inside a bank.
    """
    cur = os.path.realpath(path)
    while True:
        marker = os.path.join(cur, DO_NOT_DELETE)
        if os.path.isfile(marker):
            try:
                if DO_NOT_DELETE_MARKER in open(marker, errors="replace").read():
                    return cur
            except OSError:
                pass
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent


def refuse_if_banked(path: str, what: str) -> None:
    """Raise ValueError if ``path`` lies inside a bank, which is read-only input.

    Parameters
    ----------
    path : str
        Path that is about to be written.
    what : str
        Description of the path for the message.

    Raises
    ------
    ValueError
        If ``path`` resolves to a location inside a bank.
    """
    root = bank_root_of(path)
    if root:
        raise ValueError(
            f"{what} resolves to {os.path.realpath(path)}, which is inside the "
            f"validation bank at {root}. A bank is READ-ONLY input: the "
            f"documented re-run workflow used to write over the banked runs, "
            f"which destroys the only copy of the reference the moment "
            f"something goes wrong. Point this at a scratch directory instead.")


def load_suite(path: str) -> dict:
    """Read a suite file (JSON) and raise ValueError unless its schema is SUITE_SCHEMA."""
    with open(path) as fh:
        suite = json.load(fh)
    if suite.get("schema") != SUITE_SCHEMA:
        raise ValueError(f"{path} is schema {suite.get('schema')!r}, this tool "
                         f"speaks {SUITE_SCHEMA!r}")
    return suite


def resolve_args(argv, inputs_dir: str, self_path: str = "") -> list:
    """Substitute ``{input:NAME}`` and ``{self}`` in an arm's argument list.

    The view-factor matrices are local files, so suites and manifests name
    them by placeholder and the paths are supplied at run time.

    Parameters
    ----------
    argv : list of str
        Arguments. An element equal to ``{input:NAME}`` becomes
        ``inputs_dir/NAME``, and one equal to ``{self}`` becomes ``self_path``.
    inputs_dir : str
        Directory of the shared inputs.
    self_path : str, optional
        Path of the input being built. Default ``""``.

    Returns
    -------
    list of str
        The arguments with placeholders replaced.

    Raises
    ------
    ValueError
        If an ``{input:...}`` placeholder appears and ``inputs_dir`` is empty.
    """
    out = []
    for a in argv:
        m = re.fullmatch(r"\{input:(.+)\}", a)
        if m:
            if not inputs_dir:
                raise ValueError(
                    f"argument {a!r} needs an inputs directory and none was "
                    f"given (--inputs-dir)")
            out.append(os.path.join(inputs_dir, m.group(1)))
        elif a == "{self}":
            out.append(self_path)
        else:
            out.append(a)
    return out


def check_kernels(repo: str, bodies) -> list:
    """SPICE kernels the selected arms need that are missing from a checkout.

    The kernels under ``data/kernels/{lsk,pck,spk,fk}`` are not tracked by
    git, so a fresh worktree lacks them and every arm would stop at SPICE
    initialization. The leapseconds, planetary constants, DE440s, lunar
    orientation and lunar frame kernels are always required. ``europa`` adds
    ``jup365.bsp`` and ``bennu`` adds ``sb-101955-118_long.bsp``.

    Parameters
    ----------
    repo : str
        Repository root.
    bodies : set of str
        Values of the arms' ``kernels`` field.

    Returns
    -------
    list of str
        Missing kernels as ``<kind>/<file>``.
    """
    need = [("lsk", "naif0012.tls"), ("pck", "pck00011.tpc"),
            ("spk", "de440s.bsp"), ("pck", "moon_pa_de440_200625.bpc"),
            ("fk", "moon_de440_250416.tf")]
    if "europa" in bodies:
        need.append(("spk", "jup365.bsp"))
    if "bennu" in bodies:
        need.append(("spk", "sb-101955-118_long.bsp"))
    root = os.path.join(repo, "data", "kernels")
    return [f"{s}/{n}" for s, n in need
            if not os.path.exists(os.path.join(root, s, n))]


def check_log(log_path: str, arm: dict) -> list:
    """Check from its log that an arm took the code path it exists to cover.

    A GPU arm that fell back to the CPU still writes a full statistics
    directory, and would match another arm that fell back the same way. Each
    arm therefore lists regular expressions its log must and must not match.

    Parameters
    ----------
    log_path : str
        Engine log of the arm.
    arm : dict
        Arm definition, with optional ``log_must_match`` and
        ``log_must_not_match`` lists.

    Returns
    -------
    list of str
        Problems found, empty when the log is as expected. An unreadable log
        is a problem.
    """
    try:
        text = open(log_path, errors="replace").read()
    except OSError as exc:
        return [f"cannot read the log ({exc}), so the dispatch rung is UNVERIFIED"]
    problems = []
    for pat in arm.get("log_must_match", []):
        if not re.search(pat, text):
            problems.append(f"log does NOT contain /{pat}/ — the rung this arm "
                            f"exists to cover did not engage")
    for pat in arm.get("log_must_not_match", []):
        if re.search(pat, text):
            problems.append(f"log DOES contain /{pat}/ — the arm took a "
                            f"different path than intended")
    return problems


def run_one(binary: str, repo: str, config: str, out_dir: str, extra,
            log_path: str, env=None) -> tuple:
    """Run the engine once with the repository root as working directory.

    The shipped metakernels give PATH_VALUES relative to the repository root,
    so SPICE finds the kernels only from there. The command line is written as
    the first line of the log, followed by the engine's stdout and stderr.

    Parameters
    ----------
    binary : str
        Engine executable.
    repo : str
        Repository root.
    config : str
        Config file, relative to ``repo`` or absolute.
    out_dir : str
        Value of ``--output``.
    extra : sequence of str
        Further engine arguments.
    log_path : str
        Log file to write.
    env : dict, optional
        Environment. Default: inherited.

    Returns
    -------
    tuple of (int, float)
        Exit code and wall time [s].
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    cmd = [os.path.abspath(binary), "--config", config, "--output", out_dir] + list(extra)
    t0 = time.time()
    with open(log_path, "w") as fh:
        fh.write("# " + " ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.call(cmd, cwd=repo, stdout=fh, stderr=subprocess.STDOUT,
                             env=env)
    return rc, time.time() - t0


def run_suite(suite: dict, repo: str, binary: str, run_root: str,
              inputs_dir: str, names, threads: str = "48",
              build_inputs: bool = True, engine_args=()) -> dict:
    """Run the selected arms, each into ``run_root/<name>``.

    Shared inputs that the arms load and that are absent are built first with
    the same binary, so every arm reads identical input bytes. Each arm's
    directory is deleted before it runs, its log goes to
    ``run_root/logs/<name>.log``, and a line is appended to
    ``run_root/STATUS.txt``. The first arm that exits non-zero, writes no
    statistics, or fails `check_log` stops the suite.

    Parameters
    ----------
    suite : dict
        Suite with ``arms`` and ``inputs``.
    repo : str
        Repository root (working directory of the engine).
    binary : str
        Engine executable.
    run_root : str
        Directory for the runs. Must not lie in a bank.
    inputs_dir : str
        Directory of the shared view-factor inputs. Created if absent.
    names : list of str
        Arms to run.
    threads : str, optional
        OMP_NUM_THREADS for the engine. Default ``"48"``. Empty keeps the
        inherited value.
    build_inputs : bool, optional
        Build absent inputs. Default True.
    engine_args : sequence of str, optional
        Arguments appended to every arm's command line.

    Returns
    -------
    dict
        ``{name: run directory}``.

    Raises
    ------
    ValueError
        For a run root in a bank, unknown or no arm names, or arms that need
        inputs when ``inputs_dir`` is empty.
    SuiteError
        For missing SPICE kernels, an input that is absent and cannot be built
        (undefined, ``build_inputs`` False, or the inputs directory in a bank),
        a failed input build, or a failed arm.
    """
    refuse_if_banked(run_root, "the run root")

    arms = suite["arms"]
    unknown = [n for n in names if n not in arms]
    if unknown:
        raise ValueError(f"no such arm(s) in the suite: {', '.join(unknown)} "
                         f"(it has {sorted(arms)})")
    if not names:
        raise ValueError("no arms selected, so there is nothing to run. An "
                         "empty selection must not be mistaken for a suite "
                         "that passed.")

    # The shared matrices the selected arms load, resolved before anything
    # runs, so that a missing --inputs-dir is reported before a matrix is built.
    needed_inputs = set()
    for n in names:
        for a in arms[n].get("args", []):
            m = re.fullmatch(r"\{input:(.+)\}", a)
            if m:
                needed_inputs.add(m.group(1))
    if needed_inputs and not inputs_dir:
        raise ValueError(
            f"these arms load shared view-factor matrices "
            f"({', '.join(sorted(needed_inputs))}) and no --inputs-dir was "
            f"given. Point it at an existing set (the bank's own inputs/ is "
            f"the right answer for a regression run) or at a scratch "
            f"directory to build them into.")
    if inputs_dir and not os.path.isdir(inputs_dir):
        # Created only outside a bank. An input built into a bank would be
        # taken by every later run as the banked reference.
        root = bank_root_of(inputs_dir)
        if root:
            raise SuiteError(
                f"{inputs_dir} does not exist, and it is inside the bank at "
                f"{root}. A bank is READ-ONLY input; this bank has no inputs/ "
                f"to load, so it cannot referee an arm that loads one. Repair "
                f"the bank deliberately, or point --inputs-dir at a scratch "
                f"directory and accept that its matrices are rebuilds.")
        os.makedirs(inputs_dir, exist_ok=True)
    os.makedirs(run_root, exist_ok=True)

    bodies = {arms[n].get("kernels") for n in names} - {None}
    missing = check_kernels(repo, bodies)
    if missing:
        raise SuiteError(
            "this checkout has no SPICE kernels: missing " +
            ", ".join(missing) + f" under {repo}/data/kernels.\n"
            "data/kernels/{lsk,pck,spk,fk} is gitignored, so a fresh worktree "
            "never has them and every arm dies with 'FATAL: SPICE "
            "initialization failed'. Link them from a checkout that does:\n"
            f"    python3 {repo}/scripts/fetch_kernels.py "
            f"--link-from <a checkout with kernels>\n"
            "(that verifies every pinned sha256 before it links), or download "
            "them with the same script and no --link-from.")

    env = dict(os.environ)
    if threads:
        env["OMP_NUM_THREADS"] = str(threads)

    # Absent shared view-factor matrices are built once with this binary, so
    # that every arm below loads identical input bytes.
    for name in sorted(needed_inputs):
        spec = suite.get("inputs", {}).get(name)
        if spec is None:
            raise SuiteError(f"arm arguments reference input {name!r} which "
                             f"the suite does not define")
        dest = os.path.join(inputs_dir, name)
        if os.path.exists(dest):
            print(f"[input] {name}: present ({os.path.getsize(dest)} bytes, "
                  f"md5 {md5_file(dest)[:10]}) — reused, not rebuilt")
            continue
        if not build_inputs:
            raise SuiteError(f"input {name} is absent from {inputs_dir} and "
                             f"--no-build-inputs was given")
        # A rebuilt matrix is not the banked one, so a bank missing an input is
        # not filled in here. SuiteError (exit 1): the request is valid and the
        # reference is incomplete.
        root = bank_root_of(dest)
        if root:
            raise SuiteError(
                f"input {name} is missing from the bank at {root}, and a bank "
                f"is READ-ONLY input: building a replacement into it would "
                f"silently promote a rebuilt view-factor matrix to the "
                f"reference, and every later run would 'reuse' it as if it "
                f"had been blessed. Repair the bank deliberately, or point "
                f"--inputs-dir at a scratch directory and accept that the "
                f"matrix is a rebuild.")
        print(f"[input] {name}: BUILDING with this binary")
        scratch = os.path.join(run_root, "_inputbuild_" + name)
        shutil.rmtree(scratch, ignore_errors=True)
        rc, secs = run_one(binary, repo, spec["config"], scratch,
                           resolve_args(spec["args"], inputs_dir, dest),
                           os.path.join(run_root, "logs",
                                        f"_inputbuild_{name}.log"), env)
        if rc != 0 or not os.path.exists(dest):
            raise SuiteError(f"building input {name} failed (rc={rc}); see "
                             f"{run_root}/logs/_inputbuild_{name}.log")
        print(f"[input] {name}: built in {secs:.0f}s, "
              f"md5 {md5_file(dest)[:10]}")

    made = {}
    status = os.path.join(run_root, "STATUS.txt")
    for name in names:
        arm = arms[name]
        out = os.path.join(run_root, name)
        refuse_if_banked(out, f"the output directory for arm {name}")
        shutil.rmtree(out, ignore_errors=True)
        log = os.path.join(run_root, "logs", name + ".log")
        # engine_args are appended to every arm, for example
        # --engine-arg=--seed-indirect --engine-arg=off.
        rc, secs = run_one(binary, repo, arm["config"], out,
                           resolve_args(arm.get("args", []), inputs_dir) + list(engine_args),
                           log, env)
        try:
            nfiles = len(digest_run(out))
        except FileNotFoundError:
            # No statistics, counted as zero so that the STATUS line for this
            # arm is still written before the failure is raised.
            nfiles = 0
        problems = ([f"engine returned {rc}"] if rc else []) + \
                   ([] if nfiles else ["wrote NO statistics files"]) + \
                   check_log(log, arm)
        with open(status, "a") as fh:
            fh.write(f"{name}\trc={rc}\t{secs:.0f}s\t{nfiles} files\t"
                     f"{'OK' if not problems else 'FAILED'}\n")
        if problems:
            for p in problems:
                print(f"  FAIL {name}: {p}")
            raise SuiteError(f"arm {name} did not run correctly; see {log}")
        print(f"  ran {name}: {secs:.0f}s, {nfiles} files")
        made[name] = out
    return made


def cmd_run(args: argparse.Namespace) -> int:
    """Run the arms named by ``--arm``, or else those of ``--group``. Returns 0 when all ran."""
    suite = load_suite(args.suite)
    names = args.arm or [n for n, a in suite["arms"].items()
                         if args.group in ("all", a.get("group"))]
    print(f"binary {args.binary}  md5 {md5_file(args.binary)}")
    print(f"repo   {args.repo}")
    print(f"arms   {len(names)}: {', '.join(names)}")
    if args.engine_arg:
        print(f"engine args appended to every arm: {' '.join(args.engine_arg)}")
    run_suite(suite, args.repo, args.binary, args.run_root, args.inputs_dir,
              names, args.threads, not args.no_build_inputs, args.engine_arg)
    print(f"\nAll {len(names)} arm(s) ran. Run root: {args.run_root}")
    return 0


def copy_run_into_bank(run_dir: str, dest: str) -> None:
    """Copy one arm's output into the bank and verify the copy.

    ``statistics/`` and, when present, ``provenance.txt`` and ``summary.json``
    are copied to ``dest.incoming``, whose digest must equal the source's.
    Only then is an existing ``dest`` moved aside and replaced, so a failed
    copy leaves the previous bank whole, and files the new run lacks do not
    survive from the old one.

    Parameters
    ----------
    run_dir : str
        Finished run directory.
    dest : str
        Bank directory of the arm, ``<bank>/runs/<arm>``.

    Raises
    ------
    ValueError
        If the copy does not digest the same as its source.
    FileNotFoundError
        If the run has no comparable statistics (`digest_run`).
    """
    staged = dest + ".incoming"
    shutil.rmtree(staged, ignore_errors=True)
    os.makedirs(staged, exist_ok=True)
    shutil.copytree(os.path.join(run_dir, "statistics"),
                    os.path.join(staged, "statistics"))
    for side in ("provenance.txt", "summary.json"):
        src = os.path.join(run_dir, side)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(staged, side))
    if digest_run(staged) != digest_run(run_dir):
        shutil.rmtree(staged, ignore_errors=True)
        raise ValueError(f"the copy of {run_dir} into {dest} does not digest "
                         f"the same as its source; do not bank it")
    if os.path.exists(dest):
        retired = dest + ".superseded"
        shutil.rmtree(retired, ignore_errors=True)
        os.rename(dest, retired)
    os.rename(staged, dest)
    shutil.rmtree(dest + ".superseded", ignore_errors=True)


def write_do_not_delete(bank_dir: str, tag: str, manifests) -> None:
    """Write the bank's DO-NOT-DELETE.md naming the tag and its manifests."""
    with open(os.path.join(bank_dir, DO_NOT_DELETE), "w") as fh:
        fh.write(f"""# {DO_NOT_DELETE_MARKER} — DO NOT DELETE

This directory is the **named validation baseline** `{tag}` that
`docs/dev/validation-baselines.md` section 2.1 resolves to. It is the reference a
byte-identity regression compares against; deleting it does not free a cache,
it removes the project's only executable regression gate.

Manifest(s) here: {', '.join(os.path.basename(m) for m in manifests)}

It holds, per arm, the actual banked output bytes under `runs/<arm>/` and the
shared view-factor matrices under `inputs/`, so the bank is self-contained and
a comparison against it needs nothing else that might have moved.

Written by `scripts/ptm_validate_baseline.py bank`, {datetime.now(timezone.utc)
    .isoformat(timespec='seconds')}.

⛔ **Never delete without Paul's explicit word.** The previous bank
(`postmerge-baseline-2026-08-24`, at `<workdir>/postmerge_2026-08-24/`)
was removed in a routine disk cleanup on 2026-09-03 because nothing on disk
said it was load-bearing, and with it went the corrected `crater80N_sparse.vf`
that its GPU arms consumed. This file exists so that cannot happen silently
again: `ptm_validate_baseline.py` also refuses to WRITE anywhere beneath a
directory carrying this marker.
""")


def cmd_bank(args: argparse.Namespace) -> int:
    """Digest finished runs into a baseline manifest.

    For each ``--arm NAME=RUNDIR`` the run's thread count and file digests
    are recorded, and with ``--suite`` its recipe. With ``--bank-dir`` the
    output is first copied to ``<bank>/runs/<arm>`` (`copy_run_into_bank`)
    and the files in ``--inputs-dir`` to ``<bank>/inputs/``, and the bank's
    DO-NOT-DELETE.md is written. Without it the manifest points at the run
    directories themselves, with a warning. Also records each
    ``--config NAME=PATH`` md5, the engine binaries (`_binary_records`) and
    the engine commit, taken from the runs' ``provenance.txt`` or, with a
    warning, from the repository HEAD. ``--out`` is relative to the bank
    directory when one is given.

    Returns
    -------
    int
        0 on success. 2 for a malformed ``--arm`` or ``--config`` or an arm
        not in the suite. 1 when an input copy does not match its source.
        Exceptions from the helpers (a failed arm copy, runs from different
        engines, two binaries with one key) reach `main`, which maps them to
        exit codes.
    """
    suite = load_suite(args.suite) if args.suite else None
    bank_dir = os.path.abspath(args.bank_dir) if args.bank_dir else None
    if bank_dir:
        os.makedirs(os.path.join(bank_dir, "runs"), exist_ok=True)

    arms = {}
    for spec in args.arm:
        if "=" not in spec:
            print(f"ERROR: --arm expects NAME=RUNDIR, got {spec!r}", file=sys.stderr)
            return 2
        name, run_dir = spec.split("=", 1)
        threads = run_threads(run_dir)
        source = os.path.abspath(run_dir)
        if bank_dir:
            dest = os.path.join(bank_dir, "runs", name)
            copy_run_into_bank(run_dir, dest)
            banked_dir = dest
        else:
            banked_dir = source
            print(f"  WARNING: {name} is banked by reference to {source}, "
                  f"which nothing protects. Pass --bank-dir to copy the bytes "
                  f"into the bank; a manifest whose run directories get "
                  f"cleaned up is a manifest that blesses nothing.")
        arms[name] = {"run_dir": banked_dir,
                      "source_run_dir": source,
                      "threads": threads,
                      "files": digest_run(banked_dir)}
        if suite is not None:
            if name not in suite["arms"]:
                print(f"ERROR: arm {name!r} is not in {args.suite} "
                      f"(it has {sorted(suite['arms'])}). A banked arm with no "
                      f"recipe cannot be re-run, which is the whole point.",
                      file=sys.stderr)
                return 2
            arms[name]["recipe"] = suite["arms"][name]
        if not threads:
            print(f"  WARNING: {name} records no thread count (engine older "
                  f"than the omp_max_threads provenance key). A later verify "
                  f"cannot tell a thread-count change from a physics change.")
        print(f"  banked {name}: {len(arms[name]['files'])} files"
              f"{', ' + threads['omp_max_threads'] + ' threads' if threads.get('omp_max_threads') else ''}")

    # The shared view-factor matrices are recorded by md5 and, with a bank
    # directory, copied into it. They are not tracked by git, and an arm that
    # loads one cannot be re-run without it.
    inputs = {}
    if args.inputs_dir:
        for name in sorted(os.listdir(args.inputs_dir)):
            src = os.path.join(args.inputs_dir, name)
            if not os.path.isfile(src) or name.startswith("."):
                continue
            if bank_dir:
                os.makedirs(os.path.join(bank_dir, "inputs"), exist_ok=True)
                dst = os.path.join(bank_dir, "inputs", name)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
                if md5_file(dst) != md5_file(src):
                    print(f"ERROR: copy of input {name} into the bank does not "
                          f"match its source", file=sys.stderr)
                    return 1
                src = dst
            inputs[name] = {"path": src, "md5": md5_file(src),
                            "bytes": os.path.getsize(src)}
            print(f"  input {name}: {inputs[name]['bytes']} bytes, "
                  f"md5 {inputs[name]['md5'][:10]}")

    configs = {}
    for spec in args.config:
        if "=" not in spec:
            print(f"ERROR: --config expects NAME=PATH, got {spec!r}", file=sys.stderr)
            return 2
        name, path = spec.split("=", 1)
        configs[name] = {"path": path, "md5": md5_file(os.path.join(args.repo, path))}

    # The engine commit comes from the runs, since HEAD may have moved since
    # the binary was built.
    engine_sha = engine_sha_from_runs(a["run_dir"] for a in arms.values())
    sha_source = "provenance.txt"
    if not engine_sha:
        engine_sha = git_sha(args.repo)
        sha_source = "repository HEAD (NO provenance.txt in any arm)"
        print(f"WARNING: no arm carries a provenance.txt, so engine_git_sha "
              f"falls back to HEAD ({engine_sha[:10]}). That is the commit "
              f"checked out now, NOT necessarily the one the engine was built "
              f"from -- verify it before trusting this manifest.")

    manifest = {
        # `verify` also reads older schemas and reports what they lack.
        "schema": MANIFEST_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "baseline_tag": args.tag,
        "engine_git_sha": engine_sha,
        "engine_git_sha_source": sha_source,
        "repo_head_at_bank": git_sha(args.repo),
        "repo": os.path.abspath(args.repo),
        "bank_dir": bank_dir or "",
        "suite_file": os.path.abspath(args.suite) if args.suite else "",
        "suite_inputs": suite.get("inputs", {}) if suite else {},
        "binaries": _binary_records(args.binary),
        "configs": configs,
        "inputs": inputs,
        "notes": args.note,
        "arms": arms,
    }
    out = args.out
    if bank_dir and not os.path.isabs(out):
        out = os.path.join(bank_dir, out)
    with open(out, "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"wrote {out}  ({len(arms)} arms, "
          f"{sum(len(a['files']) for a in arms.values())} files)")
    if bank_dir:
        existing = sorted(f for f in os.listdir(bank_dir)
                          if f.startswith("baseline_manifest") and f.endswith(".json"))
        write_do_not_delete(bank_dir, args.tag,
                            [os.path.join(bank_dir, f) for f in existing])
        print(f"wrote {os.path.join(bank_dir, DO_NOT_DELETE)}")
    return 0


def resolve_verify_arms(args: argparse.Namespace, manifest: dict,
                        scratch: list) -> dict:
    """Run directories that ``verify`` compares with the manifest.

    There are two sources, and neither may be the bank itself. With
    ``--rerun`` every banked arm (or each ``--only`` arm) is run again from the
    recipe in the manifest, with the one ``--binary`` given, into
    ``--run-root`` or a new temporary directory. With ``--arm NAME=RUNDIR``
    the named directories are used. A directory that is an arm's banked copy,
    the run it was copied from, or anything inside the bank is rejected,
    since comparing the reference with itself always matches.

    The rerun thread count is ``--threads``, or else the count all arms were
    banked at, or else 48 when the manifest records none.

    Parameters
    ----------
    args : argparse.Namespace
        Options of ``verify``.
    manifest : dict
        Baseline manifest.
    scratch : list
        Receives the temporary run root, if one is created, so that the
        caller can delete it.

    Returns
    -------
    dict
        ``{arm name: run directory}``.

    Raises
    ------
    ValueError
        For both or neither of ``--arm`` and ``--rerun``, a malformed or
        rejected ``--arm``, ``--rerun`` without exactly one ``--binary`` and a
        ``--repo``, a manifest without recipes, an ``--only`` name not in the
        manifest, or banked arms with different thread counts and no
        ``--threads``. Errors of the rerun itself propagate from `run_suite`,
        and the partial run root is kept.
    SuiteError
        If a banked input on disk has a different md5 from the manifest.
    """
    # The banked copy (`run_dir`) and the run it was copied from
    # (`source_run_dir`, often still on disk after `run` then `bank`) both
    # hold the reference bytes.
    banked = {}
    for name, rec in manifest["arms"].items():
        banked[name] = {os.path.realpath(p)
                        for p in (rec.get("run_dir"), rec.get("source_run_dir"))
                        if p}
    bank_dir = manifest.get("bank_dir") or ""

    if args.arm and args.rerun:
        raise ValueError("--arm and --rerun both given; they are two different "
                         "ways to answer the same question. Pick one.")

    if args.arm:
        arms = dict(s.split("=", 1) for s in args.arm if "=" in s)
        bad = [s for s in args.arm if "=" not in s]
        if bad:
            raise ValueError(f"--arm expects NAME=RUNDIR, got {bad!r}")
        for name, run_dir in arms.items():
            real = os.path.realpath(run_dir)
            if real in banked.get(name, set()):
                raise ValueError(
                    f"--arm {name}={run_dir} IS the banked run directory (or "
                    f"the scratch run its bytes were copied from). Comparing "
                    f"it with the manifest compares the baseline with itself "
                    f"and passes unconditionally, no matter what the engine "
                    f"now does. Run the arm somewhere else and point this at "
                    f"that. (`verify --rerun` does it for you.)")
            if bank_dir and (real == os.path.realpath(bank_dir) or
                             real.startswith(os.path.realpath(bank_dir) + os.sep)):
                raise ValueError(
                    f"--arm {name}={run_dir} is inside the bank "
                    f"{bank_dir}. The bank is the reference; a run under it is "
                    f"either the reference itself or an overwrite of it.")
        return arms

    if not args.rerun:
        raise ValueError(
            "verify needs to be told WHICH runs to compare against the "
            "baseline, and it will not fall back to the baseline's own run "
            "directories.\n"
            "  Until 2026-09-05 it did exactly that: a bare `verify "
            "--manifest M` re-digested the banked runs and compared them with "
            "themselves, returning a clean verdict for every arm from "
            "any tree, at any commit. That is not a gate.\n"
            "Use one of:\n"
            "  --rerun --binary <exe> --repo <repo> [--run-root DIR]\n"
            "        run every banked arm fresh from the recipe in the "
            "manifest and compare that\n"
            "  --arm NAME=RUNDIR [--arm ...]\n"
            "        compare run directories you produced yourself")

    # --rerun: replay the manifest's own recipes.
    if not args.binary or not args.repo:
        raise ValueError("--rerun needs --binary <exe> and --repo <repo>: it "
                         "runs the engine.")
    if len(args.binary) > 1:
        raise ValueError(
            f"--rerun runs ONE engine, but {len(args.binary)} --binary "
            f"arguments were given ({', '.join(args.binary)}). Arms produced "
            f"by different binaries cannot be banked or compared together.")
    binary = args.binary[0]
    recipes = {n: r.get("recipe") for n, r in manifest["arms"].items()}
    missing = sorted(n for n, r in recipes.items() if not r)
    if missing:
        raise ValueError(
            f"this manifest (schema {manifest.get('schema')}) carries no "
            f"recipe for {len(missing)} of its arms ({', '.join(missing[:4])}"
            f"{'...' if len(missing) > 4 else ''}), so they cannot be re-run "
            f"from it. Manifests banked before schema "
            f"{MANIFEST_SCHEMA} recorded only digests. Re-run those arms "
            f"yourself and pass --arm NAME=RUNDIR, or re-bank with --suite.")
    suite = {"schema": SUITE_SCHEMA,
             "arms": recipes,
             "inputs": _suite_inputs_from_manifest(manifest, args)}
    # An --only name not in the manifest is rejected, so that a filter cannot
    # narrow the comparison to nothing.
    if args.only:
        bad = [n for n in args.only if n not in recipes]
        if bad:
            raise ValueError(
                f"--only names {', '.join(bad)}, which the manifest does not "
                f"bless (it has {sorted(recipes)}). A filter that matches "
                f"nothing would report a pass over nothing.")
    names = [n for n in sorted(recipes) if not args.only or n in args.only]

    run_root = args.run_root
    if not run_root:
        run_root = tempfile.mkdtemp(prefix="ptm_verify_")
        scratch.append(run_root)
    inputs_dir = args.inputs_dir or os.path.join(
        manifest.get("bank_dir") or "", "inputs")

    # The thread count is part of the baseline (OpenMP reductions sum in
    # thread-partition order), so a rerun defaults to the banked count.
    banked_threads = {(rec.get("threads") or {}).get("omp_max_threads")
                      for rec in manifest["arms"].values()} - {None}
    threads = args.threads or "48"
    if args.threads is None:
        if len(banked_threads) == 1:
            threads = banked_threads.pop()
            print(f"  threads  {threads} (the count these arms were banked at)")
        elif banked_threads:
            raise ValueError(
                f"the banked arms do not share one thread count "
                f"({sorted(banked_threads)}), so a rerun cannot pick one for "
                f"you. Pass --threads explicitly and expect a byte diff on "
                f"any arm banked at a different count.")
        else:
            print(f"  threads  {threads} (the manifest records none, so this "
                  f"is this tool's default and a byte diff below may be a "
                  f"thread-count difference rather than a code change)")
    print(f"RE-RUNNING {len(names)} arm(s) into {run_root}")
    print(f"  binary   {binary}  md5 {md5_file(binary)}")
    print(f"  inputs   {inputs_dir}")
    try:
        if args.engine_arg:
            print(f"engine args appended to every re-run arm: {' '.join(args.engine_arg)}")
        return run_suite(suite, args.repo, binary, run_root, inputs_dir,
                         names, threads, build_inputs=True, engine_args=args.engine_arg)
    except Exception:
        # The partial runs and logs are kept and their location printed.
        print(f"the partial run root is at {run_root} (kept)")
        if run_root in scratch:
            scratch.remove(run_root)
        raise


def _suite_inputs_from_manifest(manifest: dict, args) -> dict:
    """Input build recipes for ``verify --rerun``, after checking the input bytes.

    The rerun loads the bank's copies of the view-factor matrices (or those in
    ``--inputs-dir``), so that the comparison tests the change and not the
    matrix builder. Each input present must have the md5 the manifest
    recorded. The H-matrix file format carries no identity that would expose
    a different matrix.

    Parameters
    ----------
    manifest : dict
        Baseline manifest.
    args : argparse.Namespace
        Options of ``verify``. ``inputs_dir`` is used.

    Returns
    -------
    dict
        The manifest's ``suite_inputs``, or, when it records none,
        _DEFAULT_INPUT_RECIPES with a printed note.

    Raises
    ------
    SuiteError
        If an input on disk has a different md5 from the manifest.
    """
    inputs_dir = args.inputs_dir or os.path.join(
        manifest.get("bank_dir") or "", "inputs")
    for name, rec in manifest.get("inputs", {}).items():
        path = os.path.join(inputs_dir, name)
        if os.path.exists(path) and md5_file(path) != rec["md5"]:
            # SuiteError (exit 1): the request is valid and the reference is wrong.
            raise SuiteError(
                f"input {name} at {path} has md5 {md5_file(path)[:10]}, the "
                f"manifest banked {rec['md5'][:10]}. Loading it would compare "
                f"against a different view-factor matrix than the baseline "
                f"used; the HMAT format cannot announce that for itself.")
    # Recipes for rebuilding inputs that are absent. `run_suite` announces a
    # rebuild.
    recorded = manifest.get("suite_inputs") or {}
    if recorded:
        return recorded
    print("NOTE: this manifest records no input-build recipes, so any missing "
          "view-factor matrix would be rebuilt from this tool's own fallback "
          "table rather than from the bank. A rebuilt matrix is not the "
          "banked one; check the md5 the run prints.")
    return _DEFAULT_INPUT_RECIPES


#: Fallback input recipes for a manifest that records none, used only to
#: rebuild an input that is absent. Keep in step with the ``inputs`` of
#: scripts/validation_arms.json.
_DEFAULT_INPUT_RECIPES = {
    "crater80N_coupled.vf": {
        "config": "examples/validation/baseline_crater80N_coupled_cpu.yaml",
        "args": ["--rad-view-factor-file", "{self}"]},
    "crater80N_hmat.vf": {
        "config": "examples/validation/baseline_crater80N_gputhermal.yaml",
        "args": ["--rad-view-factor-file", "{self}", "--gpu-devices", "1"]},
    "crater80N_sparse.vf": {
        "config": "examples/validation/baseline_crater80N_radgpu.yaml",
        "args": ["--rad-view-factor-file", "{self}", "--rad-gpu-devices", "1"]},
}


def cmd_verify(args: argparse.Namespace) -> int:
    """Compare runs with a baseline manifest, file by file, after a provenance report.

    Provenance comes first. With ``--repo``, an engine commit different from
    the banked one is reported, and a reference config that is missing or has
    a different md5 counts as a mismatch. With ``--binary``, a different
    binary md5, build flags or linked-library md5 is reported (a library with
    a matching code digest is reported as built elsewhere). These binary
    differences are reported only. Then the runs from `resolve_verify_arms`
    are digested (`digest_run`) and compared with the banked md5s. An arm is
    IDENTICAL when no file differs, is missing or is extra. A thread count
    different from the banked one is reported. With
    ``--expect-differ-if-log REGEX``, an arm whose log (``<run>/../logs/<arm>.log``)
    matches REGEX must differ from the bank and is left out of the byte
    tally. An unknown arm name, an arm without statistics, and a comparison
    of zero files are mismatches. The scratch run root is deleted unless
    ``--keep`` is given or there is a mismatch.

    Returns
    -------
    int
        0 when every compared file matches, else 1.
    """
    with open(args.manifest) as fh:
        manifest = json.load(fh)

    problems = 0

    # Provenance first: a byte comparison across a changed toolchain or config
    # tests something other than the change, and the reader must see that
    # before the byte verdict.
    if not args.repo:
        print("PROVENANCE SKIPPED: no --repo given, so the reference configs "
              "were NOT checked against the banked md5s. If one of them has "
              "been edited since the baseline was cut, the byte verdict below "
              "is about a different simulation than the baseline blessed.")
    if not args.binary:
        print("PROVENANCE SKIPPED: no --binary given, so linked libraries "
              "(Embree above all) were NOT checked. An Embree ISA swap moves "
              "lunar results ~0.009 K with the engine binary unchanged.")
    if args.repo:
        sha = git_sha(args.repo)
        banked_sha = manifest.get("engine_git_sha") or "unknown"
        # provenance.txt records 10 characters of the commit and git gives 40,
        # so only the common prefix is compared.
        k = min(len(sha), len(banked_sha))
        if k == 0 or sha[:k] != banked_sha[:k]:
            print(f"PROVENANCE: engine commit differs -- banked "
                  f"{banked_sha[:10]}, now {sha[:10]}. "
                  f"That is expected when validating a change; it means a byte "
                  f"diff below needs a justification, not that the suite is broken.")
        for name, rec in manifest.get("configs", {}).items():
            path = os.path.join(args.repo, rec["path"])
            if not os.path.exists(path):
                print(f"PROVENANCE FAIL: config {rec['path']} for arm '{name}' is GONE")
                problems += 1
            elif md5_file(path) != rec["md5"]:
                print(f"PROVENANCE FAIL: config {rec['path']} CHANGED since the "
                      f"baseline was cut (banked {rec['md5'][:10]}, now "
                      f"{md5_file(path)[:10]}). The arm no longer runs the "
                      f"physics the baseline blessed -- re-cut, do not compare.")
                problems += 1

    banked_bins = manifest.get("binaries", {})
    for spec in args.binary:
        key = os.path.basename(os.path.dirname(os.path.dirname(spec))) or spec
        brec = banked_bins.get(key)
        if brec is None:
            print(f"PROVENANCE SKIPPED: --binary {spec} keys to {key!r}, which is "
                  f"not in the manifest (it has {sorted(banked_bins)}). Neither its "
                  f"linked libraries NOR its build flags were checked against "
                  f"anything -- and the key is the build DIRECTORY name, so this "
                  f"fires exactly when you compare two differently-configured "
                  f"builds, which is when the flags matter most. This build reports "
                  f"PTM_ARCH_NATIVE="
                  f"{build_flags(spec).get('PTM_ARCH_NATIVE', 'unknown')}.")
            continue
        if md5_file(spec) != brec.get("md5"):
            print(f"PROVENANCE: engine binary {key} differs -- banked "
                  f"{brec.get('md5')}, now {md5_file(spec)}.")

        # Build configuration, before the bytes. PTM_ARCH_NATIVE alone changes
        # output bytes without any source change.
        was_flags = brec.get("build_flags")
        now_flags = build_flags(spec)
        if was_flags is None:
            print(f"PROVENANCE SKIPPED for binary {key}: this manifest predates "
                  f"build-flag recording, so the ISA configuration it was cut at "
                  f"is UNKNOWN. Baselines cut before 2026-08-24 on this machine "
                  f"were built with PTM_ARCH_NATIVE=ON; the current build reports "
                  f"{now_flags.get('PTM_ARCH_NATIVE', 'unknown')}. Treat a byte "
                  f"diff below as unattributable until the baseline is re-cut.")
        else:
            for var in sorted(set(was_flags) | set(now_flags)):
                if var.startswith("_"):
                    continue
                if was_flags.get(var) != now_flags.get(var):
                    print(f"PROVENANCE: build flag {var} differs for {key} -- "
                          f"banked {was_flags.get(var)!r}, now "
                          f"{now_flags.get(var)!r}. Generated code differs, so "
                          f"byte-identity is NOT expected across it.")

        libs = linked_libraries(spec)
        for lib, was in brec.get("libraries", {}).items():
            now_lib = libs.get(lib)
            if now_lib and was.get("md5") and now_lib.get("md5") and \
                    now_lib["md5"] != was["md5"]:
                # The same code built in another directory differs only in
                # LC_UUID and LC_RPATH. Matching code digests identify that case.
                same_code = (was.get("text_md5") and now_lib.get("text_md5")
                             and was["text_md5"] == now_lib["text_md5"])
                verdict = ("SAME CODE, different build path -- __TEXT,__text "
                           "digests match, so this is LC_UUID/LC_RPATH only "
                           "and cannot move a result"
                           if same_code else
                           "the code itself differs" if was.get("text_md5")
                           else "code digest UNRECORDED in this manifest, so "
                                "this cannot be attributed")
                print(f"PROVENANCE: linked library CHANGED: {lib}\n"
                      f"    banked {was['md5']}  ({was.get('resolved')})\n"
                      f"    now    {now_lib['md5']}  ({now_lib.get('resolved')})\n"
                      f"    {verdict}.\n"
                      f"    A library swap can move results with the engine "
                      f"binary unchanged (Embree ISA moves lunar T by "
                      f"~0.009 K). Byte-identity is NOT expected across it.")

    # Bytes, for the runs from `resolve_verify_arms` (never the bank's own).
    scratch: list = []
    arms = resolve_verify_arms(args, manifest, scratch)

    total = ident = 0
    for name, run_dir in sorted(arms.items()):
        if name not in manifest["arms"]:
            # A mistyped --arm name is a mismatch, not a skipped arm.
            print(f"FAIL {name}: no such arm in the manifest "
                  f"(it has {sorted(manifest['arms'])})")
            problems += 1
            continue
        banked = manifest["arms"][name]["files"]
        banked_threads = manifest["arms"][name].get("threads") or {}
        now_threads = run_threads(run_dir)
        b_nt = banked_threads.get("omp_max_threads")
        n_nt = now_threads.get("omp_max_threads")
        if b_nt is None or n_nt is None:
            print(f"PROVENANCE SKIPPED for {name}: thread count unknown "
                  f"(banked {b_nt!r}, now {n_nt!r}). Byte-identity across an "
                  f"unknown thread-count change is not evidence about physics.")
        elif b_nt != n_nt:
            print(f"PROVENANCE: {name} ran at {n_nt} threads, banked at {b_nt}. "
                  f"Statistics are thread-count dependent; a byte diff below is "
                  f"expected and says NOTHING about the change under test. "
                  f"Re-run at {b_nt} threads before reading the verdict.")
        try:
            now = digest_run(run_dir)
        except FileNotFoundError as exc:
            print(f"FAIL {name}: {exc}")
            problems += 1
            continue
        missing = sorted(set(banked) - set(now))
        extra = sorted(set(now) - set(banked))
        diffs = sorted(f for f in set(banked) & set(now)
                       if banked[f]["md5"] != now[f]["md5"])
        n = len(banked)
        status = "IDENTICAL" if not (diffs or missing or extra) else "DIFFERS"
        expect_differ = False
        if args.expect_differ_if_log:
            # Whether a change is expected is read from the arm's own engine log: an
            # arm whose log shows the change under test acting must differ from
            # the bank, and every other arm must stay identical.
            log = os.path.join(os.path.dirname(os.path.abspath(run_dir)), "logs", name + ".log")
            if not os.path.exists(log):
                print(f"FAIL {name}: --expect-differ-if-log given but no log at {log}; "
                      f"cannot tell whether a difference is expected")
                problems += 1
                continue
            expect_differ = re.search(args.expect_differ_if_log,
                                      open(log, errors="replace").read()) is not None
        n_match = n - len(diffs) - len(missing)
        if expect_differ:
            label = "EXPECTED-DIFFER" if status == "DIFFERS" else "FAIL-NO-CHANGE"
            print(f"{label:15s} {name}: {n_match}/{n} files match (log matches "
                  f"{args.expect_differ_if_log!r}: the change under test acts here)")
            if status == "IDENTICAL":
                problems += 1     # the log shows the change acting, yet nothing changed
            continue              # left out of the byte tally below
        total += n
        ident += n_match
        print(f"{status:9s} {name}: {n_match}/{n} files match")
        for f in missing:
            print(f"    MISSING {f}")
        for f in extra:
            print(f"    EXTRA   {f}")
        for f in diffs:
            print(f"    DIFF    {f}")
        if diffs or missing or extra:
            problems += 1

    n_banked = len(manifest["arms"])
    scope = f"{len(arms)} arm(s)"
    if len(arms) < n_banked:
        scope += (f" -- a SUBSET: {n_banked - len(arms)} of the {n_banked} banked "
                  f"arms were not verified in this invocation")
    print(f"\n{ident}/{total} files byte-identical across {scope}")
    for name, run_dir in sorted(arms.items()):
        print(f"    {name:32s} <- {run_dir}")

    # A comparison of zero files is not a pass.
    if total == 0:
        print("\nVERDICT: NOTHING WAS COMPARED -- 0 files across 0 arms. That "
              "is not a pass; it is a suite that did not run.")
        problems += 1

    for d in scratch:
        # Fresh runs that disagree with the bank are kept for inspection.
        if args.keep or problems:
            print(f"scratch run root kept at {d}"
                  f"{' (MISMATCH -- kept so you can diff it)' if problems and not args.keep else ''}")
        else:
            shutil.rmtree(d, ignore_errors=True)
    if problems:
        print("VERDICT: MISMATCH -- investigate, do not widen a tolerance.")
        return 1
    print("VERDICT: BYTE-IDENTICAL")
    return 0


def cmd_equivalence(args: argparse.Namespace) -> int:
    """Compare the statistics of two finished runs, for example CPU and GPU.

    Every comparable file under each run's ``statistics/`` (`digest_run`) must
    exist in both and have the same md5.

    Returns
    -------
    int
        0 when they match, 1 otherwise.
    """
    a, b = args.a, args.b
    da, db = digest_run(a), digest_run(b)
    missing = sorted(set(da) ^ set(db))
    diffs = sorted(f for f in set(da) & set(db) if da[f]["md5"] != db[f]["md5"])
    print(f"A = {a}\nB = {b}")
    for f in missing:
        print(f"    ONLY-IN-ONE {f}")
    for f in diffs:
        print(f"    DIFF        {f}")
    n = len(set(da) | set(db))
    ok = n - len(missing) - len(diffs)
    print(f"{ok}/{n} files byte-identical")
    if missing or diffs:
        print("VERDICT: NOT EQUIVALENT")
        return 1
    print("VERDICT: BYTE-IDENTICAL")
    return 0


def main(argv=None) -> int:
    """Parse the command line and run the subcommand.

    SuiteError and FileNotFoundError exit 1, ValueError exits 2.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    default_suite = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "validation_arms.json")

    r = sub.add_parser("run", help="run the validation arms into a run root")
    r.add_argument("--suite", default=default_suite)
    r.add_argument("--repo", required=True, help="repository root; the engine "
                   "runs with this as its working directory, because the "
                   "shipped metakernels use paths relative to it")
    r.add_argument("--binary", required=True)
    r.add_argument("--run-root", required=True)
    r.add_argument("--inputs-dir", default="", help="where the shared "
                   "view-factor matrices live; built here if absent")
    r.add_argument("--arm", action="append", default=[], metavar="NAME")
    r.add_argument("--group", default="all", choices=["all", "cpu", "gpu"])
    r.add_argument("--threads", default="48", help="OMP_NUM_THREADS; "
                   "statistics are thread-count dependent, so this is part of "
                   "the baseline")
    r.add_argument("--no-build-inputs", action="store_true")
    r.add_argument("--engine-arg", action="append", default=[], metavar="ARG",
                   help="append ARG to every arm's engine command line (repeatable; "
                        "write --engine-arg=--seed-indirect --engine-arg=off)")
    r.set_defaults(fn=cmd_run)

    b = sub.add_parser("bank", help="digest finished runs into a baseline manifest")
    b.add_argument("--arm", action="append", default=[], metavar="NAME=RUNDIR",
                   required=True)
    b.add_argument("--binary", action="append", default=[], required=True)
    b.add_argument("--config", action="append", default=[], metavar="NAME=REPOPATH")
    b.add_argument("--repo", required=True)
    b.add_argument("--tag", required=True, help="the git tag this manifest blesses")
    b.add_argument("--note", default="")
    b.add_argument("--out", required=True)
    b.add_argument("--suite", default=default_suite, help="the arm definitions "
                   "to record as each arm's recipe, so `verify --rerun` can "
                   "replay them; pass '' to bank without recipes")
    b.add_argument("--inputs-dir", default="", help="shared view-factor "
                   "matrices to record (and copy into --bank-dir)")
    b.add_argument("--bank-dir", default="", help="copy the arms' output bytes "
                   "and inputs into this directory and mark it DO-NOT-DELETE, "
                   "so the manifest does not merely point at scratch runs that "
                   "a cleanup will remove, which is how the 2026-08-24 "
                   "baseline was lost")
    b.set_defaults(fn=cmd_bank)

    v = sub.add_parser("verify", help="run the arms fresh (or compare runs you "
                                      "name) against a manifest")
    v.add_argument("--manifest", required=True)
    v.add_argument("--arm", action="append", default=[], metavar="NAME=RUNDIR",
                   help="a run directory YOU produced. Refused if it is the "
                        "banked directory itself.")
    v.add_argument("--engine-arg", action="append", default=[], metavar="ARG",
                   help="with --rerun: append ARG to every arm's engine command line")
    v.add_argument("--expect-differ-if-log", default="", metavar="REGEX",
                   help="an arm whose engine log matches REGEX must DIFFER from the bank "
                        "(identical = FAIL); every other arm must stay byte-identical. "
                        "For the seed default arm: 'seed_indirect: series armed'")
    v.add_argument("--rerun", action="store_true",
                   help="run every banked arm fresh from the recipe in the "
                        "manifest and compare that. Needs --binary and --repo.")
    v.add_argument("--only", action="append", default=[], metavar="NAME",
                   help="with --rerun, restrict to these arms")
    v.add_argument("--run-root", default="", help="with --rerun, where the "
                   "fresh runs go (default: a temporary directory)")
    v.add_argument("--inputs-dir", default="", help="with --rerun, where the "
                   "shared view-factor matrices live (default: the bank's own "
                   "inputs/)")
    v.add_argument("--threads", default=None, dest="threads",
                   help="with --rerun, OMP_NUM_THREADS. Defaults to the count "
                        "the manifest banked, because statistics are "
                        "thread-count dependent")
    v.add_argument("--keep", action="store_true",
                   help="with --rerun, keep the scratch run root")
    v.add_argument("--binary", action="append", default=[])
    v.add_argument("--repo", default="")
    v.set_defaults(fn=cmd_verify)

    e = sub.add_parser("equivalence", help="byte-compare two run directories")
    e.add_argument("a")
    e.add_argument("b")
    e.set_defaults(fn=cmd_equivalence)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except SuiteError as exc:          # an arm failed, or its input is absent
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:          # usage errors and rejected requests raised by the helpers
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:   # a missing run directory is not a pass
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
