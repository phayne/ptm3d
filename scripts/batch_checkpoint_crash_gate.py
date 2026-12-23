#!/usr/bin/env python3
"""Crash-and-resume test for thermal.batch_checkpoint.

Runs the engine once with checkpointing off as a control, then runs the same
problem with checkpointing on, killing it with SIGKILL at each --kill-at time
(seconds after launch) and restarting it until a run completes. The finished
output must match the control byte for byte. SIGKILL is used rather than
SIGTERM because a graceful stop lets the engine flush, and the failures
sought are a partial written halfway and a manifest that names files not yet
written. Compared are the files ending in .bin, .json, .csv, .ply or .vtk,
except provenance.txt and config_used.yaml, in both directions, so a file
left only in the resumed tree by a killed attempt also fails. With
--refusal-probes the script instead runs the engine against altered copies of
the partial set the crash test left behind and checks that each resume
stops with the expected error message.

Before it starts, the crash test deletes the output directories of both
configs and the partial directory (thermal.batch_checkpoint_dir). It kills
only the engine process and runs one engine at a time. Use a CPU,
radiation-off configuration: batch checkpointing exists only on the CPU
SIMD-batch solver, the engine stops with an error when it is set on other
paths, and a SIGKILL while OpenCL work is in flight can wedge the GPU.

Usage:
    python3 scripts/batch_checkpoint_crash_gate.py --binary build/bin/ptm_thermal_sim
        --control-config <config, checkpointing off>
        --resume-config <same run, checkpointing on>
        --kill-at 22 26 30 33 --log-dir <log directory>
    python3 scripts/batch_checkpoint_crash_gate.py --binary build/bin/ptm_thermal_sim
        --resume-config <same run, checkpointing on> --log-dir <log directory>
        --refusal-probes

The crash test exits 0 when at least one file was compared, every compared
file is identical, no file is missing or extra, the run was interrupted at
least once, and at least one killed attempt had written a new partial. It
exits 1 when one of these fails, and 2 when it cannot run: a config without
output.directory or thermal.batch_checkpoint_dir, a failed control or
resumed run, or no completion within --max-attempts (default 12). With
--refusal-probes the exit status is 0 when every probe stops with the expected
message, 1 otherwise, and 2 without a populated partial set.
"""

import argparse
import filecmp
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import time


def sha256(path):
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_output_dir(cfg_path):
    """Value of ``directory:`` in the ``output:`` block of a config, or None.

    The config is read as text, so no YAML library is needed. The value is
    taken as written, so quotes or a trailing comment would stay part of it.
    """
    out, in_output = None, False
    for line in open(cfg_path):
        stripped = line.strip()
        if stripped.startswith("output:"):
            in_output = True
            continue
        if in_output:
            if line and not line[0].isspace():
                in_output = False
                continue
            if stripped.startswith("directory:"):
                out = stripped.split(":", 1)[1].strip()
                break
    return out


def read_partial_dir(cfg_path):
    """Value of the first ``batch_checkpoint_dir:`` line of a config, as written, or None."""
    for line in open(cfg_path):
        s = line.strip()
        if s.startswith("batch_checkpoint_dir:"):
            return s.split(":", 1)[1].strip()
    return None


def count_partials(d):
    """Number of ``.ptmb`` partial files in a directory, 0 if it does not exist."""
    if not d or not os.path.isdir(d):
        return 0
    return len([n for n in os.listdir(d) if n.endswith(".ptmb")])


def run_once(binary, cfg, log_path, kill_after=None):
    """Run the engine once, killing it with SIGKILL after a delay if it is still running.

    Parameters
    ----------
    binary : str
        Engine executable.
    cfg : str
        Config file.
    log_path : str
        File for the engine's stdout and stderr.
    kill_after : float, optional
        Seconds after launch to kill. None runs to completion.

    Returns
    -------
    tuple of (bool, int, float)
        Whether the process was killed, its exit code, and the elapsed time [s].
    """
    with open(log_path, "wb") as log:
        t0 = time.time()
        proc = subprocess.Popen([binary, "--config", cfg],
                                stdout=log, stderr=subprocess.STDOUT)
        if kill_after is None:
            proc.wait()
            return False, proc.returncode, time.time() - t0
        deadline = t0 + kill_after
        while time.time() < deadline:
            if proc.poll() is not None:
                return False, proc.returncode, time.time() - t0
            time.sleep(0.05)
        if proc.poll() is None:
            # The engine process only, never its process group.
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait()
            return True, proc.returncode, time.time() - t0
        return False, proc.returncode, time.time() - t0


def compare_trees(a, b, suffixes=(".bin", ".json", ".csv", ".ply", ".vtk")):
    """Compare the output files of a control tree and a resumed tree.

    Files ending in one of ``suffixes`` are compared byte for byte, except
    ``provenance.txt`` and ``config_used.yaml``, which differ between any two
    invocations. Control files not compared are listed as skipped.

    Parameters
    ----------
    a : str
        Control output directory.
    b : str
        Resumed output directory.
    suffixes : tuple of str, optional
        File endings compared. Default ``(".bin", ".json", ".csv", ".ply",
        ".vtk")``.

    Returns
    -------
    tuple of list of str
        Relative paths: same, differ, missing (in ``a`` only), skipped, and
        extra (compared kinds found in ``b`` only).
    """
    expected_to_differ = {"provenance.txt", "config_used.yaml"}
    same, differ, missing, skipped, extra = [], [], [], [], []
    # Both directions: a killed attempt can leave a half-written file that the
    # completing run never rewrites and the control does not have.
    for root, _dirs, files in os.walk(b):
        for name in sorted(files):
            if name in {"provenance.txt", "config_used.yaml"}:
                continue
            if os.path.splitext(name)[1] not in suffixes:
                continue
            rel = os.path.relpath(os.path.join(root, name), b)
            if not os.path.exists(os.path.join(a, rel)):
                extra.append(rel)
    for root, _dirs, files in os.walk(a):
        for name in sorted(files):
            pa = os.path.join(root, name)
            rel = os.path.relpath(pa, a)
            pb = os.path.join(b, rel)
            if name in expected_to_differ:
                skipped.append(rel)
                continue
            if not os.path.splitext(name)[1] in suffixes:
                skipped.append(rel)
                continue
            if not os.path.exists(pb):
                missing.append(rel)
                continue
            if filecmp.cmp(pa, pb, shallow=False):
                same.append(rel)
            else:
                differ.append(rel)
    return same, differ, missing, skipped, extra


def rewrite(cfg, out_path, subs, section_subs=()):
    """Write a copy of a config with text substitutions.

    The config is edited as text, so no YAML library is needed. A key such as
    ``enabled`` appears in several blocks, and replacing it in the whole file
    would turn on unrelated subsystems, so keys are rewritten per block.

    Parameters
    ----------
    cfg : str
        Source config.
    out_path : str
        Config to write.
    subs : list of tuple of str
        ``(old, new)`` replacements over the whole text, for values that
        occur once, such as paths.
    section_subs : sequence of tuple of str, optional
        ``(section, key, value)``: every ``key:`` line inside the top-level
        block ``section`` becomes ``key: value``, with its indentation kept.

    Returns
    -------
    str
        ``out_path``.
    """
    text = open(cfg).read()
    for a, b in subs:
        text = text.replace(a, b)
    for section, key, value in section_subs:
        out, cur = [], None
        for line in text.split("\n"):
            if line[:1].strip() and line.rstrip().endswith(":"):
                cur = line.strip()[:-1]
            if cur == section and line.strip().split(":")[0].strip() == key:
                indent = line[:len(line) - len(line.lstrip())]
                out.append("%s%s: %s" % (indent, key, value))
            else:
                out.append(line)
        text = "\n".join(out)
    open(out_path, "w").write(text)
    return out_path


def expect_refusal(binary, cfg, log_path, needles, label, extra_args=()):
    """Run the engine and require it to stop with the expected error message.

    A stop for another reason is not the one under test, so the log must
    contain every needle as well as the exit code being non-zero.

    Parameters
    ----------
    binary : str
        Engine executable.
    cfg : str
        Config file.
    log_path : str
        File for the engine output.
    needles : list of str
        Texts the log must contain.
    label : str
        Description printed with the result.
    extra_args : sequence of str, optional
        Further engine arguments.

    Returns
    -------
    bool
        True when the run exited non-zero and the log has every needle.
    """
    with open(log_path, "wb") as log:
        rc = subprocess.call([binary, "--config", cfg] + list(extra_args),
                             stdout=log, stderr=subprocess.STDOUT)
    text = open(log_path, errors="replace").read()
    if rc == 0:
        print("  FAIL  %s -- the run COMPLETED (rc=0)" % label)
        return False
    for n in needles:
        if n not in text:
            print("  FAIL  %s -- refused (rc=%d) but the message does not "
                  "name %r" % (label, rc, n))
            return False
    print("  ok    %s" % label)
    return True


def refusal_probes(args):
    """Check that each kind of invalid resume stops the engine, using a real partial set.

    A partial loaded into a run it does not belong to gives a plausible wrong
    result, so each such stop is triggered and its message checked. The probes
    are a manifest naming an unknown partial, a partial with one corrupted
    byte, a changed mesh (``mesh.scale_factor``), changed forcing
    (``illumination.include_primary_reflection``), a partial given as
    ``thermal.initial_state_file``, ``thermal.use_gpu``, the scalar solver
    (``--no-simd-batch``), ``radiation.enabled``, and a
    ``thermal.batch_checkpoint_max_gib`` below the projected size. Configs and
    logs go to ``<log-dir>/refusals``.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line options (``binary``, ``resume_config``, ``log_dir``).

    Returns
    -------
    int
        0 when every probe stops with the expected message, 1 otherwise, 2 when the
        partial directory of the resume config holds no partial.
    """
    work = os.path.join(args.log_dir, "refusals")
    os.makedirs(work, exist_ok=True)
    part_dir = read_partial_dir(args.resume_config)
    out_dir = read_output_dir(args.resume_config)
    if not part_dir or not os.path.isdir(part_dir) or count_partials(part_dir) == 0:
        print("FATAL: refusal probes need a populated partial set; run the "
              "crash gate first so %s exists" % part_dir)
        return 2
    ok = True
    print("=== engine-level refusals, against %d real partial(s) ==="
          % count_partials(part_dir))

    def cfg_for(name, new_part, new_out, more=(), section_subs=()):
        """Copy of the resume config with its partial and output directories replaced."""
        return rewrite(args.resume_config, os.path.join(work, name + ".yaml"),
                       [(part_dir, new_part),
                        ("directory: " + out_dir,
                         "directory: " + new_out)] + list(more),
                       section_subs)

    # 1. A doctored manifest: the index claims a partial nothing can verify.
    p5 = os.path.join(work, "p_manifest")
    if os.path.isdir(p5):
        shutil.rmtree(p5)
    shutil.copytree(part_dir, p5)
    mpath = os.path.join(p5, "manifest.json")
    s = open(mpath).read()
    i = s.index("[", s.index('"files"'))
    open(mpath, "w").write(s[:i + 1] + '"part_g9999_s999999.ptmb", ' + s[i + 1:])
    ok &= expect_refusal(
        args.binary, cfg_for("manifest", p5, os.path.join(work, "o_manifest")),
        os.path.join(work, "manifest.log"),
        ["REFUSING to resume", "manifest", "part_g9999_s999999.ptmb"],
        "a manifest naming an unverifiable partial refuses the resume")

    # 2. A corrupt partial: right length, right magic, wrong bytes, as a
    #    cloud-storage placeholder can be. Only the CRC catches it.
    p6 = os.path.join(work, "p_corrupt")
    if os.path.isdir(p6):
        shutil.rmtree(p6)
    shutil.copytree(part_dir, p6)
    victim = os.path.join(p6, sorted(n for n in os.listdir(p6)
                                     if n.endswith(".ptmb"))[0])
    b = bytearray(open(victim, "rb").read())
    b[len(b) // 2] ^= 0xFF
    open(victim, "wb").write(bytes(b))
    ok &= expect_refusal(
        args.binary, cfg_for("corrupt", p6, os.path.join(work, "o_corrupt")),
        os.path.join(work, "corrupt.log"),
        ["REFUSING to resume", "CRC32"],
        "a corrupt partial refuses the resume")

    # 3. A different mesh. The geometry hash is the clause that must fire.
    ok &= expect_refusal(
        args.binary,
        cfg_for("mesh", part_dir, os.path.join(work, "o_mesh"),
                section_subs=[("mesh", "scale_factor", "1.0001")]),
        os.path.join(work, "mesh.log"),
        ["REFUSING to resume", "DIFFERENT computation", "mesh_geomhash"],
        "a partial from a different mesh refuses, naming mesh_geomhash")

    # 4. Changed forcing. Turning primary reflection off changes the absorbed
    #    flux while config_identity_hash, the mesh, the grid and the epoch stay
    #    the same (a case state_identity.h leaves out of its scope), so only the
    #    input digest can catch it.
    ok &= expect_refusal(
        args.binary,
        cfg_for("forcing", part_dir, os.path.join(work, "o_forcing"),
                section_subs=[("illumination",
                               "include_primary_reflection", "false")]),
        os.path.join(work, "forcing.log"),
        ["input digest", "none of which the configuration hash covers"],
        "a partial whose FORCING moved refuses, though the config hash agrees")

    # 5. A partial offered as a whole-mesh state. The formats differ, so it
    #    fails at the magic number.
    ok &= expect_refusal(
        args.binary,
        rewrite(args.resume_config, os.path.join(work, "asstate.yaml"),
                [("directory: " + out_dir,
                  "directory: " + os.path.join(work, "o_asstate")),
                 ("  batch_checkpoint: true",
                  "  initial_state_file: %s\n  batch_checkpoint: false"
                  % os.path.join(part_dir, sorted(
                      n for n in os.listdir(part_dir)
                      if n.endswith(".ptmb"))[0]))]),
        os.path.join(work, "asstate.log"),
        ["bad magic", "PTMT"],
        "a PARTIAL offered as thermal.initial_state_file refuses at the magic")

    # 6-8. Every solver path without batch checkpointing stops with an error
    #      rather than running with the option ignored.
    ok &= expect_refusal(
        args.binary,
        cfg_for("gpu", os.path.join(work, "p_unused_gpu"),
                os.path.join(work, "o_gpu"),
                section_subs=[("thermal", "use_gpu", "true")]),
        os.path.join(work, "gpu.log"),
        ["thermal.batch_checkpoint is enabled", "GPU persistent solver"],
        "the GPU path refuses batch checkpointing")
    ok &= expect_refusal(
        args.binary,
        cfg_for("scalar", os.path.join(work, "p_unused_sc"),
                os.path.join(work, "o_scalar")),
        os.path.join(work, "scalar.log"),
        ["thermal.batch_checkpoint is enabled", "CPU scalar solver"],
        "the CPU scalar path refuses batch checkpointing",
        extra_args=("--no-simd-batch",))
    ok &= expect_refusal(
        args.binary,
        cfg_for("rad", os.path.join(work, "p_unused_rad"),
                os.path.join(work, "o_rad"),
                section_subs=[("radiation", "enabled", "true")]),
        os.path.join(work, "rad.log"),
        ["thermal.batch_checkpoint is enabled together with radiation"],
        "a radiation-coupled run refuses batch checkpointing")

    # 9. The size ceiling is enforced before the run, not partway through.
    ok &= expect_refusal(
        args.binary,
        cfg_for("ceiling", os.path.join(work, "p_unused_ceil"),
                os.path.join(work, "o_ceiling"),
                [("  batch_checkpoint: true",
                  "  batch_checkpoint: true\n"
                  "  batch_checkpoint_max_gib: 0.001")]),
        os.path.join(work, "ceiling.log"),
        ["ceiling", "GiB"],
        "a projected partial set over the ceiling refuses before the run")

    print("\n  %s" % ("PASS" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    """Run the crash test, or the probes of ``--refusal-probes``, and return the exit status."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--control-config", required=False)
    ap.add_argument("--resume-config", required=True)
    ap.add_argument("--kill-at", type=float, nargs="+",
                    help="seconds after launch to SIGKILL, one per attempt")
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--max-attempts", type=int, default=12)
    ap.add_argument("--refusal-probes", action="store_true",
                    help="run the engine-level refusal checks against the "
                         "partial set the crash gate left behind, instead of "
                         "the crash gate itself")
    args = ap.parse_args()
    if args.refusal_probes:
        os.makedirs(args.log_dir, exist_ok=True)
        return refusal_probes(args)
    if not args.control_config or not args.kill_at:
        ap.error("--control-config and --kill-at are required for the crash gate")

    os.makedirs(args.log_dir, exist_ok=True)
    ctl_out = read_output_dir(args.control_config)
    res_out = read_output_dir(args.resume_config)
    part_dir = read_partial_dir(args.resume_config)
    if not ctl_out or not res_out:
        print("FATAL: could not read output.directory from both configs")
        return 2
    if not part_dir:
        print("FATAL: the resume config names no thermal.batch_checkpoint_dir; "
              "this gate refuses to guess where the partials go")
        return 2

    print("control  output : %s" % ctl_out)
    print("resume   output : %s" % res_out)
    print("partials        : %s" % part_dir)

    for d in (ctl_out, res_out, part_dir):
        if os.path.isdir(d):
            shutil.rmtree(d)

    print("\n=== 1. uninterrupted control (checkpointing OFF) ===")
    killed, rc, el = run_once(args.binary, args.control_config,
                              os.path.join(args.log_dir, "control.log"))
    print("    rc=%d  %.1f s" % (rc, el))
    if rc != 0:
        print("FATAL: the control run failed; there is nothing to compare against")
        return 2

    print("\n=== 2. the same run, SIGKILLed and resumed ===")
    attempts, kills_in_thermal = 0, 0
    partials_before = 0
    for i in range(args.max_attempts):
        kill_at = args.kill_at[i] if i < len(args.kill_at) else None
        log = os.path.join(args.log_dir, "resume_%02d.log" % i)
        killed, rc, el = run_once(args.binary, args.resume_config, log, kill_at)
        attempts += 1
        n_now = count_partials(part_dir)
        if killed:
            gained = n_now - partials_before
            in_thermal = gained > 0
            kills_in_thermal += 1 if in_thermal else 0
            print("    attempt %d: SIGKILL at %.1f s -- %d partial(s) on disk "
                  "(+%d this attempt)%s"
                  % (i, kill_at, n_now, gained,
                     "" if in_thermal else "   [kill landed BEFORE any batch "
                                           "completed -- still a valid arm]"))
            partials_before = n_now
            continue
        print("    attempt %d: completed rc=%d in %.1f s (%d partial file(s))"
              % (i, rc, el, n_now))
        if rc != 0:
            print("FATAL: the resumed run exited %d" % rc)
            return 2
        break
    else:
        print("FATAL: never completed within %d attempts" % args.max_attempts)
        return 2

    print("\n=== 3. byte comparison, resumed vs uninterrupted control ===")
    same, differ, missing, skipped, extra = compare_trees(ctl_out, res_out)
    print("    identical : %d" % len(same))
    print("    DIFFERENT : %d" % len(differ))
    print("    MISSING   : %d" % len(missing))
    print("    EXTRA (only in the resumed tree -- a killed process's leftovers)"
          ": %d" % len(extra))
    print("    not compared (per-invocation stamps / non-product): %d"
          % len(skipped))
    for rel in differ[:20]:
        print("      DIFF  %s\n            control %s\n            resumed %s"
              % (rel, sha256(os.path.join(ctl_out, rel)),
                 sha256(os.path.join(res_out, rel))))
    for rel in missing[:20]:
        print("      MISSING  %s" % rel)
    for rel in extra[:20]:
        print("      EXTRA    %s" % rel)

    print("\n=== verdict ===")
    ok = True
    if not same:
        print("  FAIL  nothing was compared -- a gate that compares nothing "
              "passes vacuously")
        ok = False
    if differ or missing or extra:
        print("  FAIL  %d file(s) differ, %d missing, %d extra"
              % (len(differ), len(missing), len(extra)))
        ok = False
    if attempts < 2:
        print("  FAIL  the run was never interrupted, so the restore path was "
              "never exercised")
        ok = False
    if kills_in_thermal == 0:
        print("  FAIL  no kill landed after a batch had completed, so no "
              "partial was ever RESTORED. Adjust --kill-at.")
        ok = False
    print("  kills: %d, of which %d after at least one completed batch"
          % (attempts - 1, kills_in_thermal))
    print("  PASS" if ok else "  FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
