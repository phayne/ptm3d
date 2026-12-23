#!/usr/bin/env python3
"""Acceptance tests for sub-dispatch chunking in the GPU thermal solver.

The GPU thermal solver splits each dispatch into launches of at most
PTM_MAX_TIMESTEPS_PER_DISPATCH output steps. In the option names the build
with this chunking is "r2" and the build before it "pre-r2". Each engine run
gets a copy of the config with output.directory set to its own directory
under --work-dir (this needs PyYAML, otherwise the config is copied
unchanged), and runs are compared by one md5 over statistics/*.bin. Tests A
and B require identical bytes, not agreement within a tolerance.

  A) pre-r2 binary vs r2 binary with a ceiling of 1e9 steps (one launch per
     dispatch): identical statistics, so adding the chunking leaves a
     single-launch run unchanged.
  B) r2 binary at ceilings 240, 50 and 7 vs 1e9: identical statistics. Use a
     config whose step count is not a multiple of 7, with ice-stability
     accumulation and several equilibration cycles.
  C) test_bowl_crater with a ceiling of 7 and PTM_TEST_GPU=1 (unless already
     set): exit 0, a "[test_bowl_crater] PASS" line, and no FAILED in its
     standard output.
  D) the production config at --ceiling (default 240) with
     PTM_LOG_SUBDISPATCH=1: every logged launch at most --safe-ceiling-s
     (default 25 s) and no GPU hang message in the log. A log without
     [subdispatch] lines fails.

Does not start (exit 1) while any process whose command line contains
"ptm_thermal_sim --config" is running, unless --force is given. This
script's own command line counts, so no argument of it may directly
follow a ptm_thermal_sim path with --config. Exits 0 when every test that
ran passed, else 1. C without --bowl-bin and D without --prod-config
count as passed.

Usage:
    python3 scripts/ptm_r2_acceptance.py --config <test config>
        --r2-bin build/bin/ptm_thermal_sim
        --pre-r2-bin <pre-r2 build>/bin/ptm_thermal_sim
        --bowl-bin build/bin/test_bowl_crater
        --prod-config <production config> --work-dir /tmp/r2_accept --tests ABCD
"""
from __future__ import annotations
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HUGE = 1_000_000_000


def gpu_busy() -> bool:
    """True when ``pgrep -f "ptm_thermal_sim --config"`` finds a process, False also when pgrep fails."""
    try:
        out = subprocess.run(["pgrep", "-f", "ptm_thermal_sim --config"],
                             capture_output=True, text=True)
        return bool(out.stdout.strip())
    except Exception:
        return False


def stats_digest(run_dir: Path) -> str | None:
    """One md5 over the names and bytes of ``statistics/*.bin``, in name order.

    Parameters
    ----------
    run_dir : pathlib.Path
        Run output directory.

    Returns
    -------
    str or None
        Hex digest, or None when there is no ``statistics/`` directory or no
        ``.bin`` file in it.
    """
    sdir = run_dir / "statistics"
    if not sdir.is_dir():
        return None
    h = hashlib.md5()
    files = sorted(sdir.glob("*.bin"))
    if not files:
        return None
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def run_sim(bin_path: Path, config: Path, out_dir: Path, ceiling: int | None,
            log_sub: bool = False) -> int:
    """Run the engine once into ``out_dir``, logging to ``out_dir/run.log``.

    Parameters
    ----------
    bin_path : pathlib.Path
        Engine executable.
    config : pathlib.Path
        Config, copied to ``out_dir/config.yaml`` with ``output.directory``
        set to ``out_dir`` (`_rewrite_output_dir`).
    out_dir : pathlib.Path
        Run directory, created if absent.
    ceiling : int or None
        PTM_MAX_TIMESTEPS_PER_DISPATCH for the run. None leaves the inherited
        environment as it is.
    log_sub : bool, optional
        Set PTM_LOG_SUBDISPATCH=1. Default False.

    Returns
    -------
    int
        Engine exit code.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if ceiling is not None:
        env["PTM_MAX_TIMESTEPS_PER_DISPATCH"] = str(ceiling)
    if log_sub:
        env["PTM_LOG_SUBDISPATCH"] = "1"
    # Each run gets its own config copy with output.directory set to out_dir.
    cfg = out_dir / "config.yaml"
    _rewrite_output_dir(config, cfg, out_dir)
    log = out_dir / "run.log"
    with open(log, "w") as lf:
        return subprocess.run([str(bin_path), "--config", str(cfg)],
                              stdout=lf, stderr=subprocess.STDOUT, env=env).returncode


def _rewrite_output_dir(src: Path, dst: Path, out_dir: Path):
    """Write ``src`` to ``dst`` with ``output.directory`` set to ``out_dir``, or copy it unchanged without PyYAML."""
    try:
        import yaml
        cfg = yaml.safe_load(src.read_text())
        cfg.setdefault("output", {})["directory"] = str(out_dir)
        dst.write_text(yaml.safe_dump(cfg, sort_keys=False))
    except Exception:
        # Without PyYAML, or for a config it cannot parse, the copy is
        # unchanged and the run writes to the config's own output.directory.
        shutil.copy2(src, dst)


def test_A(args, work: Path) -> bool:
    """Test A: pre-r2 and r2 with one launch give identical statistics digests (False if missing)."""
    print("\n=== TEST A: unchunked byte-regression (R2 huge-ceiling) vs pre-R2 ===")
    pre = work / "A_pre_r2"
    r2 = work / "A_r2_unsplit"
    run_sim(Path(args.pre_r2_bin), Path(args.config), pre, ceiling=None)
    run_sim(Path(args.r2_bin), Path(args.config), r2, ceiling=HUGE)
    d_pre, d_r2 = stats_digest(pre), stats_digest(r2)
    ok = d_pre is not None and d_pre == d_r2
    print(f"  pre-R2  digest: {d_pre}\n  R2/huge digest: {d_r2}\n  A: "
          + ("PASS (byte-identical)" if ok else "FAIL (bytes differ or missing)"))
    return ok


def test_B(args, work: Path) -> bool:
    """Test B: r2 at ceilings 240, 50 and 7 gives the statistics digest of one launch."""
    print("\n=== TEST B: split-vs-unsplit (ceilings huge,240,50,7) ===")
    base = work / "B_huge"
    run_sim(Path(args.r2_bin), Path(args.config), base, ceiling=HUGE)
    d_base = stats_digest(base)
    print(f"  baseline (huge) digest: {d_base}")
    ok = d_base is not None
    for c in (240, 50, 7):
        d = work / f"B_ceil{c}"
        run_sim(Path(args.r2_bin), Path(args.config), d, ceiling=c)
        dig = stats_digest(d)
        this_ok = dig is not None and dig == d_base
        ok = ok and this_ok
        print(f"  ceiling={c:>4} digest: {dig}  -> "
              + ("PASS" if this_ok else "FAIL (must be byte-identical to baseline)"))
    print("  B: " + ("PASS" if ok else "FAIL"))
    return ok


def test_C(args, work: Path) -> bool:
    """Test C: test_bowl_crater passes with a ceiling of 7. Returns True without --bowl-bin."""
    print("\n=== TEST C: bowl-crater with chunking forced ON (ceiling=7) ===")
    if not args.bowl_bin:
        print("  C: SKIP (no --bowl-bin)"); return True
    env = dict(os.environ); env["PTM_MAX_TIMESTEPS_PER_DISPATCH"] = "7"
    # The GPU arm of test_bowl_crater runs only on request, and it is the arm
    # this test is for.
    env.setdefault("PTM_TEST_GPU", "1")
    r = subprocess.run([str(args.bowl_bin)], capture_output=True, text=True, env=env)
    # The exit code is the main verdict. The "[test_bowl_crater] PASS" line is
    # also required, so that a test that stopped asserting would not pass, and
    # FAILED anywhere in stdout fails. "0 failed" in a summary is not a failure.
    verdict_pass = any(l.startswith("[test_bowl_crater] PASS") for l in r.stdout.splitlines())
    saw_failed_verdict = "FAILED" in r.stdout  # a skipped GPU arm prints SKIPPED, never this
    passed = r.returncode == 0 and verdict_pass and not saw_failed_verdict
    print(r.stdout[-800:])
    print("  C: " + ("PASS" if passed else "FAIL (bowl-crater gate)"))
    return passed


def test_D(args, work: Path) -> bool:
    """Test D: every logged launch of the production run is within the budget, with no GPU hang.

    The budget is ``--safe-ceiling-s``. A hang is "gpusKillClientExt" or
    "GPU hang" in the log. No ``[subdispatch]`` line gives False. Returns
    True without ``--prod-config``.
    """
    print("\n=== TEST D: wedge-efficacy on the production config ===")
    if not args.prod_config:
        print("  D: SKIP (no --prod-config)"); return True
    prof_ceiling = args.ceiling or 240
    d = work / "D_prod"
    run_sim(Path(args.r2_bin), Path(args.prod_config), d, ceiling=prof_ceiling,
            log_sub=True)
    log = (d / "run.log").read_text(errors="replace")
    subs = [float(m) for m in re.findall(r"\[subdispatch\].*in ([\d.]+) ms", log)]
    hung = "gpusKillClientExt" in log or "GPU hang" in log
    if not subs:
        print("  D: INCONCLUSIVE (no [subdispatch] lines — did the run reach the "
              "GPU thermal phase? check run.log)")
        return False
    worst = max(subs)
    budget_ms = args.safe_ceiling_s * 1000.0
    ok = (not hung) and worst <= budget_ms
    print(f"  {len(subs)} sub-dispatches; worst {worst:.0f} ms; budget "
          f"{budget_ms:.0f} ms; hung={hung}")
    print("  D: " + ("PASS (all bounded, no wedge)" if ok else "FAIL"))
    return ok


def main(argv=None):
    """Run the tests named in ``--tests``. Returns 0 when every test that ran passed, else 1."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--r2-bin", required=True)
    p.add_argument("--pre-r2-bin", default="")
    p.add_argument("--config", default="")
    p.add_argument("--bowl-bin", default="")
    p.add_argument("--prod-config", default="")
    p.add_argument("--work-dir", default="/tmp/r2_accept")
    p.add_argument("--tests", default="ABCD", help="subset of tests to run, e.g. AB")
    p.add_argument("--ceiling", type=int, default=0, help="ceiling for test D (0=240)")
    p.add_argument("--safe-ceiling-s", type=float, default=25.0)
    p.add_argument("--force", action="store_true",
                   help="run even if a ptm_thermal_sim is detected (NOT recommended)")
    args = p.parse_args(argv)

    if gpu_busy() and not args.force:
        sys.exit("REFUSING: a ptm_thermal_sim is running on the GPU. R2 acceptance "
                 "tests are GPU tests — run them only in the post-sim gap (or --force).")

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    results = {}
    if "A" in args.tests:
        if not args.pre_r2_bin or not args.config:
            print("A: SKIP (need --pre-r2-bin and --config)"); results["A"] = None
        else:
            results["A"] = test_A(args, work)
    if "B" in args.tests:
        results["B"] = test_B(args, work) if args.config else (print("B: SKIP (need --config)") or None)
    if "C" in args.tests:
        results["C"] = test_C(args, work)
    if "D" in args.tests:
        results["D"] = test_D(args, work)

    print("\n=== SUMMARY ===")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else ('SKIP' if v is None else 'FAIL')}")
    hard = [v for v in results.values() if v is not None]
    return 0 if all(hard) else 1


if __name__ == "__main__":
    sys.exit(main())
