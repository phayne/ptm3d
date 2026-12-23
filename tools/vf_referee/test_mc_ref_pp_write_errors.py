#!/usr/bin/env python3
"""Test that mc_ref_pp exits with status 4 when its partner file cannot be written.

Three runs on the 3-face smoke geometry of ensure_mc_ref_pp (2,000 rays, one
24-byte record):
  [W0] Control, no limit: exit 0 and a 24-byte file.
  [W1] Short write: RLIMIT_FSIZE of 16 bytes with SIGXFSZ ignored, so the write
       fails with EFBIG at the call where a full disk would fail with ENOSPC. Exit 4
       and " failed for " on stderr.
  [W2] Output path in a directory that does not exist: exit 4 and
       "fopen failed for" on stderr.
Prints a verdict line and exits 0 when all three pass, 1 otherwise. The binary
is --mc-ref-pp, or a build from ensure_mc_ref_pp.resolve_current().

  test_mc_ref_pp_write_errors.py [--mc-ref-pp BIN]
"""
import argparse
import resource
import signal
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ensure_mc_ref_pp as E  # noqa: E402


def run(binary, work, outb, fsize=None):
    """Run mc_ref_pp on the smoke geometry, writing partners to outb.

    Parameters
    ----------
    binary : str
        Referee binary.
    work : Path
        Directory for the inputs.
    outb : Path
        Partner file.
    fsize : int, optional
        File size limit for the child process [B]. Default None (no limit).

    Returns
    -------
    subprocess.CompletedProcess
        The finished run, with text stdout and stderr.
    """
    ply, tmax, fl = E._write_smoke_inputs(work)

    def limit():
        """Child-side setup: ignore SIGXFSZ and set RLIMIT_FSIZE when fsize is given."""
        if fsize is not None:
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)   # inherited across exec
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
    # The smoke geometry is in a local frame, where the engine's orientation rule would
    # stop the run with exit 5 before any write. Trace the raw winding, as
    # ensure_mc_ref_pp's own smoke test does.
    env = dict(os.environ, PTM_PP_ORIENT="raw")
    return subprocess.run([str(binary), str(ply), str(tmax), str(fl), "2000", "1e-4", "0.2",
                           "1", str(outb)], capture_output=True, text=True,
                          preexec_fn=limit, timeout=120, env=env)


def main():
    """Run W0 to W2 and exit 0 when all pass, 1 otherwise."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc-ref-pp", default=None, help="binary under test (default: fresh build)")
    a = ap.parse_args()
    binary = a.mc_ref_pp or E.resolve_current()
    fails = 0
    with tempfile.TemporaryDirectory(prefix="mc_ref_pp_wr_") as w:
        w = Path(w)
        r = run(binary, w, w / "ok.bin")
        size = (w / "ok.bin").stat().st_size if (w / "ok.bin").exists() else -1
        ok = r.returncode == 0 and size == 24
        print(f"  [W0] control            rc={r.returncode} bin={size} B   {'PASS' if ok else 'FAIL'}")
        fails += not ok
        r = run(binary, w, w / "short.bin", fsize=16)
        size = (w / "short.bin").stat().st_size if (w / "short.bin").exists() else -1
        ok = r.returncode == 4 and " failed for " in r.stderr
        print(f"  [W1] short write (16 B) rc={r.returncode} bin={size} B   {'PASS' if ok else 'FAIL'}"
              + ("" if ok else "  <- a truncated output exited 0"))
        if r.stderr.strip():
            print("       " + [ln for ln in r.stderr.splitlines() if ln.strip()][-1])
        fails += not ok
        r = run(binary, w, w / "no_such_dir" / "x.bin")
        ok = r.returncode == 4 and "fopen failed for" in r.stderr
        print(f"  [W2] unopenable output  rc={r.returncode}   {'PASS' if ok else 'FAIL'}")
        if r.stderr.strip():
            print("       " + [ln for ln in r.stderr.splitlines() if ln.strip()][-1])
        fails += not ok
    print(f"[test_mc_ref_pp_write_errors] {'PASS' if not fails else 'FAIL'} ({binary})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
