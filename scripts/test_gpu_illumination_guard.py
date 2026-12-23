#!/usr/bin/env python3
"""Check that a GPU illumination run is accepted with a notice, not refused.

The GPU shadow-ray tracer has been compared with CPU Embree on one GPU model
only. A config or command line that asks for it is accepted, and the engine
prints a notice that names the GPU it was validated on, the CPU reference and
the self-check to run on other hardware (`ptm gpu-selfcheck`). The key
illumination.gpu_experimental and the flag --gpu-illumination-experimental are
not part of the engine's interface and must be reported, not dropped.

Runs `ptm_thermal_sim --validate-config` (parse only: no mesh, no SPICE, no
simulation) on small generated configs and checks that
  - illumination.use_gpu: true is accepted (exit 0, "ACCEPTED", no
    illumination FATAL line) and prints the complete notice,
  - the flag --use-gpu-illumination alone is accepted with the notice,
  - the default CPU config prints neither the notice nor a refusal,
  - illumination.gpu_experimental is reported as an unknown key and the
    config is still accepted,
  - --gpu-illumination-experimental is reported as an unrecognized
    command-line argument.
The notice is printed in every build (CPU-only and OpenCL), so no GPU is
needed. Prints PASS or FAIL for each check and exits 1 if any fails.

Usage: python3 scripts/test_gpu_illumination_guard.py [--binary build/bin/ptm_thermal_sim]
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = "simulation:\n  body: Moon\nthermal:\n  run_thermal_mesh: true\n"


def validate(binary, cfg, extra=()):
    """Validate one config with the engine, from the repository root.

    Parameters
    ----------
    binary : str or Path
        Engine executable.
    cfg : Path
        YAML config to validate.
    extra : sequence of str, optional
        Further command-line arguments, default none.

    Returns
    -------
    returncode : int
        Exit status of the engine.
    output : str
        Standard output followed by standard error.

    Raises
    ------
    subprocess.TimeoutExpired
        If the engine runs longer than 120 s.
    """
    p = subprocess.run([str(binary), "--config", str(cfg), "--validate-config", *extra],
                       cwd=REPO, capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout + p.stderr


def main():
    """Run the checks, print a verdict and exit 1 if any check fails, 0 otherwise."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default=str(REPO / "build/bin/ptm_thermal_sim"))
    a = ap.parse_args()
    fails = 0

    def check(name, ok, detail=""):
        """Print one result, with ``detail`` on failure, and count a failure."""
        nonlocal fails
        print(f"  [{name}] {'PASS' if ok else 'FAIL'}" + (f"  {detail}" if detail and not ok else ""))
        fails += not ok

    # Start of the notice, and the prefix of an illumination refusal
    notice = "[illumination] NOTICE: GPU illumination requested"
    refused = "FATAL [illumination]"

    def notice_complete(out):
        """Whether ``out`` holds the notice with the GPU model, the reference and the self-check."""
        return (notice in out and "W6800X" in out and "Validated against CPU Embree" in out
                and "ptm gpu-selfcheck" in out)

    with tempfile.TemporaryDirectory(prefix="ptm_gpu_illum_guard_") as d:
        d = Path(d)
        gpu = d / "gpu.yaml"
        gpu.write_text(BASE + "illumination:\n  use_gpu: true\n")
        rc, out = validate(a.binary, gpu)
        check("G1 use_gpu: true accepted", rc == 0 and "ACCEPTED" in out and refused not in out,
              out[-600:])
        check("G1 NOTICE names the validated GPU and the self-check",
              notice_complete(out), out[-600:])

        plain = d / "plain.yaml"
        plain.write_text(BASE)
        rc, out = validate(a.binary, plain, ["--use-gpu-illumination"])
        check("G2 CLI flag accepted with the NOTICE",
              rc == 0 and refused not in out and notice_complete(out), out[-600:])

        rc, out = validate(a.binary, plain)
        check("G3 CPU default: no NOTICE, no refusal",
              rc == 0 and notice not in out and refused not in out, out[-600:])

        retired = d / "retired.yaml"
        retired.write_text(BASE + "illumination:\n  use_gpu: true\n  gpu_experimental: true\n")
        rc, out = validate(a.binary, retired)
        check("G4 retired key reported, run still accepted",
              rc == 0 and "unknown key: illumination.gpu_experimental" in out, out[-600:])

        rc, out = validate(a.binary, plain,
                           ["--use-gpu-illumination", "--gpu-illumination-experimental"])
        check("G5 retired CLI flag reported",
              "unrecognized command-line argument '--gpu-illumination-experimental'" in out,
              out[-600:])

    print(f"[test_gpu_illumination_guard] {'PASS' if not fails else 'FAIL'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
