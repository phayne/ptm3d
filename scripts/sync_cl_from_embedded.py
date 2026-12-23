#!/usr/bin/env python3
"""
Keep src/cpp/gpu/thermal_kernels.cl identical to the embedded OpenCL kernel.

The kernel the solver compiles by default is the raw-string literal returned
by getEmbeddedKernelSource() in src/cpp/gpu/thermal_opencl.cpp. This tool
writes src/cpp/gpu/thermal_kernels.cl as a verbatim copy of that string. When
ThermalOpenCLConfig::kernel_path names a .cl file, buildKernels() compiles
that file instead and warns if it differs from the embedded string, so a
stale in-tree copy would run different physics. CI runs --check.

Usage:
    python3 scripts/sync_cl_from_embedded.py            # rewrite the .cl
    python3 scripts/sync_cl_from_embedded.py --check     # exit 1 if out of sync

Exit 0 when the file was written or is in sync, 1 when --check finds a
difference or the .cl is missing, or when the embedded literal cannot be found
(none, more than one, or no closing delimiter).
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CPP = REPO / "src/cpp/gpu/thermal_opencl.cpp"
CL = REPO / "src/cpp/gpu/thermal_kernels.cl"
OPEN = 'R"CL_SOURCE('
CLOSE = ')CL_SOURCE"'


def extract_embedded(cpp_text: str) -> str:
    """Text between ``R"CL_SOURCE(`` and ``)CL_SOURCE"`` in the C++ source.

    Parameters
    ----------
    cpp_text : str
        Contents of thermal_opencl.cpp.

    Returns
    -------
    str
        The kernel source, verbatim.

    Raises
    ------
    SystemExit
        With status 1 if the opening delimiter is missing or appears more
        than once, or the closing delimiter is missing.
    """
    i = cpp_text.find(OPEN)
    if i < 0:
        sys.exit(f"error: {OPEN} not found in {CPP}")
    if cpp_text.find(OPEN, i + 1) >= 0:
        sys.exit(f"error: multiple {OPEN} literals found; extractor assumes one")
    start = i + len(OPEN)
    j = cpp_text.find(CLOSE, start)
    if j < 0:
        sys.exit(f"error: closing {CLOSE} not found in {CPP}")
    return cpp_text[start:j]


def main(argv=None):
    """Rewrite or check the .cl file. Returns the exit status."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true",
                   help="verify the .cl matches the embedded string; exit 1 if not")
    args = p.parse_args(argv)

    embedded = extract_embedded(CPP.read_text())
    current = CL.read_text() if CL.exists() else None

    if args.check:
        if current == embedded:
            print("in sync: thermal_kernels.cl == embedded getEmbeddedKernelSource()")
            return 0
        print("OUT OF SYNC: thermal_kernels.cl != embedded source. Run "
              "scripts/sync_cl_from_embedded.py to regenerate.", file=sys.stderr)
        return 1

    CL.write_text(embedded)
    print(f"wrote {CL} ({len(embedded)} bytes) verbatim from "
          f"getEmbeddedKernelSource() in {CPP.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
