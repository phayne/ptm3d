#!/usr/bin/env python3
"""Refuse any OpenCL fill call (clEnqueueFillBuffer and kin) in the repository (PTM-1060).

On the AMD Radeon PRO W6800X under Apple OpenCL 1.2, clEnqueueFillBuffer returns
CL_SUCCESS and leaves the buffer holding a garbage pattern. This was measured
on 2026-08-16 in the radiosity solver: a buffer seeded to 12345.0 came back as
-1.57e6. A comment in radiosity_opencl.h warned against the call, but it came
back in a development version of the compensated thermal column's T_lo reset
(2026-12). Every CPU check passed there, because the OpenCL CPU device fills
correctly. On the GPU it
started each equilibration from a uniform garbage T_lo: -7e-16 on one die and
about 6e+31 on a two-die pool. The two-die result was up to 18.9 K wrong on
every face. A comment did not keep the call out, so this check does.

Zero a buffer with a blocking clEnqueueWriteBuffer of host zeros, or with
clEnqueueCopyBuffer from a buffer that was zeroed that way.

Scans every C, C++, Objective-C, OpenCL and Python source in the repository
(build trees, third_party and .git excepted): the engine, its tests and tools, the
GUI and the scripts. It refuses clEnqueueFillBuffer and clEnqueueFillImage (same
driver entry point, never validated here), and PyOpenCL's enqueue_fill_buffer /
enqueue_fill_image. Mentions in comments are allowed; a call (the name followed by
an opening parenthesis, outside a comment) is not. At GPU initialization the engine
also checks that its own zeroing method zeroes (OpenCLContext::verifyBufferZeroing).
Exit 0 = clean, 1 = a call was found (each one printed as file:line).

Usage: python3 scripts/check_no_fill_buffer.py [--self-test]
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
C_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".inc", ".inl", ".m", ".mm", ".cl"}
PY_SUFFIXES = {".py", ".pyx"}
SKIP_DIRS = {".git", "third_party", "node_modules", "__pycache__"}
CALL = re.compile(r"\b(clEnqueueFillBuffer|clEnqueueFillImage|enqueue_fill_buffer|enqueue_fill_image)\s*\(")


def strip_comments(text, python=False):
    """Remove comments, keeping line structure (string literals are rare here and not special-cased)."""
    if python:
        return re.sub(r"#[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def calls_in(text, python=False):
    return [i + 1 for i, line in enumerate(strip_comments(text, python).split("\n")) if CALL.search(line)]


def sources(root):
    """Every C-family, OpenCL and Python source under root, outside build trees and vendored code."""
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).parts
        if any(p in SKIP_DIRS or p.startswith("build") for p in rel[:-1]):
            continue
        if path.is_file() and (path.suffix in C_SUFFIXES or path.suffix in PY_SUFFIXES):
            if path.resolve() != Path(__file__).resolve():
                yield path


def self_test():
    bad = "void f() {\n  // clEnqueueFillBuffer( is fine in a comment\n  clEnqueueFillBuffer(q, b, &z, 4, 0, n, 0, 0, 0);\n}\n"
    good = "/* clEnqueueFillBuffer(q, ...) */\nvoid f() { clEnqueueWriteBuffer(q, b, CL_TRUE, 0, n, z, 0, 0, 0); }\n"
    assert calls_in(bad) == [3], calls_in(bad)
    assert calls_in(good) == [], calls_in(good)
    img = "x = 1;\nclEnqueueFillImage (q, im, c, o, r, 0, 0, 0);\n"
    assert calls_in(img) == [2], calls_in(img)
    py_bad = "import pyopencl as cl\n# cl.enqueue_fill_buffer( in a comment\ncl.enqueue_fill_buffer(q, b, z, 0, n)\n"
    assert calls_in(py_bad, python=True) == [3], calls_in(py_bad, python=True)
    names = {p.relative_to(REPO).as_posix() for p in sources(REPO)}
    for must in ("src/cpp/gpu/thermal_opencl.cpp", "src/cpp/gpu/radiosity_opencl.cpp", "src/cpp/gpu/bvh_opencl.cpp",
                 "src/cpp/gpu/thermal_kernels.cl", "src/cpp/gpu/radiosity_kernels.cl", "src/cpp/gpu/opencl_config.h"):
        assert must in names, f"scan does not cover {must}"
    assert not any(n.startswith(("build", "third_party/")) for n in names)
    print(f"check_no_fill_buffer self-test: PASS (C, OpenCL and Python calls are caught on their line; comments "
          f"are not; the scan covers {len(names)} sources including every OpenCL host file and kernel)")


def main():
    if "--self-test" in sys.argv:
        self_test()
        return 0
    hits = []
    n = 0
    for path in sources(REPO):
        n += 1
        for line in calls_in(path.read_text(errors="replace"), python=path.suffix in PY_SUFFIXES):
            hits.append(f"{path.relative_to(REPO)}:{line}")
    if hits:
        print("FAIL: an OpenCL fill call is made (it returns CL_SUCCESS and leaves garbage on the W6800X / "
              "Apple OpenCL 1.2; PTM-1060). Use a blocking clEnqueueWriteBuffer of host zeros:")
        for h in hits:
            print("  " + h)
        return 1
    print(f"check_no_fill_buffer: PASS (no OpenCL fill call in {n} C, OpenCL and Python sources)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
