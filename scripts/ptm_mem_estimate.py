#!/usr/bin/env python3
"""Estimate the resident memory of a PTM3D run before it starts.

Two terms dominate the engine's resident memory: the absorbed-illumination
series held for the thermal solve, n_faces x n_steps x n_components x 8 bytes
(float64, three components: direct, primary reflected, primary infrared), and
the sparse view-factor matrix, nnz x 12 bytes (int32 column index and float64
value). The estimate is compared with physical RAM and reported as ok, warn
(above 75 percent of RAM), over (above RAM) or unknown (RAM not determined).
The command line prints the report and exits 1 when the verdict is over, or,
with --strict, also warn or unknown, and 0 otherwise. check_memory can also be
imported.

Usage::

    python3 scripts/ptm_mem_estimate.py --faces 100000 --steps 360
    python3 scripts/ptm_mem_estimate.py --faces 500000 --steps 1440 --vf-nnz 8e8
"""
from __future__ import annotations

import argparse
import os
import sys

GiB = 1024.0 ** 3


def estimate_illum_series_bytes(n_faces: int, n_steps: int,
                                n_components: int = 3,
                                dtype_bytes: int = 8) -> int:
    """Resident size of the absorbed-illumination series.

    Parameters
    ----------
    n_faces, n_steps : int
        Number of facets and of time steps held.
    n_components : int, optional
        Flux components per facet and step, default 3.
    dtype_bytes : int, optional
        Bytes per value, default 8 (float64).

    Returns
    -------
    int
        n_faces x n_steps x n_components x dtype_bytes [bytes].
    """
    return int(n_faces) * int(n_steps) * int(n_components) * int(dtype_bytes)


def estimate_vf_bytes(nnz: int, bytes_per_nnz: int = 12) -> int:
    """Resident size of the sparse view-factor matrix.

    Parameters
    ----------
    nnz : int
        Number of nonzero entries. 0 or None gives 0.
    bytes_per_nnz : int, optional
        Bytes per entry, default 12 (int32 column index and float64 value).

    Returns
    -------
    int
        nnz x bytes_per_nnz [bytes].
    """
    return int(nnz) * int(bytes_per_nnz) if nnz else 0


def physical_ram_bytes() -> int:
    """Total physical RAM [bytes] from sysconf or ``sysctl hw.memsize``, 0 if neither works."""
    try:  # POSIX (Linux, macOS)
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        pass
    try:  # macOS fallback via sysctl
        import subprocess
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"])
        return int(out.strip())
    except Exception:
        return 0


def check_memory(n_faces: int, n_steps: int, *, n_components: int = 3,
                 vf_nnz: int = 0, ram_bytes: int | None = None,
                 headroom_frac: float = 0.75) -> dict:
    """Compare the estimated resident memory of a run with physical RAM.

    Parameters
    ----------
    n_faces, n_steps : int
        Number of facets and of time steps in the illumination series.
    n_components : int, optional
        Flux components per facet and step, default 3.
    vf_nnz : int, optional
        Nonzero entries of the view-factor matrix, default 0 (no matrix).
    ram_bytes : int or None, optional
        RAM to compare with [bytes]. None (default) detects it with
        physical_ram_bytes.
    headroom_frac : float, optional
        Fraction of RAM above which the verdict is 'warn', default 0.75.

    Returns
    -------
    dict
        illum_bytes, vf_bytes, total_bytes, ram_bytes [bytes], headroom_frac,
        and verdict: 'over' when the total exceeds RAM, 'warn' when it exceeds
        headroom_frac of RAM, 'ok' otherwise, and 'unknown' when RAM is 0
        (not determined).
    """
    illum = estimate_illum_series_bytes(n_faces, n_steps, n_components)
    vf = estimate_vf_bytes(vf_nnz)
    total = illum + vf
    ram = physical_ram_bytes() if ram_bytes is None else ram_bytes
    if not ram:
        verdict = "unknown"
    elif total > ram:
        verdict = "over"
    elif total > headroom_frac * ram:
        verdict = "warn"
    else:
        verdict = "ok"
    return dict(illum_bytes=illum, vf_bytes=vf, total_bytes=total,
                ram_bytes=ram, verdict=verdict,
                headroom_frac=headroom_frac)


def format_report(r: dict) -> str:
    """Text report of a check_memory result in GiB, with a remedy line unless the verdict is ok."""
    def g(b):
        return f"{b / GiB:.2f} GiB"
    lines = [
        f"illumination series : {g(r['illum_bytes'])}",
        f"view-factor matrix  : {g(r['vf_bytes'])}",
        f"TOTAL resident est. : {g(r['total_bytes'])}",
        f"physical RAM        : {g(r['ram_bytes']) if r['ram_bytes'] else 'unknown'}",
        f"verdict             : {r['verdict'].upper()}",
    ]
    if r["verdict"] == "over":
        lines.append("  -> OVER RAM: reduce faces/steps, use sparse VF, or stream "
                     "(set PTM_RAM_ILLUM_MAX_GB below the series size).")
    elif r["verdict"] == "warn":
        lines.append(f"  -> above {int(r['headroom_frac']*100)}% of RAM: risky on this "
                     "host; consider chunking the output window.")
    elif r["verdict"] == "unknown":
        lines.append("  -> RAM undeterminable; cannot certify this fits. Verify manually.")
    return "\n".join(lines)


def main(argv=None):
    """Print the report. Return 1 on 'over' (with --strict also 'warn', 'unknown'), else 0."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--faces", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--components", type=int, default=3)
    p.add_argument("--vf-nnz", type=float, default=0, help="view-factor non-zeros")
    p.add_argument("--ram-gib", type=float, default=None,
                   help="override detected RAM (GiB) for what-if estimates")
    p.add_argument("--strict", action="store_true",
                   help="exit nonzero on 'over' (or 'warn'/'unknown')")
    args = p.parse_args(argv)
    ram = int(args.ram_gib * GiB) if args.ram_gib is not None else None
    r = check_memory(args.faces, args.steps, n_components=args.components,
                     vf_nnz=int(args.vf_nnz), ram_bytes=ram)
    print(format_report(r))
    if args.strict and r["verdict"] in ("over", "warn", "unknown"):
        return 1
    if r["verdict"] == "over":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
