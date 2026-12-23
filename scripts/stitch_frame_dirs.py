#!/usr/bin/env python3
"""Stitch per-step frame files from sequential chunk directories into one sequence.

With --keep-time-series, run_yearlong_wedge_safe.py writes per-step frames
``<chunk>/<field>/<field>_<n>.bin`` into each chunk directory, numbered from
zero in each chunk. ptm_merge_chunks merges only the statistics, so this script
links every frame of the chunks, in the order the directories are given, to
``<out-dir>/<field>/<field>_<n>.bin`` with one increasing index. Frames are
hard-linked, or copied when the link fails (for example across file systems),
and an existing file of the same name is replaced. A chunk without the field
directory is skipped with a warning. The exit status is 0.

Usage::

    python3 scripts/stitch_frame_dirs.py --field temperature \\
        --chunk-dirs RUN/chunk_000 RUN/chunk_001 --out-dir RUN
"""
from __future__ import annotations
import argparse
import re
import shutil
from pathlib import Path


def main() -> int:
    """Link or copy the frames of every chunk into the output directory and return 0."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--field", required=True,
                    help="frame subdirectory name, e.g. temperature/illumination/"
                         "direct_solar/primary_reflected/primary_ir")
    ap.add_argument("--chunk-dirs", nargs="+", required=True, type=Path,
                    help="chunk directories IN TEMPORAL ORDER (chunk_000 chunk_001 ...)")
    ap.add_argument("--out-dir", required=True, type=Path,
                    help="run-level output dir; frames written to <out-dir>/<field>/")
    ap.add_argument("--width", type=int, default=0,
                    help="zero-pad width of output index; 0 (default) = the engine's rule, "
                         "max(6, digits(total frames - 1)), so a lexicographic sort of the "
                         "output is its numeric order")
    a = ap.parse_args()

    dst_dir = a.out_dir / a.field
    dst_dir.mkdir(parents=True, exist_ok=True)

    # The default width follows the engine: at least 6 digits, enough for the
    # last index, so a lexicographic sort is the numeric order.
    if a.width <= 0:
        n_all = sum(1 for cd in a.chunk_dirs if (cd / a.field).is_dir()
                    for p in (cd / a.field).glob(f"{a.field}_*.bin")
                    if re.fullmatch(re.escape(a.field) + r"_\d+\.bin", p.name))
        a.width = max(6, len(str(max(n_all - 1, 0))))

    global_idx = 0
    n_total = 0
    for cd in a.chunk_dirs:
        src_field_dir = cd / a.field
        if not src_field_dir.is_dir():
            print(f"[stitch] WARNING: {src_field_dir} missing -- skipping (this chunk "
                  "may not have had frames for this field, or was run before "
                  "--keep-time-series).")
            continue
        files = sorted(src_field_dir.glob(f"{a.field}_*.bin"),
                       key=lambda p: int(p.name.rsplit("_", 1)[1][:-4]))
        for f in files:
            dst = dst_dir / f"{a.field}_{global_idx:0{a.width}d}.bin"
            if dst.exists():
                dst.unlink()
            try:
                import os
                os.link(f, dst)
            except OSError:
                shutil.copy2(f, dst)
            global_idx += 1
        print(f"[stitch] {src_field_dir} -> {len(files)} frames (global idx "
              f"{global_idx - len(files)}..{global_idx - 1})")
        n_total += len(files)

    print(f"[stitch] TOTAL {n_total} frames written to {dst_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
