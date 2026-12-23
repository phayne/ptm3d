#!/usr/bin/env python3
"""Reciprocity residual of a sparse view-factor matrix file.

Exact view factors satisfy A_i F_ij = A_j F_ji. The script reads a sparse
view-factor file in the engine's binary CSR format and the mesh PLY it was
built on, and prints statistics of the relative residual
|A_i F_ij - A_j F_ji| / (0.5 (A_i F_ij + A_j F_ji)) over the pairs stored in
both directions with both entries at least --min-significant, overall and in
bands of max(F_ij, F_ji). The engine's standard builder gives every computed
pair A_i F_ij = A_j F_ji but selects partners per face, so a pair can be
stored in one direction only. A matrix estimated by Monte Carlo sampling also
carries sampling noise, with a relative error of about 1/sqrt(M F) for M
samples. A bad file header, an unsupported version, a mesh that does not
match or has non-triangular faces stops the script with exit status 1. scipy
and plyfile are required.

Usage::

    python3 src/python/vf_reciprocity.py --vfm FILE --mesh MESH.ply
        [--sample-rows N] [--min-significant F]
"""
from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np


# Magic number of the sparse view-factor file, "VFFM" as a character constant
MAGIC_VFM = 0x5646464D
# Versions 1 and 2 share the layout. In version 1 the near-field entries come
# from an older one-sided estimator, about 22% low for faces that share an edge
# or vertex. Version 2 uses the near-field quadrature over both faces.
VERSION_VFM_MIN = 1
VERSION_VFM_MAX = 2


def read_vfm(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a sparse view-factor file.

    The layout, in native byte order: magic and version (uint32), n_rows,
    n_cols and nnz (uint64), n_rows + 1 row pointers (int32), nnz column
    indices (int32) and nnz values (float64). A version 1 file is read with a
    notice on standard error.

    Parameters
    ----------
    path : pathlib.Path
        View-factor file.

    Returns
    -------
    row_ptr : ndarray of int32, shape (n_rows + 1,)
        Row pointers.
    col_idx : ndarray of int32, shape (nnz,)
        Column indices.
    vals : ndarray of float64, shape (nnz,)
        View factors F_ij.

    Raises
    ------
    SystemExit
        If the magic number is wrong or the version is not 1 or 2.
    """
    with open(path, "rb") as f:
        magic, version = struct.unpack("II", f.read(8))
        if magic != MAGIC_VFM:
            raise SystemExit(f"Bad magic 0x{magic:08X} in {path}")
        if not VERSION_VFM_MIN <= version <= VERSION_VFM_MAX:
            raise SystemExit(f"Unsupported VFM version {version}")
        if version < VERSION_VFM_MAX:
            print(f"NOTE: {path} is VFM v{version} -- its near-field entries come from "
                  f"the one-sided estimator retired 2026-08-23, not the current one.",
                  file=sys.stderr)
        nrows, ncols, nnz = struct.unpack("QQQ", f.read(24))
        row_ptr = np.frombuffer(f.read((nrows + 1) * 4), dtype=np.int32)
        col_idx = np.frombuffer(f.read(nnz * 4), dtype=np.int32)
        vals = np.frombuffer(f.read(nnz * 8), dtype=np.float64)
    return row_ptr.copy(), col_idx.copy(), vals.copy()


def read_ply_face_areas(path: Path) -> np.ndarray:
    """Triangle areas of a PLY mesh, read with plyfile.

    Parameters
    ----------
    path : pathlib.Path
        Mesh PLY file, ASCII or binary.

    Returns
    -------
    ndarray of float64, shape (n_faces,)
        Face areas [squared mesh length unit].

    Raises
    ------
    SystemExit
        If the face element has no ``vertex_indices`` or ``vertex_index``
        list, or the faces are not triangles.
    """
    from plyfile import PlyData
    pd = PlyData.read(str(path))
    v = np.stack(
        [np.asarray(pd["vertex"]["x"], dtype=np.float64),
         np.asarray(pd["vertex"]["y"], dtype=np.float64),
         np.asarray(pd["vertex"]["z"], dtype=np.float64)],
        axis=1,
    )
    # Index list under either of its usual names
    face_data = pd["face"].data
    idx_field = None
    for name in ("vertex_indices", "vertex_index"):
        if name in face_data.dtype.names:
            idx_field = name
            break
    if idx_field is None:
        raise SystemExit(f"No vertex_indices field in face element of {path}; "
                         f"got fields {face_data.dtype.names}")
    raw = face_data[idx_field]
    if isinstance(raw[0], np.ndarray):
        faces = np.stack([np.asarray(r, dtype=np.int64) for r in raw])
    else:
        faces = np.asarray(raw, dtype=np.int64)
    if faces.shape[1] != 3:
        raise SystemExit(f"Non-triangular faces (shape={faces.shape}) in {path}")

    p0 = v[faces[:, 0]]
    p1 = v[faces[:, 1]]
    p2 = v[faces[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    return 0.5 * np.linalg.norm(cross, axis=1)


def reciprocity_stats(row_ptr: np.ndarray, col_idx: np.ndarray,
                      vals: np.ndarray, areas: np.ndarray,
                      min_significant: float = 1e-5,
                      sample: int = 0) -> dict:
    """Statistics of the reciprocity residual.

    For each pair i < j stored in either direction, with both F_ij and F_ji at
    least min_significant, the residual is
    |A_i F_ij - A_j F_ji| / (0.5 (A_i F_ij + A_j F_ji)).

    Parameters
    ----------
    row_ptr, col_idx, vals : ndarray
        CSR arrays of F, as from ``read_vfm``.
    areas : ndarray, shape (N,)
        Face areas.
    min_significant : float, optional
        Smallest F_ij and F_ji of a tested pair. Default 1e-5.
    sample : int, optional
        If positive and smaller than the number of pairs, test only this many
        pairs drawn at random (seed 0) before the significance filter.
        Default 0, all pairs.

    Returns
    -------
    dict
        ``n_significant_pairs`` (pairs tested), ``n_skipped_small`` (pairs
        failing the filter, including those stored in one direction only),
        ``n_unpaired_after_compaction`` (pairs stored in one direction only),
        ``max``, ``mean``, ``rms``, ``p50``, ``p90``, ``p99``, ``p99.9`` of the
        residual (NaN when no pair is tested), and ``bands``, a list of dicts
        with ``F_lo``, ``F_hi``, ``n``, ``max``, ``mean``, ``p99`` for the
        non-empty bands [F_lo, F_hi) of max(F_ij, F_ji) from 1e-5 to 1.
    """
    from scipy.sparse import csr_matrix

    n = len(row_ptr) - 1
    F = csr_matrix((vals, col_idx, row_ptr), shape=(n, n))

    # Pairs stored in either direction: the pattern of F + F^T
    Ft = F.transpose().tocsr()
    pattern = (F + Ft).tocoo()
    rows = pattern.row
    cols = pattern.col

    # Count each pair once (i < j)
    keep = rows < cols
    rows = rows[keep]
    cols = cols[keep]

    if sample and sample < len(rows):
        rng = np.random.default_rng(0)
        sel = rng.choice(len(rows), size=sample, replace=False)
        rows = rows[sel]
        cols = cols[sel]

    # F_ij and F_ji of each pair, 0 where not stored
    F_ij = np.asarray(F[rows, cols]).ravel()
    F_ji = np.asarray(F[cols, rows]).ravel()

    n_unpaired_after_compaction = int(np.sum(np.minimum(F_ij, F_ji) <= 0.0))

    # Both entries must be stored and at least min_significant. A pair stored
    # in one direction only reflects the selection of entries per row (partner
    # selection in the standard builder, the max_neighbors cap in the Monte
    # Carlo builder), not the accuracy of the stored values.
    sig = (np.minimum(F_ij, F_ji) >= min_significant)
    n_skipped_small = int(np.sum(~sig))
    rows = rows[sig]; cols = cols[sig]
    F_ij = F_ij[sig]; F_ji = F_ji[sig]

    AiF = areas[rows] * F_ij
    AjF = areas[cols] * F_ji
    denom = 0.5 * (AiF + AjF) + 1e-30
    residuals = np.abs(AiF - AjF) / denom

    # Residual by band of max(F_ij, F_ji). A Monte Carlo estimate of F has
    # variance F (1 - F)/M, so its relative error grows as 1/sqrt(M F) for
    # small F.
    Fmax = np.maximum(F_ij, F_ji)
    bands = []
    for lo, hi in [(1e-5, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2),
                   (1e-2, 1e-1), (1e-1, 1.0)]:
        mask = (Fmax >= lo) & (Fmax < hi)
        if mask.sum() == 0:
            continue
        bands.append({
            "F_lo": lo,
            "F_hi": hi,
            "n":    int(mask.sum()),
            "max":  float(residuals[mask].max()),
            "mean": float(residuals[mask].mean()),
            "p99":  float(np.percentile(residuals[mask], 99.0)),
        })

    return {
        "n_significant_pairs":         int(len(residuals)),
        "n_skipped_small":             n_skipped_small,
        "n_unpaired_after_compaction": n_unpaired_after_compaction,
        "max":      float(residuals.max())  if len(residuals) else float("nan"),
        "mean":     float(residuals.mean()) if len(residuals) else float("nan"),
        "rms":      float(np.sqrt(np.mean(residuals**2))) if len(residuals) else float("nan"),
        "p50":      float(np.percentile(residuals, 50.0)) if len(residuals) else float("nan"),
        "p90":      float(np.percentile(residuals, 90.0)) if len(residuals) else float("nan"),
        "p99":      float(np.percentile(residuals, 99.0)) if len(residuals) else float("nan"),
        "p99.9":    float(np.percentile(residuals, 99.9)) if len(residuals) else float("nan"),
        "bands":    bands,
    }


def main():
    """Parse the command line, read the mesh and the matrix, and print the statistics."""
    p = argparse.ArgumentParser()
    p.add_argument("--vfm", required=True, type=Path)
    p.add_argument("--mesh", required=True, type=Path)
    p.add_argument("--sample-rows", type=int, default=0,
                   help="If >0, sample only this many rows for the residual scan "
                        "(faster on huge VFMs). 0 = full matrix.")
    p.add_argument("--min-significant", type=float, default=1e-5)
    args = p.parse_args()

    print(f"Loading mesh PLY: {args.mesh}")
    t0 = time.time()
    areas = read_ply_face_areas(args.mesh)
    print(f"  {len(areas):,} faces  ({time.time() - t0:.1f}s)")
    print(f"  area: min={areas.min():.3g}  mean={areas.mean():.3g}  max={areas.max():.3g} m^2")

    print(f"\nLoading VFM:    {args.vfm}")
    t0 = time.time()
    row_ptr, col_idx, vals = read_vfm(args.vfm)
    print(f"  N={len(row_ptr)-1:,}  nnz={len(vals):,}  ({time.time() - t0:.1f}s)")
    if len(row_ptr) - 1 != len(areas):
        raise SystemExit(
            f"Face-count mismatch: VFM N={len(row_ptr)-1}, mesh faces={len(areas)}"
        )
    print(f"  values: min={vals.min():.3g}  median={np.median(vals):.3g}  max={vals.max():.3g}")

    print(f"\nReciprocity scan "
          f"(min_significant={args.min_significant}, "
          f"sample_rows={'ALL' if args.sample_rows == 0 else args.sample_rows})...")
    t0 = time.time()
    stats = reciprocity_stats(row_ptr, col_idx, vals, areas,
                              min_significant=args.min_significant,
                              sample=args.sample_rows)
    elapsed = time.time() - t0
    print(f"  scan time: {elapsed:.1f}s")
    print()
    print(f"  Significant pairs scanned:    {stats['n_significant_pairs']:,}")
    print(f"  Skipped (one side compacted): {stats['n_unpaired_after_compaction']:,}")
    print(f"  Skipped (min < threshold):    {stats['n_skipped_small']:,}")
    print()
    print(f"  Relative residual |A_i F_ij − A_j F_ji| / mean(...):")
    print(f"    max     = {stats['max']:.3e}")
    print(f"    mean    = {stats['mean']:.3e}")
    print(f"    rms     = {stats['rms']:.3e}")
    print(f"    p50     = {stats['p50']:.3e}")
    print(f"    p90     = {stats['p90']:.3e}")
    print(f"    p99     = {stats['p99']:.3e}")
    print(f"    p99.9   = {stats['p99.9']:.3e}")
    print()
    print("  Stratified by max(F_ij, F_ji)  — MC relative error ~ 1/sqrt(MF):")
    print(f"    {'F range':<18}  {'n pairs':>14}  {'mean':>10}  {'p99':>10}  {'max':>10}")
    for b in stats["bands"]:
        rng = f"[{b['F_lo']:.0e}, {b['F_hi']:.0e})"
        print(f"    {rng:<18}  {b['n']:>14,}  "
              f"{b['mean']:>10.3e}  {b['p99']:>10.3e}  {b['max']:>10.3e}")


if __name__ == "__main__":
    main()
