#!/usr/bin/env python3
"""Compare two PTMTOPO icosphere topography files of the same resolution.

Reads the vertex positions and vertex elevations of both files (the layout
written by MeshUtils::exportMeshToFile) and prints the elevation range of
each, the vertex radius range relative to 1737.4 km, and the maximum, mean and
rms of the differences in elevation and in vertex radius [m]. For resolutions
up to 8 it also prints the Spearman rank correlation of the paired values
(needs scipy). Exits 1 on a file without the PTMTOPO magic.

    python3 scripts/dem/compare_topo.py a.bin b.bin --res 7
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


# Vertex and face counts of an icosphere of each resolution (10 * 4^res + 2, 20 * 4^res)
N_V_BY_RES = {
    3: 642,        4: 2562,       5: 10242,      6: 40962,
    7: 163842,     8: 655362,     9: 2621442,    10: 10485762, 11: 41943042,
}
N_F_BY_RES = {
    3: 1280,       4: 5120,       5: 20480,      6: 81920,
    7: 327680,     8: 1310720,    9: 5242880,    10: 20971520, 11: 83886080,
}


def read_topo(path: Path, n_v: int, n_f: int):
    """Read vertex positions and elevations from a PTMTOPO file.

    The counts in the file header are not read. The caller's ``n_v`` and
    ``n_f`` set the block sizes.

    Parameters
    ----------
    path : Path
        PTMTOPO file.
    n_v, n_f : int
        Vertex and face counts.

    Returns
    -------
    verts : ndarray, shape (n_v, 3)
        Vertex positions [m].
    elev : ndarray, shape (n_v,)
        Vertex elevations [m].
    """
    HEADER = 27   # magic (7 bytes), int32 resolution, uint64 vertex and face counts
    with open(path, 'rb') as f:
        magic = f.read(7)
        if magic != b'PTMTOPO':
            sys.exit(f'{path}: bad magic {magic!r}')
        f.seek(HEADER)
        verts = np.frombuffer(f.read(n_v * 24), dtype=np.float64).reshape(-1, 3)
        f.seek(12 * n_f, 1)         # skip the faces (3 int32 each)
        elev  = np.frombuffer(f.read(n_v * 8),  dtype=np.float64)
    return verts, elev


def main():
    """Print the comparison of the two files named on the command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument('a', help='first PTMTOPO file (e.g. canonical)')
    ap.add_argument('b', help='second PTMTOPO file (e.g. regenerated)')
    ap.add_argument('--res', type=int, required=True)
    args = ap.parse_args()

    n_v = N_V_BY_RES[args.res]
    n_f = N_F_BY_RES[args.res]

    va, ea = read_topo(Path(args.a), n_v, n_f)
    vb, eb = read_topo(Path(args.b), n_v, n_f)

    ra = np.linalg.norm(va, axis=1)
    rb = np.linalg.norm(vb, axis=1)
    de = ea - eb
    dr = ra - rb

    print(f'{"":<24} {args.a}  vs  {args.b}')
    print(f'  vertices: {n_v},  faces: {n_f}')
    print(f'  elev    : a={ea.min():+8.1f} … {ea.max():+8.1f}   '
          f'b={eb.min():+8.1f} … {eb.max():+8.1f}   m')
    print(f'  radii   : a-R range {ra.min()-1737400:+.0f} … {ra.max()-1737400:+.0f} m   '
          f'b-R range {rb.min()-1737400:+.0f} … {rb.max()-1737400:+.0f} m')
    print(f'  |Δelev| : max={np.abs(de).max():.2f} m   mean={np.abs(de).mean():.3f} m   '
          f'rms={np.sqrt((de**2).mean()):.3f} m')
    print(f'  |Δradius|: max={np.abs(dr).max():.2f} m   mean={np.abs(dr).mean():.3f} m   '
          f'rms={np.sqrt((dr**2).mean()):.3f} m')

    # Spearman rank correlation of the paired values, a scale-free measure of
    # agreement. Skipped above 1e6 vertices (resolution 9 and up) to limit memory.
    if n_v <= 1_000_000:
        from scipy import stats
        rho_e, _ = stats.spearmanr(ea, eb)
        rho_r, _ = stats.spearmanr(ra, rb)
        print(f'  Spearman: elev rho={rho_e:.6f}  radii rho={rho_r:.6f}')


if __name__ == '__main__':
    main()
