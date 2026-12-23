#!/usr/bin/env python3
"""Compare the numba column model with the engine on the engine's own forcing.

Reads the absorbed flux of an engine run (a PTMFLXR1 file written with
PTM_DUMP_ABSORBED, with its .et epochs), a depth grid, and two PTMT states: the
state the run started from, 8 lunations before the window, and the run's state at
the window start. From the first state it marches 960 steps (8 lunations of 120
steps) with col_engine and Qb = 0.022 W m^-2, then prints the largest and mean
difference from the second state at selected nodes, and the face and node of the
largest difference. The input paths are fixed in the script.
"""
import sys, time, numpy as np
sys.path.insert(0, '/Users/paha3326/projects/spinup_2026-11-08/tools'); import col_engine as C, score as S
K = '/Users/paha3326/projects/spinup_2026-11-08'
raw = open(f'{K}/tables/abs_PAR8_203009.bin', 'rb').read(); ns, nf = np.frombuffer(raw[8:24], '<u8')
F = np.frombuffer(raw[24:], '<f8').reshape(ns, nf); et = np.fromfile(f'{K}/tables/abs_PAR8_203009.bin.et', '<f8')
z = S.grid(f'{K}/runs/TR64_203009'); G = C.Grid(z, 0.022)
T0, _ = C.read_state(f'{K}/states/TRD8_203009.bin'); Te, _ = C.read_state(f'{K}/states/PAR8_W_203009.bin')
neq = 960; t = time.time()
T = C.advance(G, T0, F[:neq + 1], np.diff(et[:neq + 1]))
print(f'march {neq} steps: {time.time()-t:.1f} s; T0 surface range {T0[:,0].min():.2f}-{T0[:,0].max():.2f}')
d = T - Te
for j in (0, 1, 3, 6, 10, 15, 22):
    print(f'node {j:2d} z={z[j]*100:7.3f} cm: max|py-eng| {np.abs(d[:,j]).max():.2e}  mean {d[:,j].mean():+.2e}')
print('worst face', np.unravel_index(np.abs(d).argmax(), d.shape), np.abs(d).max())
