#!/usr/bin/env python3
"""Compare a lagged indirect-flux series with the converged one, face by face.

usage: lagdq.py WIN [LAG_NAME]

Reads two indirect-flux series (PTMIDS01 files, as written with the engine's
PTM_INDIRECT_SERIES_OUT) from series/ in the study directory: the converged series
of a run with 64 equilibration lunations, whose last 3000 steps match the 24
equilibration lunations and the window of the second run, and the lagged series
LAG_NAME of a 24-lunation run after a single coupling sweep (3000 steps). Faces
are grouped by the illumination classes (score.classes) of a radiation-off run.
For the total flux and each band, and for N = 2, 4 and 8, it prints per class the
median of dq/q = <q_lag>/<q_conv> - 1 over the first 24 - N lunations and the 90th
and 99th percentiles of |dq/q|, for faces with <q_conv> > 0.05 W m^-2. It then
prints the same after each face's lagged series is scaled by its converged-to-lagged
mean ratio over the last N lunations, and the mesh median of dq/q in each lunation.
"""
import sys, numpy as np
sys.path.insert(0, '/Users/paha3326/projects/spinup_2026-11-08/tools'); import score as S
K = '/Users/paha3326/projects/spinup_2026-11-08'


def load(p):
    """Read a PTMIDS01 indirect-flux series.

    Returns a dict with the total flux 'tot', and the bands 'vis' and 'ir' when the
    file has them, each of shape (nF, nT) [W m^-2], and the first step index 'lo'.
    """
    raw = open(p, 'rb').read()
    assert raw[:8] == b'PTMIDS01'
    nF, nT, lo = np.frombuffer(raw[8:32], '<u8'); bands = raw[32]
    a = np.frombuffer(raw[33:], '<f4'); n = int(nF * nT)
    out = {'tot': a[:n].reshape(nF, nT), 'lo': int(lo)}
    if bands: out['vis'] = a[n:2 * n].reshape(nF, nT); out['ir'] = a[2 * n:3 * n].reshape(nF, nT)
    return out


w = sys.argv[1]
Tr = load(f'{K}/series/TRf64_{w}.ids'); Lg = load(f'{K}/series/' + (sys.argv[2] if len(sys.argv) > 2 else f'LAG1_E24_{w}') + '.ids')
nE = Lg['tot'].shape[1]; assert nE == 3000, nE
off = Tr['tot'].shape[1] - nE
cls = S.classes(f'{S.R}/TR64_{w}')
P = 120; nl = 24   # steps per lunation, and lunations of equilibration before the 120-step window


def lun(a, b0, b1):  # per-face mean over equilibration lunations [b0, b1)
    return a[:, b0 * P:b1 * P].astype(float).mean(1)


for band in ('tot', 'ir', 'vis'):
    if band not in Lg: continue
    C = Tr[band][:, off:]; L = Lg[band]
    print(f'== {w} band {band}')
    for N in (2, 4, 8):
        hist = slice(0, (nl - N) * P)
        qc = C[:, hist].astype(float).mean(1); ql = L[:, hist].astype(float).mean(1)
        ok = qc > 0.05
        dq = ql / np.where(ok, qc, 1) - 1
        # Per-face scale factor from the means over the last N equilibration lunations
        rc = lun(C, nl - N, nl); rl = lun(L, nl - N, nl)
        ratio = np.where(rl > 1e-6, rc / np.maximum(rl, 1e-12), 1.0)
        dqa = ql * ratio / np.where(ok, qc, 1) - 1
        s = f'  N_fine {N}: history = first {nl - N} lunations;'
        for nm, m in cls.items():
            mm = m & ok
            if mm.sum() < 5: s += f' {nm} n{mm.sum()};'; continue
            a, b = np.abs(dq[mm]), np.abs(dqa[mm])
            s += (f' {nm} n{mm.sum()} lag med {np.median(dq[mm])*100:+.1f}% |p90| {np.percentile(a,90)*100:.1f}% |p99| '
                  f'{np.percentile(a,99)*100:.1f}% | rescaled med {np.median(dqa[mm])*100:+.1f}% |p90| {np.percentile(b,90)*100:.1f}% '
                  f'|p99| {np.percentile(b,99)*100:.1f}%;')
        print(s)
    # Mesh median of dq/q in each lunation, faces with <q_conv> > 0.05 W m^-2
    row = []
    for k in range(nl):
        qc = lun(C, k, k + 1); ql = lun(L, k, k + 1); ok = qc > 0.05
        row.append(f'{np.median(ql[ok]/qc[ok]-1)*100:+.0f}' if ok.sum() > 5 else 'na')
    print('  per-lunation median dq/q [%] (lunation 0 = W-24P): ' + ' '.join(row))
