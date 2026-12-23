#!/usr/bin/env python3
"""Build a spin-up seed by replaying the engine's own forcing of the preceding years.

usage: replay.py WIN NFINE [--years-block B] [--replays R] [--no-project] [--tag TAG] [--coarse M]

Reads the absorbed flux of a run with 24 equilibration lunations (a PTMFLXR1 file
written with PTM_DUMP_ABSORBED, with its .et epochs) and takes the last B eclipse
years of its equilibration grid before the window as a block (default B = 1). The
block is replayed R times (default 4) as a periodic forcing, with the seam from its
last to its first sample spanning one step, starting from a conductive profile in
radiative balance with the block-mean flux. After replay R-1 the changes of the deep
node over the last two replays give rho = d2/d1. Where 0 < rho < 0.9 and
|d1| > 1e-6 K the whole column is extrapolated by rho/(1 - rho) times its last change
(Aitken) and held at or above T_geo (skipped with --no-project). After the last
replay the columns are marched from the block start to t_inj = W - NFINE synodic
months, and the state is written into a copy of the reference state for t_inj as
states/<TAG><NFINE>_<WIN>.bin, with a JSON summary. --coarse M keeps every M-th
sample of the block before t_inj and every sample after it.
"""
import sys, time, json, argparse, numpy as np
sys.path.insert(0, '/Users/paha3326/projects/spinup_2026-11-08/tools')
import col_engine as C, score as S

K = '/Users/paha3326/projects/spinup_2026-11-08'
PYR = 346.62 * 86400.0            # eclipse year [s]


def main():
    """Replay the block, project, march to t_inj, and write the state file and its JSON summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument('win'); ap.add_argument('nfine', type=int)
    ap.add_argument('--years-block', type=int, default=1); ap.add_argument('--replays', type=int, default=4)
    ap.add_argument('--no-project', action='store_true'); ap.add_argument('--tag', default='R')
    ap.add_argument('--coarse', type=int, default=1, help='keep every m-th sample of the block OLDER than t_inj')
    a = ap.parse_args()
    raw = open(f'{K}/tables/abs_E24_{a.win}.bin', 'rb').read(); ns, nf = np.frombuffer(raw[8:24], '<u8')
    F = np.frombuffer(raw[24:], '<f8').reshape(ns, nf); et = np.fromfile(f'{K}/tables/abs_E24_{a.win}.bin.et', '<f8')
    neq = 2880; dt = et[1] - et[0]
    nb = int(round(a.years_block * PYR / dt))            # block length in equilibration steps
    i0 = neq - nb
    assert i0 >= 0
    if a.coarse > 1:   # coarse cadence before t_inj, every sample of the last NFINE lunations
        k_inj = nb - 120 * a.nfine
        keep = list(range(0, k_inj, a.coarse)) + list(range(k_inj, nb))
        ts = np.array(keep, float)
        Fb = np.vstack([F[i0 + np.array(keep)], F[i0:i0 + 1]]); dts = np.diff(np.append(ts, nb)) * dt
        print(f'  coarse: {len(keep)} block samples ({k_inj // a.coarse} coarse + {120 * a.nfine} fine) of {nb}')
    else:
        Fb = np.vstack([F[i0:neq], F[i0:i0 + 1]])            # nb intervals, the last from the last sample to the first
        dts = np.full(nb, dt)
    z = S.grid(f'{K}/runs/TR64_{a.win}'); G = C.Grid(z, 0.022)
    Fm = F[i0:neq].mean(0)
    T = (((Fm + G.Qb) / (C.EPS * C.SIG)) ** 0.25)[:, None] + G.Qb * G.Rk[None, :]
    t0 = time.time(); hist = [T.copy()]; info = {}
    for r in range(a.replays):
        T = C.advance(G, T, Fb, dts); hist.append(T.copy())
        d = hist[-1] - hist[-2]
        print(f'  replay {r+1}/{a.replays}: boundary change max {np.abs(d).max():.4f} p99 {np.percentile(np.abs(d), 99):.4f} K '
              f'({time.time()-t0:.0f} s)', flush=True)
        if (not a.no_project) and r == a.replays - 2 and len(hist) >= 3:
            d1 = (hist[-2] - hist[-3])[:, -1]; d2 = (hist[-1] - hist[-2])[:, -1]   # ratio from the deep node
            with np.errstate(divide='ignore', invalid='ignore'):
                rho = d2 / d1
            ok = np.isfinite(rho) & (rho > 0) & (rho < 0.9) & (np.abs(d1) > 1e-6)
            ext = np.where(ok, rho / (1 - rho), 0.0)
            T = np.maximum(T + ext[:, None] * (hist[-1] - hist[-2]), G.Tgeo)
            info = dict(n_projected=int(ok.sum()), rho_med=float(np.median(rho[ok])) if ok.any() else None,
                        shift_max=float(np.abs(ext[:, None] * (hist[-1] - hist[-2])).max()))
    # Final partial pass from the block start to t_inj (index neq - 120 NFINE)
    k = (nb - 120 * a.nfine) if a.coarse == 1 else len(range(0, nb - 120 * a.nfine, a.coarse))
    T = C.advance(G, T, Fb[:k + 1], dts[:k])
    tmpl = open(f'{K}/states/TRD{a.nfine}_{a.win}.bin', 'rb').read()
    out = f'{K}/states/{a.tag}{a.nfine}_{a.win}.bin'
    C.write_state_like(tmpl, T, out)
    Ttr, _ = C.read_state(f'{K}/states/TRD{a.nfine}_{a.win}.bin'); e = T - Ttr
    res = dict(win=a.win, nfine=a.nfine, years_block=a.years_block, replays=a.replays, proj=info,
               wall_s=time.time() - t0, seed_vs_truth=dict(surf_max=float(np.abs(e[:, 0]).max()),
               surf_p99=float(np.percentile(np.abs(e[:, 0]), 99)), deep_max=float(np.abs(e[:, -1]).max()),
               deep_p99=float(np.percentile(np.abs(e[:, -1]), 99)), deep_mean=float(e[:, -1].mean())))
    json.dump(res, open(out + '.json', 'w'), indent=1); print(json.dumps(res))


if __name__ == '__main__':
    main()
