#!/usr/bin/env python3
"""Score spin-up runs against a reference run over the same output window.

usage: score.py TRUTH RUN [RUN ...] [--L8 REF_RUN] [--json OUT.json]

Run names are directories under runs/ in the study directory. Faces are classed
from the reference run's energy ledger (TRUTH.ledger.csv, written with
PTM_ENERGY_LEDGER) by the absorbed energy E_abs: never lit in the whole run, lit
only before the output window, or lit in the window. For each run the script prints
the largest and 99th-percentile error of the surface T_min, T_avg and T_max per
class, the same for the mean temperature at 0.071 m when that depth map exists, the
number of faces whose T_max falls on the other side of 54 K or of 110 K, the
largest change of ice_depth [cm] and the number of faces whose ice depth moves to
another grid layer, and with --L8 the fraction of faces whose worst error is at
most 0.02 K above that of REF_RUN. A run passes when every class has max <= 0.5 K
and p99 <= 0.25 K, the 0.071 m error is at most 0.5 K or the map is absent, no face
crosses 54 K or 110 K, and the ice depth changes by at most 0.1 cm. --json writes
the scores as a list of dicts.
"""
import sys, os, json, numpy as np

R = '/Users/paha3326/projects/spinup_2026-11-08/runs'


# Per-face values of statistics/<q>.bin in run d, without the leading count word
def st(d, q): return np.fromfile(f'{d}/statistics/{q}.bin', '<f4')[1:].astype(float)


def grid(d):
    """Node depths [m] of run ``d`` from statistics/_raw/depth_grid.bin."""
    raw = open(f'{d}/statistics/_raw/depth_grid.bin', 'rb').read(); return np.frombuffer(raw[4:], '<f8')


def classes(truth):
    """Boolean face masks 'never-lit', 'lit-earlier' and 'lit-now' from the ledger of run ``truth``.

    E_abs is summed per face over all ledger rows, and over the output-window rows
    (cycle >= 1000).
    """
    import csv
    nf = len(st(truth, 'temperature_avg'))
    tot = np.zeros(nf); win = np.zeros(nf)
    L = np.genfromtxt(f'{truth}.ledger.csv', delimiter=',', names=True, usecols=('face', 'cycle', 'E_abs'))
    f = L['face'].astype(int); c = L['cycle']; e = L['E_abs']
    np.add.at(tot, f, e); np.add.at(win, f[c >= 1000], e[c >= 1000])
    return {'never-lit': tot == 0, 'lit-earlier': (tot > 0) & (win == 0), 'lit-now': win > 0}


# Statistic q of run a minus that of run t
def err(a, t, q): return st(a, q) - st(t, q)


def score(truth, arm, cls, l8=None):
    """Errors of run ``arm`` against run ``truth`` and the pass flag.

    Parameters
    ----------
    truth, arm : str
        Run directories.
    cls : dict of ndarray
        Face classes from :func:`classes`.
    l8 : str, optional
        Run directory of a reference spin-up for the no-worse fraction.

    Returns
    -------
    dict
        '<class>:T<q>' tuples (max |e|, p99 |e|, mean e) [K], '7cm:Tavg' (NaN without
        the depth map), 'flips54', 'flips110', 'ice_dz_cm', 'ice_nodechg' (-1 without
        a depth grid), 'noworse_vs_L8' with ``l8``, and 'PASS'.
    """
    out = {'arm': os.path.basename(arm)}
    worst = np.zeros(len(st(truth, 'temperature_avg')))
    for q in ('min', 'avg', 'max'):
        e = err(arm, truth, f'temperature_{q}'); worst = np.maximum(worst, np.abs(e))
        for nm, m in cls.items():
            ax = np.abs(e[m])
            out[f'{nm}:T{q}'] = ((float(ax.max()), float(np.percentile(ax, 99)), float(e[m].mean())) if m.any()
                                 else (0.0, 0.0, 0.0))
    if os.path.exists(f'{arm}/statistics/temperature_z0p071m_avg.bin'):
        e7 = err(arm, truth, 'temperature_z0p071m_avg'); ax = np.abs(e7)
        out['7cm:Tavg'] = (float(ax.max()), float(np.percentile(ax, 99)), float(e7.mean()))
    else:
        out['7cm:Tavg'] = (float('nan'), float('nan'), float('nan'))   # no depth maps on this config
    tA, tT = st(arm, 'temperature_max'), st(truth, 'temperature_max')
    out['flips54'] = int(((tA < 54) != (tT < 54)).sum()); out['flips110'] = int(((tA < 110) != (tT < 110)).sum())
    if not os.path.exists(f'{truth}/statistics/_raw/depth_grid.bin'):
        out['ice_dz_cm'] = float(np.abs(st(arm, 'ice_depth') - st(truth, 'ice_depth')).max() * 100); out['ice_nodechg'] = -1
    else:
      z = grid(truth).astype(np.float32); Zt = st(truth, 'ice_depth'); Za = st(arm, 'ice_depth')
      out['ice_dz_cm'] = float(np.abs(Za - Zt).max() * 100)
      out['ice_nodechg'] = int((np.searchsorted(z, Zt, 'right') != np.searchsorted(z, Za, 'right')).sum())
    if l8 is not None:
        w8 = np.zeros_like(worst)
        for q in ('min', 'avg', 'max'): w8 = np.maximum(w8, np.abs(err(l8, truth, f'temperature_{q}')))
        out['noworse_vs_L8'] = float(np.mean(worst <= w8 + 0.02))
    surf_ok = all(out[f'{nm}:T{q}'][0] <= 0.5 and out[f'{nm}:T{q}'][1] <= 0.25
                  for nm in cls for q in ('min', 'avg', 'max') if cls[nm].any())
    out['PASS'] = bool(surf_ok and not (out['7cm:Tavg'][0] > 0.5) and out['flips54'] == 0 and out['flips110'] == 0
                       and out['ice_dz_cm'] <= 0.1)
    return out


def fmt(o, cls):
    """One-line text summary of a score dict."""
    s = f"{o['arm']:16s}"
    for nm in cls:
        mx = max(o[f'{nm}:T{q}'][0] for q in ('min', 'avg', 'max'))
        p9 = max(o[f'{nm}:T{q}'][1] for q in ('min', 'avg', 'max'))
        s += f" | {nm[:6]} max {mx:5.2f} p99 {p9:5.2f}"
    s += (f" | 7cm max {o['7cm:Tavg'][0]:5.2f} p99 {o['7cm:Tavg'][1]:5.2f} | flips {o['flips54']}/{o['flips110']}"
          f" | ice {o['ice_dz_cm']:.3f} cm ({o['ice_nodechg']})")
    if 'noworse_vs_L8' in o: s += f" | nw(L8) {o['noworse_vs_L8']*100:5.1f}%"
    return s + (' PASS' if o['PASS'] else '')


if __name__ == '__main__':
    args = sys.argv[1:]; l8 = None; js = None
    if '--L8' in args: i = args.index('--L8'); l8 = f'{R}/{args[i+1]}'; del args[i:i+2]
    if '--json' in args: i = args.index('--json'); js = args[i+1]; del args[i:i+2]
    truth = f'{R}/{args[0]}'; cls = classes(truth)
    print(f"truth {args[0]}: " + ', '.join(f'{k} {v.sum()}' for k, v in cls.items()))
    res = []
    for a in args[1:]:
        if not os.path.isdir(f'{R}/{a}/statistics'): print(f'{a:16s} MISSING'); continue
        o = score(truth, f'{R}/{a}', cls, l8); res.append(o); print(fmt(o, cls))
    if js: json.dump(res, open(js, 'w'), indent=1)
