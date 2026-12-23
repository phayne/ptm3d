#!/usr/bin/env python3
"""Figure of the diurnal temperature wave in the lunar subsurface.

The script reads one location's depth series,
<run_dir>/locations/<location>_depths.csv, with the depths file of the run, and
uses the last 29.530588 days. Local time is 12 h at the peak surface
temperature. Panel (a) plots T(z) at the samples nearest to 00, 04, 08, 12, 16
and 20 h, and panel (b) T against local time (interpolated to 200 times) and
depth, both on a logarithmic depth axis. Depths below the solved grid are
dropped (``detect_solver_bottom``). The script stops with exit status 1 when
the depths file and the CSV have different numbers of depths.

Usage::

    python3 src/python/plot_thermal_wave.py [RUN_DIR] [--location NAME]
        [--depths-file FILE] [--out PNG]
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ptm.pubstyle import apply_style, COLORS, DOUBLE_W, panel_label


LUNAR_DAY_S = 29.530588 * 86400.0  # Synodic month [s]


def load_depths(path: Path) -> np.ndarray:
    """Depths [m], one per line, from a depths file ('#' starts a comment)."""
    return np.loadtxt(path, comments="#")


def load_depth_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a locations/<name>_depths.csv file.

    Lines starting with '#' or "time" are skipped. Each other line holds an
    ISO 8601 time and one temperature per depth.

    Parameters
    ----------
    path : pathlib.Path
        CSV file.

    Returns
    -------
    sec : ndarray, shape (n_times,)
        Time since the first row [s].
    T : ndarray, shape (n_times, n_depths)
        Temperature [K].
    """
    rows = []
    times = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("time"):
                continue
            parts = line.split(",")
            stamp = parts[0]
            try:
                dt = datetime.fromisoformat(stamp)
            except ValueError:
                dt = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            times.append(dt)
            rows.append([float(x) for x in parts[1:]])
    t0 = times[0]
    sec = np.array([(t - t0).total_seconds() for t in times])
    T = np.array(rows, dtype=np.float64)
    return sec, T


def detect_solver_bottom(depths: np.ndarray, amp: np.ndarray,
                         tol_K: float = 0.05) -> int:
    """Index of the deepest depth to keep.

    The engine's grid ends at b skin depths delta = sqrt(kappa P / pi) of the
    surface layer (key thermal_b, default 15). The engine stops a run whose
    depths file goes below it, and files written by an engine that extrapolated
    such depths end in a tail of depths with nearly the same temperature
    range. Scanning upward from the bottom, this function finds the first pair
    of neighboring depths whose temperature ranges differ by more than tol_K
    and keeps the column down to the deeper of the two. Deep layers whose ranges change by
    less than tol_K from one depth to the next are dropped as well.

    Parameters
    ----------
    depths : ndarray
        Depths [m] (not used).
    amp : ndarray, shape (n_depths,)
        Temperature range (max - min) at each depth [K].
    tol_K : float, optional
        Threshold [K]. Default 0.05.

    Returns
    -------
    int
        Last index to keep. n_depths - 1 when no step exceeds tol_K.
    """
    n = len(amp)
    cut = n - 1
    for i in range(n - 2, 0, -1):
        if abs(amp[i] - amp[i + 1]) > tol_K:
            cut = i + 1
            break
    return cut


def make_figure(times_s: np.ndarray,
                T: np.ndarray,
                depths: np.ndarray,
                out_path: Path) -> None:
    """Draw both panels and save the figure.

    Parameters
    ----------
    times_s : ndarray, shape (n_times,)
        Time [s].
    T : ndarray, shape (n_times, n_depths)
        Temperature [K].
    depths : ndarray, shape (n_depths,)
        Depth of each column [m].
    out_path : pathlib.Path
        Output image. Its directory is created if needed.
    """
    apply_style()

    # Last lunation of the series
    cycle_start = times_s[-1] - LUNAR_DAY_S
    mask = times_s >= cycle_start
    t_cycle = times_s[mask] - cycle_start
    T_cycle = T[mask]

    # Local time: 12 h at the peak surface temperature
    surf = T_cycle[:, 0]
    peak_idx = int(np.argmax(surf))
    t_noon = t_cycle[peak_idx]
    hours = ((t_cycle - t_noon) / LUNAR_DAY_S * 24.0 + 12.0) % 24.0
    order = np.argsort(hours)
    hours_s = hours[order]
    T_s = T_cycle[order]

    # Drop depths below the solved grid
    cycle_amp = T_s.max(axis=0) - T_s.min(axis=0)
    bottom_idx = detect_solver_bottom(depths, cycle_amp)
    z_bottom = depths[bottom_idx]
    print(f"  detected solver bottom at z ≈ {z_bottom * 100:.1f} cm")
    depths = depths[: bottom_idx + 1]
    T_s = T_s[:, : bottom_idx + 1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_W * 1.4, 0.6 * DOUBLE_W * 1.4))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.14, wspace=0.28)

    # ---- (a) T(z) snapshots ----
    snap_hours = [0, 4, 8, 12, 16, 20]
    cmap = plt.cm.plasma
    for i, h in enumerate(snap_hours):
        idx = int(np.argmin(np.abs(hours_s - h)))
        ax1.plot(T_s[idx, :], depths * 100,  # cm
                 color=cmap(i / (len(snap_hours) - 1)),
                 lw=2.0, label=f"{h:02d}:00")
    ax1.invert_yaxis()
    ax1.set_yscale("log")
    ax1.set_ylim(z_bottom * 100 * 1.1, max(depths[1] * 100 * 0.5, 0.05))
    ax1.set_xlim(80, 410)
    ax1.set_xlabel(r"Temperature $T$ (K)")
    ax1.set_ylabel(r"Depth $z$ (cm)")
    ax1.legend(loc="lower left", title="Local hour", ncol=2)
    panel_label(ax1, "(a)", x=0.95, y=0.95)

    # ---- (b) T against local time and depth ----
    H_uni = np.linspace(0, 24, 200)
    T_resamp = np.empty((H_uni.size, T_s.shape[1]))
    for k in range(T_s.shape[1]):
        T_resamp[:, k] = np.interp(H_uni, hours_s, T_s[:, k])
    pcm = ax2.pcolormesh(
        H_uni, depths * 100, T_resamp.T,
        shading="auto", cmap="inferno",
        vmin=80, vmax=400,
    )
    ax2.invert_yaxis()
    ax2.set_yscale("log")
    ax2.set_ylim(z_bottom * 100 * 1.1, max(depths[1] * 100 * 0.5, 0.05))
    ax2.set_xlim(0, 24)
    ax2.set_xticks(range(0, 25, 6))
    ax2.set_xlabel("Local solar time (h)")
    ax2.set_ylabel(r"Depth $z$ (cm)")
    cbar = fig.colorbar(pcm, ax=ax2, pad=0.03, fraction=0.06)
    cbar.set_label(r"$T$ (K)")
    panel_label(ax2, "(b)", x=0.04, y=0.95, color="white")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    print(f"  wrote {out_path}")


def main():
    """Parse the command line, read the series and draw the figure."""
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", nargs="?", default="output/lunar_validation")
    p.add_argument("--location", default="Equator")
    p.add_argument("--depths-file", default="data/locations/depths.txt")
    p.add_argument("--out", default="docs/figures/v2/thermal_wave_profiles.png")
    args = p.parse_args()

    run = Path(args.run_dir)
    csv = run / "locations" / f"{args.location}_depths.csv"
    print(f"Reading {csv}")
    times_s, T = load_depth_csv(csv)
    depths = load_depths(Path(args.depths_file))
    if depths.size != T.shape[1]:
        raise SystemExit(
            f"depth count mismatch: {depths.size} vs {T.shape[1]}")
    print(f"  {T.shape[0]} samples × {T.shape[1]} depths")
    make_figure(times_s, T, depths, Path(args.out))


if __name__ == "__main__":
    main()
