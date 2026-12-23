#!/usr/bin/env python3
"""Figure of the net heating of each subsurface layer over the last lunation.

With rho c_p dT/dt = -dF/dz and F = -k dT/dz, a column in periodic equilibrium
has zero net heating at every depth over one diurnal cycle. For the locations
Equator, Lat_30N and Lat_60N of a lunar run (latitudes 0, 30 and 60 deg), the
script takes the depth series over the last 29.530588 days, computes the time
mean of rho c_p dT/dt in each layer as rho(z) c_p(T_mean(z)) (T_end - T_start)
/ (t_end - t_start), and plots it against depth [W m^-3]. It reads
<run_dir>/locations/<name>_depths.csv and the depths file the run used, and
prints the largest and mean absolute value per location. A location whose file
is missing is skipped with a warning, and a series with fewer than four samples
in the last lunation stops the script with exit status 1.

Usage::

    python3 src/python/energy_conservation_figure.py [RUN_DIR]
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

from ptm.pubstyle import (
    apply_style, COLORS, DOUBLE_W, LATITUDE_COLORS, panel_label,
)


LUNAR_DAY_S = 29.530588 * 86400.0  # Synodic month [s]

# Lunar regolith of Hayne et al. (2017), Table A1: surface and deep density
# [kg m^-3] and the H parameter [m] of rho(z) = rho_d - (rho_d - rho_s) exp(-z/H)
RHO_S, RHO_D, H_PARAM = 1100.0, 1800.0, 0.06
# Heat capacity cp(T) = c0 + c1 T + c2 T^2 + c3 T^3 + c4 T^4 [J kg^-1 K^-1],
# T in K (Hayne et al., 2017, Table A1)
CP_COEF = (-3.6125, 2.7431, 2.3616e-3, -1.2340e-5, 8.9093e-9)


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
    rows, times = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("time"):
                continue
            parts = line.split(",")
            try:
                dt = datetime.fromisoformat(parts[0])
            except ValueError:
                dt = datetime.fromisoformat(parts[0].replace("Z", "+00:00"))
            times.append(dt)
            rows.append([float(x) for x in parts[1:]])
    t0 = times[0]
    sec = np.array([(t - t0).total_seconds() for t in times])
    T = np.array(rows, dtype=np.float64)
    return sec, T


def rho_z(z: np.ndarray) -> np.ndarray:
    """Density rho_d - (rho_d - rho_s) exp(-z/H) [kg m^-3] at depth z [m]."""
    return RHO_D + (RHO_S - RHO_D) * np.exp(-z / H_PARAM)


def cp_T(T: np.ndarray) -> np.ndarray:
    """Heat capacity polynomial of CP_COEF [J kg^-1 K^-1] at temperature T [K]."""
    c0, c1, c2, c3, c4 = CP_COEF
    return c0 + c1 * T + c2 * T**2 + c3 * T**3 + c4 * T**4


def detect_solver_bottom(depths: np.ndarray, amp: np.ndarray,
                         tol_K: float = 0.05) -> int:
    """Index of the deepest depth to keep.

    Scanning upward from the bottom, it finds the first pair of neighboring
    depths whose temperature ranges differ by more than tol_K and keeps the
    column down to the deeper of the two. This removes a tail of repeated
    values below the solved grid, and also deep layers whose ranges change by
    less than tol_K from one depth to the next.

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


def per_layer_residual(times_s: np.ndarray, T: np.ndarray,
                       depths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Time mean of rho c_p dT/dt in each layer over the last lunation.

    Parameters
    ----------
    times_s : ndarray, shape (n_times,)
        Time [s].
    T : ndarray, shape (n_times, n_depths)
        Temperature [K].
    depths : ndarray, shape (n_depths,)
        Depth of each column [m].

    Returns
    -------
    depths : ndarray
        Depths kept after ``detect_solver_bottom`` [m].
    residual : ndarray
        rho(z) c_p(T_mean) (T_end - T_start) / (t_end - t_start) [W m^-3].

    Raises
    ------
    SystemExit
        If fewer than four samples fall in the last lunation.
    """
    cycle_start = times_s[-1] - LUNAR_DAY_S
    mask = times_s >= cycle_start
    t_cy = times_s[mask]
    T_cy = T[mask]
    if t_cy.size < 4:
        raise SystemExit("not enough samples in last lunation")

    # Drop depths below the solved grid. The engine stops a run whose depths
    # file goes below its grid, so only files written by an engine that
    # extrapolated there have such a tail.
    amp = T_cy.max(axis=0) - T_cy.min(axis=0)
    bot = detect_solver_bottom(depths, amp)
    depths = depths[: bot + 1]
    T_cy = T_cy[:, : bot + 1]

    # Time mean of dT/dt over the window = (T(t_end) - T(t_start)) / (t_end - t_start)
    dt = t_cy[-1] - t_cy[0]
    dT_dt = (T_cy[-1] - T_cy[0]) / dt   # K/s, per layer

    # c_p is evaluated at the time-mean temperature of each layer
    T_mean = T_cy.mean(axis=0)
    rho = rho_z(depths)
    cp  = cp_T(T_mean)

    return depths, rho * cp * dT_dt   # W/m^3


def make_figure(run_dir: Path, depths_path: Path, out_path: Path) -> None:
    """Draw the residual profiles, save the figure and print a summary.

    Parameters
    ----------
    run_dir : pathlib.Path
        Run directory with a locations/ subdirectory.
    depths_path : pathlib.Path
        Depths file of the run, one depth per CSV column [m].
    out_path : pathlib.Path
        Output image. Its directory is created if needed.
    """
    apply_style()

    # The Near_Pole location (89 deg) is left out. With little diurnal forcing
    # its column takes many orbits to equilibrate and keeps a residual drift.
    locations = [
        ("Equator",   0,  LATITUDE_COLORS[0]),
        ("Lat_30N",  30,  LATITUDE_COLORS[30]),
        ("Lat_60N",  60,  LATITUDE_COLORS[60]),
    ]

    depths_full = load_depths(depths_path)

    fig, ax = plt.subplots(figsize=(DOUBLE_W * 1.05, 0.75 * DOUBLE_W * 1.05))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.94, bottom=0.13)

    for name, lat, color in locations:
        csv = run_dir / "locations" / f"{name}_depths.csv"
        if not csv.exists():
            print(f"  warning: {csv} not found, skipping")
            continue
        times_s, T = load_depth_csv(csv)
        z, residual = per_layer_residual(times_s, T, depths_full)
        ax.plot(residual, z * 100, color=color, lw=2.2,
                label=fr"lat $= {lat}^\circ$")

    ax.axvline(0, color=COLORS["neutral"], lw=1.0, ls="--")
    ax.invert_yaxis()
    ax.set_yscale("log")
    ax.set_ylim(50, 0.05)
    ax.set_xlim(-0.5, 0.5)
    ax.set_xlabel(r"$\langle \rho c_p\, \partial T/\partial t\rangle_t$"
                  r"   (W m$^{-3}$)")
    ax.set_ylabel(r"Depth $z$ (cm)")
    ax.legend(loc="lower right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    print(f"  wrote {out_path}")

    # Largest and mean absolute residual per location
    print("\n  Per-layer residual summary (W/m^3, abs):")
    for name, lat, _ in locations:
        csv = run_dir / "locations" / f"{name}_depths.csv"
        if not csv.exists():
            continue
        times_s, T = load_depth_csv(csv)
        z, residual = per_layer_residual(times_s, T, depths_full)
        print(f"    lat {lat:>3d}°: max |residual| = {np.abs(residual).max():.3e} W/m³, "
              f"mean = {np.abs(residual).mean():.3e} W/m³")


def main():
    """Parse the command line and draw the figure."""
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", nargs="?", default="output/lunar_validation")
    p.add_argument("--depths-file", default="data/locations/depths.txt")
    p.add_argument("--out", default="docs/figures/v2/energy_conservation.png")
    args = p.parse_args()
    make_figure(Path(args.run_dir), Path(args.depths_file), Path(args.out))


if __name__ == "__main__":
    main()
