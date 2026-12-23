#!/usr/bin/env python3
"""Figure of bowl-crater temperatures computed by the bowl_crater_ptm test program.

For each d/D the program bowl_crater_ptm, in its default mode, builds a
spherical-cap bowl in a square flat apron, computes the view factors with
ViewFactorCalculator and Embree occlusion, ray-traces the Sun shadow, and
iterates eps sigma T_i^4 = (1 - A) S mu_i + eps^2 sigma sum_j F_ij T_j^4,
with mu_i the cosine of incidence times the sunlit fraction of the face
(thermal IR exchange only). Panel (a) renders these temperatures at beta = 1
and 10 deg. Panel (b) plots the area-weighted mean floor temperature over the
program's sweep of beta against T_w (1 - F_sky)^(1/4), and panel (c) the mean
IR flux absorbed by the floor against eps sigma T_w^4 times the mean floor row
sum, where T_w is the effective wall temperature of the mesh. The dashed
curves have one factor of eps fewer than the mesh values, so for a shadowed
floor they lie about 1.3% (temperature) and 5% (flux) above them. The floor
is the bowl faces within 0.18 rim radii of the axis, and above about
0.83 beta_c some of them are sunlit, so the highest sweep points are not
shadow temperatures. The default output file is also the one written by
bowl_crater_3d_figure.py.

Usage::

    ./build/bin/bowl_crater_ptm output/bowl_ptm 0.01 0.1 0.2
    python3 src/python/bowl_crater_ptm_figure.py [--data DIR] [--out PNG] [--ndd N]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.interpolate import PchipInterpolator

from ptm.pubstyle import apply_style, DOUBLE_W, panel_label

CMAP = plt.cm.RdBu_r
# Stefan-Boltzmann constant [W m^-2 K^-4] (CODATA 2018), the value in
# src/cpp/constants/stefan_boltzmann.h
SIGMA = 5.670374419e-8
EMISS = 0.95                 # Emissivity, as in bowl_crater_ptm.cpp
RENDER_BETAS = (1.0, 10.0)   # Solar elevations of the rendered rows [deg]


def load_dd(data_dir: Path, idx: int) -> dict:
    """Read the default-mode output of bowl_crater_ptm for one d/D.

    Parameters
    ----------
    data_dir : pathlib.Path
        Output directory of bowl_crater_ptm.
    idx : int
        Position of the d/D on the bowl_crater_ptm command line, from 0.

    Returns
    -------
    dict
        From ``dd<idx>_*.npy``: ``verts``, ``faces``, ``Tr1`` and ``Tr10``
        (face temperatures at 1 and 10 deg [K]), ``bsweep`` (sweep of solar
        elevation [deg]), ``Tfmesh``, ``Tfing`` and ``Tw`` [K], ``Qm`` and
        ``Qa`` [W m^-2]. ``meta`` holds the float values of
        ``dd<idx>_meta.txt`` (``dd``, ``bcrit`` [deg], ``fsky_analytic``,
        ``floor_Fterrain``, ``floor_Fsky_mesh``).
    """
    p = data_dir / f"dd{idx}"
    meta = {}
    for line in (data_dir / f"dd{idx}_meta.txt").read_text().splitlines():
        k, v = line.split()
        meta[k] = float(v)
    return dict(
        verts=np.load(f"{p}_verts.npy"), faces=np.load(f"{p}_faces.npy"),
        Tr1=np.load(f"{p}_Trender1.npy"), Tr10=np.load(f"{p}_Trender10.npy"),
        bsweep=np.load(f"{p}_bsweep.npy"), Tfmesh=np.load(f"{p}_Tfmesh.npy"),
        Tfing=np.load(f"{p}_Tfing.npy"), Tw=np.load(f"{p}_Tw.npy"),
        Qm=np.load(f"{p}_Qm.npy"), Qa=np.load(f"{p}_Qa.npy"), meta=meta)


def face_shade(verts, faces, sun_dir, ambient=0.62):
    """Shading factor ambient + (1 - ambient) max(0, n . s) of each face.

    Parameters
    ----------
    verts : ndarray, shape (n_verts, 3)
        Vertex coordinates.
    faces : ndarray of int, shape (n_faces, 3)
        Vertex indices.
    sun_dir : ndarray, shape (3,)
        Unit vector toward the Sun.
    ambient : float, optional
        Factor of a face turned away from the Sun. Default 0.62.

    Returns
    -------
    ndarray, shape (n_faces,)
        Factor in [ambient, 1].
    """
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-30)
    n[n[:, 2] < 0] *= -1.0                       # orient every normal upward
    return ambient + (1.0 - ambient) * np.clip(n @ sun_dir, 0.0, 1.0)


def render_crater_3d(ax, verts, faces, T, vmin, vmax, beta_deg):
    """Draw the mesh colored by temperature (log scale) and shaded by the Sun.

    Parameters
    ----------
    ax : mpl_toolkits.mplot3d.Axes3D
        Target axes.
    verts, faces : ndarray
        Mesh vertices (n_verts, 3) and triangles (n_faces, 3).
    T : ndarray, shape (n_faces,)
        Temperature [K], clipped to [vmin, vmax].
    vmin, vmax : float
        Limits of the color scale [K].
    beta_deg : float
        Solar elevation for the shading [deg], Sun in the x-z plane.
    """
    b = np.deg2rad(beta_deg)
    sun = np.array([np.cos(b), 0.0, np.sin(b)])
    rgba = CMAP(LogNorm(vmin, vmax)(np.clip(T, vmin, vmax)))
    rgba[:, :3] *= face_shade(verts, faces, sun)[:, None]
    ax.add_collection3d(Poly3DCollection(verts[faces], facecolors=rgba,
                        edgecolors="none", linewidths=0.0, antialiased=False))
    H = float(np.abs(verts[:, :2]).max())
    d = float(-verts[:, 2].min())
    ax.set_xlim(-H, H); ax.set_ylim(-H, H); ax.set_zlim(-d, 0.02)
    try:
        ax.set_box_aspect((1.0, 1.0, 0.42), zoom=1.0)   # full square apron in view
    except TypeError:
        ax.set_box_aspect((1.0, 1.0, 0.42))
    ax.view_init(elev=46, azim=-65)
    ax.set_axis_off()


def main():
    """Read the bowl_crater_ptm output, draw the figure and save it."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="output/bowl_ptm")
    ap.add_argument("--out", default="docs/figures/v2/bowl_crater_3d.png")
    ap.add_argument("--ndd", type=int, default=3)
    a = ap.parse_args()
    data_dir = Path(a.data)
    res = [load_dd(data_dir, i) for i in range(a.ndd)]

    apply_style()
    vmin = 40.0     # Lower end of the log color scale [K]. Colder faces are clipped.
    vmax = float(np.ceil(max(max(r["Tr1"].max(), r["Tr10"].max()) for r in res) / 10.0) * 10.0)
    colors = ["#0072B2", "#E69F00", "#009E73"]

    fig = plt.figure(figsize=(DOUBLE_W * 1.55, DOUBLE_W * 1.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 1.05],
                          left=0.11, right=0.975, top=0.95, bottom=0.065,
                          hspace=0.10, wspace=0.08)

    row_axes = [[], []]
    for ri, (Tkey, beta) in enumerate(zip(("Tr1", "Tr10"), RENDER_BETAS)):
        for k, r in enumerate(res):
            ax = fig.add_subplot(gs[ri, k], projection="3d")
            render_crater_3d(ax, r["verts"], r["faces"], r[Tkey], vmin, vmax, beta)
            row_axes[ri].append(ax)
            if ri == 0:
                ax.set_title(fr"$d/D = {r['meta']['dd']:g}$", fontsize=13, pad=0)
    # panel label (a) for the whole render block
    fig.text(0.10, 0.965, "(a)", fontsize=13, fontweight="bold", va="top", ha="left")

    # Row labels (beta) at the left, centered on each render row
    fig.canvas.draw()
    for ri, beta in enumerate(RENDER_BETAS):
        boxes = [ax.get_position() for ax in row_axes[ri]]
        yc = 0.5 * (max(bx.y1 for bx in boxes) + min(bx.y0 for bx in boxes))
        fig.text(0.085, yc, fr"$\beta = {beta:g}^\circ$", rotation=90,
                 va="center", ha="center", fontsize=13, fontweight="bold")

    # Bottom row: the two sweep panels in a nested grid
    bgs = gs[2, :].subgridspec(1, 3, wspace=0.42)
    ax_T = fig.add_subplot(bgs[0, :2])
    ax_Q = fig.add_subplot(bgs[0, 2])

    bfine = np.linspace(min(r["bsweep"][0] for r in res),
                        max(r["bsweep"][-1] for r in res), 400)
    rms_all, max_rel = [], 0.0
    for r, c in zip(res, colors):
        bc = r["meta"]["bcrit"]
        x = r["bsweep"] / bc
        # Dashed curves: T_w interpolated in beta (PCHIP) on a 400-point grid,
        # then T_w (1 - F_sky)^(1/4) and eps sigma T_w^4 F_floor
        sel = bfine <= r["bsweep"][-1]
        bf = bfine[sel]
        Tw_f = PchipInterpolator(r["bsweep"], r["Tw"])(bf)
        Tfi_f = Tw_f * (1.0 - r["meta"]["fsky_analytic"]) ** 0.25
        Qa_f = EMISS * SIGMA * Tw_f ** 4 * r["meta"]["floor_Fterrain"]
        ax_T.plot(bf / bc, Tfi_f, color=c, lw=2.0, ls="--")
        ax_T.plot(x, r["Tfmesh"], "o", color=c, mfc="white", mew=1.6, ms=6.5,
                  label=fr"$d/D = {r['meta']['dd']:g}$")
        ax_Q.plot(bf / bc, Qa_f, color=c, lw=2.0, ls="--")
        ax_Q.plot(x, r["Qm"], "s", color=c, mfc="white", mew=1.6, ms=6,
                  label=fr"$d/D = {r['meta']['dd']:g}$")
        rms_all.append(np.sqrt(np.mean((r["Tfmesh"] - r["Tfing"]) ** 2)))
        max_rel = max(max_rel, float((np.abs(r["Qm"] - r["Qa"])
                                      / np.maximum(1e-9, r["Qa"])).max()))

    ax_T.set_xlim(0, 1)
    ax_T.set_ylim(top=ax_T.get_ylim()[1] * 1.18)
    ax_T.set_xlabel(r"Solar elevation $\beta\,/\,\beta_c$")
    ax_T.set_ylabel(r"Floor (shadow) mean $T$ (K)")
    ax_T.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), fontsize=10,
                title="markers: PTM3D mesh   dashed: Ingersoll", title_fontsize=8.5)
    panel_label(ax_T, "(b)")

    ax_Q.set_xlim(0, 1)
    ax_Q.set_xlabel(r"$\beta\,/\,\beta_c$")
    ax_Q.set_ylabel(r"Floor $Q_\mathrm{ind}$ (W m$^{-2}$)")
    ax_Q.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=9)
    panel_label(ax_Q, "(c)")

    sm = plt.cm.ScalarMappable(norm=LogNorm(vmin=vmin, vmax=vmax), cmap=CMAP)
    cax = fig.add_axes([0.035, 0.42, 0.013, 0.46])
    cbar = fig.colorbar(sm, cax=cax, orientation="vertical")
    cbar.set_label(r"Equilibrium $T$ (K)")
    ticks = [t for t in (40, 60, 100, 150, 200, 300) if vmin <= t <= vmax]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([str(t) for t in ticks])
    cax.yaxis.set_ticks_position("left")
    cax.yaxis.set_label_position("left")

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"  overall RMS = {np.sqrt(np.mean(np.square(rms_all))):.3f} K, "
          f"max Q rel err = {100*max_rel:.3f}%\n  wrote {out}")


if __name__ == "__main__":
    main()
