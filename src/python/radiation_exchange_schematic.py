#!/usr/bin/env python3
"""Base image of the radiation-exchange schematic: a crater with two marked faces.

The script reads mesh.ply and statistics/direct_solar_max.bin of a finished
run, picks a floor face that is level, low and dark, and a sunlit wall face
above it that faces it, and renders the terrain around them in an oblique 3D
view with triangle edges, colored by the peak direct solar flux, with the two
faces marked. The arrows and labels of the schematic are not drawn here. It
writes docs/figures/v2/radiation_exchange_schematic.png and .pdf in the
repository and exits with status 1 when neither --run-dir nor both --mesh and
--stats are given. Unknown options are ignored. The figure is drawn from the
synthetic bowl crater at 85N that ships with the repository
(data/meshes/lunar_crater_85N.ply). From the repository root:

  python3 scripts/ptm_run_with_engine_env.py examples/crater85N_illumination.yaml
  python3 src/python/radiation_exchange_schematic.py \
      --run-dir output/crater85N_illumination \
      --search-radius 500 --half-size 700 --z-top 260 --center floor --elev 35
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import struct

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from ptm_pubstyle import apply_style, DOUBLE_W

PROJECT_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_OUT = PROJECT_ROOT / "docs" / "figures" / "v2" / "radiation_exchange_schematic.png"

#: Mesh and statistics directory of the run, set from --run-dir or from --mesh
#: and --stats in main(). There is no default run.
MESH_PATH = None
STATS_DIR = None


def load_ply(path: Path):
    """Vertices and triangles of a binary mesh.ply as written by the engine.

    Each vertex is six float64 (x, y, z, nx, ny, nz), and each face record a
    uchar count, three int32 indices and float32 latitude and longitude.

    Parameters
    ----------
    path : pathlib.Path
        mesh.ply file.

    Returns
    -------
    verts : ndarray, shape (n_verts, 3)
        Vertex coordinates [m].
    faces : ndarray of int32, shape (n_faces, 3)
        Vertex indices.
    """
    with open(path, "rb") as f:
        n_verts = n_faces = None
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("element vertex"):
                n_verts = int(line.split()[-1])
            elif line.startswith("element face"):
                n_faces = int(line.split()[-1])
            elif line == "end_header":
                break
        assert n_verts and n_faces
        vert_arr = np.fromfile(f, dtype=np.float64, count=n_verts * 6).reshape(n_verts, 6)
        verts = vert_arr[:, :3]
        face_dt = np.dtype([
            ("count", np.uint8),
            ("idx",   np.int32, 3),
            ("lat",   np.float32),
            ("lon",   np.float32),
        ])
        faces = np.fromfile(f, dtype=face_dt, count=n_faces)
    return verts, faces["idx"]


def load_stats_bin(path: Path) -> np.ndarray:
    """Float32 values after the 4-byte count of a statistics file (count not checked)."""
    raw = path.read_bytes()
    n = struct.unpack("<i", raw[:4])[0]
    return np.frombuffer(raw[4:], dtype=np.float32)


def main():
    """Read the run, pick the two faces, render and save. Exit status 1 without a run."""
    global MESH_PATH, STATS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path,
                        help="A finished run directory: its mesh.ply and "
                             "statistics/ are used.")
    parser.add_argument("--mesh", type=Path,
                        help="The mesh PLY, if not --run-dir/mesh.ply.")
    parser.add_argument("--stats", type=Path,
                        help="The statistics directory, if not "
                             "--run-dir/statistics.")
    parser.add_argument("--search-radius", type=float, default=200.0,
                        help="Horizontal radius (m) searched around each "
                             "floor candidate for a sunlit wall face.")
    parser.add_argument("--half-size", type=float, default=200.0,
                        help="Half-width (m) of the rendered window.")
    parser.add_argument("--z-top", type=float, default=200.0,
                        help="Upper z limit (m) of the rendered box.")
    parser.add_argument("--center", choices=("pair", "floor"), default="pair",
                        help="Center the window on the midpoint of the two "
                             "example faces, or on the floor face (use "
                             "'floor' for a whole crater, so the surrounding "
                             "plain hides the outside of the near wall).")
    parser.add_argument("--elev", type=float, default=22.0,
                        help="Camera elevation (degrees).")
    args, _rest = parser.parse_known_args()
    MESH_PATH = args.mesh or (args.run_dir / "mesh.ply" if args.run_dir else None)
    STATS_DIR = args.stats or (args.run_dir / "statistics" if args.run_dir
                               else None)
    if MESH_PATH is None or STATS_DIR is None:
        sys.exit("This figure is drawn from a finished run, and there is no "
                 "default. Pass --run-dir <dir>, or --mesh and --stats.")

    apply_style()

    # ---- Mesh and the per-face maximum of the direct solar flux ----
    print("Loading mesh…")
    verts, tri_idx = load_ply(MESH_PATH)
    n_faces = len(tri_idx)
    print(f"  {len(verts)} verts, {n_faces} faces")

    direct_max = load_stats_bin(STATS_DIR / "direct_solar_max.bin")
    assert len(direct_max) == n_faces, (len(direct_max), n_faces)

    # Face centroids, areas and outward normals
    v0 = verts[tri_idx[:, 0]]
    v1 = verts[tri_idx[:, 1]]
    v2 = verts[tri_idx[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    normals = cross / (2.0 * areas[:, None] + 1e-30)
    # The winding of the faces is not known, so each normal is turned to point
    # away from the body center (the mesh is in body-centered coordinates)
    radial = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-30)
    flip = (np.einsum("ij,ij->i", normals, radial) < 0)
    normals[flip] *= -1.0

    # ---- Pick a shadowed floor face and a sunlit wall face ----
    print("Searching for a crater bowl with mutually visible floor/wall…")
    cx, cy, cz = centroids[:, 0], centroids[:, 1], centroids[:, 2]
    half_size = args.half_size  # meters

    # Floor candidates are level (n . r > 0.85, with r the radial unit
    # vector), among the lowest 15% and the darkest 15% of faces, and larger
    # than 1 m^2. For each, the faces within --search-radius in body-fixed x, y
    # are searched for a wall face above it. Faces are compared by height along
    # the mean radial direction of the mesh.
    radial = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-30)
    n_dot_r = np.einsum("ij,ij->i", normals, radial)
    is_horizontal = n_dot_r > 0.85   # face's outward normal mostly radial
    avg_radial = radial.mean(axis=0)
    avg_radial /= np.linalg.norm(avg_radial)
    elev_local = centroids @ avg_radial   # signed elevation along local up
    is_lo = elev_local < np.percentile(elev_local, 15)
    is_dark = direct_max < np.percentile(direct_max, 15)
    is_floor_cand = is_horizontal & is_dark & is_lo & (areas > 1.0)
    floor_pool = np.where(is_floor_cand)[0]
    print(f"  {len(floor_pool)} floor candidates "
          f"(normal·radial > 0.85, low elev, low direct_max)")
    # Tree of the centroids in body-fixed x, y for the neighborhood search
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([cx, cy]))

    best = None  # (score, i, j, horiz, dz, cos_i, cos_j)
    # At most the 2000 lowest floor candidates are searched
    if len(floor_pool) > 2000:
        floor_pool = floor_pool[np.argsort(elev_local[floor_pool])[:2000]]
    for i in floor_pool:
        ci_xy = (cx[i], cy[i])
        neigh_idx = tree.query_ball_point(ci_xy, r=args.search_radius)
        if not neigh_idx:
            continue
        neigh = np.asarray(neigh_idx, dtype=np.int64)
        # Wall candidates: more than 30 m above the floor face, direct flux
        # above 40 W m^-2 at some time, and tilted (0.4 < n . r < 0.97). A
        # pair needs a horizontal separation of at least 25 m and the two faces
        # turned toward each other (cosines at least 0.20 and 0.15). The score
        # cos_i cos_j dz / horiz favors steep, facing pairs. No occlusion test
        # is made.
        d_elev = elev_local[neigh] - elev_local[i]
        d_n    = direct_max[neigh]
        ndr_n  = n_dot_r[neigh]
        wall_mask_n = ((d_elev > 30.0) & (d_n > 40.0)
                       & (ndr_n > 0.4) & (ndr_n < 0.97))
        for j in neigh[wall_mask_n]:
            r_ij = centroids[j] - centroids[i]
            horiz = np.hypot(r_ij[0], r_ij[1])
            if horiz < 25:
                continue
            r_unit = r_ij / (np.linalg.norm(r_ij) + 1e-30)
            cos_i_v = np.dot(normals[i], r_unit)
            cos_j_v = np.dot(normals[j], -r_unit)
            if cos_i_v < 0.20 or cos_j_v < 0.15:
                continue
            d_elev_pair = elev_local[j] - elev_local[i]
            score_pair = cos_i_v * cos_j_v * (d_elev_pair / horiz)
            if best is None or score_pair > best[0]:
                best = (score_pair, int(i), int(j), horiz,
                        d_elev_pair, cos_i_v, cos_j_v)
    assert best is not None, "no mutually visible floor/wall pair found"
    _, face_i, face_j, horiz, dz, cos_i, cos_j = best
    # Window of half-width --half-size in body-fixed x, y, centered on the
    # midpoint of the two faces or (--center floor) on the floor face
    xc = 0.5 * (cx[face_i] + cx[face_j])
    yc = 0.5 * (cy[face_i] + cy[face_j])
    if args.center == "floor":
        xc, yc = cx[face_i], cy[face_i]
    mask = (np.abs(cx - xc) < half_size) & (np.abs(cy - yc) < half_size)
    idx = np.where(mask)[0]
    print(f"  example pair: face_i (floor) {face_i}, face_j (wall) {face_j}")
    print(f"    horiz {horiz:.1f} m, vert {dz:.1f} m, "
          f"cos_i {cos_i:.3f}, cos_j {cos_j:.3f}")
    print(f"  window centered at ({xc:.0f}, {yc:.0f}) m, {len(idx)} faces")

    win_size = half_size

    # ---- Local frame at the window center, so that up is up in the view.
    # Local z is the outward radial direction, local x the projection of the
    # body-fixed x axis on the tangent plane (y if x is near the radial), and
    # local y completes a right-handed frame.
    centre_window = np.array([xc, yc, centroids[idx, 2].mean()])
    up = centre_window / np.linalg.norm(centre_window)   # outward radial
    east_guess = np.array([1.0, 0.0, 0.0])
    east = east_guess - np.dot(east_guess, up) * up
    if np.linalg.norm(east) < 1e-6:
        east = np.array([0.0, 1.0, 0.0]) - np.dot([0.0, 1.0, 0.0], up) * up
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    north /= np.linalg.norm(north)
    R = np.column_stack([east, north, up])   # columns are basis vectors
    # Coordinates relative to the window center in the local frame
    def to_local(P):
        """Points P (..., 3) in the local frame, relative to the window center."""
        return (P - centre_window) @ R   # components along the columns of R
    verts     = to_local(verts)
    centroids = to_local(centroids)
    # z = 0 at the lowest vertex in the window
    z_floor_in_win = verts[tri_idx[idx]][..., 2].min()
    verts[:, 2]     -= z_floor_in_win
    centroids[:, 2] -= z_floor_in_win

    # ---- Render ----
    print("Rendering…")

    fig = plt.figure(figsize=(DOUBLE_W, 0.9 * DOUBLE_W))
    ax = fig.add_subplot(111, projection="3d")
    # Draw in zorder, not by computed depth, which would put the terrain over
    # the face markers
    ax.computed_zorder = False

    tris = np.stack([verts[tri_idx[idx, 0]],
                     verts[tri_idx[idx, 1]],
                     verts[tri_idx[idx, 2]]], axis=1)

    # Color scale from 0 to the 99th percentile in the window (at least
    # 10 W m^-2), so a few small bright faces do not set the range
    d_face = direct_max[idx]
    vmax = max(np.percentile(d_face, 99), 10.0)
    norm = mcolors.Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.get_cmap("inferno")
    face_colors = cmap(norm(d_face))

    poly = Poly3DCollection(
        tris,
        facecolors=face_colors,
        edgecolors=(0.15, 0.15, 0.2, 0.5),
        linewidths=0.12,
    )
    ax.add_collection3d(poly)

    # ---- Mark the two faces. Each is filled and carries a dot 4 m above it,
    # since a single face is too small to see at the scale of the window.
    for face_idx_global, color in [
        (face_i, "#00ddff"),   # cyan against dark PSR floor
        (face_j, "#ff33aa"),   # magenta against bright sunlit terrain
    ]:
        tri = np.stack([verts[tri_idx[face_idx_global, 0]],
                        verts[tri_idx[face_idx_global, 1]],
                        verts[tri_idx[face_idx_global, 2]]])
        hl_native = Poly3DCollection(
            [tri],
            facecolors=[(*mcolors.to_rgb(color), 1.0)],
            edgecolors=color,
            linewidths=1.5,
        )
        ax.add_collection3d(hl_native)
        c = tri.mean(axis=0) + np.array([0, 0, 4.0])
        ax.scatter(c[0], c[1], c[2], s=120, color=color,
                   edgecolors="black", linewidths=1.0, zorder=30)

    # ---- Arrows and labels are added outside this script ----

    # ---- Camera & axes ----
    ax.view_init(elev=args.elev, azim=-55)

    # View limits: the window in x and y, and z from 5% of the relief below
    # the lowest vertex to --z-top
    z_floor_mesh = tris[..., 2].min()
    z_ceil_mesh  = tris[..., 2].max()
    z_span = z_ceil_mesh - z_floor_mesh
    half = win_size
    z_lo = z_floor_mesh - 0.05 * z_span
    z_hi = args.z_top
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_zlim(z_lo, z_hi)
    # Equal horizontal scales and a vertical exaggeration of 1.6, to be
    # stated in the caption
    VEX = 1.6  # vertical exaggeration
    box_x = 2 * half
    box_y = 2 * half
    box_z = (z_hi - z_lo) * VEX
    ax.set_box_aspect((box_x, box_y, box_z))

    # Pale panes as the background
    ax.xaxis.set_pane_color((0.94, 0.96, 0.99, 1.0))
    ax.yaxis.set_pane_color((0.94, 0.96, 0.99, 1.0))
    ax.zaxis.set_pane_color((0.99, 0.99, 0.995, 1.0))
    ax.grid(False)

    # Axis labels in meters of the local frame
    ax.set_xlabel("x (m, local)", fontsize=9)
    ax.set_ylabel("y (m, local)", fontsize=9)
    ax.set_zlabel("z (m, local)", fontsize=9)
    ax.tick_params(axis="both", which="major", labelsize=7)

    # Color bar of the maximum direct solar flux
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    cbar = fig.colorbar(mappable, ax=ax, shrink=0.55, pad=0.18, aspect=18)
    cbar.set_label(r"$\max\,Q_{\odot}(t)$  (W m$^{-2}$)", fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    # ---- Save PNG (200 dpi) and PDF next to each other ----
    out = DEFAULT_OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Wrote {out}")
    pdf = out.with_suffix(".pdf")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    main()
