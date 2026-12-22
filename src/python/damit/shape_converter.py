"""Write DAMIT shape models as Wavefront OBJ meshes.

A DAMIT shape has arbitrary scale. It is written either scaled uniformly so
that the mean distance of the vertices from the origin equals a given radius,
or scaled along each axis to given semi-axes. Vertex order within each
triangle is kept, and indices are written 1-based as OBJ requires.
"""
from __future__ import annotations

"""
Convert DAMIT shape models to Wavefront OBJ format for PTM3D mesh import.

DAMIT vertices are typically unitless (normalized to unit volume). This module
scales them by the physical radius (from HORIZONS) and writes standard OBJ.
"""

import logging
import math
import os
from typing import Optional

logger = logging.getLogger(__name__)


class ShapeConverter:
    """Writers of DAMIT shapes as OBJ files."""

    @staticmethod
    def damit_to_obj(
        vertices: list[list[float]],
        faces: list[list[int]],
        output_path: str,
        radius_km: float = 0.0,
        body_name: str = "",
    ) -> str:
        """Write a DAMIT shape as an OBJ file, scaled to a mean radius.

        With ``radius_km`` > 0 every vertex is multiplied by
        radius_km / r_mean, where r_mean is the mean vertex distance to the
        origin (:func:`_compute_mean_radius`). This is not the
        volume-equivalent radius, so a shape scaled to half the SBDB
        diameter this way does not reproduce the published volume.

        Parameters
        ----------
        vertices : list of [x, y, z]
            Vertex coordinates in the model frame.
        faces : list of [i, j, k]
            Triangles as 0-based vertex indices.
        output_path : str
            OBJ file to write. Its directory is created if needed.
        radius_km : float, optional
            Mean vertex distance after scaling [km]. With the default 0 the
            vertices are written unscaled.
        body_name : str, optional
            Body name for the comment header.

        Returns
        -------
        str
            ``output_path``.

        Raises
        ------
        ValueError
            If ``vertices`` or ``faces`` is empty.
        """
        if not vertices or not faces:
            raise ValueError("Empty vertices or faces list")

        # Mean vertex distance before scaling
        current_mean_r = _compute_mean_radius(vertices)

        if radius_km > 0 and current_mean_r > 0:
            scale = radius_km / current_mean_r
            logger.info(
                "Scaling DAMIT shape: current mean radius %.4f -> %.2f km (scale=%.4f)",
                current_mean_r, radius_km, scale
            )
        else:
            scale = 1.0
            logger.info("Writing DAMIT shape without scaling (mean radius=%.4f)", current_mean_r)

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        with open(output_path, "w") as f:
            f.write(f"# Wavefront OBJ - PTM3D shape model\n")
            if body_name:
                f.write(f"# Body: {body_name}\n")
            if radius_km > 0:
                f.write(f"# Scaled to mean radius: {radius_km} km\n")
            f.write(f"# Vertices: {len(vertices)}, Faces: {len(faces)}\n")
            f.write(f"#\n")

            # Vertices, in km when scaled
            for v in vertices:
                f.write(f"v {v[0] * scale:.8f} {v[1] * scale:.8f} {v[2] * scale:.8f}\n")

            # Write faces (OBJ uses 1-based indices)
            for face in faces:
                f.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")

        logger.info("Wrote OBJ file: %s (%d vertices, %d faces)",
                     output_path, len(vertices), len(faces))
        return output_path

    @staticmethod
    def damit_to_obj_ellipsoidal(
        vertices: list[list[float]],
        faces: list[list[int]],
        output_path: str,
        semi_axes_km: tuple[float, float, float],
        body_name: str = "",
    ) -> str:
        """Write a DAMIT shape as an OBJ file, scaled along each axis.

        The x, y and z coordinates are multiplied by a / e_x, b / e_y and
        c / e_z, where e_x, e_y, e_z are the half-widths of the vertex
        bounding box. An axis with zero extent is left unscaled. The shape is
        not recentered.

        Parameters
        ----------
        vertices : list of [x, y, z]
            Vertex coordinates in the model frame.
        faces : list of [i, j, k]
            Triangles as 0-based vertex indices.
        output_path : str
            OBJ file to write. Its directory is created if needed.
        semi_axes_km : tuple of float
            Semi-axes (a, b, c) along x, y and z [km].
        body_name : str, optional
            Body name for the comment header.

        Returns
        -------
        str
            ``output_path``.

        Raises
        ------
        ValueError
            If ``vertices`` or ``faces`` is empty.
        """
        if not vertices or not faces:
            raise ValueError("Empty vertices or faces list")

        # Half-widths of the bounding box
        xs = [v[0] for v in vertices]
        ys = [v[1] for v in vertices]
        zs = [v[2] for v in vertices]

        extent_x = (max(xs) - min(xs)) / 2.0
        extent_y = (max(ys) - min(ys)) / 2.0
        extent_z = (max(zs) - min(zs)) / 2.0

        a_km, b_km, c_km = semi_axes_km

        sx = a_km / extent_x if extent_x > 0 else 1.0
        sy = b_km / extent_y if extent_y > 0 else 1.0
        sz = c_km / extent_z if extent_z > 0 else 1.0

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        with open(output_path, "w") as f:
            f.write(f"# Wavefront OBJ - PTM3D shape model (ellipsoidal scaling)\n")
            if body_name:
                f.write(f"# Body: {body_name}\n")
            f.write(f"# Semi-axes: ({a_km}, {b_km}, {c_km}) km\n")
            f.write(f"# Vertices: {len(vertices)}, Faces: {len(faces)}\n")
            f.write(f"#\n")

            for v in vertices:
                f.write(f"v {v[0] * sx:.8f} {v[1] * sy:.8f} {v[2] * sz:.8f}\n")

            for face in faces:
                f.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")

        logger.info("Wrote ellipsoidal OBJ: %s", output_path)
        return output_path


def _compute_mean_radius(vertices: list[list[float]]) -> float:
    """Mean distance of the vertices from the origin, 0 for no vertices."""
    if not vertices:
        return 0.0
    total = 0.0
    for v in vertices:
        total += math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    return total / len(vertices)
