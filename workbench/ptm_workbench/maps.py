"""Two-dimensional views of a run: a longitude-latitude map or a plan view.

A global mesh whose frame gives latitude and longitude
(:func:`ptm.results.describe_mesh_frame`) is drawn on an equirectangular
map: x is east longitude and y is latitude, both in degrees, at the same
scale. A regional mesh is drawn in plan view: the local display frame of
:func:`ptm_workbench.formats.local_frame` seen from above, in meters from
the center of its bounding box, with no coordinates on the body.

Equirectangular map
-------------------
Each facet is drawn as the polygon of its vertices' longitudes and
latitudes, with straight edges in longitude and latitude. The values are
per facet, so the color of a facet is uniform and nothing is interpolated.
The footprint is approximate where a great-circle edge bends on the map,
mostly near the poles. Adjacent facets share vertices, so the map has no
gaps or overlaps between them. Three kinds of facet are drawn specially:

* A facet that straddles the date line (its longitudes unwrap past
  +-180 deg) is drawn twice, once on each side, and the map is clipped to
  [-180, 180] x [-90, 90], so each part appears once.
* A facet with a vertex on the polar axis, where longitude is undefined, is
  drawn as the quadrilateral from its other two vertices up to the pole
  line (latitude +-90 deg) at their longitudes.
* A facet that encloses a pole without a vertex on the axis spans all
  longitudes. It is drawn as the band from its edges to the pole line,
  across 360 deg.

A facet with two or more vertices on the polar axis cannot be drawn and is
counted in ``not_drawn``. The facet center used for the pick ring is the
latitude and longitude of the mean of its vertices, as in
:class:`ptm.runs.Geometry`.

Map mesh body (``GET /api/run/<id>/mapmesh``)
---------------------------------------------
Little-endian, triangles not indexed::

    offset  type        content
    0       8 bytes     magic ``PTMWMAP1``
    8       uint32      n_triangles
    12      uint32      n_faces
    16      float32     triangle corners, n_triangles x 3 x 3: longitude
                        [deg], latitude [deg], and the vertex radius over the
                        median vertex radius (the depth of the corner: the
                        outermost surface is drawn on top)
    ...     uint32      facet of each triangle, n_triangles
    ...     float32     facet centers, n_faces x 2: longitude, latitude [deg]
"""

from __future__ import annotations

import struct
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ptm import readers, results, runs

from . import formats

__all__ = ["MAP_MAGIC", "LonLatMesh", "decode_map_mesh", "describe_map", "encode_map_mesh",
           "lonlat_mesh"]

MAP_MAGIC = b"PTMWMAP1"
MAP_HEADER_BYTES = 16

#: A vertex whose distance from the polar axis is below this fraction of its
#: radius is on the axis, and its longitude is undefined. It is above float32
#: resolution (6e-8), so a pole vertex of a mesh built in float32 counts, and
#: is 0.2 arcseconds of colatitude.
POLE_TOLERANCE = 1e-6

KIND_LONLAT = "lonlat"
KIND_PLAN = "plan"
KIND_NONE = "none"


def _wrap(degrees: np.ndarray) -> np.ndarray:
    """Angle difference in [-180, 180)."""
    return (degrees + 180.0) % 360.0 - 180.0


@dataclass
class LonLatMesh:
    """Triangles of an equirectangular map of a mesh.

    Attributes
    ----------
    corners : numpy.ndarray, shape (n_triangles, 3, 3)
        Longitude [deg], latitude [deg] and relative radius of each corner.
    face_of : numpy.ndarray, shape (n_triangles,)
        Facet of each triangle.
    centers : numpy.ndarray, shape (n_faces, 2)
        Longitude and latitude [deg] of each facet center.
    counts : dict
        Facets by how they were drawn: ``plain``, ``seam`` (drawn twice),
        ``pole_vertex``, ``pole_enclosing`` and ``not_drawn``.
    """

    corners: np.ndarray
    face_of: np.ndarray
    centers: np.ndarray
    counts: Dict[str, int] = field(default_factory=dict)


def lonlat_mesh(vertices: np.ndarray, faces: np.ndarray) -> LonLatMesh:
    """Equirectangular map triangles of a body-centered mesh.

    Parameters
    ----------
    vertices : numpy.ndarray, shape (n_vertices, 3)
        Vertex coordinates with the body center at the origin.
    faces : numpy.ndarray, shape (n_faces, 3)
        Vertex indices of each facet.

    Returns
    -------
    LonLatMesh
        See the module docstring for how each kind of facet is drawn.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n_faces = len(f)
    radius = np.linalg.norm(v, axis=1)
    axis_distance = np.hypot(v[:, 0], v[:, 1])
    on_axis = axis_distance <= POLE_TOLERANCE * radius
    lon = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    lat = np.degrees(np.arcsin(np.clip(v[:, 2] / np.where(radius > 0, radius, 1.0), -1.0, 1.0)))
    lat[on_axis] = np.where(v[on_axis, 2] > 0, 90.0, -90.0)
    median = float(np.median(radius)) if radius.size else 1.0
    rel = radius / (median if median > 0 else 1.0)

    centers3 = v[f].mean(axis=1)
    center_r = np.linalg.norm(centers3, axis=1)
    centers = np.column_stack([
        np.degrees(np.arctan2(centers3[:, 1], centers3[:, 0])),
        np.degrees(np.arcsin(np.clip(centers3[:, 2] / np.where(center_r > 0, center_r, 1.0), -1, 1))),
    ])

    poles_per_face = on_axis[f].sum(axis=1)
    L, B, R = lon[f], lat[f], rel[f]
    triangles: List[np.ndarray] = []
    owners: List[np.ndarray] = []

    def emit(tri: np.ndarray, owner: np.ndarray) -> None:
        """Add triangles, and their copies shifted by 360 deg where they cross +-180."""
        if not len(owner):
            return
        triangles.append(tri)
        owners.append(owner)
        lo, hi = tri[:, :, 0].min(axis=1), tri[:, :, 0].max(axis=1)
        for mask, shift in ((lo < -180.0, 360.0), (hi > 180.0, -360.0)):
            if mask.any():
                copy = tri[mask].copy()
                copy[:, :, 0] += shift
                triangles.append(copy)
                owners.append(owner[mask])

    def quad(a, b, cap, ra, rb, rac=None, rbc=None):
        """Two triangles from the edge a-b (lon, lat columns) up to latitude ``cap``.

        ``ra`` and ``rb`` are the relative radii of a and b, ``rac`` and ``rbc``
        those of the corners on the pole line (default the same).
        """
        rac = ra if rac is None else rac
        rbc = rb if rbc is None else rbc
        ac = np.column_stack([a[:, 0], cap])
        bc = np.column_stack([b[:, 0], cap])
        t1 = np.stack([np.column_stack([a, ra]), np.column_stack([b, rb]),
                       np.column_stack([bc, rbc])], axis=1)
        t2 = np.stack([np.column_stack([a, ra]), np.column_stack([bc, rbc]),
                       np.column_stack([ac, rac])], axis=1)
        return t1, t2

    # Facets with no vertex on the axis: plain, straddling the date line, or around a pole.
    off = np.flatnonzero(poles_per_face == 0)
    d1 = _wrap(L[off, 1] - L[off, 0])
    d2 = _wrap(L[off, 2] - L[off, 0])
    winding = d1 + _wrap(L[off, 2] - L[off, 1]) + _wrap(L[off, 0] - L[off, 2])
    around = np.abs(winding) > 180.0
    plain = off[~around]
    unwrapped = np.column_stack([L[plain, 0], L[plain, 0] + d1[~around], L[plain, 0] + d2[~around]])
    tri = np.stack([unwrapped, B[plain], R[plain]], axis=2)
    seam = (unwrapped.min(axis=1) < -180.0) | (unwrapped.max(axis=1) > 180.0)
    emit(tri, plain)

    # Facets around a pole: their longitudes, in the order that increases, cover 360 deg.
    enclosing = off[around]
    if enclosing.size:
        forward = winding[around] > 0
        order = np.where(forward[:, None], [0, 1, 2], [0, 2, 1])
        Lo = np.take_along_axis(L[enclosing], order, axis=1)
        Bo = np.take_along_axis(B[enclosing], order, axis=1)
        Ro = np.take_along_axis(R[enclosing], order, axis=1)
        chain = np.empty((enclosing.size, 4))
        chain[:, 0] = Lo[:, 0]
        for k in range(3):
            # In this order every step is positive, and the three sum to 360 deg.
            chain[:, k + 1] = chain[:, k] + _wrap(Lo[:, (k + 1) % 3] - Lo[:, k])
        # The pole is where the facet's plane meets the polar axis.
        p = v[f[enclosing]]
        normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        with np.errstate(divide="ignore", invalid="ignore"):
            axis_z = np.einsum("ij,ij->i", normal, p[:, 0]) / normal[:, 2]
        cap = np.where(axis_z > 0, 90.0, -90.0)
        for shift in (0.0, -360.0):
            for k in range(3):
                j = (k + 1) % 3
                a = np.column_stack([chain[:, k] + shift, Bo[:, k]])
                b = np.column_stack([chain[:, k + 1] + shift, Bo[:, j]])
                for t in quad(a, b, cap, Ro[:, k], Ro[:, j]):
                    triangles.append(t)
                    owners.append(enclosing)

    # Facets with one vertex on the axis: the other two vertices up to the pole line.
    one = np.flatnonzero(poles_per_face == 1)
    if one.size:
        pole_k = np.argmax(on_axis[f[one]], axis=1)
        ia = f[one, (pole_k + 1) % 3]
        ib = f[one, (pole_k + 2) % 3]
        la = lon[ia]
        lb = la + _wrap(lon[ib] - la)
        cap = lat[f[one, pole_k]]
        r_pole = rel[f[one, pole_k]]
        for t in quad(np.column_stack([la, lat[ia]]), np.column_stack([lb, lat[ib]]),
                      cap, rel[ia], rel[ib], r_pole, r_pole):
            emit(t, one)

    not_drawn = int(np.count_nonzero(poles_per_face >= 2))
    if triangles:
        corners = np.concatenate(triangles).astype(np.float64)
        face_of = np.concatenate(owners).astype(np.int64)
    else:
        corners = np.zeros((0, 3, 3))
        face_of = np.zeros(0, dtype=np.int64)
    counts = {
        "faces": n_faces,
        "plain": int(plain.size - np.count_nonzero(seam)),
        "seam": int(np.count_nonzero(seam)),
        "pole_vertex": int(one.size),
        "pole_enclosing": int(enclosing.size),
        "not_drawn": not_drawn,
    }
    return LonLatMesh(corners, face_of, centers, counts)


def encode_map_mesh(mesh: LonLatMesh) -> bytes:
    """Map mesh body, described in the module docstring."""
    n_tri, n_faces = len(mesh.face_of), len(mesh.centers)
    return (struct.pack("<8sII", MAP_MAGIC, n_tri, n_faces)
            + np.ascontiguousarray(mesh.corners, dtype="<f4").tobytes()
            + np.ascontiguousarray(mesh.face_of, dtype="<u4").tobytes()
            + np.ascontiguousarray(mesh.centers, dtype="<f4").tobytes())


def decode_map_mesh(body: bytes) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a map mesh body back, for tests and scripts.

    Returns
    -------
    corners : numpy.ndarray, shape (n_triangles, 3, 3), float32
    face_of : numpy.ndarray, shape (n_triangles,), uint32
    centers : numpy.ndarray, shape (n_faces, 2), float32

    Raises
    ------
    ValueError
        If the magic or the length does not match the header.
    """
    magic, n_tri, n_faces = struct.unpack_from("<8sII", body)
    if magic != MAP_MAGIC:
        raise ValueError(f"map body starts with {magic!r}, not {MAP_MAGIC!r}")
    expected = MAP_HEADER_BYTES + 40 * n_tri + 8 * n_faces
    if len(body) != expected:
        raise ValueError(f"map body is {len(body)} bytes, its header declares {expected}")
    o = MAP_HEADER_BYTES
    corners = np.frombuffer(body, "<f4", 9 * n_tri, o).reshape(-1, 3, 3)
    face_of = np.frombuffer(body, "<u4", n_tri, o + 36 * n_tri)
    centers = np.frombuffer(body, "<f4", 2 * n_faces, o + 40 * n_tri).reshape(-1, 2)
    return corners, face_of, centers


def describe_map(run: runs.Run) -> dict:
    """Which two-dimensional view a run gets, with its axes and caveats.

    Returns
    -------
    dict
        ``kind`` is ``'lonlat'`` (equirectangular map), ``'plan'`` (plan
        view in meters) or ``'none'``, with ``reason``. A ``lonlat`` map has
        ``frame``, the coordinate convention; the facet counts of
        :func:`lonlat_mesh` come with the mesh. A ``plan`` view has
        ``meters_per_unit`` of the display frame and ``unit_note``. ``notes``
        lists what a reader must know to read the view.
    """
    geometry = run.geometry()
    rotated = formats.is_regional(geometry.vertices)
    frame = results.describe_mesh_frame({"vertices": geometry.vertices})
    if frame.min_radius is not None and frame.extent and \
            frame.min_radius < results.LOCAL_FRAME_RADIUS_FRACTION * frame.extent:
        # The origin is in the terrain, so "radial" and "up" are not known from the mesh.
        return {"kind": KIND_NONE,
                "reason": ("The mesh's frame origin lies inside the terrain, so it is not "
                           "body-centered and the direction of up is not known from the mesh. "
                           "Neither a map nor a plan view from above can be drawn.")}
    if rotated:
        return _describe_plan(run)
    if not frame.usable:
        return {"kind": KIND_NONE,
                "reason": (f"The mesh is not regional, and its frame gives no latitude or "
                           f"longitude: {frame.reason}.")}
    return {
        "kind": KIND_LONLAT,
        "reason": f"Global mesh; {frame.reason}.",
        "frame": frame.label,
        "x_label": "East longitude (deg)",
        "y_label": "Latitude (deg)",
        "notes": [
            f"Equirectangular map: longitude and latitude at the same scale, {frame.label}. "
            "Longitude is east-positive: west longitudes are negative. Areas grow toward "
            "the poles; a facet near a pole looks wider than it is.",
            "Each facet is drawn with straight edges in longitude and latitude, so its "
            "footprint is approximate where a great-circle edge bends on the map.",
            "Facets that straddle the 180 deg meridian are drawn on both sides; the pick "
            "ring marks the facet center on one side only. Facets at a pole reach the pole "
            "line (latitude +90 or -90 deg) across their longitudes.",
            "Shading does not apply to the map.",
        ],
    }


def _describe_plan(run: runs.Run) -> dict:
    """Plan view of a regional run: the display frame from above, in meters."""
    note = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            unit = run.length_unit().unit
        except readers.MeshUnitError as exc:
            return {"kind": KIND_NONE,
                    "reason": f"The length unit of the mesh is not known, so no plan view in "
                              f"meters can be drawn: {exc}"}
    if any("no known body radius" in str(w.message) for w in caught):
        note = (f"The mesh length unit is taken as {'meters' if unit == 'm' else 'kilometers'} "
                f"by the engine's rule; no body radius confirmed it.")
    return {
        "kind": KIND_PLAN,
        "reason": "Regional mesh: plan view in the local display frame.",
        "meters_per_unit": 1.0 if unit == "m" else 1000.0,
        "unit_note": note,
        "x_label": "x (m)",
        "y_label": "y (m)",
        "notes": [n for n in (
            "Plan view from above, along the radial direction through the center of the "
            "mesh. Distances are in meters in the plane normal to that direction, from the "
            "center of the mesh's bounding box in that frame. The azimuth is arbitrary; up "
            "the page is not north.",
            "Where terrain overhangs, the higher surface is drawn.",
            note) if n],
    }
