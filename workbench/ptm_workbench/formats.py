"""Binary formats of the workbench API.

The server sends mesh and field data as little-endian binary bodies, so the
browser can hand them to the GPU without parsing. Every format is listed
here, and the tests check each byte offset.

Geometry (``GET /api/run/<id>/geometry``)
    A 32-byte header, then the vertices, then the triangles::

        offset  type        content
        0       8 bytes     magic ``PTMWGEO1``
        8       uint32      n_vertices
        12      uint32      n_faces
        16      uint32      flags: bit 0 set if the mesh was rotated so that
                            the radial direction through the center of its
                            bounding box points along +z
        20      float32[3]  extent of the displayed mesh along x, y, z, in the
                            length unit of ``mesh.ply``
        32      float32     vertices, n_vertices x 3, local display frame
        ...     uint32      vertex indices, n_faces x 3, as in ``mesh.ply``

    The vertices are in a local display frame: the center of the bounding box
    is moved to the origin and, for a regional mesh, the mesh is rotated as
    described in :func:`local_frame`. Absolute positions on the body are not
    sent. The facet order is that of ``mesh.ply``, so facet ``i`` of the
    geometry is value ``i`` of every frame.

Frame (``GET /api/run/<id>/frame/<field>/<step>``)
    ``dtype=f32`` (default): the float32 values of the frame file after its
    4-byte count header, one per facet in facet order, bit for bit as the
    engine wrote them. ``dtype=u16``: the uint16 codes of
    :meth:`ptm.runs.Run.frame` with ``dtype="u16"``, a lossy copy for
    display only. A value is ``offset + scale * code``, and the codes
    65533, 65534 and 65535 are -inf, +inf and NaN. Offset and scale are in
    the response headers ``X-PTM-Offset`` and ``X-PTM-Scale``, written with
    ``repr`` of a Python float.

    With ``pad=W`` the body is followed by zero values up to the next
    multiple of W values, so it can fill a texture W values wide without a
    copy. The padding is not data.

Profile (``GET /api/run/<id>/profile/<face>/<step>``)
    The values of one facet at one step in each field of a temperature
    profile, in the order of the response header ``X-PTM-Fields`` (comma
    separated names)::

        offset  type        content
        0       uint32      N, the number of fields
        4       uint32[N]   1 if the field was written at the step, else 0
        4 + 4N  float32[N]  values, bit for bit as in the frame files; NaN
                            where the field was not written

Series (``GET /api/run/<id>/series/<field>/<face>``)
    The values of one facet at every step at which the field was written::

        offset  type        content
        0       uint32      N, the number of steps
        4       uint32[N]   steps, increasing
        4 + 4N  float32[N]  values, bit for bit as in the frame files
"""

from __future__ import annotations

import struct
from typing import Tuple

import numpy as np

__all__ = [
    "GEOMETRY_HEADER_BYTES",
    "GEOMETRY_MAGIC",
    "FLAG_ROTATED",
    "decode_geometry",
    "decode_profile",
    "decode_series",
    "encode_geometry",
    "encode_profile",
    "encode_series",
    "is_regional",
    "local_frame",
    "padded_length",
]

GEOMETRY_MAGIC = b"PTMWGEO1"
GEOMETRY_HEADER_BYTES = 32
FLAG_ROTATED = 1

_GEOMETRY_HEADER = struct.Struct("<8sIII3f")


def is_regional(vertices: np.ndarray) -> bool:
    """True if a mesh does not enclose the body center (see :func:`local_frame`).

    The center of the bounding box lies farther from the origin than the
    half diagonal of the box.
    """
    v = np.asarray(vertices, dtype=np.float64)
    if v.size == 0:
        return False
    lo, hi = v.min(axis=0), v.max(axis=0)
    distance = float(np.linalg.norm(0.5 * (lo + hi)))
    return distance > 0.5 * float(np.linalg.norm(hi - lo)) and distance > 0.0


def local_frame(vertices: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Vertices moved into a local display frame.

    The center of the bounding box is moved to the origin. A mesh whose
    bounding-box center lies farther from the body center than the half
    diagonal of the box does not enclose the body center and is taken as
    regional. It is rotated about the body center so that the direction from
    the body center to the box center points along +z, and then centered
    again. This direction is the radial direction, not the normal of a
    sloped surface. The rotation is the smallest one that does this, so the
    azimuth of the result depends on where the mesh lies, and +y is not
    north. A global mesh, a hemisphere included, keeps its axes, so the
    body's north pole stays along +z. Either way the transform is rigid.

    Parameters
    ----------
    vertices : numpy.ndarray, shape (n_vertices, 3)
        Vertex coordinates, body-centered, in the length unit of the mesh.

    Returns
    -------
    local : numpy.ndarray, shape (n_vertices, 3)
        Vertices in the display frame, float64.
    rotated : bool
        True if the mesh was taken as regional and rotated.
    """
    v = np.asarray(vertices, dtype=np.float64)
    if v.size == 0:
        return v.reshape(0, 3).copy(), False
    lo, hi = v.min(axis=0), v.max(axis=0)
    center = 0.5 * (lo + hi)
    distance = float(np.linalg.norm(center))
    if not is_regional(v):
        return v - center, False

    # Rodrigues rotation taking the unit vector `up` onto +z.
    up = center / distance
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(up, z)
    sin_angle = float(np.linalg.norm(axis))
    cos_angle = float(np.dot(up, z))
    if sin_angle < 1e-12:
        rotation = np.eye(3) if cos_angle > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = axis / sin_angle
        cross_matrix = np.array([[0.0, -k[2], k[1]],
                                 [k[2], 0.0, -k[0]],
                                 [-k[1], k[0], 0.0]])
        rotation = (np.eye(3) + sin_angle * cross_matrix
                    + (1.0 - cos_angle) * cross_matrix @ cross_matrix)
    local = (v - center) @ rotation.T
    local -= 0.5 * (local.min(axis=0) + local.max(axis=0))
    return local, True


def encode_geometry(vertices: np.ndarray, faces: np.ndarray) -> bytes:
    """Geometry body: header, local float32 vertices, uint32 indices.

    Parameters
    ----------
    vertices : numpy.ndarray, shape (n_vertices, 3)
        Body-centered vertex coordinates.
    faces : numpy.ndarray, shape (n_faces, 3)
        Vertex indices of each triangle.

    Returns
    -------
    bytes
        The body described in the module docstring.
    """
    local, rotated = local_frame(vertices)
    local32 = np.ascontiguousarray(local, dtype="<f4")
    indices = np.ascontiguousarray(faces, dtype="<u4")
    extent = (local32.max(axis=0) - local32.min(axis=0)) if len(local32) else np.zeros(3)
    header = _GEOMETRY_HEADER.pack(GEOMETRY_MAGIC, len(local32), len(indices),
                                   FLAG_ROTATED if rotated else 0,
                                   *[float(e) for e in extent])
    return header + local32.tobytes() + indices.tobytes()


def decode_geometry(body: bytes) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Read a geometry body back, for tests and scripts.

    Parameters
    ----------
    body : bytes
        Output of :func:`encode_geometry`.

    Returns
    -------
    vertices : numpy.ndarray, shape (n_vertices, 3), float32
    faces : numpy.ndarray, shape (n_faces, 3), uint32
    flags : int
    extent : numpy.ndarray, shape (3,), float32

    Raises
    ------
    ValueError
        If the magic or the length does not match the header.
    """
    magic, n_vertices, n_faces, flags, ex, ey, ez = _GEOMETRY_HEADER.unpack_from(body)
    if magic != GEOMETRY_MAGIC:
        raise ValueError(f"geometry body starts with {magic!r}, not {GEOMETRY_MAGIC!r}")
    expected = GEOMETRY_HEADER_BYTES + 12 * n_vertices + 12 * n_faces
    if len(body) != expected:
        raise ValueError(f"geometry body is {len(body)} bytes, its header declares {expected}")
    start = GEOMETRY_HEADER_BYTES
    vertices = np.frombuffer(body, dtype="<f4", count=3 * n_vertices, offset=start)
    faces = np.frombuffer(body, dtype="<u4", count=3 * n_faces,
                          offset=start + 12 * n_vertices)
    return (vertices.reshape(-1, 3), faces.reshape(-1, 3), flags,
            np.array([ex, ey, ez], dtype=np.float32))


def padded_length(n_values: int, pad: int) -> int:
    """Smallest multiple of ``pad`` that is at least ``n_values``."""
    return -(-n_values // pad) * pad


def encode_series(steps: np.ndarray, values: np.ndarray) -> bytes:
    """Series body: count, steps, float32 values.

    Parameters
    ----------
    steps : array_like of int
        Steps of the values, increasing.
    values : numpy.ndarray of float32
        One value per step.

    Returns
    -------
    bytes
    """
    steps = np.ascontiguousarray(steps, dtype="<u4")
    values = np.ascontiguousarray(values, dtype="<f4")
    if steps.shape != values.shape or steps.ndim != 1:
        raise ValueError(f"steps {steps.shape} and values {values.shape} must be equal 1-D shapes")
    return struct.pack("<I", steps.size) + steps.tobytes() + values.tobytes()


def decode_series(body: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """Read a series body back, for tests and scripts.

    Returns
    -------
    steps : numpy.ndarray of uint32
    values : numpy.ndarray of float32

    Raises
    ------
    ValueError
        If the length does not match the count.
    """
    (n,) = struct.unpack_from("<I", body)
    if len(body) != 4 + 8 * n:
        raise ValueError(f"series body is {len(body)} bytes, count {n} needs {4 + 8 * n}")
    steps = np.frombuffer(body, dtype="<u4", count=n, offset=4)
    values = np.frombuffer(body, dtype="<f4", count=n, offset=4 + 4 * n)
    return steps, values


def encode_profile(written: np.ndarray, values: np.ndarray) -> bytes:
    """Profile body: count, written flags, float32 values.

    Parameters
    ----------
    written : array_like of bool
        Whether each field was written at the step.
    values : numpy.ndarray of float32
        One value per field, NaN where not written.

    Returns
    -------
    bytes
    """
    written = np.ascontiguousarray(written, dtype="<u4")
    values = np.ascontiguousarray(values, dtype="<f4")
    if written.shape != values.shape or written.ndim != 1:
        raise ValueError(f"written {written.shape} and values {values.shape} must be equal 1-D shapes")
    return struct.pack("<I", written.size) + written.tobytes() + values.tobytes()


def decode_profile(body: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """Read a profile body back, for tests and scripts.

    Returns
    -------
    written : numpy.ndarray of bool
    values : numpy.ndarray of float32

    Raises
    ------
    ValueError
        If the length does not match the count.
    """
    (n,) = struct.unpack_from("<I", body)
    if len(body) != 4 + 8 * n:
        raise ValueError(f"profile body is {len(body)} bytes, count {n} needs {4 + 8 * n}")
    written = np.frombuffer(body, dtype="<u4", count=n, offset=4).astype(bool)
    values = np.frombuffer(body, dtype="<f4", count=n, offset=4 + 4 * n)
    return written, values
